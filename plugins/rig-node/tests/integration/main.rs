//! The public stories, played over Iroh links between sessions with the
//! plugin.

#![cfg(unix)]

mod many;
mod nodes;
mod ports;
mod screen;
mod web;

use nodes::Network;
use rig_harness::prelude::{App, Author, Deliver, DeliveryMode, With};
use rig_harness::rig_core::conversation::{StopCause, TurnEnd};
use rig_harness::rig_ecs::prelude::{Agent, AgentId, Conversation, Entity};
use rig_memory::apply_summary;
use rig_nodes::{Op, Origin, Reader, Reject, Reply, Request, Row};
use rig_nodes_conformance::{
    Action, Adapter, AgentRef, Evidence, Outcome, Pace, Scenario, Status, Step, Surface, World,
    judge, play, score, stories,
};
use screen::Screen;
use std::collections::BTreeMap;

struct Trial<'a> {
    world: &'a World,
    /// None once it was stopped.
    network: Option<Network>,
    screens: BTreeMap<String, Screen>,
    /// The request of each message by the window and its text, to send it again.
    sent: BTreeMap<(String, String), Request>,
}

/// Reads on in the agent of `screen`, over the way it has to it. With `all`,
/// back to the beginning, and all of each row that was cut.
fn refresh(network: &Network, screen: &mut Screen, all: bool) -> bool {
    let Some(reader) = &mut screen.reader else {
        return false;
    };
    let mut asked = Some(reader.next());
    let mut live = true;
    while let Some(request) = asked.filter(|_| live) {
        let reply = network.send(&screen.from, request.clone());
        live = reply.is_some_and(|reply| reader.take(&request, reply).is_some());
        asked = reader.older().filter(|_| all);
    }
    let mut rows = reader.rows().to_vec();
    for row in rows.iter_mut().filter(|row| all && row.cut) {
        if !live {
            break;
        }
        match whole(network, &screen.from, reader, &row.id) {
            Some(whole) => *row = whole,
            None => live = false,
        }
    }
    screen.paint(&rows, live);
    live
}

/// All of the row `id`, which was cut.
fn whole(network: &Network, from: &str, reader: &Reader, id: &str) -> Option<Row> {
    let mut row = String::new();
    loop {
        let op = Op::Whole {
            at: reader.at()?.clone(),
            row: id.to_owned(),
            from: row.len(),
        };
        let target = reader.target().clone();
        let Reply::Part { text, more } = network.send(from, Request { target, op })? else {
            return None;
        };
        row.push_str(&text);
        if !more {
            return serde_json::from_str(&row).ok();
        }
    }
}

fn command(network: &Network, from: &str, request: &Request) -> Outcome {
    match network.send(from, request.clone()) {
        Some(Reply::Accepted { .. }) => Outcome::Done,
        Some(Reply::Rejected(reject)) if reject != Reject::Uncertain => Outcome::Refused,
        _ => Outcome::Unknown,
    }
}

/// The entity of the agent `id`.
fn entity(app: &mut App, id: &str) -> Option<Entity> {
    let world = app.world_mut();
    let mut agents = world.query_filtered::<(Entity, &AgentId), With<Agent>>();
    let mut agents = agents.iter(world);
    agents.find_map(|(entity, agent)| (agent.0 == id).then_some(entity))
}

fn done(result: anyhow::Result<()>) -> Outcome {
    match result {
        Ok(()) => Outcome::Done,
        Err(error) => {
            eprintln!("It was not done: {error}");
            Outcome::Refused
        }
    }
}

impl Adapter for Trial<'_> {
    fn act(&mut self, action: &Action) -> Outcome {
        let Some(network) = &mut self.network else {
            return Outcome::Refused;
        };
        match action {
            Action::StartNode { node, plugins, .. } => done(network.start(node, plugins)),
            Action::AddAgent { agent } => done(network.add(self.world, agent)),
            Action::OpenSurface { surface, node } => {
                let screen = Screen::new(surface, node);
                self.screens.insert(surface.clone(), screen);
                Outcome::Done
            }
            Action::CloseSurface { surface } => {
                self.screens.remove(surface);
                Outcome::Done
            }
            Action::Watch { surface, agent } => {
                let (Some(screen), Some(target)) =
                    (self.screens.get_mut(surface), network.target(agent))
                else {
                    return Outcome::Refused;
                };
                screen.select(agent, target);
                Outcome::Done
            }
            Action::Type { surface, text } | Action::Queue { surface, text } => {
                let screen = self.screens.get(surface);
                let Some(screen) = screen.filter(|it| it.active && it.view.connected) else {
                    return Outcome::Refused;
                };
                let Some(reader) = &screen.reader else {
                    return Outcome::Refused;
                };
                let request = Request {
                    target: reader.target().clone(),
                    op: Op::Submit {
                        id: uuid::Uuid::new_v4().to_string(),
                        text: text.clone(),
                        from: Origin::Person,
                        queue: matches!(action, Action::Queue { .. }),
                    },
                };
                let sent = (surface.clone(), text.clone());
                self.sent.insert(sent, request.clone());
                command(network, &screen.from, &request)
            }
            Action::Retry { surface, text } => {
                let sent = self.sent.get(&(surface.clone(), text.clone()));
                match (self.screens.get(surface), sent) {
                    (Some(screen), Some(request)) => command(network, &screen.from, request),
                    _ => Outcome::Refused,
                }
            }
            Action::Stop { surface } => {
                let Some(screen) = self.screens.get_mut(surface) else {
                    return Outcome::Refused;
                };
                refresh(network, screen, false);
                let reader = screen.reader.as_ref();
                let Some((reader, turn)) = reader.and_then(|it| Some((it, it.turn()?))) else {
                    return Outcome::Refused;
                };
                let id = uuid::Uuid::new_v4().to_string();
                let request = Request {
                    target: reader.target().clone(),
                    op: Op::Cancel { id, turn },
                };
                command(network, &screen.from, &request)
            }
            Action::Report { agent, text } => {
                let (id, text) = (agent.name.clone(), text.clone());
                done(network.order(&agent.node, move |app| {
                    let Some(agent) = entity(app, &id) else {
                        return;
                    };
                    let report = Deliver::new(agent, text, DeliveryMode::Steer);
                    let report = report.with_author(Author::agent("below", None));
                    app.world_mut().trigger(report);
                }))
            }
            Action::Compact { agent, text } => {
                let (id, text) = (agent.name.clone(), text.clone());
                done(network.order(&agent.node, move |app| {
                    let Some(agent) = entity(app, &id) else {
                        return;
                    };
                    let world = app.world_mut();
                    if let Some(mut conversation) = world.get_mut::<Conversation>(agent) {
                        let all = conversation.messages().to_vec();
                        let did = apply_summary(&mut conversation, &all, &text);
                        assert!(did.is_some(), "it was not compacted");
                    }
                }))
            }
            Action::Unpair { node } => {
                self.screens.retain(|_, screen| screen.from != *node);
                done(network.unpair(node))
            }
            Action::Cut { node } => done(network.cut(node).then_some(()).ok_or(missing())),
            // The client finds its way back by itself, in `step`.
            Action::Heal { node } => done(network.heal(node).then_some(()).ok_or(missing())),
            Action::Pair { node } => done(network.pair(node).then_some(()).ok_or(missing())),
            Action::RevokeInput { surface } | Action::GrantInput { surface } => {
                let Some(screen) = self.screens.get_mut(surface) else {
                    return Outcome::Unsupported;
                };
                screen.active = matches!(action, Action::GrantInput { .. });
                Outcome::Done
            }
            Action::Crash { node } | Action::PowerCut { node } => {
                // Its own windows end with it.
                self.screens.retain(|_, screen| screen.from != *node);
                done(network.crash(node, matches!(action, Action::PowerCut { .. })))
            }
            Action::Restart { node } => done(network.boot(self.world, node)),
            Action::Companion { .. }
            | Action::Say { .. }
            | Action::Answer { .. }
            | Action::Edit { .. } => Outcome::Unsupported,
        }
    }

    fn step(&mut self) -> bool {
        let Some(network) = &mut self.network else {
            return false;
        };
        network.reconnect();
        std::thread::sleep(std::time::Duration::from_millis(1));
        network.working()
    }

    fn screens(&mut self) -> Vec<Surface> {
        for screen in self.screens.values_mut() {
            if let Some(network) = &self.network {
                refresh(network, screen, false);
            }
        }
        self.screens.values().map(|it| it.view.clone()).collect()
    }

    /// Opens the agent at another machine that reaches it, or at its own.
    fn read(&mut self, agent: &AgentRef) -> Option<Surface> {
        let network = self.network.as_ref()?;
        let target = network.target(agent)?;
        ["laptop", agent.node.as_str()].iter().find_map(|from| {
            let mut screen = Screen::new("read", from);
            screen.select(agent, target.clone());
            refresh(network, &mut screen, true).then_some(screen.view)
        })
    }

    fn stops(&mut self, agent: &AgentRef) -> Option<usize> {
        let (send, count) = std::sync::mpsc::channel();
        let id = agent.name.clone();
        let asked = self.network.as_ref()?.order(&agent.node, move |app| {
            let agent = entity(app, &id);
            let conversation = agent.and_then(|agent| app.world().get::<Conversation>(agent));
            let stopped = conversation.map(|conversation| {
                let by_user = |end: Option<TurnEnd>| {
                    let by = Some(StopCause::User);
                    matches!(end, Some(TurnEnd::Stopped { by: whose, .. }) if whose == by)
                };
                let turns = conversation.turns();
                turns.filter(|(_, turn)| by_user(turn.end.clone())).count()
            });
            let _ = send.send(stopped);
        });
        asked.ok()?;
        count.recv().ok()?
    }

    /// Closes every link and joins every session, with its app.
    fn stop(&mut self) {
        self.network = None;
        self.screens.clear();
    }
}

fn missing() -> anyhow::Error {
    anyhow::anyhow!("there is no such machine, or it is so already")
}

fn trial(world: &World) -> Trial<'_> {
    let network = Network::new();
    assert!(network.is_ok(), "no endpoint on loopback");
    Trial {
        world,
        network: network.ok(),
        screens: BTreeMap::new(),
        sent: BTreeMap::new(),
    }
}

fn run(scenario: &Scenario, world: &World) -> Evidence {
    play(scenario, world, &mut trial(world), Pace::FULL)
}

/// Whether the story is of the voice companion or of an editable page, which
/// are not joined to the plugin yet.
fn comes_later(story: &Scenario) -> bool {
    story.steps.iter().any(|step| {
        let Step::Do(action) = step else { return false };
        matches!(
            action,
            Action::Companion { .. } | Action::Say { .. } | Action::Edit { .. }
        )
    })
}

#[test]
fn public_scenarios() {
    let all = (stories::without_questions().into_iter())
        .chain(stories::unasked())
        .chain(stories::one_history())
        .chain([
            stories::one_machine_unasked(),
            stories::one_machine_joined(),
        ]);
    let (mut runs, mut wrong) = (Vec::new(), Vec::new());
    for story in all {
        // Nobody can answer a question from another machine.
        let asks = |step: &Step| matches!(step, Step::Do(Action::Answer { .. }));
        if comes_later(&story) || story.steps.iter().any(asks) {
            println!("public {:?} is not played", story.name);
            continue;
        }
        let world = World::new(&story, 1);
        let evidence = run(&story, &world);
        let result = judge(&story, &world, &evidence);
        println!(
            "public {:?} {:?} {:?} repeats={} witnesses={:?}",
            result.scenario, result.status, result.findings, result.repeats, result.witnesses
        );
        if result.status != Status::Passed {
            wrong.push(result.scenario.clone());
        }
        runs.push((result, evidence));
    }
    println!("{:#?}", score(runs.iter().map(|(it, seen)| (it, seen))));
    assert!(wrong.is_empty() && !runs.is_empty(), "{wrong:?}");
}
