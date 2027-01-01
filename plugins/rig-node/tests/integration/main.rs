//! The public stories, played over Iroh links between sessions with the
//! plugin.

#![cfg(unix)]

mod many;
mod nodes;
mod ports;
mod random;
mod screen;
mod voice;
mod web;

use nodes::Network;
use rig_harness::prelude::{ActiveTurn, App, Author, Deliver, DeliveryMode, With};
use rig_harness::rig_core::conversation::{StopCause, TurnEnd};
use rig_harness::rig_ecs::prelude::{Agent, AgentId, Conversation, Entity};
use rig_memory::apply_summary;
use rig_nodes::{Op, Origin, Reader, Reject, Reply, Request, Row, Target};
use rig_nodes_conformance::{
    Action, Adapter, AgentRef, Evidence, MICROPHONE, Outcome, Pace, Scenario, Status, Step,
    Surface, World, files, judge, play, score, separate, stories,
};
use screen::Screen;
use std::collections::BTreeMap;
use voice::Voice;

struct Trial<'a> {
    world: &'a World,
    /// None once it was stopped.
    network: Option<Network>,
    screens: BTreeMap<String, Screen>,
    /// The request of each message by the window and its text, to send it again.
    sent: BTreeMap<(String, String), Request>,
    /// The machine the person sits at: the first that has a screen.
    person: Option<String>,
    voice: Option<Voice>,
    /// The person took the microphone away.
    mute: bool,
    /// How often a machine ended.
    cuts: usize,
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

/// Whether the machine `from` can read the agent now.
fn reaches(network: &Network, from: &str, target: &Target) -> bool {
    let asked = Reader::new(target.clone()).next();
    matches!(network.send(from, asked), Some(Reply::Snapshot { .. }))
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
            Action::StartNode {
                node,
                plugins,
                headless,
            } => {
                if !headless {
                    self.person.get_or_insert_with(|| node.clone());
                }
                done(network.start(node, plugins))
            }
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
                // Another session of a machine is asked all the same, to see that it
                // lets nobody in.
                let asks = |it: &&Screen| {
                    let whom = it.view.showing.as_ref();
                    let closed = whom.is_some_and(|whom| separate(&whom.node));
                    it.active && (it.view.connected || closed)
                };
                let Some(screen) = screen.filter(asks) else {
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
                let outcome = command(network, &screen.from, &request);
                match screen.view.connected || outcome == Outcome::Done {
                    true => outcome,
                    // It stayed here where there is no link.
                    false => Outcome::Refused,
                }
            }
            Action::Retry { surface, text } => {
                let sent = self.sent.get(&(surface.clone(), text.clone()));
                match (self.screens.get(surface), sent) {
                    // Without a link it is not sent.
                    (Some(screen), Some(_)) if !screen.view.connected => Outcome::Refused,
                    (Some(screen), Some(request)) => command(network, &screen.from, request),
                    _ => Outcome::Refused,
                }
            }
            Action::Stop { surface } => {
                let Some(screen) = self.screens.get_mut(surface) else {
                    return Outcome::Refused;
                };
                if !refresh(network, screen, false) {
                    // Without a link it is not sent, and the page says so.
                    return Outcome::Refused;
                }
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
                let Some(id) = network.id(agent) else {
                    return Outcome::Refused;
                };
                let text = text.clone();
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
                let Some(id) = network.id(agent) else {
                    return Outcome::Refused;
                };
                let text = text.clone();
                let (send, did) = std::sync::mpsc::channel();
                let asked = network.order(&agent.node, move |app| {
                    let Some(agent) = entity(app, &id) else {
                        return;
                    };
                    let world = app.world_mut();
                    // Under a turn Rig compacts between two requests, which this is not.
                    if world.get::<ActiveTurn>(agent).is_some() {
                        return;
                    }
                    if let Some(mut conversation) = world.get_mut::<Conversation>(agent) {
                        let all = conversation.messages().to_vec();
                        let did = apply_summary(&mut conversation, &all, &text);
                        let _ = send.send(did.is_some());
                    }
                });
                match asked.is_ok() && did.recv().is_ok_and(|did| did) {
                    true => Outcome::Done,
                    false => Outcome::Refused,
                }
            }
            Action::Takeout {
                surface,
                text,
                node,
            } => {
                let screen = self.screens.get(surface);
                let Some(reader) = screen.and_then(|screen| screen.reader.as_ref()) else {
                    self.screens.retain(|_, screen| screen.from != *node);
                    let _ = network.unpair(node);
                    return Outcome::Refused;
                };
                let request = Request {
                    target: reader.target().clone(),
                    op: Op::Submit {
                        id: uuid::Uuid::new_v4().to_string(),
                        text: text.clone(),
                        from: Origin::Person,
                        queue: false,
                    },
                };
                let came = network.takeout(node, request);
                self.screens.retain(|_, screen| screen.from != *node);
                match came {
                    Ok(Some(Reply::Accepted { .. })) => Outcome::Done,
                    Ok(Some(Reply::Rejected(reject))) if reject != Reject::Uncertain => {
                        Outcome::Refused
                    }
                    Ok(_) => Outcome::Unknown,
                    Err(error) => {
                        eprintln!("It was not taken out as meant: {error}");
                        // Without a link its words stay there.
                        match network.unpair(node) {
                            Ok(()) => Outcome::Refused,
                            Err(_) => Outcome::Unknown,
                        }
                    }
                }
            }
            Action::Apart {
                agent,
                text,
                readable,
            } => match network.apart(self.world, agent, text, *readable) {
                Ok(()) => Outcome::Done,
                Err(error) => {
                    eprintln!("It did not go on apart: {error}");
                    Outcome::Unknown
                }
            },
            Action::Fork {
                agent,
                fork,
                before,
            } => done(network.fork(self.world, (agent, before.as_deref()), fork)),
            Action::Rewind { agent, text } => done(network.rewind(agent, text)),
            Action::Unpair { node } => {
                self.screens.retain(|_, screen| screen.from != *node);
                done(network.unpair(node))
            }
            Action::Cut { node } => done(network.cut(node).then_some(()).ok_or(missing())),
            // The client finds its way back by itself, in `step`.
            Action::Heal { node } => done(network.heal(node).then_some(()).ok_or(missing())),
            Action::Pair { node } => done(network.pair(node).then_some(()).ok_or(missing())),
            Action::RevokeInput { surface } | Action::GrantInput { surface }
                if surface == MICROPHONE =>
            {
                self.mute = matches!(action, Action::RevokeInput { .. });
                Outcome::Done
            }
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
                self.voice = self
                    .voice
                    .take()
                    .filter(|_| self.person.as_ref() != Some(node));
                self.cuts += 1;
                let roll = self.world.token(&format!("power {}", self.cuts));
                let roll = roll.trim_matches('q');
                let roll = u64::from_str_radix(roll, 16).unwrap_or(0);
                let power = matches!(action, Action::PowerCut { .. }).then_some(roll);
                done(network.crash(node, power))
            }
            Action::Restart { node } => done(network.boot(self.world, node)),
            Action::Companion { agent } => {
                let (Some(from), Some(target)) = (&self.person, network.target(agent)) else {
                    return Outcome::Refused;
                };
                if !reaches(network, from, &target) {
                    return Outcome::Refused;
                }
                self.voice = Some(Voice::with(target));
                Outcome::Done
            }
            Action::Say { text } => {
                let (Some(from), Some(voice)) = (&self.person, &mut self.voice) else {
                    return Outcome::Refused;
                };
                if self.mute || !reaches(network, from, voice.target()) {
                    return Outcome::Refused;
                }
                let id = uuid::Uuid::new_v4().to_string();
                let request = Request {
                    target: voice.target().clone(),
                    op: Op::Submit {
                        id: id.clone(),
                        text: text.clone(),
                        from: Origin::Person,
                        queue: false,
                    },
                };
                let outcome = command(network, from, &request);
                if outcome != Outcome::Refused {
                    voice.said(id);
                }
                outcome
            }
            Action::Answer { .. } | Action::Edit { .. } => Outcome::Unsupported,
        }
    }

    fn step(&mut self) -> bool {
        let Some(network) = &mut self.network else {
            return false;
        };
        network.reconnect();
        std::thread::sleep(std::time::Duration::from_millis(1));
        let speaker = self.world.speaker();
        let speaks = match (&mut self.voice, &self.person) {
            (Some(voice), Some(from)) => voice.follow(network, from, &speaker),
            _ => false,
        };
        network.working() || speaks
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
        let id = self.network.as_ref()?.id(agent)?;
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
        self.voice = None;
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
        person: None,
        voice: None,
        mute: false,
        cuts: 0,
    }
}

fn run(scenario: &Scenario, world: &World) -> Evidence {
    play(scenario, world, &mut trial(world), Pace::FULL)
}

#[test]
fn public_scenarios() {
    let all = (stories::without_questions().into_iter())
        .chain(stories::unasked())
        .chain(stories::one_history())
        .chain([
            stories::one_machine_unasked(),
            stories::one_machine_joined(),
            stories::old_voice(),
        ]);
    let (mut runs, mut wrong) = (Vec::new(), Vec::new());
    for story in all {
        // Nobody can answer a question from another machine, and a page is edited
        // in the tab, which has its own test.
        let edits = |step: &Step| matches!(step, Step::Do(Action::Edit { .. }));
        if files::asks(&story) || story.steps.iter().any(edits) {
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

/// Plays the scenarios `NODES_ONLY`, such as `0,2`, of the file `NODES_STORIES`.
#[test]
#[ignore = "needs a file of scenarios"]
fn hidden() {
    let chosen = files::Chosen::from_env();
    assert!(chosen.is_ok(), "{chosen:?}");
    assert!(chosen.is_ok_and(|chosen| chosen.play(run)));
}
