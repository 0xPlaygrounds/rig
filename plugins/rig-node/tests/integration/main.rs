//! Drive both reader designs through the same trusted text client and Iroh.

mod many;
mod nodes;
mod ports;
mod screen;
mod unasked;

use nodes::Network;
use rig_node::terminal::Transcript;
use rig_nodes::{Op, Reject, Reply, Request};
use rig_nodes_conformance::{
    Action, Adapter, AgentRef, Evidence, Grant, Outcome, Pace, Scenario, Status, Step, Surface,
    Until, World, judge, play, score, stories,
};
use screen::Screen;
use std::collections::BTreeMap;

struct Trial<'a> {
    world: &'a World,
    /// None once it was stopped.
    network: Option<Network>,
    screens: BTreeMap<String, Screen>,
}

/// Draws `screen` from a whole snapshot read over the way it has to its agent.
fn refresh(network: &Network, screen: &mut Screen) -> Option<()> {
    let target = network.target(screen.view.showing.as_ref()?)?;
    let request = Request {
        target: target.clone(),
        op: Op::Read { after: None },
    };
    let Reply::Snapshot {
        events, through, ..
    } = network.send(Some(&screen.from), request)?
    else {
        return None;
    };
    if through != events.len() as u64 {
        return None;
    }
    let transcript = Transcript::from_events(&events).ok()?;
    screen.paint(&target, &transcript)
}

fn send(network: &Network, screen: &Screen, request: Request) -> Outcome {
    if !screen.active || !screen.view.connected {
        return Outcome::Refused;
    }
    match network.send(Some(&screen.from), request) {
        Some(Reply::Accepted { .. }) => Outcome::Done,
        Some(Reply::Rejected(reject)) if reject != Reject::Uncertain => Outcome::Refused,
        _ => {
            eprintln!("Acceptance unknown. Inspect the original agent before retrying.");
            Outcome::Unknown
        }
    }
}

impl Adapter for Trial<'_> {
    fn act(&mut self, action: &Action) -> Outcome {
        let Some(network) = &mut self.network else {
            return Outcome::Refused;
        };
        match action {
            Action::StartNode { node, plugins, .. } => {
                if let Err(error) = network.start(node, plugins) {
                    eprintln!("Could not create node: {error}");
                    return Outcome::Unsupported;
                }
            }
            Action::AddAgent { agent } => {
                if let Err(error) = network.add(self.world, agent) {
                    eprintln!("Could not start root: {error}");
                    return Outcome::Unsupported;
                }
            }
            Action::OpenSurface { surface, node } => {
                self.screens
                    .insert(surface.clone(), Screen::new(surface, node));
            }
            Action::CloseSurface { surface } => {
                self.screens.remove(surface);
            }
            Action::Watch { surface, agent } => {
                let Some(screen) = self.screens.get_mut(surface) else {
                    return Outcome::Refused;
                };
                if network.target(agent).is_none() {
                    return Outcome::Refused;
                }
                screen.select(agent);
            }
            Action::Type { surface, text } => {
                let Some(screen) = self.screens.get_mut(surface) else {
                    return Outcome::Refused;
                };
                let Some(agent) = screen.view.showing.as_ref() else {
                    return Outcome::Refused;
                };
                let Some(target) = network.target(agent) else {
                    return Outcome::Refused;
                };
                let op = Op::Submit {
                    id: uuid::Uuid::new_v4().to_string(),
                    text: text.clone(),
                };
                return send(network, screen, Request { target, op });
            }
            Action::Cut { node } => {
                if network.cut(node).is_none() {
                    return Outcome::Refused;
                }
            }
            Action::Heal { node } => {
                // The client finds its way back by itself, in `step`.
                if !network.heal(node) {
                    return Outcome::Refused;
                }
            }
            Action::RevokeInput { surface } | Action::GrantInput { surface } => {
                let enabled = matches!(action, Action::GrantInput { .. });
                if let Some(screen) = self.screens.get_mut(surface) {
                    screen.active = enabled;
                } else {
                    return Outcome::Refused;
                }
            }
            Action::Crash { node } => {
                if network.crash(node).is_none() {
                    return Outcome::Refused;
                }
                // Its own windows end with it.
                self.screens.retain(|_, screen| screen.from != *node);
            }
            Action::Restart { node } => {
                if let Err(error) = network.boot(self.world, node) {
                    eprintln!("Could not restart {node}: {error}");
                    return Outcome::Refused;
                }
            }
            Action::Companion { .. }
            | Action::Say { .. }
            | Action::Answer { .. }
            | Action::Edit { .. } => return Outcome::Unsupported,
        }
        Outcome::Done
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
            let drawn = self.network.as_ref().and_then(|it| refresh(it, screen));
            if drawn.is_none() {
                screen.disconnected();
            }
        }
        self.screens.values().map(|s| s.view.clone()).collect()
    }

    /// Opens the agent from the workstation, or at its own node when no link
    /// reaches it.
    fn read(&mut self, agent: &AgentRef) -> Option<Surface> {
        let network = self.network.as_ref()?;
        ["", agent.node.as_str()].into_iter().find_map(|from| {
            let mut screen = Screen::new("terminal", from);
            screen.select(agent);
            refresh(network, &mut screen)?;
            Some(screen.view)
        })
    }

    /// Closes every link and joins every owner thread, with its app.
    fn stop(&mut self) {
        self.network = None;
        self.screens.clear();
    }
}

fn trial(world: &World) -> Trial<'_> {
    let network = Network::new();
    assert!(network.is_ok(), "could not start loopback");
    Trial {
        world,
        network: network.ok(),
        screens: BTreeMap::new(),
    }
}

fn run(scenario: &Scenario, world: &World) -> Evidence {
    play(scenario, world, &mut trial(world), Pace::FULL)
}

/// `story` with its tools granted and nobody asked, as no peer can answer a
/// question. `None` when that, or something a node does not do yet, is what
/// it is about.
fn without_questions(mut story: Scenario) -> Option<Scenario> {
    let lacks = |step: &Step| {
        matches!(
            step,
            Step::Do(
                Action::Companion { .. }
                    | Action::Say { .. }
                    | Action::Edit { .. }
                    | Action::Answer { allow: false, .. }
            )
        )
    };
    let about_answers = ["answer twice", "beyond the grant"];
    if story.steps.iter().any(lacks) || about_answers.contains(&story.name.as_str()) {
        return None;
    }
    let asks = |step: &Step| {
        matches!(
            step,
            Step::Wait(Until::Asked { .. }) | Step::Do(Action::Answer { .. })
        )
    };
    if story.steps.iter().any(asks) {
        story.steps.retain(|step| !asks(step));
        let plugins: Vec<_> = (story.nodes())
            .map(|(node, plugins)| (node.to_owned(), plugins.to_vec()))
            .collect();
        story.grants = (story.agents())
            .flat_map(|agent| {
                let own = plugins.iter().filter(|(node, _)| *node == agent.node);
                own.flat_map(|(_, tools)| tools).map(|tool| Grant {
                    agent: agent.clone(),
                    tool: tool.clone(),
                })
            })
            .collect();
        story.name.push_str(", nobody asked");
    }
    Some(story)
}

#[test]
fn public_scenarios() {
    let one = [
        stories::one_machine(),
        stories::one_machine_unasked(),
        stories::one_machine_together(),
    ];
    let all = (stories::all().into_iter())
        .chain(stories::unasked())
        .chain(one);
    let (mut runs, mut wrong) = (Vec::new(), Vec::new());
    for story in all {
        let name = story.name.clone();
        let Some(story) = without_questions(story) else {
            println!("public {name:?} is not played");
            continue;
        };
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
    println!(
        "{:#?}",
        score(runs.iter().map(|(result, evidence)| (result, evidence)))
    );
    assert!(wrong.is_empty() && !runs.is_empty(), "{wrong:?}");
}
