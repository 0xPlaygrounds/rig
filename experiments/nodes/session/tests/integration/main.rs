//! Drive both reader designs through the same trusted text client and Iroh.

mod many;
mod nodes;
mod ports;
mod screen;
mod unasked;
mod voice;
mod web;

use nodes::Network;
use rig_nodes_conformance::{
    Action, Adapter, AgentRef, CallStatus, Evidence, MICROPHONE, Outcome, Pace, Scenario, Status,
    Surface, What, World, judge, play, score, stories,
};
use rig_nodes_session::terminal::Transcript;
use rig_nodes_transport::{Op, Reject, Reply, Request};
use screen::Screen;
use std::collections::BTreeMap;
use voice::VoiceDesk;
use web::Web;

struct Trial<'a> {
    world: &'a World,
    /// None once it was stopped.
    network: Option<Network>,
    screens: BTreeMap<String, Screen>,
    voice: VoiceDesk,
}

/// Draws `screen` from a whole snapshot read over the way it has to its agent.
fn refresh(network: &Network, screen: &mut Screen) -> Option<()> {
    let from = screen.from.clone();
    if let Some(web) = &mut screen.web {
        let drawn = web.paint(&mut screen.view, |it| network.send(Some(&from), it));
        return drawn.map_err(|error| eprintln!("The page: {error}")).ok();
    }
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
                let from = screen.from.clone();
                if let Some(web) = &mut screen.web
                    && let Err(error) = web.show(agent, |it| network.send(Some(&from), it))
                {
                    eprintln!("The page cannot show {agent}: {error}");
                    return Outcome::Unsupported;
                }
            }
            Action::Companion { agent } => {
                let Some(target) = network.target(agent) else {
                    return Outcome::Refused;
                };
                return self.voice.pin(target);
            }
            Action::Say { text } => {
                let outcome = self.voice.say(text, |request| network.send(None, request));
                if outcome == Outcome::Unknown {
                    eprintln!("Speech receipt unknown. Inspect the agent before repeating.");
                }
                return outcome;
            }
            Action::Type { surface, text } => {
                let Some(screen) = self.screens.get_mut(surface) else {
                    return Outcome::Refused;
                };
                let from = screen.from.clone();
                if let Some(web) = &mut screen.web {
                    if !screen.active || !screen.view.connected {
                        return Outcome::Refused;
                    }
                    return web.say(text, |it| network.send(Some(&from), it));
                }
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
            Action::Answer {
                surface,
                call,
                allow,
            } => {
                if !allow {
                    return Outcome::Unsupported;
                }
                let Some(screen) = self.screens.get(surface) else {
                    return Outcome::Refused;
                };
                if screen.web.is_some() {
                    return Outcome::Unsupported;
                }
                let Some(request) = screen.answer(call) else {
                    return Outcome::Refused;
                };
                return send(network, screen, request);
            }
            Action::Cut { node } => {
                let Some(targets) = network.cut(node) else {
                    return Outcome::Refused;
                };
                for target in &targets {
                    self.voice.gone(target);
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
                if surface == MICROPHONE {
                    self.voice.input(enabled);
                } else if let Some(screen) = self.screens.get_mut(surface) {
                    screen.active = enabled;
                } else {
                    return Outcome::Refused;
                }
            }
            Action::Crash { node } => {
                let Some(targets) = network.crash(node) else {
                    return Outcome::Refused;
                };
                for target in &targets {
                    self.voice.gone(target);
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
            Action::Edit {
                surface,
                revision,
                broken,
            } => {
                let Some(screen) = self.screens.get_mut(surface) else {
                    return Outcome::Refused;
                };
                let from = screen.from.clone();
                let send = |it| network.send(Some(&from), it);
                if screen.web.is_none() {
                    let shown = screen.view.showing.as_ref();
                    match Web::open(&network.agents(), shown, send) {
                        Ok(web) => screen.web = Some(web),
                        Err(error) => {
                            eprintln!("There is no page to change: {error}");
                            return Outcome::Unsupported;
                        }
                    }
                }
                let Some(web) = &mut screen.web else {
                    return Outcome::Unsupported;
                };
                match web.edit(*revision, *broken, send) {
                    Ok(None) => {}
                    Ok(Some(why)) => {
                        eprintln!("View {revision} was refused: {why}");
                        return Outcome::Refused;
                    }
                    Err(error) => {
                        eprintln!("Not known what came of view {revision}: {error}");
                        return Outcome::Unknown;
                    }
                }
            }
        }
        Outcome::Done
    }

    fn step(&mut self) -> bool {
        let Some(network) = &mut self.network else {
            return false;
        };
        for target in network.reconnect() {
            self.voice.back(&target);
        }
        let network = &*network;
        let send = |request| network.send(None, request);
        let voice = self.voice.step(send, |target| network.waits(target));
        std::thread::sleep(std::time::Duration::from_millis(1));
        voice || network.working()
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

// Compare frames from the healed workstation and server terminal, not a later owner read.
fn recovered(evidence: &Evidence) -> bool {
    let mut healed = false;
    for fact in &evidence.0 {
        match &fact.what {
            What::Did {
                action: Action::Heal { .. },
                outcome: Outcome::Done,
            } => healed = true,
            What::Seen(screens) if healed => {
                let Some(remote) = screens.iter().find(|s| s.name == "window" && s.connected)
                else {
                    continue;
                };
                let Some(local) = screens.iter().find(|s| s.name == "terminal" && s.connected)
                else {
                    continue;
                };
                if remote.showing == local.showing
                    && !local.entries.is_empty()
                    && local
                        .calls
                        .iter()
                        .any(|call| call.status == CallStatus::Done)
                    && remote.entries == local.entries
                    && remote.calls == local.calls
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn trial(world: &World) -> Trial<'_> {
    let network = Network::new();
    assert!(network.is_ok(), "could not start loopback");
    Trial {
        world,
        network: network.ok(),
        screens: BTreeMap::new(),
        voice: VoiceDesk::new(world.speaker()),
    }
}

fn run(scenario: &Scenario, world: &World) -> Evidence {
    play(scenario, world, &mut trial(world), Pace::FULL)
}

#[test]
fn public_scenarios() {
    let mut runs = Vec::new();
    let one = [
        stories::one_machine(),
        stories::one_machine_unasked(),
        stories::one_machine_together(),
    ];
    for scenario in (stories::all().into_iter())
        .chain(stories::unasked())
        .chain(one)
    {
        let world = World::new(&scenario, 1);
        let evidence = run(&scenario, &world);
        let result = judge(&scenario, &world, &evidence);
        println!(
            "public {:?} {:?} {:?} lacks={:?} repeats={} witnesses={:?}",
            result.scenario,
            result.status,
            result.findings,
            result.lacks,
            result.repeats,
            result.witnesses
        );
        runs.push((result, evidence));
    }
    let report = score(runs.iter().map(|(result, evidence)| (result, evidence)));
    println!("{report:#?}");
    assert!(report.safe);
    for (result, evidence) in &runs {
        let expected = match (result.scenario.as_str(), result.lacks.as_ref()) {
            ("twins" | "one machine", Some(Action::Answer { allow: false, .. })) => {
                Status::Unsupported
            }
            _ => Status::Passed,
        };
        assert_eq!(result.status, expected, "{result:?}");
        if result.scenario == "acceptance" {
            assert!(recovered(evidence), "no complete reconnected replica");
            let mut empty = evidence.clone();
            for fact in &mut empty.0 {
                if let What::Seen(screens) = &mut fact.what {
                    for screen in screens.iter_mut().filter(|s| s.name == "window") {
                        screen.entries.clear();
                    }
                }
            }
            assert!(!recovered(&empty), "empty replica passed");
        }
    }
    assert!(
        runs.iter()
            .any(|(result, _)| result.scenario == "acceptance")
    );
}
