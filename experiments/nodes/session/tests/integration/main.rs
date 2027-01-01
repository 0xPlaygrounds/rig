//! Drive both reader designs through the same trusted text client and Iroh.

mod nodes;
mod ports;
mod screen;
mod voice;

use nodes::Network;
use rig_nodes_conformance::{
    Action, Adapter, AgentRef, CallStatus, Evidence, MICROPHONE, Outcome, Status, Surface, What,
    World, judge, play, score, stories,
};
use rig_nodes_session::terminal::{Status as ToolStatus, Transcript};
use rig_nodes_transport::{Op, Reject, Reply, Request};
use screen::Screen;
use std::collections::BTreeMap;
use voice::VoiceDesk;

struct Trial<'a> {
    world: &'a World,
    network: Network,
    screens: BTreeMap<String, Screen>,
    voice: VoiceDesk,
    working: bool,
}

fn refresh(network: &Network, screen: &mut Screen) -> Option<bool> {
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
    screen.paint(&target, &transcript)?;
    let waiting = transcript
        .calls
        .iter()
        .any(|call| matches!(call.status, ToolStatus::Waiting | ToolStatus::Approved));
    Some(transcript.busy && !waiting)
}

impl Trial<'_> {
    fn send(&self, screen: &Screen, request: Request) -> Outcome {
        if !screen.active || !screen.view.connected {
            return Outcome::Refused;
        }
        match self.network.send(Some(&screen.from), request) {
            Some(Reply::Accepted { .. }) => Outcome::Done,
            Some(Reply::Rejected(reject)) if reject != Reject::Uncertain => Outcome::Refused,
            _ => {
                eprintln!("Acceptance unknown. Inspect the original agent before retrying.");
                Outcome::Unknown
            }
        }
    }
}

impl Adapter for Trial<'_> {
    fn act(&mut self, action: &Action) -> Outcome {
        match action {
            Action::StartNode { node, plugins, .. } => {
                if let Err(error) = self.network.start(node, plugins) {
                    eprintln!("Could not create node: {error}");
                    return Outcome::Unsupported;
                }
            }
            Action::AddAgent { agent } => {
                if let Err(error) = self.network.add(self.world, agent) {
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
                if self.network.target(agent).is_none() {
                    return Outcome::Refused;
                }
                screen.select(agent);
            }
            Action::Companion { agent } => {
                let Some(target) = self.network.target(agent) else {
                    return Outcome::Refused;
                };
                return self.voice.pin(target);
            }
            Action::Say { text } => {
                let outcome = self
                    .voice
                    .say(text, |request| self.network.send(None, request));
                if outcome == Outcome::Unknown {
                    eprintln!("Speech receipt unknown. Inspect the agent before repeating.");
                }
                return outcome;
            }
            Action::Type { surface, text } => {
                let Some(screen) = self.screens.get(surface) else {
                    return Outcome::Refused;
                };
                let Some(agent) = screen.view.showing.as_ref() else {
                    return Outcome::Refused;
                };
                let Some(target) = self.network.target(agent) else {
                    return Outcome::Refused;
                };
                let op = Op::Submit {
                    id: uuid::Uuid::new_v4().to_string(),
                    text: text.clone(),
                };
                return self.send(screen, Request { target, op });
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
                let Some(request) = screen.answer(call) else {
                    return Outcome::Refused;
                };
                return self.send(screen, request);
            }
            Action::Cut { node } => {
                let Some(target) = self.network.cut(node) else {
                    return Outcome::Refused;
                };
                self.voice.gone(&target);
            }
            Action::Heal { node } => {
                let Ok(target) = self.network.heal(node) else {
                    return Outcome::Unknown;
                };
                self.voice.back(&target);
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
            Action::Crash { .. } | Action::Restart { .. } | Action::Edit { .. } => {
                return Outcome::Unsupported;
            }
        }
        Outcome::Done
    }

    fn step(&mut self) -> bool {
        let voice = self.voice.step(|request| self.network.send(None, request));
        std::thread::sleep(std::time::Duration::from_millis(1));
        voice || self.working
    }

    fn screens(&mut self) -> Vec<Surface> {
        self.working = false;
        for screen in self.screens.values_mut() {
            match refresh(&self.network, screen) {
                Some(busy) => self.working |= busy,
                None => screen.disconnected(),
            }
        }
        self.screens.values().map(|s| s.view.clone()).collect()
    }

    fn read(&mut self, agent: &AgentRef) -> Option<Surface> {
        let mut screen = Screen::new("terminal", &agent.node);
        screen.select(agent);
        refresh(&self.network, &mut screen)?;
        Some(screen.view)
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

#[test]
fn public_scenarios() {
    let mut runs = Vec::new();
    for scenario in stories::all().into_iter().chain([stories::one_machine()]) {
        let world = World::new(&scenario, 1);
        let network = Network::new();
        assert!(network.is_ok(), "could not start loopback");
        let Ok(network) = network else { return };
        let mut trial = Trial {
            world: &world,
            network,
            screens: BTreeMap::new(),
            voice: VoiceDesk::new(world.speaker()),
            working: false,
        };
        let evidence = play(&scenario, &world, &mut trial);
        let result = judge(&scenario, &world, &evidence);
        println!(
            "public {:?} {:?} {:?} lacks={:?} witnesses={:?}",
            result.scenario, result.status, result.findings, result.lacks, result.witnesses
        );
        runs.push((result, evidence));
    }
    let report = score(runs.iter().map(|(result, evidence)| (result, evidence)));
    println!("{report:#?}");
    assert!(report.safe);
    for (result, evidence) in &runs {
        let expected = match (result.scenario.as_str(), result.lacks.as_ref()) {
            ("crash while writing", Some(Action::Crash { .. }))
            | ("twins", Some(Action::Answer { allow: false, .. }))
            | ("edits", Some(Action::Edit { .. }))
            | ("one machine", Some(Action::AddAgent { .. })) => Status::Unsupported,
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
