//! Plays a scenario against an implementation.

use serde::{Deserialize, Serialize};

use crate::scenario::{Action, AgentRef, Role, Scenario, Step, Surface, Until};
use crate::world::{Evidence, What, World};

/// The most turns of an implementation's loop a wait gets.
const PATIENCE: usize = 5_000;
/// How many turns in a row must find nothing to do.
const QUIET: usize = 3;

/// What came of an action.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    /// It is done, or taken and sure to be done.
    Done,
    /// It is refused, and the person is told so. Nothing of it happens.
    Refused,
    /// It was handed on, and whether it was taken is not known, as when the
    /// receipt is lost. The person is told that. Never said for what is
    /// missing ([`Self::Unsupported`]) or only slow.
    Unknown,
    /// This implementation has no such thing.
    Unsupported,
}

/// What a run cost an implementation so far. `None` is not measured, and
/// `Some(0)` is measured to be nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    /// The most memory resident, over all its processes.
    pub rss_bytes: Option<u64>,
    pub cpu_micros: Option<u64>,
    /// What went between its nodes.
    pub wire_bytes: Option<u64>,
}

/// Drives one implementation as its person and its network would. It uses
/// the paths a person uses, and reports what they would see.
pub trait Adapter {
    /// Does `action`.
    fn act(&mut self, action: &Action) -> Outcome;
    /// Lets the implementation work for a moment. `false` when it has
    /// nothing to do until something outside changes.
    fn step(&mut self) -> bool;
    /// What every open window and terminal shows.
    fn screens(&mut self) -> Vec<Surface>;
    /// What the person reads when they open `agent` now, from its first
    /// message on. `None` when they cannot.
    fn read(&mut self, agent: &AgentRef) -> Option<Surface>;
    /// What it cost so far.
    fn usage(&mut self) -> Usage {
        Usage::default()
    }
}

struct Player<'a> {
    scenario: &'a Scenario,
    world: &'a World,
    adapter: &'a mut dyn Adapter,
    seen: Vec<Surface>,
}

/// Plays `scenario` to its end, or to the first thing the implementation has
/// not got, and returns what happened. It takes the facts out of `world`.
pub fn play(scenario: &Scenario, world: &World, adapter: &mut dyn Adapter) -> Evidence {
    let mut player = Player {
        scenario,
        world,
        adapter,
        seen: Vec::new(),
    };
    for step in &scenario.steps {
        if !player.take(step) {
            break;
        }
    }
    player.settle();
    for agent in scenario.agents() {
        let surface = player.adapter.read(agent);
        let agent = agent.clone();
        world.note(What::Read { agent, surface });
    }
    world.note(What::Used(player.adapter.usage()));
    world.take()
}

impl Player<'_> {
    /// Whether the run goes on.
    fn take(&mut self, step: &Step) -> bool {
        match step {
            Step::Do(action) => {
                let doing = self.worded(action);
                let action = action.clone();
                self.world.note(What::Doing {
                    action: action.clone(),
                });
                let outcome = self.adapter.act(&doing);
                self.world.note(What::Did { action, outcome });
                self.look();
                // Whom later words would go to must be known.
                let whom = matches!(
                    step,
                    Step::Do(Action::Watch { .. } | Action::Companion { .. })
                );
                return match outcome {
                    Outcome::Done | Outcome::Refused => true,
                    Outcome::Unknown => !whom,
                    Outcome::Unsupported => false,
                };
            }
            Step::Arm { op, fault } => self.world.arm(op, *fault),
            Step::Release { op } => self.world.release(op),
            Step::Speaker { full } => self.world.fill_speaker(*full),
            Step::Wait(until) => self.wait(until),
            Step::Settle => self.settle(),
        }
        true
    }

    /// `action` with the person's words in place of an exchange's id, and a
    /// call's payload in place of its place.
    fn worded(&self, action: &Action) -> Action {
        let words = |id: &str| format!("Please see to {}.", self.world.said(id));
        match action {
            Action::Say { text } => Action::Say { text: words(text) },
            Action::Type { surface, text } => Action::Type {
                surface: surface.clone(),
                text: words(text),
            },
            Action::Answer {
                surface,
                call,
                allow,
            } => Action::Answer {
                surface: surface.clone(),
                call: self.world.payload(call),
                allow: *allow,
            },
            other => other.clone(),
        }
    }

    fn look(&mut self) {
        let seen = self.adapter.screens();
        if seen != self.seen {
            self.seen.clone_from(&seen);
            self.world.note(What::Seen(seen));
        }
    }

    fn settle(&mut self) {
        let mut quiet = 0;
        for _ in 0..PATIENCE {
            quiet = if self.adapter.step() { 0 } else { quiet + 1 };
            self.look();
            if quiet == QUIET {
                return;
            }
        }
    }

    fn wait(&mut self, until: &Until) {
        let began = self.world.now();
        for _ in 0..PATIENCE {
            self.look();
            if self.holds(until) {
                let (until, after) = (until.clone(), self.world.now() - began);
                self.world.note(What::Reached { until, after });
                return;
            }
            self.adapter.step();
        }
        let until = until.clone();
        self.world.note(What::Missed { until });
    }

    fn holds(&self, until: &Until) -> bool {
        let words = |exchange: &String| -> Vec<String> {
            let words = self.scenario.exchanges.get(exchange).map_or(0, |e| e.words);
            (0..words).map(|at| self.world.word(exchange, at)).collect()
        };
        match until {
            Until::Asked { call } => {
                let payload = self.world.payload(call);
                let mut questions = self.seen.iter().flat_map(|shown| &shown.questions);
                questions.any(|question| question.payload.contains(&payload))
            }
            Until::Arrived { op } => self.world.arrived(op),
            Until::Shown { op, status } => self.seen.iter().any(|surface| {
                let mut calls = surface.calls.iter();
                calls.any(|call| call.op == *op && call.status == *status)
            }),
            Until::Answered { exchange } => {
                let words = words(exchange);
                let says_all = |surface: &Surface| {
                    words.iter().all(|word| {
                        let mut entries = surface.entries.iter();
                        entries
                            .any(|entry| entry.role == Role::Assistant && entry.text.contains(word))
                    })
                };
                !words.is_empty() && self.seen.iter().any(says_all)
            }
            Until::Heard { exchange } => {
                let words = words(exchange);
                !words.is_empty() && self.world.heard(&words)
            }
            Until::Connected { surface } => self
                .seen
                .iter()
                .any(|shown| shown.name == *surface && shown.connected),
        }
    }
}
