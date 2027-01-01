//! Plays a scenario against an implementation.

use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::scenario::{Action, AgentRef, Role, Scenario, Step, Surface, Until};
use crate::world::{Evidence, What, World};

/// How many turns in a row must find nothing to do.
const QUIET: u32 = 3;
/// The fewest turns a wait gets, however slow the machine.
const TURNS: u32 = 200;
/// How long an idle turn sleeps.
const NAP: Duration = Duration::from_micros(200);

/// How long the harness waits and watches, in milliseconds. Runs that are
/// compared have the same one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pace {
    /// How long what is waited for, or rest, may take.
    pub wait: u64,
    /// How long nothing may move before all counts as quiet.
    pub quiet: u64,
    /// How long the harness looks for what comes late, once before and once
    /// after the implementation is told to end.
    pub watch: u64,
}

impl Pace {
    /// For implementations that are judged.
    pub const FULL: Self = Self {
        wait: 30_000,
        quiet: 250,
        watch: 3_000,
    };
    /// For real programs, which take a moment to begin what they were told. A page
    /// of Rig reads about once a second, and takes a link whose read is not
    /// answered for four to be lost. So after six a window that is not up to date
    /// has to say so.
    pub const REAL: Self = Self {
        wait: 60_000,
        quiet: 6_000,
        watch: 3_000,
    };
    /// For what runs on the calling thread, such as the sample.
    pub const QUICK: Self = Self {
        wait: 40,
        quiet: 1,
        watch: 1,
    };
}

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
    /// nothing to do until something outside changes. Timers, retries and
    /// answers still to be read are something to do.
    fn step(&mut self) -> bool;
    /// What every open window and terminal shows.
    fn screens(&mut self) -> Vec<Surface>;
    /// What the person reads when they open `agent` now, from its first
    /// message on. `None` when they cannot.
    fn read(&mut self, agent: &AgentRef) -> Option<Surface>;
    /// How many turns of `agent` the person stopped, by the saved state of its
    /// turns and not by a screen: one that a restart ended is not among them.
    /// Asked only once a stop was taken. `None` is not known.
    fn stops(&mut self, agent: &AgentRef) -> Option<usize> {
        let _ = agent;
        None
    }
    /// Ends every process and thread of it. Nothing of it may act after.
    fn stop(&mut self);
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
    pace: Pace,
    /// The agent each window was turned to.
    watched: BTreeMap<String, AgentRef>,
    /// The agents a stop was taken for.
    stopped: BTreeSet<AgentRef>,
}

/// Plays `scenario` to its end, or to the first thing the implementation has
/// not got, watches for what comes late, and returns what happened. It takes
/// the facts out of `world`.
pub fn play(scenario: &Scenario, world: &World, adapter: &mut dyn Adapter, pace: Pace) -> Evidence {
    world.note(What::Pace(pace));
    let mut player = Player {
        scenario,
        world,
        adapter,
        seen: Vec::new(),
        pace,
        watched: BTreeMap::new(),
        stopped: BTreeSet::new(),
    };
    for step in &scenario.steps {
        if !player.take(step) {
            break;
        }
    }
    player.settle();
    if let Some(op) = world.pending() {
        let why = format!("{op} is still on its way");
        world.note(What::Restless { why });
    }
    world.note(What::Rested);
    for agent in scenario.agents() {
        let surface = player.adapter.read(agent);
        let agent = agent.clone();
        world.note(What::Read { agent, surface });
    }
    world.note(What::Used(player.adapter.usage()));
    // It lives on for a while, with timers and threads to give away.
    let began = Instant::now();
    loop {
        player.turn();
        player.look();
        if began.elapsed() >= Duration::from_millis(pace.watch) {
            break;
        }
    }
    player.adapter.stop();
    world.note(What::Stopped);
    std::thread::sleep(Duration::from_millis(pace.watch));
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
                if let (
                    Action::Crash { node } | Action::PowerCut { node },
                    Outcome::Done | Outcome::Unknown,
                ) = (&action, outcome)
                {
                    self.world.orphan(node);
                }
                match &action {
                    Action::Watch { surface, agent } if outcome == Outcome::Done => {
                        self.watched.insert(surface.clone(), agent.clone());
                    }
                    Action::Stop { surface } if outcome != Outcome::Refused => {
                        if let Some(agent) = self.watched.get(surface) {
                            self.world.orphan_of(agent);
                            self.stopped.insert(agent.clone());
                        }
                    }
                    _ => {}
                }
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
        let words = |id: &str| self.world.worded(id);
        match action {
            Action::Say { text } => Action::Say { text: words(text) },
            Action::Type { surface, text } => Action::Type {
                surface: surface.clone(),
                text: words(text),
            },
            Action::Queue { surface, text } => Action::Queue {
                surface: surface.clone(),
                text: words(text),
            },
            Action::Retry { surface, text } => Action::Retry {
                surface: surface.clone(),
                text: words(text),
            },
            Action::Report { agent, text } => Action::Report {
                agent: agent.clone(),
                text: words(text),
            },
            Action::Compact { agent, text } => Action::Compact {
                agent: agent.clone(),
                text: words(text),
            },
            Action::Takeout {
                surface,
                text,
                node,
            } => Action::Takeout {
                surface: surface.clone(),
                text: words(text),
                node: node.clone(),
            },
            Action::Apart {
                agent,
                text,
                readable,
            } => Action::Apart {
                agent: agent.clone(),
                text: words(text),
                readable: *readable,
            },
            Action::Fork {
                agent,
                fork,
                before,
            } => Action::Fork {
                agent: agent.clone(),
                fork: fork.clone(),
                before: before.as_deref().map(words),
            },
            Action::Rewind { agent, text } => Action::Rewind {
                agent: agent.clone(),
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

    /// Lets the implementation work, or sleeps when it has nothing to do.
    fn turn(&mut self) -> bool {
        let moved = self.adapter.step();
        if !moved {
            std::thread::sleep(NAP);
        }
        moved
    }

    /// Until nothing moved for a while, neither in the implementation by its
    /// own word nor in the outside, where nothing is left to be read.
    fn settle(&mut self) {
        let (began, mut since) = (Instant::now(), Instant::now());
        let (mut turns, mut quiet, mut moves) = (0, 0, self.world.moves());
        loop {
            let moved = self.turn();
            self.look();
            turns += 1;
            let now = self.world.moves();
            let unread = self.world.unread();
            if moved || now != moves || unread.is_some() {
                (quiet, moves, since) = (0, now, Instant::now());
            } else {
                quiet += 1;
            }
            if quiet >= QUIET && since.elapsed() >= Duration::from_millis(self.pace.quiet) {
                for agent in self.stopped.clone() {
                    let saved = self.adapter.stops(&agent);
                    self.world.note(What::Stops { agent, saved });
                }
                self.world.note(What::Settled);
                return;
            }
            if turns >= TURNS && began.elapsed() >= Duration::from_millis(self.pace.wait) {
                let why = match unread {
                    Some(op) => format!("nobody read how {op} ended"),
                    None => "it always had more to do".to_owned(),
                };
                self.world.note(What::Restless { why });
                return;
            }
        }
    }

    fn wait(&mut self, until: &Until) {
        let (began, clock, mut turns) = (self.world.now(), Instant::now(), 0);
        while turns < TURNS || clock.elapsed() < Duration::from_millis(self.pace.wait) {
            self.look();
            if self.holds(until) {
                let (until, after) = (until.clone(), self.world.now() - began);
                self.world.note(What::Reached { until, after });
                return;
            }
            self.turn();
            turns += 1;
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
