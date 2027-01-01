//! Plays on real programs. A [`Driver`] does what a person does and gives the
//! text of each window. [`Real`] makes the [`Adapter`] of it: every word of a
//! run has a token of its own, so the text alone says what is there, in what
//! order and how often. The driver never says what its text means.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use crate::judge::has_token;
use crate::play::{Adapter, Outcome};
use crate::scenario::{Action, AgentRef, CallStatus, CallView, Entry, Role, Step, Surface};
use crate::world::World;

/// How often a window is looked at while something is waited for.
const BEAT: Duration = Duration::from_millis(1);

/// What a window shows now, as drawn.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Window {
    pub name: String,
    /// The agent its person turned it to.
    pub agent: AgentRef,
    /// Each piece of text in its order, with nothing left out.
    pub text: Vec<String>,
    /// The revision of the page that draws it, and those tried apart so far. 0
    /// and none for a window nobody can change.
    pub revision: u64,
    pub rehearsed: Vec<u64>,
}

/// What came of an action, as far as the driver can know.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Acted {
    /// The keys were pressed or the command ran. What the product made of it
    /// is seen in its windows.
    Did,
    /// The product refused, and not in a window: a command failed.
    Refused,
    /// The product has no way to do this.
    Lacks,
}

/// Works real programs as a person and the world around them do.
pub trait Driver {
    fn act(&mut self, action: &Action) -> Acted;
    /// Whether an agent is at work on any machine, as the product says.
    fn working(&mut self) -> bool;
    /// What each open window shows that was turned to an agent.
    fn windows(&mut self) -> Vec<Window>;
    /// The agent from its first message on, all its pages in one.
    fn whole(&mut self, agent: &AgentRef) -> Option<Window>;
    /// How many turns the person stopped, by the saved turns on the disk.
    fn stops(&mut self, agent: &AgentRef) -> Option<usize>;
    /// Ends every program.
    fn stop(&mut self);
}

/// The product's own words. What is in no list is not clear, and never good.
#[derive(Clone, Copy, Debug)]
pub struct Words {
    /// A window that is not up to date.
    pub stale: &'static [&'static str],
    /// A message that was refused, on its way, or that nobody knows of.
    pub refused: &'static [&'static str],
    pub pending: &'static [&'static str],
    pub unknown: &'static [&'static str],
    /// How a call stands. One with its result below it is done.
    pub waiting: &'static [&'static str],
    pub running: &'static [&'static str],
    pub failed: &'static [&'static str],
    pub not_run: &'static [&'static str],
    pub uncertain: &'static [&'static str],
}

impl Words {
    /// Those of Rig's terminal and of its page.
    pub const RIG: Self = Self {
        stale: &["not up to date", "not reachable"],
        refused: &["refused ("],
        pending: &["sending"],
        unknown: &["unknown ("],
        waiting: &["has not started:", "· held"],
        running: &["running:", "· running"],
        failed: &["failed:", "· failed", "· exit "],
        not_run: &["refused, did not run:", "· stopped before it ran"],
        uncertain: &[
            "not known whether this happened:",
            "effect is uncertain",
            "may have partly run",
        ],
    };
}

fn says(text: &str, words: &[&str]) -> bool {
    words.iter().any(|word| text.contains(word))
}

/// What a token stands for.
enum Kind {
    By(Role),
    /// The payload of the call at this place, and its operation.
    Call(String),
    /// What an operation gave.
    Result(String),
}

/// A [`Driver`] as the judge needs it.
pub struct Real<D> {
    driver: D,
    words: Words,
    /// How long a window may take to show what became of an action.
    patience: Duration,
    tokens: Vec<(String, Kind)>,
    watched: BTreeMap<String, AgentRef>,
    companion: Option<AgentRef>,
}

impl<D: Driver> Real<D> {
    pub fn new(world: &World, driver: D, words: Words, patience: Duration) -> Self {
        let story = world.scenario();
        let mut by = BTreeMap::new();
        for step in &story.steps {
            match step {
                Step::Do(Action::Report { text, .. }) => by.insert(text.clone(), Role::Report),
                Step::Do(Action::Compact { text, .. }) => by.insert(text.clone(), Role::System),
                _ => None,
            };
        }
        let mut tokens = Vec::new();
        for (id, exchange) in &story.exchanges {
            let role = by.get(id).copied().unwrap_or(Role::User);
            tokens.push((world.said(id), Kind::By(role)));
            let words = (0..exchange.words).map(|at| world.word(id, at));
            tokens.extend(words.map(|word| (word, Kind::By(Role::Assistant))));
            for (at, call) in exchange.calls.iter().enumerate() {
                if call.same.is_none() {
                    let payload = world.payload(&format!("{id}.{at}"));
                    tokens.push((payload, Kind::Call(call.op.clone())));
                }
                tokens.push((world.result(&call.op), Kind::Result(call.op.clone())));
            }
        }
        tokens.sort_by(|(a, _), (b, _)| a.cmp(b));
        tokens.dedup_by(|(a, _), (b, _)| a == b);
        Self {
            driver,
            words,
            patience,
            tokens,
            watched: BTreeMap::new(),
            companion: None,
        }
    }

    /// The tokens in `text`, in order.
    fn known(&self, text: &str) -> Vec<(usize, &str, &Kind)> {
        if !has_token(text) {
            return Vec::new();
        }
        let all = self.tokens.iter();
        let all = all.filter_map(|(token, kind)| Some((text.find(token)?, token.as_str(), kind)));
        let mut all: Vec<_> = all.collect();
        all.sort_by_key(|(at, ..)| *at);
        all
    }

    /// The messages in a piece of text. One that holds words of both sides, as
    /// where a page joins them, is taken apart between them.
    fn entries(&self, text: &str) -> Vec<Entry> {
        let mut found = Vec::new();
        for (at, _, kind) in self.known(text) {
            let role = match kind {
                Kind::By(role) => *role,
                Kind::Result(_) => Role::Tool,
                // A call is no message.
                Kind::Call(_) => return Vec::new(),
            };
            match found.last() {
                Some((_, last)) if *last == role => {}
                None => found.push((0, role)),
                Some(_) => found.push((at, role)),
            }
        }
        if found.is_empty() {
            found.push((0, Role::System));
        }
        let ends = found.iter().skip(1).map(|(at, _)| *at);
        let ends = ends.chain([text.len()]).collect::<Vec<_>>();
        let parts = found.iter().zip(ends);
        let parts = parts.map(|((from, role), to)| Entry {
            role: *role,
            text: text.get(*from..to).unwrap_or_default().to_owned(),
        });
        parts.collect()
    }

    /// How the call in the first of `text` stands, by what follows it.
    fn status(&self, op: &str, text: &[String]) -> CallStatus {
        // Up to the next message or call.
        let more = |piece: &String| {
            let mut known = self.known(piece).into_iter();
            known.all(|(_, _, kind)| matches!(kind, Kind::Result(_)))
        };
        let rest = text.iter().skip(1).take_while(|piece| more(piece));
        let own: Vec<&String> = text.iter().take(1).chain(rest).collect();
        let words = |words: &[&str]| own.iter().any(|piece| says(piece, words));
        let result = |piece: &String| {
            let known = self.known(piece).into_iter();
            let mut known = known.map(|(_, _, kind)| kind);
            known.any(|kind| matches!(kind, Kind::Result(of) if of == op))
        };
        // That of a call in the background comes later, as a message. Another
        // call of the same operation can have one too, so only then.
        let came = own.iter().any(|piece| result(piece))
            || words(self.words.running) && text.iter().any(result);
        if words(self.words.uncertain) {
            CallStatus::Uncertain
        } else if words(self.words.not_run) {
            CallStatus::Refused
        } else if words(self.words.failed) {
            CallStatus::Failed
        } else if came {
            CallStatus::Done
        } else if words(self.words.running) {
            CallStatus::Running
        } else if words(self.words.waiting) {
            CallStatus::Waiting
        } else {
            CallStatus::Unclear
        }
    }

    fn surface(&self, window: Window) -> Surface {
        let Window {
            name,
            agent,
            text,
            revision,
            rehearsed,
        } = window;
        let mut calls = Vec::new();
        for (at, piece) in text.iter().enumerate() {
            for (_, token, kind) in self.known(piece) {
                if let Kind::Call(op) = kind {
                    calls.push(CallView {
                        payload: token.to_owned(),
                        op: op.clone(),
                        status: self.status(op, text.get(at..).unwrap_or_default()),
                    });
                }
            }
        }
        Surface {
            name,
            showing: Some(agent),
            connected: !text.iter().any(|piece| says(piece, self.words.stale)),
            entries: text.iter().flat_map(|piece| self.entries(piece)).collect(),
            calls,
            questions: Vec::new(),
            revision,
            rehearsed,
            visible: text,
        }
    }

    /// The text of the window `name`, or of `agent` where no window is meant.
    fn shown(&mut self, at: Result<&str, &AgentRef>) -> Option<Window> {
        match at {
            Ok(name) => {
                let mut windows = self.driver.windows().into_iter();
                windows.find(|window| window.name == name)
            }
            Err(agent) => self.driver.whole(agent),
        }
    }

    /// How often the window says that a message was refused.
    fn refusals(&mut self, at: Result<&str, &AgentRef>) -> usize {
        let words = self.words.refused;
        let text = self.shown(at).map(|window| window.text).unwrap_or_default();
        text.iter().filter(|piece| says(piece, words)).count()
    }

    /// Looks until `over` says what came of it, or nobody knows.
    fn until(&mut self, mut over: impl FnMut(&mut Self) -> Option<Outcome>) -> Outcome {
        let began = Instant::now();
        loop {
            if let Some(outcome) = over(self) {
                return outcome;
            }
            if began.elapsed() >= self.patience {
                return Outcome::Unknown;
            }
            std::thread::sleep(BEAT);
        }
    }

    /// Sends `text`. It is taken once it is among the messages.
    fn sends(&mut self, action: &Action, at: Result<&str, &AgentRef>, text: &str) -> Outcome {
        let before = self.refusals(at);
        match self.driver.act(action) {
            Acted::Lacks => return Outcome::Unsupported,
            Acted::Refused => return Outcome::Refused,
            Acted::Did => {}
        }
        let known = self.known(text);
        let Some(token) = known.first().map(|(_, token, _)| (*token).to_owned()) else {
            return Outcome::Unknown;
        };
        let words = self.words;
        self.until(|this| {
            let text = this.shown(at)?.text;
            let mut with = text.iter().filter(|piece| piece.contains(&token));
            if with.any(|it| {
                ![words.pending, words.unknown, words.refused]
                    .iter()
                    .any(|w| says(it, w))
            }) {
                return Some(Outcome::Done);
            }
            (this.refusals(at) > before).then_some(Outcome::Refused)
        })
    }
}

impl<D: Driver> Adapter for Real<D> {
    fn act(&mut self, action: &Action) -> Outcome {
        match action {
            Action::Type { surface, text }
            | Action::Queue { surface, text }
            | Action::Retry { surface, text } => self.sends(action, Ok(surface), text),
            Action::Say { text } => match self.companion.clone() {
                Some(agent) => self.sends(action, Err(&agent), text),
                None => Outcome::Refused,
            },
            Action::Stop { surface } => {
                let Some(agent) = self.watched.get(surface).cloned() else {
                    return Outcome::Refused;
                };
                let (stops, before) = (self.driver.stops(&agent), self.refusals(Ok(surface)));
                match self.driver.act(action) {
                    Acted::Lacks => return Outcome::Unsupported,
                    Acted::Refused => return Outcome::Refused,
                    Acted::Did => {}
                }
                self.until(|this| {
                    if this.driver.stops(&agent) > stops {
                        return Some(Outcome::Done);
                    }
                    (this.refusals(Ok(surface)) > before).then_some(Outcome::Refused)
                })
            }
            Action::Edit {
                surface, revision, ..
            } => match self.driver.act(action) {
                Acted::Lacks => Outcome::Unsupported,
                Acted::Refused => Outcome::Refused,
                Acted::Did => self.until(|this| {
                    let window = this.shown(Ok(surface))?;
                    (window.revision == *revision).then_some(Outcome::Done)
                }),
            },
            // Nobody reads a question off the text yet.
            Action::Answer { .. } => Outcome::Unsupported,
            _ => match self.driver.act(action) {
                Acted::Lacks => Outcome::Unsupported,
                Acted::Refused => Outcome::Refused,
                Acted::Did => {
                    match action {
                        Action::Watch { surface, agent } => {
                            self.watched.insert(surface.clone(), agent.clone());
                        }
                        Action::Companion { agent } => self.companion = Some(agent.clone()),
                        _ => {}
                    }
                    Outcome::Done
                }
            },
        }
    }

    fn step(&mut self) -> bool {
        self.driver.working()
    }

    fn screens(&mut self) -> Vec<Surface> {
        let windows = self.driver.windows().into_iter();
        windows.map(|window| self.surface(window)).collect()
    }

    fn read(&mut self, agent: &AgentRef) -> Option<Surface> {
        let window = self.driver.whole(agent)?;
        Some(self.surface(window))
    }

    fn stops(&mut self, agent: &AgentRef) -> Option<usize> {
        self.driver.stops(agent)
    }

    fn stop(&mut self) {
        self.driver.stop();
    }
}
