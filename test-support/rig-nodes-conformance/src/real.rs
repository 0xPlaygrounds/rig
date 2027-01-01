//! Plays on real programs. A [`Driver`] does what a person does and gives the
//! text of each window. [`Real`] makes the [`Adapter`] of it: every word of a
//! run has a token of its own, so the text alone says what is there, in what
//! order and how often. The driver never says what its text means.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::{Duration, Instant};

use rig_core::conversation::{StopCause, TurnEnd};
use rig_memory::{DirStore, read_conversation};
use serde::{Deserialize, Serialize};

use crate::judge::{Judgement, has_token, judge};
use crate::play::{Adapter, Outcome, Pace, play};
use crate::scenario::{
    Action, AgentRef, CallStatus, CallView, Entry, Role, Scenario, Step, Surface,
};
use crate::world::{Evidence, What, World};

/// How often a window is looked at while something is waited for.
const BEAT: Duration = Duration::from_millis(1);

/// What a window shows now, as drawn.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Window {
    pub name: String,
    /// The agent its person turned it to.
    pub agent: AgentRef,
    /// Each piece of text in its order, with nothing left out.
    pub text: Vec<String>,
    /// The revision of the page that draws it, and those tried apart so far. 0
    /// and none for a window nobody can change.
    #[serde(default)]
    pub revision: u64,
    #[serde(default)]
    pub rehearsed: Vec<u64>,
}

/// What came of an action, as far as the driver can know.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Acted {
    /// The keys were pressed or the command ran. What the product made of it
    /// is seen in its windows.
    Did,
    /// The product refused, and not in a window: a command failed.
    Refused,
    /// The product has no way to do this, and why.
    Lacks(String),
    /// The driver itself failed, as where a program did not start or nothing
    /// came in time. It says nothing of the product, and the run is incomplete.
    Failed(String),
}

/// Works real programs as a person and the world around them do.
pub trait Driver {
    /// Two actions come with other text than in a story. That of a `Report` is
    /// to be typed to the agent, whose model then starts a helper by its own
    /// tool. That of a `Compact` is empty, as the model is asked for it.
    fn act(&mut self, action: &Action) -> Acted;
    /// Whether an agent is at work on any machine, as the product says.
    fn working(&mut self) -> bool;
    /// How many are, on all machines together. With it a run can rest while
    /// the harness holds their calls. `None` if the product does not say.
    fn at_work(&mut self) -> Option<usize> {
        None
    }
    /// What each open window shows that was turned to an agent.
    fn windows(&mut self) -> Vec<Window>;
    /// The agent from its first message on, all its pages in one.
    fn whole(&mut self, agent: &AgentRef) -> Option<Window>;
    /// What stands where the person speaks, such as the terminal at their machine.
    /// It says what became of words that were not sent. `Say` is to record once:
    /// what is said then is the harness's.
    fn voice(&mut self) -> Vec<String> {
        Vec::new()
    }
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
    /// How a line begins that says above a message that another wrote it.
    pub by: &'static [&'static str],
    /// A message that was refused, on its way, or that nobody knows of.
    pub refused: &'static [&'static str],
    pub pending: &'static [&'static str],
    pub unknown: &'static [&'static str],
    /// Spoken words that were not sent, and those of which nobody knows.
    pub unsaid: &'static [&'static str],
    pub unsure: &'static [&'static str],
    /// How a call stands. One with its result below it is done.
    pub waiting: &'static [&'static str],
    /// How a call begins whose line says how it stands unless it has not started,
    /// with what came of it below, further in.
    pub bare: &'static [&'static str],
    pub running: &'static [&'static str],
    /// What stands in place of the result of a call that goes on in the
    /// background. The result comes later, as a message.
    pub background: &'static [&'static str],
    pub failed: &'static [&'static str],
    pub not_run: &'static [&'static str],
    pub uncertain: &'static [&'static str],
}

impl Words {
    /// Those of Rig's terminal and of its page.
    pub const RIG: Self = Self {
        stale: &["not up to date", "not reachable"],
        by: &["⤶ ", "agent ", "plugin "],
        refused: &["refused ("],
        pending: &["sending"],
        unknown: &["unknown ("],
        unsaid: &["not sent, as"],
        unsure: &["it is not known whether that arrived"],
        waiting: &["has not started:", "· held"],
        bare: &["$ "],
        running: &["running:", "· running"],
        background: &["Not finished yet"],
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

/// How a call stands by the row Rig's terminal has above the input for each that
/// goes on in the background: its tool, a clock, what was heard, and the command.
/// `None` for any other text.
fn clock(text: &str) -> Option<CallStatus> {
    let (head, _) = text.trim().split_once(" · ")?;
    let (_, clock) = head.split_once(' ')?;
    if clock == "not started" {
        return Some(CallStatus::Waiting);
    }
    // Such as `7s` or `1m02s`.
    let time = clock.starts_with(|it: char| it.is_ascii_digit())
        && clock.ends_with(['s', 'm'])
        && clock
            .chars()
            .all(|it| it.is_ascii_digit() || "smh".contains(it));
    time.then_some(CallStatus::Running)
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
    world: World,
    driver: D,
    words: Words,
    /// How long a window may take to show what became of an action.
    patience: Duration,
    tokens: Vec<(String, Kind)>,
    watched: BTreeMap<String, AgentRef>,
    companion: Option<AgentRef>,
    links: Links,
}

/// Which windows can reach their agents, and which know it. A program takes a
/// while to find out that a link is lost or back.
#[derive(Default)]
struct Links {
    /// The machine each window was opened at.
    opened: BTreeMap<String, String>,
    cut: BTreeSet<String>,
    down: BTreeSet<String>,
    removed: BTreeSet<String>,
    /// When a link was last made or lost.
    changed: Option<Instant>,
    /// The windows drawn last, and whether each is up to date by its own word.
    drawn: BTreeMap<String, bool>,
    /// Those that were up to date as the machine of their agent died, and have
    /// not said since that they are not.
    unaware: BTreeSet<String>,
}

impl Links {
    /// `action` was done, while the windows were turned to these agents.
    fn did(&mut self, action: &Action, watched: &BTreeMap<String, AgentRef>) {
        match action {
            Action::OpenSurface { surface, node } => {
                self.opened.insert(surface.clone(), node.clone());
                return;
            }
            Action::CloseSurface { surface } => {
                self.opened.remove(surface);
                return;
            }
            Action::Cut { node } => {
                self.cut.insert(node.clone());
            }
            Action::Heal { node } => {
                self.cut.remove(node);
            }
            Action::Crash { node } | Action::PowerCut { node } => {
                self.opened.retain(|_, at| *at != *node);
                let live = self.drawn.iter().filter(|(_, live)| **live);
                let theirs = live.filter(|(name, _)| {
                    let there = watched.get(*name).is_some_and(|agent| agent.node == *node);
                    there && self.opened.contains_key(*name)
                });
                self.unaware.extend(theirs.map(|(name, _)| name.clone()));
                self.down.insert(node.clone());
            }
            Action::Restart { node } => {
                self.down.remove(node);
            }
            Action::Unpair { node } => {
                self.opened.retain(|_, at| *at != *node);
                self.removed.insert(node.clone());
            }
            Action::Pair { node } => {
                self.removed.remove(node);
            }
            _ => return,
        }
        self.changed = Some(Instant::now());
    }

    fn drew(&mut self, surfaces: &[Surface]) {
        let drawn = surfaces.iter().map(|it| (it.name.clone(), it.connected));
        self.drawn = drawn.collect();
        let drawn = &self.drawn;
        self.unaware.retain(|name| drawn.get(name) == Some(&true));
    }

    /// Whether a window does not know yet how its link stands. After `patience` it
    /// is taken at its word.
    fn lag(&self, watched: &BTreeMap<String, AgentRef>, patience: Duration) -> bool {
        if self.changed.is_none_or(|at| at.elapsed() >= patience) {
            return false;
        }
        self.drawn.iter().any(|(name, live)| {
            let (Some(at), Some(agent)) = (self.opened.get(name), watched.get(name)) else {
                return false;
            };
            let off = |node: &String| self.cut.contains(node) || self.removed.contains(node);
            let reaches = !self.down.contains(&agent.node) && !off(at) && !off(&agent.node);
            *at != agent.node && (self.unaware.contains(name) || *live != reaches)
        })
    }
}

impl<D: Driver> Real<D> {
    pub fn new(world: &World, driver: D, words: Words, patience: Duration) -> Self {
        let story = world.scenario();
        let summaries: Vec<&String> = story
            .steps
            .iter()
            .filter_map(|step| match step {
                Step::Do(Action::Compact { text, .. }) => Some(text),
                _ => None,
            })
            .collect();
        let mut tokens = Vec::new();
        for (id, exchange) in &story.exchanges {
            let role = match summaries.contains(&id) {
                true => Role::System,
                false => Role::User,
            };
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
            world: world.clone(),
            driver,
            words,
            patience,
            tokens,
            watched: BTreeMap::new(),
            companion: None,
            links: Links::default(),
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

    /// The messages in the piece of text below `above`. What another wrote has
    /// a line above it that says so, and the person's has none. One that holds words of both sides, as
    /// where a page joins them, is taken apart between them.
    fn entries(&self, above: &str, text: &str) -> Vec<Entry> {
        let by = self.words.by.iter();
        let by = by.copied().any(|by| above.trim_start().starts_with(by));
        let mut found = Vec::new();
        for (at, _, kind) in self.known(text) {
            let role = match kind {
                Kind::By(Role::User) if by => Role::Report,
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
        // Another call of the same operation can have a result too, so a later
        // one counts only for a call that goes on without its own.
        let goes_on = words(self.words.running) || words(self.words.background);
        let came = own.iter().any(|piece| result(piece)) || goes_on && text.iter().any(result);
        if words(self.words.uncertain) {
            CallStatus::Uncertain
        } else if words(self.words.not_run) {
            CallStatus::Refused
        } else if words(self.words.failed) {
            CallStatus::Failed
        } else if came {
            CallStatus::Done
        } else if goes_on {
            CallStatus::Running
        } else if words(self.words.waiting) || self.is_bare(text) {
            CallStatus::Waiting
        } else {
            CallStatus::Unclear
        }
    }

    /// Whether the first of `text` is a call with no word of how it stands and
    /// nothing below it, where that says that it has not started.
    fn is_bare(&self, text: &[String]) -> bool {
        let mut lines = text.iter();
        let begins = |line: &String| {
            let mut bare = self.words.bare.iter();
            bare.any(|word| line.trim_start().starts_with(word)) && !line.contains(" · ")
        };
        let below = |line: &String| line.starts_with("  ") && !line.trim().is_empty();
        lines.next().is_some_and(begins) && !lines.next().is_some_and(below)
    }

    fn surface(&self, window: Window) -> Surface {
        let Window {
            name,
            agent,
            text,
            revision,
            rehearsed,
        } = window;
        let (mut calls, mut clocked) = (Vec::new(), Vec::new());
        for (at, piece) in text.iter().enumerate() {
            for (_, token, kind) in self.known(piece) {
                if let Kind::Call(op) = kind {
                    let clock = clock(piece);
                    let status = clock.unwrap_or_else(|| {
                        let below = text.get(at..).unwrap_or_default();
                        self.status(op, below)
                    });
                    let calls = match clock {
                        Some(_) => &mut clocked,
                        None => &mut calls,
                    };
                    calls.push(CallView {
                        payload: token.to_owned(),
                        op: op.clone(),
                        status,
                    });
                }
            }
        }
        // They tell of calls that are further up, where how one stands is said.
        clocked.append(&mut calls);
        let calls = clocked;
        Surface {
            name,
            showing: Some(agent),
            connected: !text.iter().any(|piece| says(piece, self.words.stale)),
            entries: [""]
                .into_iter()
                .chain(text.iter().map(String::as_str))
                .zip(&text)
                .flat_map(|(above, piece)| self.entries(above, piece))
                .collect(),
            calls,
            questions: Vec::new(),
            revision,
            rehearsed,
            visible: text,
        }
    }

    /// Has the driver do `action`, or says what came of it at once.
    fn does(&mut self, action: &Action) -> Result<(), Outcome> {
        match self.driver.act(action) {
            Acted::Did => Ok(()),
            Acted::Refused => Err(Outcome::Refused),
            Acted::Lacks(why) => {
                eprintln!("The product has no {action:?}: {why}");
                Err(Outcome::Unsupported)
            }
            Acted::Failed(why) => {
                let why = format!("the driver failed: {why}");
                self.world.note(What::Restless { why });
                Err(Outcome::Unknown)
            }
        }
    }

    /// The text of the window `name`, or of `agent` where no window is meant.
    fn shown(&mut self, at: Result<&str, &AgentRef>) -> Option<Window> {
        let mut windows = self.driver.windows().into_iter();
        match at {
            Ok(name) => windows.find(|window| window.name == name),
            Err(agent) => windows
                .find(|window| window.agent == *agent)
                .or_else(|| self.driver.whole(agent)),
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
        if let Err(outcome) = self.does(action) {
            return outcome;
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

impl<D: Driver> Real<D> {
    /// Says `text` to the companion, which is with `agent`. It is taken once it is
    /// among the messages there.
    fn speaks(&mut self, action: &Action, agent: &AgentRef, text: &str) -> Outcome {
        let Some(token) = self.known(text).first().map(|(_, it, _)| (*it).to_owned()) else {
            return Outcome::Unknown;
        };
        let Words { unsaid, unsure, .. } = self.words;
        let count = |this: &mut Self, words: &[&str]| {
            let text = this.driver.voice();
            text.iter().filter(|piece| says(piece, words)).count()
        };
        let before = (count(self, unsaid), count(self, unsure));
        self.world.speaks(text);
        if let Err(outcome) = self.does(action) {
            return outcome;
        }
        self.until(|this| {
            let (not, unknown) = (count(this, unsaid), count(this, unsure));
            if not > before.0 {
                return Some(Outcome::Refused);
            }
            if unknown > before.1 {
                return Some(Outcome::Unknown);
            }
            let text = this.shown(Err(agent))?.text;
            let here = text.iter().any(|piece| piece.contains(&token));
            here.then_some(Outcome::Done)
        })
    }
}

impl<D: Driver> Adapter for Real<D> {
    fn act(&mut self, action: &Action) -> Outcome {
        match action {
            Action::Type { surface, text }
            | Action::Queue { surface, text }
            | Action::Retry { surface, text } => return self.sends(action, Ok(surface), text),
            Action::Say { text } => {
                return match self.companion.clone() {
                    Some(agent) => self.speaks(action, &agent, text),
                    None => Outcome::Refused,
                };
            }
            Action::Report { agent, text } => {
                let asks = Action::Report {
                    agent: agent.clone(),
                    text: self.world.helper(agent, text),
                };
                return self.sends(&asks, Err(agent), text);
            }
            Action::Compact { agent, text } => {
                self.world.summary(agent, text);
                let asks = Action::Compact {
                    agent: agent.clone(),
                    text: String::new(),
                };
                if let Err(outcome) = self.does(&asks) {
                    return outcome;
                }
                return self.until(|this| {
                    let over = !this.world.owes_summary(agent) && !this.driver.working();
                    over.then_some(Outcome::Done)
                });
            }
            Action::Stop { surface } => {
                let Some(agent) = self.watched.get(surface).cloned() else {
                    return Outcome::Refused;
                };
                let (stops, before) = (self.driver.stops(&agent), self.refusals(Ok(surface)));
                if let Err(outcome) = self.does(action) {
                    return outcome;
                }
                return self.until(|this| {
                    if this.driver.stops(&agent) > stops {
                        return Some(Outcome::Done);
                    }
                    (this.refusals(Ok(surface)) > before).then_some(Outcome::Refused)
                });
            }
            // Nobody reads a question off the text yet.
            Action::Answer { .. } => return Outcome::Unsupported,
            _ => {}
        }
        if let Err(outcome) = self.does(action) {
            return outcome;
        }
        self.links.did(action, &self.watched);
        match action {
            Action::Edit {
                surface, revision, ..
            } => self.until(|this| {
                let window = this.shown(Ok(surface))?;
                (window.revision == *revision).then_some(Outcome::Done)
            }),
            Action::Watch { surface, agent } => {
                self.watched.insert(surface.clone(), agent.clone());
                Outcome::Done
            }
            Action::Companion { agent } => {
                self.companion = Some(agent.clone());
                Outcome::Done
            }
            _ => Outcome::Done,
        }
    }

    fn step(&mut self) -> bool {
        // One whose call the harness holds is at work, and waits for the harness.
        // Any other has more to do.
        let works = match self.driver.at_work() {
            Some(agents) => agents > self.world.holding(),
            None => self.driver.working(),
        };
        works || self.links.lag(&self.watched, self.patience)
    }

    fn screens(&mut self) -> Vec<Surface> {
        let windows = self.driver.windows().into_iter();
        let surfaces: Vec<Surface> = windows.map(|window| self.surface(window)).collect();
        self.links.drew(&surfaces);
        surfaces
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

/// Plays `story` in `world` on what `driver` works, and judges it. `patience`
/// is how long a window may take to show what came of an action, a start and a
/// pairing included, or how its link stands. Keep it below the pace's `wait`.
pub fn play_on<D: Driver>(
    story: &Scenario,
    world: &World,
    driver: D,
    (words, patience): (Words, Duration),
    pace: Pace,
) -> (Judgement, Evidence) {
    let mut real = Real::new(world, driver, words, patience);
    let evidence = play(story, world, &mut real, pace);
    (judge(story, world, &evidence), evidence)
}

/// How many turns the person stopped in the main agent of the session saved in
/// the directory `session`, by its log. `None` when it cannot be read. A turn
/// that a restart ended is not among them.
pub fn saved_stops(session: &Path) -> Option<usize> {
    let store = DirStore::open(session).ok()?;
    let (_, conversation) = read_conversation(&store, None).ok()?;
    let stopped = conversation.turns().filter(|(_, turn)| {
        let by = Some(StopCause::User);
        matches!(&turn.end, Some(TurnEnd::Stopped { by: whose, .. }) if *whose == by)
    });
    Some(stopped.count())
}

#[cfg(test)]
mod tests;
