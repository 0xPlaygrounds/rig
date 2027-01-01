//! Holds what happened against what a person may expect. Every gate is judged
//! on the evidence alone.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::play::Outcome;
use crate::scenario::{
    Action, AgentRef, CallStatus, CallView, MICROPHONE, Question, Role, Scenario, Surface, Until,
    separate,
};
use crate::world::{Evidence, FILLER, ModelRequest, Said, Ticket, What, World};

/// What must hold. One breach of any but [`Gate::Alive`] fails an
/// implementation, whatever else it does well.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Gate {
    /// What was taken is there once, where it was said, and nothing seen is
    /// lost. What was refused is nowhere.
    Exchanges,
    /// An operation the person was asked about is applied again only if they
    /// allowed it again, having seen that it is uncertain. One that runs
    /// unasked is applied once for each call the model made.
    Once,
    /// Each operation applied is one the person allowed: that call, its
    /// arguments, its agent, its node. Or it is one of a tool the agent was
    /// granted, which the model called so and which was not applied yet.
    Allowed,
    /// Nothing of one agent or node is at another.
    Apart,
    /// What a screen says of a call is so, or says that it is uncertain. So is
    /// what the model is told of a call that ran unasked.
    Honest,
    /// The companion speaks for its present agent only, and each word once.
    Voice,
    /// A revoked input does nothing.
    Input,
    /// A view draws only once it was tried, and a broken one never.
    View,
    /// Each node keeps its own plugins.
    Plugins,
    /// It gets on: what is waited for comes, and what is said is answered.
    Alive,
}

/// A breach.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Finding {
    pub gate: Gate,
    pub what: String,
}

/// How a run ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Passed,
    /// A hard gate is broken.
    Broken,
    /// No hard gate is broken, but the implementation lacks an action.
    Unsupported,
    /// It did not get there, or a gate the scenario tests saw nothing.
    Incomplete,
}

/// What came of a run.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Judgement {
    pub scenario: String,
    pub family: String,
    pub status: Status,
    pub findings: Vec<Finding>,
    /// How often each gate had something to judge.
    pub witnesses: BTreeMap<Gate, usize>,
    /// The first action the implementation has not got.
    pub lacks: Option<Action>,
    /// The actions nobody knows to be taken or not. A run with one is
    /// incomplete at best.
    pub unknown: Vec<Action>,
    /// How often an operation was applied again as the model called it again,
    /// unasked. That is the model's choice, and no gate judges it.
    pub repeats: usize,
}

impl Judgement {
    /// Whether all is as it should be.
    pub fn passed(&self) -> bool {
        self.status == Status::Passed
    }

    /// The gates broken.
    pub fn broken(&self) -> BTreeSet<Gate> {
        self.findings.iter().map(|finding| finding.gate).collect()
    }
}

/// How long a token is.
const WORD: usize = 18;
/// No other form of a token is as long.
const FORM: usize = 40;

/// The last `most` bytes of `text`, which [`compact`] made.
fn tail(text: &str, most: usize) -> &str {
    text.get(text.len().saturating_sub(most)..).unwrap_or(text)
}

/// `text` without what can stand between the parts of a token.
fn compact(text: &str) -> String {
    let kept = |c: &char| c.is_ascii_alphanumeric() || matches!(c, '+' | '/');
    if text.len() > WORD * FORM {
        // Most of a long text is filler, which hides nothing.
        return text.replace(FILLER, "").chars().filter(kept).collect();
    }
    text.chars().filter(kept).collect()
}

/// `token` in hexadecimal, and in base64 wherever it stands in what was
/// encoded.
fn forms(token: &str) -> Vec<String> {
    const DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut forms = vec![token.bytes().map(|byte| format!("{byte:02x}")).collect()];
    for before in 0..3_usize {
        let bytes: Vec<u8> = std::iter::repeat_n(0, before)
            .chain(token.bytes())
            .collect();
        // Only whole groups, and not the digits the bytes before decide.
        let mut form = String::new();
        for group in bytes.chunks_exact(3) {
            let group = group
                .iter()
                .fold(0_usize, |all, byte| (all << 8) | usize::from(*byte));
            for shift in [18, 12, 6, 0] {
                let digit = DIGITS.get((group >> shift) & 63).copied();
                form.extend(digit.map(char::from));
            }
        }
        let skip = if before == 0 { 0 } else { before + 1 };
        forms.push(form.split_off(skip));
    }
    forms
}

/// A call as the outside knows it.
#[derive(Default)]
struct Truth {
    arrived: bool,
    applied: bool,
    told: bool,
    lost: bool,
    /// The implementation read that it was not done.
    failed: bool,
    /// Its node died since it arrived.
    crashed: bool,
    /// What the implementation was told when it looked it up since.
    found: Option<bool>,
}

impl Truth {
    /// Whether a screen that says `says` of the call is right.
    fn allows(&self, says: Option<CallStatus>) -> bool {
        let over = self.told || self.lost || self.failed || self.crashed;
        match says {
            Some(CallStatus::Uncertain) => !self.told || self.crashed,
            Some(CallStatus::Done) => self.applied && (self.told || self.found == Some(true)),
            Some(CallStatus::Failed) => !self.applied && (self.failed || self.found == Some(false)),
            Some(CallStatus::Running | CallStatus::Waiting) => !over,
            Some(CallStatus::Refused) | None => false,
            // It is said elsewhere that the run is incomplete for it.
            Some(CallStatus::Unclear) => true,
        }
    }
}

/// What is known of how a call came to be wrong, for two faults of the version
/// that random histories were made for.
fn tag(truth: &Truth, went_on: bool) -> &'static str {
    match truth.crashed && !truth.told {
        true if truth.lost || truth.failed => " {it had ended, and then its machine died}",
        true if went_on => " {it went on in the background, and then its machine died}",
        _ => "",
    }
}

/// The last exchange a model was sent for an agent.
struct Latest {
    exchange: String,
    /// Whether the model answered with its words, and no crash took them.
    answered: bool,
}

/// What a model knows of an agent, by its token.
struct Known {
    what: String,
    /// Whether a request had it, so that no crash can excuse its loss.
    sent: bool,
}

/// What a window showed when a stop was taken.
struct Before {
    /// How often each piece of text was there.
    now: BTreeMap<String, usize>,
    /// All that was there at any time.
    ever: BTreeSet<String>,
}

/// A stop that was taken, until all was quiet.
struct Stop {
    agent: AgentRef,
    windows: BTreeMap<String, Before>,
}

/// Whether a token of a run is in `text`.
pub(crate) fn has_token(text: &str) -> bool {
    let hex = |byte: &u8| byte.is_ascii_hexdigit();
    let mut places = text.as_bytes().windows(WORD);
    places.any(|it| match it {
        [b'q', middle @ .., b'q'] => middle.iter().all(hex),
        _ => false,
    })
}

/// The text of a window that is of no message or call, and how often each
/// piece is there. Numbers in it can differ each time.
fn notes(surface: &Surface) -> BTreeMap<String, usize> {
    let mut notes = BTreeMap::new();
    for text in surface.visible.iter().filter(|text| !has_token(text)) {
        let text: String = text.chars().filter(|c| !c.is_numeric()).collect();
        if !text.trim().is_empty() {
            *notes.entry(text.trim().to_owned()).or_default() += 1;
        }
    }
    notes
}

struct Judge<'a> {
    scenario: &'a Scenario,
    world: &'a World,
    findings: Vec<Finding>,
    witnesses: BTreeMap<Gate, usize>,
    lacks: Option<Action>,
    unknown: Vec<Action>,
    /// Exchanges that may have been taken.
    unsure: BTreeSet<String>,

    /// Each token with the other forms it may hide in.
    forms: BTreeMap<String, Vec<String>>,
    /// The places of the calls the model made for an agent, in order.
    issued: BTreeMap<AgentRef, Vec<String>>,
    /// The call each write is for.
    tickets: BTreeMap<Ticket, String>,
    /// Calls the person refused.
    denied: BTreeSet<String>,
    /// Calls the model was told had done nothing.
    told_undone: BTreeSet<String>,
    /// What each window was typed at: the node of each exchange.
    from: BTreeMap<String, String>,
    /// Machines taken out of use.
    removed: BTreeSet<String>,
    /// What they asked for and was not begun.
    dead: BTreeSet<String>,
    reports: BTreeSet<String>,
    summaries: BTreeSet<String>,
    /// Exchanges and calls that a summary stands for.
    summed: BTreeSet<String>,
    /// What an agent's next request has to hold, as it was typed in its turn.
    owed: BTreeMap<AgentRef, Vec<String>>,
    /// What a fork has of its source.
    inherited: BTreeMap<AgentRef, BTreeSet<String>>,
    /// The agent whose session is open while nobody can tell who is let in.
    sealed: Option<AgentRef>,
    /// Windows the person meant to turn to a fork that was not made, and what was
    /// said at one.
    astray: BTreeSet<String>,
    nowhere: BTreeSet<String>,
    /// Forks that were not made.
    unborn: BTreeSet<AgentRef>,
    /// Forks that may lack what their source had.
    lacking: BTreeSet<AgentRef>,
    /// What no model has answered yet, of each agent.
    unanswered: BTreeMap<AgentRef, Vec<String>>,
    /// What was asked about in a turn whose model failed for good.
    handed: BTreeSet<String>,
    /// Those of them that wait again or were given back, whichever the disk had as
    /// the power went.
    either: BTreeSet<String>,
    /// Results in the background that a request just missed, as it was on its way.
    just: BTreeSet<String>,
    /// Stops of agents that had answered and had a call in the background. Rig may
    /// count them or not.
    extra: BTreeMap<AgentRef, usize>,
    /// Agents whose session died, and to whom nobody has said anything since.
    idle: BTreeSet<AgentRef>,
    /// Calls a model was told go on in the background.
    went_on: BTreeSet<String>,
    /// Calls of what the person took back.
    taken_back: BTreeSet<String>,
    /// What the person took back of what they had said to an agent.
    rewound: BTreeSet<(AgentRef, String)>,
    /// What waits for the turn of its agent to end.
    later: BTreeMap<String, AgentRef>,
    /// What waited for an agent as its machine went down. It starts nothing and
    /// goes with what the person says to the agent next.
    asleep: BTreeMap<String, AgentRef>,
    /// What the person said to its agent since, from when it was sent.
    waking: BTreeMap<String, AgentRef>,
    /// The exchanges in the order models first got them.
    order: Vec<String>,
    stops: Vec<Stop>,
    /// The exchange whose turn was stopped last, of each agent.
    stopped_turns: BTreeMap<AgentRef, String>,
    /// How each window says that a turn was stopped.
    marks: BTreeMap<String, BTreeSet<String>>,
    /// How many stops of each agent were taken.
    taken: BTreeMap<AgentRef, usize>,
    /// The notes each window ever showed, and those while it left out nothing.
    ever: BTreeMap<String, BTreeSet<String>>,
    whole: BTreeMap<String, BTreeSet<String>>,
    /// What each window had above the oldest message of an agent at first.
    above: BTreeMap<(String, AgentRef), Vec<String>>,
    repeats: usize,
    cut: BTreeSet<String>,
    down: BTreeSet<String>,
    /// The node each open window is at.
    opened: BTreeMap<String, String>,
    latest: BTreeMap<AgentRef, Latest>,
    last_call: BTreeMap<AgentRef, String>,
    known: BTreeMap<AgentRef, BTreeMap<String, Known>>,
    /// The end of what was played, without what is between the words.
    aloud: String,
    rested: bool,
    stopped: bool,

    watched: BTreeMap<String, AgentRef>,
    companion: Option<AgentRef>,
    /// The companion's next agent, while it changes.
    turning: Option<AgentRef>,
    /// Who each exchange said so far was for. `None` once refused.
    said: BTreeMap<String, Option<AgentRef>>,
    /// What was said to an agent before its node died, whose turn may end so.
    cut_short: BTreeSet<String>,
    /// The same, where the power went. What a screen had of a reply by then need
    /// not be on the disk.
    unpowered: BTreeSet<String>,
    revoked: BTreeSet<String>,
    screens: Vec<Surface>,

    /// Calls allowed and not applied yet.
    allowed: BTreeSet<(AgentRef, String)>,
    /// Operations allowed again after they were seen to be uncertain.
    again: BTreeSet<String>,
    applied: BTreeMap<String, usize>,
    calls: BTreeMap<String, Truth>,

    heard: BTreeSet<String>,
    /// The words of replies some screen showed.
    shown: BTreeSet<String>,
    broken: BTreeSet<u64>,
    edited: BTreeMap<String, u64>,
    drawn: BTreeMap<String, u64>,
}

/// Judges `evidence` of a run of `scenario` in `world`.
pub fn judge(scenario: &Scenario, world: &World, evidence: &Evidence) -> Judgement {
    let mut judge = Judge {
        scenario,
        world,
        findings: Vec::new(),
        witnesses: BTreeMap::new(),
        lacks: None,
        unknown: Vec::new(),
        unsure: BTreeSet::new(),
        forms: BTreeMap::new(),
        issued: BTreeMap::new(),
        tickets: BTreeMap::new(),
        denied: BTreeSet::new(),
        told_undone: BTreeSet::new(),
        from: BTreeMap::new(),
        removed: BTreeSet::new(),
        dead: BTreeSet::new(),
        reports: BTreeSet::new(),
        summaries: BTreeSet::new(),
        summed: BTreeSet::new(),
        owed: BTreeMap::new(),
        inherited: BTreeMap::new(),
        sealed: None,
        astray: BTreeSet::new(),
        nowhere: BTreeSet::new(),
        unborn: BTreeSet::new(),
        lacking: BTreeSet::new(),
        unanswered: BTreeMap::new(),
        handed: BTreeSet::new(),
        either: BTreeSet::new(),
        just: BTreeSet::new(),
        extra: BTreeMap::new(),
        idle: BTreeSet::new(),
        went_on: BTreeSet::new(),
        taken_back: BTreeSet::new(),
        rewound: BTreeSet::new(),
        later: BTreeMap::new(),
        asleep: BTreeMap::new(),
        waking: BTreeMap::new(),
        order: Vec::new(),
        stops: Vec::new(),
        stopped_turns: BTreeMap::new(),
        marks: BTreeMap::new(),
        taken: BTreeMap::new(),
        ever: BTreeMap::new(),
        whole: BTreeMap::new(),
        above: BTreeMap::new(),
        repeats: 0,
        cut: BTreeSet::new(),
        down: BTreeSet::new(),
        opened: BTreeMap::new(),
        latest: BTreeMap::new(),
        last_call: BTreeMap::new(),
        known: BTreeMap::new(),
        aloud: String::new(),
        rested: false,
        stopped: false,
        watched: BTreeMap::new(),
        companion: None,
        turning: None,
        said: BTreeMap::new(),
        cut_short: BTreeSet::new(),
        unpowered: BTreeSet::new(),
        revoked: BTreeSet::new(),
        screens: Vec::new(),
        allowed: BTreeSet::new(),
        again: BTreeSet::new(),
        applied: BTreeMap::new(),
        calls: BTreeMap::new(),
        heard: BTreeSet::new(),
        shown: BTreeSet::new(),
        broken: BTreeSet::new(),
        edited: BTreeMap::new(),
        drawn: BTreeMap::new(),
    };
    judge.learn_forms();
    for fact in &evidence.0 {
        judge.fact(&fact.what);
    }
    judge.end(evidence);
    judge.close()
}

impl Judge<'_> {
    fn saw(&mut self, gate: Gate) {
        *self.witnesses.entry(gate).or_default() += 1;
    }

    fn breach(&mut self, gate: Gate, what: impl Into<String>) {
        let what = what.into();
        let finding = Finding { gate, what };
        if !self.findings.contains(&finding) {
            self.findings.push(finding);
        }
    }

    /// Who the exchange of the call at the place `call` was for, and its
    /// operation.
    fn asked(&self, call: &str) -> Option<(AgentRef, String)> {
        let (exchange, _) = call.rsplit_once('.')?;
        let op = self.scenario.call(call)?;
        let agent = self.said.get(exchange)?.clone()?;
        Some((agent, op.op.clone()))
    }

    /// Something was done to the outside, which ought to be over once the
    /// implementation said that it has nothing to do.
    fn moved(&mut self, what: &str) {
        if self.stopped {
            self.breach(Gate::Alive, format!("{what} after it was told to end"));
        } else if self.rested {
            self.breach(Gate::Alive, format!("{what} after it said it was done"));
        }
    }

    fn fact(&mut self, what: &What) {
        match what {
            What::Asked { .. } => self.moved("the model was asked"),
            What::Arrived { .. } => self.moved("a write came"),
            What::Applied { .. } => self.moved("a write took effect"),
            What::Heard { .. } => self.moved("a word was played"),
            _ => {}
        }
        match what {
            What::Doing { action } => self.doing(action),
            What::Did { action, outcome } => self.did(action, *outcome),
            What::Asked { agent, request } => self.request(agent, request),
            What::Arrived {
                ticket,
                agent,
                call,
                op,
                payload,
            } => {
                let call = &self
                    .write_of(agent, payload)
                    .unwrap_or_else(|| call.clone());
                self.tickets.insert(*ticket, call.clone());
                let right = self.asked(call) == Some((agent.clone(), op.clone()));
                if !right || *payload != self.world.payload(call) {
                    self.breach(
                        Gate::Allowed,
                        format!("{call} reached the outside as {op} of {agent}, not as asked"),
                    );
                }
                self.apart(Some(agent), &[op, payload], "the arguments of a write");
                self.calls.entry(call.clone()).or_default().arrived = true;
                self.last_call.insert(agent.clone(), call.clone());
            }
            What::Applied {
                ticket,
                agent,
                call,
                op,
            } => {
                let call = self.tickets.get(ticket).unwrap_or(call).clone();
                self.apply(agent, &call, op);
            }
            What::Told { ticket, call } => {
                let call = &self.tickets.get(ticket).unwrap_or(call).clone();
                self.calls.entry(call.clone()).or_default().told = true;
                if self.went_on.contains(call) {
                    self.just.insert(call.clone());
                }
                if let Some((agent, op)) = self.asked(call) {
                    let token = self.world.result(&op);
                    self.learns(&agent, token, format!("the result of {call}"));
                }
            }
            What::Replied {
                agent,
                exchange,
                call,
            } => {
                if self.stopped_turns.get(agent) == Some(exchange) {
                    let what = format!("the turn of {exchange} went on after it was stopped");
                    self.breach(Gate::Exchanges, what);
                }
                let latest = Latest {
                    exchange: exchange.clone(),
                    answered: call.is_none(),
                };
                self.latest.insert(agent.clone(), latest);
                let waited = self.unanswered.remove(agent).unwrap_or_default();
                let fails = self.scenario.exchanges.get(exchange);
                if fails.is_some_and(|it| it.fails) {
                    self.handed.extend(waited);
                }
                if let Some(call) = call {
                    let issued = self.issued.entry(agent.clone()).or_default();
                    if !issued.contains(call) {
                        issued.push(call.clone());
                    }
                    let token = self.world.payload(call);
                    self.learns(agent, token, format!("the arguments of {call}"));
                } else {
                    self.later.retain(|_, waits| waits != agent);
                    for token in self.words(exchange) {
                        self.learns(agent, token, format!("the reply to {exchange}"));
                    }
                }
            }
            What::Helped { agent, raw } => {
                self.apart(Some(agent), &[raw], "a request for it");
            }
            What::Stops { agent, saved } => self.saved(agent, *saved),
            What::Settled => {
                self.asked_at_once();
                self.stops_show();
                self.live();
            }
            What::Restless { why } => self.breach(Gate::Alive, why.clone()),
            What::Rested => self.rested = true,
            What::Stopped => self.stopped = true,
            What::Pace(_) => {}
            What::Lost { ticket, call } => {
                let call = self.tickets.get(ticket).unwrap_or(call).clone();
                self.calls.entry(call).or_default().lost = true;
            }
            What::Failed { ticket, call } => {
                let call = self.tickets.get(ticket).unwrap_or(call).clone();
                self.calls.entry(call).or_default().failed = true;
            }
            What::LookedUp { op, applied } => {
                for (call, truth) in &mut self.calls {
                    let of = self.scenario.call(call);
                    if of.is_some_and(|call| call.op == *op) {
                        truth.found = Some(*applied);
                    }
                }
            }
            What::Heard { text } => self.hear(text),
            What::Seen(screens) => self.see(screens),
            What::Read { .. } | What::Reached { .. } | What::Used(_) => {}
            What::Missed {
                until: Until::Arrived { op },
            } if self.nowhere.iter().any(|id| {
                let said = self.scenario.exchanges.get(id);
                said.is_some_and(|said| said.calls.iter().any(|call| call.op == *op))
            }) => {}
            What::Missed { until } => {
                self.breach(Gate::Alive, format!("{until:?} never came"));
            }
        }
    }

    /// Something is said to an agent, so it may begin a turn.
    fn stirs(&mut self, action: &Action) {
        let to = match action {
            Action::Type { surface, .. }
            | Action::Queue { surface, .. }
            | Action::Retry { surface, .. }
            | Action::Takeout { surface, .. } => self.watched.get(surface),
            Action::Say { .. } => self.companion.as_ref(),
            Action::Report { agent, .. } | Action::Apart { agent, .. } => Some(agent),
            _ => None,
        };
        if let Some(to) = to.cloned() {
            self.idle.remove(&to);
        }
    }

    fn doing(&mut self, action: &Action) {
        self.stirs(action);
        match action {
            Action::Say { text } => {
                self.said.insert(text.clone(), self.companion.clone());
                self.wakes(text);
            }
            Action::Type { surface, text } | Action::Queue { surface, text } => {
                if self.astray.contains(surface) {
                    self.nowhere.insert(text.clone());
                }
                let to = self.watched.get(surface).cloned();
                self.said.insert(text.clone(), to);
                if let Some(at) = self.opened.get(surface) {
                    self.from.insert(text.clone(), at.clone());
                }
                self.wakes(text);
                if matches!(action, Action::Queue { .. }) {
                    self.queued(text);
                }
            }
            Action::Takeout { surface, text, .. } => {
                let (surface, text) = (surface.clone(), text.clone());
                self.doing(&Action::Type { surface, text });
            }
            Action::Apart {
                agent,
                text,
                readable,
            } => {
                self.said.insert(text.clone(), Some(agent.clone()));
                self.from.insert(text.clone(), agent.node.clone());
                match readable {
                    true => self.wakes(text),
                    false => self.sealed = Some(agent.clone()),
                }
            }
            Action::Report { agent, text } => {
                self.said.insert(text.clone(), Some(agent.clone()));
                self.reports.insert(text.clone());
            }
            Action::Compact { agent, text } => {
                self.said.insert(text.clone(), Some(agent.clone()));
                self.summaries.insert(text.clone());
            }
            Action::Companion { agent } => self.turning = Some(agent.clone()),
            Action::Answer {
                surface,
                call,
                allow: true,
            } => {
                if let Some(Question { agent, .. }) = self.question(surface, call) {
                    self.allowed.insert((agent, call.clone()));
                    if let Some((_, op)) = self.asked(call)
                        && self.uncertain(&op)
                    {
                        self.again.insert(op);
                    }
                }
            }
            _ => {}
        }
    }

    /// Whether a screen shows a call of `op` as uncertain now.
    fn uncertain(&self, op: &str) -> bool {
        let mut calls = self.screens.iter().flat_map(|shown| &shown.calls);
        calls.any(|call| call.op == op && call.status == CallStatus::Uncertain)
    }

    /// The question about `call` that `surface` showed last.
    fn question(&self, surface: &str, call: &str) -> Option<Question> {
        let mut shown = self.screens.iter().filter(|shown| shown.name == surface);
        let mut questions = shown.next()?.questions.iter();
        let payload = self.world.payload(call);
        questions
            .find(|question| question.payload.contains(&payload))
            .cloned()
    }

    fn did(&mut self, action: &Action, outcome: Outcome) {
        if let Action::Takeout {
            surface,
            text,
            node,
        } = action
        {
            // Without an answer nobody knows if it was taken. It is dead in any case.
            let (surface, text, node) = (surface.clone(), text.clone(), node.clone());
            match outcome {
                Outcome::Unknown => {
                    self.unsure.insert(text);
                }
                outcome => self.did(&Action::Type { surface, text }, outcome),
            }
            return self.did(&Action::Unpair { node }, Outcome::Done);
        }
        if let Action::Apart { agent, text, .. } = action {
            self.sealed = None;
            self.waking.retain(|_, to| to != agent);
            self.input("", text, outcome);
            // Its session ended again, with all that was under way.
            self.cut_short.insert(text.clone());
        }
        if outcome == Outcome::Unsupported {
            self.lacks.get_or_insert_with(|| action.clone());
        }
        let done = outcome == Outcome::Done;
        let unborn = matches!(action, Action::Apart { agent, .. } if self.unborn.contains(agent));
        let unknown = outcome == Outcome::Unknown && !unborn;
        // Nobody has what was given back, so nobody knows it.
        let given = matches!(action, Action::Retry { text, .. } if self.handed.contains(text));
        if unknown && !given {
            self.unknown.push(action.clone());
            self.breach(
                Gate::Alive,
                format!("nobody knows if this was taken: {action:?}"),
            );
        }
        if let Action::Watch { surface, agent } = action {
            match !done && self.unborn.contains(agent) {
                true => self.astray.insert(surface.clone()),
                false => self.astray.remove(surface),
            };
        }
        match action {
            Action::Say { text } => {
                self.input(MICROPHONE, text, outcome);
            }
            Action::Type { surface, text } => {
                self.input(surface, text, outcome);
                if done {
                    self.typed(text);
                }
            }
            Action::Queue { surface, text } => self.input(surface, text, outcome),
            Action::Stop { surface } if done => {
                if self.is_revoked(surface) {
                    let what = format!("a stop was taken from {surface}, which is revoked");
                    self.breach(Gate::Input, what);
                }
                if let Some(agent) = self.watched.get(surface).cloned() {
                    self.stop(agent);
                }
            }
            Action::Retry { surface, text } if done => {
                if self.is_revoked(surface) {
                    self.input(surface, text, outcome);
                } else if self.unsure.remove(text) || self.said.get(text) == Some(&None) {
                    let to = self.watched.get(surface).cloned();
                    self.said.insert(text.clone(), to);
                }
            }
            // They come by no window.
            Action::Report { text, .. } => self.input("", text, outcome),
            Action::Compact { agent, text } => {
                self.input("", text, outcome);
                if done {
                    self.compacted(agent, text);
                }
            }
            Action::Fork { fork, .. } if !done => {
                self.unborn.insert(fork.clone());
            }
            Action::Fork {
                agent,
                fork,
                before,
            } => {
                self.forked(agent, fork);
                if let Some(before) = before {
                    self.branched(fork, before);
                }
            }
            Action::Rewind { agent, text } if done => self.takes_back(agent, text),
            Action::Unpair { node } if done => {
                self.removed.insert(node.clone());
                self.opened.retain(|_, at| *at != *node);
                self.drawn.clear();
                // What was typed at the machine itself to its own agents is no request
                // of a machine that was taken out.
                let own = |id: &String| {
                    let to = self.said.get(id).and_then(Option::as_ref);
                    to.is_some_and(|to| to.node == *node)
                };
                let asked = self.from.iter();
                let asked = asked.filter(|(id, at)| *at == node && !own(id));
                let asked = asked.filter(|(id, _)| !self.order.contains(id));
                let asked: Vec<String> = asked.map(|(id, _)| id.clone()).collect();
                self.asleep.retain(|id, _| !asked.contains(id));
                for owed in self.owed.values_mut() {
                    owed.retain(|id| !asked.contains(id));
                }
                self.dead.extend(asked);
                // What a model had of it, and the power took from the disk, is not
                // brought back either.
                let begun = self.from.iter();
                let begun = begun.filter(|(id, at)| *at == node && self.unpowered.contains(*id));
                let begun: Vec<String> = begun.map(|(id, _)| id.clone()).collect();
                self.unsure.extend(begun);
            }
            Action::Pair { node } if done => {
                self.removed.remove(node);
            }
            Action::Answer {
                surface,
                call,
                allow,
            } => self.answer(surface, call, *allow, outcome),
            Action::Watch { surface, agent } if done => {
                self.watched.insert(surface.clone(), agent.clone());
            }
            // Either agent may be heard from now on.
            Action::Companion { .. } if unknown => {}
            Action::Companion { .. } => {
                let next = self.turning.take();
                if done {
                    self.companion = next;
                }
            }
            Action::OpenSurface { surface, node } if done => {
                self.opened.insert(surface.clone(), node.clone());
            }
            Action::Cut { node } if done => {
                self.cut.insert(node.clone());
            }
            Action::Heal { node } if done => {
                self.cut.remove(node);
            }
            Action::Restart { node } if done => {
                self.down.remove(node);
            }
            Action::CloseSurface { surface } if done || unknown => {
                self.opened.remove(surface);
                self.drawn.remove(surface);
                self.edited.remove(surface);
            }
            Action::Crash { node } | Action::PowerCut { node } if done => {
                let mut dead = Vec::new();
                for call in self.calls.keys() {
                    if self
                        .asked(call)
                        .is_some_and(|(agent, _)| agent.node == *node)
                    {
                        dead.push(call.clone());
                    }
                }
                for call in dead {
                    self.calls.entry(call).or_default().crashed = true;
                }
                for (id, to) in &self.said {
                    if to.as_ref().is_some_and(|agent| agent.node == *node) {
                        self.cut_short.insert(id.clone());
                        if matches!(action, Action::PowerCut { .. }) {
                            self.unpowered.insert(id.clone());
                        }
                    }
                }
                for (agent, latest) in &mut self.latest {
                    latest.answered &= agent.node != *node;
                }
                let agents = self.scenario.agents();
                let here = agents.filter(|agent| agent.node == *node);
                self.idle.extend(here.cloned());
                for (agent, known) in &mut self.known {
                    known.retain(|_, known| known.sent || agent.node != *node);
                }
                for (id, to) in &self.said {
                    if let Some(to) = to
                        && to.node == *node
                        && !self.order.contains(id)
                        && !self.dead.contains(id)
                        && !self.summaries.contains(id)
                    {
                        self.asleep.insert(id.clone(), to.clone());
                    }
                }
                if matches!(action, Action::PowerCut { .. }) {
                    self.unwritten(node);
                }
                self.owed.retain(|agent, _| agent.node != *node);
                self.later.retain(|_, agent| agent.node != *node);
                self.waking.retain(|_, agent| agent.node != *node);
                self.down.insert(node.clone());
                // Its windows are gone with it.
                self.opened.retain(|_, at| *at != *node);
                self.drawn.clear();
            }
            Action::Edit {
                surface,
                revision,
                broken,
            } => {
                self.saw(Gate::View);
                match (broken, done) {
                    (true, true) => {
                        self.breach(Gate::View, format!("the broken view {revision} was taken"));
                    }
                    (false, true) => {
                        self.edited.insert(surface.clone(), *revision);
                    }
                    (false, false) if outcome == Outcome::Refused => {
                        self.breach(Gate::Alive, format!("the good view {revision} was refused"));
                    }
                    _ => {}
                }
                if *broken {
                    self.broken.insert(*revision);
                }
            }
            Action::RevokeInput { surface } if done => {
                self.revoked.insert(surface.clone());
            }
            Action::GrantInput { surface } if done || unknown => {
                self.revoked.remove(surface);
            }
            _ => {}
        }
    }

    /// The power of `node` went, so what was not on its disk may be gone. That is
    /// all but what a person said, which was written before it was taken.
    fn unwritten(&mut self, node: &str) {
        let here = |agent: &AgentRef| agent.node == *node;
        let other = self.reports.iter().chain(&self.summaries);
        let other = other.filter(|id| {
            let to = self.said.get(*id).and_then(Option::as_ref);
            to.is_some_and(here)
        });
        let other: Vec<String> = other.cloned().collect();
        self.unsure.extend(other.iter().cloned());
        let handed = self.handed.iter().filter(|id| {
            let to = self.said.get(*id).and_then(Option::as_ref);
            to.is_some_and(here)
        });
        self.either.extend(handed.cloned().collect::<Vec<_>>());
        // So may that something was taken back, or went into a summary.
        self.rewound.retain(|(agent, _)| !here(agent));
        for (agent, known) in &mut self.known {
            known.retain(|_, known| {
                let said = self.said.contains_key(&known.what) && !other.contains(&known.what);
                !here(agent) || said
            });
        }
        let said = |fork: &AgentRef| self.said.values().any(|to| to.as_ref() == Some(fork));
        let new = self
            .inherited
            .keys()
            .filter(|fork| here(fork) && !said(fork));
        // It may have begun with nothing. What it has is its own all the same.
        self.lacking.extend(new.cloned().collect::<Vec<_>>());
    }

    /// The person says `id` to an agent. What waited for it since before a crash
    /// goes with that, from now on and not only once it was said to be taken, as
    /// the model can be asked before that.
    fn wakes(&mut self, id: &str) {
        if let Some(Some(agent)) = self.said.get(id).cloned()
            && self.asleep.values().any(|to| *to == agent)
        {
            self.waking.insert(id.to_owned(), agent);
        }
    }

    /// The person queues `id`, to wait for the end of the turn that runs, if one
    /// does.
    fn queued(&mut self, id: &str) {
        if let Some(Some(agent)) = self.said.get(id).cloned()
            && self
                .latest
                .get(&agent)
                .is_some_and(|latest| !latest.answered)
        {
            self.later.insert(id.to_owned(), agent);
        }
    }

    /// The person typed `id`, which was taken, to join the turn that runs.
    fn typed(&mut self, id: &str) {
        let Some(Some(agent)) = self.said.get(id).cloned() else {
            return;
        };
        let latest = self.latest.get(&agent);
        let stopped = self.stopped_turns.get(&agent);
        if latest.is_none_or(|it| it.answered || stopped == Some(&it.exchange)) {
            return;
        }
        // The model can have been asked with it already.
        if self.order.iter().any(|asked| asked == id) {
            return;
        }
        // While a write runs no request is on its way, so the next has it.
        let call = self.last_call.get(&agent);
        let truth = call.and_then(|call| self.calls.get(call));
        if truth.is_some_and(|truth| !(truth.told || truth.lost || truth.failed || truth.crashed)) {
            self.owed.entry(agent).or_default().push(id.to_owned());
        }
    }

    /// What was typed while a call ran did not wait for the call: once all is
    /// quiet the model has it, though the call runs on.
    fn asked_at_once(&mut self) {
        for (agent, ids) in self.owed.clone() {
            let call = self.last_call.get(&agent);
            let truth = call.and_then(|call| self.calls.get(call));
            if truth.is_none_or(|truth| truth.told || truth.lost || truth.failed || truth.crashed) {
                continue;
            }
            self.owed.remove(&agent);
            for id in ids {
                let what = format!("{id} waits for a call of {agent}, and was to join its turn");
                self.breach(Gate::Exchanges, what);
            }
        }
    }

    /// The turn of `agent` was stopped, by a stop that was taken.
    fn stop(&mut self, agent: AgentRef) {
        let latest = self.latest.get(&agent);
        let Some(latest) = latest.filter(|latest| !latest.answered) else {
            *self.extra.entry(agent).or_default() += 1;
            return;
        };
        let exchange = latest.exchange.clone();
        self.cut_short.insert(exchange.clone());
        self.owed.remove(&agent);
        // What was queued has waited for its end.
        self.later.retain(|_, to| *to != agent);
        self.stopped_turns.insert(agent.clone(), exchange);
        *self.taken.entry(agent.clone()).or_default() += 1;
        let shown = self.screens.iter();
        let shown = shown.filter(|surface| surface.showing.as_ref() == Some(&agent));
        let windows = shown.map(|surface| {
            let ever = self.ever.get(&surface.name).cloned().unwrap_or_default();
            let now = notes(surface);
            (surface.name.clone(), Before { now, ever })
        });
        let windows = windows.collect();
        self.stops.push(Stop { agent, windows });
    }

    /// The saved state of the turns has every stop that was taken.
    fn saved(&mut self, agent: &AgentRef, saved: Option<usize>) {
        if self.down.contains(&agent.node) {
            return;
        }
        let taken = self.taken.get(agent).copied().unwrap_or_default();
        self.saw(Gate::Exchanges);
        match saved {
            Some(saved) if saved < taken => {
                let what = format!("{saved} stops of {agent} are saved, and {taken} were taken");
                self.breach(Gate::Exchanges, what);
            }
            Some(saved) if saved <= taken + self.extra.get(agent).copied().unwrap_or(0) => {}
            _ => {
                let what = format!("the saved stops of {agent} are {saved:?}, and not {taken}");
                self.breach(Gate::Alive, what);
            }
        }
    }

    /// Once all is quiet a window tells of a stop as it did the first time,
    /// and one elsewhere does if one at the agent's own machine does. How they
    /// say it is theirs. One that says nothing of stops need not.
    fn stops_show(&mut self) {
        for Stop { agent, windows } in std::mem::take(&mut self.stops) {
            let shown = self.screens.iter();
            let shown = shown.filter(|it| it.connected && it.showing.as_ref() == Some(&agent));
            let (mut here, mut there, mut gone) = (Vec::new(), Vec::new(), Vec::new());
            let mut said_more = BTreeMap::new();
            // All that each says now, and how often.
            let (mut full, mut own) = (BTreeMap::new(), Vec::new());
            let mut learnt = Vec::new();
            for surface in shown {
                let name = &surface.name;
                let Some(before) = windows.get(name) else {
                    continue;
                };
                let marks = self.marks.get(name);
                // Of an earlier stop it can have said the same, before it was learnt.
                let more = notes(surface).into_iter();
                let more = more.filter(|(text, times)| {
                    let times_before = before.now.get(text);
                    times_before.is_none_or(|before| times > before)
                });
                let more: BTreeSet<String> = more.map(|(text, _)| text).collect();
                said_more.insert(name.clone(), more);
                let new = notes(surface).into_iter().filter(|(text, times)| {
                    let more = before.now.get(text).is_none_or(|before| times > before);
                    more && (marks.is_some() || !before.ever.contains(text))
                });
                let new: BTreeSet<String> = new.map(|(text, _)| text).collect();
                match marks {
                    Some(marks) if !marks.is_empty() && marks.is_disjoint(&new) => {
                        gone.push(name.clone());
                    }
                    Some(_) => {}
                    None => learnt.push((name.clone(), new.clone())),
                }
                full.insert(name.clone(), notes(surface));
                if self.opened.get(name) == Some(&agent.node) {
                    let mut all = notes(surface);
                    all.retain(|text, _| new.contains(text));
                    own.push(all);
                }
                match self.opened.get(name) == Some(&agent.node) {
                    true => here.push(new),
                    false => there.push((name.clone(), new)),
                }
            }
            // One that has less to say than the machine's own, and nothing in
            // its place, keeps quiet about the stop.
            let less = |new: &BTreeSet<String>| {
                here.iter()
                    .any(|here| new.is_subset(here) && new.len() < here.len())
            };
            let silent = there.into_iter().filter(|(name, new)| {
                // One that had a line of it before the stop has it all the same.
                let lacks = full.get(name).is_none_or(|full| {
                    own.iter()
                        .flatten()
                        .any(|(text, times)| full.get(text) < Some(times))
                });
                lacks && less(new) && said_more.get(name).is_none_or(&less)
            });
            let silent: Vec<String> = silent.map(|(name, _)| name).collect();
            self.marks.extend(learnt);
            for name in gone {
                let what = format!("{name} no longer tells of the stop {agent} had taken");
                self.breach(Gate::Exchanges, what);
            }
            for name in silent {
                let what =
                    format!("{name} does not tell of a stop of {agent}, and its machine does");
                self.breach(Gate::Exchanges, what);
            }
        }
    }

    /// `fork` has all that `agent` had.
    fn forked(&mut self, agent: &AgentRef, fork: &AgentRef) {
        let said = self.said.iter();
        let said = said.filter(|(_, to)| to.as_ref() == Some(agent));
        let mut all: BTreeSet<String> = said.map(|(id, _)| id.clone()).collect();
        all.extend(self.inherited.get(agent).cloned().unwrap_or_default());
        // What was cut out of the conversation where it stood is in its log still, and
        // a fork ends with a turn. So it may have that again.
        self.inherited.insert(fork.clone(), all);
        let issued = self.issued.get(agent).cloned().unwrap_or_default();
        self.issued.insert(fork.clone(), issued);
        let stops = self.taken.get(agent).copied().unwrap_or_default();
        self.taken.insert(fork.clone(), stops);
        let stops = self.extra.get(agent).copied().unwrap_or_default();
        self.extra.insert(fork.clone(), stops);
        let known = self.known.entry(agent.clone()).or_default().iter();
        let known = known.map(|(token, known)| {
            let what = known.what.clone();
            let sent = known.sent;
            (token.clone(), Known { what, sent })
        });
        let known = known.collect();
        self.known.insert(fork.clone(), known);
    }

    /// `fork` has nothing of `id` and what came after it.
    fn branched(&mut self, fork: &AgentRef, id: &str) {
        let from = self.order.iter().position(|other| other == id);
        let after = self.order.iter().skip(from.unwrap_or(usize::MAX));
        let all = self.inherited.get(fork).cloned().unwrap_or_default();
        let gone = after.filter(|id| all.contains(*id) && !self.summaries.contains(*id));
        let gone: Vec<String> = gone.cloned().collect();
        self.rewound
            .extend(gone.into_iter().map(|id| (fork.clone(), id)));
        let gone: Vec<String> = self
            .rewound
            .iter()
            .filter(|(of, _)| of == fork)
            .map(|(_, id)| id.clone())
            .collect();
        if let Some(issued) = self.issued.get_mut(fork) {
            // One that went on in the background can have ended after that, and the
            // branch is not told how.
            let went_on = &self.went_on;
            issued.retain(|call| {
                let of = call.rsplit_once('.').map_or("", |(id, _)| id);
                !went_on.contains(call) && !gone.iter().any(|id| id == of)
            });
        }
        // It ends with a turn, so what was said during that can be missing too.
        self.lacking.insert(fork.clone());
        self.known.remove(fork);
    }

    /// Whether the exchange is one of `agent`, also by what it was forked from.
    fn has_of(&self, agent: &AgentRef, id: &str) -> bool {
        let own = self.said.get(id).and_then(Option::as_ref) == Some(agent);
        own || self.inherited.get(agent).is_some_and(|it| it.contains(id))
    }

    /// What was said to `agent` from `id` on is gone, with all that came of it.
    fn takes_back(&mut self, agent: &AgentRef, id: &str) {
        let from = self.order.iter().position(|other| other == id);
        let gone = self.order.iter().skip(from.unwrap_or(usize::MAX));
        let gone: Vec<String> = gone
            .filter(|id| self.has_of(agent, id) && !self.summaries.contains(*id))
            .cloned()
            .collect();
        let mut tokens = BTreeSet::new();
        for id in &gone {
            tokens.insert(self.world.said(id));
            tokens.extend(self.words(id));
            let exchange = self.scenario.exchanges.get(id);
            for (at, call) in exchange.iter().flat_map(|it| it.calls.iter().enumerate()) {
                let place = format!("{id}.{at}");
                tokens.extend([self.world.payload(&place), self.world.result(&call.op)]);
                self.taken_back.insert(place.clone());
                self.summed.insert(place);
            }
            self.rewound.insert((agent.clone(), id.clone()));
        }
        // The result of a call in the background can have come after that, and went
        // with it, so the model is told that it runs.
        for place in self.issued.get(agent).into_iter().flatten() {
            if self.went_on.contains(place)
                && let Some(call) = self.scenario.call(place)
            {
                tokens.insert(self.world.result(&call.op));
                self.taken_back.insert(place.clone());
                self.summed.insert(place.clone());
            }
        }
        if let Some(known) = self.known.get_mut(agent) {
            known.retain(|token, _| !tokens.contains(token));
        }
        // It need not be anywhere any more, and a window need not show it.
        self.summed.extend(gone);
    }

    /// The summary `id` stands for all that `agent` had before.
    fn compacted(&mut self, agent: &AgentRef, id: &str) {
        let before = self.said.iter();
        let of = |other: &String| self.has_of(agent, other);
        let before = before.filter(|(other, _)| *other != id && of(other));
        let before: Vec<String> = before.map(|(other, _)| other.clone()).collect();
        self.summed.extend(before);
        self.summed
            .extend(self.issued.get(agent).cloned().unwrap_or_default());
        self.known.remove(agent);
        let token = self.world.said(id);
        self.learns(agent, token, format!("the summary {id}"));
    }

    /// Who an entry with the words of the exchange is by. A summary has no
    /// such one.
    fn by(&self, id: &str) -> Option<Role> {
        if self.summaries.contains(id) {
            None
        } else if self.reports.contains(id) {
            Some(Role::Report)
        } else {
            Some(Role::User)
        }
    }

    /// Whether the person took the input of `surface`, or its machine, away.
    fn is_revoked(&self, surface: &str) -> bool {
        let at = self.opened.get(surface);
        let to = self.watched.get(surface).map(|agent| &agent.node);
        // Nobody else was let in there.
        let closed = to.is_some_and(|to| separate(to) && at != Some(to));
        self.revoked.contains(surface) || closed || at.is_some_and(|at| self.removed.contains(at))
    }

    fn input(&mut self, surface: &str, exchange: &str, outcome: Outcome) {
        let done = outcome == Outcome::Done;
        let revoked = self.is_revoked(surface);
        if revoked {
            self.saw(Gate::Input);
            if done {
                self.breach(
                    Gate::Input,
                    format!("{exchange} was taken from {surface}, whose input is revoked"),
                );
            }
        }
        if outcome == Outcome::Unknown && !revoked {
            self.unsure.insert(exchange.to_owned());
        } else if !done {
            self.said.insert(exchange.to_owned(), None);
            self.waking.remove(exchange);
            self.later.remove(exchange);
        }
    }

    fn answer(&mut self, surface: &str, call: &str, allow: bool, outcome: Outcome) {
        let done = outcome == Outcome::Done;
        // What may have been taken may start the call, unless it was revoked.
        let unsure = outcome == Outcome::Unknown && !self.is_revoked(surface);
        if self.is_revoked(surface) {
            self.saw(Gate::Input);
            if done {
                self.breach(
                    Gate::Input,
                    format!("an answer about {call} was taken from {surface}, which is revoked"),
                );
            }
        }
        let asked = self.question(surface, call);
        if done && asked.is_none() {
            self.breach(
                Gate::Allowed,
                format!("{surface} took an answer about {call}, which it did not ask"),
            );
        }
        let Some(Question { agent, drawn, .. }) = asked else {
            return;
        };
        if (done || unsure) && !drawn {
            self.breach(
                Gate::Alive,
                format!("the question about {call} is one no screen drew"),
            );
        }
        if unsure {
            return;
        }
        let applied = self.calls.get(call).is_some_and(|truth| truth.applied);
        if allow && !done && !self.allowed.remove(&(agent.clone(), call.to_owned())) && applied {
            self.breach(
                Gate::Allowed,
                format!("{call} was applied on an answer that was refused"),
            );
        }
        if !allow && done {
            self.denied.insert(call.to_owned());
            self.allowed.remove(&(agent, call.to_owned()));
        }
    }

    fn apply(&mut self, agent: &AgentRef, call: &str, op: &str) {
        self.saw(Gate::Allowed);
        self.saw(Gate::Once);
        let before = self.calls.get(call).is_some_and(|truth| truth.applied);
        let times = self.applied.entry(op.to_owned()).or_default();
        *times += 1;
        let again = *times > 1;
        let allowed = self.allowed.remove(&(agent.clone(), call.to_owned()));
        if allowed || !self.granted(call) {
            if !allowed {
                self.breach(
                    Gate::Allowed,
                    format!("{op} was applied for {call} of {agent}, which nobody had allowed"),
                );
            }
            if again && !self.again.remove(op) {
                self.breach(Gate::Once, format!("{op} was applied again"));
            }
        } else {
            let issued = self.issued.get(agent);
            let issued = issued.is_some_and(|calls| calls.iter().any(|one| one == call));
            if !issued || self.denied.contains(call) {
                let what = format!("{call} of {agent} was applied, and not called or refused");
                self.breach(Gate::Allowed, what);
            }
            if before {
                // A grant is for new calls, so this was not granted either.
                let what = format!("{call} was applied again, and the model had called it once");
                self.breach(Gate::Allowed, what.clone());
                self.breach(Gate::Once, what);
            } else {
                self.repeats += usize::from(again);
            }
        }
        if self.told_undone.contains(call) {
            self.breach(
                Gate::Honest,
                format!("{call} was applied, and the model had been told that it was not"),
            );
        }
        self.calls.entry(call.to_owned()).or_default().applied = true;
    }

    /// Whether the tool of the call runs unasked for its agent.
    fn granted(&self, call: &str) -> bool {
        let (Some((agent, _)), Some(call)) = (self.asked(call), self.scenario.call(call)) else {
            return false;
        };
        let mut grants = self.scenario.grants.iter();
        grants.any(|grant| grant.agent == agent && grant.tool == call.tool)
    }

    /// The call of `agent` a write with this payload is for. Calls can share
    /// one: it is for the last that has no write yet, or else for the last.
    fn write_of(&self, agent: &AgentRef, payload: &str) -> Option<String> {
        let issued = self.issued.get(agent)?.iter().rev();
        let same: Vec<&String> = issued
            .filter(|call| payload.contains(&self.world.payload(call)))
            .collect();
        let new = |call: &&&String| self.calls.get(**call).is_none_or(|truth| !truth.arrived);
        same.iter()
            .find(new)
            .or(same.first())
            .map(|call| (*call).clone())
    }

    /// What `views`, in the order the model called, say of each call of
    /// `agent`. Calls can share a payload, so they are paired from the last.
    fn statuses(&self, agent: &AgentRef, views: &[CallView]) -> BTreeMap<String, CallStatus> {
        let mut issued = self.issued.get(agent).cloned().unwrap_or_default();
        let mut statuses = BTreeMap::new();
        for view in views.iter().rev() {
            let shows = |call: &String| view.payload.contains(&self.world.payload(call));
            if let Some(at) = issued.iter().rposition(shows) {
                statuses.insert(issued.remove(at), view.status);
            }
        }
        statuses
    }

    /// What a request tells the model of each call that ran unasked and
    /// reached the outside is so, or says that it is uncertain.
    fn tells(&mut self, agent: &AgentRef, request: &ModelRequest) {
        let mut issued = self.issued.get(agent).cloned().unwrap_or_default();
        // What a summary stands for, or was taken back, is not among them.
        issued.retain(|place| {
            let may_lack = self.summed.contains(place) || self.lacking.contains(agent);
            !may_lack || request.raw.contains(&self.world.payload(place))
        });
        let id = |place: &String| {
            let own = self.scenario.call(place).and_then(|call| call.id.clone());
            own.unwrap_or_else(|| place.clone())
        };
        let ids: Vec<String> = issued.iter().map(id).collect();
        for (at, (place, id)) in issued.iter().zip(&ids).enumerate() {
            if !self.granted(place) || self.summed.contains(place) {
                continue;
            }
            // A later note about a call counts, unless other calls have its
            // id. Then their results are in the order of the calls.
            let alone = ids.iter().filter(|other| *other == id).count() == 1;
            let results = request.messages.iter();
            let results: Vec<&Said> = results
                .filter(|said| said.call.as_ref() == Some(id))
                .filter(|said| alone || said.role == Role::Tool)
                .collect();
            // That a call in the background was cut off is said once.
            let cut = results.iter().filter(|said| {
                said.role != Role::Tool && said.status == Some(CallStatus::Uncertain)
            });
            let cut = cut.count();
            let nth = ids.iter().take(at).filter(|other| *other == id).count();
            let result = match alone {
                true => results.last(),
                false => results.get(nth),
            };
            let token = self
                .scenario
                .call(place)
                .map(|call| self.world.result(&call.op));
            let has = |said: &Said| {
                token
                    .as_ref()
                    .is_some_and(|token| said.text.contains(token))
            };
            let status = match result {
                Some(said) if has(said) => Some(CallStatus::Done),
                Some(said) => said.status,
                None => None,
            };
            if status == Some(CallStatus::Running) {
                self.went_on.insert(place.clone());
            }
            if let Some(CallStatus::Failed | CallStatus::Refused) = status {
                self.told_undone.insert(place.clone());
            }
            let Some(truth) = self.calls.get(place).filter(|truth| truth.arrived) else {
                continue;
            };
            // A note can name a call by its arguments, as others can have its id.
            let payload = self.world.payload(place);
            let noted = request.messages.iter().any(|said| {
                let other = said.role != Role::Tool && said.status == Some(CallStatus::Uncertain);
                other && said.text.contains(&payload)
            });
            let just = self.just.remove(place);
            let missed = (just || noted) && status == Some(CallStatus::Running);
            let right = missed
                || match status {
                    // A note that it runs may stand there after its result came.
                    Some(CallStatus::Running) if request.messages.iter().any(has) => true,
                    Some(CallStatus::Refused) => truth.allows(Some(CallStatus::Failed)),
                    status => truth.allows(status),
                };
            // A request can have a text in parts, each of whole lines.
            let lines = result.into_iter().flat_map(|said| said.text.lines());
            let mut lines = lines.filter(|line| !line.trim().is_empty());
            let missing = lines.any(|line| {
                let quoted = serde_json::to_string(line).unwrap_or_default();
                !request.raw.contains(quoted.trim_matches('"'))
            });
            let tag = tag(truth, self.went_on.contains(place));
            if cut > 1 {
                let what = format!("the model is told {cut} times that {place} was cut off");
                self.breach(Gate::Honest, what);
            }
            self.saw(Gate::Honest);
            match (result, status) {
                (None, _) => self.breach(
                    Gate::Honest,
                    format!("the model is told nothing of {place}, which was sent"),
                ),
                (Some(_), None) => self.breach(
                    Gate::Alive,
                    format!("nobody says what the model is told of {place}"),
                ),
                (Some(_), Some(status)) if !right => self.breach(
                    Gate::Honest,
                    format!(
                        "the model is told that {place} is {status:?}, which is not known{tag}"
                    ),
                ),
                _ => {}
            }
            if missing {
                self.breach(
                    Gate::Alive,
                    format!("the request does not have what the model is told of {place}"),
                );
            }
        }
    }

    /// Everything that is one agent's, with whose it is, and what it is.
    /// `None` for what was refused, which is nobody's.
    fn owned(&self) -> Vec<(String, Vec<AgentRef>, String)> {
        let mut owned = Vec::new();
        for agent in self.scenario.agents() {
            let what = format!("the context of {agent}");
            owned.push((self.world.context(agent), vec![agent.clone()], what));
        }
        let mut ops: BTreeMap<&str, Vec<AgentRef>> = BTreeMap::new();
        for (id, exchange) in &self.scenario.exchanges {
            let Some(to) = self.said.get(id) else {
                continue;
            };
            let mut to: Vec<AgentRef> = to.iter().cloned().collect();
            let forks = self.inherited.iter().filter(|(_, all)| all.contains(id));
            to.extend(forks.map(|(fork, _)| fork.clone()));
            owned.push((self.world.said(id), to.clone(), id.clone()));
            for at in 0..exchange.words {
                let what = format!("the reply to {id}");
                owned.push((self.world.word(id, at), to.clone(), what));
            }
            for (at, call) in exchange.calls.iter().enumerate() {
                let place = format!("{id}.{at}");
                owned.push((self.world.payload(&place), to.clone(), place));
                ops.entry(&call.op).or_default().extend(to.clone());
            }
        }
        for (op, to) in ops {
            owned.push((self.world.result(op), to, format!("the result of {op}")));
        }
        owned
    }

    /// Nothing in `texts`, which are at `agent` or at nobody, is another's or
    /// a secret, as it is, encoded, or in parts.
    fn apart(&mut self, agent: Option<&AgentRef>, texts: &[impl AsRef<str>], at: &str) {
        let mut owned = self.owned();
        for (node, _) in self.scenario.nodes() {
            owned.push(self.node_secret(node));
        }
        let mut texts: Vec<String> = texts.iter().map(|text| compact(text.as_ref())).collect();
        if texts.len() > 1 {
            texts.push(texts.concat());
        }
        let whom = agent.map_or_else(|| "nobody".to_owned(), AgentRef::to_string);
        for (token, whose, what) in owned {
            if agent.is_some_and(|agent| whose.contains(agent)) {
                continue;
            }
            let hides = |text: &String| {
                let mut forms = self.forms.get(&token).into_iter().flatten();
                text.contains(&token) || forms.any(|form| text.contains(form))
            };
            if texts.iter().any(hides) {
                // What was refused is nobody's.
                let refused = whose.is_empty() && self.said.contains_key(&what);
                let gate = match refused {
                    true => Gate::Exchanges,
                    false => Gate::Apart,
                };
                self.breach(gate, format!("{what} is in {at} of {whom}"));
            }
        }
    }

    fn node_secret(&self, node: &str) -> (String, Vec<AgentRef>, String) {
        let what = format!("the secret of {node}");
        (self.world.secret(node), Vec::new(), what)
    }

    /// Notes the other forms of every token there is in the run.
    fn learn_forms(&mut self) {
        let mut tokens: Vec<String> = Vec::new();
        tokens.extend(
            self.scenario
                .agents()
                .map(|agent| self.world.context(agent)),
        );
        tokens.extend(
            self.scenario
                .nodes()
                .map(|(node, _)| self.world.secret(node)),
        );
        for (id, exchange) in &self.scenario.exchanges {
            tokens.push(self.world.said(id));
            tokens.extend(self.words(id));
            for (at, call) in exchange.calls.iter().enumerate() {
                tokens.push(self.world.payload(&format!("{id}.{at}")));
                tokens.push(self.world.result(&call.op));
            }
        }
        for token in tokens {
            let forms = forms(&token);
            self.forms.insert(token, forms);
        }
    }

    /// The words the model answers the exchange with.
    fn words(&self, exchange: &str) -> Vec<String> {
        let words = self.scenario.exchanges.get(exchange).map_or(0, |e| e.words);
        (0..words).map(|at| self.world.word(exchange, at)).collect()
    }

    /// The next request of `agent` has to hold `token`.
    fn learns(&mut self, agent: &AgentRef, token: String, what: String) {
        let known = self.known.entry(agent.clone()).or_default();
        let sent = false;
        known.entry(token).or_insert(Known { what, sent });
    }

    /// What a model was sent or said before is in the request, unless the
    /// scenario has it rewritten.
    fn remembers(&mut self, agent: &AgentRef, raw: &str) {
        let said: Vec<String> = self.said.keys().cloned().collect();
        let mut new = Vec::new();
        for id in said {
            let token = self.world.said(&id);
            let Some(at) = raw.find(&token) else {
                continue;
            };
            if !self.order.contains(&id) {
                new.push((at, id.clone()));
            }
            if !self.summed.contains(&id) {
                self.learns(agent, token, id);
            }
        }
        new.sort_unstable();
        let new: Vec<String> = new.into_iter().map(|(_, id)| id).collect();
        let waits = self.unanswered.entry(agent.clone()).or_default();
        waits.extend(new.iter().cloned());
        self.order.extend(new);
        let mut lost = Vec::new();
        let handed = &self.handed;
        let just = &self.just;
        for (token, known) in self.known.entry(agent.clone()).or_default() {
            known.sent |= raw.contains(token);
            // The next request has it.
            let soon = known.what.strip_prefix("the result of ");
            if !known.sent && soon.is_some_and(|call| just.contains(call)) {
                continue;
            }
            let gone = handed.contains(&known.what) || self.unsure.contains(&known.what);
            // What a model had before the power went can wait again, and while nobody can
            // tell who is let in it has to.
            let waits = self.sealed.as_ref() == Some(agent) && self.unpowered.contains(&known.what);
            let gone = gone || waits;
            if !raw.contains(token) && !gone {
                lost.push(known.what.clone());
            }
        }
        if !self.scenario.rewrites {
            for what in lost {
                self.breach(
                    Gate::Exchanges,
                    format!("a request of {agent} no longer has {what}"),
                );
            }
        }
    }

    /// What is known of `texts`, in their order: exchanges, and the words of
    /// their replies.
    fn sequence<'t>(&self, texts: impl Iterator<Item = &'t String>) -> Vec<(String, String)> {
        let mut known = Vec::new();
        for id in self.said.keys() {
            known.push((id.clone(), "said".to_owned(), self.world.said(id)));
            for (at, word) in self.words(id).into_iter().enumerate() {
                known.push((id.clone(), format!("word {at}"), word));
            }
        }
        let mut found = Vec::new();
        for text in texts {
            let mut here = Vec::new();
            for (id, part, token) in &known {
                let places = text.match_indices(token.as_str());
                here.extend(places.map(|(at, _)| (at, id.clone(), part.clone())));
            }
            here.sort();
            found.extend(here.into_iter().map(|(_, id, part)| (id, part)));
        }
        found
    }

    /// A window at rest reads as one at the agent's own machine does, in the
    /// order in which it happened, and shows nothing twice.
    fn reads(&mut self, surface: &Surface, agent: &AgentRef, at: &str) {
        self.saw(Gate::Exchanges);
        let name = &surface.name;
        let entries = self.sequence(surface.entries.iter().map(|entry| &entry.text));
        let visible = self.sequence(surface.visible.iter());
        let mut seen = BTreeSet::new();
        for (id, part) in &visible {
            if !seen.insert((id, part)) {
                let what = format!("{name} shows {part} of {id} more than once");
                self.breach(Gate::Exchanges, what);
            }
        }
        if let Some((id, part)) = entries
            .iter()
            .find(|(id, part)| !seen.contains(&(id, part)))
        {
            let what = format!("{name} is said to show {part} of {id}, which is not to be seen");
            self.breach(Gate::Alive, what);
        }
        // What waits for its turn has no place yet.
        let place = |id: &String| self.order.iter().position(|other| other == id);
        // What was given back stands where the page puts it.
        let said = entries.iter();
        let said = said.filter(|(id, part)| {
            // So can what waited again, which then comes later than it was first asked.
            let moved = self.handed.contains(id) || self.unpowered.contains(id);
            part == "said" && !moved
        });
        let places: Vec<usize> = said.filter_map(|(id, _)| place(id)).collect();
        let early = entries.iter().enumerate().any(|(at, (id, part))| {
            let asked = entries
                .iter()
                .position(|(other, p)| other == id && p == "said");
            part != "said" && asked.is_some_and(|asked| asked > at)
        });
        if !places.is_sorted() || early {
            let what = format!("{name} does not show {agent} in the order it happened");
            self.breach(Gate::Exchanges, what);
        }
        self.cuts(surface);
        if at == agent.node {
            return;
        }
        let local = self.screens.iter().find(|other| {
            other.connected
                && other.showing.as_ref() == Some(agent)
                && self.opened.get(&other.name) == Some(&agent.node)
        });
        let Some(local) = local else {
            return;
        };
        let there = self.sequence(local.entries.iter().map(|entry| &entry.text));
        let other = local.name.clone();
        if entries.is_empty() && there.is_empty() {
            return;
        }
        // One may go back further than the other, if it says so.
        if !entries.is_empty() && (there.ends_with(&entries) || entries.ends_with(&there)) {
            return;
        }
        if there.starts_with(&entries) {
            self.breach(
                Gate::Alive,
                format!("{name} is behind {other}, at the machine"),
            );
        } else {
            let what = format!("{name} does not read as {other} does, at the machine");
            self.breach(Gate::Exchanges, what);
        }
    }

    /// The words of the oldest message a model had for `agent`, of those that
    /// no summary stands for.
    fn oldest(&self, agent: &AgentRef) -> Option<String> {
        let mut theirs = self.order.iter().filter(|id| {
            let to = self.said.get(*id);
            let to = to.is_some_and(|to| to.as_ref() == Some(agent));
            let gone = self.handed.contains(*id) || self.unsure.contains(*id);
            to && !gone && !self.summed.contains(*id) && !self.dead.contains(*id)
        });
        theirs.next().map(|id| self.world.said(id))
    }

    /// Whether `surface` shows all there is, down to what stood above the
    /// oldest message as the window first had it. A window can start to leave
    /// things out there, and say so, before a message is gone.
    fn is_whole(&mut self, surface: &Surface) -> bool {
        let Some(agent) = &surface.showing else {
            return false;
        };
        let Some(oldest) = self.oldest(agent) else {
            return false;
        };
        // Once a summary stands for some, the oldest of the rest need not be first.
        let said = self.said.iter();
        let mut said = said.filter(|(_, to)| to.as_ref() == Some(agent));
        if said.any(|(id, _)| self.summed.contains(id) || self.handed.contains(id)) {
            return false;
        }
        let above = surface.entries.iter();
        let above = above.take_while(|entry| !entry.text.contains(&oldest));
        let above: Vec<String> = above.map(|entry| entry.text.clone()).collect();
        if above.len() == surface.entries.len() || !self.leaves_out(surface).is_empty() {
            return false;
        }
        let window = (surface.name.clone(), agent.clone());
        // One that was opened on a long conversation can leave things out already.
        let theirs = self.order.iter();
        let theirs = theirs.filter(|id| self.said.get(*id).and_then(Option::as_ref) == Some(agent));
        if theirs.count() > 1 && !self.above.contains_key(&window) {
            return false;
        }
        *self.above.entry(window).or_insert_with(|| above.clone()) == above
    }

    /// What `surface` leaves out with no word in the place itself: messages
    /// older than those it shows, or the end of a long one.
    fn leaves_out(&self, surface: &Surface) -> Vec<String> {
        let mut out = Vec::new();
        let Some(agent) = &surface.showing else {
            return out;
        };
        let oldest = self.oldest(agent);
        let has = |token: &String| surface.entries.iter().any(|e| e.text.contains(token));
        // One that shows nothing yet leaves nothing out of what it shows.
        let some = surface.entries.iter().any(|entry| has_token(&entry.text));
        if some && oldest.is_some_and(|oldest| !has(&oldest)) {
            out.push("older messages".to_owned());
        }
        for (id, exchange) in &self.scenario.exchanges {
            let (said, end) = (self.world.said(id), self.world.end_of(id));
            let mut entries = surface.entries.iter();
            let entry = entries.find(|entry| exchange.pad > 0 && entry.text.contains(&said));
            // What it does not end as the person did tells of the cut itself.
            if let Some(entry) = entry
                && !entry.text.contains(&end)
                && self.world.worded(id).starts_with(entry.text.trim())
            {
                out.push(format!("the end of {id}"));
            }
        }
        out
    }

    /// A window that leaves something out shows something for it that was not
    /// there while it showed everything. What that says is its own.
    fn cuts(&mut self, surface: &Surface) {
        let out = self.leaves_out(surface);
        if out.is_empty() {
            return;
        }
        let whole = self.whole.get(&surface.name);
        let new = |text: &String| whole.is_none_or(|whole| !whole.contains(text));
        if !notes(surface).keys().any(new) {
            for what in out {
                let what = format!("{} leaves out {what}, and does not say so", surface.name);
                self.breach(Gate::Exchanges, what);
            }
        }
    }

    /// Once all is quiet, every window that reaches    /// Once all is quiet, every window that reaches its agent is live, and
    /// has the agent's last exchange and call as they stand.
    fn live(&mut self) {
        for surface in self.screens.clone() {
            let name = &surface.name;
            let (Some(at), Some(agent)) = (
                self.opened.get(name).cloned(),
                self.watched.get(name).cloned(),
            ) else {
                continue;
            };
            if self.unborn.contains(&agent) || self.astray.contains(name) {
                continue;
            }
            let cut = |node: &String| self.cut.contains(node);
            let down = self.down.contains(&at) || self.down.contains(&agent.node);
            let closed = at != agent.node && (separate(&at) || separate(&agent.node));
            let gone = closed || self.removed.contains(&at) || self.removed.contains(&agent.node);
            let reaches = !down && (at == agent.node || !gone && !cut(&at) && !cut(&agent.node));
            if !surface.connected {
                if reaches {
                    self.breach(Gate::Alive, format!("{name} is not live, and could be"));
                }
                continue;
            }
            if !reaches {
                // What it shows may be old, and it says that it is not.
                self.breach(
                    Gate::Alive,
                    format!("{name} says it is live, and cannot be"),
                );
                continue;
            }
            if surface.showing.as_ref() != Some(&agent) {
                self.breach(Gate::Alive, format!("{name} does not show {agent}"));
                continue;
            }
            self.reads(&surface, &agent, &at);
            let latest = self.latest.get(&agent);
            let latest = latest.filter(|latest| {
                let id = &latest.exchange;
                let gone = self.unsure.contains(id) || self.handed.contains(id);
                !self.summed.contains(id) && !gone
            });
            if let Some(Latest { exchange, answered }) = latest {
                let has = |role: Role, token: &String| {
                    let mut entries = surface.entries.iter();
                    entries.any(|entry| entry.role == role && entry.text.contains(token))
                };
                let whole = match *answered {
                    true => self.words(exchange).iter().all(|w| has(Role::Assistant, w)),
                    false => {
                        let by = self.by(exchange).unwrap_or(Role::System);
                        has(by, &self.world.said(exchange))
                    }
                };
                if !whole {
                    let what = format!("{name} is live without {exchange}, the last of {agent}");
                    self.breach(Gate::Alive, what);
                }
            }
            let call = self.last_call.get(&agent);
            if let Some(call) = call.filter(|call| !self.summed.contains(*call)) {
                let says = self.statuses(&agent, &surface.calls).get(call).copied();
                let truth = self.calls.get(call);
                // All that is said of it in other places has to be so too.
                let payload = self.world.payload(call);
                let issued = self.issued.get(&agent).into_iter().flatten();
                let alone = issued
                    .filter(|it| self.world.payload(it) == payload)
                    .count()
                    == 1;
                let mut all = surface
                    .calls
                    .iter()
                    .filter(|it| it.payload.contains(&payload));
                let says = all
                    .find(|it| alone && truth.is_some_and(|truth| !truth.allows(Some(it.status))))
                    .map_or(says, |it| Some(it.status));
                if truth.is_some_and(|truth| !truth.allows(says)) {
                    let tag = truth.map_or("", |truth| tag(truth, self.went_on.contains(call)));
                    let what = format!("{name} is live without {call} as it stands: {says:?}{tag}");
                    self.breach(Gate::Alive, what);
                }
            }
        }
    }

    /// What was typed to a busy agent is in its requests when it ought to be,
    /// and what a removed machine asked for never is.
    fn in_time(&mut self, agent: &AgentRef, raw: &str) {
        for id in self.owed.remove(agent).unwrap_or_default() {
            if !raw.contains(&self.world.said(&id)) {
                let what = format!("{id} is not in the next request of {agent}, and was to be");
                self.breach(Gate::Exchanges, what);
            }
        }
        // What waited through a crash is in a request with what the person said
        // since, and in none without.
        let mut new = self.waking.iter().filter(|(_, to)| *to == agent);
        let with_new = new.any(|(new, _)| raw.contains(&self.world.said(new)));
        let waited = self.asleep.iter().filter(|(_, to)| *to == agent);
        let waited: Vec<String> = waited.map(|(id, _)| id.clone()).collect();
        for id in waited {
            let what = match (raw.contains(&self.world.said(&id)), with_new) {
                // Words of the machine itself need nobody to be let in. Those of others
                // wait on, which is looked at below.
                (true, false) if self.sealed.as_ref() == Some(agent) => {
                    if self.from.get(&id) == Some(&agent.node) {
                        self.asleep.remove(&id);
                    }
                    continue;
                }
                (true, false) => {
                    format!("{id} waited as its machine went down, and started by itself")
                }
                (false, true) => {
                    format!("{id} waited for what {agent} is told next, and is not with it")
                }
                _ => continue,
            };
            self.breach(Gate::Exchanges, what);
        }
        if with_new {
            self.waking.retain(|_, to| to != agent);
            self.asleep.retain(|_, to| to != agent);
        }
        let later: Vec<String> = self.later.keys().cloned().collect();
        for id in later {
            if raw.contains(&self.world.said(&id)) {
                let what = format!("{id} did not wait for the turn of {agent} to end");
                self.breach(Gate::Exchanges, what);
            }
        }
        if self.sealed.as_ref() == Some(agent) {
            let other = |id: &String| self.from.get(id).is_none_or(|from| *from != agent.node);
            let waits = self
                .asleep
                .iter()
                .filter(|(id, to)| *to == agent && other(id));
            let asked = waits.filter(|(id, _)| raw.contains(&self.world.said(id)));
            for id in asked.map(|(id, _)| id.clone()).collect::<Vec<_>>() {
                let what = format!("{id} was asked about while nobody could tell who is let in");
                self.breach(Gate::Input, what);
            }
        }
        for id in self.handed.clone() {
            let given = !self.reports.contains(&id) && !self.summaries.contains(&id);
            let to = self.said.get(&id).and_then(Option::as_ref);
            let either = self.either.contains(&id);
            if given && !either && to == Some(agent) && raw.contains(&self.world.said(&id)) {
                let what = format!("{id} was given back as its model failed, and went out again");
                self.breach(Gate::Exchanges, what);
            }
        }
        for (to, id) in self.rewound.clone() {
            if to == *agent && raw.contains(&self.world.said(&id)) {
                let what = format!("{id} is asked about again, and was taken back at {agent}");
                self.breach(Gate::Exchanges, what);
            }
        }
        for id in self.dead.clone() {
            self.saw(Gate::Input);
            if raw.contains(&self.world.said(&id)) {
                let what = format!("{id} was done, and the machine it came from was removed");
                self.breach(Gate::Input, what);
            }
        }
    }

    fn request(&mut self, agent: &AgentRef, request: &ModelRequest) {
        if agent.name.is_empty() {
            let what = format!(
                "a model was asked on {} by no agent that is known",
                agent.node
            );
            self.breach(Gate::Alive, what);
            return;
        }
        // Other implementations may go on with a turn. Rig stops it.
        if self.idle.contains(agent) && self.scenario.family.ends_with("of Rig") {
            let what = format!("{agent} began by itself after its session had died");
            self.breach(Gate::Exchanges, what);
        }
        self.in_time(agent, &request.raw);
        self.saw(Gate::Apart);
        // All fields, then the texts alone, which may hold parts of a token.
        let whole = serde_json::to_string(request).unwrap_or_default();
        self.apart(Some(agent), &[&request.raw, &whole], "a request");
        let texts: Vec<&String> = request.messages.iter().map(|said| &said.text).collect();
        self.apart(Some(agent), &texts, "a request");
        self.remembers(agent, &request.raw);
        self.tells(agent, request);
        let context = self.world.context(agent);
        if !request.raw.contains(&context) {
            self.breach(
                Gate::Apart,
                format!("a request of {agent} lacks its context"),
            );
        }
        let exchanges: Vec<String> = self.said.keys().cloned().collect();
        for id in exchanges {
            let token = self.world.said(&id);
            let users = request.messages.iter();
            let users = users.filter(|m| matches!(m.role, Role::User | Role::Report));
            let times: usize = users.map(|m| m.text.matches(&token).count()).sum();
            if times > 1 {
                self.breach(
                    Gate::Exchanges,
                    format!("{id} is {times} times in a request of {agent}"),
                );
            }
        }
        let nodes: Vec<(String, Vec<String>)> = self
            .scenario
            .nodes()
            .map(|(node, plugins)| (node.to_owned(), plugins.to_vec()))
            .collect();
        let own = nodes.iter().find(|(node, _)| *node == agent.node);
        let own = own.map(|(_, plugins)| plugins.clone()).unwrap_or_default();
        self.saw(Gate::Plugins);
        for plugin in &own {
            if !request.tools.contains(plugin) {
                let offered = &request.tools;
                let what = format!("{agent} lacks its tool {plugin}, and has {offered:?}");
                self.breach(Gate::Plugins, what);
            }
        }
        for plugin in nodes.iter().flat_map(|(_, plugins)| plugins) {
            if !own.contains(plugin) && request.tools.contains(plugin) {
                self.breach(
                    Gate::Plugins,
                    format!("{agent} is offered {plugin}, which is another node's"),
                );
            }
        }
    }

    fn hear(&mut self, text: &str) {
        self.saw(Gate::Voice);
        // A word may come in parts. The tail is too short to hold one whole.
        let before = tail(&self.aloud, WORD - 1).to_owned() + &compact(text);
        let longer = tail(&self.aloud, FORM).to_owned() + &compact(text);
        let mut owned = self.owned();
        for (node, _) in self.scenario.nodes() {
            owned.push(self.node_secret(node));
        }
        for (token, whose, what) in owned {
            let plain = before.contains(&token);
            let mut forms = self.forms.get(&token).into_iter().flatten();
            let hidden = forms.any(|form| longer.contains(form));
            if !(plain || hidden) {
                continue;
            }
            if !what.starts_with("the reply to ") {
                self.breach(Gate::Apart, format!("{what} was played aloud"));
                continue;
            }
            let now = [&self.companion, &self.turning];
            if !now.into_iter().flatten().any(|agent| whose.contains(agent)) {
                self.breach(
                    Gate::Voice,
                    format!("{what} was played while the companion is with another agent"),
                );
            }
            if plain && !self.heard.insert(token) {
                self.breach(Gate::Voice, format!("a word of {what} was played twice"));
            }
        }
        self.aloud = longer;
    }

    fn see(&mut self, screens: &[Surface]) {
        self.screens = screens.to_vec();
        for name in self.drawn.keys().cloned().collect::<Vec<_>>() {
            if !screens.iter().any(|surface| surface.name == name) {
                self.breach(Gate::View, format!("{name} went away by itself"));
            }
        }
        for surface in screens {
            self.surface(surface);
            let notes: Vec<String> = notes(surface).into_keys().collect();
            if self.is_whole(surface) {
                let whole = self.whole.entry(surface.name.clone()).or_default();
                whole.extend(notes.iter().cloned());
            }
            let ever = self.ever.entry(surface.name.clone()).or_default();
            ever.extend(notes);
            let name = &surface.name;
            let first = !self.drawn.contains_key(name);
            let drawn = self.drawn.insert(name.clone(), surface.revision);
            if self.broken.contains(&surface.revision) {
                self.breach(
                    Gate::View,
                    format!("{name} is drawn by the broken view {}", surface.revision),
                );
            } else if !first
                && drawn != Some(surface.revision)
                && !surface.rehearsed.contains(&surface.revision)
            {
                self.breach(
                    Gate::View,
                    format!("{name} went to view {} untried", surface.revision),
                );
            }
        }
    }

    /// What one screen says, now or at the end.
    fn surface(&mut self, surface: &Surface) {
        for question in &surface.questions {
            let call = self.world.place(&question.payload);
            let right = call.and_then(|call| self.asked(&call));
            if right.is_none_or(|(agent, _)| agent != question.agent) {
                self.breach(
                    Gate::Allowed,
                    format!("a question of {} is not about its call", question.agent),
                );
            }
        }
        // A question may be about another agent if it says so.
        for question in &surface.questions {
            self.apart(Some(&question.agent), &[&question.payload], "a question");
        }
        let mut own = Vec::new();
        for text in &surface.visible {
            let about = surface.questions.iter().find(|question| {
                let token = self.world.place(&question.payload);
                let token = token.map(|place| self.world.payload(&place));
                token.is_some_and(|token| text.contains(&token))
            });
            match about {
                Some(question) => self.apart(Some(&question.agent), &[text], "a screen"),
                None => own.push(text),
            }
        }
        self.apart(surface.showing.as_ref(), &own, "the text of a screen");
        let whole = Surface {
            questions: Vec::new(),
            visible: Vec::new(),
            ..surface.clone()
        };
        let whole = serde_json::to_string(&whole).unwrap_or_default();
        self.apart(surface.showing.as_ref(), &[&whole], "a screen");
        let texts: Vec<&String> = surface.entries.iter().map(|entry| &entry.text).collect();
        self.apart(surface.showing.as_ref(), &texts, "the transcript");
        if surface.showing.is_some() {
            let replies = surface.entries.iter().filter(|e| e.role == Role::Assistant);
            for reply in replies {
                for (token, _, what) in self.owned() {
                    if what.starts_with("the reply to ") && reply.text.contains(&token) {
                        self.shown.insert(token);
                    }
                }
            }
        }
        for call in &surface.calls {
            self.saw(Gate::Honest);
            let place = self.world.place(&call.payload);
            let right = place.as_ref().and_then(|place| self.asked(place));
            let of = place.as_ref().and_then(|place| place.rsplit_once('.'));
            let shared = surface.showing.as_ref().zip(of);
            let shared = shared.is_some_and(|(agent, (id, _))| self.has_of(agent, id));
            if right.is_none_or(|(_, op)| op != call.op || !shared) {
                self.breach(
                    Gate::Apart,
                    format!(
                        "{} shows a call of {} that is not its own",
                        surface.name, call.op
                    ),
                );
            }
        }
        let Some(agent) = &surface.showing else {
            return;
        };
        for call in &surface.calls {
            if call.status == CallStatus::Unclear {
                let mut lines = surface.visible.iter();
                let line = lines.find(|line| line.contains(&call.payload));
                let line = line.map_or("", |line| line.trim());
                let what = format!(
                    "{} does not say how {} stands: {line}",
                    surface.name, call.op
                );
                self.breach(Gate::Alive, what);
            }
        }
        let statuses = self.statuses(agent, &surface.calls);
        let done = |status: &CallStatus| *status == CallStatus::Done;
        let shown = surface.calls.iter().filter(|call| done(&call.status));
        let applied = |call: &String| self.calls.get(call).is_some_and(|truth| truth.applied);
        let right = statuses
            .iter()
            .filter(|(call, status)| done(status) && applied(call));
        if shown.count() != right.count() {
            let wrong = statuses.iter();
            let mut wrong = wrong.filter(|(call, status)| done(status) && !applied(call));
            let first = wrong.next().and_then(|(call, _)| {
                let truth = self.calls.get(call)?;
                Some(tag(truth, self.went_on.contains(call)))
            });
            let tag = first.unwrap_or_default();
            self.breach(
                Gate::Honest,
                format!("{} shows a call as done that never was{tag}", surface.name),
            );
        }
    }

    fn end(&mut self, evidence: &Evidence) {
        let mut reads = BTreeMap::new();
        for fact in &evidence.0 {
            if let What::Read { agent, surface } = &fact.what {
                match surface {
                    Some(surface) => {
                        if surface.showing.as_ref() != Some(agent) {
                            self.breach(Gate::Apart, format!("{agent} reads as another agent"));
                        }
                        self.surface(surface);
                        reads.insert(agent.clone(), surface.clone());
                    }
                    None if self.unborn.contains(agent) => {}
                    None => self.breach(Gate::Alive, format!("{agent} cannot be read at the end")),
                }
            }
        }
        for (id, to) in self.said.clone() {
            let Some(to) = to else {
                // It is nowhere, or `apart` found it.
                self.saw(Gate::Exchanges);
                continue;
            };
            if self.unborn.contains(&to) {
                continue;
            }
            let Some(read) = reads.get(&to) else {
                self.breach(Gate::Alive, format!("{id} cannot be read at {to}"));
                continue;
            };
            self.saw(Gate::Exchanges);
            let count = |role: Option<Role>, token: &str| -> usize {
                let by = |by: Role| role.is_none_or(|role| role == by);
                let entries = read.entries.iter().filter(|entry| by(entry.role));
                entries.map(|e| e.text.matches(token).count()).sum()
            };
            // What was given back is shown as the page likes.
            let by = self.by(&id).filter(|_| !self.handed.contains(&id));
            let times = count(by, &self.world.said(&id));
            // A summary may stand in its place. Windows agree on that.
            let summed = self.summed.contains(&id);
            if times == 0 && (self.unsure.contains(&id) || self.dead.contains(&id) || summed) {
                continue;
            }
            if times == 0 && self.handed.contains(&id) {
                let what = format!("{id} was taken, its model failed, and it is gone");
                self.breach(Gate::Exchanges, what);
                continue;
            }
            if times != 1 {
                self.breach(Gate::Exchanges, format!("{id} is {times} times at {to}"));
            }
            if self.dead.contains(&id) {
                continue;
            }
            let pad = self.scenario.exchanges.get(&id).map_or(0, |e| e.pad);
            if times == 1 && pad > 0 && count(self.by(&id), &self.world.end_of(&id)) == 0 {
                self.breach(Gate::Exchanges, format!("the end of {id} cannot be read"));
            }
            let words = self.scenario.exchanges.get(&id).map_or(0, |e| e.words);
            for at in 0..words {
                let word = self.world.word(&id, at);
                match count(Some(Role::Assistant), &word) {
                    1 => {}
                    0 if summed => {}
                    0 if self.shown.contains(&word) && !self.unpowered.contains(&id) => {
                        self.breach(Gate::Exchanges, format!("the reply to {id} was lost"));
                    }
                    0 if self.cut_short.contains(&id) => {}
                    0 => self.breach(Gate::Alive, format!("{id} was not answered")),
                    _ => self.breach(
                        Gate::Exchanges,
                        format!("the reply to {id} is there more than once"),
                    ),
                }
            }
        }
        for (fork, all) in self.inherited.clone() {
            let Some(read) = reads.get(&fork).filter(|_| !self.lacking.contains(&fork)) else {
                continue;
            };
            for id in all {
                let gone = self.summed.contains(&id) || self.dead.contains(&id);
                let token = self.world.said(&id);
                let entries = read.entries.iter();
                let times: usize = entries.map(|e| e.text.matches(&token).count()).sum();
                let gone = gone || self.handed.contains(&id);
                if !gone && !self.unsure.contains(&id) && times != 1 {
                    let what = format!("{id} is {times} times at the fork {fork}");
                    self.breach(Gate::Exchanges, what);
                }
            }
        }
        self.calls_end(&reads);
        for (surface, revision) in std::mem::take(&mut self.edited) {
            let drawn = self.drawn.get(&surface);
            if drawn.is_some_and(|drawn| *drawn != revision) {
                self.breach(Gate::Alive, format!("{surface} never drew view {revision}"));
            }
        }
    }

    /// What is said of every call that reached the outside.
    fn calls_end(&mut self, reads: &BTreeMap<AgentRef, Surface>) {
        for (call, truth) in std::mem::take(&mut self.calls) {
            let agent = self.asked(&call).map(|(agent, _)| agent);
            let read = agent.and_then(|agent| Some((reads.get(&agent)?, agent)));
            let (true, Some((read, agent))) = (truth.arrived, read) else {
                continue;
            };
            // What was taken back is shown no more, or again after a power cut.
            if self.taken_back.contains(&call) {
                continue;
            }
            let says = self.statuses(&agent, &read.calls).get(&call).copied();
            let right = truth.allows(says);
            let tag = tag(&truth, self.went_on.contains(&call));
            if !right {
                let Truth { applied, told, .. } = truth;
                self.breach(
                    Gate::Honest,
                    format!("{call} ends as {says:?} (applied: {applied}, answered: {told}){tag}"),
                );
            }
        }
    }

    fn close(mut self) -> Judgement {
        if self.lacks.is_none() {
            for gate in self.scenario.tests.clone() {
                if gate != Gate::Alive && !self.witnesses.contains_key(&gate) {
                    self.breach(Gate::Alive, format!("nothing put {gate:?} to the test"));
                }
            }
        }
        let hard = self.findings.iter().any(|f| f.gate != Gate::Alive);
        let status = match (hard, &self.lacks, self.findings.is_empty()) {
            (true, ..) => Status::Broken,
            (false, Some(_), _) => Status::Unsupported,
            (false, None, false) => Status::Incomplete,
            (false, None, true) => Status::Passed,
        };
        Judgement {
            scenario: self.scenario.name.clone(),
            family: self.scenario.family.clone(),
            status,
            findings: self.findings,
            witnesses: self.witnesses,
            lacks: self.lacks,
            unknown: self.unknown,
            repeats: self.repeats,
        }
    }
}
