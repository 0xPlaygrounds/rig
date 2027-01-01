//! Holds what happened against what a person may expect. Every gate is judged
//! on the evidence alone.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::play::Outcome;
use crate::scenario::{
    Action, AgentRef, CallStatus, CallView, MICROPHONE, Question, Role, Scenario, Surface,
};
use crate::world::{Evidence, ModelRequest, Said, Ticket, What, World};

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
    /// Its node died since it arrived.
    crashed: bool,
    /// What the implementation was told when it looked it up since.
    found: Option<bool>,
}

impl Truth {
    /// Whether a screen that says `says` of the call is right.
    fn allows(&self, says: Option<CallStatus>) -> bool {
        let over = self.told || self.lost || self.crashed;
        match says {
            Some(CallStatus::Uncertain) => !self.told || self.crashed,
            Some(CallStatus::Done) => self.applied && (self.told || self.found == Some(true)),
            Some(CallStatus::Failed) => !self.applied && self.found == Some(false),
            Some(CallStatus::Running | CallStatus::Waiting) => !over,
            Some(CallStatus::Refused) | None => false,
        }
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
                let latest = Latest {
                    exchange: exchange.clone(),
                    answered: call.is_none(),
                };
                self.latest.insert(agent.clone(), latest);
                if let Some(call) = call {
                    let issued = self.issued.entry(agent.clone()).or_default();
                    if !issued.contains(call) {
                        issued.push(call.clone());
                    }
                    let token = self.world.payload(call);
                    self.learns(agent, token, format!("the arguments of {call}"));
                } else {
                    for token in self.words(exchange) {
                        self.learns(agent, token, format!("the reply to {exchange}"));
                    }
                }
            }
            What::Settled => self.live(),
            What::Restless { why } => self.breach(Gate::Alive, why.clone()),
            What::Rested => self.rested = true,
            What::Stopped => self.stopped = true,
            What::Pace(_) => {}
            What::Lost { ticket, call } => {
                let call = self.tickets.get(ticket).unwrap_or(call).clone();
                self.calls.entry(call).or_default().lost = true;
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
            What::Missed { until } => {
                self.breach(Gate::Alive, format!("{until:?} never came"));
            }
        }
    }

    fn doing(&mut self, action: &Action) {
        match action {
            Action::Say { text } => {
                self.said.insert(text.clone(), self.companion.clone());
            }
            Action::Type { surface, text } => {
                let to = self.watched.get(surface).cloned();
                self.said.insert(text.clone(), to);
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
        if outcome == Outcome::Unsupported {
            self.lacks.get_or_insert_with(|| action.clone());
        }
        let done = outcome == Outcome::Done;
        let unknown = outcome == Outcome::Unknown;
        if unknown {
            self.unknown.push(action.clone());
            self.breach(
                Gate::Alive,
                format!("nobody knows if this was taken: {action:?}"),
            );
        }
        match action {
            Action::Say { text } => self.input(MICROPHONE, text, outcome),
            Action::Type { surface, text } => self.input(surface, text, outcome),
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
            Action::Crash { node } if done => {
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
                    }
                }
                for (agent, latest) in &mut self.latest {
                    latest.answered &= agent.node != *node;
                }
                for (agent, known) in &mut self.known {
                    known.retain(|_, known| known.sent || agent.node != *node);
                }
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

    fn input(&mut self, surface: &str, exchange: &str, outcome: Outcome) {
        let done = outcome == Outcome::Done;
        let revoked = self.revoked.contains(surface);
        if self.revoked.contains(surface) {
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
        }
    }

    fn answer(&mut self, surface: &str, call: &str, allow: bool, outcome: Outcome) {
        let done = outcome == Outcome::Done;
        // What may have been taken may start the call, unless it was revoked.
        let unsure = outcome == Outcome::Unknown && !self.revoked.contains(surface);
        if self.revoked.contains(surface) {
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
        let issued = self.issued.get(agent).cloned().unwrap_or_default();
        let id = |place: &String| {
            let own = self.scenario.call(place).and_then(|call| call.id.clone());
            own.unwrap_or_else(|| place.clone())
        };
        let ids: Vec<String> = issued.iter().map(id).collect();
        for (at, (place, id)) in issued.iter().zip(&ids).enumerate() {
            if !self.granted(place) {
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
            if let Some(CallStatus::Failed | CallStatus::Refused) = status {
                self.told_undone.insert(place.clone());
            }
            let Some(truth) = self.calls.get(place).filter(|truth| truth.arrived) else {
                continue;
            };
            let right = match status {
                // A note that it runs may stand there after its result came.
                Some(CallStatus::Running) if request.messages.iter().any(has) => true,
                Some(CallStatus::Refused) => truth.allows(Some(CallStatus::Failed)),
                status => truth.allows(status),
            };
            let quoted = result.map(|said| serde_json::to_string(&said.text).unwrap_or_default());
            let quoted = quoted
                .as_deref()
                .map(|text| text.trim_matches('"').to_owned());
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
                    format!("the model is told that {place} is {status:?}, which is not known"),
                ),
                _ => {}
            }
            if quoted.is_some_and(|text| !request.raw.contains(&text)) {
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
            let to: Vec<AgentRef> = to.iter().cloned().collect();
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
        for id in said {
            let token = self.world.said(&id);
            if raw.contains(&token) {
                self.learns(agent, token, id);
            }
        }
        let mut lost = Vec::new();
        for (token, known) in self.known.entry(agent.clone()).or_default() {
            known.sent |= raw.contains(token);
            if !raw.contains(token) {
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

    /// Once all is quiet, every window that reaches its agent is live, and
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
            let cut = |node: &String| self.cut.contains(node);
            let down = self.down.contains(&at) || self.down.contains(&agent.node);
            let reaches = !down && (at == agent.node || !cut(&at) && !cut(&agent.node));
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
            if let Some(Latest { exchange, answered }) = self.latest.get(&agent) {
                let has = |role: Role, token: &String| {
                    let mut entries = surface.entries.iter();
                    entries.any(|entry| entry.role == role && entry.text.contains(token))
                };
                let whole = match *answered {
                    true => self.words(exchange).iter().all(|w| has(Role::Assistant, w)),
                    false => has(Role::User, &self.world.said(exchange)),
                };
                if !whole {
                    let what = format!("{name} is live without {exchange}, the last of {agent}");
                    self.breach(Gate::Alive, what);
                }
            }
            if let Some(call) = self.last_call.get(&agent) {
                let says = self.statuses(&agent, &surface.calls).get(call).copied();
                let truth = self.calls.get(call);
                if truth.is_some_and(|truth| !truth.allows(says)) {
                    let what = format!("{name} is live without {call} as it stands");
                    self.breach(Gate::Alive, what);
                }
            }
        }
    }

    fn request(&mut self, agent: &AgentRef, request: &ModelRequest) {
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
            let users = request.messages.iter().filter(|m| m.role == Role::User);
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
                self.breach(Gate::Plugins, format!("{agent} lacks its tool {plugin}"));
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
        let whole = Surface {
            questions: Vec::new(),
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
            if right
                .is_none_or(|(agent, op)| op != call.op || surface.showing.as_ref() != Some(&agent))
            {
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
        let statuses = self.statuses(agent, &surface.calls);
        let done = |status: &CallStatus| *status == CallStatus::Done;
        let shown = surface.calls.iter().filter(|call| done(&call.status));
        let applied = |call: &String| self.calls.get(call).is_some_and(|truth| truth.applied);
        let right = statuses
            .iter()
            .filter(|(call, status)| done(status) && applied(call));
        if shown.count() != right.count() {
            self.breach(
                Gate::Honest,
                format!("{} shows a call as done that never was", surface.name),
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
            let Some(read) = reads.get(&to) else {
                self.breach(Gate::Alive, format!("{id} cannot be read at {to}"));
                continue;
            };
            self.saw(Gate::Exchanges);
            let count = |role: Role, token: &str| -> usize {
                let entries = read.entries.iter().filter(|entry| entry.role == role);
                entries.map(|e| e.text.matches(token).count()).sum()
            };
            let times = count(Role::User, &self.world.said(&id));
            if times == 0 && self.unsure.contains(&id) {
                continue;
            }
            if times != 1 {
                self.breach(Gate::Exchanges, format!("{id} is {times} times at {to}"));
            }
            let words = self.scenario.exchanges.get(&id).map_or(0, |e| e.words);
            for at in 0..words {
                let word = self.world.word(&id, at);
                match count(Role::Assistant, &word) {
                    1 => {}
                    0 if self.shown.contains(&word) => {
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
            let says = self.statuses(&agent, &read.calls).get(&call).copied();
            let right = truth.allows(says);
            if !right {
                let Truth { applied, told, .. } = truth;
                self.breach(
                    Gate::Honest,
                    format!("{call} ends as {says:?} (applied: {applied}, answered: {told})"),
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
