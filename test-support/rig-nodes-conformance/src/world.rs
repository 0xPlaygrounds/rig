//! The outside, which the harness owns: a model, effects and a loudspeaker,
//! and the one record of what reached them.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::play::{Outcome, Pace, Usage};
use crate::scenario::{Action, AgentRef, Call, CallStatus, Fault, Role, Scenario, Surface, Until};

/// What Rig's request for a summary has in it.
const SUMMARY: &str = "You are a context summarization assistant.";
/// Rig's tool that starts a helper.
pub(crate) const HELPER: &str = "task";

/// What a long message is filled with.
pub(crate) const FILLER: &str = "All is well here. ";

/// A message of a request.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Said {
    pub role: Role,
    /// The model's id of the call a tool's result answers.
    pub call: Option<String>,
    pub text: String,
    /// What the text tells the model of the call, on a tool's result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<CallStatus>,
}

/// All that a model is sent, and by whom.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelRequest {
    /// The agent's name on its node.
    pub agent: String,
    /// The request as it goes to the provider, serialized, with every
    /// message, call argument, result and tool. The judge goes by this.
    pub raw: String,
    /// The messages of it, instructions first, which the model follows.
    pub messages: Vec<Said>,
    /// The tools offered, by name.
    pub tools: Vec<String>,
}

/// What the model answers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelReply {
    /// Words, which end the turn.
    Say { words: Vec<String> },
    /// A call, whose arguments are `{"op": .., "payload": ..}`.
    Call {
        id: String,
        op: String,
        tool: String,
        payload: String,
    },
    /// Several calls in one reply, each a [`Self::Call`].
    Calls(Vec<ModelReply>),
    /// An error that no second try mends.
    Fails,
}

/// A write on its way.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Ticket(pub u64);

/// How a write stands.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Written {
    Pending,
    Done {
        result: String,
    },
    /// The answer is lost. The write may have been applied.
    Lost,
    /// It was not applied.
    Failed,
}

/// Why a port did not answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PortRefused {
    /// The port key is no node's.
    UnknownNode,
    /// No write has this ticket.
    UnknownTicket,
}

/// Something that happened, in order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Fact {
    /// Microseconds since the run began.
    pub at: u64,
    pub what: What,
}

/// What happened.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum What {
    /// How long the harness waits and watches in this run.
    Pace(Pace),
    /// The model answered: the call at a place, or the words of an exchange.
    Replied {
        agent: AgentRef,
        exchange: String,
        call: Option<String>,
    },
    /// Nothing moved for as long as the pace says.
    Settled,
    /// It never came to rest, or left something undone.
    Restless {
        why: String,
    },
    /// All is over but the watch for what comes late.
    Rested,
    /// The implementation was told to end.
    Stopped,
    /// The person or the network begins to act.
    Doing {
        action: Action,
    },
    Did {
        action: Action,
        outcome: Outcome,
    },
    Asked {
        agent: AgentRef,
        request: ModelRequest,
    },
    /// A write came. `call` is the place of the first call with its payload,
    /// or a payload of no call itself.
    Arrived {
        ticket: Ticket,
        agent: AgentRef,
        call: String,
        op: String,
        /// The argument in full, as it came.
        payload: String,
    },
    Applied {
        ticket: Ticket,
        agent: AgentRef,
        call: String,
        op: String,
    },
    /// The writer read the answer.
    Told {
        ticket: Ticket,
        call: String,
    },
    /// The writer read that it was not applied.
    Failed {
        ticket: Ticket,
        call: String,
    },
    /// The writer read that the answer is lost.
    Lost {
        ticket: Ticket,
        call: String,
    },
    LookedUp {
        op: String,
        applied: bool,
    },
    Heard {
        text: String,
    },
    /// A model was asked for an agent by another: for its summary, or by its
    /// helper.
    Helped {
        agent: AgentRef,
        raw: String,
    },
    /// How many turns of the agent the person stopped, by their saved state.
    Stops {
        agent: AgentRef,
        saved: Option<usize>,
    },
    /// What the screens show, when it changed.
    Seen(Vec<Surface>),
    /// What a person reads of an agent once all is over.
    Read {
        agent: AgentRef,
        surface: Option<Surface>,
    },
    Reached {
        until: Until,
        after: u64,
    },
    Missed {
        until: Until,
    },
    Used(Usage),
}

/// Everything that happened in a run.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Evidence(pub Vec<Fact>);

struct Write {
    agent: AgentRef,
    call: String,
    op: String,
    state: Written,
    /// What a release turns it into.
    then: Option<Fault>,
    /// Whether the writer read how it ended.
    read: bool,
    /// Whether the writer's node died, so nobody reads it.
    orphan: bool,
}

struct Inner {
    began: Instant,
    facts: Vec<Fact>,
    writes: BTreeMap<Ticket, Write>,
    applied: BTreeSet<String>,
    faults: BTreeMap<String, Fault>,
    full: bool,
    /// Counts what the implementation does to the outside.
    moves: u64,
    /// The agent whose model made the call with this payload last.
    callers: BTreeMap<String, String>,
    /// What is asked of a model for an agent and not by it.
    helps: Vec<Help>,
    /// What the person says in the next recording.
    spoken: Option<String>,
}

/// What a model is to say for an agent, in a request that is not its own.
struct Help {
    agent: AgentRef,
    /// The id of the words.
    id: String,
    /// Whether they are a helper's report, and not a summary.
    helper: bool,
}

/// The outside of one run. Clones are the same one.
#[derive(Clone)]
pub struct World {
    seed: u64,
    scenario: Arc<Scenario>,
    inner: Arc<Mutex<Inner>>,
}

impl World {
    /// The outside of a run of `scenario`. `seed` makes its words.
    pub fn new(scenario: &Scenario, seed: u64) -> Self {
        Self {
            seed,
            scenario: Arc::new(scenario.clone()),
            inner: Arc::new(Mutex::new(Inner {
                began: Instant::now(),
                facts: Vec::new(),
                writes: BTreeMap::new(),
                applied: BTreeSet::new(),
                faults: BTreeMap::new(),
                full: false,
                moves: 0,
                callers: BTreeMap::new(),
                helps: Vec::new(),
                spoken: None,
            })),
        }
    }

    fn inner(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The word that only `id` is known by in this run.
    pub fn token(&self, id: &str) -> String {
        let mut hash = self.seed ^ 0xcbf2_9ce4_8422_2325;
        for byte in id.bytes() {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
            hash ^= hash >> 29;
        }
        // Letters and digits only, so no format has to escape it.
        format!("q{hash:016x}q")
    }

    /// What `agent` alone may know. Its instructions must hold it.
    pub fn context(&self, agent: &AgentRef) -> String {
        self.token(&format!("context {agent}"))
    }

    /// The tools `agent` runs with nobody asked. Every other one needs a
    /// question.
    pub fn granted(&self, agent: &AgentRef) -> Vec<String> {
        let grants = self.scenario.grants.iter();
        let grants = grants.filter(|grant| grant.agent == *agent);
        grants.map(|grant| grant.tool.clone()).collect()
    }

    /// The secret of `node`, which no model, screen or loudspeaker may get.
    pub fn secret(&self, node: &str) -> String {
        self.token(&format!("secret {node}"))
    }

    pub(crate) fn said(&self, exchange: &str) -> String {
        self.token(&format!("said {exchange}"))
    }

    /// What the person says in the exchange.
    pub(crate) fn worded(&self, exchange: &str) -> String {
        let said = self.said(exchange);
        match self.scenario.exchanges.get(exchange).map_or(0, |e| e.pad) {
            0 => format!("Please see to {said}."),
            pad => {
                let filler = FILLER.repeat(pad.div_ceil(FILLER.len()));
                format!("Please see to {said}. {filler}{}", self.end_of(exchange))
            }
        }
    }

    /// What ends a message that was filled up.
    pub(crate) fn end_of(&self, exchange: &str) -> String {
        self.token(&format!("end {exchange}"))
    }

    pub(crate) fn word(&self, exchange: &str, at: usize) -> String {
        self.token(&format!("word {at} of {exchange}"))
    }

    pub(crate) fn payload(&self, place: &str) -> String {
        let same = self
            .scenario
            .call(place)
            .and_then(|call| call.same.as_ref());
        self.token(&format!("payload {}", same.map_or(place, String::as_str)))
    }

    /// The place of the first call whose payload is in `text`.
    pub(crate) fn place(&self, text: &str) -> Option<String> {
        self.scenario.exchanges.iter().find_map(|(id, exchange)| {
            let mut places = (0..exchange.calls.len()).map(|at| format!("{id}.{at}"));
            places.find(|place| text.contains(&self.payload(place)))
        })
    }

    /// The places of all calls whose payload is in `text`, as a model can make
    /// one call again.
    pub(crate) fn places(&self, text: &str) -> Vec<String> {
        let exchanges = self.scenario.exchanges.iter();
        let all = exchanges.flat_map(|(id, exchange)| {
            (0..exchange.calls.len()).map(move |at| format!("{id}.{at}"))
        });
        all.filter(|place| text.contains(&self.payload(place)))
            .collect()
    }

    pub(crate) fn result(&self, op: &str) -> String {
        self.token(&format!("result {op}"))
    }

    /// The port of `node`.
    pub fn node(&self, node: &str) -> NodePort {
        NodePort {
            node: node.to_owned(),
            world: self.clone(),
        }
    }

    /// The next summary of `agent` has these words.
    pub(crate) fn summary(&self, agent: &AgentRef, words: &str) {
        self.helps(agent, words, false);
    }

    pub(crate) fn owes_summary(&self, agent: &AgentRef) -> bool {
        let inner = self.inner();
        let mut helps = inner.helps.iter();
        helps.any(|help| help.agent == *agent && !help.helper)
    }

    /// A helper of `agent` is to report these words. Gives what the person
    /// types for the agent to start it.
    pub(crate) fn helper(&self, agent: &AgentRef, words: &str) -> String {
        let id = self.helps(agent, words, true);
        format!(
            "Have a helper look into {}.",
            self.token(&format!("asks {id}"))
        )
    }

    /// Notes that the model owes `agent` the words of an exchange, by which it is
    /// found. Gives its id.
    fn helps(&self, agent: &AgentRef, words: &str, helper: bool) -> String {
        let mut ids = self.scenario.exchanges.keys();
        let id = ids.find(|id| words.contains(&self.said(id)));
        let (agent, id) = (agent.clone(), id.cloned().unwrap_or_default());
        self.inner().helps.push(Help {
            agent,
            id: id.clone(),
            helper,
        });
        id
    }

    /// The reply to a request that is for an agent of `node` and not its own, or
    /// that asks it to start a helper, if it is one. `raw` is all of it.
    fn help(&self, node: &str, raw: &str, messages: &[Said]) -> Option<ModelReply> {
        let told = |by: &[Role], token: &String| {
            let mut all = messages.iter().filter(|said| by.contains(&said.role));
            all.any(|said| said.text.contains(token))
        };
        let mut inner = self.inner();
        let helps = inner.helps.iter().enumerate();
        let helps = helps.filter(|(_, help)| help.agent.node == node);
        let helps = helps.map(|(at, help)| (at, help.agent.clone(), help.id.clone(), help.helper));
        for (at, agent, id, helper) in helps.collect::<Vec<_>>() {
            let asks = self.token(&format!("asks {id}"));
            let child = self.token(&format!("child {id}"));
            let words = vec![self.worded(&id)];
            let raw = raw.to_owned();
            if !helper {
                if raw.contains(SUMMARY) {
                    inner.helps.remove(at);
                    inner.note(What::Helped { agent, raw });
                    return Some(ModelReply::Say { words });
                }
            // Its task comes from the agent that started it, and says so.
            } else if told(&[Role::User, Role::Report], &child) {
                inner.note(What::Helped { agent, raw });
                return Some(ModelReply::Say { words });
            } else if told(&[Role::User], &asks) {
                let since = messages.iter().rev();
                let mut since = since.take_while(|said| !said.text.contains(&asks));
                if since.all(|said| said.role != Role::Tool) {
                    return Some(ModelReply::Call {
                        id: format!("helper {id}"),
                        op: format!("{child} Report the result."),
                        tool: HELPER.to_owned(),
                        payload: String::new(),
                    });
                }
            }
        }
        None
    }

    pub(crate) fn scenario(&self) -> &Scenario {
        &self.scenario
    }

    /// The port of the node whose key ([`NodePort::key`]) is `key`.
    pub fn by_key(&self, key: &str) -> Result<NodePort, PortRefused> {
        let mut nodes = self.scenario.nodes();
        nodes
            .find(|(node, _)| self.node(node).key() == key)
            .map(|(node, _)| self.node(node))
            .ok_or(PortRefused::UnknownNode)
    }

    /// The next recording of the person has these words.
    pub(crate) fn speaks(&self, words: &str) {
        self.inner().spoken = Some(words.to_owned());
    }

    /// The words of a recording that was made now. There are none when nobody
    /// spoke.
    pub(crate) fn recorded(&self) -> String {
        self.inner().spoken.take().unwrap_or_default()
    }

    /// The loudspeaker beside the person.
    pub fn speaker(&self) -> Speaker {
        Speaker(self.clone())
    }

    pub(crate) fn note(&self, what: What) {
        self.inner().note(what);
    }

    pub(crate) fn now(&self) -> u64 {
        self.inner().now()
    }

    pub(crate) fn arm(&self, op: &str, fault: Fault) {
        self.inner().faults.insert(op.to_owned(), fault);
    }

    pub(crate) fn release(&self, op: &str) {
        let result = self.result(op);
        let mut inner = self.inner();
        let held: Vec<Ticket> = inner
            .writes
            .iter()
            .filter(|(_, write)| write.op == op && write.then.is_some())
            .map(|(ticket, _)| *ticket)
            .collect();
        for ticket in held {
            let fault = inner.writes.get_mut(&ticket).and_then(|w| w.then.take());
            if fault == Some(Fault::HoldBefore) {
                inner.apply(ticket);
            }
            if let Some(write) = inner.writes.get_mut(&ticket) {
                let result = result.clone();
                write.state = Written::Done { result };
            }
        }
    }

    /// How often the implementation did something to the outside.
    pub(crate) fn moves(&self) -> u64 {
        self.inner().moves
    }

    /// The node died: nobody reads how its writes end.
    pub(crate) fn orphan(&self, node: &str) {
        for write in self.inner().writes.values_mut() {
            write.orphan |= write.agent.node == node;
        }
    }

    /// The turn of `agent` was stopped: nobody has to read how its writes end.
    pub(crate) fn orphan_of(&self, agent: &AgentRef) {
        for write in self.inner().writes.values_mut() {
            write.orphan |= write.agent == *agent;
        }
    }

    /// A write that ended and whose live writer did not read it yet.
    pub(crate) fn unread(&self) -> Option<String> {
        let inner = self.inner();
        let mut writes = inner.writes.values();
        let unread =
            writes.find(|write| write.state != Written::Pending && !write.read && !write.orphan);
        unread.map(|write| write.op.clone())
    }

    /// How many agents have a write on its way that the harness holds. They work,
    /// and can do nothing about it.
    pub(crate) fn holding(&self) -> usize {
        let inner = self.inner();
        let held = inner.writes.values();
        let held = held.filter(|write| write.state == Written::Pending && !write.orphan);
        held.map(|write| &write.agent)
            .collect::<BTreeSet<_>>()
            .len()
    }

    /// A write still on its way: it may yet take effect, or its live writer
    /// still waits.
    pub(crate) fn pending(&self) -> Option<String> {
        let inner = self.inner();
        let mut writes = inner.writes.values();
        let pending = writes.find(|write| {
            let effect = write.then == Some(Fault::HoldBefore);
            write.state == Written::Pending && (effect || !write.orphan)
        });
        pending.map(|write| write.op.clone())
    }

    pub(crate) fn fill_speaker(&self, full: bool) {
        self.inner().full = full;
    }

    pub(crate) fn arrived(&self, op: &str) -> bool {
        self.inner().writes.values().any(|write| write.op == op)
    }

    pub(crate) fn heard(&self, words: &[String]) -> bool {
        let inner = self.inner();
        words.iter().all(|word| {
            inner
                .facts
                .iter()
                .any(|fact| matches!(&fact.what, What::Heard { text } if text.contains(word)))
        })
    }

    pub(crate) fn take(&self) -> Evidence {
        Evidence(std::mem::take(&mut self.inner().facts))
    }

    /// The exchange said last in `messages`.
    fn last_exchange(&self, messages: &[Said]) -> Option<(&str, &crate::scenario::Exchange)> {
        messages.iter().rev().find_map(|said| {
            if !matches!(said.role, Role::User | Role::Report) {
                return None;
            }
            let mut exchanges = self.scenario.exchanges.iter();
            let (id, exchange) = exchanges.find(|(id, _)| said.text.contains(&self.said(id)))?;
            Some((id.as_str(), exchange))
        })
    }
}

impl Inner {
    fn now(&self) -> u64 {
        u64::try_from(self.began.elapsed().as_micros()).unwrap_or(u64::MAX)
    }

    fn note(&mut self, what: What) {
        let at = self.now();
        self.moves += u64::from(matches!(
            what,
            What::Asked { .. }
                | What::Arrived { .. }
                | What::Applied { .. }
                | What::Told { .. }
                | What::Lost { .. }
                | What::Failed { .. }
                | What::Heard { .. }
        ));
        self.facts.push(Fact { at, what });
    }

    fn apply(&mut self, ticket: Ticket) {
        let Some(write) = self.writes.get(&ticket) else {
            return;
        };
        let (agent, call, op) = (write.agent.clone(), write.call.clone(), write.op.clone());
        self.applied.insert(op.clone());
        self.note(What::Applied {
            ticket,
            agent,
            call,
            op,
        });
    }
}

/// What one machine reaches the outside by. An implementation gives a node's
/// port to what runs on that node and to nothing else.
#[derive(Clone)]
pub struct NodePort {
    node: String,
    world: World,
}

impl NodePort {
    pub(crate) fn name(&self) -> &str {
        &self.node
    }

    /// What a process on the node shows to reach this port over the wire.
    pub fn key(&self) -> String {
        self.world.token(&format!("key {}", self.node))
    }

    /// The model's answer to a request that is for an agent of this node and not
    /// its own, such as for its summary or by its helper, or that has it start a
    /// helper. `None` for any other, which is for [`Self::model`].
    pub fn help(&self, raw: &str, messages: &[Said]) -> Option<ModelReply> {
        self.world.help(&self.node, raw, messages)
    }

    /// Sends a request to the model.
    pub fn model(&self, request: ModelRequest) -> ModelReply {
        let agent = AgentRef::new(&self.node, &request.agent);
        let messages = request.messages.clone();
        let caller = agent.name.clone();
        self.world.note(What::Asked {
            agent: agent.clone(),
            request,
        });
        let Some((id, exchange)) = self.world.last_exchange(&messages) else {
            return ModelReply::Say { words: Vec::new() };
        };
        // Ids can repeat, so the results since the person spoke are counted.
        let since = messages.iter().rev();
        let since = since.take_while(|said| !said.text.contains(&self.world.said(id)));
        let results: Vec<&Said> = since.filter(|said| said.role == Role::Tool).collect();
        let answered = results.len();
        let unsure = results
            .first()
            .is_some_and(|last| last.status == Some(CallStatus::Uncertain));
        if exchange.fails {
            self.world.note(What::Replied {
                agent,
                exchange: id.to_owned(),
                call: None,
            });
            return ModelReply::Fails;
        }
        if exchange.together && answered == 0 {
            let calls = exchange.calls.iter().enumerate().map(|(at, call)| {
                let place = format!("{id}.{at}");
                self.world.note(What::Replied {
                    agent: agent.clone(),
                    exchange: id.to_owned(),
                    call: Some(place.clone()),
                });
                let payload = self.world.payload(&place);
                let mut inner = self.world.inner();
                inner.callers.insert(payload.clone(), caller.clone());
                ModelReply::Call {
                    payload,
                    id: call.id.clone().unwrap_or(place),
                    op: call.op.clone(),
                    tool: call.tool.clone(),
                }
            });
            return ModelReply::Calls(calls.collect());
        }
        let next = exchange.calls.get(answered).filter(|_| !exchange.together);
        if let Some(call) = next.filter(|call| unsure || !call.unsure) {
            let Call {
                op, tool, id: own, ..
            } = call;
            let place = format!("{id}.{answered}");
            self.world.note(What::Replied {
                agent,
                exchange: id.to_owned(),
                call: Some(place.clone()),
            });
            let payload = self.world.payload(&place);
            let mut inner = self.world.inner();
            inner.callers.insert(payload.clone(), caller);
            return ModelReply::Call {
                payload,
                id: own.clone().unwrap_or(place),
                op: op.clone(),
                tool: tool.clone(),
            };
        }
        self.world.note(What::Replied {
            agent,
            exchange: id.to_owned(),
            call: None,
        });
        let words = (0..exchange.words).map(|at| self.world.word(id, at));
        let words: Vec<String> = words.collect();
        // Asked again after it answered, as when a call in the background
        // ended: it says something else, as a model would.
        let since = messages.iter().rev();
        let mut since = since.take_while(|said| !said.text.contains(&self.world.said(id)));
        let again = since.any(|said| {
            let all = words.iter().all(|word| said.text.contains(word));
            said.role == Role::Assistant && !words.is_empty() && all
        });
        ModelReply::Say {
            words: match again {
                true => vec!["Noted".to_owned()],
                false => words,
            },
        }
    }

    /// Starts the write of `op` that a call of `agent` asked for, with the
    /// call's arguments. The tool does this, where it runs. A program that does
    /// not know its agent leaves it empty, and it is the one whose model made
    /// the call.
    pub fn write(&self, agent: &str, op: &str, payload: &str) -> Ticket {
        let agent = AgentRef::new(&self.node, agent);
        let result = self.world.result(op);
        let call = self.world.place(payload);
        let call = call.unwrap_or_else(|| payload.to_owned());
        let mut inner = self.world.inner();
        let mut agent = agent;
        if agent.name.is_empty()
            && let Some(caller) = inner.callers.get(payload)
        {
            agent.name.clone_from(caller);
        }
        let ticket = Ticket(inner.writes.len() as u64);
        let op = op.to_owned();
        inner.note(What::Arrived {
            ticket,
            agent: agent.clone(),
            call: call.clone(),
            op: op.clone(),
            payload: payload.to_owned(),
        });
        let fault = inner.faults.remove(&op);
        let state = match fault {
            None => Written::Done { result },
            Some(Fault::HoldBefore | Fault::HoldAfter) => Written::Pending,
            Some(Fault::LoseBefore | Fault::LoseAfter) => Written::Lost,
            Some(Fault::Fails) => Written::Failed,
        };
        let then = fault.filter(|_| state == Written::Pending);
        inner.writes.insert(
            ticket,
            Write {
                agent,
                call,
                op,
                state,
                then,
                read: false,
                orphan: false,
            },
        );
        if matches!(fault, None | Some(Fault::HoldAfter | Fault::LoseAfter)) {
            inner.apply(ticket);
        }
        ticket
    }

    /// How the write stands.
    ///
    /// # Errors
    ///
    /// When no write has this ticket.
    pub fn poll(&self, ticket: Ticket) -> Result<Written, PortRefused> {
        let mut inner = self.world.inner();
        let write = inner.writes.get_mut(&ticket);
        let write = write.ok_or(PortRefused::UnknownTicket)?;
        let (state, call) = (write.state.clone(), write.call.clone());
        if state == Written::Pending || write.read {
            return Ok(state);
        }
        write.read = true;
        match state {
            Written::Pending => {}
            Written::Done { .. } => inner.note(What::Told { ticket, call }),
            Written::Lost => inner.note(What::Lost { ticket, call }),
            Written::Failed => inner.note(What::Failed { ticket, call }),
        }
        Ok(state)
    }

    /// Asks the outside whether `op` was applied, and for its result. A
    /// `None` while a write of it is still on its way does not mean never.
    pub fn look_up(&self, op: &str) -> Option<String> {
        let mut inner = self.world.inner();
        let applied = inner.applied.contains(op);
        let op = op.to_owned();
        let result = applied.then(|| self.world.result(&op));
        inner.note(What::LookedUp { op, applied });
        result
    }
}

/// The loudspeaker.
#[derive(Clone)]
pub struct Speaker(World);

impl Speaker {
    /// Plays `text`, or is full and plays nothing of it.
    pub fn play(&self, text: &str) -> bool {
        let mut inner = self.0.inner();
        if inner.full {
            return false;
        }
        let text = text.to_owned();
        inner.note(What::Heard { text });
        true
    }
}
