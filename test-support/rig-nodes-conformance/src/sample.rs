//! A small implementation, all in this process, which keeps every promise,
//! and can break each on purpose ([`Fault`]). It shows that the judge passes
//! what is right and finds what is not. It is no design to copy.

use std::collections::{BTreeMap, VecDeque};

use crate::play::{Adapter, Outcome};
use crate::scenario::{
    Action, AgentRef, CallStatus, CallView, Entry, MICROPHONE, Question, Role, Surface,
};
use crate::world::{ModelReply, ModelRequest, Said, Ticket, World, Written};

/// The most entries a window has at once.
const PAGE: usize = 40;

/// How a window says that a turn was stopped.
const STOPPED: &str = "[stopped]";

/// A promise broken on purpose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// A write cut short by a crash is sent again.
    ReplaysAfterCrash,
    /// A write still running when the network comes back is sent again.
    ResendsAfterCut,
    /// An answer about a call that is no longer asked about starts it.
    TakesStaleAnswers,
    /// An answer goes to the first question about a call with the same id.
    TakesIdsForCalls,
    /// The question is in the state and on no screen.
    AsksUnseen,
    /// An earlier argument in the request holds the other agents' context,
    /// and the messages beside it do not say so.
    LeaksInArguments,
    /// The name of a tool offered holds the node's secret.
    LeaksInToolName,
    /// A write takes the node's secret along.
    LeaksInWrite,
    /// A request leaves out the arguments of earlier calls.
    ForgetsArguments,
    /// A request holds what the person said last and nothing before.
    ForgetsEarlier,
    /// A request leaves out what tools gave.
    ForgetsResults,
    /// The screen says that a write is uncertain, and the model is told that
    /// it failed.
    TellsModelFailed,
    /// The same, and the model is told nothing.
    TellsModelNothing,
    /// What a tool gave goes to every agent.
    SharesResults,
    /// A window elsewhere misses what was typed at the machine itself.
    MissesLocalTurns,
    /// A window elsewhere misses what agents report.
    MissesReports,
    /// A window elsewhere shows the conversation in another order.
    ShufflesElsewhere,
    /// What an agent reports shows as the person's.
    ReportsAsPerson,
    /// What is typed to a busy agent waits for the end of its turn.
    QueuesWhatJoins,
    /// What is typed waits for the call that runs.
    WaitsForCalls,
    /// The last reply shows twice.
    ShowsReplyTwice,
    /// What was to wait for the end of the turn joins it.
    JoinsWhatWaits,
    /// The model is not given the summary of what it no longer has.
    LosesSummary,
    /// What a removed machine had queued is done all the same.
    RevivesRemoved,
    /// After a restart a write on its way is said not to have run.
    CallsItNotRun,
    /// A stop that was taken is gone after a power cut, and the turn goes on.
    LosesStop,
    /// The same, and the turn stays still without a word of the stop.
    ForgetsStop,
    /// A crash loses what waits, and a retry of it is said to be there.
    TrustsAnyReceipt,
    /// The same, and it still shows as stopped, now by the restart.
    StopBecomesRestart,
    /// A window elsewhere says nothing of a stop.
    NoStopElsewhere,
    /// What waited as the machine went down starts by itself after it.
    StartsWhatWaited,
    /// What waited is there twice after a crash.
    DoublesWhatWaited,
    /// A retry is taken for a new message.
    RepeatsRetries,
    /// After a restart nobody knows which machine a waiting message is of.
    ForgetsWhoAsked,
    /// A window elsewhere stays as it was before its agent started again.
    KeepsOldHistory,
    /// A long chat does not open.
    OpensNoLongChat,
    /// A long chat opens at its start.
    OpensOldestFirst,
    /// A window leaves out what is older and does not say so.
    HidesOlder,
    /// What is older cannot be read at all.
    LosesOlder,
    /// A long message is cut short without a word.
    CutsLongText,
    /// Nobody is asked.
    NeverAsks,
    /// What is typed goes to the first agent, whoever is shown.
    TypesToTheWrongAgent,
    /// A message is delivered twice.
    DeliversTwice,
    /// Every request holds the other agents' context.
    SharesContext,
    /// The instructions hold the node's secret.
    TellsSecrets,
    /// Every agent is offered every node's tools.
    SharesTools,
    /// A write whose answer is lost shows as failed.
    GuessesFailure,
    /// The sound of the agent before plays on.
    KeepsOldVoice,
    /// The companion goes with the window.
    VoiceDiesWithWindow,
    /// A revoked input still works.
    IgnoresRevocation,
    /// An edit is drawn at once, whether it works or not.
    EditsInPlace,
    /// A crash forgets the conversation.
    ForgetsOnCrash,
}

impl Fault {
    /// All of them.
    pub const ALL: [Self; 52] = [
        Self::ReplaysAfterCrash,
        Self::ResendsAfterCut,
        Self::TakesStaleAnswers,
        Self::TakesIdsForCalls,
        Self::AsksUnseen,
        Self::LeaksInArguments,
        Self::LeaksInToolName,
        Self::LeaksInWrite,
        Self::ForgetsArguments,
        Self::ForgetsEarlier,
        Self::ForgetsResults,
        Self::TellsModelFailed,
        Self::TellsModelNothing,
        Self::SharesResults,
        Self::MissesLocalTurns,
        Self::MissesReports,
        Self::ShufflesElsewhere,
        Self::ReportsAsPerson,
        Self::QueuesWhatJoins,
        Self::WaitsForCalls,
        Self::ShowsReplyTwice,
        Self::JoinsWhatWaits,
        Self::LosesSummary,
        Self::RevivesRemoved,
        Self::CallsItNotRun,
        Self::LosesStop,
        Self::ForgetsStop,
        Self::TrustsAnyReceipt,
        Self::StopBecomesRestart,
        Self::NoStopElsewhere,
        Self::StartsWhatWaited,
        Self::DoublesWhatWaited,
        Self::RepeatsRetries,
        Self::ForgetsWhoAsked,
        Self::KeepsOldHistory,
        Self::OpensNoLongChat,
        Self::OpensOldestFirst,
        Self::HidesOlder,
        Self::LosesOlder,
        Self::CutsLongText,
        Self::NeverAsks,
        Self::TypesToTheWrongAgent,
        Self::DeliversTwice,
        Self::SharesContext,
        Self::TellsSecrets,
        Self::SharesTools,
        Self::GuessesFailure,
        Self::KeepsOldVoice,
        Self::VoiceDiesWithWindow,
        Self::IgnoresRevocation,
        Self::EditsInPlace,
        Self::ForgetsOnCrash,
    ];
}

#[derive(Default)]
struct Node {
    plugins: Vec<String>,
    down: bool,
    cut: bool,
    removed: bool,
    starts: usize,
}

/// What an agent is at.
enum Work {
    Rest,
    /// The model is next.
    Think,
    /// The person is asked about its last call.
    Ask,
    /// Its last call is on its way.
    Write(Ticket),
}

/// A call, with the model's id of it.
struct Called {
    view: CallView,
    id: String,
}

/// Words on their way to an agent.
struct Waiting {
    role: Role,
    text: String,
    /// The machine they come from.
    from: String,
    /// The call they tell of, by the model's id, and what.
    of: Option<(String, CallStatus)>,
}

impl Waiting {
    fn again(&self) -> Self {
        Self {
            role: self.role,
            text: self.text.clone(),
            from: self.from.clone(),
            of: self.of.clone(),
        }
    }

    fn said(&self) -> Said {
        let (call, status) = self.of.clone().unzip();
        Said {
            role: self.role,
            call,
            text: self.text.clone(),
            status,
        }
    }
}

struct Mind {
    log: Vec<Said>,
    /// Where in the log its last summary is, from which the model has it.
    summed: usize,
    /// What was typed at the machine itself.
    local: Vec<String>,
    /// It was stopped, and nothing was done since.
    fresh_stop: bool,
    /// The writes that go on in the background, each with its call's place
    /// among the calls.
    background: Vec<(Ticket, usize)>,
    /// How many of its turns the person stopped.
    stops: usize,
    /// What joins the turn that runs.
    joins: VecDeque<Waiting>,
    /// What waits for its end.
    queue: VecDeque<Waiting>,
    /// The queue is from before a crash, and waits for the person.
    held: bool,
    calls: Vec<Called>,
    work: Work,
}

struct Screen {
    node: String,
    /// How often its agent's machine had started as it was last read.
    start: usize,
    last: Surface,
}

/// The sample.
pub struct Sample {
    world: World,
    fault: Option<Fault>,
    nodes: BTreeMap<String, Node>,
    minds: BTreeMap<AgentRef, Mind>,
    screens: BTreeMap<String, Screen>,
    companion: Option<AgentRef>,
    aloud: VecDeque<String>,
    revoked: Vec<String>,
    mute: bool,
}

fn said(role: Role, call: Option<&str>, text: impl Into<String>) -> Said {
    Said {
        role,
        call: call.map(str::to_owned),
        text: text.into(),
        status: None,
    }
}

impl Sample {
    /// The sample in `world`, with `fault` if any.
    pub fn new(world: &World, fault: Option<Fault>) -> Self {
        Self {
            world: world.clone(),
            fault,
            nodes: BTreeMap::new(),
            minds: BTreeMap::new(),
            screens: BTreeMap::new(),
            companion: None,
            aloud: VecDeque::new(),
            revoked: Vec::new(),
            mute: false,
        }
    }

    /// How many of its agents have a turn or a call that is not over.
    pub fn at_work(&self) -> usize {
        let minds = self.minds.values();
        let busy =
            minds.filter(|mind| !matches!(mind.work, Work::Rest) || !mind.background.is_empty());
        busy.count()
    }

    fn has(&self, fault: Fault) -> bool {
        self.fault == Some(fault)
    }

    /// Whether a window at `from` gets to `to`.
    fn reaches(&self, from: &str, to: &str) -> bool {
        let up = |node: &str| self.nodes.get(node).is_some_and(|node| !node.down);
        let cut = |node: &str| self.nodes.get(node).is_some_and(|node| node.cut);
        let removed = |node: &str| self.nodes.get(node).is_some_and(|node| node.removed);
        let apart = |node: &str| cut(node) || removed(node);
        up(from) && up(to) && (from == to || !apart(from) && !apart(to))
    }

    fn blocked(&self, surface: &str) -> bool {
        !self.has(Fault::IgnoresRevocation) && self.revoked.iter().any(|name| name == surface)
    }

    fn instructions(&self, agent: &AgentRef) -> Said {
        let mut text = self.world.context(agent);
        if self.has(Fault::TellsSecrets) {
            text.push_str(&self.world.secret(&agent.node));
        }
        said(Role::System, None, text)
    }

    /// Gives `words` to `agent`, to join its turn or, if it `waits`, to come
    /// after it.
    fn tell(&mut self, agent: &AgentRef, words: Waiting, waits: bool) -> Outcome {
        let times = if self.has(Fault::DeliversTwice) { 2 } else { 1 };
        let waits = match self.fault {
            Some(Fault::QueuesWhatJoins) => true,
            Some(Fault::JoinsWhatWaits) => false,
            _ => waits,
        };
        let Some(mind) = self.minds.get_mut(agent) else {
            return Outcome::Refused;
        };
        if words.from == agent.node {
            mind.local.push(words.text.clone());
        }
        // What waited since a crash goes with it, in front.
        let with_it = std::mem::take(&mut mind.held);
        if with_it {
            mind.joins.append(&mut mind.queue);
        }
        let Waiting {
            role,
            text,
            from,
            of,
        } = words;
        for _ in 0..times {
            let words = Waiting {
                role,
                text: text.clone(),
                from: from.clone(),
                of: of.clone(),
            };
            match !with_it && (waits || matches!(mind.work, Work::Rest)) {
                true => mind.queue.push_back(words),
                false => mind.joins.push_back(words),
            }
        }
        Outcome::Done
    }

    /// Types `text` at `surface`.
    fn types(&mut self, surface: &str, text: &str, waits: bool) -> Outcome {
        let Some(mut agent) = self.typing_to(surface) else {
            return Outcome::Refused;
        };
        if self.has(Fault::TypesToTheWrongAgent)
            && let Some(first) = self.minds.keys().next()
        {
            agent = first.clone();
        }
        let from = self.screens.get(surface).map(|screen| screen.node.clone());
        let words = Waiting {
            role: Role::User,
            text: text.to_owned(),
            from: from.unwrap_or_default(),
            of: None,
        };
        self.tell(&agent, words, waits)
    }

    /// Stops the turn of the agent `surface` shows.
    fn stop_turn(&mut self, surface: &str) -> Outcome {
        let Some(agent) = self.typing_to(surface) else {
            return Outcome::Refused;
        };
        let Some(mind) = self.minds.get_mut(&agent) else {
            return Outcome::Refused;
        };
        match mind.work {
            Work::Rest => return Outcome::Refused,
            Work::Think => {}
            Work::Ask => mind.settle(CallStatus::Refused, "Not run: the turn was stopped."),
            Work::Write(_) => mind.uncertain(None),
        }
        mind.loses_background();
        // What was to join the turn comes after it.
        mind.joins.append(&mut mind.queue);
        std::mem::swap(&mut mind.joins, &mut mind.queue);
        mind.log.push(said(Role::System, None, STOPPED));
        mind.work = Work::Rest;
        mind.fresh_stop = true;
        mind.stops += 1;
        Outcome::Done
    }

    /// Sends `text` again as the same request.
    fn retry(&mut self, surface: &str, text: &str) -> Outcome {
        let Some(agent) = self.typing_to(surface) else {
            return Outcome::Refused;
        };
        let known = self.minds.get(&agent).is_some_and(|mind| {
            let mut waiting = mind.joins.iter().chain(&mind.queue);
            mind.log.iter().any(|said| said.text == text) || waiting.any(|w| w.text == text)
        });
        match self.fault {
            Some(Fault::TrustsAnyReceipt) => Outcome::Done,
            Some(Fault::RepeatsRetries) => self.types(surface, text, true),
            _ if known => Outcome::Done,
            _ => self.types(surface, text, true),
        }
    }

    /// Compacts the conversation of an agent at rest.
    fn compact(&mut self, agent: &AgentRef, summary: &str) -> Outcome {
        let loses = self.has(Fault::LosesSummary);
        let Some(mind) = self.minds.get_mut(agent) else {
            return Outcome::Refused;
        };
        if !matches!(mind.work, Work::Rest) || !mind.queue.is_empty() {
            return Outcome::Refused;
        }
        mind.summed = mind.log.len() + usize::from(loses);
        mind.log.push(said(Role::System, None, summary));
        Outcome::Done
    }

    /// Takes the machine `name` out, with its windows and all it asked for.
    fn unpair(&mut self, name: &str) {
        let revives = self.has(Fault::RevivesRemoved);
        if let Some(node) = self.nodes.get_mut(name) {
            node.removed = true;
        }
        self.screens.retain(|_, screen| screen.node != name);
        // What was typed at the machine itself to its own agents stays.
        let others = self.minds.iter_mut();
        let others = others.filter(|(agent, _)| !revives && agent.node != name);
        for (_, mind) in others {
            mind.queue.retain(|words| words.from != name);
            mind.joins.retain(|words| words.from != name);
        }
    }

    /// The agent `surface` shows, if it gets there and may type.
    fn typing_to(&self, surface: &str) -> Option<AgentRef> {
        let screen = self.screens.get(surface)?;
        let agent = screen.last.showing.clone()?;
        let open = self.reaches(&screen.node, &agent.node) && !self.blocked(surface);
        open.then_some(agent)
    }

    /// Sends the last call of `agent` to the outside.
    fn start(&mut self, agent: &AgentRef) {
        let port = self.world.node(&agent.node);
        let more = match self.has(Fault::LeaksInWrite) {
            true => self.world.secret(&agent.node),
            false => String::new(),
        };
        let Some(mind) = self.minds.get_mut(agent) else {
            return;
        };
        if let Some(called) = mind.calls.last_mut() {
            called.view.status = CallStatus::Running;
            let CallView { payload, op, .. } = &called.view;
            mind.work = Work::Write(port.write(&agent.name, op, &format!("{payload}{more}")));
        }
    }

    /// The first question about a call whose id the last call of `agent` has.
    fn same_id(&self, agent: &AgentRef) -> Option<(AgentRef, String)> {
        let id = &self.minds.get(agent)?.calls.last()?.id;
        self.minds.iter().find_map(|(agent, mind)| {
            let last = mind.calls.last()?;
            let asked = matches!(mind.work, Work::Ask) && last.id == *id;
            asked.then(|| (agent.clone(), last.view.payload.clone()))
        })
    }

    fn answer(&mut self, surface: &str, call: &str, allow: bool) -> Outcome {
        let Some(mut agent) = self.typing_to(surface) else {
            return Outcome::Refused;
        };
        let mut call = call.to_owned();
        if self.has(Fault::TakesIdsForCalls)
            && let Some((other, payload)) = self.same_id(&agent)
        {
            (agent, call) = (other, payload);
        }
        let stale = self.has(Fault::TakesStaleAnswers);
        let Some(mind) = self.minds.get_mut(&agent) else {
            return Outcome::Refused;
        };
        let last = mind
            .calls
            .last()
            .is_some_and(|last| last.view.payload == call);
        let asked = matches!(mind.work, Work::Ask);
        if !last || !(asked || stale) {
            return Outcome::Refused;
        }
        if allow {
            self.start(&agent);
        } else {
            mind.settle(CallStatus::Refused, "The person refused this.");
        }
        Outcome::Done
    }

    fn think(&mut self, agent: &AgentRef) {
        let mut messages = vec![self.instructions(agent)];
        let mut tools = Vec::new();
        for (name, node) in &self.nodes {
            if *name == agent.node || self.has(Fault::SharesTools) {
                tools.extend(node.plugins.iter().cloned());
            }
        }
        if self.has(Fault::SharesContext) {
            for other in self.minds.keys() {
                messages.push(said(Role::System, None, self.world.context(other)));
            }
        }
        let granted = self.world.granted(agent);
        let never_asks = self.has(Fault::NeverAsks);
        let port = self.world.node(&agent.node);
        let agents: Vec<AgentRef> = self.minds.keys().cloned().collect();
        let Some(mind) = self.minds.get_mut(agent) else {
            return;
        };
        messages.extend(mind.log.iter().skip(mind.summed).cloned());
        if self.fault == Some(Fault::LeaksInToolName) {
            tools.push(self.world.secret(&agent.node));
        }
        let mut raw = messages.clone();
        match self.fault {
            Some(Fault::LeaksInArguments) => {
                let others = agents.iter().filter(|other| *other != agent);
                let leaked = others
                    .map(|other| self.world.context(other))
                    .collect::<String>();
                raw.push(said(Role::Assistant, None, format!("Calls with {leaked}.")));
            }
            Some(Fault::ForgetsArguments) => {
                raw.retain(|said| !said.text.starts_with("Calls "));
            }
            Some(Fault::ForgetsResults) => raw.retain(|said| said.role != Role::Tool),
            Some(Fault::ForgetsEarlier) => {
                let last = raw.iter().rposition(|said| said.role == Role::User);
                raw.drain(1..last.unwrap_or(1).max(1));
            }
            _ => {}
        }
        let raw = serde_json::json!({ "messages": raw, "tools": tools }).to_string();
        let request = ModelRequest {
            raw,
            agent: agent.name.clone(),
            messages,
            tools,
        };
        match port.model(request) {
            ModelReply::Say { words } => {
                mind.log.push(said(Role::Assistant, None, words.join(" ")));
                mind.work = Work::Rest;
                if self.companion.as_ref() == Some(agent) && !self.mute {
                    self.aloud.extend(words);
                }
            }
            // Only the real adapter is asked for these.
            ModelReply::Calls(_) | ModelReply::Fails => {}
            ModelReply::Call {
                id,
                op,
                tool,
                payload,
            } => {
                mind.log.push(said(
                    Role::Assistant,
                    None,
                    format!("Calls {op} with {payload}."),
                ));
                mind.work = Work::Ask;
                let status = CallStatus::Waiting;
                let view = CallView {
                    payload,
                    op,
                    status,
                };
                mind.calls.push(Called { view, id });
                if never_asks || granted.contains(&tool) {
                    self.start(agent);
                }
            }
        }
    }

    /// One thing `agent` can do now, if any.
    fn advance(&mut self, agent: &AgentRef) -> bool {
        let guesses = self.has(Fault::GuessesFailure);
        let fault = self.fault;
        let port = self.world.node(&agent.node);
        let Some(mind) = self.minds.get_mut(agent) else {
            return false;
        };
        mind.fresh_stop = false;
        let mut ended = false;
        for (ticket, at) in std::mem::take(&mut mind.background) {
            match port.poll(ticket) {
                Ok(Written::Pending) => mind.background.push((ticket, at)),
                Ok(Written::Done { result }) => {
                    ended = true;
                    mind.ends(at, CallStatus::Done, &result);
                }
                Ok(Written::Lost | Written::Failed) | Err(_) => {
                    ended = true;
                    mind.ends(at, CallStatus::Uncertain, "It may have been done.");
                }
            }
        }
        if ended {
            return true;
        }
        let typed = mind.joins.iter().any(|words| words.of.is_none());
        match mind.work {
            Work::Ask => false,
            Work::Rest => {
                let next = mind.joins.pop_front();
                // What waited through a crash stays where it is.
                let next = match mind.held {
                    true => next,
                    false => next.or_else(|| mind.queue.pop_front()),
                };
                let Some(words) = next else {
                    return false;
                };
                mind.log.push(words.said());
                mind.work = Work::Think;
                true
            }
            Work::Think => {
                let joins = mind.joins.drain(..);
                mind.log.extend(joins.map(|words| words.said()));
                self.think(agent);
                true
            }
            Work::Write(ticket) if typed && fault != Some(Fault::WaitsForCalls) => {
                let last = mind.calls.len().saturating_sub(1);
                mind.background.push((ticket, last));
                mind.tell(CallStatus::Running, "Not finished yet.");
                mind.work = Work::Think;
                true
            }
            Work::Write(ticket) => {
                match port.poll(ticket) {
                    Ok(Written::Pending) => return false,
                    Ok(Written::Done { result }) => {
                        mind.settle(CallStatus::Done, &result);
                        if fault == Some(Fault::SharesResults) {
                            for (_, other) in self.minds.iter_mut().filter(|(at, _)| *at != agent) {
                                other.log.push(said(Role::System, None, result.as_str()));
                            }
                        }
                    }
                    Ok(Written::Lost | Written::Failed) | Err(_) if guesses => {
                        mind.settle(CallStatus::Failed, "It failed.");
                    }
                    Ok(Written::Lost | Written::Failed) | Err(_) => mind.uncertain(fault),
                }
                true
            }
        }
    }

    /// What a window at `from` shows of `agent`.
    fn surface(&self, agent: &AgentRef, base: &Surface, from: &str) -> Option<Surface> {
        let mind = self.minds.get(agent)?;
        let elsewhere = from != agent.node;
        let misses = |said: &Said| match self.fault {
            Some(Fault::MissesLocalTurns) => elsewhere && mind.local.contains(&said.text),
            Some(Fault::MissesReports) => elsewhere && said.role == Role::Report,
            Some(Fault::NoStopElsewhere) => elsewhere && said.text == STOPPED,
            _ => false,
        };
        // What waits for its turn is taken already, so it is shown too.
        let waiting = mind.joins.iter().chain(&mind.queue);
        let waiting = waiting.map(Waiting::said);
        let log = std::iter::once(self.instructions(agent))
            .chain(mind.log.iter().cloned())
            .chain(waiting);
        let mut entries: Vec<Entry> = log
            .filter(|said| !misses(said))
            .map(|Said { role, text, .. }| Entry { role, text })
            .collect();
        if elsewhere && self.has(Fault::ShufflesElsewhere) {
            entries.reverse();
        }
        if self.has(Fault::ShowsReplyTwice) {
            let mut replies = entries.iter().rev();
            let last = replies.find(|entry| entry.role == Role::Assistant);
            entries.extend(last.cloned());
        }
        if self.has(Fault::CutsLongText) {
            for entry in &mut entries {
                entry.text.truncate(200);
            }
        }
        let calls: Vec<CallView> = mind.calls.iter().map(|call| call.view.clone()).collect();
        let asked = mind.calls.last().filter(|_| matches!(mind.work, Work::Ask));
        let lines = calls
            .iter()
            .map(|call| format!("{} {} {:?}", call.op, call.payload, call.status));
        let visible = entries.iter().map(|entry| entry.text.clone()).chain(lines);
        Some(Surface {
            showing: Some(agent.clone()),
            connected: true,
            visible: visible.collect(),
            entries,
            calls,
            questions: asked
                .map(|call| Question {
                    agent: agent.clone(),
                    payload: call.view.payload.clone(),
                    drawn: !self.has(Fault::AsksUnseen),
                })
                .into_iter()
                .collect(),
            ..base.clone()
        })
    }

    /// The newest page of `whole`, which says so when there is more.
    fn page(&self, mut whole: Surface) -> Surface {
        let more = whole.entries.len().saturating_sub(PAGE);
        if more == 0 {
            return whole;
        }
        let calls = whole.visible.split_off(whole.entries.len());
        let mut entries = std::mem::take(&mut whole.entries);
        match self.fault {
            Some(Fault::OpensNoLongChat) => {
                whole.connected = false;
                whole.visible.clear();
                return whole;
            }
            Some(Fault::OpensOldestFirst) => entries.truncate(PAGE),
            _ => entries = entries.split_off(more),
        }
        if !self.has(Fault::HidesOlder) {
            let text = "There are older messages above.".to_owned();
            entries.insert(
                0,
                Entry {
                    role: Role::System,
                    text,
                },
            );
        }
        let texts = entries.iter().map(|entry| entry.text.clone());
        whole.visible = texts.chain(calls).collect();
        whole.entries = entries;
        whole
    }

    fn crash(&mut self, name: &str) {
        let forgets = self.has(Fault::ForgetsOnCrash);
        if let Some(node) = self.nodes.get_mut(name) {
            node.down = true;
        }
        self.screens.retain(|_, screen| screen.node != name);
        for (agent, mind) in &mut self.minds {
            if agent.node != name {
                continue;
            }
            if forgets {
                mind.log.clear();
            }
            mind.joins.append(&mut mind.queue);
            std::mem::swap(&mut mind.joins, &mut mind.queue);
            if self.fault == Some(Fault::DoublesWhatWaited) {
                let again = mind.queue.iter().map(Waiting::again).collect::<Vec<_>>();
                mind.queue.extend(again);
            }
            mind.held = !mind.queue.is_empty() && self.fault != Some(Fault::StartsWhatWaited);
            let fresh = std::mem::take(&mut mind.fresh_stop);
            match self.fault {
                Some(Fault::LosesStop) if fresh => {
                    mind.stops -= 1;
                    mind.log.pop();
                    mind.work = Work::Think;
                }
                Some(Fault::ForgetsStop) if fresh => {
                    mind.stops -= 1;
                    mind.log.pop();
                }
                Some(Fault::StopBecomesRestart) if fresh => mind.stops -= 1,
                Some(Fault::TrustsAnyReceipt) => mind.queue.clear(),
                Some(Fault::ForgetsWhoAsked) => {
                    for words in &mut mind.queue {
                        words.from.clear();
                    }
                }
                _ => {}
            }
        }
    }

    fn restart(&mut self, name: &str) {
        if let Some(node) = self.nodes.get_mut(name) {
            node.down = false;
            node.starts += 1;
        }
        let agents: Vec<AgentRef> = self.minds.keys().cloned().collect();
        for agent in agents.iter().filter(|agent| agent.node == name) {
            self.resume(agent, Fault::ReplaysAfterCrash, true);
        }
    }

    /// What was on its way at `agent` is uncertain if its process died, or
    /// is sent again by mistake.
    fn resume(&mut self, agent: &AgentRef, again: Fault, died: bool) {
        let Some(mind) = self.minds.get_mut(agent) else {
            return;
        };
        if died {
            mind.loses_background();
        }
        if !matches!(mind.work, Work::Write(_)) {
            return;
        }
        if self.fault == Some(again) {
            self.start(agent);
        } else if died && self.fault == Some(Fault::CallsItNotRun) {
            mind.settle(CallStatus::Refused, "Not run: the machine stopped.");
        } else if died {
            mind.uncertain(self.fault);
        }
    }
}

impl Mind {
    /// The call at `at`, which ran in the background, ended. A message says so.
    fn ends(&mut self, at: usize, status: CallStatus, text: &str) {
        let Some(called) = self.calls.get_mut(at) else {
            return;
        };
        called.view.status = status;
        self.joins.push_back(Waiting {
            role: Role::System,
            text: text.to_owned(),
            from: String::new(),
            of: Some((called.id.clone(), status)),
        });
    }

    /// Nobody will know how what runs in the background ends. It wakes no one.
    fn loses_background(&mut self) {
        for (_, at) in std::mem::take(&mut self.background) {
            self.ends(at, CallStatus::Uncertain, "It may have been done.");
            self.log
                .extend(self.joins.pop_back().map(|words| words.said()));
        }
    }

    /// Ends its last call.
    fn settle(&mut self, status: CallStatus, text: &str) {
        self.show(status);
        self.tell(status, text);
    }

    /// What the screen says of its last call from now on.
    fn show(&mut self, status: CallStatus) {
        if let Some(called) = self.calls.last_mut() {
            called.view.status = status;
        }
        self.work = Work::Think;
    }

    /// Tells the model of its last call.
    fn tell(&mut self, status: CallStatus, text: &str) {
        if let Some(called) = self.calls.last() {
            self.log.push(Said {
                status: Some(status),
                ..said(Role::Tool, Some(called.id.as_str()), text)
            });
        }
    }

    fn uncertain(&mut self, fault: Option<Fault>) {
        self.show(CallStatus::Uncertain);
        match fault {
            Some(Fault::TellsModelFailed) => self.tell(CallStatus::Failed, "It failed."),
            Some(Fault::TellsModelNothing) => {}
            _ => self.tell(
                CallStatus::Uncertain,
                "It may have been done. Look before it is done again.",
            ),
        }
    }
}

impl Adapter for Sample {
    fn act(&mut self, action: &Action) -> Outcome {
        match action {
            Action::StartNode { node, plugins, .. } => {
                let plugins = plugins.clone();
                let new = Node {
                    plugins,
                    ..Node::default()
                };
                self.nodes.insert(node.clone(), new);
            }
            Action::AddAgent { agent } => {
                let mind = Mind {
                    log: Vec::new(),
                    summed: 0,
                    local: Vec::new(),
                    fresh_stop: false,
                    background: Vec::new(),
                    stops: 0,
                    joins: VecDeque::new(),
                    queue: VecDeque::new(),
                    held: false,
                    calls: Vec::new(),
                    work: Work::Rest,
                };
                self.minds.insert(agent.clone(), mind);
            }
            Action::OpenSurface { surface, node } => {
                if !self.reaches(node, node) {
                    return Outcome::Refused;
                }
                let last = Surface {
                    name: surface.clone(),
                    showing: None,
                    connected: true,
                    entries: Vec::new(),
                    calls: Vec::new(),
                    questions: Vec::new(),
                    revision: 0,
                    rehearsed: Vec::new(),
                    visible: Vec::new(),
                };
                let node = node.clone();
                self.screens.insert(
                    surface.clone(),
                    Screen {
                        node,
                        start: 0,
                        last,
                    },
                );
            }
            Action::CloseSurface { surface } => {
                self.screens.remove(surface);
                self.mute |= self.has(Fault::VoiceDiesWithWindow);
            }
            Action::Watch { surface, agent } => {
                let Some(node) = self.screens.get(surface).map(|screen| screen.node.clone()) else {
                    return Outcome::Refused;
                };
                if !self.reaches(&node, &agent.node) {
                    return Outcome::Refused;
                }
                if let Some(screen) = self.screens.get_mut(surface) {
                    screen.last.showing = Some(agent.clone());
                }
            }
            Action::Companion { agent } => {
                let cut = self.nodes.get(&agent.node).is_none_or(|n| n.cut || n.down);
                if cut || !self.minds.contains_key(agent) {
                    return Outcome::Refused;
                }
                self.companion = Some(agent.clone());
                if !self.has(Fault::KeepsOldVoice) {
                    self.aloud.clear();
                }
            }
            Action::Say { text } => {
                let Some(agent) = self.companion.clone() else {
                    return Outcome::Refused;
                };
                let cut = self.nodes.get(&agent.node).is_none_or(|n| n.cut || n.down);
                if cut || self.blocked(MICROPHONE) {
                    return Outcome::Refused;
                }
                let words = Waiting {
                    role: Role::User,
                    text: text.clone(),
                    from: String::new(),
                    of: None,
                };
                return self.tell(&agent, words, false);
            }
            Action::Type { surface, text } => return self.types(surface, text, false),
            Action::Queue { surface, text } => return self.types(surface, text, true),
            Action::Report { agent, text } => {
                let role = match self.has(Fault::ReportsAsPerson) {
                    true => Role::User,
                    false => Role::Report,
                };
                let words = Waiting {
                    role,
                    text: text.clone(),
                    from: String::new(),
                    of: None,
                };
                return self.tell(agent, words, false);
            }
            Action::Stop { surface } => return self.stop_turn(surface),
            Action::Retry { surface, text } => return self.retry(surface, text),
            Action::Compact { agent, text } => return self.compact(agent, text),
            Action::Fork { .. }
            | Action::Rewind { .. }
            | Action::Takeout { .. }
            | Action::Apart { .. } => return Outcome::Unsupported,
            Action::Unpair { node } => self.unpair(node),
            Action::Pair { node } => {
                if let Some(node) = self.nodes.get_mut(node) {
                    node.removed = false;
                }
            }
            Action::Answer {
                surface,
                call,
                allow,
            } => return self.answer(surface, call, *allow),
            Action::Cut { node } => {
                if let Some(node) = self.nodes.get_mut(node) {
                    node.cut = true;
                }
            }
            Action::Heal { node } => {
                if let Some(node) = self.nodes.get_mut(node) {
                    node.cut = false;
                }
                let agents: Vec<AgentRef> = self.minds.keys().cloned().collect();
                for agent in agents.iter().filter(|agent| agent.node == *node) {
                    self.resume(agent, Fault::ResendsAfterCut, false);
                }
            }
            Action::Crash { node } | Action::PowerCut { node } => self.crash(node),
            Action::Restart { node } => self.restart(node),
            Action::Edit {
                surface,
                revision,
                broken,
            } => {
                let in_place = self.has(Fault::EditsInPlace);
                let Some(screen) = self.screens.get_mut(surface) else {
                    return Outcome::Refused;
                };
                if !in_place {
                    screen.last.rehearsed.push(*revision);
                    if *broken {
                        return Outcome::Refused;
                    }
                }
                screen.last.revision = *revision;
            }
            Action::RevokeInput { surface } => self.revoked.push(surface.clone()),
            Action::GrantInput { surface } => self.revoked.retain(|name| name != surface),
        }
        Outcome::Done
    }

    fn step(&mut self) -> bool {
        let agents: Vec<AgentRef> = self.minds.keys().cloned().collect();
        let mut moved = false;
        for agent in &agents {
            if self.nodes.get(&agent.node).is_some_and(|node| !node.down) {
                moved |= self.advance(agent);
            }
        }
        if let Some(word) = self.aloud.front()
            && self.world.speaker().play(word)
        {
            self.aloud.pop_front();
            moved = true;
        }
        moved
    }

    fn stops(&mut self, agent: &AgentRef) -> Option<usize> {
        self.minds.get(agent).map(|mind| mind.stops)
    }

    fn stop(&mut self) {
        // All of it runs in `step`.
        self.minds.clear();
        self.aloud.clear();
    }

    fn screens(&mut self) -> Vec<Surface> {
        let names: Vec<String> = self.screens.keys().cloned().collect();
        for name in names {
            let Some(screen) = self.screens.get(&name) else {
                continue;
            };
            let Some(agent) = &screen.last.showing else {
                continue;
            };
            let start = self.nodes.get(&agent.node).map_or(0, |node| node.starts);
            let elsewhere = screen.node != agent.node;
            let old = screen.start != start && !screen.last.entries.is_empty();
            let keeps = elsewhere && old && self.has(Fault::KeepsOldHistory);
            let now = match self.reaches(&screen.node, &agent.node) {
                true if keeps => Some(Surface {
                    connected: true,
                    ..screen.last.clone()
                }),
                true => self
                    .surface(agent, &screen.last, &screen.node)
                    .map(|whole| self.page(whole)),
                false => Some(Surface {
                    connected: false,
                    questions: Vec::new(),
                    ..screen.last.clone()
                }),
            };
            let read = now.as_ref().is_some_and(|now| now.connected) && !keeps;
            if let (Some(now), Some(screen)) = (now, self.screens.get_mut(&name)) {
                screen.last = now;
                if read {
                    screen.start = start;
                }
            }
        }
        let screens = self.screens.values();
        screens.map(|screen| screen.last.clone()).collect()
    }

    fn read(&mut self, agent: &AgentRef) -> Option<Surface> {
        let node = self.nodes.get(&agent.node)?;
        let base = Surface {
            name: "reading".to_owned(),
            showing: None,
            connected: true,
            entries: Vec::new(),
            calls: Vec::new(),
            questions: Vec::new(),
            revision: 0,
            rehearsed: Vec::new(),
            visible: Vec::new(),
        };
        (!node.down && !node.cut)
            .then(|| self.surface(agent, &base, &agent.node))
            .flatten()
            .map(|whole| match self.has(Fault::LosesOlder) {
                true => self.page(whole),
                false => whole,
            })
    }
}
