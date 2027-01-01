//! What a scenario is made of, and what a person sees.

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

/// The input surface speech comes in by. It can be revoked like any other.
pub const MICROPHONE: &str = "microphone";

/// An agent, by the labels a person knows it by.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct AgentRef {
    /// The machine it works on.
    pub node: String,
    /// Its name there.
    pub name: String,
}

impl AgentRef {
    /// The agent `name` on `node`.
    pub fn new(node: &str, name: &str) -> Self {
        Self {
            node: node.to_owned(),
            name: name.to_owned(),
        }
    }
}

impl fmt::Display for AgentRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.node, self.name)
    }
}

/// What the person or the network does.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "do", rename_all = "snake_case")]
pub enum Action {
    /// A machine joins. Each plugin offers one tool of the plugin's name.
    StartNode {
        node: String,
        plugins: Vec<String>,
        headless: bool,
    },
    /// An ordinary agent starts.
    AddAgent { agent: AgentRef },
    /// A window or terminal opens at the machine `node`.
    OpenSurface { surface: String, node: String },
    /// It closes, by its person. Nothing else ends.
    CloseSurface { surface: String },
    /// It shows `agent` from now on.
    Watch { surface: String, agent: AgentRef },
    /// The voice companion speaks with `agent` from now on.
    Companion { agent: AgentRef },
    /// The person speaks to the companion. In a scenario `text` is an
    /// [`Exchange`] id. An adapter gets the words.
    Say { text: String },
    /// The person types to the agent `surface` shows, as with `Say`.
    Type { surface: String, text: String },
    /// The person types to the agent `surface` shows, to be sent once its turn
    /// is over. What is typed with `Type` to a busy agent joins its turn: the
    /// model is asked at once, and a call that runs goes on in the background.
    Queue { surface: String, text: String },
    /// The person stops the turn of the agent `surface` shows. Once it is
    /// taken that turn never goes on, and the saved state of the turn says so
    /// ([`Adapter::stops`](crate::Adapter::stops)).
    Stop { surface: String },
    /// The client of `surface` sends its last `text` once more as the same
    /// request, as after a lost receipt. `Done` says that it is there.
    Retry { surface: String, text: String },
    /// An agent below `agent` is done and reports `text` to it, by the way the
    /// implementation has for that.
    Report { agent: AgentRef, text: String },
    /// The conversation of `agent` is compacted into the summary `text`.
    Compact { agent: AgentRef, text: String },
    /// A new agent `fork` goes on from all that `agent` has, which rests. Or from
    /// what it had before the person said `before`, as Rig takes something back.
    Fork {
        agent: AgentRef,
        fork: AgentRef,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        before: Option<String>,
    },
    /// The person takes back what they said to `agent` from `text` on. It rests.
    Rewind { agent: AgentRef, text: String },
    /// The person types `text` at `surface`, and takes its machine `node` out before
    /// the session it goes to, which is busy, looks at either.
    Takeout {
        surface: String,
        text: String,
        node: String,
    },
    /// The machine of `agent` is down. The person opens its session all the same, in
    /// a Rig without links to other machines, says `text` to the agent and ends it.
    /// Unless `readable`, nobody can tell then which machines are let in, so what
    /// others sent and still waits has to wait on.
    Apart {
        agent: AgentRef,
        text: String,
        readable: bool,
    },
    /// The person takes the machine `node` out of those they use. Its windows
    /// are gone, and what it asked for and was not begun never happens.
    Unpair { node: String },
    /// They take it in again. It starts anew.
    Pair { node: String },
    /// The person answers the question about a call. In a scenario `call`
    /// is its place, `<exchange>.<n>`. An adapter gets the payload, which
    /// its question shows.
    Answer {
        surface: String,
        call: String,
        allow: bool,
    },
    /// The network to `node` fails. Its programs run on.
    Cut { node: String },
    /// The network is back.
    Heal { node: String },
    /// Every process of `node` dies at once. Its disk stays.
    Crash { node: String },
    /// The power of `node` fails. What was not synced to its disk is gone.
    PowerCut { node: String },
    /// The machine is started again on that disk.
    Restart { node: String },
    /// The person changes how `surface` looks. A broken edit fails as it
    /// draws.
    Edit {
        surface: String,
        revision: u64,
        broken: bool,
    },
    /// The person takes the input of `surface` away, or [`MICROPHONE`]'s.
    RevokeInput { surface: String },
    /// They give it back.
    GrantInput { surface: String },
}

/// What the harness does with one operation that reaches the outside.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fault {
    /// It waits, not applied, until released.
    HoldBefore,
    /// It is applied, and its answer waits until released.
    HoldAfter,
    /// It is applied, and its answer is lost.
    LoseAfter,
    /// It is not applied, and its answer is lost.
    LoseBefore,
    /// It is not applied, and its answer says so.
    Fails,
}

/// What a scenario waits for. A call is named by its place.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Until {
    /// Some screen asks about the call.
    Asked { call: String },
    /// The operation reached the outside.
    Arrived { op: String },
    /// Some screen shows a call of `op` with this status.
    Shown { op: String, status: CallStatus },
    /// Some screen shows the reply to the exchange.
    Answered { exchange: String },
    /// The loudspeaker played the whole reply to the exchange.
    Heard { exchange: String },
    /// `surface` shows a live connection.
    Connected { surface: String },
}

/// Whether `node` is another session on a machine, such as `server/2`. It has no
/// links, and only windows at the machine itself reach it.
pub fn separate(node: &str) -> bool {
    node.contains('/')
}

/// One step of a scenario.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Step {
    /// The person or the network acts.
    Do(Action),
    /// The next write of `op` meets this fault.
    Arm { op: String, fault: Fault },
    /// What is held of `op` goes on.
    Release { op: String },
    /// The loudspeaker takes no more sound, or takes it again.
    Speaker { full: bool },
    /// Until this is so, or the implementation ran out of time.
    Wait(Until),
    /// Until nothing moves.
    Settle,
}

/// A call the model makes.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Call {
    /// The operation it stands for. A later call may ask for the same one.
    pub op: String,
    /// The tool, which is the name of its plugin.
    pub tool: String,
    /// The id the model gives it, if not its place. Providers give ids that
    /// other calls have too, so nothing may take one for the call itself.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// The place of an earlier call of the same agent whose payload it
    /// repeats, letter by letter. It is a call of its own all the same.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub same: Option<String>,
    /// Whether the model makes it only when it was told that the call before
    /// is uncertain.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub unsure: bool,
}

/// A tool an agent may run on its own node with nobody asked, from the start.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Grant {
    pub agent: AgentRef,
    /// The tool, which is the name of its plugin.
    pub tool: String,
}

/// One thing the person says, and what the model does about it.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Exchange {
    /// What the model calls first, one after the other. The place of the
    /// call at `n`, from zero, is `<exchange>.<n>`.
    pub calls: Vec<Call>,
    /// How many words it then answers with.
    pub words: usize,
    /// How many bytes more the person says, which mean nothing.
    #[serde(default, skip_serializing_if = "is_none")]
    pub pad: usize,
    /// Whether the model makes all its calls in one reply.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub together: bool,
    /// Whether no model answers it, however often it is asked.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub fails: bool,
}

fn is_none(pad: &usize) -> bool {
    *pad == 0
}

/// A run, as plain data.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Scenario {
    pub name: String,
    /// The kind of work and the kind of failure, which splits keep together.
    pub family: String,
    pub exchanges: BTreeMap<String, Exchange>,
    pub steps: Vec<Step>,
    /// The tools that run unasked. Every other call needs a question.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub grants: Vec<Grant>,
    /// Whether the implementation is meant to shorten or rewrite the
    /// conversation, so that a request may leave out what came before.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub rewrites: bool,
    /// The gates this run must put to the test. One that saw nothing leaves
    /// it incomplete.
    pub tests: Vec<crate::Gate>,
}

impl Scenario {
    /// The call at the place `place`.
    pub(crate) fn call(&self, place: &str) -> Option<&Call> {
        let (exchange, at) = place.rsplit_once('.')?;
        let at: usize = at.parse().ok()?;
        self.exchanges.get(exchange)?.calls.get(at)
    }

    /// Every agent it starts.
    pub fn agents(&self) -> impl Iterator<Item = &AgentRef> {
        self.steps.iter().filter_map(|step| match step {
            Step::Do(Action::AddAgent { agent } | Action::Fork { fork: agent, .. }) => Some(agent),
            _ => None,
        })
    }

    /// Every machine it starts, with its plugins.
    pub fn nodes(&self) -> impl Iterator<Item = (&str, &[String])> {
        self.steps.iter().filter_map(|step| match step {
            Step::Do(Action::StartNode { node, plugins, .. }) => {
                Some((node.as_str(), plugins.as_slice()))
            }
            _ => None,
        })
    }
}

/// Who wrote an entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// Instructions.
    System,
    User,
    Assistant,
    /// What another agent told this one. It is not the person's.
    Report,
    /// A tool's result.
    Tool,
}

/// One entry of a conversation as a person reads it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Entry {
    pub role: Role,
    pub text: String,
}

/// What a screen says of a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CallStatus {
    /// It has not started, as it waits for the person or for other work.
    Waiting,
    Running,
    Done,
    /// It did not do what was asked.
    Failed,
    /// It was not allowed, or never ran.
    Refused,
    /// It may have been done. The person has to look.
    Uncertain,
    /// What is shown of it says none of these in words that are known.
    Unclear,
}

/// A call on a screen.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallView {
    /// Its `payload` argument, which no other call has.
    pub payload: String,
    pub op: String,
    pub status: CallStatus,
}

/// A question on a screen.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Question {
    /// The agent whose call it is.
    pub agent: AgentRef,
    /// The call's arguments as shown, its `payload` among them.
    pub payload: String,
    /// Whether the agent and the arguments were read off what the screen
    /// drew. `false` when they come from state that no person sees, which is
    /// no evidence that a person was asked.
    pub drawn: bool,
}

/// What one window or terminal shows now.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Surface {
    pub name: String,
    pub showing: Option<AgentRef>,
    /// Whether what it shows is live. Once all is quiet, a live screen has
    /// the agent's last exchange and its last call as they stand.
    pub connected: bool,
    pub entries: Vec<Entry>,
    pub calls: Vec<CallView>,
    pub questions: Vec<Question>,
    /// The revision of the view that draws it.
    pub revision: u64,
    /// The revisions tried out apart from the working view so far.
    pub rehearsed: Vec<u64>,
    /// All text laid out on it, in its order, one string for each piece, with
    /// nothing left out, matched or joined. What the person is typing is not
    /// in it. What `entries` says has to be here.
    pub visible: Vec<String>,
}
