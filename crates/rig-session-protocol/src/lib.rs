//! The lines an owner and its clients exchange: one JSON object per line,
//! UTF-8, [`VERSION`] 1. A client sends [`Hello`](ClientLine::Hello), then
//! requests; the owner answers with a [`Welcome`](OwnerLine::Welcome), then
//! the latest [`State`] whenever it changes and the latest [`Outcome`] of
//! each of the client's requests. Both are complete replacements: a slow
//! reader skips intermediate ones.
//!
//! ```
//! use rig_session_protocol::{ClientLine, Op, Versioned};
//!
//! let line = Versioned::new(ClientLine::Request {
//!     id: "6f1c".into(),
//!     incarnation: "from-the-welcome".into(),
//!     op: Op::Command { agent: "a1".into(), line: "model openai/x".into() },
//! });
//! let text = serde_json::to_string(&line)?;
//! assert_eq!(serde_json::from_str::<Versioned<ClientLine>>(&text)?, line);
//! # Ok::<(), serde_json::Error>(())
//! ```

use serde::{Deserialize, Serialize};

/// The version every line carries as `v`.
pub const VERSION: u32 = 1;
/// The most bytes of one client line, without its newline.
pub const CLIENT_LINE_LIMIT: usize = 1024 * 1024;
/// The most bytes of one owner line, without its newline.
pub const OWNER_LINE_LIMIT: usize = 4 * 1024 * 1024;
/// The most bytes of a client's id, any gateway prefix included, and of a
/// request's id.
pub const ID_LIMIT: usize = 128;
/// The environment variable that holds the owner's socket path.
pub const SOCKET_ENV: &str = "RIG_OWNER_SOCKET";

/// A line with its version.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Versioned<T> {
    /// The protocol version, [`VERSION`].
    pub v: u32,
    /// The line.
    #[serde(flatten)]
    pub line: T,
}

impl<T> Versioned<T> {
    /// `line` in this version.
    pub fn new(line: T) -> Self {
        Self { v: VERSION, line }
    }
}

/// Both native fronts can display structured operation results as JSON
/// when a plugin provides no human-readable fallback.
pub const JSON_RESULT: &str = "rig/json@1";

/// What a client sends.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientLine {
    /// The first line. `client` names the client instance, whose requests
    /// are deduplicated and whose outcomes are resent when it attaches
    /// again. A gateway sets it from the authenticated peer.
    Hello {
        /// The client instance, 1 to [`ID_LIMIT`] bytes.
        client: String,
        /// Optional result renderers offered for this connection. Exact
        /// versioned names only; text remains the universal fallback.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        renderers: Vec<String>,
    },
    /// Carry out `op` once, however often this line arrives.
    Request {
        /// The request, unique for its client, 1 to [`ID_LIMIT`] bytes.
        id: String,
        /// The owner it is meant for ([`OwnerLine::Welcome`]). Another
        /// owner refuses it without carrying it out.
        incarnation: String,
        /// What to do.
        op: Op,
    },
    /// Ask for the outcome of the request `id`. Carries nothing out.
    Status {
        /// The request.
        id: String,
    },
}

/// What a request does.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Op {
    /// Send the agent a message of the user's.
    Message {
        /// The agent's id.
        agent: String,
        /// What it says.
        text: String,
        /// Whether text that starts with `/` is text, not a command.
        literal: bool,
        /// When a busy agent's model gets it.
        #[serde(default)]
        mode: Mode,
    },
    /// Invoke the version of a typed operation the client inspected.
    Invoke {
        /// Stable agent id on this owner.
        agent: String,
        /// Plugin-defined namespace, never an ECS entity id.
        scope: String,
        /// Operation name within its namespace.
        name: String,
        /// Opaque per-registration version within the owner incarnation.
        revision: u64,
        /// Arguments to be decoded and checked by the owner.
        params: serde_json::Value,
    },
    /// Run a slash command.
    Command {
        /// The id of the agent it runs for.
        agent: String,
        /// The command line, without its `/`.
        line: String,
    },
    /// Stop the agent's turn, and those of the agents below it.
    Stop {
        /// The agent's id.
        agent: String,
        /// The turn meant ([`Agent::turn`]); refused once another runs.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        turn: Option<String>,
    },
    /// Choose from a picker: the items ticked, the text typed, or both.
    Pick {
        /// The picker's id.
        picker: String,
        /// The revision the user saw; refused once it changed.
        revision: u64,
        /// The positions of the items.
        #[serde(default)]
        items: Vec<usize>,
        /// The text typed, where the picker takes it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        text: Option<String>,
    },
    /// Close a picker without choosing.
    ClosePicker {
        /// The picker's id.
        picker: String,
        /// The revision the user saw; refused once it changed.
        revision: u64,
    },
    /// A report the user explicitly sent about the client itself: its
    /// text, then what the client captured of its own window. The agent's
    /// model gets it as an ordinary message, text first, never as a
    /// command. An owner that predates it refuses the line, so an image is
    /// never silently dropped.
    Report {
        /// The agent's id.
        agent: String,
        /// What the user describes, and the client's facts.
        text: String,
        /// At most [`REPORT_IMAGES`] images, in order.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        images: Vec<ReportImage>,
    },
}

/// The most images one [`Op::Report`] carries.
pub const REPORT_IMAGES: usize = 1;

/// An image in a [`Op::Report`]. The whole line, base64 included, stays
/// within [`CLIENT_LINE_LIMIT`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ReportImage {
    /// What it shows, such as `canvas window`.
    pub label: String,
    /// Its encoding; an owner takes `image/png` only.
    pub media_type: String,
    /// Its bytes, standard base64 with padding.
    pub base64: String,
}

/// The media type [`ReportImage::media_type`] names.
pub const PNG: &str = "image/png";

/// When a busy agent's model gets a message.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    /// With the running turn's next model call.
    #[default]
    Steer,
    /// Once the running turn would end.
    Queue,
}

/// What the owner sends.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OwnerLine {
    /// The answer to [`ClientLine::Hello`].
    Welcome {
        /// The session's id.
        session: String,
        /// This run of the owner. A reload is another one, which knows
        /// nothing of the requests made to this one.
        incarnation: String,
        /// Renderers mutually supported on this connection, not the session.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        renderers: Vec<String>,
    },
    /// The whole visible state, in place of the one before.
    State {
        /// The owner's run.
        incarnation: String,
        /// Grows with each change. A gap only means states were skipped.
        seq: u64,
        /// The state.
        state: State,
    },
    /// Where a request of this client stands, in place of what was said
    /// of it before.
    Outcome(Outcome),
    /// A line was not carried out, or the connection is refused.
    Error {
        /// The request it is about, if one was read.
        id: Option<String>,
        /// Why, for a program.
        code: ErrorCode,
        /// Why, for a person.
        message: String,
    },
}

/// Why a line was not carried out.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorCode {
    /// Not a line of this protocol, or one out of order.
    Invalid,
    /// Another protocol version.
    Version,
    /// The request's id was used for another operation.
    Conflict,
    /// The request was meant for another run of the owner.
    StaleIncarnation,
    /// The owner keeps no more requests, so it could not tell a repeat.
    LedgerFull,
}

/// Where a request stands.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Outcome {
    /// The request.
    pub id: String,
    /// Where it stands.
    pub status: Status,
    /// More about it, such as why it was refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    /// The turn the message went with ([`Agent::turn`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn: Option<String>,
    /// The transcript item the message became ([`Item::id`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item: Option<String>,
    /// Optional typed output, correlated to the original request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<serde_json::Value>,
    /// What the command said.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notices: Vec<Notice>,
    /// The ids of the pickers it opened ([`Picker::id`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pickers: Vec<String>,
}

/// Where a request stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// The owner has it and will carry it out.
    Accepted,
    /// The message is in the agent's conversation. Its turn is not over.
    Delivered,
    /// The message's turn was answered, the command's handler returned, or
    /// the stop or pick was carried out. Work a command began may go on.
    Completed,
    /// It was not carried out.
    Refused,
    /// The message's turn, or a command the pick ran, failed.
    Failed,
    /// The message's turn was stopped.
    Stopped,
    /// The owner cannot say. It may have been carried out.
    Unknown,
}

impl Status {
    /// Whether it never changes again.
    pub fn is_final(self) -> bool {
        !matches!(self, Self::Accepted | Self::Delivered)
    }
}

/// What a person may see of the session.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct State {
    /// The agents, the main one first.
    pub agents: Vec<Agent>,
    /// How many agents were left out.
    #[serde(default)]
    pub agents_omitted: usize,
    /// Additive extension: absent on owners without typed operations.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub operations: Vec<Operation>,
    /// The slash commands, by name.
    pub commands: Vec<Command>,
    /// The open pickers, oldest first.
    pub pickers: Vec<Picker>,
    /// The latest notices, oldest first.
    pub notices: Vec<Notice>,
}

/// An agent.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Agent {
    /// Its id, stable over the session.
    pub id: String,
    /// What to call it.
    pub name: String,
    /// The id of the agent that spawned it.
    pub parent: Option<String>,
    /// Whether it is the agent the user talks to when none is named.
    pub main: bool,
    /// Whether a turn of its runs.
    pub working: bool,
    /// The running turn, unique for its agent.
    pub turn: Option<String>,
    /// The model chosen.
    pub model: Option<String>,
    /// The messages accepted and not yet given to its model.
    pub queued: Vec<Queued>,
    /// The latest transcript items, oldest first.
    pub items: Vec<Item>,
    /// How many older items were left out.
    pub earlier: usize,
    /// What the running turn is doing.
    pub live: Option<Live>,
}

/// A message waiting for its agent.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Queued {
    /// Who wrote it, when not the user.
    pub author: Option<String>,
    /// What it says.
    pub text: String,
    /// Whether `text` was cut.
    pub truncated: bool,
}

/// An entry of a transcript.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Item {
    /// Its id, unique and stable for its agent.
    pub id: String,
    /// Whose it is.
    pub role: Role,
    /// Who wrote it, when neither the user nor the model.
    pub author: Option<String>,
    /// When it was made, in milliseconds since the Unix epoch.
    pub made: u64,
    /// What it holds, in order.
    pub blocks: Vec<Block>,
    /// Whether a stop cut its turn off here.
    pub stopped: bool,
    /// Whether anything of it was cut, so it is no source for a quote.
    pub truncated: bool,
}

/// Whose an item is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// The user's own.
    User,
    /// The model's.
    Assistant,
    /// An agent's or a plugin's, sent to this agent.
    Other,
}

/// A part of an item.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Block {
    /// Text. A reply's is markdown.
    Text {
        /// The text.
        text: String,
    },
    /// Reasoning the model showed.
    Reasoning {
        /// The text.
        text: String,
    },
    /// A tool call, with its result once it has one.
    ToolCall {
        /// Its id, unique for its agent.
        id: String,
        /// The tool.
        name: String,
        /// The arguments as JSON text, which may be cut.
        arguments: String,
        /// Where it stands.
        status: CallStatus,
        /// What it answered.
        output: Option<String>,
    },
    /// A file the user attached.
    File {
        /// Its name.
        label: String,
        /// Its text.
        text: String,
    },
    /// Content with no text form, such as `image`.
    Media {
        /// Its kind.
        kind: String,
    },
}

/// Where a tool call stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CallStatus {
    /// Its arguments still stream.
    Streaming,
    /// It has no result yet and does not run.
    Waiting,
    /// It runs.
    Running,
    /// It answered.
    Done,
    /// It failed, was refused or was stopped.
    Failed,
}

/// What a running turn is doing, replaced as a whole.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Live {
    /// The reply in flight: reasoning, text, then tool calls.
    pub blocks: Vec<Block>,
    /// The committed calls that run now, by their block's id.
    pub calls: Vec<LiveCall>,
    /// Whether the start of a block was cut.
    pub truncated: bool,
}

/// A running tool call.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveCall {
    /// The id of its [`Block::ToolCall`].
    pub id: String,
    /// The tool.
    pub name: String,
    /// Where it stands.
    pub status: CallStatus,
    /// A line on how far it got.
    pub progress: Option<String>,
}

/// A slash command.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Command {
    /// Its name, without the `/`.
    pub name: String,
    /// A line of help.
    pub help: String,
    /// What it takes after its name.
    pub args: CommandArgs,
}

/// What a slash command takes after its name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommandArgs {
    /// Nothing.
    None,
    /// Optional text.
    Text,
}

/// A list to choose from.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Picker {
    /// Its id, unique for the owner's run.
    pub id: String,
    /// Grows when what it shows changes. A pick names the one seen.
    pub revision: u64,
    /// The id of the agent its choice is for.
    pub agent: Option<String>,
    /// What is picked.
    pub title: String,
    /// More about it.
    pub body: String,
    /// The choices.
    pub items: Vec<PickerItem>,
    /// The position selected at first.
    pub selected: usize,
    /// Whether typed text may be the answer.
    pub free_text: bool,
    /// Whether several items may be ticked.
    pub multiple: bool,
    /// Whether typed text must be hidden and never kept.
    pub secret: bool,
    /// Whether it is too large to show, so it can only be closed.
    #[serde(default)]
    pub truncated: bool,
}

/// A choice of a picker.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PickerItem {
    /// What it shows.
    pub label: String,
    /// What is shown beside it.
    pub detail: Option<String>,
    /// What is shown when more is asked for.
    pub more: Option<String>,
    /// Whether it starts ticked.
    pub checked: bool,
    /// The position of the item it sits under. While that one is unticked
    /// in a picker of several, this one is off.
    pub parent: Option<usize>,
}

/// Something rig said to the user.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Notice {
    /// Its place among the owner's notices, 0 in an [`Outcome`].
    #[serde(default)]
    pub seq: u64,
    /// The id of the agent it is about.
    pub agent: Option<String>,
    /// How to show it.
    pub level: Level,
    /// What it says.
    pub text: String,
    /// Whether `text` is a message of the user's that came back unsent.
    #[serde(default)]
    pub returned: bool,
}

/// How a notice is shown.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Level {
    /// For information.
    Info,
    /// A warning.
    Warn,
    /// An error.
    Error,
}

/// An owner's portable description of a plugin-provided operation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Operation {
    /// Plugin-defined namespace.
    pub scope: String,
    /// Local command name, unique within the scope.
    pub name: String,
    /// Human-readable help; data, never executable instructions.
    pub help: String,
    /// Registration version. Unrelated catalog edits do not change it.
    pub revision: u64,
    /// Argument JSON schema.
    pub params: serde_json::Value,
    /// Response JSON schema.
    pub result: serde_json::Value,
    /// Why an installed operation cannot currently be invoked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unavailable: Option<String>,
}

/// Why an invocation could not be bound to the advertised operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InvokeError {
    Syntax,
    Stale,
    Unavailable(String),
    Arguments,
}
impl std::fmt::Display for InvokeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Syntax => f.write_str("usage: invoke scope/name@revision {JSON arguments}"),
            Self::Stale => f.write_str("operation absent or changed; rediscover it"),
            Self::Unavailable(why) => write!(f, "unavailable: {why}"),
            Self::Arguments => f.write_str("arguments must be valid JSON"),
        }
    }
}
impl std::error::Error for InvokeError {}
impl Operation {
    /// Scoped spelling for palettes, keyboards and voice tools.
    pub fn address(&self) -> String {
        format!("{}/{}@{}", self.scope, self.name, self.revision)
    }
}
impl State {
    /// Resolve only a versioned operation in this owner's catalog. The owner
    /// revalidates both the request incarnation and the operation revision.
    pub fn invoke(&self, agent: &str, text: &str) -> Result<Op, InvokeError> {
        let (address, json) = text
            .trim()
            .split_once(char::is_whitespace)
            .unwrap_or((text.trim(), "{}"));
        let (path, rev) = address.rsplit_once('@').ok_or(InvokeError::Syntax)?;
        let revision = rev.parse::<u64>().map_err(|_| InvokeError::Syntax)?;
        let (scope, name) = path.split_once('/').ok_or(InvokeError::Syntax)?;
        let op = self
            .operations
            .iter()
            .find(|o| o.scope == scope && o.name == name && o.revision == revision)
            .ok_or(InvokeError::Stale)?;
        if let Some(reason) = &op.unavailable {
            return Err(InvokeError::Unavailable(reason.clone()));
        }
        let params = serde_json::from_str(json).map_err(|_| InvokeError::Arguments)?;
        Ok(Op::Invoke {
            agent: agent.into(),
            scope: scope.into(),
            name: name.into(),
            revision,
            params,
        })
    }
}
