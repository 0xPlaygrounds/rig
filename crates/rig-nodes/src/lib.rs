//! Target-scoped session protocol.
//!
//! ```
//! use rig_nodes::Op;
//! let snapshot = Op::Read { after: None };
//! ```

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

#[cfg(feature = "network")]
mod network;
mod page;
mod reader;
#[cfg(all(unix, feature = "pairing"))]
pub use network::pairing::{PairCheck, PairedNode};
#[cfg(feature = "network")]
pub use network::{Grant, Grants, Link, Node, Pending};

pub use page::{
    Action, Agent, AnswerDraft, Desk, Lost, Machine, Message, Page, Sending, Tell, Unsent,
};
pub use reader::{Change, Reader};

/// The most bytes that a request takes as JSON.
pub(crate) const MAX_REQUEST: usize = 64 * 1024;

/// Stable, non-recycled identities. The node is the owner's Iroh endpoint ID.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Target {
    pub node: String,
    pub session: String,
    pub agent: String,
}

/// One operation on one target. Caller identity comes from the connection.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub target: Target,
    pub op: Op,
}

/// Where a reader of a conversation stands. Only the session that gave it knows
/// what it means, and only while it runs: `run` is another one after a restart.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cursor {
    pub run: String,
    pub at: u64,
}

/// A plugin type or branch and its own switch in settings.toml.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PluginSwitch {
    pub id: String,
    pub on: bool,
}

/// Operations provided by the live session's plugins.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum SessionCommand {
    Commands,
    Plugins,
    Turn {
        revision: String,
        changes: Vec<PluginSwitch>,
    },
    Build {
        revision: String,
    },
    /// One base64 chunk. `at` counts decoded bytes. The last chunk returns a sealed ID.
    Put {
        id: String,
        name: String,
        kind: String,
        at: usize,
        more: bool,
        data: String,
    },
    /// Read a saved user image by transcript row, in base64 chunks.
    Image {
        row: String,
        at: usize,
    },
    Work,
    Terminal,
    TerminalKey {
        id: String,
        key: String,
    },
    TerminalPaste {
        id: String,
        text: String,
    },
    TerminalSize {
        id: String,
        cols: u16,
        rows: u16,
    },
    /// Which agent each one belongs to, and which have work in the background.
    Tree,
    /// The files that `@` and what follows it can mean, at the end of `text`.
    Complete {
        text: String,
    },
    /// What the line to write in goes by: the person's own keys, and what they
    /// wrote before in this project, the newest last.
    Writing,
    /// Puts a draft that the person threw away in the history of the project.
    Keep {
        text: String,
    },
    /// Branch at a transcript message. Returns the new agent and its recalled draft.
    Rewind {
        message: String,
    },
    /// Gives back words of a person that no model got, and that none gets then: all that
    /// wait for the agent or that a stopped turn left over, or the `newest` alone.
    Unsent {
        newest: bool,
    },
    Status,
    Presentation {
        width: Option<u16>,
    },
    Run {
        line: String,
    },
    Rename {
        name: String,
        #[serde(default)]
        session: bool,
    },
    Picker,
    Choose {
        id: String,
        revision: String,
        #[serde(default)]
        items: Vec<String>,
        text: Option<String>,
    },
    Cancel {
        id: String,
        revision: String,
    },
    ModelOptions,
    Model {
        model: Option<String>,
        effort: Option<String>,
    },
    Question,
    Answer {
        question: String,
        #[serde(default)]
        choices: Vec<String>,
        text: Option<String>,
    },
}

impl SessionCommand {
    /// Capability bit an owner advertises if it can decode this operation.
    pub fn capability(&self) -> u64 {
        match self {
            Self::Commands | Self::Run { .. } => 1,
            Self::Plugins | Self::Turn { .. } | Self::Build { .. } => 16384,
            Self::Terminal
            | Self::TerminalKey { .. }
            | Self::TerminalPaste { .. }
            | Self::TerminalSize { .. } => 32,
            Self::Tree | Self::Complete { .. } | Self::Writing => 2,
            Self::Rewind { .. } => 65536,
            Self::Unsent { .. } => 2048,
            Self::Keep { .. } => 32768,
            Self::Work => 64,
            Self::Picker | Self::Choose { .. } | Self::Cancel { .. } => 4,
            Self::Status => 1024,
            Self::Put { .. } | Self::Image { .. } => 512,
            Self::Presentation { .. } => 4096,
            Self::Question | Self::Answer { .. } => 8,
            Self::Rename { .. } | Self::ModelOptions | Self::Model { .. } => 16,
        }
    }

    pub fn reads(&self) -> bool {
        matches!(
            self,
            Self::Commands
                | Self::Plugins
                | Self::Work
                | Self::Question
                | Self::ModelOptions
                | Self::Tree
                | Self::Complete { .. }
                | Self::Writing
                | Self::Terminal
                | Self::Picker
                | Self::Status
                | Self::Image { .. }
                | Self::Presentation { .. }
        )
    }
}

/// A new agent's optional name and directory on the owner's machine.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Birth {
    pub incarnation: String,
    pub name: String,
    pub folder: String,
}

/// One settings change against the revision returned by this session.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum SettingsEdit {
    Set {
        revision: String,
        path: Vec<String>,
        value: serde_json::Value,
    },
    Reset {
        revision: String,
        path: Vec<String>,
    },
    Undo {
        revision: String,
    },
}

/// The owner can apply a revision-checked edit outside the agent loop.
pub const SETTINGS_EDIT: u64 = 8192;

/// Retry a command with the same ID and identical arguments. It is done once
/// for each peer and target.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Op {
    /// The running node's build, independent of the builds of its sessions.
    Version,
    Command {
        incarnation: String,
        id: String,
        command: SessionCommand,
    },
    EditSettings {
        incarnation: String,
        id: String,
        page: String,
        edit: SettingsEdit,
    },
    /// The running plugins' settings. A known revision asks only for a change.
    Settings {
        incarnation: String,
        revision: Option<String>,
    },
    Sessions,
    /// The latest virtual desktop picture for this agent and session run. A
    /// matching cursor waits for a change for up to a second. Zero asks anew.
    Desktop {
        incarnation: String,
        after: u64,
    },
    /// Route a conversation operation only to this live session incarnation.
    Attached {
        incarnation: String,
        op: Box<Op>,
    },
    Start {
        id: String,
        /// One that is there: a whole path, one from `~`, or one from the
        /// folder that [`Reply::Choices`] names.
        folder: String,
        resume: Option<String>,
        /// `vendor/model`, or none for the usual one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        model: Option<String>,
    },
    /// What became of the [`Op::Start`] with this id from the same peer.
    Started {
        id: String,
    },
    /// What a session can be started with.
    Choices,
    Stop {
        id: String,
        incarnation: String,
    },
    /// Another agent beside the target, with its model and tools and nothing of
    /// its conversation. The same id makes it once.
    NewAgent {
        id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        birth: Option<Birth>,
    },
    /// Closes the target with its sub-agents and keeps what they said, as `/agent close`
    /// does: not while it works, asks or is the last. The answer is [`Reply::Closed`] or
    /// [`Reply::Failed`] with the reason.
    CloseAgent {
        id: String,
    },
    /// What changed since the `through` of an earlier reply, or the newest of
    /// it all.
    Read {
        after: Option<Cursor>,
    },
    /// The session of the node that can be reached, and its agents. Of the
    /// target only the node matters.
    List,
    /// As [`Op::List`], with what the status line of each agent says. A build
    /// that does not know this refuses it, and refuses an [`AgentRow`] with
    /// more than it knows, so only who asks for it gets it.
    /// A node asked for one session (session set, agent empty) answers with that
    /// session or a confirmed empty list. An error is not evidence of absence.
    ListAbout,
    /// The rows above the row `before`, for a reader that stands at `at`.
    Older {
        at: Cursor,
        before: usize,
    },
    /// All of the row with the id `row`, which was [`cut`](Row::cut), for a
    /// reader that stands at `at`. It comes in parts: `from` is how many bytes
    /// of it came before.
    Whole {
        at: Cursor,
        row: String,
        from: usize,
    },
    /// A message to the agent. A busy agent takes it into its turn, or after
    /// it with `queue`, as in the terminal at the machine.
    Submit {
        id: String,
        /// Sealed IDs of this sender's files in this session and agent.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        attached: Vec<String>,
        /// A previous submission by this peer to this agent that the person continues.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        continues: Option<String>,
        text: String,
        from: Origin,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        queue: bool,
    },
    /// Stops the turn that a reply named, and no later one.
    Cancel {
        id: String,
        turn: u64,
    },
}

impl Op {
    /// Whether it only asks, and changes nothing.
    pub fn reads(&self) -> bool {
        if let Self::Command { command, .. } = self {
            return command.reads();
        }
        if let Self::Attached { op, .. } = self {
            return matches!(
                **op,
                Self::Read { .. } | Self::Older { .. } | Self::Whole { .. }
            );
        }
        !matches!(
            self,
            Self::Submit { .. }
                | Self::EditSettings { .. }
                | Self::Cancel { .. }
                | Self::Start { .. }
                | Self::Stop { .. }
                | Self::NewAgent { .. }
                | Self::CloseAgent { .. }
        )
    }
}

/// Whose words a message has. The sending program says so, and it is never
/// read off the text. It labels the message for the model and is no security
/// boundary: a paired machine is trusted to tell the truth.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Origin {
    /// A person typed or said it in a window, just now.
    Person,
    /// A program or an agent wrote it. The model is told that these are not
    /// the user's words.
    Program { name: String },
}

/// One thing in a conversation, as the terminal at the machine shows it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Row {
    /// Stays the same while the row changes.
    pub id: String,
    pub kind: RowKind,
    /// What it says. For a tool call, what came of it.
    pub text: String,
    /// Who said it, when it is neither the person nor the agent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub by: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call: Option<Call>,
    /// Whether something was too long to send. A line in its place says how
    /// much.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cut: bool,
    /// The id of the [`Op::Submit`] that sent it, if one did. Whoever sent it
    /// finds the answer by it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sent: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RowKind {
    /// The person's words.
    User,
    /// Words that wait for the agent to take them.
    Waiting,
    /// Words that no turn took, as after a restart. They go to the agent with
    /// the next message to it.
    Kept,
    Agent,
    Tool,
    /// What another agent, or a program, told this one.
    Report,
    /// Stands for the rows above it, which the model has no more.
    Summary,
    /// What Rig says of the conversation.
    Notice,
}

/// A tool call of a [`Row`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Call {
    pub tool: String,
    /// One JSON object, in the exact text of the arguments it runs with,
    /// unless the row is [`cut`](Row::cut).
    pub arguments: String,
    pub status: CallStatus,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CallStatus {
    /// It has not started.
    Waiting,
    Running,
    Done,
    /// The tool says that it failed.
    Failed,
    /// It never ran.
    Refused,
    /// It started, and nobody knows what came of it.
    Uncertain,
}

/// An agent in a list, without anything from its conversation but its title.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentRow {
    /// Its id, for a [`Target`].
    pub agent: String,
    /// What it works on, or its name if nothing says so.
    pub title: String,
    pub state: AgentState,
    /// Whether a message waits that goes to it only with the next one.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub kept: bool,
    /// A tool that it runs now, or what it waits for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool: Option<String>,
    /// What its status line says besides, for [`Op::ListAbout`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub about: Option<About>,
}

/// What the status line of an agent says.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct About {
    /// `vendor/model`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// How much it reasons, when that was set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    /// What it does now, such as `writing`.
    pub doing: String,
    /// When it began to, in milliseconds since 1970.
    pub since: u64,
    /// How much of the model's context is used, in parts of a hundred.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<u8>,
}

/// What an agent does, or how its last turn ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentState {
    /// It was never asked anything.
    Idle,
    /// It begins nothing before the sources of its tools are ready or failed,
    /// which [`AgentRow::tool`] names.
    Starting,
    Working,
    /// It has a question for the person at the machine.
    Asking,
    Done,
    Stopped,
    Failed,
    /// Its last turn was cut off, and nobody knows what came of a tool call.
    Uncertain,
}

/// A running session and the incarnation that can be stopped.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionRow {
    pub id: String,
    pub start: String,
    pub incarnation: String,
    pub pid: u32,
    pub agents: Vec<AgentRow>,
    /// The owner's [`SessionCommand::capability`] bits. Zero means none, `None` means
    /// the listing node did not report them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commands: Option<u64>,
    /// What the person named it.
    #[serde(default)]
    pub name: Option<String>,
    /// The start of the first message to it.
    #[serde(default)]
    pub first: Option<String>,
    /// Where it works.
    #[serde(default)]
    pub folder: Option<String>,
    /// The fox that it has for good. A node of an older build tells none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fox: Option<FoxRow>,
    /// Whose each of its sub-agents is, by their ids. A build that does not know of this
    /// passes over it.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tree: BTreeMap<String, String>,
    /// Why the last complete roster is shown instead of a fresh one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub why: Option<String>,
}

/// What a fox is called, and its genes as `rig_ink::Genome` reads them.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FoxRow {
    pub name: String,
    pub genes: String,
}

impl SessionRow {
    /// Its name, or else its folder and what it was first asked. Empty if neither is
    /// known.
    fn title(&self) -> String {
        let set = |text: &Option<String>| {
            let text = text.as_deref().unwrap_or_default();
            let text: String = text.chars().filter(|it| !it.is_control()).collect();
            Some(text.trim().to_owned()).filter(|text| !text.is_empty())
        };
        if let Some(name) = set(&self.name) {
            return name;
        }
        let first = set(&self.first);
        let Some(folder) = set(&self.folder) else {
            return first.unwrap_or_default();
        };
        let last = folder.trim_end_matches('/').rsplit('/').next();
        let last = last.filter(|it| !it.is_empty()).unwrap_or("/");
        format!("{last} · {}", first.as_deref().unwrap_or("new"))
    }

    /// What a person calls each of `rows`, in their order. The id is in it only
    /// where nothing else tells two apart.
    pub fn names(rows: &[Self]) -> Vec<String> {
        let titles: Vec<_> = rows.iter().map(Self::title).collect();
        let name = |(row, title): (&Self, &String)| match title.as_str() {
            "" => row.id.clone(),
            _ if titles.iter().filter(|it| *it == title).count() > 1 => {
                format!("{title} ({})", row.id)
            }
            _ => title.clone(),
        };
        rows.iter().zip(&titles).map(name).collect()
    }
}

/// Apply a response only to the target of the matching request.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Reply {
    /// The agent was closed.
    Closed,
    Version(String),
    /// A complete base64 PNG, or empty when the frame hasn't changed.
    Picture {
        frame: u64,
        png: String,
    },
    /// Public descriptions and values, or just the unchanged revision.
    Settings(serde_json::Value),
    Command(serde_json::Value),
    Sessions(Vec<SessionRow>),
    Starting,
    /// The session that was started is there.
    Started(SessionRow),
    /// It was not started, and why, in words for the person.
    Failed(String),
    Choices {
        /// The usual one, if the machine has one.
        model: Option<String>,
        /// Recent models followed by available ones on that machine, without the usual one.
        models: Vec<String>,
        /// Where a folder that is no whole path begins.
        folder: String,
    },
    Stopping,
    /// The agent that was made, once it is saved.
    Agent(AgentRow),
    /// The newest rows of the conversation, as many as fit. They replace what
    /// the reader has. `first` is the place of the first of them, and so how
    /// many older ones there are for [`Op::Older`].
    Snapshot {
        through: Cursor,
        /// The turn that runs, for [`Op::Cancel`].
        turn: Option<u64>,
        first: usize,
        rows: Vec<Row>,
    },
    /// For the reader that asked: `rows` replace every row from the place `at`
    /// on. There can be fewer than before.
    Delta {
        through: Cursor,
        turn: Option<u64>,
        at: usize,
        rows: Vec<Row>,
    },
    /// Rows that go above those the reader has. The place of the first of them
    /// is `first`.
    Older {
        first: usize,
        rows: Vec<Row>,
    },
    /// A part of the JSON of a [`Row`], and whether more follows.
    Part {
        text: String,
        more: bool,
    },
    /// Every agent that the one who asks may read. It replaces the last list.
    Agents {
        session: String,
        agents: Vec<AgentRow>,
    },
    /// The command is taken, and on disk. It does not move a reader.
    Accepted {
        through: Cursor,
    },
    Rejected(Reject),
}

/// Client-visible failures contain no owner diagnostics or plugin internals.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Reject {
    Denied,
    Conflict,
    Stale,
    Busy,
    Missing,
    Invalid,
    Uncertain,
    /// The session cannot save anything now, so nothing was done.
    Unsaved,
}
