//! Target-scoped session protocol.
//!
//! ```
//! use rig_nodes::Op;
//! let snapshot = Op::Read { after: None };
//! ```

use serde::{Deserialize, Serialize};

mod reader;
#[cfg(feature = "network")]
mod network;
#[cfg(feature = "network")]
pub use network::{Grant, Grants, Link, Node, Pending};

pub use reader::Reader;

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

/// Retry a command with the same ID and identical arguments. It is done once
/// for each peer and target.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Op {
    /// What changed since the `through` of an earlier reply, or all of it.
    Read { after: Option<u64> },
    /// A message to the agent. A busy agent takes it into its turn, or after
    /// it with `queue`, as in the terminal at the machine.
    Submit {
        id: String,
        text: String,
        from: Origin,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        queue: bool,
    },
    /// Stops the turn that a reply named, and no later one.
    Cancel { id: String, turn: u64 },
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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RowKind {
    /// The person's words.
    User,
    /// Words that wait for the agent to take them.
    Waiting,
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
    /// One JSON object, in the exact text of the arguments it runs with.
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

/// Apply a response only to the target of the matching request.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Reply {
    /// The whole conversation. It replaces what the reader has.
    Snapshot {
        through: u64,
        /// The turn that runs, for [`Op::Cancel`].
        turn: Option<u64>,
        rows: Vec<Row>,
    },
    /// For a reader that stands at `after`, and for no other: `rows` replace
    /// all its rows from the one at `at` on. There can be fewer than before.
    Delta {
        after: u64,
        through: u64,
        turn: Option<u64>,
        at: usize,
        rows: Vec<Row>,
    },
    /// The command is taken, and on disk. A reader at `through` or later has
    /// what it changed. It does not move a reader.
    Accepted {
        through: u64,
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
}
