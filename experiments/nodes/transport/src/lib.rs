//! Target-scoped session protocol.
//!
//! ```
//! use rig_nodes_transport::Op;
//! let snapshot = Op::Read { after: None };
//! ```

use serde::{Deserialize, Serialize};

mod status;
pub use status::{StatusReply, StatusRequest, StatusRow, StatusScope, StatusState};

#[cfg(feature = "network")]
mod network;
#[cfg(all(unix, feature = "pairing"))]
pub use network::pairing::{PAIRING_DEFAULT, PairCheck, PairedNode};
#[cfg(feature = "network")]
pub use network::{Grant, Grants, Link, Node, Pending, PendingStatus};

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

/// Retry mutations with the same ID and identical arguments, scoped by peer and target.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Op {
    /// None requests a snapshot. A cursor denotes the last applied event.
    Read {
        after: Option<u64>,
    },
    Submit {
        id: String,
        text: String,
    },
    /// The owner must verify that this exact challenge is still pending.
    Approve {
        id: String,
        pending: String,
    },
    /// Cancellation addresses a turn, never a transport stream.
    Cancel {
        id: String,
        turn: String,
    },
}

/// An owner-projected event. Sequence numbers start at one within a target.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Event {
    pub seq: u64,
    pub kind: String,
    pub text: String,
}

/// Apply a response only to the target of the matching request.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Reply {
    /// Replace the local view on first read or cursor loss.
    Snapshot {
        through: u64,
        events: Vec<Event>,
        plugins: Vec<String>,
    },
    /// Contiguous events after the supplied cursor up to and including `through`.
    Delta {
        through: u64,
        events: Vec<Event>,
    },
    /// Receipt of a mutation. This watermark does not advance the reader's cursor.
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
