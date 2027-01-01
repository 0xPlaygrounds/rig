use crate::{Reject, Target};
use serde::{Deserialize, Serialize};

/// One page of a session's visible status. Repeat `since` with each continuation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatusRequest {
    pub node: String,
    pub session: String,
    pub since: Option<String>,
    pub continuation: Option<String>,
}

/// Authenticated transport scope. The owner must also filter by its own grants.
pub struct StatusScope {
    pub peer: String,
    pub node: String,
    pub session: String,
    pub targets: Vec<Target>,
}

/// Idle means never prompted. Waiting means a person is needed. Keep the
/// terminal state until the next prompt, including a turn the person stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum StatusState {
    Idle,
    Working,
    Done,
    Stopped,
    Waiting,
    Uncertain,
    Failed,
}

/// Owner metadata only. Use a trusted label, never message text or tool arguments.
/// `through` is the latest event sequence and `changed_at_ms` is Unix time in milliseconds.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatusRow {
    pub target: Target,
    pub title: String,
    pub state: StatusState,
    pub through: u64,
    pub changed_at_ms: u64,
    pub tool: Option<String>,
}

/// Stage pages until `next` is absent. Replace the view on reset, otherwise
/// upsert only the returned rows. Use the completed revision as the next `since`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum StatusReply {
    Page {
        rows: Vec<StatusRow>,
        revision: String,
        reset: bool,
        next: Option<String>,
    },
    Rejected(Reject),
}
