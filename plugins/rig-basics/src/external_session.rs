//! Shared components, resources and schedule sets through which companion
//! plugins coordinate with an external session front such as `rig-linear`.
//!
//! A plugin spawns [`SessionLink`] entities to attach external links, writes
//! [`SessionPlan`] to mirror live task progress, and reads [`ExternalSession`]
//! or [`ReportedOutcome`] to inspect the active session and its reported end.
//! Exit systems that publish final links or plan updates run in `Last`
//! `.before(SessionCloseSystems)`.
//!
//! ```no_run
//! use rig_basics::external_session::{SessionCloseSystems, SessionLink};
//! use rig_harness::prelude::*;
//!
//! let mut app = App::new();
//! app.add_systems(
//!     Last,
//!     (|mut commands: Commands| {
//!         commands.spawn(SessionLink::new(
//!             "Dev log",
//!             "https://example.com/devlog.md",
//!         ));
//!     })
//!     .before(SessionCloseSystems)
//!     .run_if(on_message::<AppExit>),
//! );
//! ```

use bevy_ecs::prelude::*;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// A link about this session, on an entity of its own: `label` is what is
/// shown, `url` where it leads.
///
/// A plugin can spawn one for an external session front to attach as an
/// external link on the session, or query it to read links published by
/// another plugin.
#[derive(Component, Clone, Debug, PartialEq, Eq, Hash)]
pub struct SessionLink {
    /// What the link is, such as `Pull request #7`.
    pub label: String,
    /// The absolute URL.
    pub url: String,
}

impl SessionLink {
    /// The link to `url`, shown as `label`.
    pub fn new(label: impl Into<String>, url: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            url: url.into(),
        }
    }
}

/// Where a step of [`SessionPlan`] stands.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PlanStatus {
    /// Not started yet.
    #[default]
    Pending,
    /// Currently being worked on.
    InProgress,
    /// Finished.
    Completed,
    /// Dropped or stopped before finishing.
    Canceled,
}

/// One step of [`SessionPlan`].
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct PlanItem {
    /// What the step is.
    pub content: String,
    /// Where the step stands.
    pub status: PlanStatus,
}

impl PlanItem {
    /// A step whose text is `content` and status is `status`.
    pub fn new(content: impl Into<String>, status: PlanStatus) -> Self {
        Self {
            content: content.into(),
            status,
        }
    }
}

/// Live plan steps published by a plugin so an active session front can mirror
/// them while the run progresses.
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq)]
pub struct SessionPlan(pub Vec<PlanItem>);

/// How the main agent ended a run via an outcome tool.
#[derive(Serialize, Deserialize, JsonSchema, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum OutcomeKind {
    /// The task is complete.
    Done,
    /// The task cannot be completed.
    GaveUp,
    /// Further input is required before continuing.
    NeedsInput,
}

/// The outcome reported by the main agent for this session.
#[derive(Resource, Clone, Debug, PartialEq, Eq)]
pub struct ReportedOutcome {
    /// How the run ended.
    pub status: OutcomeKind,
    /// The Markdown summary reported for the session.
    pub summary: String,
    /// Options offered when `status` is [`OutcomeKind::NeedsInput`].
    pub options: Vec<String>,
}

/// Marks an external session whose current work has settled and which is waiting for input.
#[derive(Component, Debug)]
pub struct SessionInputWait;

/// Identity and target of an external session mirroring this run.
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq)]
pub struct ExternalSession {
    /// The external provider name, such as `"linear"`.
    pub provider: String,
    /// The remote session identifier, once known.
    pub session_id: Option<String>,
    /// The web URL of the remote session, once known.
    pub url: Option<String>,
    /// The linked issue identifier (such as `"ENG-1"`), when known.
    pub issue: Option<String>,
}

/// In `Last`, after [`RecordRedactSystems`](crate::redact::RecordRedactSystems):
/// the systems that flush final session updates, links and close requests to
/// an external session on exit.
///
/// An active external-session front (such as `rig-linear`) configures this set
/// in `Last` after [`RecordRedactSystems`](crate::redact::RecordRedactSystems);
/// when no front is active, the set stays empty and ordering
/// `.before(SessionCloseSystems)` is a no-op. The order holds only for writers
/// that name this set.
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SessionCloseSystems;
