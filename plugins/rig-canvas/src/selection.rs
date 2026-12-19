//! Shared persisted selection state across Canvas views.
//!
//! Uses stable session/agent/entry/effect identifiers (never ephemeral ECS
//! [`Entity`] bits) so the native transcript, future `bevy_noodle` causal
//! graphs, artifact inspectors, live Wayland desktop surfaces, and read-only
//! time-travel scrubbers can synchronize through one shared key.

use bevy::prelude::*;
use rig_core::conversation::MessageId;
use rig_ecs::agent::AgentId;
use rig_harness::prelude::ShownAgent;

/// A stable, view-agnostic pointer to one piece of agent work.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum SelectionKey {
    /// An agent (main or subagent).
    Agent(AgentId),
    /// A specific message entry in an agent's conversation.
    Message { agent: AgentId, message: MessageId },
    /// A tool call, delegation, wait, or approval effect (by call/effect id).
    Effect { agent: AgentId, call_id: String },
    /// A visual or structured artifact produced by an effect.
    Artifact {
        agent: AgentId,
        call_id: String,
        index: usize,
    },
    /// A recorded action on an isolated Wayland desktop.
    DesktopAction {
        desktop_gen: u64,
        seq: u64,
        call_id: Option<String>,
    },
}

impl SelectionKey {
    /// The agent associated with this selection, if any.
    #[must_use]
    pub fn agent(&self) -> Option<&AgentId> {
        match self {
            Self::Agent(agent)
            | Self::Message { agent, .. }
            | Self::Effect { agent, .. }
            | Self::Artifact { agent, .. } => Some(agent),
            Self::DesktopAction { .. } => None,
        }
    }
}

/// The currently focused item shared by all Canvas views.
#[derive(Resource, Default, Clone, Debug, PartialEq, Eq)]
pub struct CanvasSelection {
    /// The selected key, if any.
    pub current: Option<SelectionKey>,
    /// Optional status hint (e.g. last clicked link or citation label).
    pub hint: Option<String>,
}

/// Request to update [`CanvasSelection`] from any Canvas surface.
#[derive(Event, Clone, Debug, PartialEq, Eq)]
pub struct Select {
    /// New selection key (`None` clears selection).
    pub key: Option<SelectionKey>,
    /// Optional human-readable hint (such as a clicked URL or file reference).
    pub hint: Option<String>,
}

impl Select {
    /// Selects `key` without an extra hint.
    #[must_use]
    pub fn key(key: SelectionKey) -> Self {
        Self {
            key: Some(key),
            hint: None,
        }
    }

    /// Selects `key` with an accompanying status hint.
    #[must_use]
    pub fn with_hint(key: SelectionKey, hint: impl Into<String>) -> Self {
        Self {
            key: Some(key),
            hint: Some(hint.into()),
        }
    }
}

/// Applies [`Select`] events to [`CanvasSelection`] and keeps [`ShownAgent`]
/// synchronized when an agent-scoped key is selected.
pub(crate) fn apply_select(
    event: On<Select>,
    mut selection: ResMut<CanvasSelection>,
    mut shown: ResMut<ShownAgent>,
    agents: Query<(Entity, &AgentId)>,
) {
    let next = event.event();
    if let Some(target_id) = next.key.as_ref().and_then(SelectionKey::agent)
        && let Some((entity, _)) = agents.iter().find(|(_, id)| *id == target_id)
        && shown.0 != Some(entity)
    {
        shown.0 = Some(entity);
    }
    selection.set_if_neq(CanvasSelection {
        current: next.key.clone(),
        hint: next.hint.clone(),
    });
}
