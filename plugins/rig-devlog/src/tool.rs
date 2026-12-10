//! Main-agent `devlog` open tool for structured checklist and handoff updates.

use rig_core::tool::{ToolExecutionError, ToolOutput, ToolResult};
use rig_harness::prelude::*;
use schemars::JsonSchema;
use serde::Deserialize;
use thiserror::Error;

use crate::model::{TaskError, TaskSpec, TaskStatus};
use crate::{DevlogRuntime, sync_session_plan};

/// Tool name exposed to the main agent when devlog persistence is active.
pub const TOOL_NAME: &str = "devlog";

/// Concise tool description surfaced to the model.
pub const TOOL_DESCRIPTION: &str = "Persist structured cross-session task checklists, decisions, \
    and run handoff summaries for the current issue. Call this instead of tracking plans only in \
    prose.";

#[derive(Debug, Error)]
enum ActionError {
    #[error("{0}")]
    InvalidInput(&'static str),
    #[error("{0}")]
    Task(#[from] TaskError),
}

/// Supported mutations accepted by the `devlog` tool.
#[derive(Deserialize, JsonSchema, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DevlogAction {
    /// Replace the issue's ordered task checklist.
    SetPlan,
    /// Append one task to the checklist.
    AddTask,
    /// Update an existing task's status, notes, or title.
    UpdateTask,
    /// Record an architectural decision or user answer across sessions.
    AddDecision,
    /// Record a concise handoff summary for this run before pausing or exiting.
    Summarize,
}

/// Flat JSON-object arguments for the `devlog` open tool.
#[derive(Deserialize, JsonSchema, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct DevlogToolArgs {
    /// Operation to perform on the devlog state.
    pub action: DevlogAction,
    /// Full task checklist for `set_plan`.
    #[serde(default)]
    pub tasks: Option<Vec<TaskSpec>>,
    /// Task identifier for `add_task` or `update_task` (e.g. `"T1"`).
    #[serde(default)]
    pub id: Option<String>,
    /// Task title for `add_task` or `update_task`.
    #[serde(default)]
    pub title: Option<String>,
    /// Task status for `add_task` or `update_task`.
    #[serde(default)]
    pub status: Option<TaskStatus>,
    /// Implementation notes for `add_task` or `update_task`.
    #[serde(default)]
    pub notes: Option<String>,
    /// Decision or user clarification to persist for `add_decision`.
    #[serde(default)]
    pub decision: Option<String>,
    /// Concise handoff summary for `summarize`.
    #[serde(default)]
    pub summary: Option<String>,
}

/// Registers the `devlog` open tool if not yet registered.
pub(crate) fn register_tool(app: &mut App) {
    app.add_open_tool(
        TOOL_NAME,
        TOOL_DESCRIPTION,
        ToolOptions::default(),
        on_devlog_call,
    );
}

fn on_devlog_call(
    called: On<ToolCalled<DevlogToolArgs>>,
    agents: MainAgentQuery,
    mut calls: Query<&mut Decision, ToolCalls>,
    mut runtime: ResMut<DevlogRuntime>,
    mut commands: Commands,
) {
    let Ok(mut call) = calls.get_mut(called.call) else {
        return;
    };
    if main_agent(&agents) != Some(called.agent) {
        call.decide(
            Decider::plugin("devlog"),
            ToolResult::failed(ToolExecutionError::refused(
                "only the main agent may update the devlog",
            )),
        );
        return;
    }

    if !runtime.active || runtime.store.is_none() {
        call.decide(
            Decider::plugin("devlog"),
            ToolResult::failed(ToolExecutionError::refused(
                "devlog persistence is unavailable for this run",
            )),
        );
        return;
    }

    match apply_tool_action(&mut runtime, called.args.clone()) {
        Ok((message, plan_changed)) => {
            if plan_changed {
                let items = runtime.state.to_plan_items();
                commands.queue(move |world: &mut World| {
                    sync_session_plan(world, items);
                });
            }
            call.decide(
                Decider::plugin("devlog"),
                ToolResult::success(ToolOutput::text(message)),
            );
        }
        Err(err) => {
            call.decide(
                Decider::plugin("devlog"),
                ToolResult::failed(ToolExecutionError::invalid_args(err.to_string())),
            );
        }
    }
}

fn apply_tool_action(
    runtime: &mut DevlogRuntime,
    args: DevlogToolArgs,
) -> Result<(String, bool), ActionError> {
    match args.action {
        DevlogAction::SetPlan => {
            let tasks = args.tasks.ok_or(ActionError::InvalidInput(
                "`tasks` is required for `set_plan`",
            ))?;
            let count = tasks.len();
            runtime.state.set_plan(tasks)?;
            Ok((format!("Updated plan with {count} task(s)."), true))
        }
        DevlogAction::AddTask => {
            let id = args
                .id
                .ok_or(ActionError::InvalidInput("`id` is required for `add_task`"))?;
            let title = args.title.ok_or(ActionError::InvalidInput(
                "`title` is required for `add_task`",
            ))?;
            let spec = TaskSpec {
                id: id.clone(),
                title,
                status: args.status,
                notes: args.notes,
            };
            runtime.state.add_task(spec)?;
            Ok((format!("Added task `{id}`."), true))
        }
        DevlogAction::UpdateTask => {
            let id = args.id.ok_or(ActionError::InvalidInput(
                "`id` is required for `update_task`",
            ))?;
            runtime
                .state
                .update_task(&id, args.title, args.status, args.notes)?;
            Ok((format!("Updated task `{id}`."), true))
        }
        DevlogAction::AddDecision => {
            let decision = args
                .decision
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or(ActionError::InvalidInput(
                    "non-empty `decision` is required for `add_decision`",
                ))?;
            let added = runtime.state.add_decision(decision);
            let msg = if added {
                "Recorded decision in devlog.".to_owned()
            } else {
                "Decision already recorded in devlog.".to_owned()
            };
            Ok((msg, false))
        }
        DevlogAction::Summarize => {
            let summary = args
                .summary
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or(ActionError::InvalidInput(
                    "non-empty `summary` is required for `summarize`",
                ))?;
            runtime.current_run_summary = Some(summary.to_owned());
            Ok(("Recorded run summary in devlog.".to_owned(), false))
        }
    }
}
