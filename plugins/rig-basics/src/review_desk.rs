//! Joined, read-only workflows for the main agent. Each action collects reports
//! in role order and returns incomplete work as a failure with the available evidence.
//!
//! ```
//! use rig_basics::review_desk::ReviewDeskPlugin;
//! use rig_harness::prelude::*;
//!
//! let mut app = App::new();
//! app.add_plugins(ReviewDeskPlugin);
//! ```

mod policy;

use crate::workflow::{AcceptedReport, JoinError, Limits, Workflow, register_read_only};
use rig_core::tool::ToolOutput;
use rig_harness::prelude::*;
use serde::Serialize;
use serde_json::{Value, json};

/// Adds Subagents and the main agent’s `evidence_review` and `trace_claim` tools.
#[derive(Default)]
pub struct ReviewDeskPlugin;

impl Plugin for ReviewDeskPlugin {
    fn build(&self, app: &mut App) {
        register_read_only(
            app,
            policy::EVIDENCE_REVIEW,
            policy::EVIDENCE_DESCRIPTION,
            Limits::new(4, 2),
            policy::evidence_review,
        );
        register_read_only(
            app,
            policy::TRACE_CLAIM,
            policy::TRACE_DESCRIPTION,
            Limits::new(2, 1),
            policy::trace_claim,
        );
        #[cfg(feature = "tui")]
        crate::workflow::presentation::add(app, &[policy::EVIDENCE_REVIEW, policy::TRACE_CLAIM]);
    }
}

async fn review(
    workflow: &Workflow,
    role: &'static str,
    assignment: &str,
    brief: impl Serialize,
    evidence: &[&AcceptedReport],
) -> Step {
    let assignment = format!(
        "{assignment}\n\nFor each question, read only the relative source paths explicitly allowed \
         by that question. Cite paths and lines for source observations, and distinguish \
         evidence from conjecture and source predictions from observed runs."
    );
    Step {
        role,
        result: workflow.join(role, &assignment, brief, evidence).await,
    }
}

struct Step {
    role: &'static str,
    result: Result<AcceptedReport, JoinError>,
}

impl Step {
    fn accepted(&self) -> Option<&AcceptedReport> {
        self.result.as_ref().ok()
    }

    fn into_value(self) -> Value {
        match self.result {
            Ok(report) => {
                json!({"role": self.role, "request": report.request(), "text": report.text()})
            }
            Err(missing) => json!({"role": self.role, "missing": {
                "kind": missing.kind(), "detail": missing.to_string()
            }}),
        }
    }
}

fn blank_question() -> ToolResult {
    ToolResult::failed(ToolExecutionError::refused("The question is blank"))
}

fn finish(steps: Vec<Step>, not_started: &[&str], guidance: &str) -> ToolResult {
    let complete = not_started.is_empty() && steps.iter().all(|step| step.result.is_ok());
    let status = if complete { "complete" } else { "failed" };
    let output = ToolOutput::json(json!({
        "status": status,
        "reports": steps.into_iter().map(Step::into_value).collect::<Vec<_>>(),
        "not_started": not_started,
        "guidance": guidance,
    }));
    if complete {
        ToolResult::success(output)
    } else {
        ToolResult::failed(ToolExecutionError::other(
            "Not all required reports were accepted",
        ))
        .with_output(output)
    }
}
