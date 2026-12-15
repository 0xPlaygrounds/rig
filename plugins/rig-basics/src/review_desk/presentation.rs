//! Keep successful review reports in the transcript without repeating their JSON in chat.

use super::policy;
use crate::workflow::Report;
use rig_core::message::{Message, ToolResultContent};
use rig_harness::prelude::*;
use rig_tui::{RenderBatch, RenderSystems, TranscriptRender, ratatui::text::Line};

// A matching envelope alone is not evidence that this action accepted a report.
fn accepted(conversation: &Conversation, request: &str, text: &str) -> bool {
    for entry in conversation.entries().rev() {
        let Message::User { content } = entry.message else {
            continue;
        };
        for result in content.iter().filter_map(|part| part.as_tool_result()) {
            if result.is_error
                || !matches!(
                    result.name.as_str(),
                    policy::EVIDENCE_REVIEW | policy::TRACE_CLAIM
                )
            {
                continue;
            }
            for part in &result.content {
                let ToolResultContent::Json { value } = part else {
                    continue;
                };
                let Some(reports) = value.get("reports").and_then(|v| v.as_array()) else {
                    continue;
                };
                if reports.iter().any(|report| {
                    report.get("request").and_then(|v| v.as_str()) == Some(request)
                        && report.get("text").and_then(|v| v.as_str()) == Some(text)
                }) {
                    return true;
                }
            }
        }
    }
    false
}

pub(super) fn add(app: &mut App) {
    app.add_systems(TranscriptRender, compact.in_set(RenderSystems::Render));
}

fn compact(mut batch: ResMut<RenderBatch>, conversations: Query<&Conversation>) {
    if batch.pane.is_none() {
        return;
    }
    let Some(conversation) = batch.agent.and_then(|agent| conversations.get(agent).ok()) else {
        return;
    };
    for name in [policy::EVIDENCE_REVIEW, policy::TRACE_CLAIM] {
        for (call, output) in batch.tools_mut(name) {
            if !call.failed() && !call.stopped() && call.result.is_some() {
                output.lines = vec![
                    call.header(name, "reports returned · /agents for details")
                        .into(),
                ];
            }
        }
    }
    for (entry, output) in batch.entries_mut("") {
        let author = entry
            .id
            .and_then(|id| conversation.index_of(id))
            .and_then(|i| conversation.author(i));
        if let Some(request) = author
            .filter(|a| a.kind == AuthorKind::Agent)
            .and_then(|a| a.request.as_ref())
            && let Ok(Report::Complete { text }) = serde_json::from_str(&entry.text)
            && accepted(conversation, &request.0, &text)
        {
            output.lines = vec![Line::from(format!("  ↳ {} · report", entry.title)).into()];
        }
    }
}
