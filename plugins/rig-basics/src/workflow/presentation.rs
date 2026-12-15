//! Keep successful review reports in the transcript without repeating their JSON in chat.

use super::Report;
use rig_core::message::{Message, ToolResultContent};
use rig_harness::prelude::*;
use rig_tui::{RenderBatch, RenderSystems, TranscriptRender, ratatui::text::Line};

fn reports(part: &ToolResultContent) -> &[serde_json::Value] {
    let ToolResultContent::Json { value } = part else {
        return &[];
    };
    value
        .get("reports")
        .and_then(|v| v.as_array())
        .map_or(&[], Vec::as_slice)
}

// A matching envelope alone is not evidence that this action accepted a report.
pub(crate) fn accepted(
    names: &[&str],
    conversation: &Conversation,
    request: &str,
    text: &str,
) -> bool {
    for entry in conversation.entries().rev() {
        let Message::User { content } = entry.message else {
            continue;
        };
        for result in content.iter().filter_map(|part| part.as_tool_result()) {
            if result.is_error || !names.contains(&result.name.as_str()) {
                continue;
            }
            for part in &result.content {
                if reports(part).iter().any(|report| {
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

pub(crate) fn add(app: &mut App, names: &'static [&'static str]) {
    app.add_systems(
        TranscriptRender,
        (move || names).pipe(compact).in_set(RenderSystems::Render),
    );
}

fn compact(
    In(names): In<&'static [&'static str]>,
    mut batch: ResMut<RenderBatch>,
    conversations: Query<&Conversation>,
) {
    if batch.pane.is_none() {
        return;
    }
    let Some(conversation) = batch.agent.and_then(|agent| conversations.get(agent).ok()) else {
        return;
    };
    for &name in names {
        for (call, output) in batch.tools_mut(name) {
            let has_reports = call
                .result
                .as_ref()
                .is_some_and(|result| result.content.iter().any(|part| !reports(part).is_empty()));
            if !call.failed() && !call.stopped() && has_reports {
                output.lines = vec![
                    call.header(
                        call.argument("name").unwrap_or(name),
                        "reports returned · /agents for details",
                    )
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
            && accepted(names, conversation, &request.0, &text)
        {
            output.lines = vec![Line::from(format!("  ↳ {} · report", entry.title)).into()];
        }
    }
}
