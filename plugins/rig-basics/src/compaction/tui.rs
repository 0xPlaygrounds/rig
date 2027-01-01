//! The summary in the terminal view: a block that says it stands for the
//! earlier messages, then the summary and its file lists as its entry holds
//! them, below the messages it replaced ([`rig_ecs::archive::Replaced`]) since the conversation
//! was last replaced whole (a reset of its log). A plugin that
//! draws summaries its own way draws [`summary_author`]'s entries in a
//! system after [`SummaryLooks`].

use rig_ecs::prelude::*;
use rig_memory::summary_body;
use rig_tui::ratatui::style::Style;
use rig_tui::ratatui::text::Line;
use rig_tui::{LookLine, RenderBatch, RenderSystems, Theme, TranscriptRender};

use crate::compaction::summary_author;

/// The system that draws summaries in the terminal view, in
/// [`RenderSystems::Render`]. A plugin that draws them its own way runs
/// after it.
#[derive(SystemSet, Clone, Debug, PartialEq, Eq, Hash)]
pub struct SummaryLooks;

/// Draws summaries in the terminal view.
pub(crate) fn add(app: &mut App) {
    app.add_systems(
        TranscriptRender,
        draw.in_set(SummaryLooks).in_set(RenderSystems::Render),
    );
}

/// Draws the summaries, each from its own entry's text.
fn draw(mut batch: ResMut<RenderBatch>, theme: Res<Theme>) {
    let AuthorKind::Plugin(plugin) = summary_author().kind else {
        return;
    };
    let width = usize::from(batch.width);
    for (summary, output) in batch.entries_mut(&plugin) {
        output.lines = summary_lines(summary_body(&summary.text), &theme, width);
    }
}

/// A summary's banner and markdown body.
fn summary_lines(body: &str, theme: &Theme, width: usize) -> Vec<LookLine> {
    let style = Style::new().magenta();
    let mut lines = vec![LookLine::from(Line::styled(
        "The earlier messages were compacted into this summary",
        style.bold(),
    ))];
    lines.extend(rig_tui::markdown::render(body, theme, Some(width)));
    lines
}

#[cfg(test)]
mod tests;
