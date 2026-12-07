//! [`StickyPromptPlugin`]: pins the most recent user message scrolled above
//! a transcript pane's top row over that row, so the prompt stays in sight
//! through long replies and while scrolling through earlier turns. It hides
//! whenever that message is visible on screen.
//!
//! ```no_run
//! use rig_harness::prelude::*;
//!
//! App::new().add_plugins((rig_tui::TuiPlugin, rig_tui::sticky::StickyPromptPlugin));
//! ```

use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use ratatui::style::{Style, Stylize};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Clear, Widget};
use rig_core::completion::Message;
use rig_core::conversation::{Conversation, EntryRef, attached_file, unattached};
use rig_core::message::UserContent;
use rig_ecs::agent::Conversation as AgentConversation;
use rig_harness::main_agent::ShownAgent;
use rig_tools::shorten;

use crate::pane::{DrawPanes, PaneState, TranscriptPane, TranscriptSource};
use crate::panel::{PanelCanvas, TuiSystems};
use crate::renderers::RenderContent;
use crate::theme::Theme;
use crate::view::{TranscriptItem, TuiView};

/// Columns taken by the `"› "` prefix before the prompt text.
const PREFIX_WIDTH: u16 = 2;

/// Draws the user's most recent off-screen prompt over the top row of each
/// transcript pane. The terminal view works without it;
/// [`TuiPlugins`](crate::TuiPlugins) adds it with the view. Without the
/// [`TuiViewPlugin`](crate::TuiViewPlugin), added before it or after, it
/// adds nothing.
#[derive(Default)]
pub struct StickyPromptPlugin;

impl Plugin for StickyPromptPlugin {
    fn build(&self, _app: &mut App) {}

    // In `finish`, after every plugin's `build`, so the order they were
    // added in does not matter.
    fn finish(&self, app: &mut App) {
        if !app.is_plugin_added::<crate::TuiViewPlugin>() {
            return;
        }
        app.add_systems(
            PostUpdate,
            draw_sticky_prompts
                .in_set(TuiSystems::Draw)
                .after(DrawPanes)
                .run_if(resource_exists::<TuiView>),
        );
    }
}

/// Overlays each transcript pane's top row with the most recent user
/// message scrolled completely above it.
fn draw_sticky_prompts(
    mut panes: Query<(&TranscriptPane, &PaneState, &mut PanelCanvas)>,
    conversations: Query<&AgentConversation>,
    shown: Res<ShownAgent>,
    theme: Res<Theme>,
) {
    for (pane, state, mut canvas) in &mut panes {
        let area = state.area;
        // A one-row pane keeps its only row for transcript text.
        if area.height < 2 || area.width <= PREFIX_WIDTH {
            continue;
        }
        let conversation = match &pane.source {
            TranscriptSource::Value(conversation) => Some(conversation),
            TranscriptSource::Agent(agent) => conversations.get(*agent).ok().map(|c| &**c),
            TranscriptSource::Shown => shown
                .0
                .and_then(|agent| conversations.get(agent).ok())
                .map(|c| &**c),
        };
        let Some((conversation, row)) = conversation.zip(area.rows().next()) else {
            continue;
        };
        let Some(prompt) = sticky_prompt(conversation, state) else {
            continue;
        };
        let text = shorten(&prompt, usize::from(row.width.saturating_sub(PREFIX_WIDTH)));
        let background = if theme.plain {
            Style::new().reversed()
        } else {
            Style::new().bg(theme.user)
        };
        let buffer = canvas.buffer_mut();
        Clear.render(row, buffer);
        buffer.set_style(row, background);
        Line::from(vec![Span::from("› ").dim(), Span::from(text).bold()]).render(row, buffer);
    }
}

/// The user prompt to pin at the top of `state`: the last user message at
/// or above the pane's top row, only when none of its rows remain on
/// screen.
fn sticky_prompt(conversation: &Conversation, state: &PaneState) -> Option<String> {
    let top = state.on_screen.start;
    if state.on_screen.is_empty() || top == 0 {
        return None;
    }
    state
        .transcript
        .marks_in(&state.parts)
        .take_while(|(_, rows)| rows.start <= top)
        .filter_map(|(item, rows)| {
            let TranscriptItem::Message(id) = item else {
                return None;
            };
            if rows.is_empty() {
                return None;
            }
            let entry = conversation.entries().nth(conversation.index_of(*id)?)?;
            Some((prompt_text(entry)?, rows))
        })
        .last()
        .and_then(|(prompt, rows)| (rows.end <= top).then_some(prompt))
}

/// `entry` collapsed to one line when it is a user-authored prompt with no
/// tool results: its user-typed text with line breaks as spaces, or the
/// first attachment label when it has no typed text.
fn prompt_text(entry: EntryRef<'_>) -> Option<String> {
    if !entry.is_users_own() {
        return None;
    }
    let Message::User { content } = entry.message else {
        return None;
    };
    let mut lines = Vec::new();
    let mut attachment = None;
    for item in content {
        match item {
            UserContent::ToolResult(_) => return None,
            UserContent::Text(text) => {
                if let Some((label, _)) = attached_file(&text.text) {
                    attachment.get_or_insert_with(|| format!("[{label}]"));
                    continue;
                }
                if unattached(&text.text).is_some() {
                    continue;
                }
                lines.extend(
                    text.text
                        .lines()
                        .map(str::trim)
                        .filter(|line| !line.is_empty())
                        .map(|line| line.replace('\t', " ")),
                );
            }
            UserContent::Image(_)
            | UserContent::Document(_)
            | UserContent::Audio(_)
            | UserContent::Video(_) => {
                if attachment.is_none()
                    && let Some(media) = RenderContent::of_user(item)
                {
                    attachment = Some(format!("[{}]", media.kind().name()));
                }
            }
        }
    }
    (!lines.is_empty()).then(|| lines.join(" ")).or(attachment)
}

#[cfg(test)]
mod tests;
