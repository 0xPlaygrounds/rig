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
use rig_core::conversation::{attached_file, unattached};
use rig_core::message::UserContent;
use rig_tools::shorten;

use crate::pane::{DrawPanes, PaneState, TranscriptPane};
use crate::panel::{PanelCanvas, TuiSystems};
use crate::theme::Theme;
use crate::view::TuiView;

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
    mut panes: Query<(&PaneState, &mut PanelCanvas), With<TranscriptPane>>,
    theme: Res<Theme>,
) {
    for (state, mut canvas) in &mut panes {
        let area = state.area;
        // A one-row pane keeps its only row for transcript text.
        if area.height < 2 || area.width <= PREFIX_WIDTH {
            continue;
        }
        let Some(prompt) = state.prompt.as_deref().and_then(prompt_text) else {
            continue;
        };
        let row = ratatui::layout::Rect { height: 1, ..area };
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

/// `message` collapsed to one line: its user-typed text with line breaks as
/// spaces, or the first attachment label when it has no typed text.
fn prompt_text(message: &Message) -> Option<String> {
    let Message::User { content } = message else {
        return None;
    };
    let mut lines = Vec::new();
    let mut attachment = None;
    for item in content {
        let label = match item {
            UserContent::Text(text) => {
                if let Some((label, _)) = attached_file(&text.text) {
                    label
                } else {
                    if unattached(&text.text).is_none() {
                        lines.extend(
                            text.text
                                .lines()
                                .map(str::trim)
                                .filter(|line| !line.is_empty()),
                        );
                    }
                    continue;
                }
            }
            UserContent::Image(_) => "image",
            UserContent::Document(_) => "document",
            UserContent::Audio(_) => "audio",
            UserContent::Video(_) => "video",
            UserContent::ToolResult(_) => continue,
        };
        attachment.get_or_insert(label);
    }
    if lines.is_empty() {
        attachment.map(|label| format!("[{label}]"))
    } else {
        Some(lines.join(" ").replace('\t', " "))
    }
}

#[cfg(test)]
mod tests;
