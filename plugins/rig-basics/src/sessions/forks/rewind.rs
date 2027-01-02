//! Enter on a message selected with Alt+Up in the transcript branches at
//! that turn boundary, or before a user message and recalls its text.

use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use rig_ecs::agent::Notice;
use rig_tui::crossterm::event::KeyCode;
use rig_tui::{
    AppKeyBindingsExt, KeyBinding, KeyPress, KeyPressed, KeyScope, MainPane, TranscriptItem,
    TranscriptView,
};

use super::rewind_at;

pub(super) fn add(app: &mut App) {
    let enter = KeyBinding::new(KeyPress::key(KeyCode::Enter), "Rewind to this message")
        .in_scope(KeyScope::Transcript);
    app.add_key_binding(enter, rewind);
}

/// Branches from the selected transcript message using the tree cut rules.
fn rewind(
    pressed: On<KeyPressed>,
    mut view: Single<&mut TranscriptView, With<MainPane>>,
    mut notices: MessageWriter<Notice>,
    mut commands: Commands,
) {
    let Some(agent) = pressed.agent else {
        return;
    };
    let selected = match &view.selected {
        Some(TranscriptItem::Message(id)) => Some(*id),
        _ => None,
    };
    let Some(id) = selected else {
        notices.write(Notice::info(
            agent,
            "Select a message with Alt+Up, then press Enter to branch.",
        ));
        return;
    };
    view.selected = None;
    commands.queue(move |world: &mut World| rewind_at(world, agent, id, None));
}
