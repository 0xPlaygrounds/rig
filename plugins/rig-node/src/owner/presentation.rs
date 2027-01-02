//! The owner's display choices and a plain-text export through its plugin render systems.
use super::*;
use rig_tui::{TranscriptLayout, TranscriptView, hints::KeyHintsPlugin, status::StatusLinePlugin};
use serde_json::json;

#[derive(Resource)]
struct Display {
    hints: bool,
    status: bool,
    animate: bool,
}

#[derive(Default, Deserialize)]
struct Animation {
    animate: Option<bool>,
}

pub(super) fn install(app: &mut App) {
    let animate = app
        .world()
        .get_resource::<Settings>()
        .and_then(|file| file.get::<Animation>("activity").ok())
        .and_then(|a| a.animate)
        .unwrap_or(true);
    app.insert_resource(Display {
        hints: app.is_plugin_added::<KeyHintsPlugin>(),
        status: app.is_plugin_added::<StatusLinePlugin>(),
        animate,
    });
}

pub(super) fn read(world: &mut World, agent: Entity, width: Option<u16>) -> Reply {
    let Some(width) = width else {
        let display = world.resource::<Display>();
        return Reply::Command(
            json!({"ok":{"status":display.status, "hints":display.hints, "animate":display.animate}}),
        );
    };
    let Some(drawn) = TranscriptLayout::lay_out(
        world,
        &TranscriptView::default(),
        agent,
        width.clamp(20, 240),
    ) else {
        return Reply::Rejected(Reject::Missing);
    };
    let mut left: usize = 64 * 1024;
    let mut lines = Vec::new();
    for row in drawn.rows().iter().rev() {
        let Some(room) = left.checked_sub(row.text.len() + 1) else {
            break;
        };
        left = room;
        lines.push(&row.text);
    }
    lines.reverse();
    Reply::Command(json!({"ok":{"omitted":drawn.rows().len()-lines.len(),"lines":lines}}))
}
