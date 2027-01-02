//! Read the same plugin items the terminal sees, before fitting them to a window.
use super::*;
use rig_tui::{AppStatus, StatusItems, status::StatusSettings};
use serde_json::{Value, json};

pub(super) fn read(world: &World, agent: Entity, question: Option<u64>) -> Value {
    let app = world.get_resource::<AppStatus>().map(|status| &status.0);
    let own = world.get::<StatusItems>(agent);
    let turn = world
        .get::<ActiveTurn>(agent)
        .and_then(|active| world.get::<StatusItems>(active.turn()));
    let hide = world
        .get_resource::<StatusSettings>()
        .map_or(&[][..], |settings| &settings.hide);
    let mut parts = Vec::new();
    let mut left = 16 * 1024;
    for item in [app, own, turn]
        .into_iter()
        .flatten()
        .flat_map(StatusItems::iter)
    {
        if hide.iter().any(|name| name == item.name) || item.text.is_empty() {
            continue;
        }
        let size = item.name.len() + item.text.len();
        if size > 1024 || size > left || parts.len() >= 64 {
            continue;
        }
        left -= size;
        parts.push(json!({"name": item.name, "text": item.text, "order": item.order, "keep":item.keep, "side":item.side}));
    }
    let directory = world
        .get::<WorkDir>(agent)
        .map(|dir| &dir.0)
        .or_else(|| world.get_resource::<ProjectRoot>().map(|dir| &dir.0));
    json!({
        "parts": parts,
        "hide": hide,
        "directory": directory.map(|path| path.display().to_string()),
        "version": rig_harness::harness_protocol::long_version(),
        "question": question,
    })
}
