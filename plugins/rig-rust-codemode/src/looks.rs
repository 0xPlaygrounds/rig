//! Cargo invocations in the terminal transcript.
use bevy_app::App;
use bevy_ecs::prelude::*;
use rig_tui::{LookLine, RenderBatch, RenderSystems, ToolRender, TranscriptRender};

pub(super) fn add(app: &mut App) {
    app.add_systems(TranscriptRender, draw.in_set(RenderSystems::Render));
}

fn literal(arg: &str) -> String {
    if !arg.is_empty()
        && arg
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_-./=:+".contains(&b))
    {
        arg.to_owned()
    } else {
        format!("{arg:?}")
    }
}

fn draw(mut batch: ResMut<RenderBatch>) {
    for (call, output) in batch.tools_mut(super::CARGO) {
        output.lines = lines(call);
    }
}

fn lines(call: &ToolRender) -> Vec<LookLine> {
    let fields = &call.call.function.arguments;
    let Some(args) = fields.get("args").and_then(|v| v.as_array()) else {
        return call.default_lines();
    };
    let Some(parts) = args
        .iter()
        .map(|v| v.as_str().map(literal))
        .collect::<Option<Vec<_>>>()
    else {
        return call.default_lines();
    };
    let project = call.argument("project").unwrap_or("current");
    let home = project == "home";
    let cwd = if home && !matches!(parts.first().map(String::as_str), Some("run" | "r")) {
        "$RIG_HOME/rust".to_owned()
    } else {
        literal(call.argument("cwd").unwrap_or("."))
    };
    let mut detail = format!("{} · cwd {cwd}", literal(project));
    if let Some(input) = call.argument("stdin") {
        detail.push_str(&format!(" · stdin {} B", input.len()));
    }
    if let Some(timeout) = fields.get("timeout_secs").and_then(|v| v.as_u64()) {
        detail.push_str(&format!(" · {timeout}s limit"));
    }
    let mut rows = vec![
        call.header(format!("cargo {}", parts.join(" ")), detail)
            .into(),
    ];
    let path = args
        .iter()
        .filter_map(|arg| arg.as_str())
        .skip_while(|arg| *arg != "--")
        .skip(1)
        .find(|arg| !arg.starts_with('-') && std::path::Path::new(arg).extension().is_some());
    rows.extend(call.command_lines(path));
    rows
}

#[cfg(test)]
mod tests;
