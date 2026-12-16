use super::*;
use rig_core::message::{ToolCall, ToolFunction, ToolName};
use rig_tui::CallState;
use serde_json::json;

#[test]
fn command_keeps_argument_boundaries_and_progress() {
    let Ok(name) = ToolName::new(crate::CARGO) else {
        return;
    };
    let args = json!({"project":"home","args":["run","--bin","label","--","a b","","x\ny"],"cwd":"some dir"});
    let call = ToolCall::from_wire("c1", ToolFunction::new(name, args));
    let view = ToolRender::new(
        call,
        None,
        CallState::Running(Some("Building label".to_owned())),
    );
    let text = lines(&view)
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        text.contains(r#"cargo run --bin label -- "a b" "" "x\ny""#),
        "{text}"
    );
    assert!(
        text.contains(r#"home · cwd "some dir""#) && text.contains("Building label"),
        "{text}"
    );
}
