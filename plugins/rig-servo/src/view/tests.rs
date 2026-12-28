use rig_harness::rig_core::completion::message::{CallId, ToolFunction, ToolName};
use rig_harness::rig_core::conversation::Conversation as Log;

use super::*;

fn said(messages: &[Message]) -> Vec<(usize, usize)> {
    let told = messages.iter().filter_map(|message| match message {
        Message::Items { at, items, .. } => Some((*at, items.len())),
        _ => None,
    });
    told.collect()
}

#[test]
fn only_what_changed_is_told() {
    let text = |text: &str| Item::Text { text: text.into() };
    let mut told = Told::default();
    let mut out = Vec::new();
    let mut tell = |items: Vec<Item>| {
        out.clear();
        tell_items(&mut told, "a".to_owned(), items, &mut out);
        said(&out)
    };
    assert_eq!(tell(vec![text("a"), text("b")]), [(0, 2)]);
    assert!(tell(vec![text("a"), text("b")]).is_empty());
    assert_eq!(tell(vec![text("a"), text("b"), text("c")]), [(2, 1)]);
    assert_eq!(tell(vec![text("a"), text("x"), text("c")]), [(1, 2)]);
    assert_eq!(tell(vec![text("a")]), [(1, 0)]);
}

#[test]
fn a_tool_call_holds_its_result() {
    let mut log = Log::new();
    let mut open = Vec::new();
    if let Ok(name) = ToolName::new("read") {
        let function = ToolFunction::new(name.clone(), serde_json::json!({"path": "a"}));
        let call = ToolCall::from_wire("1", function);
        let id: CallId = call.id.clone();
        log.push(Said::user("look"));
        log.push(Said::Assistant(AssistantMessage::new(vec![
            AssistantContent::ToolCall(call),
        ])));
        open = items(&log);
        log.push(Said::User {
            content: vec![UserContent::ToolResult(message::ToolResult {
                call: id,
                name,
                content: vec![ToolResultContent::text("é".repeat(OUTPUT))],
                is_error: true,
            })],
        });
    }
    let waiting = matches!(open.last(), Some(Item::Tool { output: None, .. }));
    assert!(waiting, "{open:?}");
    let done = items(&log);
    assert_eq!(done.len(), 2);
    let Some(Item::Tool {
        output: Some(output),
        failed: true,
        ..
    }) = done.last()
    else {
        assert!(done.is_empty(), "no result: {done:?}");
        return;
    };
    assert!(output.len() < OUTPUT + 40 && output.ends_with("20000 more bytes"));
}
