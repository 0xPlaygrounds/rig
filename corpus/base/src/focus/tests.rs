use super::*;
use rig_core::message::{CallId, ToolName};

fn exchange(history: &mut History, text: &str) -> Option<u64> {
    let name = ToolName::new("lookup").ok()?;
    let call = AssistantContent::tool_call("reused", name.clone(), json!({}));
    let id = history.push(Msg::Assistant(AssistantMessage::new(vec![call])));
    history.push(Msg::tool_result(CallId::from_wire("reused"), name, text));
    Some(id.get())
}

#[test]
fn focus_is_a_reversible_request_edit_even_with_reused_wire_ids() {
    let mut history = History::new();
    let goal = history.push(Msg::user("goal"));
    let first = exchange(&mut history, "first").unwrap_or(u64::MAX);
    let second = exchange(&mut history, "second").unwrap_or(u64::MAX);
    let correction = history.push(Msg::user("correction"));
    let mut request = history.request_view();
    assert!(apply(&mut request, &[second], true));
    assert_eq!(request.messages().len(), 4);
    assert_eq!(request.id(0), Some(goal));
    assert_eq!(request.id(1).map(MessageId::get), Some(first));
    assert_eq!(request.id(3), Some(correction));
    assert!(pairing::validate(request.messages()).is_ok());
    let mut restored = history.request_view();
    assert!(apply(&mut restored, &[], true));
    assert_eq!(restored.messages().len(), 6);
    assert_eq!(restored.id(3).map(MessageId::get), Some(second));
}

#[test]
fn invalid_selection_cannot_apply_even_a_valid_subset() {
    let mut history = History::new();
    let user = history.push(Msg::user("keep"));
    let key = exchange(&mut history, "old").unwrap_or(u64::MAX);
    assert_ne!(key, u64::MAX);
    for invalid in [key, user.get(), u64::MAX] {
        let mut request = history.request_view();
        assert!(!apply(&mut request, &[key, invalid], true));
        assert_eq!(request.messages(), history.messages());
        assert!(request.unsaved().is_empty());
    }
}

rig_defaults_test_support::stages_ordered_test!(FocusPlugin);
