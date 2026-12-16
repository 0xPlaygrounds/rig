use super::*;
use rig_core::message::{AssistantContent, CallId, ToolName, ToolResultContent, UserContent};
use serde_json::json;

fn executed(slots: usize, at: usize, id: &str) -> Executions {
    with_input(slots, at, id, json!({"patched": true}))
}

fn with_input(slots: usize, at: usize, id: &str, input: serde_json::Value) -> Executions {
    let proposal = AssistantContent::tool_call(
        id,
        ToolName::new("add").expect("tool name"),
        json!({"original": true}),
    )
    .with_native(json!({"original": true}));
    let call = proposal.as_tool_call().expect("tool proposal").clone();
    let args = ExecutionArgs::new(input.to_string(), &call.function.arguments_json());
    Executions {
        slots,
        ran: vec![(at, Arc::new(call), args)],
    }
}

fn result(id: &str) -> UserContent {
    UserContent::tool_result(
        CallId::from_wire(id),
        ToolName::new("add").expect("tool name"),
        vec![ToolResultContent::text("3")],
    )
}

fn results(ids: &[&str]) -> Vec<std::sync::Arc<Message>> {
    vec![std::sync::Arc::new(Message::User {
        content: ids.iter().map(|id| result(id)).collect(),
    })]
}

fn kinds(items: impl Iterator<Item = ProjectedItem>) -> Vec<String> {
    items
        .map(|item| match item.0 {
            MultiTurnStreamItem::ToolExecutionCommitted { tool_call } => {
                assert_eq!(
                    tool_call.function.arguments_value(),
                    json!({"patched": true})
                );
                assert!(
                    tool_call.native.is_none(),
                    "the original arguments are still attached"
                );
                format!("ran:{}", tool_call.id)
            }
            MultiTurnStreamItem::ToolResult { tool_result } => {
                format!("result:{}", tool_result.call)
            }
            MultiTurnStreamItem::ToolCall { tool_call } => format!("call:{}", tool_call.id),
            other => panic!("unexpected item {other:?}"),
        })
        .collect()
}

#[test]
fn an_execution_commit_precedes_the_result_of_the_slot_whose_body_ran() {
    let committed = results(&["a", "b"]);
    let items = committed_stream_items(&committed, executed(2, 1, "b")).expect("answered");
    assert_eq!(kinds(items), ["result:a", "ran:b", "result:b"]);
}

#[test]
fn a_repeated_id_tags_the_result_of_the_call_that_ran_not_its_skipped_twin() {
    // One batch answers provider id `x` twice: the first `x` was skipped
    // (hook or malformed arguments), the second ran. Only the second result
    // carries the execution commit.
    let committed = results(&["x", "x"]);
    let items = committed_stream_items(&committed, executed(2, 1, "x")).expect("answered");
    assert_eq!(kinds(items), ["result:x", "ran:x", "result:x"]);
}

#[test]
fn an_unmodified_execution_keeps_the_provider_item() {
    let committed = results(&["x"]);
    let batch = with_input(1, 0, "x", json!({"original": true}));
    let mut items = committed_stream_items(&committed, batch).expect("answered");
    let Some(ProjectedItem(MultiTurnStreamItem::ToolExecutionCommitted { tool_call })) =
        items.next()
    else {
        panic!("missing execution");
    };
    assert_eq!(
        AssistantContent::ToolCall(tool_call).native_item(),
        Some(&json!({"original": true}))
    );
}

#[test]
fn a_projection_outside_a_tool_batch_tags_nothing() {
    let committed = results(&["a"]);
    let items = committed_stream_items(&committed, Executions::default()).expect("projected");
    assert_eq!(kinds(items), ["result:a"]);
}

#[test]
fn a_batch_that_does_not_line_up_with_the_committed_results_is_refused() {
    assert!(committed_stream_items(&results(&["a"]), executed(0, 0, "a")).is_err());
    assert!(
        committed_stream_items(&results(&["a", "b"]), executed(2, 0, "c")).is_err(),
        "a ran call must not tag some other call's result"
    );
    assert!(
        committed_stream_items(&results(&["a"]), executed(2, 1, "b")).is_err(),
        "a slot with no committed result is refused"
    );
    assert!(
        committed_stream_items(
            &results(&["a", "b"]),
            Executions {
                slots: 1,
                ran: vec![]
            }
        )
        .is_err(),
        "a committed result with no slot is refused"
    );
}
