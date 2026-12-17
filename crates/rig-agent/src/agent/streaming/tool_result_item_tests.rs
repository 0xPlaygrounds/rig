//! A streamed run reports each tool's accepted output the moment its outcome
//! hooks accept it, one item per element of a returned top-level JSON array,
//! without waiting for the rest of the batch.

use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt;
use rig_core::effect::Answered;
use rig_core::message::{CallId, ToolResultContent};
use serde_json::json;
use tokio::sync::Notify;

use super::MultiTurnStreamItem;
use crate::agent::{AgentBuilder, DispatchAction, OutcomeAction};
use crate::test_utils::harness::{FnHook, drain_stream, test_tool};
use crate::test_utils::{MockAddTool, MockOperationArgs, MockRuntime, MockScript, MockStreamEvent};
use crate::tool::{ToolOutput, ToolResult};
use rig_core::Model;

/// One reported item: call id, tool name, its content, index and count.
fn seen(
    item: &MultiTurnStreamItem,
) -> Option<(String, String, Vec<ToolResultContent>, usize, usize)> {
    match item {
        MultiTurnStreamItem::ToolResultItem {
            tool_result,
            index,
            count,
        } => Some((
            tool_result.call.to_string(),
            tool_result.name.to_string(),
            tool_result.content.clone(),
            *index,
            *count,
        )),
        _ => None,
    }
}

fn id(wire: &str) -> String {
    CallId::from_wire(wire).to_string()
}

fn json_block(value: serde_json::Value) -> Vec<ToolResultContent> {
    vec![ToolResultContent::Json { value }]
}

/// A tool named `NAME` that returns `output()` once `gate`, if any, is
/// notified.
macro_rules! fixed_tool {
    ($ty:ident, $name:literal, $out:ty, $value:expr) => {
        test_tool!(
            #[derive(Clone, Default)]
            struct $ty { gate: Option<Arc<Notify>> },
            name: $name,
            args: MockOperationArgs,
            output: $out,
            params: MockAddTool.parameters(),
            call: |this, _ctx, _args| {
                if let Some(gate) = &this.gate { gate.notified().await; }
                Ok($value)
            }
        );
    };
}

fixed_tool!(WaitTool, "wait", i32, 7);
fixed_tool!(ListTool, "list", Vec<&'static str>, vec!["a", "b"]);
fixed_tool!(EmptyTool, "empty", Vec<i32>, Vec::new());
fixed_tool!(TextTool, "text", String, "[1, 2]".to_string());
fixed_tool!(ObjectTool, "object", serde_json::Value, json!({"value": 3}));

/// A model whose first turn calls `names` in order, as `call_1`, `call_2`...
fn calls_model(names: &[&str]) -> Model<MockScript, MockRuntime> {
    let mut first: Vec<MockStreamEvent> = names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            MockStreamEvent::tool_call(
                format!("part_{}", i + 1),
                *name,
                json!({"x": i + 1, "y": 2}),
            )
            .with_call_id(format!("call_{}", i + 1))
        })
        .collect();
    first.push(MockStreamEvent::final_response_with_total_tokens(4));
    Model::from_stream_turns([
        first,
        vec![
            MockStreamEvent::text("done"),
            MockStreamEvent::final_response_with_total_tokens(6),
        ],
    ])
}

/// Under `tool_concurrency(2)`, `wait` returns only after the consumer saw
/// the last output item of `list`, the call beside it. An item reported
/// after the batch settles would never arrive, so the run would hang.
#[tokio::test]
async fn a_finished_tools_output_reaches_the_consumer_while_its_sibling_still_runs() {
    let gate = Arc::new(Notify::new());
    let agent = AgentBuilder::new(calls_model(&["wait", "list"]))
        .tool(WaitTool {
            gate: Some(gate.clone()),
        })
        .tool(ListTool::default())
        .build();
    let mut stream = agent
        .prompt("use tools")
        .max_turns(3)
        .tool_concurrency(2)
        .stream();

    let mut items = Vec::new();
    let drained = tokio::time::timeout(Duration::from_secs(5), async {
        while let Some(item) = stream.next().await {
            let item = item.expect("the run succeeds");
            if seen(&item).is_some_and(|(_, name, _, index, _)| name == "list" && index == 1) {
                gate.notify_one();
            }
            items.push(item);
        }
    })
    .await;
    assert!(
        drained.is_ok(),
        "the output of `list` must reach the consumer while `wait` still runs"
    );

    let (one, two) = (id("call_1"), id("call_2"));
    let reported: Vec<_> = items.iter().filter_map(seen).collect();
    assert_eq!(
        reported,
        [
            (two.clone(), "list".into(), json_block(json!("a")), 0, 2),
            (two.clone(), "list".into(), json_block(json!("b")), 1, 2),
            (one.clone(), "wait".into(), json_block(json!(7)), 0, 1),
        ]
    );

    // Live items come in completion order, before the batch's commits and
    // results, which keep call order.
    let order: Vec<String> = items
        .iter()
        .filter_map(|item| match item {
            MultiTurnStreamItem::ToolResultItem { tool_result, .. } => {
                Some(format!("item:{}", tool_result.call))
            }
            MultiTurnStreamItem::ToolResult { tool_result } => {
                Some(format!("result:{}", tool_result.call))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        order,
        [
            format!("item:{two}"),
            format!("item:{two}"),
            format!("item:{one}"),
            format!("result:{one}"),
            format!("result:{two}"),
        ]
    );
}

/// Only a returned top-level JSON array is split. An object or scalar is one
/// item, an empty array is none, and text is never reparsed as JSON, even
/// when it reads as an array.
#[tokio::test]
async fn only_a_returned_json_array_is_split_into_items() {
    let agent = AgentBuilder::new(calls_model(&["object", "empty", "text"]))
        .tool(ObjectTool::default())
        .tool(EmptyTool::default())
        .tool(TextTool::default())
        .build();
    let cap = drain_stream(agent.prompt("use tools").max_turns(3).stream()).await;
    assert!(cap.error.is_none());
    let reported: Vec<_> = cap.items.iter().filter_map(seen).collect();
    assert_eq!(
        reported,
        [
            (
                id("call_1"),
                "object".into(),
                json_block(json!({"value": 3})),
                0,
                1
            ),
            (
                id("call_3"),
                "text".into(),
                vec![ToolResultContent::text("[1, 2]")],
                0,
                1
            ),
        ]
    );
}

#[tokio::test]
async fn items_carry_the_output_the_hooks_accepted() {
    let agent = AgentBuilder::new(calls_model(&["list", "object"]))
        .tool(ListTool::default())
        .tool(ObjectTool::default())
        .build();
    let cap = drain_stream(
        agent
            .prompt("use tools")
            .max_turns(3)
            .add_hook(FnHook::on_dispatch(|_, ev| {
                if ev.tool_name() == Some("object") {
                    DispatchAction::skip("blocked by policy")
                } else {
                    DispatchAction::proceed()
                }
            }))
            .add_hook(FnHook::on_outcome(|_, ev| {
                if ev
                    .tool_result()
                    .is_some_and(|r| r.output().as_json() == Some(&json!(["a", "b"])))
                {
                    OutcomeAction::replace(Ok(Answered::ToolResult {
                        result: ToolResult::success(ToolOutput::json(json!(["z"]))),
                    }))
                } else {
                    OutcomeAction::proceed()
                }
            }))
            .stream(),
    )
    .await;
    assert!(cap.error.is_none());
    assert_eq!(cap.tool_result_items.len(), 2);
    assert_eq!(cap.tool_result_items[0].0.content, json_block(json!("z")));
    assert_eq!(cap.tool_results[0].content, json_block(json!(["z"])));
    let skipped = &cap.tool_result_items[1].0;
    assert!(skipped.is_error);
    assert_eq!(
        skipped.content,
        vec![ToolResultContent::text("blocked by policy")]
    );
    assert_eq!(&cap.tool_results[1], skipped);
}

#[tokio::test]
async fn an_item_reported_before_a_sibling_ends_the_run_stays_reported() {
    let agent = AgentBuilder::new(calls_model(&["list", "object"]))
        .tool(ListTool::default())
        .tool(ObjectTool::default())
        .build();
    let cap = drain_stream(
        agent
            .prompt("use tools")
            .max_turns(3)
            .add_hook(FnHook::on_dispatch(|_, ev| {
                if ev.tool_name() == Some("object") {
                    DispatchAction::stop("stop the run")
                } else {
                    DispatchAction::proceed()
                }
            }))
            .stream(),
    )
    .await;
    assert!(cap.error.is_some(), "the hook ends the run");
    assert_eq!(
        (cap.tool_result_items.len(), cap.tool_results.len()),
        (2, 0)
    );
}

#[tokio::test]
async fn a_call_running_when_a_sibling_ends_the_run_still_reports_its_output() {
    let gate = Arc::new(Notify::new());
    let release = gate.clone();
    let agent = AgentBuilder::new(calls_model(&["wait", "object"]))
        .tool(WaitTool { gate: Some(gate) })
        .tool(ObjectTool::default())
        .build();
    let cap = tokio::time::timeout(
        Duration::from_secs(5),
        drain_stream(
            agent
                .prompt("use tools")
                .max_turns(3)
                .tool_concurrency(2)
                .add_hook(FnHook::on_dispatch(move |_, ev| {
                    if ev.tool_name() == Some("object") {
                        release.notify_one();
                        DispatchAction::stop("stop the run")
                    } else {
                        DispatchAction::proceed()
                    }
                }))
                .stream(),
        ),
    )
    .await
    .expect("the stop must release `wait`");
    assert!(cap.error.is_some(), "the hook ends the run");
    assert_eq!(cap.tool_results.len(), 0);
    assert_eq!(
        cap.items.iter().filter_map(seen).collect::<Vec<_>>(),
        [(id("call_1"), "wait".to_string(), json_block(json!(7)), 0, 1)]
    );
}
