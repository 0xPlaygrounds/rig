//! A streamed run reports each tool call it dispatches the moment it starts,
//! before the call's hooks and body run, with the id its other items carry.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use futures::StreamExt;
use rig_core::message::{CallId, ToolCall};
use tokio::sync::Notify;

use super::MultiTurnStreamItem;
use crate::agent::{AgentBuilder, DispatchAction, InvalidToolCallAction};
use crate::test_utils::harness::{FnHook, drain_stream, test_tool};
use crate::test_utils::{MockAddTool, MockOperationArgs, MockRuntime, MockScript, MockStreamEvent};
use rig_core::Model;

/// The call a start item reports.
fn started(item: &MultiTurnStreamItem) -> Option<&ToolCall> {
    match item {
        MultiTurnStreamItem::ToolExecutionStarted { tool_call } => Some(tool_call),
        _ => None,
    }
}

// A tool named `wait` that returns only once `gate` is notified.
test_tool!(
    #[derive(Clone)]
    struct WaitTool { gate: Arc<Notify> },
    name: "wait",
    desc: "Wait for a signal",
    args: MockOperationArgs,
    output: i32,
    params: MockAddTool.parameters(),
    call: |this, _ctx, _args| { this.gate.notified().await; Ok(0) }
);

test_tool!(
    #[derive(Clone)]
    struct ObservedAdd {
        starts_taken: Arc<AtomicUsize>,
        runs: Arc<AtomicUsize>,
        late: Arc<AtomicBool>,
    },
    name: "add",
    desc: MockAddTool.description(),
    args: MockOperationArgs,
    output: i32,
    params: MockAddTool.parameters(),
    call: |this, _ctx, _args| {
        let earlier_runs = this.runs.fetch_add(1, Ordering::SeqCst);
        if this.starts_taken.load(Ordering::SeqCst) <= earlier_runs {
            this.late.store(true, Ordering::SeqCst);
        }
        Ok(0)
    }
);

fn two_call_model(first: &str, second: &str) -> Model<MockScript, MockRuntime> {
    Model::from_stream_turns([
        vec![
            MockStreamEvent::tool_call("part_1", first, serde_json::json!({"x": 1, "y": 2}))
                .with_call_id("call_1"),
            MockStreamEvent::tool_call("part_2", second, serde_json::json!({"x": 3, "y": 4}))
                .with_call_id("call_2"),
            MockStreamEvent::final_response_with_total_tokens(4),
        ],
        vec![
            MockStreamEvent::text("done"),
            MockStreamEvent::final_response_with_total_tokens(6),
        ],
    ])
}

/// Under `tool_concurrency(2)`, `wait` returns only after the consumer saw
/// the start of `add`, the call beside it. A start reported after the batch
/// settles would never arrive, so the run would hang.
#[tokio::test]
async fn a_call_start_reaches_the_consumer_while_its_sibling_still_runs() {
    let gate = Arc::new(Notify::new());
    let agent = AgentBuilder::new(two_call_model("wait", "add"))
        .tool(WaitTool { gate: gate.clone() })
        .tool(MockAddTool)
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
            if started(&item).is_some_and(|call| call.function.name.as_str() == "add") {
                gate.notify_one();
            }
            items.push(item);
        }
    })
    .await;
    assert!(
        drained.is_ok(),
        "the start of `add` must reach the consumer while `wait` still runs"
    );

    // One start per call, each after the model's call items and before
    // any commit or result, carrying the id they carry.
    let order: Vec<String> = items
        .iter()
        .filter_map(|item| match item {
            MultiTurnStreamItem::ToolCall { tool_call } => Some(format!("call:{}", tool_call.id)),
            MultiTurnStreamItem::ToolExecutionStarted { tool_call } => {
                Some(format!("start:{}", tool_call.id))
            }
            MultiTurnStreamItem::ToolExecutionCommitted { tool_call } => {
                Some(format!("ran:{}", tool_call.id))
            }
            MultiTurnStreamItem::ToolResult { tool_result } => {
                Some(format!("result:{}", tool_result.call))
            }
            _ => None,
        })
        .collect();
    let id = |wire: &str| CallId::from_wire(wire).to_string();
    let (one, two) = (id("call_1"), id("call_2"));
    assert_eq!(
        order,
        [
            format!("call:{one}"),
            format!("call:{two}"),
            format!("start:{one}"),
            format!("start:{two}"),
            format!("ran:{one}"),
            format!("result:{one}"),
            format!("ran:{two}"),
            format!("result:{two}"),
        ]
    );
}

/// At the default sequential concurrency, each call's start is taken by the
/// consumer before that call's body runs.
#[tokio::test]
async fn a_sequential_call_start_arrives_before_its_body_runs() {
    let tool = ObservedAdd {
        starts_taken: Arc::new(AtomicUsize::new(0)),
        runs: Arc::new(AtomicUsize::new(0)),
        late: Arc::new(AtomicBool::new(false)),
    };
    let agent = AgentBuilder::new(two_call_model("add", "add"))
        .tool(tool.clone())
        .build();
    let mut stream = agent.prompt("use tools").max_turns(3).stream();

    while let Some(item) = stream.next().await {
        if started(&item.expect("the run succeeds")).is_some() {
            tool.starts_taken.fetch_add(1, Ordering::SeqCst);
        }
    }
    assert_eq!(tool.starts_taken.load(Ordering::SeqCst), 2);
    assert_eq!(tool.runs.load(Ordering::SeqCst), 2);
    assert!(
        !tool.late.load(Ordering::SeqCst),
        "a body ran before the consumer took its start"
    );
}

#[tokio::test]
async fn a_call_dropped_by_a_sibling_ending_the_run_reports_no_start() {
    let agent = AgentBuilder::new(two_call_model("add", "add"))
        .tool(MockAddTool)
        .build();
    let cap = drain_stream(
        agent
            .prompt("use tools")
            .max_turns(3)
            .add_hook(FnHook::on_dispatch(|_, ev| {
                if ev.tool_args().is_some_and(|a| a.contains("\"x\":1")) {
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
        cap.tool_starts
            .iter()
            .map(|c| c.id.to_string())
            .collect::<Vec<_>>(),
        [CallId::from_wire("call_1").to_string()]
    );
    assert_eq!(cap.tool_commits.len() + cap.tool_results.len(), 0);
}

#[tokio::test]
async fn a_hook_skipped_call_reports_a_start_but_no_commit() {
    let model = Model::from_stream_turns([
        vec![
            MockStreamEvent::tool_call("part_1", "add", serde_json::json!({"x": 1, "y": 2}))
                .with_call_id("call_1"),
            MockStreamEvent::final_response_with_total_tokens(4),
        ],
        vec![
            MockStreamEvent::text("done"),
            MockStreamEvent::final_response_with_total_tokens(6),
        ],
    ]);
    let cap = drain_stream(
        AgentBuilder::new(model)
            .tool(MockAddTool)
            .build()
            .prompt("use tools")
            .max_turns(3)
            .add_hook(FnHook::on_dispatch(|_, ev| {
                if ev.tool_args().is_some() {
                    DispatchAction::skip("blocked by policy")
                } else {
                    DispatchAction::proceed()
                }
            }))
            .stream(),
    )
    .await;
    assert!(cap.error.is_none());
    assert_eq!(
        (
            cap.tool_starts.len(),
            cap.tool_commits.len(),
            cap.tool_results.len()
        ),
        (1, 0, 1)
    );
}

#[tokio::test]
async fn a_turn_answered_by_invalid_call_recovery_reports_no_start() {
    let cap = drain_stream(
        AgentBuilder::new(two_call_model("missing", "add"))
            .tool(MockAddTool)
            .build()
            .prompt("use tools")
            .max_turns(3)
            .add_hook(FnHook::on_invalid_tool_call(|_, _| {
                Some(InvalidToolCallAction::skip("no such tool"))
            }))
            .stream(),
    )
    .await;
    assert!(cap.error.is_none());
    assert_eq!(cap.tool_starts.len(), 0);
    assert!(!cap.tool_results.is_empty());
}
