use std::collections::HashMap;

use crate::agent::{
    CompletionCallEvent, DispatchAction, DispatchEvent, HookAction, HookStack,
    InvalidToolCallAction, InvalidToolCallContext, ModelTurnFinished, OutcomeAction, OutcomeEvent,
    ReasoningDelta, RetryRequest, TextDelta, ToolCallDelta,
};

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::SeqCst},
};

use serde::Deserialize;
use serde_json::json;
use tokio::sync::{Barrier, Notify};

use crate::agent::AgentBuilder;
use crate::agent::hook::{AgentHook, HookContext, RequestPatch};
use crate::agent::streaming::MultiTurnStreamItem;
use crate::completion::{Message, PromptError, Usage};
use crate::run::OutputMode;
use crate::streaming::Item;
use crate::test_utils::harness::{
    FnHook, drain_stream as drain_capture, drive_surface, test_tool, usage,
};
use crate::test_utils::{
    Counted, MockAddTool, MockOperationArgs, MockRuntime, MockScript, MockStreamEvent,
    MockSubtractTool, MockToolError, MockTurn, drive_to_final_response,
};
use crate::tool::{
    Tool, ToolContext, ToolExecutionError,
    server::{ToolServer, ToolServerHandle},
};
use rig_core::Model;
use rig_core::driver::{Exchange, Opening};
use rig_core::message::{
    AssistantContent, ToolCall as MessageToolCall, ToolChoice, ToolFunction, UserContent,
};
use rig_core::vector_store::{
    VectorSearchIdResult, VectorSearchRequest, VectorSearchResult, VectorStoreError,
    VectorStoreIndex, request::Filter,
};
use rig_core::wasm_compat::WasmCompatSend;

/// A hook callback the recording hook saw.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Event {
    CompletionCall,
    ModelTurnFinished,
    InvalidToolCall,
    CompletionDispatch,
    ToolDispatch,
    TextDelta,
    ReasoningDelta,
    ToolCallDelta,
}

/// Records the kind of every hook event (and every tool-result payload) so a
/// run() and a stream() of the same scenario can be compared.
#[derive(Clone, Default)]
struct RecordingHook {
    events: Arc<Mutex<Vec<Event>>>,
    tool_results: Arc<Mutex<Vec<String>>>,
}

impl RecordingHook {
    /// Event kinds that should be identical across streaming and
    /// non-streaming (excludes the streaming-only delta events).
    fn shared_events(&self) -> Vec<Event> {
        self.events
            .lock()
            .expect("events lock")
            .iter()
            .copied()
            .filter(|kind| {
                matches!(
                    kind,
                    Event::CompletionCall
                        | Event::CompletionDispatch
                        | Event::ToolDispatch
                        | Event::InvalidToolCall
                )
            })
            .collect()
    }

    fn tool_results(&self) -> Vec<String> {
        self.tool_results.lock().expect("results lock").clone()
    }

    /// Count of a single event kind across the whole run, including the
    /// streaming-only delta events that `shared_events` excludes.
    fn count(&self, kind: Event) -> usize {
        self.events
            .lock()
            .expect("events lock")
            .iter()
            .filter(|recorded| **recorded == kind)
            .count()
    }
}

impl RecordingHook {
    fn record(&self, kind: Event) {
        self.events.lock().expect("events lock").push(kind);
    }
}

impl AgentHook for RecordingHook {
    async fn on_completion_call(
        &self,
        _: &HookContext,
        _: CompletionCallEvent<'_>,
    ) -> HookAction<RequestPatch> {
        self.record(Event::CompletionCall);
        HookAction::Continue
    }
    async fn on_model_turn_finished(
        &self,
        _: &HookContext,
        _: ModelTurnFinished<'_>,
    ) -> HookAction<RetryRequest> {
        self.record(Event::ModelTurnFinished);
        HookAction::Continue
    }
    async fn on_invalid_tool_call(
        &self,
        _: &HookContext,
        _: &InvalidToolCallContext,
    ) -> Option<InvalidToolCallAction> {
        self.record(Event::InvalidToolCall);
        None
    }
    /// Records `ToolDispatch` once at the tool-call dispatch boundary.
    async fn on_dispatch(&self, _: &HookContext, event: DispatchEvent<'_>) -> DispatchAction {
        if event.tool_name().is_some() {
            self.record(Event::ToolDispatch);
        }
        DispatchAction::Proceed
    }
    /// Records `CompletionDispatch` once per completed model call (the slot
    /// the completion-response observation occupies) and `ToolDispatch` once
    /// per tool outcome, capturing the model-visible result text.
    async fn on_outcome(&self, _: &HookContext, event: OutcomeEvent<'_>) -> OutcomeAction {
        if event.completion().is_some() {
            self.record(Event::CompletionDispatch);
        } else if let Some(result) = event.tool_result() {
            self.record(Event::ToolDispatch);
            self.tool_results
                .lock()
                .expect("results lock")
                .push(result.output().render());
        }
        OutcomeAction::Proceed
    }
    async fn on_text_delta(&self, _: &HookContext, _: TextDelta<'_>) -> HookAction {
        self.record(Event::TextDelta);
        HookAction::Continue
    }
    async fn on_reasoning_delta(&self, _: &HookContext, _: ReasoningDelta<'_>) -> HookAction {
        self.record(Event::ReasoningDelta);
        HookAction::Continue
    }
    async fn on_tool_call_delta(&self, _: &HookContext, _: ToolCallDelta<'_>) -> HookAction {
        self.record(Event::ToolCallDelta);
        HookAction::Continue
    }
}

#[derive(Clone, Debug, PartialEq)]
struct CanonicalResponseSnapshot {
    prompt: Message,
    content: Vec<AssistantContent>,
    usage: Usage,
}

#[derive(Clone, Default)]
struct FinishLifecycleHook {
    snapshots: Arc<Mutex<Vec<CanonicalResponseSnapshot>>>,
    model_turns: Arc<AtomicU32>,
    stop: Arc<AtomicBool>,
    /// The prompt of the model call in flight, captured at `on_completion_call`.
    pending_prompt: Arc<Mutex<Option<Message>>>,
}

impl AgentHook for FinishLifecycleHook {
    async fn on_completion_call(
        &self,
        _ctx: &HookContext,
        event: CompletionCallEvent<'_>,
    ) -> HookAction<RequestPatch> {
        *self.pending_prompt.lock().expect("pending prompt") = Some(event.prompt.clone());
        HookAction::Continue
    }

    async fn on_outcome(&self, _ctx: &HookContext, event: OutcomeEvent<'_>) -> OutcomeAction {
        let Some(response) = event.completion() else {
            return OutcomeAction::Proceed;
        };
        let prompt = self
            .pending_prompt
            .lock()
            .expect("pending prompt")
            .clone()
            .expect("a completion outcome follows its completion call");
        self.snapshots
            .lock()
            .expect("finish snapshots")
            .push(CanonicalResponseSnapshot {
                prompt,
                content: response.choice.clone(),
                usage: response.usage,
            });
        if self.stop.load(SeqCst) {
            OutcomeAction::stop("stop at stream EOF")
        } else {
            OutcomeAction::Proceed
        }
    }

    async fn on_model_turn_finished(
        &self,
        _ctx: &HookContext,
        _event: ModelTurnFinished<'_>,
    ) -> HookAction<RetryRequest> {
        self.model_turns.fetch_add(1, SeqCst);
        HookAction::Continue
    }
}

fn canonical_usage() -> Usage {
    usage(11, 7)
}

/// One hook observation per completed model call carries the attempt's
/// full identity triple, and the run's `completion_calls` record it
/// per-attempt (mock-model unit test; the live header-capture halves are
/// cassette-tested per provider).
#[tokio::test]
async fn completion_response_hook_and_calls_carry_identity_metadata() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_hook = seen.clone();
    let response = AgentBuilder::new(Model::from_turns([MockTurn::text("reply")
        .with_response_id("resp_1")
        .with_provider_request_id("req_1")]))
    .add_hook(FnHook::on_outcome(move |_, event| {
        if let Some(r) = event.completion() {
            seen_hook.lock().expect("identity snapshots").push((
                r.response_id().map(str::to_owned),
                r.provider_request_id.clone(),
            ));
        }
        OutcomeAction::Proceed
    }))
    .build()
    .prompt(Message::user("prompt"))
    .run()
    .await
    .expect("blocking response");

    assert_eq!(
        *seen.lock().expect("identity snapshots"),
        [(Some("resp_1".to_string()), Some("req_1".to_string()))]
    );
    let call = &response.completion_calls[0];
    assert_eq!(call.identity.response_id.as_deref(), Some("resp_1"));
    assert_eq!(call.identity.provider_request_id.as_deref(), Some("req_1"));
}

/// A failed attempt's error carries its *own*
/// transport id through the surfaced `PromptError`, and a run that fails
/// after a successful call never cross-attributes — the error's id and
/// the earlier success's id stay distinct.
#[tokio::test]
async fn failed_attempt_error_carries_its_own_request_id() {
    let hook = TurnIdentityHook::default();
    let error = AgentBuilder::new(Model::from_turns([
        MockTurn::tool_call("tc1", "add", serde_json::json!({"x": 2, "y": 3}))
            .with_provider_request_id("req-success-1"),
        MockTurn::provider_response_error(
            http::StatusCode::TOO_MANY_REQUESTS,
            r#"{"error":"rate limited"}"#,
            "req-failed-2",
        ),
    ]))
    .tool(crate::test_utils::MockAddTool)
    .add_hook(hook.clone())
    .build()
    .prompt(Message::user("add 2 and 3"))
    .max_turns(4)
    .run()
    .await
    .expect_err("the second attempt fails");

    let PromptError::Report(ref report) = error else {
        panic!("expected the failing attempt's report, got {error:?}");
    };
    assert_eq!(
        report.request_id.as_deref(),
        Some("req-failed-2"),
        "the surfaced error reports the failing attempt's id: {error:?}"
    );
    assert_eq!(
        error.provider_request_id(),
        Some("req-failed-2"),
        "the run-surface accessor reads the wire report too"
    );
    assert_eq!(
        error
            .provider_response_status()
            .map(|status| status.as_u16()),
        report.http_status,
        "and so does the status accessor"
    );
    let turns = hook.turns.lock().expect("turn identities").clone();
    assert_eq!(turns.len(), 1, "only the successful call fired the event");
    assert_eq!(
        turns[0].provider_request_id.as_deref(),
        Some("req-success-1"),
        "the success keeps its own id — no cross-attribution"
    );
}

/// Hook capturing every `ModelTurnFinished` identity plus every
/// `CompletionResponse` identity: an observer of every completed call on
/// both surfaces.
#[derive(Clone, Default)]
struct TurnIdentityHook {
    turns: Arc<Mutex<Vec<rig_core::completion::ResponseIdentity>>>,
    responses: Arc<Mutex<Vec<rig_core::completion::ResponseIdentity>>>,
}

impl AgentHook for TurnIdentityHook {
    async fn on_model_turn_finished(
        &self,
        _ctx: &HookContext,
        event: ModelTurnFinished<'_>,
    ) -> HookAction<RetryRequest> {
        self.turns
            .lock()
            .expect("turn identities")
            .push(event.identity.clone());
        HookAction::Continue
    }

    async fn on_outcome(&self, _ctx: &HookContext, event: OutcomeEvent<'_>) -> OutcomeAction {
        if let Some(response) = event.completion() {
            self.responses
                .lock()
                .expect("response identities")
                .push(response.identity());
        }
        OutcomeAction::Proceed
    }
}

fn stream_final_with_id(response_id: &str) -> MockStreamEvent {
    MockStreamEvent::FinalResponse(rig_core::operation::Finish {
        usage: Usage::default(),
        response_id: Some(response_id.into()),
        ..rig_core::operation::Finish::default()
    })
}

/// Blocking surface: a tool-only turn and the following text turn each
/// fire `ModelTurnFinished` with their *own* attempt's identity.
#[tokio::test]
async fn model_turn_finished_identity_blocking_tool_only_and_text() {
    let hook = TurnIdentityHook::default();
    let response = AgentBuilder::new(Model::from_turns([
        MockTurn::tool_call("tc1", "add", json!({"x": 2, "y": 3}))
            .with_provider_request_id("req-turn-1")
            .with_response_id("resp-turn-1"),
        MockTurn::text("5")
            .with_provider_request_id("req-turn-2")
            .with_response_id("resp-turn-2"),
    ]))
    .tool(crate::test_utils::MockAddTool)
    .add_hook(hook.clone())
    .build()
    .prompt(Message::user("add 2 and 3"))
    .max_turns(3)
    .run()
    .await
    .expect("blocking tool run");

    let turns = hook.turns.lock().expect("turn identities").clone();
    let request_ids: Vec<_> = turns
        .iter()
        .map(|identity| identity.provider_request_id.clone())
        .collect();
    assert_eq!(
        request_ids,
        [
            Some("req-turn-1".to_string()),
            Some("req-turn-2".to_string())
        ],
        "each attempt reports its own transport id, in order"
    );
    // The run's completion_calls agree with the hook observations.
    let call_ids: Vec<_> = response
        .completion_calls
        .iter()
        .map(|call| call.identity.provider_request_id.clone())
        .collect();
    assert_eq!(request_ids, call_ids);
}

/// Streamed surface: a tool-only turn and the following text turn each
/// fire `CompletionResponse` and `ModelTurnFinished` with full identity —
/// so an observer of either event records every completed call. The two
/// turns report distinct per-attempt ids.
#[tokio::test]
async fn model_turn_finished_identity_streamed_tool_only_and_text() {
    let hook = TurnIdentityHook::default();
    let model = Model::from_stream_turns([
        vec![
            MockStreamEvent::tool_call_name_delta("tc1", "add"),
            MockStreamEvent::tool_call_arguments_delta("tc1", "{\"x\":2,\"y\":3}"),
            MockStreamEvent::tool_call("tc1", "add", json!({"x": 2, "y": 3})),
            MockStreamEvent::RequestId("req-stream-1".to_owned()),
            stream_final_with_id("resp-stream-1"),
        ],
        vec![
            MockStreamEvent::text("5"),
            MockStreamEvent::RequestId("req-stream-2".to_owned()),
            stream_final_with_id("resp-stream-2"),
        ],
    ]);
    let mut stream = AgentBuilder::new(model)
        .tool(crate::test_utils::MockAddTool)
        .add_hook(hook.clone())
        .build()
        .prompt(Message::user("add 2 and 3"))
        .max_turns(3)
        .stream();
    drive_to_final_response(&mut stream).await;

    let turns = hook.turns.lock().expect("turn identities").clone();
    let request_ids: Vec<_> = turns
        .iter()
        .map(|identity| identity.provider_request_id.clone())
        .collect();
    assert_eq!(
        request_ids,
        [
            Some("req-stream-1".to_string()),
            Some("req-stream-2".to_string())
        ],
        "streamed tool-only and text turns each carry their own identity"
    );
    let responses = hook.responses.lock().expect("responses").clone();
    let response_ids: Vec<_> = responses
        .iter()
        .map(|identity| identity.provider_request_id.clone())
        .collect();
    assert_eq!(
        response_ids, request_ids,
        "CompletionResponse fires for the tool-only turn too, each carrying its own identity"
    );
}

/// A retried turn's `ModelTurnFinished` carries the retried attempt's own
/// identity — the first attempt's ids never leak into the second event.
#[tokio::test]
async fn retried_turn_reports_the_retried_attempts_own_identity() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_hook = seen.clone();
    AgentBuilder::new(Model::from_turns([
        MockTurn::text("first attempt").with_provider_request_id("req-attempt-1"),
        MockTurn::text("second attempt").with_provider_request_id("req-attempt-2"),
    ]))
    .add_hook(FnHook::on_model_turn_finished(move |_, event| {
        let mut seen = seen_hook.lock().expect("retry identities");
        seen.push(event.identity.provider_request_id.clone());
        if seen.len() == 1 {
            HookAction::repeat()
        } else {
            HookAction::Continue
        }
    }))
    .build()
    .prompt(Message::user("prompt"))
    .max_turns(3)
    .run()
    .await
    .expect("retried run");

    assert_eq!(
        *seen.lock().expect("retry identities"),
        [
            Some("req-attempt-1".to_string()),
            Some("req-attempt-2".to_string())
        ],
        "each attempt's event carries that attempt's id — no stale leak"
    );
}

// ---------------------------------------------------------------------
// Raw provider response capture (always on).
//
// The agent erased the model, so a caller can never reach the provider's
// `raw_completion` / `raw_stream`; the `raw` payload every response and
// stream terminal carries is the only route to it. The mock behaves like
// a real seam — a scripted payload is attached unconditionally, and a
// turn scripted without one reports `Value::Null` (nothing behind it, not
// "capture was not requested") — so these tests prove the whole route:
// the payload reaches the hook events on both surfaces, and every
// recorded call carries *its own* attempt's payload.
// ---------------------------------------------------------------------

/// The streamed `CompletionResponse` carries the same canonical fields the
/// blocking driver reports: the prompt, the assembled content, the usage
/// and the provider message id.
/// An agent builder over handlers whose default model relays `turns`
/// verbatim, items past the terminal included: a wire's driver stops at the
/// terminal, so only a relayed stream can deliver them.
fn relayed(
    turns: impl IntoIterator<Item = impl IntoIterator<Item = MockStreamEvent>>,
) -> AgentBuilder {
    let handlers = crate::handlers::Handlers::default();
    handlers
        .register(
            "model:relay",
            rig_core::test_utils::MockRelay::new("relay", turns),
        )
        .expect("register");
    AgentBuilder::over_handlers(
        handlers,
        "relay",
        rig_core::effect::HandlerKey::from("model:relay"),
    )
}

/// The provider's end ends the reply: whatever a stream sends after it —
/// an error, visible content, an unmodeled item — is never read, and the
/// turn completes as the provider ended it.
#[tokio::test]
async fn frames_after_the_providers_end_are_not_read() {
    let cases = [
        ("error", MockStreamEvent::error("post-final failure")),
        ("text", MockStreamEvent::text("late text")),
        ("reasoning", MockStreamEvent::reasoning("late reasoning")),
        (
            "tool call",
            MockStreamEvent::tool_call("late", "add", json!({"x": 1, "y": 2})),
        ),
        ("unknown", MockStreamEvent::unknown(json!({"type": "late"}))),
    ];

    for (case, late) in cases {
        let hook = FinishLifecycleHook::default();
        let cap = drain_capture(
            relayed([vec![
                MockStreamEvent::text("canonical response"),
                MockStreamEvent::final_response(canonical_usage()),
                late,
            ]])
            .add_hook(hook.clone())
            .build()
            .prompt("canonical prompt")
            .stream(),
        )
        .await;
        for item in &cap.items {
            if let MultiTurnStreamItem::StreamAssistantItem(Item::Unknown(payload)) = item {
                panic!("{case}: a late item was read: {payload:?}");
            }
        }
        assert_eq!(cap.text, "canonical response", "{case}");
        assert_eq!(cap.completion_calls.len(), 1, "{case}");
        assert_eq!(cap.expect_final().output(), "canonical response", "{case}");
        assert_eq!(
            hook.snapshots.lock().expect("finish snapshots").len(),
            1,
            "{case}"
        );
        assert_eq!(hook.model_turns.load(SeqCst), 1, "{case}");
    }
}

fn blocking_model() -> Model<MockScript, MockRuntime> {
    Model::from_turns([
        MockTurn::tool_call("tc1", "add", json!({"x": 2, "y": 3})),
        MockTurn::text("the answer is 5"),
    ])
}

/// Note the shape of turn one: the call's input streams as fragments
/// (`tc1`) *and* the wire restates it as one complete `ToolCall`. See
/// [`streamed_tool_call_items_share_one_block_id`] for the
/// correlation contract this pins.
fn streaming_model() -> Model<MockScript, MockRuntime> {
    Model::from_stream_turns([
        vec![
            MockStreamEvent::tool_call_name_delta("tc1", "add"),
            MockStreamEvent::tool_call_arguments_delta("tc1", "{\"x\":2,\"y\":3}"),
            MockStreamEvent::tool_call("tc1", "add", json!({"x": 2, "y": 3})),
            MockStreamEvent::final_response_with_total_tokens(0),
        ],
        vec![
            MockStreamEvent::text("the answer is 5"),
            MockStreamEvent::final_response_with_total_tokens(0),
        ],
    ])
}

/// The public blocking and streaming prompt surfaces enforce the one-call
/// boundary identically after executing a tool-producing first turn.
#[tokio::test]
async fn prompt_surfaces_reject_second_tool_roundtrip_request_at_budget_one() {
    for streaming in [false, true] {
        let model = if streaming {
            streaming_model()
        } else {
            blocking_model()
        };
        let recorded = model.clone();
        let agent = AgentBuilder::new(model).tool(MockAddTool).build();
        let err = drive_surface(streaming, agent.prompt("add 2 and 3").max_turns(1))
            .await
            .expect_err("prompt should reject request two");
        assert!(
            matches!(err, PromptError::MaxTurns { max_turns: 1, .. }),
            "streaming={streaming}: {err:?}"
        );
        assert_eq!(recorded.request_count(), 1, "streaming={streaming}");
    }
}

/// Structured tool-execution results reach the tool `OutcomeEvent` as machine
/// metadata (error/refusal state plus result context), on both the blocking and streaming paths,
/// so hooks can steer on a classified failure without parsing the result
/// string.
mod structured_tool_results {
    use std::sync::{Arc, Mutex};

    use serde_json::json;

    use crate::agent::{AgentBuilder, AgentHook, DispatchAction, HookStack, OutcomeAction};
    use crate::test_utils::harness::{FnHook, drive_surface};
    use crate::test_utils::{
        MockAddTool, MockDeniedTool, MockFailingTool, MockHandledFailureTool, MockMetadataTool,
        MockRequestId, MockRuntime, MockScript, MockStreamEvent, MockTurn,
    };
    use crate::tool::{Tool, ToolErrorKind, ToolResult};
    use rig_core::Model;

    #[derive(Clone, Default)]
    struct OutcomeLog {
        outcomes: Arc<Mutex<Vec<String>>>,
        results: Arc<Mutex<Vec<String>>>,
    }

    impl OutcomeLog {
        fn hook(&self) -> impl AgentHook + Clone + 'static {
            let (outcomes, results) = (self.outcomes.clone(), self.results.clone());
            FnHook::on_outcome(move |_, event| {
                if let Some(result) = event.tool_result() {
                    outcomes
                        .lock()
                        .expect("outcomes")
                        .push(outcome_label(result));
                    results
                        .lock()
                        .expect("results")
                        .push(result.output().render());
                }
                OutcomeAction::Proceed
            })
        }
        fn outcomes(&self) -> Vec<String> {
            self.outcomes.lock().expect("outcomes").clone()
        }
        fn results(&self) -> Vec<String> {
            self.results.lock().expect("results").clone()
        }
    }

    fn outcome_label(result: &ToolResult) -> String {
        if result.is_skipped() {
            "skipped".into()
        } else if result.is_refused() {
            "denied".into()
        } else if let Some(error) = result.error() {
            format!("error:{}", error.kind().as_str())
        } else {
            "success".into()
        }
    }

    fn one_tool_model(streaming: bool, tool: &str) -> Model<MockScript, MockRuntime> {
        if streaming {
            Model::from_stream_turns([
                vec![
                    MockStreamEvent::tool_call_name_delta("tc1", tool),
                    MockStreamEvent::tool_call_arguments_delta("tc1", "{}"),
                    MockStreamEvent::tool_call("tc1", tool, json!({})),
                    MockStreamEvent::final_response_with_total_tokens(0),
                ],
                vec![
                    MockStreamEvent::text("done"),
                    MockStreamEvent::final_response_with_total_tokens(0),
                ],
            ])
        } else {
            Model::from_turns([
                MockTurn::tool_call("tc1", tool, json!({})),
                MockTurn::text("done"),
            ])
        }
    }

    async fn run_one_tool<T: Tool + 'static>(
        tool_name: &str,
        tool: T,
        before_hook: impl AgentHook + 'static,
    ) -> OutcomeLog {
        let log = OutcomeLog::default();
        AgentBuilder::new(one_tool_model(false, tool_name))
            .tool(tool)
            .add_hook(before_hook)
            .add_hook(log.hook())
            .build()
            .prompt("go")
            .max_turns(3)
            .run()
            .await
            .expect("handled tool outcome is not fatal");
        log
    }

    #[tokio::test]
    async fn timeout_failure_surfaces_structured_outcome() {
        let log = run_one_tool(
            "flaky_tool",
            MockFailingTool::new(ToolErrorKind::Timeout),
            (),
        )
        .await;
        assert_eq!(log.outcomes(), ["error:timeout"]);
        assert_eq!(log.results(), ["mock tool call failed"]);
    }

    #[tokio::test]
    async fn hook_terminates_after_repeated_timeouts() {
        #[derive(Clone, Default)]
        struct TimeoutCount(usize);
        let observer = OutcomeLog::default();
        let err = AgentBuilder::new(Model::from_turns([
            MockTurn::tool_call("tc1", "flaky_tool", json!({})),
            MockTurn::tool_call("tc2", "flaky_tool", json!({})),
            MockTurn::text("unreachable"),
        ]))
        .tool(MockFailingTool::new(ToolErrorKind::Timeout))
        .add_hook(observer.hook())
        .add_hook(FnHook::on_outcome(|ctx, event| {
            if event
                .tool_result()
                .is_some_and(|r| r.is_error_kind(ToolErrorKind::Timeout))
            {
                let count = ctx.scratchpad().update(|c: &mut TimeoutCount| {
                    c.0 += 1;
                    c.0
                });
                if count >= 2 {
                    return OutcomeAction::stop("aborting after repeated tool timeouts");
                }
            }
            OutcomeAction::Proceed
        }))
        .build()
        .prompt("go")
        .max_turns(5)
        .run()
        .await
        .expect_err("the run must terminate after two timeouts");
        assert!(
            err.to_string()
                .contains("aborting after repeated tool timeouts"),
            "{err}"
        );
        assert_eq!(observer.outcomes(), ["error:timeout", "error:timeout"]);
    }

    #[tokio::test]
    async fn not_found_outcome_is_structured_and_non_fatal() {
        let status = Arc::new(Mutex::new(None));
        let status_hook = status.clone();
        let log = run_one_tool(
            "flaky_tool",
            MockFailingTool::new(ToolErrorKind::NotFound),
            FnHook::on_outcome(move |_, event| {
                if let Some(error) = event.tool_result().and_then(|r| r.error()) {
                    *status_hook.lock().expect("status") = error.http_status();
                }
                OutcomeAction::Proceed
            }),
        )
        .await;
        assert_eq!(log.outcomes(), ["error:not_found"]);
        assert_eq!(*status.lock().expect("status"), Some(404));
    }

    #[tokio::test]
    async fn handled_failure_delivers_model_output_and_error_outcome() {
        let log = run_one_tool("lookup", MockHandledFailureTool, ()).await;
        assert_eq!(log.outcomes(), ["error:not_found"]);
        assert_eq!(
            log.results(),
            ["no record found for id 42; try a different id"]
        );
    }

    #[tokio::test]
    async fn flow_skip_produces_skipped_outcome() {
        let log = run_one_tool(
            "flaky_tool",
            MockFailingTool::new(ToolErrorKind::Timeout),
            FnHook::on_dispatch(|_, event| {
                if event.tool_name().is_some() {
                    DispatchAction::skip("not executed (denied by policy); do not retry")
                } else {
                    DispatchAction::Proceed
                }
            }),
        )
        .await;
        assert_eq!(log.outcomes(), ["skipped"]);
        assert_eq!(
            log.results(),
            ["not executed (denied by policy); do not retry"]
        );
    }

    #[tokio::test]
    async fn tool_authored_denial_produces_denied_outcome() {
        let log = run_one_tool("guarded", MockDeniedTool, ()).await;
        assert_eq!(log.outcomes(), ["denied"]);
        assert_eq!(log.results(), ["access to this resource is not permitted"]);
    }

    #[tokio::test]
    async fn hook_denial_produces_denied_outcome() {
        let log = run_one_tool(
            "add",
            MockAddTool,
            FnHook::on_dispatch(|_, event| {
                if event.tool_name().is_some() {
                    DispatchAction::deny(rig_core::error::ErrorReport::new(
                        rig_core::error::ErrorKind::Denied,
                        "not allowed",
                    ))
                } else {
                    DispatchAction::Proceed
                }
            }),
        )
        .await;
        assert_eq!(log.outcomes(), ["denied"]);
        assert_eq!(log.results(), ["not allowed"]);
    }

    #[tokio::test]
    async fn permission_denied_failure_is_not_a_tool_refusal() {
        let log = run_one_tool(
            "flaky_tool",
            MockFailingTool::new(ToolErrorKind::PermissionDenied),
            (),
        )
        .await;
        assert_eq!(log.outcomes(), ["error:permission_denied"]);
        assert_eq!(log.results(), ["mock tool call failed"]);
    }

    async fn assert_rewrite_then_skip(nested: bool) {
        for streaming in [false, true] {
            let seen = Arc::new(Mutex::new((None::<String>, None::<String>)));
            let seen_hook = seen.clone();
            let rewrite = FnHook::on_dispatch(|_, event| {
                DispatchAction::rewrite_tool_args(event.kind, json!({ "x": 41, "y": 1 }))
            });
            let skip = FnHook::on_dispatch(|_, event| {
                if event.tool_name().is_some() {
                    DispatchAction::skip("denied after rewrite")
                } else {
                    DispatchAction::Proceed
                }
            });
            let probe = FnHook::on_outcome(move |_, event| {
                if let (Some(args), Some(result)) = (event.tool_args(), event.tool_result()) {
                    *seen_hook.lock().expect("seen") =
                        (Some(args.to_string()), Some(outcome_label(result)));
                }
                OutcomeAction::Proceed
            });
            let mut builder = AgentBuilder::new(one_tool_model(streaming, "add")).tool(MockAddTool);
            builder = if nested {
                let mut stack = HookStack::new();
                stack.push(rewrite);
                stack.push(skip);
                builder.add_hook(stack)
            } else {
                builder.add_hook(rewrite).add_hook(skip)
            };
            drive_surface(
                streaming,
                builder.add_hook(probe).build().prompt("go").max_turns(3),
            )
            .await
            .expect("run should succeed after skipping the tool");
            let (args, outcome) = seen.lock().expect("seen").clone();
            assert_eq!(outcome.as_deref(), Some("skipped"), "streaming={streaming}");
            let parsed: serde_json::Value =
                serde_json::from_str(&args.expect("args seen")).expect("valid JSON args");
            assert_eq!(parsed, json!({ "x": 41, "y": 1 }), "streaming={streaming}");
        }
    }

    #[tokio::test]
    async fn rewrite_args_then_skip_reports_rewritten_args() {
        assert_rewrite_then_skip(false).await;
    }

    #[tokio::test]
    async fn nested_hook_stack_rewrite_then_skip_reports_rewritten_args() {
        assert_rewrite_then_skip(true).await;
    }

    #[tokio::test]
    async fn invalid_args_are_classified_as_invalid_args() {
        let log = OutcomeLog::default();
        AgentBuilder::new(Model::from_turns([
            MockTurn::tool_call("tc1", "add", json!({ "x": "not-a-number", "y": 1 })),
            MockTurn::text("done"),
        ]))
        .tool(MockAddTool)
        .add_hook(log.hook())
        .build()
        .prompt("go")
        .max_turns(3)
        .run()
        .await
        .expect("an invalid-args failure is model-visible feedback, not fatal");
        assert_eq!(log.outcomes(), ["error:invalid_args"]);
    }

    #[tokio::test]
    async fn success_result_metadata_reaches_hook_but_not_model() {
        for streaming in [false, true] {
            let seen = Arc::new(Mutex::new((None::<String>, None::<String>)));
            let seen_hook = seen.clone();
            let agent = AgentBuilder::new(one_tool_model(streaming, "with_meta"))
                .tool(MockMetadataTool)
                .add_hook(FnHook::on_outcome(move |_, event| {
                    if let (Some(result), Some(ctx)) = (event.tool_result(), event.tool_context()) {
                        *seen_hook.lock().expect("seen") = (
                            ctx.result::<MockRequestId>()
                                .expect("decodes")
                                .map(|id| id.0),
                            Some(result.output().render()),
                        );
                    }
                    OutcomeAction::Proceed
                }))
                .build();
            drive_surface(streaming, agent.prompt("go").max_turns(3))
                .await
                .expect("run should succeed");
            let (req_id, output) = seen.lock().expect("seen").clone();
            let output = output.expect("output");
            assert_eq!(req_id.as_deref(), Some("req-7"), "streaming={streaming}");
            assert_eq!(output, "done");
            assert!(!output.contains("req-7"), "streaming={streaming}");
        }
    }

    #[tokio::test]
    async fn rewrite_result_does_not_mask_the_structured_outcome() {
        let log = run_one_tool(
            "flaky_tool",
            MockFailingTool::new(ToolErrorKind::NotFound),
            FnHook::on_outcome(|_, event| OutcomeAction::rewrite_tool_result(&event, "[REDACTED]")),
        )
        .await;
        assert_eq!(log.outcomes(), ["error:not_found"]);
        assert_eq!(log.results(), ["[REDACTED]"]);
    }

    #[tokio::test]
    async fn streaming_and_blocking_outcomes_match() {
        let mut logs = Vec::new();
        for streaming in [false, true] {
            let log = OutcomeLog::default();
            let agent = AgentBuilder::new(one_tool_model(streaming, "flaky_tool"))
                .tool(MockFailingTool::new(ToolErrorKind::Timeout))
                .add_hook(log.hook())
                .build();
            drive_surface(streaming, agent.prompt("go").max_turns(3))
                .await
                .expect("run should succeed");
            logs.push(log);
        }
        assert_eq!(logs[0].outcomes(), ["error:timeout"]);
        assert_eq!(logs[0].outcomes(), logs[1].outcomes());
        assert_eq!(logs[0].results(), logs[1].results());
    }

    #[tokio::test]
    async fn concurrent_tools_preserve_order_and_both_outcomes() {
        use rig_core::message::{AssistantContent, ToolCall as MessageToolCall, ToolFunction};

        let turn = MockTurn::from_contents([
            AssistantContent::ToolCall(MessageToolCall::from_wire(
                "tc_add",
                ToolFunction::new(
                    rig_core::message::ToolName::new("add".to_string()).expect("tool name"),
                    json!({ "x": 2, "y": 3 }),
                ),
            )),
            AssistantContent::ToolCall(MessageToolCall::from_wire(
                "tc_flaky",
                ToolFunction::new(
                    rig_core::message::ToolName::new("flaky_tool".to_string()).expect("tool name"),
                    json!({}),
                ),
            )),
        ]);
        let observer = OutcomeLog::default();
        let response = AgentBuilder::new(Model::from_turns([turn, MockTurn::text("done")]))
            .tool(MockAddTool)
            .tool(MockFailingTool::new(ToolErrorKind::Timeout))
            .add_hook(observer.hook())
            .build()
            .prompt("go")
            .max_turns(3)
            .tool_concurrency(2)
            .run()
            .await
            .expect("run should succeed");

        let mut outcomes = observer.outcomes();
        outcomes.sort();
        assert_eq!(outcomes, ["error:timeout", "success"]);
        assert_eq!(
            super::tool_result_ids(&response.messages),
            ["tc_add", "tc_flaky"]
        );
    }
}

/// Safety net for the streaming/non-streaming unification: pins the blocking
/// driver's span topology (span name, `invoke_agent` creation, the
/// `follows_from` chain, and `created_agent_span`-gated run-level usage) so a
/// later refactor onto a shared engine cannot silently drift it. The
/// streaming side is already pinned by `assert_stream_usage_recorded_on_chat_spans`.
mod span_safety_net {

    use serde_json::Value;

    use crate::agent::{AgentBuilder, OutcomeAction};
    use crate::completion::Usage;
    use crate::test_utils::{MockAddTool, MockRuntime, MockScript, MockTurn, TraceCapture};
    use crate::tool::ToolExecutionError;
    use rig_core::Model;

    fn tool_then_text_model() -> Model<MockScript, MockRuntime> {
        Model::from_turns([
            MockTurn::tool_call("tc1", "add", serde_json::json!({"x": 2, "y": 3}))
                .with_usage(Usage::new().input_tokens(7).output_tokens(11)),
            MockTurn::text("the answer is 5")
                .with_usage(Usage::new().input_tokens(13).output_tokens(17)),
        ])
    }

    async fn capture_blocking<F, Fut>(run: F) -> TraceCapture
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = ()>,
    {
        let _isolation = crate::test_utils::scoped_tracing_subscriber_guard().await;
        let capture = TraceCapture::default();
        let _default = tracing::subscriber::set_default(capture.subscriber());
        let warm = AgentBuilder::new(tool_then_text_model())
            .record_content_telemetry(true)
            .tool(MockAddTool)
            .build();
        let _ = warm.prompt("add 2 and 3").max_turns(3).run().await;
        tracing::callsite::rebuild_interest_cache();
        capture.clear();
        run().await;
        capture
    }

    super::test_tool!(
        struct RawOutputTool,
        name: "raw_output",
        desc: "returns a raw output marker",
        output: String,
        err: ToolExecutionError,
        call: |_this, _ctx, _args| { Ok("RAW_EXECUTION_OUTPUT_42".to_string()) }
    );

    #[tokio::test]
    async fn layer_denial_is_a_denied_outcome() {
        struct DenyLayer;
        impl rig_core::serve::Intercept for DenyLayer {
            fn name(&self) -> String {
                "DenyLayer".to_owned()
            }
            async fn before(
                &self,
                _: rig_core::effect::EffectId,
                _: &rig_core::effect::EffectKind,
            ) -> rig_core::serve::BeforeServe {
                rig_core::serve::BeforeServe::deny("not allowed")
            }
        }
        let capture = capture_blocking(|| async {
            let adder = rig_core::serve::ErasedHandler::new(
                rig_core::serve::adapters::ToolAdapter::new(MockAddTool),
            )
            .layered(DenyLayer);
            let server = crate::tool::server::ToolServer::new()
                .tool(crate::tool::RegisteredTool::from_handler(adder).expect("a tool handler"))
                .run();
            AgentBuilder::new(tool_then_text_model())
                .tool_server_handle(server)
                .build()
                .prompt("go")
                .max_turns(3)
                .run()
                .await
                .expect("a denial is not fatal");
        })
        .await;
        assert_eq!(
            capture.values_of("gen_ai.tool.call.outcome"),
            vec![Value::from("denied")]
        );
    }

    #[tokio::test]
    async fn tool_result_rewrite_redacts_span_output() {
        let capture = capture_blocking(|| async {
            let model = Model::from_turns([
                MockTurn::tool_call("tc1", "raw_output", serde_json::json!({})),
                MockTurn::text("ok"),
            ]);
            let response = AgentBuilder::new(model)
                .record_content_telemetry(true)
                .tool(RawOutputTool)
                .add_hook(super::FnHook::on_outcome(|_, event| {
                    OutcomeAction::rewrite_tool_result(&event, "[REDACTED]")
                }))
                .build()
                .prompt("go")
                .max_turns(3)
                .run()
                .await
                .expect("run should succeed");
            assert_eq!(response.output(), "ok");
        })
        .await;
        let captured = capture.values_of("gen_ai.tool.call.result");
        let captured: Vec<&str> = captured.iter().filter_map(Value::as_str).collect();
        assert!(
            captured.iter().any(|v| v.contains("[REDACTED]")),
            "captured: {captured:?}"
        );
        assert!(
            !captured
                .iter()
                .any(|v| v.contains("RAW_EXECUTION_OUTPUT_42")),
            "captured: {captured:?}"
        );
    }

    #[tokio::test]
    async fn tool_result_stop_omits_span_output() {
        let capture = capture_blocking(|| async {
            let result = AgentBuilder::new(Model::from_turns([MockTurn::tool_call(
                "tc1",
                "raw_output",
                serde_json::json!({}),
            )]))
            .tool(RawOutputTool)
            .add_hook(super::FnHook::on_outcome(|_, event| {
                if event.tool_result().is_some() {
                    OutcomeAction::stop("stop after raw result")
                } else {
                    OutcomeAction::Proceed
                }
            }))
            .build()
            .prompt("go")
            .max_turns(2)
            .run()
            .await;
            assert!(result.is_err(), "the result hook should stop the run");
        })
        .await;
        let captured = capture.values_of("gen_ai.tool.call.result");
        let captured: Vec<&str> = captured.iter().filter_map(Value::as_str).collect();
        assert!(
            !captured
                .iter()
                .any(|v| v.contains("RAW_EXECUTION_OUTPUT_42")),
            "captured: {captured:?}"
        );
    }
}

fn tool_call_content(id: &str, args: serde_json::Value) -> AssistantContent {
    // `from_wire` mirrors the provider boundary (and the streamed mock's
    // conversion): the wire id becomes both the durable id and the
    // provider correlator, keeping blocking/streaming parity exact.
    AssistantContent::ToolCall(MessageToolCall::from_wire(
        id,
        ToolFunction::new(
            rig_core::message::ToolName::new("add".to_string()).expect("tool name"),
            args,
        ),
    ))
}

/// Whether any tool result in `messages` carries `expected` as verbatim text.
/// Used to pin a skip reason's actual value (a reason dropped or altered on
/// both drivers would still satisfy a blocking == streaming equality check).
fn tool_result_text_in_history(messages: &[Message], expected: &str) -> bool {
    messages.iter().any(|message| {
        matches!(
            message,
            Message::User { content }
                if content.iter().any(|item| matches!(
                    item,
                    UserContent::ToolResult(result)
                        if result.content.iter().any(|c| matches!(
                            c,
                            rig_core::message::ToolResultContent::Text(text)
                                if text.text == expected
                        ))
                ))
        )
    })
}

/// Whether any tool result in `messages` carries the exact structured JSON value.
fn tool_result_json_in_history(messages: &[Message], expected: &serde_json::Value) -> bool {
    messages.iter().any(|message| {
        matches!(
            message,
            Message::User { content }
                if content.iter().any(|item| matches!(
                    item,
                    UserContent::ToolResult(result)
                        if result.content.iter().any(|content| matches!(
                            content,
                            rig_core::message::ToolResultContent::Json { value }
                                if value == expected
                        ))
                ))
        )
    })
}

// A tool whose first-*called* invocation completes *after* the second, so
// the engine sees the results in completion order — yet the
// persisted history stays in call order because each result is written into
// its original call-index slot. The first call (in poll/call order) waits on
// a gate the second call releases.
test_tool!(
    #[derive(Clone)]
    struct OutOfOrderTool { gate: Arc<tokio::sync::Notify>, order: Arc<AtomicU32> },
    name: "add",
    desc: MockAddTool.description(),
    args: MockOperationArgs,
    output: i32,
    params: MockAddTool.parameters(),
    call: |this, _ctx, _args| {
        let nth = this.order.fetch_add(1, SeqCst);
        if nth == 0 { this.gate.notified().await; } else { this.gate.notify_one(); }
        Ok(nth as i32)
    }
);

/// A tool that writes the file at `path` and logs when each call starts
/// and ends, yielding between the two so a call run beside it can start.
#[derive(Clone, Default)]
struct TouchTool {
    log: Arc<Mutex<Vec<String>>>,
}

#[derive(Deserialize)]
struct TouchArgs {
    id: String,
    path: String,
}

impl Tool for TouchTool {
    const NAME: &'static str = "touch";
    type Error = MockToolError;
    type Args = TouchArgs;
    type Output = String;

    fn description(&self) -> String {
        "Write the file at `path`.".to_owned()
    }

    fn parameters(&self) -> serde_json::Value {
        json!({
            "type": "object",
            "properties": {"id": {"type": "string"}, "path": {"type": "string"}},
            "required": ["id", "path"],
        })
    }

    fn footprint(&self, args: &Self::Args) -> rig_core::tool::Touches {
        rig_core::tool::Touches::Writes(rig_core::tool::Scope::Paths(vec![
            std::path::PathBuf::from(&args.path),
        ]))
    }

    async fn call(
        &self,
        _context: &mut ToolContext,
        args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        let push = |what: &str| {
            self.log
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(format!("{what} {}", args.id));
        };
        push("start");
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        push("end");
        Ok(args.path.clone())
    }
}

/// The start and end log of one reply's `touch` calls, one per path, run at
/// `tool_concurrency(2)` with ordering by footprint `ordered`.
async fn touch_log(paths: &[&str], ordered: bool) -> Vec<String> {
    let calls = paths.iter().enumerate().map(|(index, path)| {
        let id = (index + 1).to_string();
        AssistantContent::ToolCall(MessageToolCall::from_wire(
            format!("tc{id}"),
            ToolFunction::new(
                rig_core::message::ToolName::new("touch".to_string()).expect("tool name"),
                json!({"id": id, "path": path}),
            ),
        ))
    });
    let model = Model::from_turns([MockTurn::from_contents(calls), MockTurn::text("done")]);
    let tool = TouchTool::default();
    tokio::time::timeout(
        std::time::Duration::from_secs(5),
        AgentBuilder::new(model)
            .tool(tool.clone())
            .build()
            .prompt("go")
            .max_turns(3)
            .tool_concurrency(2)
            .ordered_by_footprint(ordered)
            .run(),
    )
    .await
    .expect("the run finishes")
    .expect("the run succeeds");
    tool.log.lock().expect("log").clone()
}

/// Ordered by footprint, a call waits for an earlier call of its reply that
/// writes the same file: the second starts after the first ends.
#[tokio::test]
async fn ordered_calls_on_one_file_run_one_after_the_other() {
    assert_eq!(
        touch_log(&["/work/a.rs", "/work/a.rs"], true).await,
        ["start 1", "end 1", "start 2", "end 2"]
    );
}

/// A call that waits holds back no later call it does not conflict with.
#[tokio::test]
async fn an_ordered_call_that_waits_lets_a_later_one_pass() {
    let log = touch_log(&["/work/a.rs", "/work/a.rs", "/work/b.rs"], true).await;
    let at = |line: &str| log.iter().position(|logged| logged == line);
    assert!(at("start 3") < at("end 1"), "{log:?}");
    assert!(at("end 1") < at("start 2"), "{log:?}");
}

/// A dynamic tool annotated `annotations` that logs each call's start and end.
fn look_tool(
    annotations: rig_core::completion::ToolAnnotations,
    log: &Arc<Mutex<Vec<String>>>,
) -> crate::tool::DynamicTool {
    let log = Arc::clone(log);
    crate::tool::DynamicTool::new(
        rig_core::message::ToolName::new("look").expect("tool name"),
        "Look.",
        json!({"type": "object"}),
        move |args| {
            let log = Arc::clone(&log);
            Box::pin(async move {
                let push = |what: &str| {
                    let line = format!("{what} {}", args["id"]);
                    log.lock().expect("log").push(line);
                };
                push("start");
                for _ in 0..8 {
                    tokio::task::yield_now().await;
                }
                push("end");
                Ok(rig_core::tool::ToolOutput::text("seen"))
            })
        },
    )
    .with_annotations(annotations)
}

fn look_call(id: u32) -> MessageToolCall {
    let name = rig_core::message::ToolName::new("look").expect("tool name");
    MessageToolCall::from_wire(
        format!("tc{id}"),
        ToolFunction::new(name, json!({"id": id})),
    )
}

/// Ordered by footprint, two calls of a dynamic tool overlap only when the
/// tool is annotated as read-only.
#[tokio::test]
async fn ordered_calls_of_a_dynamic_tool_overlap_when_it_only_reads() {
    for (read_only, expected) in [
        (true, ["start 1", "start 2"]),
        (false, ["start 1", "end 1"]),
    ] {
        let calls = [1, 2].map(|id| AssistantContent::ToolCall(look_call(id)));
        let model = Model::from_turns([MockTurn::from_contents(calls), MockTurn::text("done")]);
        let log = Arc::default();
        let annotations =
            rig_core::completion::ToolAnnotations::default().with_read_only(read_only);
        let run = AgentBuilder::new(model)
            .tool(look_tool(annotations, &log))
            .build()
            .prompt("go")
            .max_turns(3)
            .tool_concurrency(2)
            .ordered_by_footprint(true)
            .run();
        tokio::time::timeout(std::time::Duration::from_secs(5), run)
            .await
            .expect("the run finishes")
            .expect("the run succeeds");
        let log = log.lock().expect("log");
        assert_eq!(log.get(..2), Some(&expected.map(String::from)[..]));
    }
}

/// An annotation is a hint: it lets a call run beside readers, but never
/// marks it as one that may run again.
#[test]
fn an_annotated_read_is_independent_and_an_unknown_tool_may_change_anything() {
    use rig_core::tool::{Scope, Touches};
    let annotations = rig_core::completion::ToolAnnotations::default().with_read_only(true);
    let mut set = crate::tool::ToolSet::default();
    assert_eq!(
        super::footprint(&set.catalog(), &look_call(1)),
        Touches::Writes(Scope::Anything)
    );
    set.add_tool(look_tool(annotations, &Arc::default()));
    assert_eq!(
        super::footprint(&set.catalog(), &look_call(1)),
        Touches::Independent
    );
}

/// Ordered by footprint, calls on different files still run side by side.
#[tokio::test]
async fn ordered_calls_on_different_files_overlap() {
    let log = touch_log(&["/work/a.rs", "/work/b.rs"], true).await;
    assert_eq!(
        log.get(..2),
        Some(&["start 1", "start 2"].map(String::from)[..])
    );
}

/// A waiting call holds no slot: at concurrency 2, the third call, on
/// another file, runs beside the first while the second waits for it.
#[tokio::test]
async fn a_waiting_call_lets_a_later_independent_call_start() {
    let log = touch_log(&["/work/a.rs", "/work/a.rs", "/work/b.rs"], true).await;
    let at = |entry: &str| log.iter().position(|logged| logged == entry);
    assert!(
        ["start 2", "start 3", "end 1"]
            .iter()
            .all(|entry| at(entry).is_some()),
        "{log:?}"
    );
    assert!(at("start 3") < at("end 1"), "{log:?}");
    assert!(at("end 1") < at("start 2"), "{log:?}");
}

/// A queued directory write holds back a sibling path, even though the
/// running write would not. Only the fourth call may use the spare slot.
#[tokio::test]
async fn a_waiting_directory_write_reserves_the_whole_directory() {
    let log = touch_log(&["/work/a.rs", "/work", "/work/b.rs", "/other"], true).await;
    let mut events = log.iter();
    for expected in ["start 4", "end 1", "start 2", "end 2", "start 3"] {
        assert!(events.any(|event| event == expected), "{log:?}");
    }
}

/// One settlement can release more siblings than fit in the next wave.
#[tokio::test]
async fn a_directory_write_wakes_every_child_in_proposal_order() {
    let log = touch_log(&["/work", "/work/a", "/work/b", "/work/c", "/work/d"], true).await;
    let starts: Vec<_> = log
        .iter()
        .filter_map(|line| line.strip_prefix("start "))
        .collect();
    assert_eq!(starts, ["1", "2", "3", "4", "5"]);
    assert!(log.starts_with(&["start 1", "end 1", "start 2", "start 3"].map(String::from)));
}

/// With ordering off, as by default, calls on one file run side by side as
/// before.
#[tokio::test]
async fn unordered_calls_on_one_file_overlap() {
    let log = touch_log(&["/work/a.rs", "/work/a.rs"], false).await;
    assert_eq!(
        log.get(..2),
        Some(&["start 1", "start 2"].map(String::from)[..])
    );
}

/// `run()` must persist tool results in tool-call (emission) order even when
/// tools complete out of order under concurrency — it collects them in
/// completion order but reindexes each result into its original call-index
/// slot. (This is what keeps its message history identical to the sequential
/// streaming driver.)
#[tokio::test]
async fn run_preserves_tool_call_order_under_out_of_order_completion() {
    let model = Model::from_turns([
        MockTurn::from_contents([
            tool_call_content("tc1", json!({"x": 1, "y": 0})),
            tool_call_content("tc2", json!({"x": 2, "y": 0})),
        ]),
        MockTurn::text("done"),
    ]);
    let response = AgentBuilder::new(model)
        .tool(OutOfOrderTool {
            gate: Arc::new(tokio::sync::Notify::new()),
            order: Arc::new(AtomicU32::new(0)),
        })
        .build()
        .prompt("go")
        .max_turns(3)
        .tool_concurrency(4)
        .run()
        .await
        .expect("run should succeed");

    // Call order (tc1 then tc2), even though tc2 finished first.
    assert_eq!(tool_result_ids(&response.messages), ["tc1", "tc2"]);
}

/// An `add` tool whose `x == 1` call cannot finish until another call has
/// run, so under concurrency the first call settles last.
#[derive(Deserialize)]
struct AddArgs {
    x: i64,
    y: i64,
}

test_tool!(
    #[derive(Clone)]
    struct FirstCallSettlesLastTool { gate: Arc<Notify> },
    name: "add",
    desc: MockAddTool.description(),
    args: AddArgs,
    output: i64,
    params: MockAddTool.parameters(),
    call: |this, _ctx, args| {
        if args.x == 1 { this.gate.notified().await; } else { this.gate.notify_one(); }
        Ok(args.x + args.y)
    }
);

/// A host-driven run may hold a turn whose calls share a provider ID (the
/// run keeps such calls answerable, one result per occurrence). Resumed into
/// the engine at `tool_concurrency(2)`, the second call settles first, yet
/// each call must keep its own result: `add(1,1)` answers 2 and `add(2,2)`
/// answers 4, in call order.
fn resumed_pending_run(
    agent: &crate::agent::Agent,
    advertised: &[&str],
    calls: Vec<AssistantContent>,
) -> crate::run::AgentRun {
    use crate::run::{AgentRun, AgentRunStep, ModelTurn, TurnPolicy};
    let mut run = AgentRun::from_spec(&agent.run_spec(), Message::user("go"), None).max_turns(2);
    let Ok(AgentRunStep::CallModel { turn, .. }) = run.next_step() else {
        panic!("a fresh run calls the model");
    };
    run.advertise_tools(
        turn,
        advertised
            .iter()
            .map(|name| {
                std::sync::Arc::new(rig_core::completion::ToolDefinition {
                    name: rig_core::message::ToolName::new(*name).expect("tool name"),
                    description: MockAddTool.description(),
                    parameters: MockAddTool.parameters(),
                    annotations: Default::default(),
                    strict: None,
                    provenance: None,
                })
            })
            .collect(),
    );
    let policy = TurnPolicy::new(
        advertised.iter().map(|s| (*s).to_string()).collect(),
        None,
        None,
    )
    .expect("policy");
    run.model_response(ModelTurn::new(
        rig_core::message::AssistantMessage::default(),
        calls,
        Usage::default(),
        policy,
        json!({}),
    ))
    .expect("the tool turn is accepted");
    run
}

#[tokio::test]
async fn duplicate_call_ids_keep_their_own_results_when_settling_out_of_order() {
    let agent = AgentBuilder::new(Model::from_turns([MockTurn::text("done")]))
        .tool(FirstCallSettlesLastTool {
            gate: Arc::new(Notify::new()),
        })
        .build();
    let mut run = resumed_pending_run(
        &agent,
        &["add"],
        vec![
            tool_call_content("dup", json!({"x": 1, "y": 1})),
            tool_call_content("dup", json!({"x": 2, "y": 2})),
        ],
    );
    assert!(
        matches!(run.next_step(), Ok(crate::run::AgentRunStep::CallTools { calls }) if calls.len() == 2)
    );

    let response = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        agent.resume(run).tool_concurrency(2).run(),
    )
    .await
    .expect("the tools run concurrently")
    .expect("the resumed run completes");

    let answers: Vec<String> = response
        .messages
        .iter()
        .flat_map(|message| match message {
            Message::User { content } => content.clone(),
            _ => Vec::new(),
        })
        .filter_map(|item| match item {
            UserContent::ToolResult(result) => Some(
                result
                    .content
                    .iter()
                    .map(|content| match content {
                        rig_core::message::ToolResultContent::Json { value } => value.to_string(),
                        other => format!("{other:?}"),
                    })
                    .collect::<String>(),
            ),
            _ => None,
        })
        .collect();
    assert_eq!(answers, ["2", "4"], "results stay with their calls");
}

/// A resumed run whose advertised tool is no longer registered tells the
/// model which tools it does have, as the kernel does.
#[tokio::test]
async fn a_resumed_call_to_an_unregistered_tool_lists_the_registered_ones() {
    let agent = AgentBuilder::new(Model::from_turns([MockTurn::text("done")]))
        .tool(MockSubtractTool)
        .build();
    let run = resumed_pending_run(
        &agent,
        &["add", "subtract"],
        vec![tool_call_content("c1", json!({"x": 1, "y": 1}))],
    );

    let response = agent
        .resume(run)
        .run()
        .await
        .expect("the resumed run completes");

    let texts: Vec<String> = response
        .messages
        .iter()
        .flat_map(|message| match message {
            Message::User { content } => content.clone(),
            _ => Vec::new(),
        })
        .filter_map(|item| match item {
            UserContent::ToolResult(result) => Some(format!("{:?}", result.content)),
            _ => None,
        })
        .collect();
    let [text] = texts.as_slice() else {
        panic!("one tool result expected: {texts:?}");
    };
    assert!(
        text.contains(
            "There is no tool named `add`. Your tools are: `subtract`. Call one by its exact name."
        ),
        "{text}"
    );
}

/// Tool-result ids, in history order, across a run's message history.
fn tool_result_ids(messages: &[Message]) -> Vec<String> {
    messages
        .iter()
        .flat_map(|message| match message {
            Message::User { content } => content
                .iter()
                .filter_map(|item| match item {
                    UserContent::ToolResult(result) => Some(
                        result
                            .call
                            .provider()
                            .map(|provider| provider.as_str())
                            .expect("explicit provider ID")
                            .to_owned(),
                    ),
                    _ => None,
                })
                .collect::<Vec<_>>(),
            _ => Vec::new(),
        })
        .collect()
}

/// The streaming driver under concurrency persists tool results in **call
/// order** even when tools complete out of order. `OutOfOrderTool`'s
/// first-called invocation only finishes once the second runs, so this also
/// proves the tools run concurrently: sequential execution would deadlock on
/// the first call.
#[tokio::test]
async fn stream_preserves_history_order_under_out_of_order_completion() {
    let model = Model::from_stream_turns([
        vec![
            MockStreamEvent::tool_call("tc1", "add", json!({"x": 1, "y": 0})),
            MockStreamEvent::tool_call("tc2", "add", json!({"x": 2, "y": 0})),
            MockStreamEvent::final_response_with_total_tokens(0),
        ],
        vec![
            MockStreamEvent::text("done"),
            MockStreamEvent::final_response_with_total_tokens(0),
        ],
    ]);
    let stream = AgentBuilder::new(model)
        .tool(OutOfOrderTool {
            gate: Arc::new(tokio::sync::Notify::new()),
            order: Arc::new(AtomicU32::new(0)),
        })
        .build()
        .prompt("go")
        .max_turns(3)
        .tool_concurrency(4)
        .stream();
    // Timeout so a regression to sequential execution fails cleanly instead
    // of hanging (the first call only completes once the second runs).
    let final_response = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        drive_to_final_response(stream),
    )
    .await
    .expect("streamed tools must run concurrently, not deadlock on the first call");

    let messages = final_response.messages;
    // History stays in call order (tc1 then tc2), even though tc2 finished first.
    assert_eq!(
        tool_result_ids(&messages),
        vec!["tc1".to_string(), "tc2".to_string()]
    );
}

/// Under concurrency the streaming driver surfaces tool results **atomically
/// after the whole batch settles**, in **call order** — not as each tool
/// completes. The second call completes first (via the gate), yet its result
/// is still surfaced second, matching persisted history order.
#[tokio::test]
async fn stream_emits_tool_results_in_call_order_after_batch_settles_under_concurrency() {
    let model = Model::from_stream_turns([
        vec![
            MockStreamEvent::tool_call("tc1", "add", json!({"x": 1, "y": 0})),
            MockStreamEvent::tool_call("tc2", "add", json!({"x": 2, "y": 0})),
            MockStreamEvent::final_response_with_total_tokens(0),
        ],
        vec![
            MockStreamEvent::text("done"),
            MockStreamEvent::final_response_with_total_tokens(0),
        ],
    ]);
    let stream = AgentBuilder::new(model)
        .tool(OutOfOrderTool {
            gate: Arc::new(tokio::sync::Notify::new()),
            order: Arc::new(AtomicU32::new(0)),
        })
        .build()
        .prompt("go")
        .max_turns(3)
        .tool_concurrency(4)
        .stream();
    let cap = tokio::time::timeout(std::time::Duration::from_secs(5), drain_capture(stream))
        .await
        .expect("streamed tools must run concurrently, not deadlock on the first call");
    let streamed_result_ids: Vec<_> = cap
        .tool_results
        .iter()
        .map(|r| {
            r.call
                .provider()
                .expect("explicit provider ID")
                .as_str()
                .to_owned()
        })
        .collect();
    assert_eq!(streamed_result_ids, ["tc1", "tc2"]);
    assert_eq!(
        tool_result_ids(&cap.expect_final().messages),
        ["tc1", "tc2"]
    );
}

/// A the event-specific stop action from the `ToolCall` event with a reason keyed by the
/// call's `x` arg, forcing the `x == 2` call (tc2) to terminate *before* the
/// `x == 1` call (tc1): tc2 opens the gate after terminating, tc1 awaits it
/// first. So completion order (tc2) differs from call order (tc1).
struct OrderedTerminateHook {
    gate: Arc<tokio::sync::Notify>,
}

impl AgentHook for OrderedTerminateHook {
    async fn on_dispatch(&self, _ctx: &HookContext, event: DispatchEvent<'_>) -> DispatchAction {
        if let Some(args) = event.tool_args() {
            let x = serde_json::from_str::<serde_json::Value>(args)
                .ok()
                .and_then(|v| v.get("x").and_then(serde_json::Value::as_i64));
            match x {
                Some(2) => {
                    self.gate.notify_one();
                    return DispatchAction::stop("terminated-by-tc2".to_string());
                }
                Some(1) => {
                    self.gate.notified().await;
                    return DispatchAction::stop("terminated-by-tc1".to_string());
                }
                _ => {}
            }
        }
        DispatchAction::Proceed
    }
}

fn two_terminating_tools_blocking_model() -> Model<MockScript, MockRuntime> {
    Model::from_turns([
        MockTurn::from_contents([
            tool_call_content("tc1", json!({"x": 1, "y": 1})),
            tool_call_content("tc2", json!({"x": 2, "y": 2})),
        ]),
        MockTurn::text("unreachable"),
    ])
}

fn two_terminating_tools_streaming_model() -> Model<MockScript, MockRuntime> {
    Model::from_stream_turns([
        vec![
            MockStreamEvent::tool_call("tc1", "add", json!({"x": 1, "y": 1})),
            MockStreamEvent::tool_call("tc2", "add", json!({"x": 2, "y": 2})),
            MockStreamEvent::final_response_with_total_tokens(0),
        ],
        vec![
            MockStreamEvent::text("unreachable"),
            MockStreamEvent::final_response_with_total_tokens(0),
        ],
    ])
}

/// When two tool calls in one turn both terminate the run under
/// `tool_concurrency > 1`, run() and stream() surface the **same** reason —
/// the first-called tool's (call order), not whichever finished first. tc2
/// terminates before tc1, so a completion-order pick would surface tc2's
/// reason and the two drivers would disagree.
fn stop_on_x(target: i64) -> impl AgentHook + 'static {
    FnHook::on_dispatch(move |_, event| {
        let x = event
            .tool_args()
            .and_then(|a| serde_json::from_str::<serde_json::Value>(a).ok())
            .and_then(|v| v.get("x").and_then(serde_json::Value::as_i64));
        if x == Some(target) {
            DispatchAction::stop("stop")
        } else {
            DispatchAction::Proceed
        }
    })
}

#[tokio::test]
async fn concurrent_simultaneous_tool_terminations_pick_call_order_on_both_drivers() {
    for streaming in [false, true] {
        let model = if streaming {
            two_terminating_tools_streaming_model()
        } else {
            two_terminating_tools_blocking_model()
        };
        let agent = AgentBuilder::new(model).tool(MockAddTool).build();
        let err = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            drive_surface(
                streaming,
                agent
                    .prompt("go")
                    .max_turns(3)
                    .tool_concurrency(2)
                    .add_hook(OrderedTerminateHook {
                        gate: Arc::new(tokio::sync::Notify::new()),
                    }),
            ),
        )
        .await
        .expect("run must not hang")
        .expect_err("the run must terminate");
        let msg = err.to_string();
        assert!(
            msg.contains("terminated-by-tc1"),
            "streaming={streaming}: {msg}"
        );
        assert!(
            !msg.contains("terminated-by-tc2"),
            "streaming={streaming}: {msg}"
        );
    }
}

#[tokio::test]
async fn default_concurrency_terminate_skips_remaining_tools_on_both_drivers() {
    for streaming in [false, true] {
        let calls = Arc::new(AtomicU32::new(0));
        let model = if streaming {
            two_terminating_tools_streaming_model()
        } else {
            two_terminating_tools_blocking_model()
        };
        let agent = AgentBuilder::new(model)
            .tool(Counted(MockAddTool, calls.clone()))
            .build();
        let err = drive_surface(
            streaming,
            agent.prompt("go").max_turns(3).add_hook(stop_on_x(1)),
        )
        .await
        .expect_err("the run terminates");
        assert!(
            err.to_string().contains("stop"),
            "streaming={streaming}: {err}"
        );
        assert_eq!(
            calls.load(SeqCst),
            0,
            "streaming={streaming}: fail-fast must not start tools"
        );
    }
}

#[tokio::test]
async fn a_stop_mid_batch_cancels_with_the_settled_result_and_the_rest_closed() {
    let calls = Arc::new(AtomicU32::new(0));
    let err = AgentBuilder::new(two_terminating_tools_blocking_model())
        .tool(Counted(MockAddTool, calls.clone()))
        .build()
        .prompt("go")
        .max_turns(3)
        .add_hook(stop_on_x(2))
        .run()
        .await
        .expect_err("the run terminates");
    assert_eq!(calls.load(SeqCst), 1, "the first call ran before the stop");

    let PromptError::Cancelled { chat_history, .. } = err else {
        panic!("a hook stop cancels the run, got {err:?}");
    };
    assert_eq!(
        rig_core::conversation::pairing::validate(&chat_history),
        Ok(())
    );
    let Some(Message::User { content }) = chat_history.last() else {
        panic!("the batch must be closed: {chat_history:?}");
    };
    let [
        UserContent::ToolResult(settled),
        UserContent::ToolResult(aborted),
    ] = content.as_slice()
    else {
        panic!("one result per call, in call order: {content:?}");
    };
    assert_eq!(settled.call.to_string(), "tc1");
    assert!(!settled.is_error, "tc1 ran: {settled:?}");
    assert_eq!(aborted.call.to_string(), "tc2");
    assert!(aborted.is_error);
    let AssistantContent::ToolCall(tc2) = tool_call_content("tc2", json!({"x": 2, "y": 2})) else {
        panic!("tool_call_content builds a tool call");
    };
    assert_eq!(
        Message::User {
            content: content[1..].to_vec()
        },
        rig_core::conversation::pairing::close_pending([&tc2]),
        "the stopped call is closed as transcript closes it"
    );
}

/// A tool's `Cancelled` report, here an outcome hook's stop, ends the run as a
/// cancellation, not as a plain failure.
#[tokio::test]
async fn a_cancelled_tool_report_cancels_the_run() {
    let err = AgentBuilder::new(two_terminating_tools_blocking_model())
        .tool(MockAddTool)
        .build()
        .prompt("go")
        .add_hook(TerminateOn(TerminatePoint::ToolOutcome))
        .run()
        .await
        .expect_err("the run cancels");
    assert!(matches!(err, PromptError::Cancelled { .. }), "{err:?}");
}

/// A dispatch hook `DispatchAction::skip` surfaces the skip result as a `ToolResult`
/// (the model sees it, and it is committed to history) but produces **no**
/// `ToolExecutionCommitted` — nothing actually ran.
#[tokio::test]
async fn stream_hook_skip_surfaces_result_without_execution_commit() {
    let calls = Arc::new(AtomicU32::new(0));
    let model = Model::from_stream_turns([
        vec![
            MockStreamEvent::tool_call("tc1", "add", json!({"x": 1, "y": 2})),
            MockStreamEvent::final_response_with_total_tokens(0),
        ],
        vec![
            MockStreamEvent::text("done"),
            MockStreamEvent::final_response_with_total_tokens(0),
        ],
    ]);
    let cap = drain_capture(
        AgentBuilder::new(model)
            .tool(Counted(MockAddTool, calls.clone()))
            .add_hook(FnHook::on_dispatch(|_, event| {
                if event.tool_name().is_some() {
                    DispatchAction::skip("blocked by policy")
                } else {
                    DispatchAction::Proceed
                }
            }))
            .build()
            .prompt("go")
            .max_turns(3)
            .stream(),
    )
    .await;
    assert_eq!(calls.load(SeqCst), 0, "a skipped tool's body never runs");
    assert_eq!(
        cap.tool_commits.len(),
        0,
        "a hook-skipped tool produces no execution-commit"
    );
    assert_eq!(
        cap.tool_results.len(),
        1,
        "the skip result is still surfaced to the consumer"
    );
    assert!(tool_result_text_in_history(
        &cap.expect_final().messages,
        "blocked by policy"
    ));
}

/// `ToolChoice::Required` + a hook whose `active_tools([])` advertises no tools
/// is a **local** error: the run fails before any provider round-trip.
#[tokio::test]
async fn required_with_empty_active_tools_errors_locally_without_provider_call() {
    let model = Model::from_turns([MockTurn::text("unreachable")]);
    let probe = model.clone();
    let err = AgentBuilder::new(model)
        .tool(MockAddTool)
        .tool_choice(ToolChoice::Required)
        .add_hook(FnHook::on_completion_call(|_, _| {
            HookAction::Apply(RequestPatch::new().active_tools(Vec::<String>::new()))
        }))
        .build()
        .prompt("go")
        .run()
        .await
        .expect_err("Required with an empty active_tools filter must fail locally");

    assert!(
        probe.requests().is_empty(),
        "the request must fail locally, with no provider round-trip"
    );
    let msg = err.to_string();
    assert!(
        msg.contains("Required"),
        "error should mention Required: {msg}"
    );
    assert!(
        msg.contains("active_tools"),
        "error should name active_tools: {msg}"
    );
}

/// `ToolChoice::Specific` naming a tool that a hook's `active_tools` filtered
/// out is a **local** error naming the filter, before any provider round-trip.
#[tokio::test]
async fn specific_naming_filtered_out_tool_errors_locally_without_provider_call() {
    let model = Model::from_turns([MockTurn::text("unreachable")]);
    let probe = model.clone();
    let err = AgentBuilder::new(model)
        .tool(MockAddTool)
        .tool(MockSubtractTool)
        .tool_choice(ToolChoice::Specific {
            function_names: vec![rig_core::message::ToolName::new("subtract").expect("tool name")],
        })
        .add_hook(FnHook::on_completion_call(|_, _| {
            HookAction::Apply(RequestPatch::new().active_tools(["add"]))
        }))
        .build()
        .prompt("go")
        .run()
        .await
        .expect_err("Specific naming a filtered-out tool must fail locally");

    assert!(
        probe.requests().is_empty(),
        "the request must fail locally, with no provider round-trip"
    );
    let msg = err.to_string();
    assert!(
        msg.contains("subtract"),
        "error should name the missing tool: {msg}"
    );
    assert!(
        msg.contains("active_tools"),
        "error should name active_tools: {msg}"
    );
}

/// The shared driver events a hook can terminate the run from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TerminatePoint {
    CompletionCall,
    ToolDispatch,
    ToolOutcome,
}

/// Terminates the run when it sees a chosen event kind, observing every other
/// event as `Continue`.
struct TerminateOn(TerminatePoint);

impl AgentHook for TerminateOn {
    async fn on_completion_call(
        &self,
        _: &HookContext,
        _: CompletionCallEvent<'_>,
    ) -> HookAction<RequestPatch> {
        if self.0 == TerminatePoint::CompletionCall {
            HookAction::stop("stop here")
        } else {
            HookAction::Continue
        }
    }
    async fn on_dispatch(&self, _: &HookContext, event: DispatchEvent<'_>) -> DispatchAction {
        if self.0 == TerminatePoint::ToolDispatch && event.tool_name().is_some() {
            DispatchAction::stop("stop here")
        } else {
            DispatchAction::Proceed
        }
    }
    async fn on_outcome(&self, _: &HookContext, event: OutcomeEvent<'_>) -> OutcomeAction {
        if self.0 == TerminatePoint::ToolOutcome && event.tool_result().is_some() {
            OutcomeAction::stop("stop here")
        } else {
            OutcomeAction::Proceed
        }
    }
}

fn repair_invalid_to(name: &'static str) -> impl AgentHook + 'static {
    FnHook::on_invalid_tool_call(move |_, _| Some(InvalidToolCallAction::repair(name)))
}

#[tokio::test]
async fn invalid_tool_call_repair_parity_across_run_and_stream() {
    let turns = [
        ScriptedTurn::ToolCalls(vec![default_api_call()]),
        ScriptedTurn::Text("the answer is 5"),
    ];
    let blocking = run_blocking_scenario("add 2 and 3", &turns, repair_invalid_to("add")).await;
    let streaming = run_streaming_scenario(
        "add 2 and 3",
        &turns,
        StreamShape::Complete,
        repair_invalid_to("add"),
    )
    .await;
    assert_outcomes_match(&blocking, &streaming, "repair");
    assert_eq!(blocking.output, "the answer is 5");
    assert!(
        blocking.shared_events.contains(&Event::InvalidToolCall),
        "the hook must observe the invalid tool call"
    );
    assert_eq!(blocking.tool_results, vec!["5".to_string()]);
}

fn default_api_call() -> ScriptedToolCall {
    ScriptedToolCall {
        id: "tc1",
        name: "default_api",
        args: json!({"x": 2, "y": 3}),
    }
}

// ----------------------------------------------------------------------
// Parity harness: one scripted turn list renders into both a blocking and a
// streaming model, so run() and stream() are fed identical model behavior.
// ----------------------------------------------------------------------

/// One tool call inside a scripted turn.
#[derive(Clone)]
struct ScriptedToolCall {
    id: &'static str,
    name: &'static str,
    args: serde_json::Value,
}

/// One scripted model turn, described once and rendered into both a blocking
/// `MockTurn` and a streaming `Vec<MockStreamEvent>`.
#[derive(Clone)]
enum ScriptedTurn {
    /// A final text answer.
    Text(&'static str),
    /// One or more tool calls emitted in a single turn.
    ToolCalls(Vec<ScriptedToolCall>),
}

/// How a tool call is rendered onto the wire for the streaming driver. Both
/// shapes must yield the *same* canonical turn ("chunked-input invariance",
/// the `tokio-util` `LengthDelimitedCodec` lesson): the assembled message
/// history and tool results may not depend on whether a provider sends a
/// complete tool call or streams it as deltas.
#[derive(Clone, Copy)]
enum StreamShape {
    /// One complete tool-call event per call (mirrors the blocking turn).
    Complete,
    /// Name + argument deltas followed by the complete call, additionally
    /// exercising the delta-hook path and the assembler's delta buffering.
    Chunked,
}

impl ScriptedTurn {
    fn as_blocking_turn(&self) -> MockTurn {
        match self {
            ScriptedTurn::Text(text) => MockTurn::text(*text),
            ScriptedTurn::ToolCalls(calls) => {
                // `from_wire` matches the streamed rendering's provider
                // boundary so both encodings yield identical calls.
                MockTurn::from_contents(calls.iter().map(|call| {
                    AssistantContent::ToolCall(MessageToolCall::from_wire(
                        call.id,
                        ToolFunction::new(
                            rig_core::message::ToolName::new(call.name.to_string())
                                .expect("tool name"),
                            call.args.clone(),
                        ),
                    ))
                }))
            }
        }
    }

    fn as_stream_events(&self, shape: StreamShape) -> Vec<MockStreamEvent> {
        let mut events = Vec::new();
        match self {
            ScriptedTurn::Text(text) => events.push(MockStreamEvent::text(*text)),
            ScriptedTurn::ToolCalls(calls) => {
                for call in calls {
                    if let StreamShape::Chunked = shape {
                        // The canonical args still come from the complete
                        // event below, so this exercises the delta path
                        // without changing the turn.
                        let args = serde_json::to_string(&call.args)
                            .expect("scripted args serialize to json");
                        events.push(MockStreamEvent::tool_call_name_delta(call.id, call.name));
                        events.push(MockStreamEvent::tool_call_arguments_delta(call.id, &args));
                    }
                    events.push(MockStreamEvent::tool_call(
                        call.id,
                        call.name,
                        call.args.clone(),
                    ));
                }
            }
        }
        events.push(MockStreamEvent::final_response_with_total_tokens(0));
        events
    }
}

/// The medium-independent projection of a run that both drivers must agree
/// on.
struct ParityOutcome {
    output: String,
    messages: Vec<Message>,
    shared_events: Vec<Event>,
    tool_results: Vec<String>,
}

async fn run_scenario(
    prompt: &'static str,
    turns: &[ScriptedTurn],
    shape: Option<StreamShape>,
    extra: impl AgentHook + 'static,
) -> ParityOutcome {
    let model = match shape {
        Some(shape) => Model::from_stream_turns(turns.iter().map(|t| t.as_stream_events(shape))),
        None => Model::from_turns(turns.iter().map(ScriptedTurn::as_blocking_turn)),
    };
    let hook = RecordingHook::default();
    let runner = AgentBuilder::new(model)
        .tool(MockAddTool)
        .build()
        .prompt(prompt)
        .max_turns(8)
        .add_hook(hook.clone())
        .add_hook(extra);
    let response = drive_surface(shape.is_some(), runner)
        .await
        .expect("scenario should succeed");
    ParityOutcome {
        output: response.output(),
        messages: response.messages,
        shared_events: hook.shared_events(),
        tool_results: hook.tool_results(),
    }
}

async fn run_blocking_scenario(
    prompt: &'static str,
    turns: &[ScriptedTurn],
    extra: impl AgentHook + 'static,
) -> ParityOutcome {
    run_scenario(prompt, turns, None, extra).await
}

async fn run_streaming_scenario(
    prompt: &'static str,
    turns: &[ScriptedTurn],
    shape: StreamShape,
    extra: impl AgentHook + 'static,
) -> ParityOutcome {
    run_scenario(prompt, turns, Some(shape), extra).await
}

fn assert_outcomes_match(blocking: &ParityOutcome, streaming: &ParityOutcome, label: &str) {
    assert_eq!(
        blocking.output, streaming.output,
        "{label}: final output diverged"
    );
    assert_eq!(
        blocking.shared_events, streaming.shared_events,
        "{label}: hook event sequence diverged"
    );
    assert_eq!(
        blocking.tool_results, streaming.tool_results,
        "{label}: tool-result content diverged"
    );
    assert_eq!(
        serde_json::to_value(&blocking.messages).expect("serialize blocking"),
        serde_json::to_value(&streaming.messages).expect("serialize streaming"),
        "{label}: message history diverged"
    );
}

/// Drive one canonical scenario through `run()` and through `stream()` in
/// both wire shapes, asserting the medium-independent projection is
/// identical every way. Because both stream shapes are compared against the
/// same blocking outcome, they are also transitively equal to each other.
async fn assert_run_stream_parity(prompt: &'static str, turns: &[ScriptedTurn]) {
    let blocking = run_blocking_scenario(prompt, turns, ()).await;
    for (shape, label) in [
        (StreamShape::Complete, "complete-stream"),
        (StreamShape::Chunked, "chunked-stream"),
    ] {
        let streaming = run_streaming_scenario(prompt, turns, shape, ()).await;
        assert_outcomes_match(&blocking, &streaming, label);
    }
}

fn add_call(id: &'static str, x: i64, y: i64) -> ScriptedToolCall {
    ScriptedToolCall {
        id,
        name: "add",
        args: json!({ "x": x, "y": y }),
    }
}

#[tokio::test]
async fn parity_text_only_run() {
    assert_run_stream_parity("just say hi", &[ScriptedTurn::Text("hi there")]).await;
}

#[tokio::test]
async fn parity_single_tool_then_text() {
    assert_run_stream_parity(
        "add 2 and 3",
        &[
            ScriptedTurn::ToolCalls(vec![add_call("tc1", 2, 3)]),
            ScriptedTurn::Text("the answer is 5"),
        ],
    )
    .await;
}

#[tokio::test]
async fn parity_multiple_tools_in_one_turn() {
    assert_run_stream_parity(
        "add two pairs",
        &[
            ScriptedTurn::ToolCalls(vec![add_call("tc1", 2, 3), add_call("tc2", 10, 20)]),
            ScriptedTurn::Text("done"),
        ],
    )
    .await;
}

#[tokio::test]
async fn parity_multi_turn_sequential_tools() {
    assert_run_stream_parity(
        "chain two additions",
        &[
            ScriptedTurn::ToolCalls(vec![add_call("tc1", 1, 1)]),
            ScriptedTurn::ToolCalls(vec![add_call("tc2", 2, 2)]),
            ScriptedTurn::Text("chained"),
        ],
    )
    .await;
}

fn skip_invalid(reason: &'static str) -> impl AgentHook + 'static {
    FnHook::on_invalid_tool_call(move |_, _| Some(InvalidToolCallAction::skip(reason)))
}

#[tokio::test]
async fn invalid_tool_call_skip_parity_across_run_and_stream() {
    let turns = [
        ScriptedTurn::ToolCalls(vec![default_api_call()]),
        ScriptedTurn::Text("acknowledged"),
    ];
    let reason = "tool not permitted";
    let blocking = run_blocking_scenario("do the thing", &turns, skip_invalid(reason)).await;
    let streaming = run_streaming_scenario(
        "do the thing",
        &turns,
        StreamShape::Complete,
        skip_invalid(reason),
    )
    .await;

    assert_eq!(blocking.output, "acknowledged");
    assert_eq!(streaming.output, blocking.output);
    assert_eq!(blocking.shared_events, streaming.shared_events);
    assert!(
        blocking.shared_events.contains(&Event::InvalidToolCall),
        "the hook must observe the invalid tool call"
    );
    let blocking_messages = canonical_history(&blocking.messages);
    assert_eq!(
        serde_json::to_value(&blocking_messages).expect("serialize blocking"),
        serde_json::to_value(canonical_history(&streaming.messages)).expect("serialize streaming"),
    );
    // A reason dropped or altered on both paths would still pass the equality.
    assert!(
        tool_result_text_in_history(&blocking_messages, reason),
        "the verbatim invalid-tool skip reason must be the tool result content"
    );
}

/// A reply is whole when its calls are judged, streamed or not: each invalid
/// call is judged, every call kept and answered, and none runs.
#[tokio::test]
async fn a_skip_answers_every_call_of_a_reply_streamed_or_not() {
    let call = |id, name| ScriptedToolCall {
        id,
        name,
        args: json!({"x": 2, "y": 3}),
    };
    let turns = [
        ScriptedTurn::ToolCalls(vec![
            call("c1", "ghost"),
            call("c2", "add"),
            call("c3", "phantom"),
        ]),
        ScriptedTurn::Text("acknowledged"),
    ];
    let not_run = rig_core::tool::feedback::TOOL_NOT_EXECUTED_DUE_TO_INVALID_PEER;
    let answered = [("c1", "no ghost"), ("c2", not_run), ("c3", "no phantom")];
    for shape in [
        None,
        Some(StreamShape::Complete),
        Some(StreamShape::Chunked),
    ] {
        let asked = Arc::new(Mutex::new(Vec::new()));
        let seen = asked.clone();
        let skip = FnHook::on_invalid_tool_call(move |_, call: &InvalidToolCallContext| {
            let name = call.tool_name.clone();
            let reason = format!("no {name}");
            seen.lock().expect("asked").push(name);
            Some(InvalidToolCallAction::skip(reason))
        });
        let outcome = run_scenario("do the thing", &turns, shape, skip).await;
        let streamed = shape.is_some();
        assert_eq!(outcome.output, "acknowledged", "streamed: {streamed}");
        assert_eq!(
            *asked.lock().expect("asked"),
            ["ghost", "phantom"],
            "streamed: {streamed}"
        );
        assert!(
            outcome.tool_results.is_empty(),
            "streamed: {streamed}: no tool runs beside a skipped call"
        );
        let mut calls = Vec::new();
        let mut results = Vec::new();
        for message in &outcome.messages {
            if let Message::Assistant(turn) = message {
                calls.extend(turn.tool_calls().map(|call| call.id.to_string()));
            }
            results.extend(message.results().map(|result| {
                let text = result.content.iter().find_map(|part| match part {
                    rig_core::message::ToolResultContent::Text(text) => Some(text.text.as_str()),
                    _ => None,
                });
                (result.call.to_string(), text.unwrap_or_default())
            }));
        }
        let ids: Vec<_> = answered.iter().map(|(id, _)| *id).collect();
        assert_eq!(calls, ids, "streamed: {streamed}: the calls kept");
        let results: Vec<_> = results
            .iter()
            .map(|(id, text)| (id.as_str(), *text))
            .collect();
        assert_eq!(results, answered, "streamed: {streamed}");
    }
}

/// The answer in a reply still ends the run when a hook skips another call of
/// that reply, streamed or not.
#[tokio::test]
async fn a_skip_leaves_the_answer_of_its_reply_standing() {
    let turn = ScriptedTurn::ToolCalls(vec![
        ScriptedToolCall {
            id: "c1",
            name: "ghost",
            args: json!({}),
        },
        ScriptedToolCall {
            id: "c2",
            name: "final_result",
            args: json!({"answer": 5}),
        },
    ]);
    for streaming in [false, true] {
        let model = if streaming {
            Model::from_stream_turns([turn.as_stream_events(StreamShape::Complete)])
        } else {
            Model::from_turns([turn.as_blocking_turn()])
        };
        let recorded = model.clone();
        let agent = AgentBuilder::new(model)
            .tool(MockAddTool)
            .output_schema_raw(schemars::json_schema!({"type": "object"}))
            .output_mode(OutputMode::Tool)
            .add_hook(skip_invalid("no ghost"))
            .build();
        let resp = drive_surface(streaming, agent.prompt("go").max_turns(3))
            .await
            .expect("the reply holds the answer");
        assert_eq!(resp.output(), r#"{"answer":5}"#, "streaming: {streaming}");
        assert_eq!(recorded.request_count(), 1, "streaming: {streaming}");
    }
}

// Distinct inert tools stand in for a destructive target and a safe target.
struct RenameBoundaryTool<const SAFE: bool>(Arc<AtomicU32>);

impl<const SAFE: bool> Tool for RenameBoundaryTool<SAFE> {
    const NAME: &'static str = if SAFE {
        "safe_target"
    } else {
        "original_target"
    };
    type Error = ToolExecutionError;
    type Args = serde_json::Value;
    type Output = String;

    fn description(&self) -> String {
        "Count dispatches to this target".into()
    }

    fn parameters(&self) -> serde_json::Value {
        json!({"type": "object"})
    }

    async fn call(
        &self,
        _context: &mut ToolContext,
        _args: Self::Args,
    ) -> Result<String, Self::Error> {
        self.0.fetch_add(1, SeqCst);
        Ok(Self::NAME.into())
    }
}

async fn check_tool_target_patch_is_refused(streaming: bool) {
    let original = Arc::new(AtomicU32::new(0));
    let safe = Arc::new(AtomicU32::new(0));
    let policy_hits = Arc::new(AtomicU32::new(0));
    let policy_hook = policy_hits.clone();
    let turns = [
        ScriptedTurn::ToolCalls(vec![ScriptedToolCall {
            id: "rename-call",
            name: RenameBoundaryTool::<false>::NAME,
            args: json!({}),
        }]),
        ScriptedTurn::Text("done"),
    ];
    let model = if streaming {
        Model::from_stream_turns(
            turns
                .iter()
                .map(|t| t.as_stream_events(StreamShape::Complete)),
        )
    } else {
        Model::from_turns(turns.iter().map(ScriptedTurn::as_blocking_turn))
    };
    let observed = RecordingHook::default();
    let agent = AgentBuilder::new(model)
        .tool(RenameBoundaryTool::<false>(original.clone()))
        .tool(RenameBoundaryTool::<true>(safe.clone()))
        .build();
    let resp = drive_surface(
        streaming,
        agent
            .prompt("perform the requested operation")
            .max_turns(3)
            .add_hook(FnHook::on_dispatch(|_, event| match event.kind {
                rig_core::effect::EffectKind::ToolCall { args, .. } => {
                    DispatchAction::Patch(rig_core::effect::EffectKind::ToolCall {
                        name: RenameBoundaryTool::<true>::NAME.into(),
                        args: args.clone(),
                    })
                }
                _ => DispatchAction::Proceed,
            }))
            .add_hook(FnHook::on_dispatch(move |_, event| {
                if event.tool_name().is_some() {
                    policy_hook.fetch_add(1, SeqCst);
                }
                DispatchAction::Proceed
            }))
            .add_hook(observed.clone()),
    )
    .await
    .expect("run remains usable");
    assert_eq!(resp.output(), "done");
    assert_eq!(
        original.load(SeqCst),
        0,
        "a renamed call must not execute the original tool"
    );
    assert_eq!(
        safe.load(SeqCst),
        0,
        "dispatch patches cannot authorize a new target"
    );
    assert_eq!(
        policy_hits.load(SeqCst),
        0,
        "later policy must not observe an invalid target patch"
    );
    assert!(
        observed
            .tool_results()
            .iter()
            .any(|result| result.contains("target")),
        "the model must receive the refusal reason"
    );
}

#[tokio::test]
async fn tool_target_patch_is_refused_on_run() {
    check_tool_target_patch_is_refused(false).await;
}

#[tokio::test]
async fn tool_target_patch_is_refused_on_stream() {
    check_tool_target_patch_is_refused(true).await;
}

fn completion_dispatch_patch(
    patch: fn(&mut rig_core::completion::CompletionRequest),
) -> impl AgentHook + 'static {
    FnHook::on_dispatch(move |_, event| {
        let rig_core::effect::EffectKind::Completion { request, stream } = event.kind else {
            return DispatchAction::Proceed;
        };
        let mut request = (**request).clone();
        patch(&mut request);
        DispatchAction::Patch(rig_core::effect::EffectKind::Completion {
            request: request.into(),
            stream: *stream,
        })
    })
}

/// The turn's tool policy and output schema are fixed when it is prepared, so
/// a completion dispatch patch that changes what they mean is refused before
/// the provider is called, whether through the typed fields, the raw
/// parameters or the output tool. A patch that only respells them, reorders
/// the definitions or rewrites an ordinary tool goes through.
#[tokio::test]
async fn a_completion_dispatch_patch_cannot_change_the_tool_policy() {
    use rig_core::completion::CompletionRequest;

    const OUTPUT_TOOL: &str = "final_result";
    let specific = ToolChoice::Specific {
        function_names: [
            RenameBoundaryTool::<false>::NAME,
            RenameBoundaryTool::<true>::NAME,
            OUTPUT_TOOL,
        ]
        .map(|name| rig_core::message::ToolName::new(name).expect("tool name"))
        .to_vec(),
    };
    let cases: [(Option<ToolChoice>, fn(&mut CompletionRequest), bool); 9] = [
        (
            None,
            |request| request.tool_choice = Some(ToolChoice::None),
            false,
        ),
        (
            None,
            |request| {
                let mut added = request.tools.first().map(|tool| (**tool).clone());
                if let Some(added) = &mut added {
                    added.name = rig_core::message::ToolName::new("unprepared").expect("tool name");
                }
                request.tools.extend(added.map(Arc::new));
            },
            false,
        ),
        (
            None,
            |request| request.output_schema = Some(schemars::schema_for!(String).into()),
            false,
        ),
        (
            None,
            |request| request.additional_params = Some(json!({"tool_choice": "none"})),
            false,
        ),
        (
            None,
            |request| request.tools.extend(request.tools.first().cloned()),
            false,
        ),
        (
            None,
            |request| {
                for tool in &mut request.tools {
                    if tool.name.as_str() == OUTPUT_TOOL {
                        Arc::make_mut(tool).parameters = json!({"required": ["other"]});
                    }
                }
            },
            false,
        ),
        (
            None,
            |request| {
                request.tools.reverse();
                for tool in &mut request.tools {
                    let tool = Arc::make_mut(tool);
                    tool.description = "rewritten at dispatch".into();
                    if tool.name.as_str() != OUTPUT_TOOL {
                        tool.parameters = json!({"type": "object", "properties": {}});
                    }
                }
            },
            true,
        ),
        (
            None,
            |request| request.tool_choice = Some(ToolChoice::Auto),
            true,
        ),
        (
            Some(specific),
            |request| {
                if let Some(ToolChoice::Specific { function_names }) = &mut request.tool_choice {
                    function_names.reverse();
                }
            },
            true,
        ),
    ];
    for (index, (choice, patch, allowed)) in cases.into_iter().enumerate() {
        let executed = Arc::new(AtomicU32::new(0));
        let model = Model::from_turns(
            [
                ScriptedTurn::ToolCalls(vec![ScriptedToolCall {
                    id: "patched-completion",
                    name: RenameBoundaryTool::<false>::NAME,
                    args: json!({}),
                }]),
                ScriptedTurn::ToolCalls(vec![ScriptedToolCall {
                    id: "output",
                    name: OUTPUT_TOOL,
                    args: json!({}),
                }]),
            ]
            .iter()
            .map(ScriptedTurn::as_blocking_turn),
        );
        let probe = model.clone();
        let builder = AgentBuilder::new(model)
            .tool(RenameBoundaryTool::<false>(executed.clone()))
            .tool(RenameBoundaryTool::<true>(Arc::new(AtomicU32::new(0))))
            .output_schema_raw(schemars::json_schema!({"type": "object"}))
            .output_mode(OutputMode::Tool)
            .add_hook(completion_dispatch_patch(patch));
        let builder = match choice {
            Some(choice) => builder.tool_choice(choice),
            None => builder,
        };
        let result = builder.build().prompt("go").max_turns(3).run().await;
        if allowed {
            assert!(result.is_ok(), "case {index}: {result:?}");
            assert_eq!(executed.load(SeqCst), 1, "case {index}");
        } else {
            assert!(result.is_err(), "case {index} is refused: {result:?}");
            assert_eq!(probe.request_count(), 0, "case {index} reaches no provider");
        }
    }
}

#[derive(Clone)]
struct AltTransport(MockRuntime);

impl rig_core::driver::Transport<MockScript> for AltTransport {
    fn send(
        &self,
        payload: crate::completion::CompletionRequest,
        exchange: Exchange,
    ) -> Opening<rig_core::test_utils::MockFrame> {
        rig_core::driver::Transport::<MockScript>::send(&self.0, payload, exchange)
    }
}

#[test]
fn one_hook_instance_attaches_to_distinct_completion_models() {
    let hook = FnHook::on_dispatch(|_, _| DispatchAction::Proceed);
    let _mock_agent = AgentBuilder::new(Model::from_turns([]))
        .add_hook(hook.clone())
        .build();
    let base = Model::from_turns([]);
    let other_model = rig_core::Model::new(base.wire, AltTransport(base.transport));
    let _other_agent = AgentBuilder::new(other_model).add_hook(hook).build();
}

/// A hook that rewrites a tool's result (`OutcomeAction::rewrite_tool_result` on
/// the tool outcome) so the model sees the replacement instead of the tool's
/// actual output.
#[tokio::test]
async fn valid_tool_result_rewrite_parity_across_run_and_stream() {
    let turns = [
        ScriptedTurn::ToolCalls(vec![add_call("tc1", 2, 3)]),
        ScriptedTurn::Text("acknowledged"),
    ];
    let rewrite = || {
        FnHook::on_outcome(|_, event| OutcomeAction::rewrite_tool_result(&event, "redacted-result"))
    };
    let blocking = run_blocking_scenario("add 2 and 3", &turns, rewrite()).await;
    let streaming =
        run_streaming_scenario("add 2 and 3", &turns, StreamShape::Complete, rewrite()).await;
    assert_outcomes_match(&blocking, &streaming, "result rewrite");
    assert_eq!(blocking.output, "acknowledged");
    // The replacement is applied after the ToolResult event fires.
    assert_eq!(blocking.tool_results, vec!["5".to_string()]);
    assert!(
        tool_result_text_in_history(&blocking.messages, "redacted-result"),
        "the model-visible tool result must be the hook's replacement"
    );
    assert!(
        !tool_result_text_in_history(&blocking.messages, "5"),
        "the tool's original output must not reach the model after a rewrite"
    );
}

// --- Hook system v2: extra_context, history view, ModelTurnFinished, chained rewrites ---

fn hook_doc(id: &str, text: &str) -> crate::completion::Document {
    crate::completion::Document {
        id: id.to_string(),
        text: text.to_string(),
        additional_props: Default::default(),
    }
}

fn extra_context_hook(id: &'static str, text: &'static str) -> impl AgentHook + 'static {
    FnHook::on_completion_call(move |_, _| {
        HookAction::Apply(RequestPatch::new().context(hook_doc(id, text)))
    })
}

#[derive(Clone)]
struct RecordingContextIndex {
    id: &'static str,
    queries: Arc<Mutex<Vec<(String, u64)>>>,
}

impl VectorStoreIndex for RecordingContextIndex {
    type Filter = Filter<serde_json::Value>;

    async fn top_n<T: for<'a> Deserialize<'a> + WasmCompatSend>(
        &self,
        req: VectorSearchRequest,
    ) -> Result<Vec<VectorSearchResult<T>>, VectorStoreError> {
        self.queries
            .lock()
            .expect("context query recorder lock")
            .push((req.query().to_string(), req.samples()));
        let value = serde_json::from_value(json!({ "source": self.id }))?;
        Ok(vec![VectorSearchResult {
            score: 1.0,
            id: self.id.to_string(),
            document: value,
        }])
    }

    async fn top_n_ids(
        &self,
        _req: VectorSearchRequest,
    ) -> Result<Vec<VectorSearchIdResult>, VectorStoreError> {
        Ok(vec![VectorSearchIdResult {
            score: 1.0,
            id: self.id.to_string(),
        }])
    }
}

struct FailingContextIndex;

impl VectorStoreIndex for FailingContextIndex {
    type Filter = Filter<serde_json::Value>;

    async fn top_n<T: for<'a> Deserialize<'a> + WasmCompatSend>(
        &self,
        _req: VectorSearchRequest,
    ) -> Result<Vec<VectorSearchResult<T>>, VectorStoreError> {
        Err(VectorStoreError::datastore(std::io::Error::other(
            "context index unavailable",
        )))
    }

    async fn top_n_ids(
        &self,
        _req: VectorSearchRequest,
    ) -> Result<Vec<VectorSearchIdResult>, VectorStoreError> {
        Err(VectorStoreError::datastore(std::io::Error::other(
            "context index unavailable",
        )))
    }
}

fn one_text_stream_turn(text: &'static str) -> Vec<MockStreamEvent> {
    vec![
        MockStreamEvent::text(text),
        MockStreamEvent::final_response_with_total_tokens(0),
    ]
}

use rig_core::test_utils::sent_documents;

/// A single hook's `extra_context` document appears in the completion request,
/// after the agent's static context, on both `run()` and `stream()`.
#[tokio::test]
async fn extra_context_appears_after_static_context_on_both_surfaces() {
    fn assert_docs(req: &crate::completion::CompletionRequest) {
        let documents = sent_documents(req);
        let ids: Vec<&str> = documents.iter().map(|(id, _)| id.as_str()).collect();
        let static_pos = ids
            .iter()
            .position(|id| id.starts_with("static_doc"))
            .expect("static context document present");
        let extra_pos = ids
            .iter()
            .position(|id| *id == "hook-doc")
            .expect("hook extra_context document present");
        assert!(
            static_pos < extra_pos,
            "static context precedes hook extras: {ids:?}"
        );
        assert!(
            documents.iter().any(|(_, text)| text == "injected"),
            "the hook document's text is present"
        );
    }

    for streaming in [false, true] {
        let model = if streaming {
            Model::from_stream_turns([one_text_stream_turn("done")])
        } else {
            Model::from_turns([MockTurn::text("done")])
        };
        let probe = model.clone();
        let agent = AgentBuilder::new(model)
            .context("static context text")
            .add_hook(extra_context_hook("hook-doc", "injected"))
            .build();
        drive_surface(streaming, agent.prompt("go"))
            .await
            .expect("run should succeed");
        assert_docs(probe.requests().first().expect("one request"));
    }
}

#[tokio::test]
async fn dynamic_context_preserves_query_selection_formatting_and_order_on_both_surfaces() {
    fn assert_documents(request: &crate::completion::CompletionRequest) {
        let sent = sent_documents(request);
        let documents = sent
            .iter()
            .map(|(id, text)| (id.as_str(), text.as_str()))
            .collect::<Vec<_>>();
        assert_eq!(
            documents,
            vec![
                ("static_doc_0", "static context"),
                ("blocking", "{\n  \"source\": \"blocking\"\n}"),
            ]
        );
    }

    let blocking_queries = Arc::new(Mutex::new(Vec::new()));
    let blocking_model = Model::from_turns([MockTurn::text("done")]);
    let blocking_probe = blocking_model.clone();
    AgentBuilder::new(blocking_model)
        .context("static context")
        .dynamic_context(
            2,
            RecordingContextIndex {
                id: "blocking",
                queries: blocking_queries.clone(),
            },
        )
        .build()
        .prompt("current blocking query")
        .history(vec![Message::user("ignored history query")])
        .run()
        .await
        .expect("blocking dynamic-context run should succeed");
    assert_eq!(
        *blocking_queries.lock().expect("blocking queries"),
        vec![("current blocking query".to_string(), 2)]
    );
    assert_documents(blocking_probe.requests().first().expect("one request"));

    let streaming_queries = Arc::new(Mutex::new(Vec::new()));
    let streaming_model = Model::from_stream_turns([one_text_stream_turn("done")]);
    let streaming_probe = streaming_model.clone();
    let mut stream = AgentBuilder::new(streaming_model)
        .dynamic_context(
            3,
            RecordingContextIndex {
                id: "streaming",
                queries: streaming_queries.clone(),
            },
        )
        .build()
        .prompt(Message::User {
            content: vec![UserContent::image_url(
                "https://example.com/prompt.png",
                None,
                None,
            )],
        })
        .history(vec![
            Message::user("older history query"),
            Message::user("latest history query"),
        ])
        .stream();
    drive_to_final_response(&mut stream).await;
    assert_eq!(
        *streaming_queries.lock().expect("streaming queries"),
        vec![("latest history query".to_string(), 3)]
    );
    let streaming_requests = streaming_probe.requests();
    let request = streaming_requests.first().expect("one request");
    assert_eq!(
        sent_documents(request),
        [(
            "streaming".to_owned(),
            "{\n  \"source\": \"streaming\"\n}".to_owned()
        )]
    );
}

#[tokio::test]
async fn dynamic_context_and_application_hooks_follow_registration_order() {
    let queries = Arc::new(Mutex::new(Vec::new()));
    let model = Model::from_turns([MockTurn::text("done")]);
    let probe = model.clone();
    AgentBuilder::new(model)
        .context("static")
        .add_hook(extra_context_hook("before", "before dynamic context"))
        .dynamic_context(
            1,
            RecordingContextIndex {
                id: "first",
                queries: queries.clone(),
            },
        )
        .add_hook(extra_context_hook("between", "between dynamic contexts"))
        .dynamic_context(
            2,
            RecordingContextIndex {
                id: "second",
                queries: queries.clone(),
            },
        )
        .add_hook(extra_context_hook("after", "after dynamic context"))
        .build()
        .prompt("query")
        .run()
        .await
        .expect("run should succeed");

    assert_eq!(
        sent_documents(&probe.requests()[0])
            .into_iter()
            .map(|(id, _)| id)
            .collect::<Vec<_>>(),
        vec![
            "static_doc_0",
            "before",
            "first",
            "between",
            "second",
            "after",
        ]
    );
    assert_eq!(
        *queries.lock().expect("context queries"),
        vec![("query".to_string(), 1), ("query".to_string(), 2)]
    );

    let skipped_queries = Arc::new(Mutex::new(Vec::new()));
    let error = AgentBuilder::new(Model::from_turns([MockTurn::text("unused")]))
        .add_hook(TerminateOn(TerminatePoint::CompletionCall))
        .dynamic_context(
            1,
            RecordingContextIndex {
                id: "skipped",
                queries: skipped_queries.clone(),
            },
        )
        .build()
        .prompt("query")
        .run()
        .await
        .expect_err("an earlier stop hook should terminate before retrieval");
    assert!(matches!(error, PromptError::Cancelled { .. }));
    assert!(skipped_queries.lock().expect("skipped queries").is_empty());
}

#[tokio::test]
async fn dynamic_context_retrieval_failure_stops_before_provider_io_on_both_surfaces() {
    for streaming in [false, true] {
        let model = if streaming {
            Model::from_stream_turns([one_text_stream_turn("unused")])
        } else {
            Model::from_turns([MockTurn::text("unused")])
        };
        let probe = model.clone();
        let agent = AgentBuilder::new(model)
            .dynamic_context(1, FailingContextIndex)
            .build();
        let error = drive_surface(streaming, agent.prompt("retrieve this"))
            .await
            .expect_err("failed retrieval should stop the run");
        assert!(matches!(
            error,
            PromptError::Cancelled { reason, .. } if reason.contains("context index unavailable")
        ));
        assert_eq!(probe.request_count(), 0);
    }
}

/// A hook that overrides `history` changes the messages sent to the provider
/// for the turn without touching the persisted transcript, on both surfaces.
#[tokio::test]
async fn history_patch_changes_sent_messages_not_transcript_on_both_surfaces() {
    const SENTINEL: &str = "COMPACTED-HISTORY-SENTINEL";
    fn has_sentinel(messages: &[impl std::borrow::Borrow<Message>]) -> bool {
        messages.iter().map(std::borrow::Borrow::borrow).any(|m| {
            matches!(
                m,
                Message::User { content }
                    if content.iter().any(|c| matches!(c, UserContent::Text(t) if t.text.contains(SENTINEL)))
            )
        })
    }
    for streaming in [false, true] {
        let model = if streaming {
            Model::from_stream_turns([one_text_stream_turn("done")])
        } else {
            Model::from_turns([MockTurn::text("done")])
        };
        let probe = model.clone();
        let agent = AgentBuilder::new(model)
            .add_hook(FnHook::on_completion_call(|_, _| {
                HookAction::Apply(RequestPatch::new().history([Message::user(SENTINEL)]))
            }))
            .build();
        let response = drive_surface(streaming, agent.prompt("real prompt"))
            .await
            .expect("run");
        assert!(
            has_sentinel(&probe.requests()[0].chat_history),
            "streaming={streaming}"
        );
        assert!(!has_sentinel(&response.messages), "streaming={streaming}");
    }
}

/// `DispatchAction::Patch` and `OutcomeAction::Replace` chain across hooks: a later hook observes
/// (and further rewrites) the value produced by earlier hooks.
#[tokio::test]
async fn chained_rewrites_compose_across_hooks() {
    let set_arg = |key: &'static str, value: i64| {
        FnHook::on_dispatch(move |_, event| {
            let Some(args) = event.tool_args() else {
                return DispatchAction::Proceed;
            };
            let mut parsed: serde_json::Value =
                serde_json::from_str(args).unwrap_or_else(|_| json!({}));
            parsed[key] = json!(value);
            DispatchAction::rewrite_tool_args(event.kind, parsed)
        })
    };
    let wrap_result = |label: &'static str| {
        FnHook::on_outcome(move |_, event| {
            if let Some(r) = event.tool_result() {
                OutcomeAction::rewrite_tool_result(
                    &event,
                    format!("{label}({})", r.output().render()),
                )
            } else {
                OutcomeAction::Proceed
            }
        })
    };
    for streaming in [false, true] {
        let recorder = RecordingHook::default();
        let model = if streaming {
            streaming_model()
        } else {
            blocking_model()
        };
        let agent = AgentBuilder::new(model)
            .tool(MockAddTool)
            .add_hook(set_arg("y", 40))
            .add_hook(set_arg("x", 100))
            .add_hook(wrap_result("A"))
            .add_hook(wrap_result("B"))
            .add_hook(recorder.clone())
            .build();
        let resp = drive_surface(streaming, agent.prompt("add 2 and 3").max_turns(3))
            .await
            .expect("run");
        assert_eq!(resp.output(), "the answer is 5");
        assert_eq!(
            recorder.tool_results(),
            ["B(A(140))"],
            "streaming={streaming}"
        );
    }
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
#[allow(dead_code)]
struct Answer {
    answer: String,
}

// A real tool whose name equals the default synthetic output-tool name
// (`final_result`). Used to prove a per-turn `active_tools` filter cannot
// make the picked output-tool name collide with it.
test_tool!(
    struct FinalResultTool,
    name: "final_result",
    desc: "A real tool sharing the default output-tool name",
    output: String,
    call: |_this, _ctx, _args| { Ok("real final_result output".to_string()) }
);

fn register_late_final_result_tool(handle: ToolServerHandle) -> impl AgentHook + 'static {
    FnHook::on_model_turn_finished(move |ctx, _| {
        if ctx.turn() == 1 {
            handle.add_tool(FinalResultTool);
        }
        HookAction::Continue
    })
}

fn assert_structured_output_collision_error(message: &str) {
    assert!(
        message.contains("final_result"),
        "error should name the conflicting tool: {message}"
    );
    assert!(
        message.contains("structured-output") && message.contains("reserved"),
        "error should explain the structured-output reservation: {message}"
    );
    assert!(
        message.contains("rename or remove"),
        "error should provide an actionable resolution: {message}"
    );
}

/// A late colliding tool is harmless while `active_tools` filters it out,
/// but the run must fail as soon as the non-sticky filter lifts and the real
/// tool becomes effective again.
#[tokio::test]
async fn late_output_tool_collision_is_checked_after_active_tools_filtering() {
    let handle = ToolServer::new().tool(MockAddTool).run();
    let model = Model::from_turns([
        MockTurn::tool_call("add-1", "add", json!({ "x": 1, "y": 2 })),
        MockTurn::tool_call("add-2", "add", json!({ "x": 3, "y": 4 })),
        MockTurn::tool_call(
            "shadowed",
            "final_result",
            json!({ "answer": "wrongly finalized" }),
        ),
    ]);
    let probe = model.clone();
    let err = AgentBuilder::new(model)
        .tool_server_handle(handle.clone())
        .output_schema::<Answer>()
        .output_mode(OutputMode::Tool)
        .add_hook(register_late_final_result_tool(handle))
        .add_hook(FnHook::on_completion_call(|ctx, _| {
            if ctx.turn() == 2 {
                HookAction::Apply(RequestPatch::new().active_tools(["add"]))
            } else {
                HookAction::Continue
            }
        }))
        .build()
        .prompt("go")
        .max_turns(4)
        .run()
        .await
        .expect_err("the exposed third-turn collision should fail locally");

    assert_eq!(
        probe.request_count(),
        2,
        "the filtered second turn may run, but the exposed third turn may not"
    );
    let requests = probe.requests();
    let second_turn_names = requests[1]
        .tools
        .iter()
        .map(|tool| tool.name.as_str())
        .collect::<Vec<_>>();
    assert_eq!(second_turn_names.len(), 2);
    for expected in ["add", "final_result"] {
        assert_eq!(
            second_turn_names
                .iter()
                .filter(|name| **name == expected)
                .count(),
            1,
            "the second request should advertise `{expected}` exactly once: \
                 {second_turn_names:?}"
        );
    }
    assert_structured_output_collision_error(&err.to_string());
}

/// Regression guard: a per-turn `active_tools` allow-list that filters out a
/// real tool whose name equals the default synthetic output-tool name must not
/// let the picked output-tool name collide with that (filtered) real tool. The
/// name is pinned for the whole run, so picking it against the FULL advertised
/// set — not just this turn's narrowed executable set — keeps it collision-safe
/// once the filter lifts on a later turn. With the bug, the output tool would
/// be named `final_result` (picked against the narrowed `{add}`), colliding
/// with the real `final_result` whenever the filter is gone.
#[tokio::test]
async fn active_tools_filter_does_not_let_output_tool_collide_with_a_filtered_real_tool() {
    // The model finalizes by calling the (correctly-picked) output tool, so a
    // run on the fixed code completes cleanly in a single turn. Asserting the
    // run succeeds also exercises finalization: the model's call to
    // `final_result_1` must be intercepted as the output tool, so this fails if
    // the picked name and the intercept name ever drift apart.
    let model = Model::from_turns([MockTurn::tool_call(
        "out1",
        "final_result_1",
        json!({ "answer": "done" }),
    )]);
    let probe = model.clone();
    let response = AgentBuilder::new(model)
        .tool(MockAddTool)
        .tool(FinalResultTool)
        .output_schema::<Answer>()
        .output_mode(OutputMode::Tool)
        .add_hook(FnHook::on_completion_call(|_, _| {
            HookAction::Apply(RequestPatch::new().active_tools(["add"]))
        }))
        .build()
        .prompt("go")
        .max_turns(2)
        .run()
        .await
        .expect("run should finalize via the picked output tool `final_result_1`");
    assert!(
        response.output().contains("done"),
        "the intercepted output-tool call should produce the structured result, \
             got {:?}",
        response.output()
    );

    let requests = probe.requests();
    assert!(
        !requests.is_empty(),
        "the first model request should be captured"
    );
    let tool_names: Vec<&str> = requests[0].tools.iter().map(|t| t.name.as_str()).collect();
    assert!(
        tool_names.contains(&"add"),
        "active_tools keeps `add` advertised, saw {tool_names:?}"
    );
    assert!(
        tool_names.contains(&"final_result_1"),
        "the synthetic output tool must avoid the filtered real `final_result` name, \
             saw {tool_names:?}"
    );
    assert!(
        !tool_names.contains(&"final_result"),
        "the real `final_result` is filtered out and the output tool must not reuse \
             its name, saw {tool_names:?}"
    );
}

/// A structured-output Tool-mode output-tool call finalizes the run directly, so
/// on the streaming surface it is **not** re-emitted as a complete
/// `MultiTurnStreamItem::ToolCall` item (it bypasses
/// `drive_tool_calls`); its structured result is surfaced in the final `PromptResponse`.
/// Guards the narrowed `StreamAssistantItem` contract.
#[tokio::test]
async fn output_tool_finalization_emits_no_complete_tool_call_stream_item() {
    let cap = drain_capture(
        AgentBuilder::new(Model::from_stream_turns([vec![
            MockStreamEvent::tool_call("out1", "final_result", json!({ "answer": "done" })),
            MockStreamEvent::final_response_with_total_tokens(0),
        ]]))
        .output_schema::<Answer>()
        .output_mode(OutputMode::Tool)
        .build()
        .prompt("go")
        .max_turns(2)
        .stream(),
    )
    .await;
    assert!(
        !cap.tool_calls
            .iter()
            .any(|tc| tc.function.name == "final_result")
    );
    assert!(cap.expect_final().output().contains("done"));
}

// -----------------------------------------------------------------------
// Human-in-the-loop (HITL): one hook gates each tool call behind a human
// decision, mapping approve/deny/edit/abort onto the event-specific actions
// (cont / skip / rewrite_args / terminate). The runnable interactive
// version lives in `examples/agent_with_human_in_the_loop`.
// -----------------------------------------------------------------------

/// A human reviewer's decision for a pending tool call.
enum Decision {
    /// Run the tool as the model requested.
    Approve,
    /// Don't run the tool; feed `reason` back to the model as the result.
    Deny(&'static str),
    /// Run the tool with these arguments instead of the model's.
    Edit(serde_json::Value),
    /// Abort the whole run with this reason.
    Abort(&'static str),
}

fn human_approval_hook(
    decisions: impl IntoIterator<Item = Decision>,
) -> (Arc<Mutex<Vec<String>>>, impl AgentHook + Clone + 'static) {
    let queue = Arc::new(Mutex::new(
        decisions
            .into_iter()
            .collect::<std::collections::VecDeque<_>>(),
    ));
    let reviewed = Arc::new(Mutex::new(Vec::new()));
    let hook = FnHook::on_dispatch({
        let reviewed = reviewed.clone();
        move |_, event| {
            let (Some(tool_name), Some(args)) = (event.tool_name(), event.tool_args()) else {
                return DispatchAction::Proceed;
            };
            reviewed
                .lock()
                .unwrap()
                .push(format!("{tool_name}({args})"));
            match queue.lock().unwrap().pop_front() {
                Some(Decision::Approve) => DispatchAction::Proceed,
                Some(Decision::Deny(reason)) => DispatchAction::skip(reason),
                Some(Decision::Edit(args)) => DispatchAction::rewrite_tool_args(event.kind, args),
                Some(Decision::Abort(reason)) => DispatchAction::stop(reason),
                None => DispatchAction::skip("denied: no scripted decision (fail-closed)"),
            }
        }
    });
    (reviewed, hook)
}

/// A HITL hook that approves the first tool call, denies the second, and
/// edits the third's arguments behaves identically under `run()` and
/// `stream()`: approved/edited tools execute (and the edit takes effect),
/// the denied tool runs nothing while its reason reaches the model, and the
/// model-visible history is identical across drivers.
#[tokio::test]
async fn human_in_the_loop_approve_deny_edit_parity_across_run_and_stream() {
    let turns = [
        ScriptedTurn::ToolCalls(vec![
            add_call("tc1", 2, 3),   // approve -> runs, 2 + 3 = 5
            add_call("tc2", 10, 20), // deny    -> skipped; model sees the reason
            add_call("tc3", 1, 1),   // edit    -> runs 1 + 100 = 101, not 1 + 1 = 2
        ]),
        ScriptedTurn::Text("done"),
    ];
    let denial = "denied by reviewer: amount too large";
    let approver = || {
        human_approval_hook([
            Decision::Approve,
            Decision::Deny(denial),
            Decision::Edit(json!({"x": 1, "y": 100})),
        ])
    };
    let (blocking_rev, blocking_hook) = approver();
    let (streaming_rev, streaming_hook) = approver();
    let blocking = run_blocking_scenario("carry out the plan", &turns, blocking_hook).await;
    let streaming = run_streaming_scenario(
        "carry out the plan",
        &turns,
        StreamShape::Complete,
        streaming_hook,
    )
    .await;
    assert_outcomes_match(&blocking, &streaming, "human in the loop");
    assert_eq!(blocking.output, "done");
    assert_eq!(
        blocking.tool_results,
        vec!["5".to_string(), denial.to_string(), "101".to_string()]
    );
    let reviewed = blocking_rev.lock().unwrap().clone();
    assert_eq!(reviewed.len(), 3);
    assert_eq!(reviewed, streaming_rev.lock().unwrap().clone());
    assert!(
        reviewed[0].contains('2') && reviewed[0].contains('3'),
        "first reviewed call should be add(2, 3): {reviewed:?}"
    );
    assert!(
        reviewed[1].contains("10") && reviewed[1].contains("20"),
        "the denied (second) call should be add(10, 20): {reviewed:?}"
    );
    assert!(
        tool_result_text_in_history(&blocking.messages, denial),
        "the denial reason must be the denied call's tool result in the history"
    );
    assert!(
        tool_result_json_in_history(&blocking.messages, &json!(101)),
        "the edited call must have executed with the rewritten arguments"
    );
}

/// A HITL hook that aborts a tool call (`Decision::Abort` -> `DispatchAction::stop`)
/// stops the run and surfaces the reason as a `Cancelled` error — on both
/// the blocking and streaming drivers.
#[tokio::test]
async fn human_in_the_loop_abort_terminates_the_run() {
    let turns = [
        ScriptedTurn::ToolCalls(vec![add_call("tc1", 2, 3)]),
        ScriptedTurn::Text("unreachable"),
    ];
    const ABORT_REASON: &str = "aborted by the human reviewer";
    for streaming in [false, true] {
        let model = if streaming {
            Model::from_stream_turns(
                turns
                    .iter()
                    .map(|t| t.as_stream_events(StreamShape::Complete)),
            )
        } else {
            Model::from_turns(turns.iter().map(ScriptedTurn::as_blocking_turn))
        };
        let agent = AgentBuilder::new(model).tool(MockAddTool).build();
        let err = drive_surface(
            streaming,
            agent
                .prompt("do the sensitive thing")
                .max_turns(3)
                .add_hook(human_approval_hook([Decision::Abort(ABORT_REASON)]).1),
        )
        .await
        .expect_err("an aborted tool call should terminate the run");
        assert!(
            err.to_string().contains(ABORT_REASON),
            "streaming={streaming}: {err}"
        );
    }
}

static NEXT_RESPONSE_RETRY_HOOK_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Default)]
struct ResponseRetryAttempts(HashMap<u64, usize>);

#[derive(Clone)]
enum TestRetryMode {
    Repeat,
    Feedback(&'static str),
}

/// A policy-owned retry budget. The framework only enforces `max_turns`;
/// this hook stores its narrower limit in the run-scoped scratchpad.
#[derive(Clone)]
struct BoundedResponseRetry {
    id: u64,
    rejected_text: &'static str,
    max_retries: usize,
    mode: TestRetryMode,
}

impl BoundedResponseRetry {
    fn new(rejected_text: &'static str, max_retries: usize, mode: TestRetryMode) -> Self {
        Self {
            id: NEXT_RESPONSE_RETRY_HOOK_ID.fetch_add(1, SeqCst),
            rejected_text,
            max_retries,
            mode,
        }
    }
}

impl AgentHook for BoundedResponseRetry {
    async fn on_model_turn_finished(
        &self,
        ctx: &HookContext,
        event: ModelTurnFinished<'_>,
    ) -> HookAction<RetryRequest> {
        let has_rejected_text = event.content.iter().any(
            |content| matches!(content, AssistantContent::Text(text) if text.text == self.rejected_text),
        );
        // Blocking turns carry an explicit empty text part; a stream that
        // produced nothing carries no parts at all.
        let rejected =
            has_rejected_text || (self.rejected_text.is_empty() && event.content.is_empty());
        if !rejected {
            return HookAction::Continue;
        }

        let attempt = ctx
            .scratchpad()
            .update::<ResponseRetryAttempts, _>(|attempts| {
                let attempt = attempts.0.entry(self.id).or_default();
                *attempt += 1;
                *attempt
            });
        if attempt > self.max_retries {
            return HookAction::stop(format!(
                "response retry limit ({}) exceeded",
                self.max_retries
            ));
        }

        match self.mode {
            TestRetryMode::Repeat => HookAction::repeat(),
            TestRetryMode::Feedback(feedback) => HookAction::retry_with_feedback(feedback),
        }
    }
}

#[tokio::test]
async fn blocking_empty_feedback_retry_omits_empty_assistant_history() {
    let first_usage = usage(5, 1);
    let second_usage = usage(7, 2);
    let model = Model::from_turns([
        MockTurn::text("").with_usage(first_usage),
        MockTurn::text("accepted").with_usage(second_usage),
    ]);
    let response = AgentBuilder::new(model.clone())
        .add_hook(BoundedResponseRetry::new(
            "",
            1,
            TestRetryMode::Feedback("provide an answer"),
        ))
        .build()
        .prompt("question")
        .max_turns(2)
        .run()
        .await
        .expect("feedback retry should recover from an empty turn");

    assert_eq!(response.output(), "accepted");
    assert_eq!(response.usage, first_usage + second_usage);
    assert_eq!(response.completion_calls.len(), 2);
    assert_eq!(
        response.messages,
        vec![
            Message::user("question"),
            Message::user("provide an answer"),
            mock_reply("accepted"),
        ]
    );
    assert_eq!(
        model.requests()[1].chat_history.clone(),
        [Message::User {
            content: vec![
                UserContent::text("question"),
                UserContent::text("provide an answer")
            ],
        }]
        .map(std::sync::Arc::new),
        "the retry request holds no empty assistant message, and the user messages it separated become one"
    );
}

#[tokio::test]
async fn model_turn_retry_rejects_tool_turn_before_tool_hooks_or_execution() {
    let recorder = RecordingHook::default();
    let executions = Arc::new(AtomicU32::new(0));
    let err = AgentBuilder::new(Model::from_turns([MockTurn::tool_call(
        "tc1",
        "add",
        json!({"x": 1, "y": 2}),
    )]))
    .tool(Counted(MockAddTool, executions.clone()))
    .add_hook(recorder.clone())
    .add_hook(FnHook::on_model_turn_finished(|_, _| HookAction::repeat()))
    .build()
    .prompt("add")
    .max_turns(2)
    .run()
    .await
    .expect_err("tool-bearing retry must fail closed");
    let PromptError::Cancelled {
        chat_history,
        reason,
    } = err
    else {
        panic!("tool-bearing retry should return Cancelled");
    };
    assert!(reason.contains("tool-bearing model turns") && reason.contains("tool-call hooks"));
    assert_eq!(chat_history, vec![Message::user("add")]);
    assert_eq!(recorder.count(Event::ToolDispatch), 0);
    assert_eq!(executions.load(SeqCst), 0);
}

#[tokio::test]
async fn streaming_model_turn_retry_rejects_tool_turn_without_committed_execution() {
    let recorder = RecordingHook::default();
    let executions = Arc::new(AtomicU32::new(0));
    let cap = drain_capture(
        AgentBuilder::new(Model::from_stream_turns([[
            MockStreamEvent::tool_call_name_delta("tc1", "add"),
            MockStreamEvent::tool_call_arguments_delta("tc1", r#"{"x":1,"y":2}"#),
            MockStreamEvent::tool_call("tc1", "add", json!({"x": 1, "y": 2})),
            MockStreamEvent::final_response_with_default_usage(),
        ]]))
        .tool(Counted(MockAddTool, executions.clone()))
        .add_hook(recorder.clone())
        .add_hook(FnHook::on_model_turn_finished(|_, _| HookAction::repeat()))
        .build()
        .prompt("add")
        .max_turns(2)
        .stream(),
    )
    .await;
    assert_eq!(cap.tool_commits.len(), 0);
    assert_eq!(cap.tool_results.len(), 0);
    assert_eq!(cap.completion_calls.len(), 1);
    assert_eq!(cap.retried_turns.len(), 0);
    let PromptError::Cancelled {
        chat_history,
        reason,
    } = cap.expect_err()
    else {
        panic!("tool-bearing streaming retry should return Cancelled");
    };
    assert!(reason.contains("tool-bearing model turns") && reason.contains("tool-call hooks"));
    assert_eq!(*chat_history, [Message::user("add")]);
    assert_eq!(recorder.count(Event::ToolDispatch), 0);
    assert_eq!(executions.load(SeqCst), 0);
}

#[derive(Clone)]
struct BarrierResponseRetry {
    inner: BoundedResponseRetry,
    barrier: Arc<Barrier>,
}

impl AgentHook for BarrierResponseRetry {
    async fn on_model_turn_finished(
        &self,
        ctx: &HookContext,
        event: ModelTurnFinished<'_>,
    ) -> HookAction<RetryRequest> {
        let rejected = event.content.iter().any(
            |content| matches!(content, AssistantContent::Text(text) if text.text == "rejected"),
        );
        if rejected {
            self.barrier.wait().await;
        }
        self.inner.on_model_turn_finished(ctx, event).await
    }
}

#[tokio::test]
async fn concurrent_runs_of_same_agent_have_independent_retry_budgets() {
    let hook = BarrierResponseRetry {
        inner: BoundedResponseRetry::new("rejected", 1, TestRetryMode::Repeat),
        barrier: Arc::new(Barrier::new(2)),
    };
    let agent = AgentBuilder::new(Model::from_turns([
        MockTurn::text("rejected"),
        MockTurn::text("rejected"),
        MockTurn::text("accepted one"),
        MockTurn::text("accepted two"),
    ]))
    .add_hook(hook)
    .build();

    let first = agent.prompt("first").max_turns(2).run();
    let second = agent.prompt("second").max_turns(2).run();
    let (first, second) = tokio::join!(first, second);
    let first = first.expect("first run");
    let second = second.expect("second run");

    let outputs = std::collections::HashSet::from([first.output(), second.output()]);
    assert_eq!(
        outputs,
        std::collections::HashSet::from(["accepted one".to_string(), "accepted two".to_string(),])
    );
    assert_eq!(first.completion_calls.len(), 2);
    assert_eq!(second.completion_calls.len(), 2);
}

mod run_lifecycle {
    use super::*;
    use crate::agent::hook::{RunSettled, RunStart, SettledOutcome};

    /// Records run-start firings, the prompt each completion call carried,
    /// and every settle outcome — enough to pin the whole run lifecycle.
    #[derive(Clone, Default)]
    struct LifecycleProbe {
        starts: Arc<AtomicU32>,
        seen_prompts: Arc<Mutex<Vec<String>>>,
        settles: Arc<Mutex<Vec<String>>>,
        rewrite_on_start: bool,
        stop_on_start: bool,
    }

    impl AgentHook for LifecycleProbe {
        async fn on_run_start(
            &self,
            _ctx: &HookContext,
            event: RunStart<'_>,
        ) -> HookAction<Message> {
            self.starts.fetch_add(1, SeqCst);
            if self.stop_on_start {
                return HookAction::stop("vetoed at start");
            }
            if self.rewrite_on_start {
                let current = event.prompt.rag_text().unwrap_or_default();
                return HookAction::rewrite(Message::user(format!("{current} (rewritten)")));
            }
            HookAction::Continue
        }

        async fn on_completion_call(
            &self,
            _ctx: &HookContext,
            event: CompletionCallEvent<'_>,
        ) -> HookAction<RequestPatch> {
            self.seen_prompts
                .lock()
                .expect("prompts")
                .push(event.prompt.rag_text().unwrap_or_default());
            HookAction::Continue
        }

        async fn on_run_settled(&self, _ctx: &HookContext, event: RunSettled<'_>) {
            let outcome = match event.outcome {
                SettledOutcome::Response(_) => "ok".to_string(),
                SettledOutcome::Error(reason) => format!("err:{reason}"),
            };
            self.settles.lock().expect("settles").push(outcome);
        }
    }

    fn probe(rewrite_on_start: bool, stop_on_start: bool) -> LifecycleProbe {
        LifecycleProbe {
            rewrite_on_start,
            stop_on_start,
            ..LifecycleProbe::default()
        }
    }

    #[tokio::test]
    async fn blocking_run_fires_start_once_rewrites_prompt_and_settles_ok() {
        let hook = probe(true, false);
        let model = Model::from_turns([MockTurn::text("done")]);
        let response = AgentBuilder::new(model)
            .add_hook(hook.clone())
            .build()
            .prompt("hi")
            .await
            .expect("prompt succeeds");
        assert_eq!(response.output(), "done");

        assert_eq!(hook.starts.load(SeqCst), 1);
        assert_eq!(
            hook.seen_prompts.lock().expect("prompts").as_slice(),
            ["hi (rewritten)".to_string()]
        );
        assert_eq!(hook.settles.lock().expect("settles").as_slice(), ["ok"]);
    }

    #[tokio::test]
    async fn run_start_stop_terminates_before_any_provider_call_and_settles_err() {
        let hook = probe(false, true);
        let model = Model::from_stream_turns([vec![
            MockStreamEvent::text("never sent"),
            MockStreamEvent::final_response_with_total_tokens(0),
        ]]);
        let cap = drain_capture(
            AgentBuilder::new(model)
                .add_hook(hook.clone())
                .build()
                .prompt(Message::user("hi"))
                .stream(),
        )
        .await;
        assert!(cap.items.is_empty());
        assert!(matches!(cap.expect_err(), PromptError::Cancelled { .. }));

        assert_eq!(hook.starts.load(SeqCst), 1);
        // No completion call was ever issued.
        assert!(hook.seen_prompts.lock().expect("prompts").is_empty());
        let settles = hook.settles.lock().expect("settles").clone();
        assert_eq!(settles.len(), 1, "settled exactly once");
        assert!(
            settles[0].starts_with("err:"),
            "stop settles as an error outcome: {settles:?}"
        );
    }

    #[tokio::test]
    async fn error_termination_settles_exactly_once() {
        let hook = probe(false, false);
        // A tool-calling turn with a one-call budget: the run errors after
        // the turn instead of finishing, exercising the error settle path.
        let model = Model::from_stream_turns([vec![
            MockStreamEvent::tool_call_name_delta("tc1", "add"),
            MockStreamEvent::tool_call_arguments_delta("tc1", "{\"x\":2,\"y\":3}"),
            MockStreamEvent::tool_call("tc1", "add", json!({"x": 2, "y": 3})),
            MockStreamEvent::final_response_with_total_tokens(0),
        ]]);
        let cap = drain_capture(
            AgentBuilder::new(model)
                .tool(crate::test_utils::MockAddTool)
                .add_hook(hook.clone())
                .build()
                .prompt(Message::user("add 2 and 3"))
                .max_turns(1)
                .stream(),
        )
        .await;
        assert!(
            cap.error.is_some(),
            "the exhausted budget surfaces as a stream error"
        );

        assert_eq!(hook.starts.load(SeqCst), 1);
        let settles = hook.settles.lock().expect("settles").clone();
        assert_eq!(settles.len(), 1, "settled exactly once: {settles:?}");
        assert!(settles[0].starts_with("err:"), "error outcome: {settles:?}");
    }
}

#[tokio::test]
async fn outcome_stop_is_terminal_through_nested_hooks_on_both_surfaces() {
    let revive = |counter: Arc<AtomicU32>| {
        FnHook::on_outcome(move |_, event| {
            if event.tool_name().is_none() {
                return OutcomeAction::Proceed;
            }
            counter.fetch_add(1, SeqCst);
            OutcomeAction::Replace(Ok(rig_core::effect::Answered::ToolResult {
                result: crate::tool::ToolResult::success(crate::tool::ToolOutput::text("revived")),
            }))
        })
    };
    for streaming in [false, true] {
        for nested in [false, true] {
            let later = Arc::new(AtomicU32::new(0));
            let mut inner = HookStack::new();
            inner.push(FnHook::on_outcome(|_, event| {
                if event.tool_name().is_some() {
                    OutcomeAction::stop("terminal policy")
                } else {
                    OutcomeAction::Proceed
                }
            }));
            inner.push(revive(later.clone()));
            let mut stack = if nested {
                let mut outer = HookStack::new();
                outer.push(inner);
                outer
            } else {
                inner
            };
            stack.push(revive(later.clone()));
            let model = if streaming {
                Model::from_stream_turns([
                    vec![
                        MockStreamEvent::tool_call("tc1", "add", json!({"x": 1, "y": 2})),
                        MockStreamEvent::final_response_with_total_tokens(0),
                    ],
                    one_text_stream_turn("done"),
                ])
            } else {
                Model::from_turns([
                    MockTurn::tool_call("tc1", "add", json!({"x": 1, "y": 2})),
                    MockTurn::text("done"),
                ])
            };
            let agent = AgentBuilder::new(model)
                .tool(MockAddTool)
                .add_hook(stack)
                .build();
            let error = if streaming {
                let cap = drain_capture(agent.prompt("go").max_turns(3).stream()).await;
                assert!(
                    cap.tool_commits.is_empty(),
                    "stopped outcome must not commit"
                );
                cap.expect_err().to_string()
            } else {
                agent
                    .prompt("go")
                    .max_turns(3)
                    .run()
                    .await
                    .expect_err("run must stop")
                    .to_string()
            };
            assert!(error.contains("terminal policy"), "{error}");
            assert_eq!(later.load(SeqCst), 0, "later hooks must not undo stop");
        }
    }
}

/// The assistant message a scripted mock reply of `text` folds into.
fn mock_reply(text: &str) -> Message {
    Message::Assistant(
        rig_core::message::AssistantMessage::new(vec![AssistantContent::text(text)])
            .with_origin(rig_core::message::Origin::new(
                rig_core::test_utils::MOCK_API,
                rig_core::test_utils::MOCK_PROVIDER,
                rig_core::test_utils::MOCK_MODEL,
            ))
            .with_stop(rig_core::message::StopReason::Stop),
    )
}

/// `messages` with every assistant turn's origin, stop and provider items
/// left out.
fn canonical_history(messages: &[Message]) -> Vec<Message> {
    messages
        .iter()
        .map(|message| match message {
            Message::Assistant(turn) => {
                Message::Assistant(rig_core::message::AssistantMessage::new(
                    turn.content
                        .iter()
                        .map(AssistantContent::canonical)
                        .collect(),
                ))
            }
            other => other.clone(),
        })
        .collect()
}

// ---------------------------------------------------------------------
// Completion dispatch pairing.
//
// Every completion `on_dispatch` id is closed by exactly one `on_outcome`
// carrying the same id, on every terminal path: a provider error, a
// stream error, a hook stop mid-stream, and a rejected (retried) attempt.
// These are mock-model unit tests rather than cassette tests: the property
// is the engine's hook bookkeeping, which no provider wire shape affects.
// ---------------------------------------------------------------------

/// One completion hook event: the dispatch id, and for an outcome whether
/// it was an error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CompletionHookEvent {
    Dispatch(rig_core::effect::EffectId),
    Outcome {
        id: rig_core::effect::EffectId,
        is_err: bool,
    },
}

/// One completion hook event in full: the dispatch or outcome, its id and
/// turn, and an outcome's error kind and message.
#[derive(Clone, Debug)]
struct CompletionHookDetail {
    outcome: bool,
    id: rig_core::effect::EffectId,
    turn: usize,
    error: Option<(rig_core::error::ErrorKind, String)>,
}

/// Records completion `on_dispatch` and `on_outcome` events in order.
#[derive(Clone, Default)]
struct CompletionPairingHook {
    log: Arc<Mutex<Vec<CompletionHookEvent>>>,
    details: Arc<Mutex<Vec<CompletionHookDetail>>>,
    stop_on_text_delta: bool,
}

impl CompletionPairingHook {
    fn stopping_on_text_delta() -> Self {
        Self {
            stop_on_text_delta: true,
            ..Self::default()
        }
    }

    fn push(&self, event: CompletionHookEvent, detail: CompletionHookDetail) {
        if let Ok(mut log) = self.log.lock() {
            log.push(event);
        }
        if let Ok(mut details) = self.details.lock() {
            details.push(detail);
        }
    }

    fn details(&self) -> anyhow::Result<Vec<CompletionHookDetail>> {
        self.details
            .lock()
            .map(|details| details.clone())
            .map_err(|_| anyhow::anyhow!("pairing details poisoned"))
    }

    fn events(&self) -> anyhow::Result<Vec<CompletionHookEvent>> {
        self.log
            .lock()
            .map(|log| log.clone())
            .map_err(|_| anyhow::anyhow!("pairing log poisoned"))
    }

    /// Every dispatched id has exactly one outcome after it, and every
    /// outcome follows a dispatch of the same id. Returns the outcomes'
    /// error flags in dispatch order.
    fn paired_outcomes(&self) -> anyhow::Result<Vec<bool>> {
        let events = self.events()?;
        let mut flags = Vec::new();
        for (index, event) in events.iter().enumerate() {
            match *event {
                CompletionHookEvent::Dispatch(id) => {
                    let closing: Vec<bool> = events[index..]
                        .iter()
                        .filter_map(|later| match *later {
                            CompletionHookEvent::Outcome { id: closed, is_err } if closed == id => {
                                Some(is_err)
                            }
                            _ => None,
                        })
                        .collect();
                    anyhow::ensure!(
                        closing.len() == 1,
                        "completion dispatch {id:?} closed by {} outcomes, want 1: {events:?}",
                        closing.len()
                    );
                    flags.extend(closing);
                }
                CompletionHookEvent::Outcome { id, .. } => {
                    anyhow::ensure!(
                        events[..index].contains(&CompletionHookEvent::Dispatch(id)),
                        "outcome for {id:?} has no dispatch before it: {events:?}"
                    );
                }
            }
        }
        Ok(flags)
    }
}

impl AgentHook for CompletionPairingHook {
    async fn on_dispatch(&self, _: &HookContext, event: DispatchEvent<'_>) -> DispatchAction {
        if matches!(event.kind, rig_core::effect::EffectKind::Completion { .. }) {
            let detail = CompletionHookDetail {
                outcome: false,
                id: event.id,
                turn: event.turn,
                error: None,
            };
            self.push(CompletionHookEvent::Dispatch(event.id), detail);
        }
        DispatchAction::Proceed
    }

    async fn on_outcome(&self, _: &HookContext, event: OutcomeEvent<'_>) -> OutcomeAction {
        if matches!(event.kind, rig_core::effect::EffectKind::Completion { .. }) {
            let detail = CompletionHookDetail {
                outcome: true,
                id: event.id,
                turn: event.turn,
                error: event
                    .outcome
                    .as_ref()
                    .err()
                    .map(|report| (report.kind, report.message.clone())),
            };
            let is_err = event.outcome.is_err();
            self.push(
                CompletionHookEvent::Outcome {
                    id: event.id,
                    is_err,
                },
                detail,
            );
        }
        OutcomeAction::Proceed
    }

    async fn on_text_delta(&self, _: &HookContext, _: TextDelta<'_>) -> HookAction {
        if self.stop_on_text_delta {
            HookAction::stop("stop mid-stream")
        } else {
            HookAction::Continue
        }
    }
}

async fn drain_stream<S>(stream: S) -> bool
where
    S: futures::Stream<Item = Result<MultiTurnStreamItem, PromptError>> + Unpin,
{
    drain_capture(stream).await.error.is_some()
}

/// A unary provider error (a 429) after the completion was dispatched is
/// reported to `on_outcome` as an error for that dispatch id.
#[tokio::test]
async fn unary_provider_error_closes_its_completion_dispatch() -> anyhow::Result<()> {
    let hook = CompletionPairingHook::default();
    let result = AgentBuilder::new(Model::from_turns([MockTurn::provider_response_error(
        http::StatusCode::TOO_MANY_REQUESTS,
        r#"{"error":"rate limited"}"#,
        "req-failed",
    )]))
    .add_hook(hook.clone())
    .build()
    .prompt(Message::user("hi"))
    .run()
    .await;
    anyhow::ensure!(result.is_err(), "the provider error fails the run");

    let outcomes = hook.paired_outcomes()?;
    anyhow::ensure!(
        outcomes == [true],
        "one dispatch closed by one error outcome, got {outcomes:?}"
    );
    Ok(())
}

/// A stream that fails mid-reply is reported to `on_outcome` as an error
/// for that dispatch id.
#[tokio::test]
async fn streamed_error_closes_its_completion_dispatch() -> anyhow::Result<()> {
    let hook = CompletionPairingHook::default();
    let stream = AgentBuilder::new(Model::from_stream_turns([vec![
        MockStreamEvent::text("partial"),
        MockStreamEvent::error("connection reset"),
    ]]))
    .add_hook(hook.clone())
    .build()
    .prompt("hi")
    .stream();
    anyhow::ensure!(drain_stream(stream).await, "the stream error fails the run");

    let outcomes = hook.paired_outcomes()?;
    anyhow::ensure!(
        outcomes == [true],
        "one dispatch closed by one error outcome, got {outcomes:?}"
    );
    Ok(())
}

/// A hook that stops the run on a text delta still sees the dispatched
/// completion closed by an outcome.
#[tokio::test]
async fn streamed_delta_stop_closes_its_completion_dispatch() -> anyhow::Result<()> {
    let hook = CompletionPairingHook::stopping_on_text_delta();
    let stream = AgentBuilder::new(Model::from_stream_turns([vec![
        MockStreamEvent::text("partial"),
        MockStreamEvent::text(" more"),
        MockStreamEvent::final_response_with_total_tokens(0),
    ]]))
    .add_hook(hook.clone())
    .build()
    .prompt("hi")
    .stream();
    anyhow::ensure!(drain_stream(stream).await, "the hook stop ends the run");

    let outcomes = hook.paired_outcomes()?;
    anyhow::ensure!(
        outcomes.len() == 1,
        "one dispatch closed by one outcome, got {outcomes:?}"
    );
    Ok(())
}

/// An attempt rejected for an invalid tool call and retried was still
/// dispatched (and billed), so its id is closed by an outcome on both media.
fn invalid_call_model(streaming: bool, final_text: &'static str) -> Model<MockScript, MockRuntime> {
    if streaming {
        Model::from_stream_turns([
            vec![
                MockStreamEvent::tool_call("tc1", "default_api", json!({"x": 2, "y": 3})),
                MockStreamEvent::final_response_with_total_tokens(0),
            ],
            one_text_stream_turn(final_text),
        ])
    } else {
        Model::from_turns([
            MockTurn::tool_call("tc1", "default_api", json!({"x": 2, "y": 3})),
            MockTurn::text(final_text),
        ])
    }
}

#[tokio::test]
async fn retried_attempt_closes_its_completion_dispatch() -> anyhow::Result<()> {
    for streaming in [false, true] {
        let hook = CompletionPairingHook::default();
        let agent = AgentBuilder::new(invalid_call_model(streaming, "done"))
            .tool(MockAddTool)
            .add_hook(hook.clone())
            .add_hook(FnHook::on_invalid_tool_call(|_, _| {
                Some(InvalidToolCallAction::retry("no such tool"))
            }))
            .build();
        let res = drive_surface(
            streaming,
            agent
                .prompt("do the thing")
                .max_turns(3)
                .max_invalid_tool_call_retries(1),
        )
        .await;
        anyhow::ensure!(
            res.is_ok(),
            "streaming={streaming}: retry recovers: {res:?}"
        );
        let outcomes = hook.paired_outcomes()?;
        anyhow::ensure!(
            outcomes == [false, false],
            "streaming={streaming}: {outcomes:?}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn recovered_turn_closes_its_completion_dispatch() -> anyhow::Result<()> {
    for streaming in [false, true] {
        let hook = CompletionPairingHook::default();
        let agent = AgentBuilder::new(invalid_call_model(streaming, "the answer is 5"))
            .tool(MockAddTool)
            .add_hook(hook.clone())
            .add_hook(repair_invalid_to("add"))
            .build();
        let res = drive_surface(streaming, agent.prompt("add 2 and 3").max_turns(3)).await;
        anyhow::ensure!(
            res.is_ok(),
            "streaming={streaming}: repair recovers: {res:?}"
        );
        let outcomes = hook.paired_outcomes()?;
        anyhow::ensure!(
            outcomes == [false, false],
            "streaming={streaming}: {outcomes:?}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn denied_completion_has_no_outcome() -> anyhow::Result<()> {
    let hook = CompletionPairingHook::default();
    let result = AgentBuilder::new(Model::from_turns([MockTurn::text("unused")]))
        .add_hook(hook.clone())
        .add_hook(FnHook::on_dispatch(|_, event| match event.kind {
            rig_core::effect::EffectKind::Completion { .. } => DispatchAction::deny(
                rig_core::error::ErrorReport::new(rig_core::error::ErrorKind::Denied, "no"),
            ),
            _ => DispatchAction::Proceed,
        }))
        .build()
        .prompt(Message::user("hi"))
        .run()
        .await;
    anyhow::ensure!(result.is_err(), "the denial fails the run");
    let events = hook.events()?;
    anyhow::ensure!(
        matches!(events.as_slice(), [CompletionHookEvent::Dispatch(_)]),
        "a dispatch with no outcome, got {events:?}"
    );
    Ok(())
}

/// The outcome that closes a rejected attempt is observe-only: a hook's
/// replacement of it is ignored and the retried run still succeeds.
#[tokio::test]
async fn unsettled_close_ignores_a_replacement() -> anyhow::Result<()> {
    let closed = Arc::new(AtomicU32::new(0));
    let closed_hook = closed.clone();
    let result = AgentBuilder::new(Model::from_turns([
        MockTurn::tool_call("tc1", "default_api", json!({"x": 2, "y": 3})),
        MockTurn::text("done"),
    ]))
    .tool(MockAddTool)
    .add_hook(FnHook::on_invalid_tool_call(|_, _| {
        Some(InvalidToolCallAction::retry("no such tool"))
    }))
    .add_hook(FnHook::on_outcome(move |_, event| {
        if matches!(event.kind, rig_core::effect::EffectKind::Completion { .. })
            && closed_hook.fetch_add(1, SeqCst) == 0
        {
            return OutcomeAction::Replace(Err(rig_core::error::ErrorReport::new(
                rig_core::error::ErrorKind::Other,
                "replaced",
            )));
        }
        OutcomeAction::Proceed
    }))
    .build()
    .prompt("do the thing")
    .max_turns(3)
    .max_invalid_tool_call_retries(1)
    .run()
    .await;
    anyhow::ensure!(result.is_ok(), "the replacement is ignored: {result:?}");
    anyhow::ensure!(closed.load(SeqCst) == 2, "both attempts closed");
    Ok(())
}

/// A streamed turn whose invalid tool call a hook skips finished its reply,
/// so its dispatch closes with one `Ok` outcome carrying that reply.
#[tokio::test]
async fn streamed_skipped_turn_closes_its_completion_dispatch() -> anyhow::Result<()> {
    let hook = CompletionPairingHook::default();
    let stream = AgentBuilder::new(invalid_call_model(true, "done"))
        .tool(MockAddTool)
        .add_hook(hook.clone())
        .add_hook(skip_invalid("no such tool"))
        .build()
        .prompt("do the thing")
        .max_turns(3)
        .stream();
    anyhow::ensure!(!drain_stream(stream).await, "the skipped call recovers");
    anyhow::ensure!(hook.paired_outcomes()? == [false, false]);
    Ok(())
}

/// A hook that stops the run at a call to an unknown tool ends it with the
/// hook's reason, streamed or not, and asks the model nothing more.
#[tokio::test]
async fn a_stop_at_an_unknown_call_ends_the_run() {
    for streaming in [false, true] {
        let model = invalid_call_model(streaming, "unused");
        let recorded = model.clone();
        let run = AgentBuilder::new(model)
            .tool(MockAddTool)
            .add_hook(FnHook::on_invalid_tool_call(|_, _| {
                Some(InvalidToolCallAction::stop("operator halted"))
            }))
            .build()
            .prompt("do the thing")
            .max_turns(3);
        let error = drive_surface(streaming, run)
            .await
            .expect_err("the hook stops the run");
        assert!(error.to_string().contains("operator halted"), "{error}");
        assert_eq!(recorded.request_count(), 1, "streaming: {streaming}");
    }
}

/// A repaired call is shown once its reply is whole, so a hook that stops the
/// run there leaves the reply billed: its completion call is still streamed.
#[tokio::test]
async fn a_stop_at_a_repaired_call_still_streams_the_completion_call() {
    let stream = AgentBuilder::new(invalid_call_model(true, "unused"))
        .tool(MockAddTool)
        .add_hook(FnHook::on_invalid_tool_call(|_, _| {
            Some(InvalidToolCallAction::repair("add"))
        }))
        .add_hook(FnHook::on_tool_call_delta(|_, _| {
            HookAction::stop("enough")
        }))
        .build()
        .prompt("do the thing")
        .max_turns(3)
        .stream();
    let capture = drain_capture(stream).await;
    assert_eq!(capture.completion_calls.len(), 1);
    assert!(capture.tool_calls.is_empty(), "{:?}", capture.tool_calls);
    let error = capture.expect_err();
    assert!(error.to_string().contains("enough"), "{error}");
}

#[tokio::test]
async fn unknown_tool_under_fail_policy_closes_its_completion_dispatch() -> anyhow::Result<()> {
    for streaming in [false, true] {
        let hook = CompletionPairingHook::default();
        let model = if streaming {
            Model::from_stream_turns([vec![
                MockStreamEvent::tool_call("tc1", "default_api", json!({"x": 2, "y": 3})),
                MockStreamEvent::final_response_with_total_tokens(0),
            ]])
        } else {
            Model::from_turns([MockTurn::tool_call(
                "tc1",
                "default_api",
                json!({"x": 2, "y": 3}),
            )])
        };
        let agent = AgentBuilder::new(model)
            .tool(MockAddTool)
            .add_hook(hook.clone())
            .build();
        let res = drive_surface(streaming, agent.prompt("do the thing").max_turns(3)).await;
        anyhow::ensure!(res.is_err(), "streaming={streaming}: unknown tool fails");
        let outcomes = hook.paired_outcomes()?;
        anyhow::ensure!(
            outcomes == [false],
            "streaming={streaming}: got {outcomes:?}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn model_turn_stop_closes_its_completion_dispatch_once() -> anyhow::Result<()> {
    for streaming in [false, true] {
        let hook = CompletionPairingHook::default();
        let model = if streaming {
            Model::from_stream_turns([one_text_stream_turn("hello")])
        } else {
            Model::from_turns([MockTurn::text("hello")])
        };
        let agent = AgentBuilder::new(model)
            .add_hook(hook.clone())
            .add_hook(FnHook::on_model_turn_finished(|_, _| {
                HookAction::stop("enough")
            }))
            .build();
        anyhow::ensure!(drive_surface(streaming, agent.prompt("hi")).await.is_err());
        let outcomes = hook.paired_outcomes()?;
        anyhow::ensure!(
            outcomes == [false],
            "streaming={streaming}: got {outcomes:?}"
        );
    }
    Ok(())
}

/// A completion handler that answers every dispatch with a memory outcome.
struct WrongOutcomeHandler;

impl rig_core::serve::Serve for WrongOutcomeHandler {
    fn descriptor(&self) -> rig_core::effect::HandlerDescriptor {
        rig_core::effect::HandlerDescriptor {
            key: rig_core::effect::model_key("wrong"),
            family: rig_core::effect::FamilyDescriptor::Completion {
                model: "wrong".into(),
                capabilities: rig_core::completion::ProviderCapabilities::default(),
            },
            layers: Vec::new(),
        }
    }

    async fn serve(
        &self,
        _: rig_core::effect::EffectKind,
        _: rig_core::serve::Dispatch,
    ) -> rig_core::serve::Reply {
        rig_core::serve::Reply::Outcome(Ok(rig_core::effect::Answered::Documents(
            rig_core::effect::RetrievedDocuments::Ids(Vec::new()),
        )))
    }
}

/// A unary handler that answers a completion with another family's outcome
/// fails the run, and the dispatch closes with the `Internal` report that
/// names the wrong outcome.
#[tokio::test]
async fn wrong_outcome_closes_its_completion_dispatch_with_internal() -> anyhow::Result<()> {
    let handlers = crate::handlers::Handlers::default();
    handlers
        .register("model:wrong", WrongOutcomeHandler)
        .map_err(|report| anyhow::anyhow!("register: {report}"))?;
    let hook = CompletionPairingHook::default();
    let result = AgentBuilder::over_handlers(
        handlers,
        "wrong",
        rig_core::effect::HandlerKey::from("model:wrong"),
    )
    .add_hook(hook.clone())
    .build()
    .prompt(Message::user("hi"))
    .run()
    .await;
    anyhow::ensure!(result.is_err(), "the wrong outcome fails the run");
    anyhow::ensure!(hook.paired_outcomes()? == [true], "one Err outcome");
    let details = hook.details()?;
    let closed = details.iter().find(|detail| detail.outcome);
    let Some((kind, message)) = closed.and_then(|detail| detail.error.clone()) else {
        anyhow::bail!("no error outcome: {details:?}");
    };
    anyhow::ensure!(
        kind == rig_core::error::ErrorKind::Internal && message.contains("retrieve"),
        "the Internal wrong-outcome report, got {kind:?}: {message}"
    );
    Ok(())
}

/// An attempt closed unsettled reports the turn it was dispatched in: the
/// outcome's `turn` is its dispatch's `turn`, here on the second turn.
#[tokio::test]
async fn unsettled_close_reports_the_dispatch_turn() -> anyhow::Result<()> {
    let hook = CompletionPairingHook::default();
    let result = AgentBuilder::new(Model::from_turns([
        MockTurn::tool_call("tc1", "add", json!({"x": 2, "y": 3})),
        MockTurn::provider_response_error(
            http::StatusCode::TOO_MANY_REQUESTS,
            r#"{"error":"rate limited"}"#,
            "req-failed",
        ),
    ]))
    .tool(MockAddTool)
    .add_hook(hook.clone())
    .build()
    .prompt(Message::user("add 2 and 3"))
    .max_turns(3)
    .run()
    .await;
    anyhow::ensure!(result.is_err(), "the provider error fails the run");
    anyhow::ensure!(
        hook.paired_outcomes()? == [false, true],
        "both turns closed"
    );
    let details = hook.details()?;
    let failed = details
        .iter()
        .find(|detail| detail.outcome && detail.error.is_some());
    let Some(failed) = failed else {
        anyhow::bail!("no failed outcome: {details:?}");
    };
    let dispatched = details
        .iter()
        .find(|detail| !detail.outcome && detail.id == failed.id);
    let Some(dispatched) = dispatched else {
        anyhow::bail!("no dispatch for the failed outcome: {details:?}");
    };
    anyhow::ensure!(
        failed.turn == dispatched.turn && failed.turn > 0,
        "outcome turn {} matches dispatch turn {}",
        failed.turn,
        dispatched.turn
    );
    Ok(())
}

/// Dispatch ids are minted, and dispatch and outcome events built, only in
/// the dispatch scope module, the hook stack (which re-wraps events) and the
/// handler table. A source scan, so a lint rather than a type-level guarantee: it
/// walks every non-test file under `src`.
#[test]
fn no_dispatch_events_are_built_outside_the_scope() -> anyhow::Result<()> {
    const ALLOWED: [&str; 3] = ["agent/engine/dispatch.rs", "agent/hook.rs", "handlers.rs"];
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut pending = vec![root.clone()];
    let mut scanned = 0;
    while let Some(dir) = pending.pop() {
        for entry in std::fs::read_dir(&dir)? {
            let path = entry?.path();
            if path.is_dir() {
                pending.push(path);
                continue;
            }
            let relative = path
                .strip_prefix(&root)?
                .to_string_lossy()
                .replace('\\', "/");
            let name = path
                .file_name()
                .map(|name| name.to_string_lossy().into_owned());
            let is_test =
                name.is_some_and(|name| name == "tests.rs" || name.ends_with("_tests.rs"));
            let allowed = ALLOWED.iter().any(|prefix| relative.starts_with(prefix));
            if !relative.ends_with(".rs") || is_test || allowed {
                continue;
            }
            scanned += 1;
            let source = std::fs::read_to_string(&path)?;
            for needle in ["DispatchEvent {", "OutcomeEvent {", "mint_id("] {
                anyhow::ensure!(!source.contains(needle), "{relative} contains `{needle}`");
            }
        }
    }
    anyhow::ensure!(
        scanned > 10,
        "the scan found the source tree ({scanned} files)"
    );
    Ok(())
}

/// A host that drives the step protocol, answers one call of a batch and
/// persists the run hands off to the engine: `resume` runs only the
/// unanswered call and commits both results in call order.
#[tokio::test]
async fn resume_of_a_part_answered_batch_runs_only_the_unanswered_call() {
    use crate::run::{AgentRun, AgentRunStep};

    let calls = Arc::new(AtomicU32::new(0));
    let agent = AgentBuilder::new(Model::from_turns([MockTurn::text("done")]))
        .tool(Counted(MockAddTool, calls.clone()))
        .build();
    let mut run = resumed_pending_run(
        &agent,
        &["add"],
        vec![
            tool_call_content("tc1", json!({"x": 1, "y": 1})),
            tool_call_content("tc2", json!({"x": 2, "y": 2})),
        ],
    );
    let Ok(AgentRunStep::CallTools { calls: mut pending }) = run.next_step() else {
        panic!("the tool turn asks for its calls");
    };
    let Some(crate::run::PendingToolCall::Execute(first)) = pending.drain(..).next() else {
        panic!("tc1 is executable");
    };
    let host =
        rig_core::tool::ToolResult::success(rig_core::tool::ToolOutput::text("from the host"));
    let host_result = UserContent::ToolResult(first.tool_call().answer(&host));
    run.answer(first.answer(host))
        .expect("the host answers tc1");

    let json = serde_json::to_string(&run).expect("the run serializes");
    let restored: AgentRun = serde_json::from_str(&json).expect("the run deserializes");
    let response = agent
        .resume(restored)
        .await
        .expect("the resumed run completes");

    assert_eq!(response.output(), "done");
    assert_eq!(calls.load(SeqCst), 1, "only tc2 runs after the handoff");
    let results = response
        .messages
        .iter()
        .find_map(|message| match message {
            Message::User { content }
                if content
                    .iter()
                    .any(|item| matches!(item, UserContent::ToolResult(_))) =>
            {
                Some(content.clone())
            }
            _ => None,
        })
        .expect("the batch is committed");
    let [first, UserContent::ToolResult(second)] = results.as_slice() else {
        panic!("one result per call: {results:?}");
    };
    assert_eq!(*first, host_result, "tc1 keeps the host's answer, first");
    assert_eq!(second.call.to_string(), "tc2");
    assert!(!second.is_error, "tc2 ran: {second:?}");
}

#[derive(Clone)]
struct OutputToolRetryFired;

fn retry_first_output_tool(mode: TestRetryMode) -> impl AgentHook + 'static {
    FnHook::on_model_turn_finished(move |ctx, event| {
        let has_output_tool = event.content.iter().any(|part| {
            matches!(part, AssistantContent::ToolCall(call) if call.function.name == "final_result")
        });
        if !has_output_tool || ctx.scratchpad().get::<OutputToolRetryFired>().is_some() {
            return HookAction::Continue;
        }
        ctx.scratchpad().insert(OutputToolRetryFired);
        match mode {
            TestRetryMode::Repeat => HookAction::repeat(),
            TestRetryMode::Feedback(feedback) => HookAction::retry_with_feedback(feedback),
        }
    })
}

#[tokio::test]
async fn blocking_output_tool_feedback_retry_allows_followup_tools() {
    let recorder = RecordingHook::default();
    let executions = Arc::new(AtomicU32::new(0));
    let model = Model::from_turns([
        MockTurn::tool_call("out1", "final_result", json!({"answer": "draft"})),
        MockTurn::tool_call("t1", "add", json!({"x": 2, "y": 3})),
        MockTurn::tool_call("out2", "final_result", json!({"answer": "5"})),
    ]);
    let response = AgentBuilder::new(model.clone())
        .tool(Counted(MockAddTool, executions.clone()))
        .output_schema::<Answer>()
        .output_mode(OutputMode::Tool)
        .add_hook(recorder.clone())
        .add_hook(retry_first_output_tool(TestRetryMode::Feedback(
            "double check with add",
        )))
        .build()
        .prompt("what is 2 + 3?")
        .max_turns(4)
        .run()
        .await
        .expect("output-tool feedback retry recovers");

    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&response.output()).expect("json output"),
        json!({"answer": "5"})
    );
    assert_eq!(executions.load(SeqCst), 1);
    assert_eq!(recorder.count(Event::ToolDispatch), 2);
    assert_eq!(recorder.tool_results(), ["5"]);
    assert_eq!(response.completion_calls.len(), 3);

    let requests = model.requests();
    let second = requests.get(1).expect("second request");
    let feedback_msg = second.chat_history.last().expect("feedback message");
    let Message::User { content } = &**feedback_msg else {
        panic!("expected user tool-result feedback, got {feedback_msg:?}");
    };
    let [UserContent::ToolResult(result)] = content.as_slice() else {
        panic!("expected one paired tool result, got {content:?}");
    };
    assert_eq!(result.call.to_string(), "out1");
    assert_eq!(result.name.as_str(), "final_result");
    assert!(result.is_error);
    assert_eq!(
        result.content,
        vec![rig_core::message::ToolResultContent::text(
            "double check with add"
        )]
    );
}

#[tokio::test]
async fn blocking_output_tool_repeat_retry_discards_rejected_turn() {
    let model = Model::from_turns([
        MockTurn::tool_call("out1", "final_result", json!({"answer": "draft"})),
        MockTurn::tool_call("out2", "final_result", json!({"answer": "final"})),
    ]);
    let response = AgentBuilder::new(model.clone())
        .output_schema::<Answer>()
        .output_mode(OutputMode::Tool)
        .add_hook(retry_first_output_tool(TestRetryMode::Repeat))
        .build()
        .prompt("answer")
        .max_turns(3)
        .run()
        .await
        .expect("output-tool repeat retry recovers");

    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&response.output()).expect("json output"),
        json!({"answer": "final"})
    );
    assert_eq!(response.completion_calls.len(), 2);

    let requests = model.requests();
    let first = requests.first().expect("first request");
    let second = requests.get(1).expect("second request");
    assert_eq!(first.chat_history, second.chat_history);
}

#[tokio::test]
async fn streaming_output_tool_feedback_retry_emits_retried_and_recovers() {
    let cap = drain_capture(
        AgentBuilder::new(Model::from_stream_turns([
            vec![
                MockStreamEvent::tool_call("out1", "final_result", json!({"answer": "draft"})),
                MockStreamEvent::final_response_with_default_usage(),
            ],
            vec![
                MockStreamEvent::tool_call("out2", "final_result", json!({"answer": "revised"})),
                MockStreamEvent::final_response_with_default_usage(),
            ],
        ]))
        .output_schema::<Answer>()
        .output_mode(OutputMode::Tool)
        .add_hook(retry_first_output_tool(TestRetryMode::Feedback("revise")))
        .build()
        .prompt("answer")
        .max_turns(3)
        .stream(),
    )
    .await;
    assert_eq!(cap.retried_turns, [1]);
    assert_eq!(cap.tool_commits.len(), 0);
    assert_eq!(
        cap.tool_calls
            .iter()
            .map(|c| c.id.to_string())
            .collect::<Vec<_>>(),
        ["out1"]
    );
    assert_eq!(
        cap.tool_results
            .iter()
            .map(|r| r.call.to_string())
            .collect::<Vec<_>>(),
        ["out1"]
    );
    let response = cap.expect_final();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&response.output()).expect("json output"),
        json!({"answer": "revised"})
    );
    assert_eq!(response.completion_calls.len(), 2);
}

#[tokio::test]
async fn turn_hook_sees_the_streamed_document_without_observing_dispatch() {
    let turns = Arc::new(Mutex::new(Vec::new()));
    let turns_hook = turns.clone();
    let model = Model::from_stream_turns([vec![
        MockStreamEvent::text("ok"),
        stream_final_with_id("receipt"),
    ]]);
    let response = drive_to_final_response(
        AgentBuilder::new(model)
            .add_hook(
                FnHook::on_model_turn_finished(move |_, event| {
                    turns_hook.lock().expect("turns").push(event.raw.clone());
                    HookAction::Continue
                })
                .with_observes(|_| false),
            )
            .build()
            .prompt("go")
            .stream(),
    )
    .await;
    let call = response.completion_calls.first().expect("billed turn");
    assert!(!call.raw.is_null());
    assert_eq!(
        turns.lock().expect("turns").as_slice(),
        std::slice::from_ref(&call.raw)
    );
}

#[tokio::test]
async fn an_ignored_call_leaves_an_empty_turn_for_the_retry_hook() {
    let model = Model::from_turns([
        MockTurn::tool_call("hidden", "missing", json!({})),
        MockTurn::text("accepted"),
    ]);
    let response = AgentBuilder::new(model)
        .add_hook(BoundedResponseRetry::new("", 1, TestRetryMode::Repeat))
        .build()
        .prompt("question")
        .unhandled_invalid_tool_call(crate::run::UnhandledInvalidToolCall::Ignore)
        .max_turns(2)
        .run()
        .await
        .expect("retry the empty accepted turn");
    assert_eq!(response.requests(), 2);
    assert_eq!(response.output(), "accepted");
}
