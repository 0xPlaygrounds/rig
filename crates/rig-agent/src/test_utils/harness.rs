//! Shared `#[cfg(test)]` harness helpers: closure hooks, stream capture,
//! surface drivers, tool macros, and common test assertions.

use std::borrow::Borrow;
use std::future::Future;

use futures::{Stream, StreamExt};
use rig_core::completion::ModelRef;
use rig_core::effect::EffectFamily;
use rig_core::message::{AssistantContent, Message, ToolCall, ToolResult};
use rig_core::streaming::{Item, StreamEvent};
use rig_core::wasm_compat::{WasmCompatSend, WasmCompatSync};

use crate::agent::hook::{
    AgentHook, CompletionCallEvent, DispatchAction, DispatchEvent, HookAction, HookContext,
    InvalidToolCallAction, InvalidToolCallContext, ModelSelection, ModelTurnFinished,
    OutcomeAction, OutcomeEvent, ReasoningDelta, RequestPatch, RetryRequest, RunSettled, RunStart,
    StepEventKind, TextDelta, ToolCallDelta,
};
use crate::agent::{AgentBuilder, MultiTurnStreamItem, PromptResponse, Running};
use crate::completion::{PromptError, Usage};
use crate::run::response::CompletionCall;

fn default_observes(kind: StepEventKind) -> bool {
    !matches!(
        kind,
        StepEventKind::Dispatch(
            EffectFamily::Embed
                | EffectFamily::Rerank
                | EffectFamily::Retrieve
                | EffectFamily::Custom
        )
    )
}

/// Namespace of closure-backed [`AgentHook`] adapters for tests.
pub(crate) struct FnHook;

macro_rules! define_fn_hook {
    ($struct_name:ident, $ctor:ident, $method:ident, $event:ident, $ret:ty) => {
        #[derive(Clone)]
        pub(crate) struct $struct_name<F> {
            f: F,
            observes: Option<fn(StepEventKind) -> bool>,
            hook_name: Option<String>,
        }

        #[allow(dead_code)]
        impl<F> $struct_name<F> {
            pub(crate) fn observe_all(mut self) -> Self {
                self.observes = Some(|_| true);
                self
            }
            pub(crate) fn with_observes(mut self, observes: fn(StepEventKind) -> bool) -> Self {
                self.observes = Some(observes);
                self
            }
            pub(crate) fn with_name(mut self, name: impl Into<String>) -> Self {
                self.hook_name = Some(name.into());
                self
            }
        }

        #[allow(clippy::unused_unit)]
        impl<F> AgentHook for $struct_name<F>
        where
            F: for<'a> Fn(&'a HookContext, $event<'a>) -> $ret + WasmCompatSend + WasmCompatSync,
        {
            fn name(&self) -> Option<String> {
                self.hook_name.clone()
            }
            fn observes(&self, kind: StepEventKind) -> bool {
                self.observes
                    .map_or_else(|| default_observes(kind), |p| p(kind))
            }
            fn $method(
                &self,
                ctx: &HookContext,
                event: $event<'_>,
            ) -> impl Future<Output = $ret> + WasmCompatSend {
                let out = (self.f)(ctx, event);
                async move { out }
            }
        }

        #[allow(dead_code, clippy::unused_unit)]
        impl FnHook {
            pub(crate) fn $ctor<F>(f: F) -> $struct_name<F>
            where
                F: for<'a> Fn(&'a HookContext, $event<'a>) -> $ret
                    + WasmCompatSend
                    + WasmCompatSync,
            {
                $struct_name {
                    f,
                    observes: None,
                    hook_name: None,
                }
            }
        }
    };
}

define_fn_hook!(
    OnDispatchHook,
    on_dispatch,
    on_dispatch,
    DispatchEvent,
    DispatchAction
);
define_fn_hook!(
    OnOutcomeHook,
    on_outcome,
    on_outcome,
    OutcomeEvent,
    OutcomeAction
);
define_fn_hook!(
    OnModelTurnFinishedHook,
    on_model_turn_finished,
    on_model_turn_finished,
    ModelTurnFinished,
    HookAction<RetryRequest>
);
define_fn_hook!(
    OnCompletionCallHook,
    on_completion_call,
    on_completion_call,
    CompletionCallEvent,
    HookAction<RequestPatch>
);
define_fn_hook!(
    OnRunStartHook,
    on_run_start,
    on_run_start,
    RunStart,
    HookAction<Message>
);
define_fn_hook!(
    OnRunSettledHook,
    on_run_settled,
    on_run_settled,
    RunSettled,
    ()
);
define_fn_hook!(
    OnTextDeltaHook,
    on_text_delta,
    on_text_delta,
    TextDelta,
    HookAction
);
define_fn_hook!(
    OnReasoningDeltaHook,
    on_reasoning_delta,
    on_reasoning_delta,
    ReasoningDelta,
    HookAction
);
define_fn_hook!(
    OnToolCallDeltaHook,
    on_tool_call_delta,
    on_tool_call_delta,
    ToolCallDelta,
    HookAction
);

#[derive(Clone)]
pub(crate) struct OnInvalidToolCallHook<F>(F);

impl<F> AgentHook for OnInvalidToolCallHook<F>
where
    F: Fn(&HookContext, &InvalidToolCallContext) -> Option<InvalidToolCallAction>
        + WasmCompatSend
        + WasmCompatSync,
{
    fn on_invalid_tool_call(
        &self,
        ctx: &HookContext,
        event: &InvalidToolCallContext,
    ) -> impl Future<Output = Option<InvalidToolCallAction>> + WasmCompatSend {
        let out = (self.0)(ctx, event);
        async move { out }
    }
}

#[derive(Clone)]
pub(crate) struct OnModelSelectHook<F>(F);

impl<F> AgentHook for OnModelSelectHook<F>
where
    F: for<'a> Fn(&'a HookContext, ModelSelection<'a>) -> HookAction<ModelRef>
        + WasmCompatSend
        + WasmCompatSync,
{
    fn on_model_select(
        &self,
        ctx: &HookContext,
        event: ModelSelection<'_>,
    ) -> HookAction<ModelRef> {
        (self.0)(ctx, event)
    }
}

#[allow(dead_code)]
impl FnHook {
    pub(crate) fn on_invalid_tool_call<F>(f: F) -> OnInvalidToolCallHook<F>
    where
        F: Fn(&HookContext, &InvalidToolCallContext) -> Option<InvalidToolCallAction>
            + WasmCompatSend
            + WasmCompatSync,
    {
        OnInvalidToolCallHook(f)
    }

    pub(crate) fn on_model_select<F>(f: F) -> OnModelSelectHook<F>
    where
        F: for<'a> Fn(&'a HookContext, ModelSelection<'a>) -> HookAction<ModelRef>
            + WasmCompatSend
            + WasmCompatSync,
    {
        OnModelSelectHook(f)
    }
}

/// Captured items and terminal outcome from draining a [`MultiTurnStreamItem`] stream.
#[allow(dead_code)]
#[derive(Default)]
pub(crate) struct StreamCapture {
    pub items: Vec<MultiTurnStreamItem>,
    pub text: String,
    pub text_deltas: Vec<String>,
    pub reasoning: String,
    pub reasoning_deltas: Vec<(usize, String)>,
    pub arg_deltas: Vec<(usize, String)>,
    pub ended_parts: Vec<(usize, AssistantContent)>,
    pub tool_calls: Vec<ToolCall>,
    pub tool_starts: Vec<ToolCall>,
    pub tool_commits: Vec<ToolCall>,
    pub tool_results: Vec<ToolResult>,
    pub tool_result_items: Vec<(ToolResult, usize, usize)>,
    pub completion_calls: Vec<CompletionCall>,
    pub retried_turns: Vec<usize>,
    pub final_response: Option<PromptResponse>,
    pub error: Option<PromptError>,
}

#[allow(dead_code)]
impl StreamCapture {
    pub(crate) fn into_outcome(self) -> Result<PromptResponse, PromptError> {
        if let Some(err) = self.error {
            Err(err)
        } else {
            Ok(self
                .final_response
                .expect("stream yielded neither FinalResponse nor error"))
        }
    }

    pub(crate) fn expect_final(self) -> PromptResponse {
        assert!(
            self.error.is_none(),
            "unexpected stream error: {:?}",
            self.error
        );
        self.final_response
            .expect("stream should yield a FinalResponse")
    }

    pub(crate) fn expect_err(self) -> PromptError {
        assert!(
            self.final_response.is_none(),
            "expected stream error, got FinalResponse: {:?}",
            self.final_response
        );
        self.error.expect("stream should yield an error")
    }
}

/// Drain a multi-turn stream to completion, recording every emitted item and outcome.
pub(crate) async fn drain_stream(
    mut stream: impl Stream<Item = Result<MultiTurnStreamItem, PromptError>> + Unpin,
) -> StreamCapture {
    let mut cap = StreamCapture::default();
    while let Some(item) = stream.next().await {
        match item {
            Ok(item) => {
                match &item {
                    MultiTurnStreamItem::StreamAssistantItem(Item::Event(ev)) => match ev {
                        StreamEvent::Text { text, .. } => {
                            cap.text.push_str(text);
                            cap.text_deltas.push(text.clone());
                        }
                        StreamEvent::Reasoning { part, text } => {
                            cap.reasoning.push_str(text);
                            cap.reasoning_deltas.push((part.index(), text.clone()));
                        }
                        StreamEvent::Arguments { part, json } => {
                            cap.arg_deltas.push((part.index(), json.clone()));
                        }
                        StreamEvent::End { part, content } => {
                            cap.ended_parts.push((part.index(), content.clone()));
                        }
                        _ => {}
                    },
                    MultiTurnStreamItem::ToolCall { tool_call } => {
                        cap.tool_calls.push(tool_call.clone())
                    }
                    MultiTurnStreamItem::ToolExecutionStarted { tool_call } => {
                        cap.tool_starts.push(tool_call.clone());
                    }
                    MultiTurnStreamItem::ToolExecutionCommitted { tool_call } => {
                        cap.tool_commits.push(tool_call.clone());
                    }
                    MultiTurnStreamItem::ToolResult { tool_result } => {
                        cap.tool_results.push(tool_result.clone());
                    }
                    MultiTurnStreamItem::ToolResultItem {
                        tool_result,
                        index,
                        count,
                    } => {
                        cap.tool_result_items
                            .push((tool_result.clone(), *index, *count));
                    }
                    MultiTurnStreamItem::CompletionCall(call) => {
                        cap.completion_calls.push(call.clone())
                    }
                    MultiTurnStreamItem::ModelTurnRetried { turn } => cap.retried_turns.push(*turn),
                    MultiTurnStreamItem::FinalResponse(resp) => {
                        cap.final_response = Some(resp.clone())
                    }
                    _ => {}
                }
                cap.items.push(item);
            }
            Err(err) => {
                assert!(
                    cap.error.is_none(),
                    "stream yielded a second error: {err:?}"
                );
                cap.error = Some(err);
            }
        }
    }
    cap
}

/// Drain a multi-turn stream and return both its capture and terminal result.
#[allow(dead_code)]
pub(crate) async fn drain_stream_outcome(
    stream: impl Stream<Item = Result<MultiTurnStreamItem, PromptError>> + Unpin,
) -> (StreamCapture, Result<PromptResponse, PromptError>) {
    let mut cap = drain_stream(stream).await;
    let outcome = if let Some(err) = cap.error.take() {
        Err(err)
    } else {
        Ok(cap
            .final_response
            .clone()
            .expect("stream yielded neither FinalResponse nor error"))
    };
    (cap, outcome)
}

/// Drive a prompt run through either blocking (`false`) or streaming (`true`).
#[allow(dead_code)]
pub(crate) async fn drive_surface(
    streaming: bool,
    run: AgentBuilder<Running>,
) -> Result<PromptResponse, PromptError> {
    if streaming {
        drain_stream(run.stream()).await.into_outcome()
    } else {
        run.run().await
    }
}

/// Construct a [`Usage`] with `input`, `output`, and `total = input + output`.
#[allow(dead_code)]
pub(crate) fn usage(input_tokens: u64, output_tokens: u64) -> Usage {
    Usage::new()
        .input_tokens(input_tokens)
        .output_tokens(output_tokens)
        .total_tokens(input_tokens + output_tokens)
}

/// Whether any assistant message in `history` contains a tool call to `tool_name`.
#[allow(dead_code)]
pub(crate) fn history_contains_tool_call(
    history: &[impl Borrow<Message>],
    tool_name: &str,
) -> bool {
    history.iter().map(Borrow::<Message>::borrow).any(|m| {
        matches!(
            m,
            Message::Assistant(rig_core::message::AssistantMessage { content, .. })
                if content.iter().any(|c| matches!(
                    c, AssistantContent::ToolCall(tc) if tc.function.name == tool_name
                ))
        )
    })
}

/// Whether any assistant message in `history` contains an exact text block.
#[allow(dead_code)]
pub(crate) fn history_contains_text(history: &[impl Borrow<Message>], expected: &str) -> bool {
    history.iter().map(Borrow::<Message>::borrow).any(|m| {
        matches!(
            m,
            Message::Assistant(rig_core::message::AssistantMessage { content, .. })
                if content.iter().any(|c| matches!(
                    c, AssistantContent::Text(t) if t.text == expected
                ))
        )
    })
}

/// Hook asserting an unknown tool call fails before delta, turn-finished, tool,
/// or (on streaming) completion outcome hooks run.
#[allow(dead_code)]
#[derive(Clone)]
pub(crate) struct PanicOnUnknownToolHook {
    forbid_completion_outcome: bool,
}

#[allow(dead_code)]
impl PanicOnUnknownToolHook {
    pub(crate) fn blocking() -> Self {
        Self {
            forbid_completion_outcome: false,
        }
    }
    pub(crate) fn streaming() -> Self {
        Self {
            forbid_completion_outcome: true,
        }
    }
}

impl AgentHook for PanicOnUnknownToolHook {
    async fn on_model_turn_finished(
        &self,
        _: &HookContext,
        _: ModelTurnFinished<'_>,
    ) -> HookAction<RetryRequest> {
        panic!("unknown tool response should fail before response hooks run")
    }
    async fn on_tool_call_delta(&self, _: &HookContext, event: ToolCallDelta<'_>) -> HookAction {
        if !["add", "subtract"].contains(&event.tool_name) {
            panic!("unknown tool call delta should fail before delta hooks run")
        }
        HookAction::Continue
    }
    async fn on_dispatch(&self, _: &HookContext, event: DispatchEvent<'_>) -> DispatchAction {
        if event.tool_name().is_some() {
            panic!("unknown tool call should fail before tool hooks run")
        }
        DispatchAction::proceed()
    }
    async fn on_outcome(&self, _: &HookContext, event: OutcomeEvent<'_>) -> OutcomeAction {
        if self.forbid_completion_outcome && event.completion().is_some() {
            panic!("unknown tool call should fail before completion outcome hooks run")
        }
        OutcomeAction::proceed()
    }
}

/// Repairs an invalid `"default_api"` tool call to `"add"`.
#[allow(dead_code)]
#[derive(Clone)]
pub(crate) struct RepairDefaultApiHook;

impl AgentHook for RepairDefaultApiHook {
    async fn on_invalid_tool_call(
        &self,
        _: &HookContext,
        context: &InvalidToolCallContext,
    ) -> Option<InvalidToolCallAction> {
        assert_eq!(context.tool_name, "default_api");
        Some(InvalidToolCallAction::repair("add"))
    }
}

/// Retries an invalid `"default_api"` tool call with corrective feedback.
#[allow(dead_code)]
#[derive(Clone)]
pub(crate) struct RetryDefaultApiHook;

impl AgentHook for RetryDefaultApiHook {
    async fn on_invalid_tool_call(
        &self,
        _: &HookContext,
        context: &InvalidToolCallContext,
    ) -> Option<InvalidToolCallAction> {
        assert_eq!(context.tool_name, "default_api");
        if let Some(args) = context.args.as_deref() {
            assert!(!args.is_empty());
        }
        Some(InvalidToolCallAction::retry("Use the add tool instead"))
    }
}

/// Declare a test [`Tool`](crate::tool::Tool) implementation concisely.
macro_rules! test_tool {
    (
        $(#[$meta:meta])*
        struct $ty:ident $( { $($field:ident : $fty:ty),* $(,)? } )?,
        name: $name:expr,
        $(desc: $desc:expr,)?
        $(args: $args:ty,)?
        output: $out:ty,
        $(err: $err:ty,)?
        $(params: $params:expr,)?
        call: |$self_id:ident, $ctx:ident, $arg:ident| $body:block
    ) => {
        $crate::test_utils::harness::test_tool!(@struct $(#[$meta])* $ty $( { $($field : $fty),* } )?);

        impl $crate::tool::Tool for $ty {
            const NAME: &'static str = $name;
            type Error = $crate::test_utils::harness::test_tool!(@or_default $($err)? ; $crate::test_utils::MockToolError);
            type Args = $crate::test_utils::harness::test_tool!(@or_default $($args)? ; serde_json::Value);
            type Output = $out;

            fn description(&self) -> String {
                $crate::test_utils::harness::test_tool!(@desc $($desc)? ; $name)
            }
            fn parameters(&self) -> serde_json::Value {
                $crate::test_utils::harness::test_tool!(@params $($params)?)
            }
            async fn call(
                &self,
                $ctx: &mut $crate::tool::ToolContext,
                $arg: Self::Args,
            ) -> Result<Self::Output, Self::Error> {
                let $self_id = self;
                $body
            }
        }
    };
    (@or_default $t:ty ; $default:ty) => { $t };
    (@or_default ; $default:ty) => { $default };
    (@desc $desc:expr ; $name:expr) => { $desc.to_string() };
    (@desc ; $name:expr) => { $name.to_string() };
    (@params $params:expr) => { $params };
    (@params) => { serde_json::json!({"type": "object", "properties": {}}) };
    (@struct $(#[$meta:meta])* $ty:ident { $($field:ident : $fty:ty),* }) => {
        $(#[$meta])*
        struct $ty { $($field : $fty),* }
    };
    (@struct $(#[$meta:meta])* $ty:ident) => {
        $(#[$meta])*
        struct $ty;
    };
}

pub(crate) use test_tool;
