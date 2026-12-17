//! Provider-neutral behavioral scenarios for completion-model conformance.
//!
//! These helpers test the model/agent contract only. Provider wire formats,
//! authentication, HTTP streaming, and cassette matching remain provider-suite
//! responsibilities.

use std::{
    collections::BTreeSet,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use futures::StreamExt;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    agent::{
        AgentBuilder, AgentHook, CompletionCallEvent, DispatchAction, DispatchEvent, HookAction,
        HookContext, InvalidToolCallAction, MultiTurnStreamItem, OutcomeAction, OutcomeEvent,
        OutputMode, RequestPatch,
    },
    completion::{AssistantContent, Message, PromptError, ToolDefinition},
    run::{AgentRun, AgentRunStep, ModelTurn, ModelTurnOutcome, PendingToolCall, TurnPolicy},
    tool::{Tool, ToolContext},
};
use rig_core::completion::CompletionRequest;
use rig_core::error::ProviderError;
use rig_core::message::{ToolChoice, UserContent};

/// Typed failure from a portable model-conformance scenario.
#[derive(Debug, thiserror::Error)]
pub enum ScenarioError {
    /// An agent run failed.
    #[error(transparent)]
    Prompt(#[from] PromptError),
    /// A direct model completion failed.
    #[error(transparent)]
    Completion(#[from] ProviderError),
    /// A stream item or effect failed, as the wire reports it.
    #[error(transparent)]
    Report(#[from] rig_core::error::ErrorReport),
    /// Structured content could not be decoded.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    /// Rig's structured extractor failed.
    #[error(transparent)]
    Extraction(#[from] crate::completion::StructuredOutputError),
    /// The model or agent violated the portable behavioral contract.
    #[error("{scenario} conformance failed: {details}")]
    Contract {
        /// Stable scenario name.
        scenario: &'static str,
        /// Actionable observation explaining the failure.
        details: String,
    },
}

impl ScenarioError {
    fn contract(scenario: &'static str, details: impl Into<String>) -> Self {
        Self::Contract {
            scenario,
            details: details.into(),
        }
    }
}

/// Validate the portable diagnostics carried by an unknown or disallowed tool
/// call failure.
pub fn validate_unknown_tool_failure(
    error: &PromptError,
    expected_tool: &str,
    expected_allowed_tools: &[&str],
) -> Result<(), ScenarioError> {
    const SCENARIO: &str = "unknown_tool_failure";
    let PromptError::UnknownToolCall {
        tool_name,
        allowed_tools,
        chat_history,
        ..
    } = error
    else {
        return Err(ScenarioError::contract(
            SCENARIO,
            format!("expected UnknownToolCall, observed {error:?}"),
        ));
    };
    let expected_allowed = expected_allowed_tools
        .iter()
        .map(|name| (*name).to_string())
        .collect::<Vec<_>>();
    // A rejected repair target is never written back into history; diagnostics
    // retain the model's original call while `tool_name` names the rejected
    // target. Requiring a call-bearing assistant turn covers both paths.
    let history_has_call = has_tool_call(chat_history, None);
    if tool_name != expected_tool || allowed_tools != &expected_allowed || !history_has_call {
        return Err(ScenarioError::contract(
            SCENARIO,
            format!(
                "tool={tool_name:?}, allowed={allowed_tools:?}, expected_tool={expected_tool:?}, expected_allowed={expected_allowed:?}, history_has_call={history_has_call}, history={chat_history:?}"
            ),
        ));
    }
    Ok(())
}

/// Validate cancellation diagnostics, including the exact reason and retained
/// assistant tool-call history.
pub fn validate_cancelled_failure(
    error: &PromptError,
    expected_reason: &str,
    expected_tool: &str,
) -> Result<(), ScenarioError> {
    const SCENARIO: &str = "cancelled_failure";
    let PromptError::Cancelled {
        chat_history,
        reason,
    } = error
    else {
        return Err(ScenarioError::contract(
            SCENARIO,
            format!("expected Cancelled, observed {error:?}"),
        ));
    };
    let history_has_call = has_tool_call(chat_history, Some(expected_tool));
    if reason != expected_reason || !history_has_call {
        return Err(ScenarioError::contract(
            SCENARIO,
            format!(
                "reason={reason:?}, expected={expected_reason:?}, history_has_call={history_has_call}, history={chat_history:?}"
            ),
        ));
    }
    Ok(())
}

/// Validate max-turn diagnostics, including the exact configured budget and a
/// retained pending prompt.
pub fn validate_max_turns_failure(
    error: &PromptError,
    expected_max_turns: usize,
) -> Result<(), ScenarioError> {
    const SCENARIO: &str = "max_turns_failure";
    let PromptError::MaxTurns {
        max_turns,
        chat_history,
        prompt,
    } = error
    else {
        return Err(ScenarioError::contract(
            SCENARIO,
            format!("expected MaxTurns, observed {error:?}"),
        ));
    };
    let pending_prompt_retained = matches!(
        prompt,
        Message::User { content } if content.iter().next().is_some()
    );
    if *max_turns != expected_max_turns || chat_history.is_empty() || !pending_prompt_retained {
        return Err(ScenarioError::contract(
            SCENARIO,
            format!(
                "max_turns={max_turns}, expected={expected_max_turns}, history={chat_history:?}, pending_prompt_retained={pending_prompt_retained}, pending_prompt={prompt:?}"
            ),
        ));
    }
    Ok(())
}

/// Decode a structured-output response with a typed conformance failure that
/// retains the scenario name and raw response.
pub fn decode_structured_output<T>(
    scenario: &'static str,
    response: &str,
) -> Result<T, ScenarioError>
where
    T: serde::de::DeserializeOwned,
{
    serde_json::from_str(response).map_err(|error| {
        ScenarioError::contract(
            scenario,
            format!("structured output did not decode: {error}; response={response:?}"),
        )
    })
}

/// Validate that model-family control markers are absent from user-visible
/// output and persisted history.
pub fn validate_protocol_hygiene(
    scenario: &'static str,
    visible_output: &str,
    messages: &[Message],
    forbidden_markers: &[&str],
) -> Result<(), ScenarioError> {
    let serialized = serde_json::to_string(messages)?;
    let leaked = forbidden_markers
        .iter()
        .filter(|marker| visible_output.contains(**marker) || serialized.contains(**marker))
        .copied()
        .collect::<Vec<_>>();
    if !leaked.is_empty() {
        return Err(ScenarioError::contract(
            scenario,
            format!(
                "protocol markers leaked: {leaked:?}; output={visible_output:?}, history={messages:?}"
            ),
        ));
    }
    Ok(())
}

/// Validate that every observed tool invocation contains the expected rewritten
/// argument fields while allowing unrelated original fields to remain.
pub fn validate_rewritten_arguments(
    scenario: &'static str,
    observations: &[serde_json::Value],
    expected_fields: &serde_json::Value,
) -> Result<(), ScenarioError> {
    let Some(expected) = expected_fields.as_object() else {
        return Err(ScenarioError::contract(
            scenario,
            "expected rewritten fields must be a JSON object",
        ));
    };
    if observations.is_empty() {
        return Err(ScenarioError::contract(
            scenario,
            "the rewritten tool was never invoked",
        ));
    }
    for observation in observations {
        let Some(actual) = observation.as_object() else {
            return Err(ScenarioError::contract(
                scenario,
                format!("observed rewritten arguments were not an object: {observation:?}"),
            ));
        };
        for (key, expected_value) in expected {
            if actual.get(key) != Some(expected_value) {
                return Err(ScenarioError::contract(
                    scenario,
                    format!(
                        "rewritten field {key:?} expected {expected_value:?}, observed {observation:?}"
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Validate a provider-neutral person extraction and its usage accounting.
pub fn validate_extraction_fields(
    scenario: &'static str,
    first_name: Option<&str>,
    last_name: Option<&str>,
    job: Option<&str>,
    usage: crate::completion::Usage,
) -> Result<(), ScenarioError> {
    let fields_match = first_name.is_some_and(|value| value.eq_ignore_ascii_case("Ada"))
        && last_name.is_some_and(|value| value.eq_ignore_ascii_case("Lovelace"))
        && job.is_some_and(|value| value.to_ascii_lowercase().contains("mathematician"));
    if !fields_match || !usage.is_reported() {
        return Err(ScenarioError::contract(
            scenario,
            format!(
                "first_name={first_name:?}, last_name={last_name:?}, job={job:?}, usage={usage:?}"
            ),
        ));
    }
    Ok(())
}

/// Summary emitted by a portable model-conformance scenario.
#[derive(Debug, Clone)]
pub struct ScenarioReport {
    /// Stable scenario name.
    pub name: &'static str,
    /// Number of model-invoked tool calls observed by the scenario.
    pub tool_calls: usize,
    /// Aggregated prompt tokens reported by the model across all turns; zero
    /// when the model reported none.
    pub prompt_tokens: u64,
    /// Aggregated generated tokens reported by the model across all turns;
    /// zero when the model reported none.
    pub generated_tokens: u64,
    /// Number of messages retained in the completed run history.
    pub history_messages: usize,
    /// End-to-end scenario duration.
    pub duration: Duration,
    /// The model's final user-visible response.
    pub response: String,
}

/// Error used by the deterministic conformance tools.
#[derive(Debug, thiserror::Error)]
#[error("model-conformance tool failed")]
pub struct ConformanceToolError;

const FORCE_TOOLS_PREAMBLE: &str = "You are a calculator assistant. You MUST use the provided tools for every arithmetic operation instead of computing results yourself. Once you have all the tool results you need, reply with the final numeric answer in plain text.";
const PARALLEL_PROMPT: &str = "Compute 3 + 4 and 10 - 2. You MUST call the add tool and the subtract tool together in your first response, as two parallel function calls, then report both results.";
const PING_OUTPUT: &str = "pong-crimson-7423";
const MOTTO_OUTPUT: &str = "steady hands\ncalm waters";

fn tool_result_values(message: &Message) -> Vec<serde_json::Value> {
    message
        .results()
        .flat_map(|result| result.content.iter())
        .filter_map(|content| match content {
            rig_core::message::ToolResultContent::Text(text) => {
                Some(serde_json::Value::String(text.text.clone()))
            }
            rig_core::message::ToolResultContent::Json { value } => Some(value.clone()),
            rig_core::message::ToolResultContent::Image(_) => None,
        })
        .collect()
}

fn validate_tool_correlation(
    scenario: &'static str,
    messages: &[Message],
) -> Result<(), ScenarioError> {
    let mut calls = Vec::new();
    let mut results = Vec::new();
    let mut turn = 0usize;
    for message in messages {
        match message {
            Message::Assistant(rig_core::message::AssistantMessage { content, .. }) => {
                turn += 1;
                calls.extend(content.iter().filter_map(|item| match item {
                    AssistantContent::ToolCall(call) => Some((
                        turn,
                        &call.id,
                        call.id.provider().map(|provider| provider.as_str()),
                    )),
                    _ => None,
                }));
            }
            Message::User { .. } => {
                results.extend(message.results().map(|result| {
                    let provider = result.call.provider().map(|provider| provider.as_str());
                    (turn, &result.call, provider)
                }));
            }
            Message::System { .. } => {}
        }
    }
    if calls.is_empty() {
        return Err(ScenarioError::contract(
            scenario,
            format!("history has no assistant tool calls: {messages:?}"),
        ));
    }
    for (turn, id, call_id) in &calls {
        let matches = results
            .iter()
            .filter(|(result_turn, result_id, result_call_id)| {
                result_turn == turn && result_id == id && call_id == result_call_id
            })
            .count();
        if matches != 1 {
            return Err(ScenarioError::contract(
                scenario,
                format!(
                    "tool call id={id:?} call_id={call_id:?} has {matches} correlated results; calls={calls:?}, results={results:?}"
                ),
            ));
        }
    }
    if results.len() != calls.len() {
        return Err(ScenarioError::contract(
            scenario,
            format!(
                "history contains dangling calls or results: calls={calls:?}, results={results:?}"
            ),
        ));
    }
    Ok(())
}

fn op_params() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "properties": {
            "x": { "type": "number", "description": "The first operand" },
            "y": { "type": "number", "description": "The second operand" }
        },
        "required": ["x", "y"]
    })
}

fn empty_params() -> serde_json::Value {
    serde_json::json!({ "type": "object", "properties": {}, "required": [] })
}

macro_rules! conformance_tool {
    (
        $ty:ident, name: $name:expr, desc: $desc:expr, args: $args:ty, output: $out:ty,
        params: $params:expr, call: |$arg:pat_param| $body:expr
    ) => {
        #[derive(Clone)]
        struct $ty(Arc<AtomicUsize>);
        impl Tool for $ty {
            const NAME: &'static str = $name;
            type Error = ConformanceToolError;
            type Args = $args;
            type Output = $out;
            fn description(&self) -> String { $desc.to_string() }
            fn parameters(&self) -> serde_json::Value { $params }
            async fn call(&self, _: &mut ToolContext, $arg: Self::Args) -> Result<Self::Output, Self::Error> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Ok($body)
            }
        }
    };
    (
        $ty:ident { $($field:ident: $fty:ty),+ }, name: $name:expr, desc: $desc:expr,
        args: $args:ty, output: $out:ty, params: $params:expr,
        call: |$this:ident, $arg:pat_param| $body:block
    ) => {
        #[derive(Clone)]
        struct $ty { calls: Arc<AtomicUsize>, $($field: $fty),+ }
        impl Tool for $ty {
            const NAME: &'static str = $name;
            type Error = ConformanceToolError;
            type Args = $args;
            type Output = $out;
            fn description(&self) -> String { $desc.to_string() }
            fn parameters(&self) -> serde_json::Value { $params }
            async fn call(&self, _: &mut ToolContext, $arg: Self::Args) -> Result<Self::Output, Self::Error> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                let $this = self;
                $body
            }
        }
    };
}

#[derive(Debug, Deserialize, JsonSchema)]
struct OperationArgs {
    x: i64,
    y: i64,
}
#[derive(Debug, Deserialize, JsonSchema)]
struct EmptyArgs {}
#[derive(Debug, Deserialize, Serialize, JsonSchema, PartialEq, Eq)]
struct ConfigOutput {
    service: String,
    max_retries: u64,
}
#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum ComplexMode {
    Careful,
    Fast,
}
#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema, PartialEq, Eq)]
struct ComplexProfile {
    name: String,
    tags: Vec<String>,
}
#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema, PartialEq, Eq)]
struct ComplexArgs {
    profile: ComplexProfile,
    mode: ComplexMode,
    note: Option<String>,
    quote: String,
}
#[derive(Debug, Deserialize, Serialize, JsonSchema)]
struct ExtractedPerson {
    #[schemars(required)]
    first_name: Option<String>,
    #[schemars(required)]
    last_name: Option<String>,
    #[schemars(required)]
    job: Option<String>,
}
#[derive(Debug, Deserialize, JsonSchema)]
struct RepeatArgs {
    /// The text to repeat.
    text: String,
    /// Number of repetitions; defaults to 2 when omitted.
    times: Option<u32>,
}
#[derive(Debug, Deserialize, JsonSchema)]
struct BinOpArgs {
    a: i64,
    b: i64,
}
#[derive(Debug, Deserialize, JsonSchema)]
struct ArithmeticResult {
    answer: i64,
    explanation: Option<String>,
}

conformance_tool!(CountingAdd, name: "add", desc: "Add x and y together", args: OperationArgs, output: i64, params: op_params(), call: |a| a.x + a.y);
conformance_tool!(CountingSum, name: "sum", desc: "Add x and y together (alias of add)", args: OperationArgs, output: i64, params: op_params(), call: |a| a.x + a.y);
conformance_tool!(CountingSubtract, name: "subtract", desc: "Subtract y from x (i.e. x - y)", args: OperationArgs, output: i64, params: op_params(), call: |a| a.x - a.y);
conformance_tool!(PingTool, name: "ping", desc: "Return the current ping marker. Takes no arguments.", args: EmptyArgs, output: String, params: empty_params(), call: |_| PING_OUTPUT.to_string());
conformance_tool!(MottoTool, name: "fetch_motto", desc: "Fetch the two-line workshop motto.", args: EmptyArgs, output: String, params: empty_params(), call: |_| MOTTO_OUTPUT.to_string());
conformance_tool!(ConfigTool, name: "fetch_config", desc: "Fetch the service configuration object.", args: EmptyArgs, output: ConfigOutput, params: empty_params(), call: |_| ConfigOutput { service: "cassette-lab".to_string(), max_retries: 3 });
conformance_tool!(CaptureComplexTool { captured: Arc<Mutex<Option<ComplexArgs>>> }, name: "store_profile", desc: "Store one profile with its nested tags, mode, optional note, and exact quoted text.", args: ComplexArgs, output: ComplexArgs, params: serde_json::to_value(schemars::schema_for!(ComplexArgs)).unwrap_or_default(), call: |this, args| { *crate::lock(&this.captured) = Some(args.clone()); Ok(args) });
conformance_tool!(RepeatTool, name: "repeat_text", desc: "Repeat `text`. `times` is optional and defaults to 2.", args: RepeatArgs, output: String, params: serde_json::to_value(schemars::schema_for!(RepeatArgs)).unwrap_or_default(), call: |a| vec![a.text.as_str(); a.times.unwrap_or(2) as usize].join(" "));
conformance_tool!(AddTool, name: "add", desc: "Add two integers a and b.", args: BinOpArgs, output: i64, params: serde_json::to_value(schemars::schema_for!(BinOpArgs)).unwrap_or_default(), call: |a| a.a + a.b);
conformance_tool!(MultiplyTool, name: "multiply", desc: "Multiply two integers a and b.", args: BinOpArgs, output: i64, params: serde_json::to_value(schemars::schema_for!(BinOpArgs)).unwrap_or_default(), call: |a| a.a * a.b);

#[derive(Clone)]
enum ConformanceHook {
    RewriteArg {
        key: &'static str,
        value: serde_json::Value,
    },
    ObserveArgs(Arc<Mutex<Vec<serde_json::Value>>>),
    ReplaceResult(&'static str),
    WrapResult,
    FirstTurnPatch(RequestPatch),
    StopAfterResult(&'static str),
    CaptureTurn(Arc<Mutex<Option<ModelTurn>>>),
}

impl AgentHook for ConformanceHook {
    async fn on_completion_call(
        &self,
        ctx: &HookContext,
        _: CompletionCallEvent<'_>,
    ) -> HookAction<RequestPatch> {
        match self {
            Self::FirstTurnPatch(patch) if ctx.turn() == 1 => HookAction::Apply(patch.clone()),
            _ => HookAction::Continue,
        }
    }
    async fn on_dispatch(&self, _: &HookContext, event: DispatchEvent<'_>) -> DispatchAction {
        match self {
            Self::RewriteArg { key, value } => {
                if let (Some(CountingAdd::NAME), Some(args)) =
                    (event.tool_name(), event.tool_args())
                    && let Ok(mut arguments) = serde_json::from_str::<serde_json::Value>(args)
                    && let Some(object) = arguments.as_object_mut()
                {
                    object.insert((*key).to_string(), value.clone());
                    return DispatchAction::rewrite_tool_args(event.kind, arguments);
                }
                DispatchAction::proceed()
            }
            Self::ObserveArgs(seen) => {
                if let Some(args) = event.tool_args() {
                    let value = serde_json::from_str(args)
                        .unwrap_or_else(|_| serde_json::Value::String(args.to_string()));
                    crate::lock(seen).push(value);
                }
                DispatchAction::proceed()
            }
            _ => DispatchAction::proceed(),
        }
    }
    async fn on_outcome(&self, _: &HookContext, event: OutcomeEvent<'_>) -> OutcomeAction {
        match self {
            Self::ReplaceResult(text) if event.tool_name() == Some(CountingAdd::NAME) => {
                OutcomeAction::rewrite_tool_result(&event, *text)
            }
            Self::WrapResult => match (event.tool_name(), event.tool_result()) {
                (Some(CountingAdd::NAME), Some(result)) => OutcomeAction::rewrite_tool_result(
                    &event,
                    format!("[{}]", result.output().render()),
                ),
                _ => OutcomeAction::proceed(),
            },
            Self::StopAfterResult(reason) if event.tool_name() == Some(CountingAdd::NAME) => {
                OutcomeAction::stop(*reason)
            }
            Self::CaptureTurn(slot) => {
                if let Some(response) = event.completion() {
                    *crate::lock(slot) =
                        Some(ModelTurn::from_policy(response, TurnPolicy::default()));
                    OutcomeAction::stop("captured conformance model turn")
                } else {
                    OutcomeAction::proceed()
                }
            }
            _ => OutcomeAction::proceed(),
        }
    }
}

fn has_tool_call(messages: &[Message], tool_name: Option<&str>) -> bool {
    messages.iter().any(|message| {
        matches!(
            message,
            Message::Assistant(rig_core::message::AssistantMessage { content, .. })
                if content.iter().any(|item| matches!(
                    item,
                    AssistantContent::ToolCall(call) if tool_name.is_none_or(|name| call.function.name == name)
                ))
        )
    })
}

fn has_tool_roundtrip(messages: &[Message]) -> bool {
    has_tool_call(messages, None)
        && messages.iter().any(|message| {
            matches!(
                message,
                Message::User { content }
                    if content.iter().any(|item| matches!(item, UserContent::ToolResult(_)))
            )
        })
}

fn expect_err<T: std::fmt::Debug, E>(
    scenario: &'static str,
    result: Result<T, E>,
    what: &str,
) -> Result<E, ScenarioError> {
    match result {
        Err(error) => Ok(error),
        Ok(value) => Err(ScenarioError::contract(
            scenario,
            format!("{what} unexpectedly returned {value:?}"),
        )),
    }
}

struct DrainedStream {
    response: crate::agent::PromptResponse,
    final_count: usize,
    completion_usage: crate::completion::Usage,
    call_ids: Vec<rig_core::message::CallId>,
    result_ids: Vec<rig_core::message::CallId>,
}

async fn drain_conformance_stream(
    scenario: &'static str,
    mut stream: impl futures::Stream<Item = Result<MultiTurnStreamItem, PromptError>> + Unpin,
) -> Result<DrainedStream, ScenarioError> {
    let mut final_response = None;
    let mut final_count = 0_usize;
    let mut completion_usage = crate::completion::Usage::default();
    let mut call_ids = Vec::new();
    let mut result_ids = Vec::new();
    while let Some(item) = stream.next().await {
        match item? {
            MultiTurnStreamItem::ToolCall { tool_call } => call_ids.push(tool_call.id),
            MultiTurnStreamItem::ToolResult { tool_result } => result_ids.push(tool_result.call),
            MultiTurnStreamItem::CompletionCall(call) => completion_usage += call.usage,
            MultiTurnStreamItem::FinalResponse(response) => {
                final_count += 1;
                final_response = Some(response);
            }
            MultiTurnStreamItem::StreamAssistantItem(_)
            | MultiTurnStreamItem::ToolExecutionStarted { .. }
            | MultiTurnStreamItem::ToolResultItem { .. }
            | MultiTurnStreamItem::ToolExecutionCommitted { .. }
            | MultiTurnStreamItem::ModelTurnRetried { .. } => {}
        }
    }
    let response = final_response
        .ok_or_else(|| ScenarioError::contract(scenario, "stream produced no final response"))?;
    Ok(DrainedStream {
        response,
        final_count,
        completion_usage,
        call_ids,
        result_ids,
    })
}

fn report_from_response(
    name: &'static str,
    started: Instant,
    tool_calls: usize,
    response: crate::agent::PromptResponse,
) -> Result<ScenarioReport, ScenarioError> {
    validate_protocol_hygiene(
        name,
        &response.output(),
        &response.messages,
        &[
            "<tool_call>",
            "</tool_call>",
            "<tool_response>",
            "</tool_response>",
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
        ],
    )?;
    Ok(ScenarioReport {
        name,
        tool_calls,
        prompt_tokens: response.usage.input_tokens.unwrap_or(0),
        generated_tokens: response.usage.output_tokens.unwrap_or(0),
        history_messages: response.messages.len(),
        duration: started.elapsed(),
        response: response.output(),
    })
}

/// Require the extended run's accumulated message history and validate
/// canonical tool call/result correlation over it.
fn correlated_messages<'a>(
    scenario: &'static str,
    response: &'a crate::agent::PromptResponse,
) -> Result<&'a [Message], ScenarioError> {
    let messages = response.messages.as_slice();
    if messages.is_empty() {
        return Err(ScenarioError::contract(
            scenario,
            "extended run omitted accumulated message history",
        ));
    }
    validate_tool_correlation(scenario, messages)?;
    Ok(messages)
}

/// [`correlated_messages`], flattened into every tool-result value in history.
fn correlated_result_values(
    scenario: &'static str,
    response: &crate::agent::PromptResponse,
) -> Result<Vec<serde_json::Value>, ScenarioError> {
    Ok(correlated_messages(scenario, response)?
        .iter()
        .flat_map(tool_result_values)
        .collect())
}

fn value_matches_integer(value: &serde_json::Value, expected: i64) -> bool {
    value.as_i64() == Some(expected)
        || value
            .as_str()
            .and_then(|text| text.trim().parse::<i64>().ok())
            == Some(expected)
}

/// Runs two independent calls in one assistant turn and validates canonical
/// call/result history correlation.
///
/// Set `tool_concurrency` to `Some(1)` to prove that serial host execution does
/// not split or drop the model's parallel call batch.
pub async fn parallel_tools<W, T, F>(
    model: rig_core::driver::Model<W, T>,
    configure: F,
    tool_concurrency: Option<usize>,
) -> Result<ScenarioReport, ScenarioError>
where
    W: rig_core::wire::Wire<Op = rig_core::operation::Completion>,
    T: rig_core::driver::Transport<W>,
    F: FnOnce(AgentBuilder) -> AgentBuilder,
{
    let add_calls = Arc::new(AtomicUsize::new(0));
    let subtract_calls = Arc::new(AtomicUsize::new(0));
    let started = Instant::now();
    let agent = configure(AgentBuilder::new(model).temperature(0.0))
        .preamble(FORCE_TOOLS_PREAMBLE)
        .tool(CountingAdd(add_calls.clone()))
        .tool(CountingSubtract(subtract_calls.clone()))
        .max_turns(3)
        .build();
    let request = agent.prompt(PARALLEL_PROMPT).max_turns(3);
    let response = match tool_concurrency {
        Some(concurrency) => request.tool_concurrency(concurrency).await?,
        None => request.await?,
    };
    let scenario = if tool_concurrency == Some(1) {
        "parallel_tools_serial_execution"
    } else {
        "parallel_tools"
    };
    let messages = correlated_messages(scenario, &response)?;

    let Some((call_index, calls)) = messages.iter().enumerate().find_map(|(index, message)| {
        let Message::Assistant(rig_core::message::AssistantMessage { content, .. }) = message
        else {
            return None;
        };
        let calls = content
            .iter()
            .filter_map(|item| match item {
                AssistantContent::ToolCall(call) => Some(call),
                _ => None,
            })
            .collect::<Vec<_>>();
        (calls.len() == 2).then_some((index, calls))
    }) else {
        return Err(ScenarioError::contract(
            scenario,
            format!("no assistant turn contained exactly two tool calls: {messages:?}"),
        ));
    };
    let mut names = calls
        .iter()
        .map(|call| call.function.name.as_str())
        .collect::<Vec<_>>();
    names.sort_unstable();
    if names != ["add", "subtract"] {
        return Err(ScenarioError::contract(
            scenario,
            format!("parallel turn called {names:?}, expected add and subtract"),
        ));
    }
    let results_message = messages.get(call_index + 1).ok_or_else(|| {
        ScenarioError::contract(
            scenario,
            "parallel call turn has no following result message",
        )
    })?;
    let values = tool_result_values(results_message);
    if !values.iter().any(|value| value_matches_integer(value, 7))
        || !values.iter().any(|value| value_matches_integer(value, 8))
        || values.len() != 2
    {
        return Err(ScenarioError::contract(
            scenario,
            format!("parallel result message did not contain exactly 7 and 8: {values:?}"),
        ));
    }
    let add = add_calls.load(Ordering::SeqCst);
    let subtract = subtract_calls.load(Ordering::SeqCst);
    if add != 1 || subtract != 1 {
        return Err(ScenarioError::contract(
            scenario,
            format!("execution counts were add={add}, subtract={subtract}, expected one each"),
        ));
    }
    report_from_response(scenario, started, add + subtract, response)
}

/// Runs a zero-argument tool and validates verbatim string-result handling.
pub async fn zero_argument_tool<W, T, F>(
    model: rig_core::driver::Model<W, T>,
    configure: F,
) -> Result<ScenarioReport, ScenarioError>
where
    W: rig_core::wire::Wire<Op = rig_core::operation::Completion>,
    T: rig_core::driver::Transport<W>,
    F: FnOnce(AgentBuilder) -> AgentBuilder,
{
    const SCENARIO: &str = "zero_argument_tool";
    let calls = Arc::new(AtomicUsize::new(0));
    let started = Instant::now();
    let agent = configure(AgentBuilder::new(model).temperature(0.0))
        .preamble("You must use the provided tools. Report tool outputs exactly as returned.")
        .tool(PingTool(calls.clone()))
        .max_turns(2)
        .build();
    let response = agent
        .prompt("Call the ping tool, then report the exact marker it returns.")
        .max_turns(2)
        .await?;
    let values = correlated_result_values(SCENARIO, &response)?;
    if calls.load(Ordering::SeqCst) != 1
        || !values
            .iter()
            .any(|value| value.as_str() == Some(PING_OUTPUT))
        || !response.output().contains(PING_OUTPUT)
    {
        return Err(ScenarioError::contract(
            SCENARIO,
            format!(
                "calls={}, results={values:?}, response={:?}",
                calls.load(Ordering::SeqCst),
                response.output()
            ),
        ));
    }
    report_from_response(SCENARIO, started, 1, response)
}

/// Runs string- and JSON-returning tools and validates that neither output is
/// double encoded.
pub async fn tool_output_serialization<W, T, F>(
    model: rig_core::driver::Model<W, T>,
    configure: F,
) -> Result<ScenarioReport, ScenarioError>
where
    W: rig_core::wire::Wire<Op = rig_core::operation::Completion>,
    T: rig_core::driver::Transport<W>,
    F: FnOnce(AgentBuilder) -> AgentBuilder,
{
    const SCENARIO: &str = "tool_output_serialization";
    let started = Instant::now();
    let motto_calls = Arc::new(AtomicUsize::new(0));
    let config_calls = Arc::new(AtomicUsize::new(0));
    let agent = configure(AgentBuilder::new(model).temperature(0.0))
        .preamble("You must use the provided tools before answering.")
        .tool(MottoTool(motto_calls.clone()))
        .tool(ConfigTool(config_calls.clone()))
        .max_turns(3)
        .build();
    let response = agent
        .prompt("Call fetch_motto and fetch_config, then summarize both outputs in one sentence.")
        .max_turns(3)
        .await?;
    let values = correlated_result_values(SCENARIO, &response)?;
    let expected_config = serde_json::to_value(ConfigOutput {
        service: "cassette-lab".to_string(),
        max_retries: 3,
    })?;
    let motto_ok = values
        .iter()
        .any(|value| value.as_str() == Some(MOTTO_OUTPUT));
    let config_ok = values.iter().any(|value| {
        value == &expected_config
            || value
                .as_str()
                .and_then(|text| serde_json::from_str::<serde_json::Value>(text).ok())
                .as_ref()
                == Some(&expected_config)
    });
    let motto_count = motto_calls.load(Ordering::SeqCst);
    let config_count = config_calls.load(Ordering::SeqCst);
    if !motto_ok || !config_ok || motto_count != 1 || config_count != 1 {
        return Err(ScenarioError::contract(
            SCENARIO,
            format!(
                "expected one verbatim motto and one semantic config JSON; motto_calls={motto_count}, config_calls={config_count}, values={values:?}"
            ),
        ));
    }
    report_from_response(SCENARIO, started, motto_count + config_count, response)
}

/// Runs a nested, escaped, Unicode-bearing argument payload through typed tool
/// deserialization and validates the exact semantic value received by the tool.
pub async fn complex_tool_arguments<W, T, F>(
    model: rig_core::driver::Model<W, T>,
    configure: F,
) -> Result<ScenarioReport, ScenarioError>
where
    W: rig_core::wire::Wire<Op = rig_core::operation::Completion>,
    T: rig_core::driver::Transport<W>,
    F: FnOnce(AgentBuilder) -> AgentBuilder,
{
    complex_tool_arguments_with_prompt(model, configure, COMPLEX_ARGUMENTS_PROMPT).await
}

/// The prompt [`complex_tool_arguments`] sends. It spells the values in their
/// JSON-escaped form, which a model may copy literally, backslashes included.
const COMPLEX_ARGUMENTS_PROMPT: &str = "Call store_profile with profile.name exactly `Zoë \\\"Z\\\"`, profile.tags exactly [`rust`, `東京`], mode `careful`, note containing the two lines `line one` and `line two` separated by a newline, and quote exactly `path C:\\\\tmp and \\\"quoted\\\"`. Then confirm it was stored.";

/// The same values as [`complex_tool_arguments`] sends, spelled as raw text
/// between markers, for a model that copies escapes literally.
pub const COMPLEX_ARGUMENTS_RAW_PROMPT: &str = "Call store_profile once. Each value below is raw text between <<< and >>>, with no escaping: profile.name <<<Zoë \"Z\">>>, profile.tags <<<rust>>> and <<<東京>>>, mode <<<careful>>>, note the two lines <<<line one>>> and <<<line two>>> joined by one newline, and quote <<<path C:\\tmp and \"quoted\">>>. Then confirm it was stored.";

/// [`complex_tool_arguments`] with the user prompt given: the same tool, the
/// same expected arguments, the same checks.
pub async fn complex_tool_arguments_with_prompt<W, T, F>(
    model: rig_core::driver::Model<W, T>,
    configure: F,
    prompt: &str,
) -> Result<ScenarioReport, ScenarioError>
where
    W: rig_core::wire::Wire<Op = rig_core::operation::Completion>,
    T: rig_core::driver::Transport<W>,
    F: FnOnce(AgentBuilder) -> AgentBuilder,
{
    const SCENARIO: &str = "complex_tool_arguments";
    let expected = ComplexArgs {
        profile: ComplexProfile {
            name: "Zoë \"Z\"".to_string(),
            tags: vec!["rust".to_string(), "東京".to_string()],
        },
        mode: ComplexMode::Careful,
        note: Some("line one\nline two".to_string()),
        quote: "path C:\\tmp and \"quoted\"".to_string(),
    };
    let calls = Arc::new(AtomicUsize::new(0));
    let captured = Arc::new(Mutex::new(None));
    let started = Instant::now();
    let agent = configure(AgentBuilder::new(model).temperature(0.0))
        .preamble("Use store_profile exactly once with every value supplied by the user.")
        .tool(CaptureComplexTool {
            calls: calls.clone(),
            captured: captured.clone(),
        })
        .max_turns(3)
        .build();
    let response = agent.prompt(prompt).max_turns(3).await?;
    let observed = crate::lock(&captured).clone();
    if calls.load(Ordering::SeqCst) != 1 || observed.as_ref() != Some(&expected) {
        return Err(ScenarioError::contract(
            SCENARIO,
            format!(
                "calls={}, expected={expected:?}, observed={observed:?}, response={:?}",
                calls.load(Ordering::SeqCst),
                response.output()
            ),
        ));
    }
    correlated_messages(SCENARIO, &response)?;
    report_from_response(SCENARIO, started, 1, response)
}

/// Runs the same deterministic text request through buffered and raw streaming
/// completion surfaces and validates equivalent visible content and usage.
pub async fn buffered_streaming_text_parity<W, T, A>(
    model: rig_core::driver::Model<W, T>,
    adjust: A,
) -> Result<ScenarioReport, ScenarioError>
where
    W: rig_core::wire::Wire<Op = rig_core::operation::Completion>,
    T: rig_core::driver::Transport<W>,
    A: Fn(CompletionRequest) -> CompletionRequest,
{
    const SCENARIO: &str = "buffered_streaming_text_parity";
    const PROMPT: &str = "Answer with exactly the single word Paris.";
    let started = Instant::now();
    let request = || {
        adjust(
            CompletionRequest::new(PROMPT)
                .temperature(0.0)
                .max_tokens(32),
        )
    };
    let buffered = model.call(request()).await?;
    let buffered_text = buffered
        .choice
        .iter()
        .filter_map(|item| match item {
            AssistantContent::Text(text) => Some(text.text.as_str()),
            _ => None,
        })
        .collect::<String>();

    let mut stream = model.stream(request())?;
    let mut streamed_text = String::new();
    while let Some(item) = stream.next().await {
        if let crate::streaming::Item::Event(crate::streaming::StreamEvent::Text { text, .. }) =
            item?
        {
            streamed_text.push_str(&text);
        }
    }
    let streamed_usage = Some(stream.finish().await?.usage);
    let usage = streamed_usage.ok_or_else(|| {
        ScenarioError::contract(SCENARIO, "raw stream omitted its final response metadata")
    })?;
    let normalize = |text: &str| {
        text.trim()
            .trim_matches(|character: char| !character.is_alphanumeric())
            .to_string()
    };
    let buffered_answer = normalize(&buffered_text);
    let streamed_answer = normalize(&streamed_text);
    if !buffered_answer.eq_ignore_ascii_case("Paris")
        || !streamed_answer.eq_ignore_ascii_case("Paris")
        || !buffered.usage.is_reported()
        || !usage.is_reported()
    {
        return Err(ScenarioError::contract(
            SCENARIO,
            format!(
                "buffered={buffered_text:?}, streamed={streamed_text:?}, buffered_usage={:?}, streamed_usage={usage:?}",
                buffered.usage
            ),
        ));
    }
    Ok(ScenarioReport {
        name: SCENARIO,
        tool_calls: 0,
        prompt_tokens: usage.input_tokens.unwrap_or(0),
        generated_tokens: usage.output_tokens.unwrap_or(0),
        history_messages: 0,
        duration: started.elapsed(),
        response: streamed_text,
    })
}

/// Runs Rig's structured extractor and validates both the extracted semantic
/// fields and accumulated usage.
pub async fn structured_extraction<W, T>(
    model: rig_core::driver::Model<W, T>,
    additional_params: Option<serde_json::Value>,
) -> Result<ScenarioReport, ScenarioError>
where
    W: rig_core::wire::Wire<Op = rig_core::operation::Completion>,
    T: rig_core::driver::Transport<W>,
{
    const SCENARIO: &str = "structured_extraction";
    const INPUT: &str = "Hello, my name is Ada Lovelace and I work as a mathematician.";
    let started = Instant::now();
    let mut builder = crate::agent::AgentBuilder::new(model).max_tokens(384);
    if let Some(params) = additional_params {
        builder = builder.additional_params(params);
    }
    let response = builder
        .extractor::<ExtractedPerson>()
        .retries(0)
        .extract(INPUT)
        .await?;
    validate_extraction_fields(
        SCENARIO,
        response.output.first_name.as_deref(),
        response.output.last_name.as_deref(),
        response.output.job.as_deref(),
        response.usage,
    )?;
    Ok(ScenarioReport {
        name: SCENARIO,
        tool_calls: 1,
        prompt_tokens: response.usage.input_tokens.unwrap_or(0),
        generated_tokens: response.usage.output_tokens.unwrap_or(0),
        history_messages: 0,
        duration: started.elapsed(),
        response: format!(
            "{} {} — {}",
            response.output.first_name.as_deref().unwrap_or_default(),
            response.output.last_name.as_deref().unwrap_or_default(),
            response.output.job.as_deref().unwrap_or_default()
        ),
    })
}

fn restricted_recovery_run(
    prompt: &str,
    turn: ModelTurn,
    retries: usize,
) -> Result<AgentRun, ScenarioError> {
    const SCENARIO: &str = "invalid_tool_recovery";
    let mut run = AgentRun::new(prompt)
        .max_turns(2)
        .max_invalid_tool_call_retries(retries);
    if !matches!(run.next_step()?, AgentRunStep::CallModel { .. }) {
        return Err(ScenarioError::contract(
            SCENARIO,
            "fresh AgentRun did not request a model turn",
        ));
    }
    let outcome = run.model_response(turn)?;
    let ModelTurnOutcome::NeedsResolution(context) = outcome else {
        return Err(ScenarioError::contract(
            SCENARIO,
            format!("disallowed tool call did not require resolution: {outcome:?}"),
        ));
    };
    if context.tool_name != CountingAdd::NAME {
        return Err(ScenarioError::contract(
            SCENARIO,
            format!("expected rejected add call, observed {context:?}"),
        ));
    }
    Ok(run)
}

/// Uses one real model turn to exercise fail-fast, retry exhaustion, repair,
/// rejected repair, and skip handling without executing a disallowed call.
pub async fn invalid_tool_recovery<W, T, F>(
    model: rig_core::driver::Model<W, T>,
    configure: F,
) -> Result<ScenarioReport, ScenarioError>
where
    W: rig_core::wire::Wire<Op = rig_core::operation::Completion>,
    T: rig_core::driver::Transport<W>,
    F: FnOnce(AgentBuilder) -> AgentBuilder,
{
    invalid_tool_recovery_with_choice(model, configure, ToolChoice::Required).await
}

/// [`invalid_tool_recovery`] with the agent's tool choice given, for a model
/// that rejects a forced choice (`ToolChoice::Auto`; the prompt still asks for
/// the call).
pub async fn invalid_tool_recovery_with_choice<W, T, F>(
    model: rig_core::driver::Model<W, T>,
    configure: F,
    tool_choice: ToolChoice,
) -> Result<ScenarioReport, ScenarioError>
where
    W: rig_core::wire::Wire<Op = rig_core::operation::Completion>,
    T: rig_core::driver::Transport<W>,
    F: FnOnce(AgentBuilder) -> AgentBuilder,
{
    const SCENARIO: &str = "invalid_tool_recovery";
    const PROMPT: &str = "Call the add tool exactly once with x=2 and y=3. Do not call sum.";
    let started = Instant::now();
    let add_calls = Arc::new(AtomicUsize::new(0));
    let sum_calls = Arc::new(AtomicUsize::new(0));
    let agent = configure(AgentBuilder::new(model).temperature(0.0))
        .preamble(FORCE_TOOLS_PREAMBLE)
        .tool(CountingAdd(add_calls.clone()))
        .tool(CountingSum(sum_calls.clone()))
        .tool_choice(tool_choice)
        .build();
    let captured = Arc::new(Mutex::new(None));
    let stopped = agent
        .prompt(PROMPT)
        .add_hook(ConformanceHook::CaptureTurn(captured.clone()))
        .run()
        .await;
    if !matches!(stopped, Err(PromptError::Cancelled { .. })) {
        return Err(ScenarioError::contract(
            SCENARIO,
            format!("capture hook did not stop after the model response: {stopped:?}"),
        ));
    }
    let response = crate::lock(&captured).take().ok_or_else(|| {
        ScenarioError::contract(SCENARIO, "capture hook observed no model response")
    })?;
    let emitted = response
        .choice
        .iter()
        .filter(|item| {
            matches!(item, AssistantContent::ToolCall(call) if call.function.name == CountingAdd::NAME)
        })
        .count();
    if emitted != 1 {
        return Err(ScenarioError::contract(
            SCENARIO,
            format!(
                "model emitted {emitted} add calls, response={:?}",
                response.choice
            ),
        ));
    }
    let executable = BTreeSet::from([CountingAdd::NAME.to_string(), CountingSum::NAME.to_string()]);
    let only_sum = ToolChoice::Specific {
        function_names: vec![
            rig_core::message::ToolName::new(CountingSum::NAME)
                .map_err(|error| ScenarioError::contract(SCENARIO, error.to_string()))?,
        ],
    };
    let policy = TurnPolicy::new(executable, Some(only_sum), None)
        .map_err(|error| ScenarioError::contract(SCENARIO, error.to_string()))?;
    let turn = ModelTurn { policy, ..response };

    let mut fail = restricted_recovery_run(PROMPT, turn.clone(), 0)?;
    let error = expect_err(
        SCENARIO,
        fail.resolve_invalid_tool_call(InvalidToolCallAction::fail()),
        "fail action",
    )?;
    validate_unknown_tool_failure(&error, CountingAdd::NAME, &[CountingSum::NAME])?;

    let mut retry = restricted_recovery_run(PROMPT, turn.clone(), 0)?;
    let error = expect_err(
        SCENARIO,
        retry.resolve_invalid_tool_call(InvalidToolCallAction::retry("choose an allowed tool")),
        "exhausted retry",
    )?;
    validate_unknown_tool_failure(&error, CountingAdd::NAME, &[CountingSum::NAME])?;

    let mut rejected_repair = restricted_recovery_run(PROMPT, turn.clone(), 0)?;
    let error = expect_err(
        SCENARIO,
        rejected_repair.resolve_invalid_tool_call(InvalidToolCallAction::repair("missing")),
        "disallowed repair",
    )?;
    validate_unknown_tool_failure(&error, "missing", &[CountingSum::NAME])?;

    let mut repaired = restricted_recovery_run(PROMPT, turn.clone(), 0)?;
    if !matches!(
        repaired.resolve_invalid_tool_call(InvalidToolCallAction::repair(CountingSum::NAME))?,
        ModelTurnOutcome::Continue { .. }
    ) {
        return Err(ScenarioError::contract(
            SCENARIO,
            "valid repair did not continue",
        ));
    }
    let AgentRunStep::CallTools { calls } = repaired.next_step()? else {
        return Err(ScenarioError::contract(
            SCENARIO,
            "valid repair did not produce pending tool execution",
        ));
    };
    let repaired_call = calls.first();
    if calls.len() != 1
        || !repaired_call.is_some_and(|call| {
            matches!(call, PendingToolCall::Execute(call) if call.name() == CountingSum::NAME)
        })
    {
        return Err(ScenarioError::contract(
            SCENARIO,
            format!("repaired pending calls were incorrect: {calls:?}"),
        ));
    }

    let mut skipped = restricted_recovery_run(PROMPT, turn.clone(), 0)?;
    if !matches!(
        skipped.resolve_invalid_tool_call(InvalidToolCallAction::skip("disabled for this turn"))?,
        ModelTurnOutcome::Continue { .. }
    ) {
        return Err(ScenarioError::contract(SCENARIO, "skip did not continue"));
    }
    // A whole-turn skip answers every call, so the run asks the model again.
    let step = skipped.next_step()?;
    let skipped_answered = matches!(
        skipped.messages().last().map(|message| &**message),
        Some(Message::User { content }) if content.len() == 1
    );
    if !matches!(step, AgentRunStep::CallModel { .. }) || !skipped_answered {
        return Err(ScenarioError::contract(
            SCENARIO,
            format!("skip did not answer the turn and continue: {step:?}"),
        ));
    }
    if add_calls.load(Ordering::SeqCst) != 0 || sum_calls.load(Ordering::SeqCst) != 0 {
        return Err(ScenarioError::contract(
            SCENARIO,
            "recovery scenario executed a tool body",
        ));
    }

    Ok(ScenarioReport {
        name: SCENARIO,
        tool_calls: emitted,
        prompt_tokens: turn.usage.input_tokens.unwrap_or(0),
        generated_tokens: turn.usage.output_tokens.unwrap_or(0),
        history_messages: 2,
        duration: started.elapsed(),
        response: "fail, retry, repair, rejected repair, and skip passed".to_string(),
    })
}

/// Exercises chained argument/result rewrites and a first-turn-only request
/// patch. Completion proves `tool_choice=Required` did not leak to turn two.
pub async fn hook_rewrites_and_request_patch<W, T, F>(
    model: rig_core::driver::Model<W, T>,
    configure: F,
) -> Result<ScenarioReport, ScenarioError>
where
    W: rig_core::wire::Wire<Op = rig_core::operation::Completion>,
    T: rig_core::driver::Transport<W>,
    F: FnOnce(AgentBuilder) -> AgentBuilder,
{
    hook_rewrites_and_request_patch_with_choice(model, configure, ToolChoice::Required).await
}

/// [`hook_rewrites_and_request_patch`] with the first-turn patch's tool
/// choice given, for a model that rejects a forced choice (`ToolChoice::Auto`:
/// the patch still narrows the active tools on turn one only).
pub async fn hook_rewrites_and_request_patch_with_choice<W, T, F>(
    model: rig_core::driver::Model<W, T>,
    configure: F,
    first_turn_choice: ToolChoice,
) -> Result<ScenarioReport, ScenarioError>
where
    W: rig_core::wire::Wire<Op = rig_core::operation::Completion>,
    T: rig_core::driver::Transport<W>,
    F: FnOnce(AgentBuilder) -> AgentBuilder,
{
    const SCENARIO: &str = "hook_rewrites_and_request_patch";
    let started = Instant::now();
    let calls = Arc::new(AtomicUsize::new(0));
    let observed = Arc::new(Mutex::new(Vec::new()));
    let agent = configure(AgentBuilder::new(model).temperature(0.0))
        .preamble("Use add for arithmetic and report only the tool result.")
        .tool(CountingAdd(calls.clone()))
        .max_turns(3)
        .build();
    let response = agent
        .prompt("Use add once for x=1 and y=1, then report what the tool returns.")
        .max_turns(3)
        .add_hook(ConformanceHook::FirstTurnPatch(
            RequestPatch::new()
                .active_tools([CountingAdd::NAME])
                .tool_choice(first_turn_choice),
        ))
        .add_hook(ConformanceHook::RewriteArg {
            key: "x",
            value: serde_json::json!(7),
        })
        .add_hook(ConformanceHook::RewriteArg {
            key: "y",
            value: serde_json::json!(8),
        })
        .add_hook(ConformanceHook::ObserveArgs(observed.clone()))
        .add_hook(ConformanceHook::ReplaceResult("portable-redacted"))
        .add_hook(ConformanceHook::WrapResult)
        .await?;
    let observations = crate::lock(&observed).clone();
    validate_rewritten_arguments(
        SCENARIO,
        &observations,
        &serde_json::json!({ "x": 7, "y": 8 }),
    )?;
    let messages = response.messages.as_slice();
    if messages.is_empty() {
        return Err(ScenarioError::contract(
            SCENARIO,
            "extended hook run omitted message history",
        ));
    }
    let results = messages
        .iter()
        .flat_map(tool_result_values)
        .collect::<Vec<_>>();
    if calls.load(Ordering::SeqCst) != 1
        || !results
            .iter()
            .any(|value| value == &serde_json::json!("[portable-redacted]"))
        || response.completion_calls.len() != 2
    {
        return Err(ScenarioError::contract(
            SCENARIO,
            format!(
                "calls={}, completion_calls={}, results={results:?}, output={:?}",
                calls.load(Ordering::SeqCst),
                response.completion_calls.len(),
                response.output()
            ),
        ));
    }
    report_from_response(SCENARIO, started, 1, response)
}

/// Exercises post-execution cancellation and max-turn diagnostics through the
/// public agent driver using real model-emitted calls.
pub async fn cancellation_and_max_turns<W, T, F>(
    model: rig_core::driver::Model<W, T>,
    configure: F,
) -> Result<ScenarioReport, ScenarioError>
where
    W: rig_core::wire::Wire<Op = rig_core::operation::Completion>,
    T: rig_core::driver::Transport<W>,
    F: Fn(AgentBuilder) -> AgentBuilder,
{
    const SCENARIO: &str = "cancellation_and_max_turns";
    const REASON: &str = "portable result veto";
    let started = Instant::now();
    let cancelled_calls = Arc::new(AtomicUsize::new(0));
    let cancelled_agent = configure(AgentBuilder::new(model.clone()).temperature(0.0))
        .preamble("Use add for arithmetic; never calculate by hand.")
        .tool(CountingAdd(cancelled_calls.clone()))
        .build();
    let cancelled = expect_err(
        SCENARIO,
        cancelled_agent
            .prompt("Use add once to compute x=20 plus y=22.")
            .max_turns(2)
            .add_hook(ConformanceHook::StopAfterResult(REASON))
            .await,
        "result cancellation",
    )?;
    validate_cancelled_failure(&cancelled, REASON, CountingAdd::NAME)?;

    let max_turn_calls = Arc::new(AtomicUsize::new(0));
    let max_turn_agent = configure(AgentBuilder::new(model).temperature(0.0))
        .preamble("Use add for arithmetic; never calculate by hand.")
        .tool(CountingAdd(max_turn_calls.clone()))
        .build();
    let max_turn = expect_err(
        SCENARIO,
        max_turn_agent
            .prompt("Use add once to compute x=20 plus y=22, then report the result.")
            .max_turns(1)
            .await,
        "one-turn budget",
    )?;
    validate_max_turns_failure(&max_turn, 1)?;
    let cancelled_count = cancelled_calls.load(Ordering::SeqCst);
    let max_turn_count = max_turn_calls.load(Ordering::SeqCst);
    if cancelled_count != 1 || max_turn_count != 1 {
        return Err(ScenarioError::contract(
            SCENARIO,
            format!("cancelled executions={cancelled_count}, max-turn executions={max_turn_count}"),
        ));
    }
    Ok(ScenarioReport {
        name: SCENARIO,
        tool_calls: cancelled_count + max_turn_count,
        prompt_tokens: 0,
        generated_tokens: 0,
        history_messages: 4,
        duration: started.elapsed(),
        response: "post-result cancellation and max-turn diagnostics passed".to_string(),
    })
}

/// Runs the portable optional-argument tool scenario.
///
/// `configure` is deliberately outside the scenario so a provider suite can
/// attach transport-only settings without putting them into the shared model
/// contract.
pub async fn optional_argument<W, T, F>(
    model: rig_core::driver::Model<W, T>,
    configure: F,
) -> Result<ScenarioReport, ScenarioError>
where
    W: rig_core::wire::Wire<Op = rig_core::operation::Completion>,
    T: rig_core::driver::Transport<W>,
    F: FnOnce(AgentBuilder) -> AgentBuilder,
{
    let calls = Arc::new(AtomicUsize::new(0));
    let started = Instant::now();
    let agent = configure(AgentBuilder::new(model))
        .preamble("Use the repeat_text tool whenever asked to repeat text.")
        .tool(RepeatTool(calls.clone()))
        .max_turns(4)
        .build();
    let result = agent
        .prompt(
            "Use the repeat_text tool to repeat the word \"banana\" 3 times, then show me the exact result.",
        )
        .await?;
    let response = result.output();
    let tool_calls = calls.load(Ordering::SeqCst);
    if tool_calls == 0
        || response.matches("banana").count() < 1
        || !has_tool_roundtrip(&result.messages)
    {
        return Err(ScenarioError::contract(
            "optional_argument",
            format!("calls={tool_calls}, response={response:?}"),
        ));
    }
    report_from_response("optional_argument", started, tool_calls, result)
}

/// Runs a portable two-tool sequential arithmetic scenario.
pub async fn sequential_tools<W, T, F>(
    model: rig_core::driver::Model<W, T>,
    configure: F,
) -> Result<ScenarioReport, ScenarioError>
where
    W: rig_core::wire::Wire<Op = rig_core::operation::Completion>,
    T: rig_core::driver::Transport<W>,
    F: FnOnce(AgentBuilder) -> AgentBuilder,
{
    let add_calls = Arc::new(AtomicUsize::new(0));
    let multiply_calls = Arc::new(AtomicUsize::new(0));
    let started = Instant::now();
    let agent = configure(AgentBuilder::new(model))
        .preamble(
            "You are a calculator. Use the add and multiply tools for arithmetic; never compute by hand.",
        )
        .tool(AddTool(add_calls.clone()))
        .tool(MultiplyTool(multiply_calls.clone()))
        .max_turns(6)
        .build();
    let result = agent
        .prompt(
            "Compute (4 + 6) * 2. First call the add tool, then call the multiply tool on the result. Tell me the final number.",
        )
        .await?;
    let response = result.output();
    let add = add_calls.load(Ordering::SeqCst);
    let multiply = multiply_calls.load(Ordering::SeqCst);
    if add == 0
        || multiply == 0
        || !response.contains("20")
        || !has_tool_roundtrip(&result.messages)
    {
        return Err(ScenarioError::contract(
            "sequential_tools",
            format!("add={add}, multiply={multiply}, response={response:?}"),
        ));
    }
    report_from_response("sequential_tools", started, add + multiply, result)
}

/// Runs a tool through Rig's multi-turn streaming agent driver.
pub async fn streaming_tool<W, T, F>(
    model: rig_core::driver::Model<W, T>,
    configure: F,
) -> Result<ScenarioReport, ScenarioError>
where
    W: rig_core::wire::Wire<Op = rig_core::operation::Completion>,
    T: rig_core::driver::Transport<W>,
    F: FnOnce(AgentBuilder) -> AgentBuilder,
{
    let calls = Arc::new(AtomicUsize::new(0));
    let started = Instant::now();
    let agent = configure(AgentBuilder::new(model))
        .preamble("Use the add tool for arithmetic; do not calculate by hand.")
        .tool(AddTool(calls.clone()))
        .max_turns(4)
        .build();
    let mut drained = drain_conformance_stream(
        "streaming_tool",
        agent
            .prompt("Use add to calculate 17 + 25, then state the final number.")
            .max_turns(4)
            .stream(),
    )
    .await?;
    let result = drained.response;
    let response = result.output();
    let history_messages = result.messages.len();
    let tool_calls = calls.load(Ordering::SeqCst);
    drained.call_ids.sort();
    drained.result_ids.sort();
    let correlated_stream = !drained.call_ids.is_empty() && drained.call_ids == drained.result_ids;
    let correlated_history = validate_tool_correlation("streaming_tool", &result.messages).is_ok();
    if tool_calls == 0
        || !response.contains("42")
        || history_messages < 4
        || drained.final_count != 1
        || !correlated_stream
        || !correlated_history
        || drained.completion_usage != result.usage
        || result.completion_calls.is_empty()
    {
        return Err(ScenarioError::contract(
            "streaming_tool",
            format!(
                "calls={tool_calls}, final_count={}, streamed_call_ids={:?}, streamed_result_ids={:?}, completion_usage={:?}, final_usage={:?}, history_messages={history_messages}, response={response:?}",
                drained.final_count,
                drained.call_ids,
                drained.result_ids,
                drained.completion_usage,
                result.usage
            ),
        ));
    }
    report_from_response("streaming_tool", started, tool_calls, result)
}

async fn run_structured_after_tool<W, T, F>(
    scenario: &'static str,
    model: rig_core::driver::Model<W, T>,
    configure: F,
    streaming: bool,
) -> Result<ScenarioReport, ScenarioError>
where
    W: rig_core::wire::Wire<Op = rig_core::operation::Completion>,
    T: rig_core::driver::Transport<W>,
    F: FnOnce(AgentBuilder) -> AgentBuilder,
{
    let calls = Arc::new(AtomicUsize::new(0));
    let started = Instant::now();
    let agent = configure(AgentBuilder::new(model))
        .preamble(
            "Use add for arithmetic, then finish by calling the structured output tool exactly once.",
        )
        .output_schema::<ArithmeticResult>()
        .output_mode(OutputMode::Tool)
        .tool(AddTool(calls.clone()))
        .max_turns(5)
        .build();
    let prompt = agent
        .prompt("Use add to calculate 19 + 23. Return answer=42 and a short optional explanation.")
        .max_turns(5);
    let (result, final_count) = if streaming {
        let drained = drain_conformance_stream(scenario, prompt.stream()).await?;
        (drained.response, drained.final_count)
    } else {
        (prompt.await?, 1)
    };
    let response = result.output();
    let parsed: ArithmeticResult = serde_json::from_str(&response)?;
    let tool_calls = calls.load(Ordering::SeqCst);
    if tool_calls == 0
        || final_count != 1
        || parsed.answer != 42
        || !has_tool_roundtrip(&result.messages)
    {
        return Err(ScenarioError::contract(
            scenario,
            format!("calls={tool_calls}, final_count={final_count}, response={response:?}"),
        ));
    }
    let _ = parsed.explanation;
    report_from_response(scenario, started, tool_calls + 1, result)
}

/// Runs a normal tool followed by Rig's synthetic structured-output tool.
pub async fn structured_after_tool<W, T, F>(
    model: rig_core::driver::Model<W, T>,
    configure: F,
) -> Result<ScenarioReport, ScenarioError>
where
    W: rig_core::wire::Wire<Op = rig_core::operation::Completion>,
    T: rig_core::driver::Transport<W>,
    F: FnOnce(AgentBuilder) -> AgentBuilder,
{
    run_structured_after_tool("structured_after_tool", model, configure, false).await
}

/// Runs all portable tool-choice modes directly against a completion model.
pub async fn tool_choice_modes<W, T, A>(
    model: rig_core::driver::Model<W, T>,
    adjust: A,
) -> Result<ScenarioReport, ScenarioError>
where
    W: rig_core::wire::Wire<Op = rig_core::operation::Completion>,
    T: rig_core::driver::Transport<W>,
    A: Fn(CompletionRequest) -> CompletionRequest,
{
    let tool_name = |name: &str| {
        rig_core::message::ToolName::new(name)
            .map_err(|error| ScenarioError::contract("tool_choice_modes", error.to_string()))
    };
    let definition = |name: rig_core::message::ToolName| ToolDefinition {
        description: format!("Return the supplied integer using {name}."),
        name,
        parameters: serde_json::json!({
            "type": "object",
            "properties": {"value": {"type": "integer"}},
            "required": ["value"]
        }),
        annotations: Default::default(),
        strict: None,
        provenance: None,
    };
    let tools = vec![
        definition(tool_name("alpha")?),
        definition(tool_name("beta")?),
    ];
    let started = Instant::now();
    let none = model
        .call(adjust(
            CompletionRequest::new("Answer with only the number 4. Do not call a function.")
                .tools(tools.clone())
                .tool_choice(ToolChoice::None)
                .temperature(0.0)
                .max_tokens(64),
        ))
        .await?;
    if none
        .choice
        .iter()
        .any(|item| matches!(item, AssistantContent::ToolCall(_)))
    {
        return Err(ScenarioError::contract(
            "tool_choice_modes",
            "tool_choice none emitted a tool call",
        ));
    }

    let required = model
        .call(adjust(
            CompletionRequest::new("Call alpha with value 7.")
                .tools(tools.clone())
                .tool_choice(ToolChoice::Required)
                .temperature(0.0)
                .max_tokens(96),
        ))
        .await?;
    let required_calls = required
        .choice
        .iter()
        .filter(|item| matches!(item, AssistantContent::ToolCall(_)))
        .count();
    if required_calls == 0 {
        return Err(ScenarioError::contract(
            "tool_choice_modes",
            "tool_choice required emitted no tool call",
        ));
    }

    let specific = model
        .call(adjust(
            CompletionRequest::new("Call beta with value 9.")
                .tools(tools)
                .tool_choice(ToolChoice::Specific {
                    function_names: vec![tool_name("beta")?],
                })
                .temperature(0.0)
                .max_tokens(96),
        ))
        .await?;
    let specific_calls = specific
        .choice
        .iter()
        .filter_map(|item| match item {
            AssistantContent::ToolCall(call) => Some(call),
            _ => None,
        })
        .collect::<Vec<_>>();
    if specific_calls.is_empty()
        || specific_calls
            .iter()
            .any(|call| call.function.name != "beta")
    {
        return Err(ScenarioError::contract(
            "tool_choice_modes",
            "specific tool choice did not select only beta",
        ));
    }

    let usage = none.usage + required.usage + specific.usage;
    Ok(ScenarioReport {
        name: "tool_choice_modes",
        tool_calls: required_calls + specific_calls.len(),
        prompt_tokens: usage.input_tokens.unwrap_or(0),
        generated_tokens: usage.output_tokens.unwrap_or(0),
        history_messages: 0,
        duration: started.elapsed(),
        response: "none, required, and specific modes passed".to_string(),
    })
}

/// Runs a streamed real-tool turn followed by Rig's synthetic output tool.
pub async fn streaming_structured_after_tool<W, T, F>(
    model: rig_core::driver::Model<W, T>,
    configure: F,
) -> Result<ScenarioReport, ScenarioError>
where
    W: rig_core::wire::Wire<Op = rig_core::operation::Completion>,
    T: rig_core::driver::Transport<W>,
    F: FnOnce(AgentBuilder) -> AgentBuilder,
{
    run_structured_after_tool("streaming_structured_after_tool", model, configure, true).await
}

#[cfg(test)]
mod tests;
