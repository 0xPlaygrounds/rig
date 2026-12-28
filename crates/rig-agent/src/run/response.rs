//! Per-call accounting, final run responses, and prompting errors.
//!
//! ```
//! use rig_agent::run::response::PromptResponse;
//! let response = PromptResponse::new("done", Default::default());
//! assert_eq!(response.output(), "done");
//! ```

use rig_core::completion::{FinishReason, ResponseIdentity, Usage};
use rig_core::error::{ProviderError, ResponseFault};
use rig_core::message::{AssistantContent, Message, Origin, StopReason, ToolName};
use rig_core::tool::validate::Problem;
use serde::{Deserialize, Serialize};

use super::policy::arguments_parse_error;

/// One completion call of a run: what was asked and what came back.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompletionCall {
    /// Zero-based index of the completion request within this agent run.
    pub call_index: usize,
    /// The wire, provider and model that produced this attempt, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<Origin>,
    /// Token usage reported for this completion request.
    ///
    /// A counter the provider did not report is `None`; a reported zero is
    /// `Some(0)`. Every counter is `None` when no usage was reported at all.
    pub usage: Usage,
    /// The response and transport request ids this call reported.
    #[serde(flatten)]
    pub identity: ResponseIdentity,
    /// Why this call stopped generating, or `None` if unreported.
    /// Retained per call so callers can identify which attempt was truncated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<FinishReason>,
    /// This attempt's provider response payload, as defined by
    /// [`rig_core::completion::CompletionResponse::raw`]. A stream without a
    /// terminal response produces no completion-call entry.
    pub raw: serde_json::Value,
}

impl CompletionCall {
    /// Create details for one completion request in an agent run, carrying
    /// the provider's own response `raw` (see [`Self::raw`]). Origin, identity,
    /// and finish reason start unset.
    pub fn new(call_index: usize, usage: Usage, raw: serde_json::Value) -> Self {
        Self {
            call_index,
            origin: None,
            usage,
            identity: ResponseIdentity::default(),
            finish_reason: None,
            raw,
        }
    }

    /// Attach the origin of this call's response.
    pub fn with_origin(mut self, origin: impl Into<Option<Origin>>) -> Self {
        self.origin = origin.into();
        self
    }
}

/// Final run output and accounting, returned by awaited runs and terminal
/// `MultiTurnStreamItem::FinalResponse` stream items.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromptResponse {
    /// Aggregated token usage across the whole run.
    pub usage: Usage,
    /// Successfully completed completion requests made by this agent run.
    ///
    /// `usage` remains the aggregate across the whole run. Use the last
    /// entry's usage to inspect the final completion request's prompt/context
    /// length. An entry whose counters are all `None` means the provider
    /// reported no usage metrics for that request.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub completion_calls: Vec<CompletionCall>,
    /// The run's transcript: the prompt, every accepted assistant turn, every
    /// committed tool result and the corrective feedback of any retried turn,
    /// excluding the input history the run started from: what a caller keeping
    /// the conversation appends to it. Empty only for a response built without
    /// a run behind it.
    #[serde(default)]
    pub messages: Vec<Message>,
    /// Structured assistant content for the final turn: its text,
    /// reasoning, images, and other parts. In output-tool mode the model's
    /// prose and tool calls are replaced by one text part holding the
    /// serialized structured output. [`output`](Self::output) is derived
    /// from it.
    pub content: Vec<AssistantContent>,
    /// Number of synthetic output-tool calls in the turn that finalized this
    /// response. Kept crate-private because it is runner bookkeeping rather
    /// than provider-facing response content.
    #[serde(skip)]
    pub(crate) output_tool_calls: usize,
}

impl std::fmt::Display for PromptResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.output().fmt(f)
    }
}

impl PromptResponse {
    /// A response whose final turn is the single text part `output`, with the
    /// run's `usage`.
    pub fn new(output: impl Into<String>, usage: Usage) -> Self {
        Self::from_content(vec![AssistantContent::text(output)], usage)
    }

    /// A response whose final turn is `content`.
    pub(crate) fn from_content(content: Vec<AssistantContent>, usage: Usage) -> Self {
        Self {
            content,
            usage,
            completion_calls: Vec::new(),
            messages: Vec::new(),
            output_tool_calls: 0,
        }
    }

    /// Record how many times the output tool was called.
    pub(crate) fn with_output_tool_calls(mut self, count: usize) -> Self {
        self.output_tool_calls = count;
        self
    }

    /// How many times the output tool was called.
    pub fn output_tool_calls(&self) -> usize {
        self.output_tool_calls
    }

    /// The concatenated text parts of [`content`](Self::content). In
    /// output-tool mode this is the serialized structured output.
    pub fn output(&self) -> String {
        AssistantContent::concat_text(&self.content)
    }

    /// Number of completion requests this agent run made.
    pub fn requests(&self) -> usize {
        self.completion_calls.len()
    }
}

/// Replace an output submission and its accompanying prose with the final
/// answer, preserving reasoning, images and other non-text parts in order.
pub(crate) fn output_content(
    mut choice: Vec<AssistantContent>,
    output: String,
) -> Vec<AssistantContent> {
    choice.retain(|item| {
        !matches!(
            item,
            AssistantContent::ToolCall(_) | AssistantContent::Text(_)
        )
    });
    choice.push(AssistantContent::text(output));
    choice
}

use thiserror::Error;

/// Why an agent run failed, whether it was awaited or streamed.
///
/// Variants that wrap another error display it unchanged and forward its
/// source.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum PromptError {
    /// A provider completion failed.
    #[error(transparent)]
    Provider(ProviderError),

    /// Structured effect failure from a handler, a hook, or a stream item. A
    /// relayed provider failure arrives as its report.
    #[error(transparent)]
    Report(#[from] rig_core::error::ErrorReport),

    /// The run's conversation could not be loaded from its memory store,
    /// before any model call, or the finished run could not be saved there
    /// ([`AgentBuilder::memory`](crate::AgentBuilder::memory)). The run did
    /// not succeed. A failed save may already have set aside a torn last
    /// line the log ended in (to `recovered/` in the store) and stored the
    /// blobs of the run's images. Its own append is ambiguously applied:
    /// a short write can leave complete records before any torn tail (only
    /// a torn tail is set aside on the next save), and a remote store that
    /// applied the append before failing to answer may hold all of it.
    #[error("the conversation memory failed: {error}")]
    Memory {
        /// Why the store refused or failed, such as
        /// [`SessionError::Changed`](rig_memory::SessionError::Changed) when
        /// another run saved to the log after this one loaded it.
        #[source]
        error: rig_memory::SessionError,
        /// The finished run whose save failed; `None` when the load did.
        response: Option<Box<PromptResponse>>,
    },

    /// The run exhausted its total model-call budget.
    #[error("reached the max turns limit of {max_turns}")]
    MaxTurns {
        /// Configured total model-call budget.
        max_turns: usize,
        /// Canonical history available when the budget was exhausted.
        chat_history: Vec<Message>,
        /// Prompt for the call that could not be dispatched.
        prompt: Message,
    },

    /// The run was cancelled.
    #[error("the run was cancelled: {reason}")]
    Cancelled {
        /// The run's history at cancellation, every tool call answered
        /// (closed by [`repair`](rig_core::conversation::pairing::repair)).
        chat_history: Vec<Message>,
        /// Human-readable cancellation reason.
        reason: String,
    },

    /// The final answer missed the run's output schema, as
    /// [`rig_core::tool::validate::validate`] checks it, once the
    /// output-retry budget was spent. `Display` counts problems; inspect the
    /// fields for the answer, tool and potentially sensitive diagnostics.
    #[error("the answer does not satisfy the output schema (problems: {})", .problems.len())]
    OutputSchemaMismatch {
        /// The whole answer: the text, or the output tool call's arguments,
        /// re-serialized from their parsed JSON (key order and spacing may
        /// differ from the model's), or their raw text when they are not a
        /// JSON object.
        output: String,
        /// The output tool the model called, or `None` for a text answer.
        output_tool: Option<String>,
        /// Every problem found. Within an object, the problems of its fields
        /// come first, in the parsed answer's key order (sorted by key unless
        /// the build enables serde_json's `preserve_order`), then its missing
        /// required fields, in the schema's `required` order.
        problems: Vec<Problem>,
        /// Canonical history at failure, without the refused answer.
        chat_history: Vec<Message>,
    },

    /// The model attempted to call a tool unavailable for the current turn.
    #[error(
        "model attempted to call unknown or disallowed tool `{tool_name}`. Available tools: {available_tools:?}. Allowed tools for this turn: {allowed_tools:?}"
    )]
    UnknownToolCall {
        /// Tool name emitted by the model.
        tool_name: String,
        /// Tools registered on the runtime.
        available_tools: Vec<String>,
        /// Exact immutable set allowed for this turn.
        allowed_tools: Vec<String>,
        /// Canonical history available at failure.
        chat_history: Vec<Message>,
    },

    /// The model called a tool with arguments that are not a JSON object:
    /// on more consecutive turns than the run retries, or once where nothing
    /// answers such a call.
    #[error(
        "tool `{tool_name}` was called with arguments that are not a JSON object{}: {problem}",
        past_retries(.turns, .retries)
    )]
    MalformedToolCall {
        /// The tool the model named.
        tool_name: String,
        /// What the JSON parser rejects in the arguments.
        problem: String,
        /// How many turns in a row called a tool so, this one included.
        turns: usize,
        /// The retries the run allowed, all spent; `None` when the call was
        /// not to be retried.
        retries: Option<usize>,
    },

    /// The run's own reader of the answer, such as a custom deserializer,
    /// refused what the model answered.
    #[error("structured output rejected")]
    OutputRejected,

    /// An invariant of the run did not hold: a bug in Rig, or in a driver
    /// that steps an [`AgentRun`](super::AgentRun) out of order. No model
    /// caused it, and no retry mends it.
    #[error("{detail}")]
    Invariant {
        /// What did not hold.
        detail: &'static str,
    },
}

/// The part of [`PromptError::MalformedToolCall`]'s text on the retries.
fn past_retries(turns: &usize, retries: &Option<usize>) -> String {
    retries.map_or_else(String::new, |retries| {
        format!(" on {turns} consecutive turns, more than the {retries} retries allowed")
    })
}

/// The problems as one line, `; `-separated.
pub(crate) fn join_problems(problems: &[Problem]) -> String {
    problems
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("; ")
}

/// A relayed failure is the report the origin sent.
impl From<ProviderError> for PromptError {
    fn from(error: ProviderError) -> Self {
        match error {
            ProviderError::Relayed(report) => Self::Report(*report),
            error => Self::Provider(error),
        }
    }
}

impl PromptError {
    /// A call of `tool` whose arguments `raw` are not a JSON object.
    pub(crate) fn malformed_call(
        tool: &ToolName,
        raw: &str,
        turns: usize,
        retries: Option<usize>,
    ) -> Self {
        Self::MalformedToolCall {
            tool_name: tool.to_string(),
            problem: arguments_parse_error(raw),
            turns,
            retries,
        }
    }

    /// The turn failed ([`turn_failure`](rig_core::message::turn_failure))
    /// for `reason`: the provider ended it so at `stop`, or cut it before an
    /// answer.
    pub(crate) fn failed_turn(stop: Option<&StopReason>, reason: String) -> Self {
        let fault = if stop.is_some_and(StopReason::is_failure) {
            ResponseFault::Refused
        } else {
            ResponseFault::Missing
        };
        fault.because(reason).into()
    }

    /// Build a [`PromptError::Cancelled`]. A driver gets the history from
    /// [`AgentRun::cancel_error`](super::AgentRun::cancel_error), or closes
    /// its own with [`repair`](rig_core::conversation::pairing::repair).
    pub fn cancelled(chat_history: Vec<Message>, reason: impl Into<String>) -> Self {
        Self::Cancelled {
            chat_history,
            reason: reason.into(),
        }
    }
}

impl From<&PromptError> for rig_core::error::OperationalError {
    fn from(error: &PromptError) -> Self {
        use rig_core::error::{ErrorKind, FailureClass};
        use rig_core::tool::ToolErrorKind;

        let (kind, class) = match error {
            PromptError::Provider(provider) => return Self::from(provider),
            PromptError::Report(report) => return Self::from(report),
            PromptError::Memory { .. } | PromptError::MaxTurns { .. } => {
                (ErrorKind::Other, FailureClass::Final)
            }
            PromptError::Cancelled { .. } => (ErrorKind::Cancelled, FailureClass::Cancelled),
            PromptError::OutputSchemaMismatch { .. }
            | PromptError::MalformedToolCall { .. }
            | PromptError::OutputRejected => (ErrorKind::Response, FailureClass::Final),
            PromptError::Invariant { .. } => (ErrorKind::Internal, FailureClass::Final),
            PromptError::UnknownToolCall { .. } => (
                ErrorKind::Tool(ToolErrorKind::NotFound),
                FailureClass::Final,
            ),
        };
        Self {
            kind,
            class,
            http_status: None,
        }
    }
}
