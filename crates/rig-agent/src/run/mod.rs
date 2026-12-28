//! Serializable, sans-I/O state machine for model turns, tool recovery, and history.
//!
//! Drivers act on [`AgentRunStep`] and supply responses or tool results before
//! advancing. A run owns no models, tools, or hooks; drivers
//! provide those services and lifecycle policy.
//!
//! ```
//! use rig_agent::run::{AgentRun, AgentRunStep};
//! let mut run = AgentRun::new("What is 2+2?").max_turns(3);
//! assert!(matches!(run.next_step()?, AgentRunStep::CallModel { turn: 1, .. }));
//! # Ok::<(), rig_agent::run::PromptError>(())
//! ```

mod calls;
mod committed;
pub mod output;
pub mod patch;
pub mod prepare;
pub mod spec;
pub use spec::UnhandledInvalidToolCall;
pub(crate) mod transcript;

mod batch;
use batch::{ToolBatch, ToolSlot};

pub use calls::{ExecCall, MalformedCall, PendingToolCall, ToolAnswer};
pub use committed::{CommittedItem, project};
pub use output::OutputMode;
pub use patch::RequestPatch;
pub use prepare::{PreparedRequest, prepare_request};
pub use spec::RunSpec;

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use rig_core::completion::{CompletionResponse, FinishReason, ToolDefinition};

use rig_core::conversation::Aside;
use rig_core::message::{
    AssistantContent, AssistantMessage, CallId, Origin, StopReason, ToolCall, ToolName, UserContent,
};
use rig_core::tool::feedback::{
    invalid_arguments_feedback, invalid_call_feedback, not_executed, output_limit_feedback,
    tool_result_message,
};

use calls::AnswerKind;

use rig_core::completion::{Message, ResponseIdentity, Usage};
pub mod policy;
pub mod response;
pub mod streamed;

pub use policy::{
    InvalidToolCallAction, InvalidToolCallContext, InvalidToolCallReason, RetryRequest, TurnPolicy,
};
pub use response::{CompletionCall, PromptError, PromptResponse};
use rig_core::completion::message::turn_failure;
use rig_core::structured_output;
use rig_core::tool::validate::Problem;
use transcript::{assistant_message, assistant_turn};

pub use streamed::{
    Forwarded, PartialStreamedTurn, StreamedInvalidToolCall, StreamedResolution, StreamedTurn,
    StreamedTurnAssembler,
};

/// Who still needs protocol state once the answer leaves the driver.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Settlement {
    /// A caller can step again or save the finished run.
    Checkpoint,
    /// A memory store or hook still needs the committed messages.
    Observe,
    /// The returned receipt is the only reader.
    Consume,
}

enum Recovery {
    Retry(String),
    Repair(ToolName),
    Skip(String),
}

/// Required driver action to advance an [`AgentRun`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum AgentRunStep {
    /// Send a completion request to the model and feed the result back via
    /// [`AgentRun::model_response`]. Emitted again for the same attempt
    /// after a restart; see [`AgentRun::next_step`] for what a re-issue
    /// requires of the driver.
    CallModel {
        /// The prompt message for this turn (the latest message in the run).
        prompt: Arc<Message>,
        /// The chat history preceding `prompt`: the caller-provided input
        /// history followed by messages accumulated by earlier turns,
        /// shared with the run.
        history: Vec<Arc<Message>>,
        /// One-based index of this model call within the run.
        turn: usize,
    },
    /// Execute these tool calls and feed each answer back via
    /// [`AgentRun::answer`] (or several at once via [`AgentRun::answer_all`]).
    CallTools {
        /// The current assistant turn's unanswered tool calls, in emission order.
        calls: Vec<PendingToolCall>,
    },
    /// The run is complete.
    Done(PromptResponse),
}

/// A completed model turn fed back to [`AgentRun::model_response`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelTurn {
    /// The turn's origin, stop and provider message, without content.
    pub head: AssistantMessage,
    /// The response and transport request ids this attempt reported.
    #[serde(flatten)]
    pub identity: ResponseIdentity,
    /// The assistant content returned by the model.
    pub choice: Vec<AssistantContent>,
    /// IDs of [`CompletionResponse::cut_off_calls`]. Every occurrence is
    /// non-executable, even if [`Self::choice`] is reordered before admission.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cut_off_ids: Vec<CallId>,
    /// Token usage reported by the provider for this completion request.
    pub usage: Usage,
    /// The tool policy this attempt was prepared with.
    pub policy: TurnPolicy,
    /// Provider-reported terminal reason for this attempt, when available.
    pub finish_reason: Option<FinishReason>,
    /// This attempt's decoded provider response, recorded on its [`CompletionCall`].
    pub raw: serde_json::Value,
}

impl ModelTurn {
    /// Convert a response using the same attempt's prepared policy and the
    /// response's normalized finish reason. `policy` must be the
    /// [`PreparedRequest::policy`](prepare::PreparedRequest::policy) of this
    /// attempt: it alone carries the turn's tool choice to the Skip gate and
    /// the invalid-call context.
    pub fn from_policy(resp: &CompletionResponse, policy: TurnPolicy) -> Self {
        Self::project(Cow::Borrowed(resp), policy)
    }

    /// Like [`Self::from_policy`], moving the response content and raw document.
    pub fn from_response(response: CompletionResponse, policy: TurnPolicy) -> Self {
        Self::project(Cow::Owned(response), policy)
    }

    fn project(response: Cow<'_, CompletionResponse>, policy: TurnPolicy) -> Self {
        let head = response.head();
        let identity = response.identity();
        let finish_reason = response.finish_reason();
        let cut_off_ids = response
            .cut_off_calls()
            .map(|call| call.id.clone())
            .collect();
        let usage = response.usage;
        let (choice, raw) = match response {
            Cow::Borrowed(resp) => (resp.choice.clone(), resp.raw.clone()),
            Cow::Owned(resp) => (resp.choice, resp.raw),
        };
        Self {
            head,
            identity,
            choice,
            cut_off_ids,
            usage,
            policy,
            finish_reason,
            raw,
        }
    }

    /// Build a turn from parts with no cut-off calls, response IDs or finish
    /// reason. For a provider reply use [`Self::from_response`] instead.
    pub fn new(
        head: AssistantMessage,
        choice: Vec<AssistantContent>,
        usage: Usage,
        policy: TurnPolicy,
        raw: serde_json::Value,
    ) -> Self {
        Self {
            head,
            identity: ResponseIdentity::default(),
            choice,
            cut_off_ids: Vec::new(),
            usage,
            policy,
            finish_reason: None,
            raw,
        }
    }
}

/// Driver action after ingesting a model turn or resolving an invalid call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ModelTurnOutcome {
    /// The turn was accepted. Unless `response_hook_suppressed` is set, the
    /// driver should run its completion-response hook now, then call
    /// [`AgentRun::next_step`].
    ///
    /// `response_hook_suppressed` is set when invalid tool-call recovery
    /// (repair or skip) modified the turn, matching the agent loop's behavior
    /// of not firing the completion's outcome hook (`on_outcome`) for
    /// recovered turns.
    Continue {
        /// Whether the driver should suppress the completion's outcome hook.
        response_hook_suppressed: bool,
    },
    /// The model emitted a tool call that is unknown or disallowed for this
    /// turn. The driver must decide how to recover (typically by asking its
    /// invalid tool-call hook) and answer via
    /// [`AgentRun::resolve_invalid_tool_call`].
    NeedsResolution(InvalidToolCallContext),
    /// The turn was rolled back with corrective feedback appended to the
    /// history. Call [`AgentRun::next_step`] to obtain the retry
    /// [`AgentRunStep::CallModel`].
    TurnRetried,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ResolvingState {
    /// The turn being accepted. Its `items` are the working copy of the
    /// assistant content, where repairs rename tool calls.
    turn: TurnState,
    /// The unmodified model output, used for diagnostic histories and retry
    /// messages (repairs are never reflected in those).
    original_choice: Vec<AssistantContent>,
    /// Index of the next item to validate.
    next_index: usize,
    recovered: bool,
    /// Format 7 stores this alongside `turn.skipped`. Derive it when parking.
    any_skipped: bool,
}

impl ResolvingState {
    /// The position in `original_choice` of the item at `next_index`. Ignored
    /// calls are removed from `turn.items` only at `next_index`, so each one came
    /// before it.
    fn original_position(&self) -> usize {
        let kept = self.turn.items.len();
        self.next_index + self.original_choice.len().saturating_sub(kept)
    }
}

/// Answer the rejected call by position and close every peer without execution.
fn feedback_messages(
    head: AssistantMessage,
    items: Vec<AssistantContent>,
    position: usize,
    feedback: &str,
) -> [Message; 2] {
    let content = invalid_call_feedback(&items, position, feedback);
    [
        Message::Assistant(head.with_content(items)),
        Message::User { content },
    ]
}

pub(crate) fn has_tool_calls(items: &[AssistantContent]) -> bool {
    items.iter().any(|item| item.as_tool_call().is_some())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TurnState {
    head: AssistantMessage,
    items: Vec<AssistantContent>,
    /// Synthetic results keyed by position in `items`, so repeated call IDs
    /// cannot assign a skipped result to a different call.
    skipped: BTreeMap<usize, UserContent>,
    /// Kept until the turn's calls are answered, so an invalid-call context
    /// raised in the tool step reports the policy the turn was judged by.
    policy: TurnPolicy,
    /// The positions in `items` of the calls the reply was
    /// [cut off](CompletionResponse::cut_off_calls) in the middle of.
    cut_off: Vec<usize>,
}

/// Mark every occurrence of a cut ID in the choice actually being admitted.
fn cut_positions(
    choice: &[AssistantContent],
    ids: &[impl std::borrow::Borrow<CallId>],
) -> Vec<usize> {
    if ids.is_empty() {
        return Vec::new();
    }
    choice
        .iter()
        .enumerate()
        .filter_map(|(at, item)| {
            let call = item.as_tool_call()?;
            ids.iter().any(|id| id.borrow() == &call.id).then_some(at)
        })
        .collect()
}

impl TurnState {
    fn new(
        head: AssistantMessage,
        items: Vec<AssistantContent>,
        policy: TurnPolicy,
        cut_off: Vec<usize>,
    ) -> Self {
        Self {
            head,
            items,
            policy,
            cut_off,
            skipped: BTreeMap::new(),
        }
    }

    /// Only a non-cut invalid call can be ignored. All skips precede it.
    fn ignore_invalid(&mut self, at: usize) {
        self.items.remove(at);
        for position in &mut self.cut_off {
            if *position > at {
                *position -= 1;
            }
        }
    }

    /// Only the first submission decides the answer. Count its peers for the receipt.
    fn submission(&self) -> Option<(usize, &ToolCall, usize)> {
        let name = self.policy.output_tool()?;
        let mut calls = self.items.iter().enumerate().filter_map(|(at, item)| {
            let call = item.as_tool_call()?;
            (call.function.name.as_str() == name).then_some((at, call))
        });
        let (at, call) = calls.next()?;
        Some((at, call, 1 + calls.count()))
    }

    /// Tool mode accepts valid JSON text. Ordinary chat never needs parsing.
    fn text_refusal(
        &self,
        schema: Option<&serde_json::Value>,
    ) -> Option<(String, Vec<Problem>, String)> {
        let name = self.policy.output_tool();
        if schema.is_none() && name.is_none() {
            return None;
        }
        let text = AssistantContent::concat_text(&self.items);
        let problems = structured_output::validate_text(schema, &text).err()?;
        let feedback = match name {
            Some(name) => structured_output::reprompt_text_answer(name),
            None => structured_output::prompted_augmentation(
                &rig_core::json_utils::to_canonical_string(schema?),
            ),
        };
        Some((text, problems, feedback))
    }

    /// Failed tool turns cannot replay their calls or paired results.
    fn correct(
        self,
        history: &mut committed::CommittedLog,
        output: Option<usize>,
        feedback: String,
    ) {
        if let Some(at) = output
            && !self.head.stop.as_ref().is_some_and(StopReason::is_failure)
        {
            history.commit(feedback_messages(self.head, self.items, at, &feedback));
        } else {
            if output.is_none() {
                history.commit(assistant_turn(self.head, self.items));
            }
            history.commit([Message::user(feedback)]);
        }
    }

    fn invalid_at(&self, index: usize) -> Option<&ToolCall> {
        let call = self.items.get(index)?.as_tool_call()?;
        // Cut-off calls are answered without execution, whatever their name.
        (!self.policy.allows(call.function.name.as_str()) && !self.cut_off.contains(&index))
            .then_some(call)
    }

    fn next_invalid(&self, start: usize) -> Option<(usize, &ToolCall)> {
        (start..self.items.len()).find_map(|at| Some((at, self.invalid_at(at)?)))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
enum RunState {
    /// Ready to emit [`AgentRunStep::CallModel`]. `rollback_owed` is set by a
    /// streamed rollback whose completion call is still to be recorded; see
    /// [`AgentRun::record_streamed_completion_call`].
    PreparingRequest { rollback_owed: bool },
    /// Waiting for [`AgentRun::model_response`] or a streamed turn;
    /// `recorded` once the streamed attempt's completion call is recorded.
    AwaitingModel { recorded: bool },
    /// Scanning the model turn's tool calls for validity; may be waiting for
    /// [`AgentRun::resolve_invalid_tool_call`].
    ResolvingToolCalls(ResolvingState),
    /// The turn was accepted; ready to emit [`AgentRunStep::CallTools`] or
    /// [`AgentRunStep::Done`].
    AwaitingAdvance(TurnState),
    /// Waiting for results for these tool calls. Carrying the calls and the
    /// answers so far keeps a serialized run self-contained: a resumed
    /// process re-obtains the unanswered calls from [`AgentRun::next_step`].
    ExecutingTools(ToolBatch, TurnPolicy),
    /// Terminal: the run completed successfully.
    Done(PromptResponse),
    /// Terminal: the run returned an error.
    Failed,
}

impl RunState {
    const READY: Self = Self::PreparingRequest {
        rollback_owed: false,
    };
}

/// The sans-IO agent loop state machine. See the [module docs](self) for the
/// driving protocol.
/// The persisted envelope is versioned: [`RUN_FORMAT`] is written on every
/// serialization and checked on every deserialization, and an unknown key
/// is refused. State written by another format is refused by name rather
/// than loaded with defaults filled in.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentRun {
    /// The envelope format ([`RUN_FORMAT`]).
    #[serde(deserialize_with = "run_format")]
    format: u32,
    max_turns: usize,
    max_invalid_tool_call_retries: usize,
    /// See [`RunSpec::max_consecutive_malformed_tool_calls`].
    max_consecutive_malformed_tool_calls: Option<usize>,
    /// See [`RunSpec::unhandled_invalid_tool_call`].
    unhandled_invalid_tool_call: UnhandledInvalidToolCall,
    /// Synthetic output-tool name, pinned by the first turn whose policy
    /// names one. Its first call finalizes with arguments as output instead
    /// of executing tools.
    output_tool_name: Option<String>,
    /// Schema every final answer is checked against before finalization.
    output_schema: Option<serde_json::Value>,
    /// Budget for re-prompting the model when its answer misses the output
    /// schema: text or output-tool arguments that do not satisfy it.
    /// Exhausting it fails the run.
    max_output_retries: usize,
    output_retries: usize,
    chat_history: Option<Vec<Arc<Message>>>,
    /// Append-only: see [`project`].
    #[serde(rename = "new_messages")]
    history: committed::CommittedLog,
    current_turn: usize,
    usage: Usage,
    completion_calls: Vec<CompletionCall>,
    completion_call_index: usize,
    invalid_tool_call_retries: usize,
    /// Consecutive tool steps that answered at least one call whose
    /// arguments are not a JSON object.
    malformed_tool_call_retries: usize,
    /// The model behind the run's preceding issued completion attempt, as
    /// the driver advances it immediately before the attempt is issued
    /// (a stop or a preparation failure leaves it unchanged; a provider
    /// error still counts). Persisted so a resumed run's model-selection
    /// hook sees the model the run last asked, as a fresh run's would,
    /// rather than a run that has asked none.
    previous_model: Option<rig_core::completion::ModelRef>,
    /// The tool definitions the driver advertised to the model for a turn,
    /// recorded with [`AgentRun::advertise_tools`]. Protocol data, so a second
    /// driver (or a resumed run) can re-pair tool calls with what was offered.
    turn_tools: Option<TurnTools>,
    /// Append-only host records (asides by rig, each of its hook's kind),
    /// stored verbatim and excluded from provider requests. The driver
    /// reconstructs hook state from them on resume.
    entries: Vec<Aside>,
    /// Monotonic latch set once a tool body has run or answer text has been
    /// forwarded to the caller. Prevents whole-turn provider-failure retries
    /// from repeating side effects or duplicating output.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    effect_committed: bool,
    state: RunState,
}

/// The [`AgentRun`] envelope format this crate writes and reads.
pub const RUN_FORMAT: u32 = 7;

/// Deserialize the envelope's `format`, refusing any other than
/// [`RUN_FORMAT`] by name so a run persisted by another rig is never loaded
/// with defaults filled in.
fn run_format<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<u32, D::Error> {
    let format = u32::deserialize(deserializer)?;
    if format == RUN_FORMAT {
        Ok(format)
    } else {
        Err(serde::de::Error::custom(format!(
            "resume refused: the run is format {format}, this rig reads format {RUN_FORMAT}"
        )))
    }
}

/// Tool definitions advertised for one model call, recorded by the driver before
/// execution. Recording definitions does not bind or execute tools.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurnTools {
    /// One-based model-call index the definitions were advertised for
    /// (the `turn` of the matching [`AgentRunStep::CallModel`]).
    pub turn: usize,
    /// The definitions sent with that request, in advertised order.
    pub definitions: Vec<Arc<ToolDefinition>>,
}

impl AgentRun {
    /// Create a run for one prompt with no input history, a one-model-call
    /// budget, and no invalid tool-call retries.
    pub fn new(prompt: impl Into<Message>) -> Self {
        Self {
            format: RUN_FORMAT,
            max_turns: 1,
            max_invalid_tool_call_retries: 0,
            max_consecutive_malformed_tool_calls: None,
            unhandled_invalid_tool_call: UnhandledInvalidToolCall::Fail,
            output_tool_name: None,
            output_schema: None,
            max_output_retries: 0,
            output_retries: 0,
            chat_history: None,
            history: committed::CommittedLog::new(prompt.into()),
            current_turn: 0,
            usage: Usage::default(),
            completion_calls: Vec::new(),
            completion_call_index: 0,
            invalid_tool_call_retries: 0,
            malformed_tool_call_retries: 0,
            previous_model: None,
            turn_tools: None,
            entries: Vec::new(),
            effect_committed: false,
            state: RunState::READY,
        }
    }

    /// Whether this run has committed an external effect (a tool body ran or
    /// answer text was forwarded to the caller). Once `true`, this latch never
    /// clears.
    pub fn effect_committed(&self) -> bool {
        self.effect_committed
    }

    /// Whether a failed provider call for the current turn may be retried
    /// without repeating an effect (`!self.effect_committed()`).
    pub fn can_retry_turn(&self) -> bool {
        !self.effect_committed
    }

    /// Record that a tool body has started running in this run, latching
    /// [`Self::effect_committed`] to `true`.
    pub fn record_tool_executed(&mut self) {
        self.effect_committed = true;
    }

    /// Record that answer text has been forwarded to the caller, latching
    /// [`Self::effect_committed`] to `true`.
    pub fn record_answer_forwarded(&mut self) {
        self.effect_committed = true;
    }

    /// Whether the machine is awaiting a model response whose attempt has not
    /// yet been recorded (so re-calling `next_step()` re-issues the same turn).
    pub(crate) fn is_awaiting_unrecorded_model(&self) -> bool {
        matches!(self.state, RunState::AwaitingModel { recorded: false })
    }

    /// The prompt this run will send on its first model call, while the run
    /// has not yet started. `None` once the first
    /// [`AgentRunStep::CallModel`] has been emitted (the prompt is then run
    /// history, no longer pending input).
    pub fn initial_prompt(&self) -> Option<&Message> {
        (self.current_turn == 0 && matches!(self.state, RunState::PreparingRequest { .. }))
            .then(|| self.history.last().map(|prompt| &**prompt))
            .flatten()
    }

    /// Replace the pending prompt before the run starts.
    ///
    /// This is the run-start steering point: a driver's pre-run hook may
    /// rewrite the user prompt here, before any model call. Valid only while
    /// [`initial_prompt`](Self::initial_prompt) is `Some`; once the first
    /// [`AgentRunStep::CallModel`] has been emitted the prompt is committed
    /// and rewriting returns [`PromptError::Cancelled`].
    pub(crate) fn rewrite_initial_prompt(
        &mut self,
        prompt: impl Into<Message>,
    ) -> Result<(), PromptError> {
        if self.initial_prompt().is_some()
            && let Some(slot) = self.history.unstarted_prompt()
        {
            *slot = Arc::new(prompt.into());
            return Ok(());
        }
        Err(self.cancel_error("the initial prompt can only be rewritten before the run starts"))
    }

    /// Append one host record without interpreting or validating its contents.
    pub fn append_entry(&mut self, entry: Aside) {
        self.entries.push(entry);
    }

    /// Every appended record, in append order.
    pub fn entries(&self) -> &[Aside] {
        &self.entries
    }

    /// Record the tool definitions advertised to the model for `turn` (the
    /// `turn` of the [`AgentRunStep::CallModel`] being served). Replaces any
    /// earlier record; the run keeps only the latest turn's advertisement.
    pub fn advertise_tools(&mut self, turn: usize, definitions: Vec<Arc<ToolDefinition>>) {
        self.turn_tools = Some(TurnTools { turn, definitions });
    }

    /// The tools advertised for the most recent model call, if the driver
    /// recorded them. A [`CallTools`](AgentRunStep::CallTools) step whose
    /// calls name tools outside this set means the driver and the run have
    /// desynchronized (a registry that changed under a resumed run, say); a
    /// driver that wants that guard checks here before dispatching.
    pub fn advertised_tools(&self) -> Option<&TurnTools> {
        self.turn_tools.as_ref()
    }

    /// Set the input chat history preceding the prompt. It is not checked: a
    /// history from outside the run (another store, a run resumed in another
    /// process) goes through `rig_core::conversation::pairing::validate` first.
    pub fn with_history(
        mut self,
        history: impl IntoIterator<Item = impl Into<Arc<Message>>>,
    ) -> Self {
        self.chat_history = Some(history.into_iter().map(Into::into).collect());
        self
    }

    /// Set the total model-call budget, including the initial call and every
    /// retry or continuation. A budget of zero emits no model calls. Exceeding
    /// the budget makes [`AgentRun::next_step`] return
    /// [`PromptError::MaxTurns`].
    pub fn max_turns(mut self, max_turns: usize) -> Self {
        self.max_turns = max_turns;
        self
    }

    /// Set the output schema and retry budget for answers that miss it: text
    /// that does not satisfy it, an output-tool call whose arguments are not
    /// a JSON object or do not satisfy it. The answer must be JSON (the whole
    /// text, else one value past leading prose or a fence) that fits the
    /// schema as [`rig_core::tool::validate::validate`] checks it, which
    /// covers types, required fields and the other keywords it lists.
    /// Exhausting either the output or model-call budget on such an answer
    /// fails the run with [`PromptError::OutputSchemaMismatch`].
    pub fn with_output_validation(
        mut self,
        output_schema: Option<serde_json::Value>,
        max_output_retries: usize,
    ) -> Self {
        self.output_schema = output_schema;
        self.max_output_retries = max_output_retries;
        self
    }

    /// The input chat history this run was created with, empty when none was
    /// set. This is the history preceding the initial prompt, not the run's
    /// accumulated messages.
    pub fn input_chat_history(&self) -> &[Arc<Message>] {
        self.chat_history.as_deref().unwrap_or_default()
    }

    /// A cut-off call is no answer even if the partial arguments fit the schema.
    fn output_refusal(
        &self,
        call: &ToolCall,
        cut_off: bool,
        output: &str,
    ) -> Option<(String, Vec<Problem>)> {
        let name = call.function.name.as_str();
        if cut_off || call.function.invalid_arguments.is_some() {
            let (feedback, what) = if cut_off {
                (
                    output_limit_feedback(name, output),
                    "cut off at the output limit",
                )
            } else {
                (
                    invalid_arguments_feedback(name, output),
                    "not a JSON object",
                )
            };
            return Some((
                feedback,
                vec![Problem {
                    at: String::new(),
                    what: what.to_owned(),
                }],
            ));
        }
        let schema = self.output_schema.as_ref()?;
        let args = call.function.arguments_value();
        let problems = rig_core::tool::validate::validate(schema, &args).err()?;
        let missing = structured_output::missing_required_fields(schema, &args);
        let feedback = if missing.is_empty() {
            structured_output::reprompt_schema_problems(name, &response::join_problems(&problems))
        } else {
            structured_output::reprompt_missing_fields(name, &missing)
        };
        Some((feedback, problems))
    }

    /// Spend both budgets together. A refused answer stays out of history
    /// when there is no room for the correction.
    fn reprompt_for_output(
        &mut self,
        turn: TurnState,
        position: Option<usize>,
        output: String,
        problems: Vec<Problem>,
        feedback: String,
    ) -> Result<AgentRunStep, PromptError> {
        if self.output_retries >= self.max_output_retries || self.current_turn >= self.max_turns {
            return Err(PromptError::OutputSchemaMismatch {
                output,
                output_tool: position.and(turn.policy.output_tool()).map(str::to_owned),
                problems,
                chat_history: self.full_history(),
            });
        }
        turn.correct(&mut self.history, position, feedback);
        self.output_retries += 1;
        self.state = RunState::READY;
        self.next_step()
    }

    /// Set the retry budget for [`InvalidToolCallAction::Retry`]
    /// resolutions. Invalid tool-call retries also consume the total model-call
    /// budget.
    pub fn max_invalid_tool_call_retries(mut self, retries: usize) -> Self {
        self.max_invalid_tool_call_retries = retries;
        self
    }

    /// Set how many consecutive turns may answer a tool call whose arguments
    /// are not a JSON object before the run fails. `None`, the default, sets
    /// no limit. See [`RunSpec::max_consecutive_malformed_tool_calls`].
    pub fn max_consecutive_malformed_tool_calls(mut self, limit: impl Into<Option<usize>>) -> Self {
        self.max_consecutive_malformed_tool_calls = limit.into();
        self
    }

    /// Set what the run does with an invalid tool call no hook resolves. See
    /// [`UnhandledInvalidToolCall`].
    pub fn with_unhandled_invalid_tool_call(mut self, policy: UnhandledInvalidToolCall) -> Self {
        self.unhandled_invalid_tool_call = policy;
        self
    }

    /// Pin the synthetic output-tool name for Tool output mode up front.
    ///
    /// This only seeds [`output_tool_name`](Self::output_tool_name), which the
    /// driver passes to [`prepare_request`] as `committed_output_tool` for
    /// later turns. It does not by itself make a call to the tool finalize the
    /// run: a turn intercepts the call only when its [`TurnPolicy`] names the
    /// tool, as `prepared.policy` does when `prepare_request` resolved Tool
    /// output mode, or a hand-built `TurnPolicy::new(.., Some(name))`. Under a
    /// policy that does not name it, a call to the tool is an invalid
    /// (unknown) tool call.
    pub fn with_output_tool_name(mut self, name: impl Into<String>) -> Self {
        self.output_tool_name = Some(name.into());
        self
    }

    /// The synthetic output-tool name pinned for this run, if any: set up
    /// front, or by the first model turn whose policy names one. The driver
    /// passes this back when preparing later turns so Tool output mode stays
    /// pinned even if the per-turn tool set changes.
    pub fn output_tool_name(&self) -> Option<&str> {
        self.output_tool_name.as_deref()
    }

    /// Pin the output tool `policy` names unless one is already pinned. The
    /// first name wins and is never unpinned, so a tool set that shifts
    /// mid-run cannot flip the output mode.
    fn pin_output_tool(&mut self, policy: &TurnPolicy) {
        if self.output_tool_name.is_none() {
            self.output_tool_name = policy.output_tool().map(str::to_owned);
        }
    }

    /// The fallback when no hook resolves the call. `None` drops it.
    fn unhandled_action(&self) -> Option<InvalidToolCallAction> {
        match self.unhandled_invalid_tool_call {
            UnhandledInvalidToolCall::Fail => Some(InvalidToolCallAction::Fail),
            UnhandledInvalidToolCall::Ignore => None,
        }
    }

    /// Aggregated token usage across all completed model calls so far.
    pub fn usage(&self) -> Usage {
        self.usage
    }

    /// Number of model calls emitted so far (including retries).
    pub fn turn(&self) -> usize {
        self.current_turn
    }

    /// Model of the preceding issued attempt, as recorded by the driver.
    pub fn previous_model(&self) -> Option<&rig_core::completion::ModelRef> {
        self.previous_model.as_ref()
    }

    /// Record the model an attempt is about to be issued to; the driver
    /// calls this immediately before the model turn is driven.
    pub fn set_previous_model(&mut self, model: rig_core::completion::ModelRef) {
        self.previous_model = Some(model);
    }

    /// Every completion call the run made so far, in order.
    pub fn completion_calls(&self) -> &[CompletionCall] {
        &self.completion_calls
    }

    /// Messages accumulated by this run (the prompt plus all assistant turns
    /// and tool results), excluding the input history. While tools run, the
    /// last turn's calls are still unanswered here: this is the view to
    /// display, and [`Self::full_history`] the one to resume from.
    pub fn messages(&self) -> &[Arc<Message>] {
        &self.history
    }

    /// Where a driver starts to [`project`] [`messages`](Self::messages): the
    /// end, or the message holding a pending [`AgentRunStep::CallTools`]
    /// batch, so a resumed run announces the calls whose results it streams.
    pub fn projection_start(&self) -> usize {
        let end = self.history.len();
        if !matches!(self.state, RunState::ExecutingTools(..)) {
            return end;
        }
        let holder = |message: &Arc<Message>| matches!(**message, Message::Assistant(_));
        self.history.iter().rposition(holder).unwrap_or(end)
    }

    /// Canonical content for the accepted model turn awaiting advancement.
    /// An accepted turn can be empty. Returns `None` outside that state.
    pub fn accepted_content(&self) -> Option<&Vec<AssistantContent>> {
        match &self.state {
            RunState::AwaitingAdvance(turn) => Some(&turn.items),
            _ => None,
        }
    }

    /// Replace accepted content before it enters history. Returns a cancellation
    /// error without an accepted turn or if either turn contains tool calls.
    pub fn replace_accepted_turn_choice(
        &mut self,
        choice: Vec<AssistantContent>,
    ) -> Result<(), PromptError> {
        self.exchange_choice(choice).map(drop)
    }

    /// A streaming driver still reports the original, visible output to telemetry.
    pub(crate) fn exchange_choice(
        &mut self,
        choice: Vec<AssistantContent>,
    ) -> Result<Vec<AssistantContent>, PromptError> {
        let RunState::AwaitingAdvance(turn) = &mut self.state else {
            return Err(self.protocol_violation(
                "replace_accepted_turn_choice called without an accepted turn awaiting advancement",
            ));
        };
        if has_tool_calls(&turn.items) || has_tool_calls(&choice) {
            return Err(self.cancel_error(
                "a completion outcome replacement does not support tool-bearing model turns; patch or deny the tool dispatches instead",
            ));
        }
        Ok(std::mem::replace(&mut turn.items, choice))
    }

    /// Reject the accepted model turn and prepare another model call.
    ///
    /// Text-only turns and turns carrying the synthetic output tool may be
    /// retried. Turns whose tool calls include no synthetic output-tool call
    /// cannot be retried through this operation because preserving them
    /// without matching tool results would create invalid provider-visible
    /// history; use tool-call hooks to steer those turns.
    ///
    /// [`RetryRequest::Repeat`] discards the rejected assistant response and
    /// reuses the same prompt and preceding history with fresh request
    /// preparation. [`RetryRequest::Feedback`] records the rejected response
    /// followed by corrective feedback (as an error tool result for the
    /// synthetic output call, with any sibling tool calls closed unexecuted,
    /// or as a plain user message for text-only and failed/aborted turns).
    /// Canonical empty assistant turns are omitted from history, matching
    /// normal turn advancement. Both modes preserve completion-call and usage
    /// accounting, and the next call consumes the existing total model-call
    /// budget.
    pub fn retry_model_turn(&mut self, request: RetryRequest) -> Result<(), PromptError> {
        let turn = self.take_turn("retry_model_turn")?;
        let output = turn.submission().map(|(at, ..)| at);
        if output.is_none() && has_tool_calls(&turn.items) {
            return Err(self.cancel_error(
                "model-turn retry does not support tool-bearing model turns; use tool-call hooks instead",
            ));
        }
        if let RetryRequest::Feedback(feedback) = request {
            turn.correct(&mut self.history, output, feedback);
        }
        self.state = RunState::READY;
        Ok(())
    }

    /// The full conversation: input history followed by [`Self::messages`],
    /// with a tool batch the host has not finished answering closed: its
    /// results so far, then the other calls closed by
    /// [`close_pending`](rig_core::conversation::pairing::close_pending) (a pre-resolved
    /// result stands), so it resumes as a canonical transcript.
    pub fn full_history(&self) -> Vec<Message> {
        let closure = match &self.state {
            RunState::ExecutingTools(batch, _) => {
                Some(ToolBatch::close(batch.slots.iter().cloned()))
            }
            _ => None,
        };
        self.owned_history(closure)
    }

    /// The input history and the run's messages, then `extra`, as owned
    /// messages: the history an error or a hook's context carries.
    fn owned_history(&self, extra: impl IntoIterator<Item = Message>) -> Vec<Message> {
        let shared = self.input_chat_history().iter().chain(self.history.iter());
        shared
            .map(|message| Message::clone(message))
            .chain(extra)
            .collect()
    }

    /// Whether the run reached [`AgentRunStep::Done`].
    pub fn is_done(&self) -> bool {
        matches!(self.state, RunState::Done(_))
    }

    /// [`Self::full_history`] closed for cancellation by
    /// [`repair`](rig_core::conversation::pairing::repair): mid tool batch,
    /// the results so far follow it with the rest closed, and every call
    /// still unanswered in the unchecked input history is closed as well.
    pub fn canonical_history(&self) -> Vec<Message> {
        rig_core::conversation::pairing::repair(self.full_history()).messages
    }

    /// Build the cancellation error a driver should return when one of its
    /// hooks terminates the run, carrying [`Self::canonical_history`].
    pub fn cancel_error(&self, reason: impl Into<String>) -> PromptError {
        PromptError::cancelled(self.canonical_history(), reason)
    }

    /// Take the turn for retry or settlement. A failed settlement is terminal,
    /// but an out-of-order driver call leaves the interrupted step intact.
    fn take_turn(&mut self, op: &str) -> Result<TurnState, PromptError> {
        match std::mem::replace(&mut self.state, RunState::Failed) {
            RunState::AwaitingAdvance(turn) => Ok(turn),
            state => {
                self.state = state;
                Err(self.protocol_violation(format_args!(
                    "{op} called without an accepted turn awaiting advancement"
                )))
            }
        }
    }

    /// The invalid tool call currently awaiting
    /// [`AgentRun::resolve_invalid_tool_call`], if any. Useful to re-derive
    /// the resolution context after deserializing a suspended run.
    pub fn pending_invalid_tool_call(&self) -> Option<InvalidToolCallContext> {
        let RunState::ResolvingToolCalls(resolving) = &self.state else {
            return None;
        };
        let tool_call = resolving.turn.invalid_at(resolving.next_index)?;
        Some(self.invalid_context(&resolving.turn, &resolving.original_choice, tool_call))
    }

    fn invalid_context(
        &self,
        turn: &TurnState,
        original: &[AssistantContent],
        tool_call: &ToolCall,
    ) -> InvalidToolCallContext {
        turn.policy.invalid_call_context(
            tool_call,
            Some(tool_call.function.arguments_json()),
            self.diagnostic_history(turn, original),
            false,
            turn.policy.name_reason(tool_call),
        )
    }

    /// Advance the machine and return the next action for the driver.
    ///
    /// Idempotent while awaiting a model response or tool results: the step
    /// is emitted again, a model call without consuming a turn and a tool
    /// step with only its unanswered calls. A persisted run resumes from here
    /// in any non-terminal state except a pending invalid tool-call
    /// resolution.
    ///
    /// A re-issued [`AgentRunStep::CallModel`] is the same attempt: it carries
    /// the same `turn`, and the run cannot tell its response from a late one of
    /// the attempt it replaces. Before re-issuing, the driver drops (or
    /// drains) the previous model call or stream, so nothing of it reaches
    /// [`Self::model_response`], [`Self::record_streamed_completion_call`] or
    /// [`Self::streamed_turn`]. Re-issues are not budgeted: they consume no
    /// turn of [`Self::max_turns`], and an attempt that never reached
    /// `model_response` or `record_streamed_completion_call` is not in
    /// [`Self::usage`]. A driver that re-issues in a loop bounds it itself.
    ///
    /// # Errors
    /// - [`PromptError::MaxTurns`] when the total model-call budget is exhausted.
    /// - [`PromptError::OutputSchemaMismatch`] when the final answer misses
    ///   the output schema and no output retry is left
    ///   ([`Self::with_output_validation`]).
    /// - [`PromptError::Cancelled`] when the machine is driven out of
    ///   protocol (for example, calling this while an invalid tool-call
    ///   resolution is pending).
    pub fn next_step(&mut self) -> Result<AgentRunStep, PromptError> {
        self.advance(Settlement::Checkpoint)
    }

    /// A one-shot driver must drop the run after `Done`. Only `Checkpoint`
    /// keeps a repeatable step and the two original protocol logs.
    pub(crate) fn advance(&mut self, settlement: Settlement) -> Result<AgentRunStep, PromptError> {
        match &self.state {
            // Re-issuing a pending attempt consumes no turn; the interrupted
            // attempt stays recorded and billed if it was.
            RunState::PreparingRequest { .. } | RunState::AwaitingModel { .. } => {
                let fresh = matches!(self.state, RunState::PreparingRequest { .. });
                self.state = RunState::Failed;
                if fresh {
                    if self.current_turn >= self.max_turns
                        && let Some(prompt) = self.history.last()
                    {
                        return Err(PromptError::MaxTurns {
                            max_turns: self.max_turns,
                            chat_history: self.full_history(),
                            prompt: Message::clone(prompt),
                        });
                    }
                    self.current_turn += 1;
                }
                let Some((prompt, history)) = self.history.split_last() else {
                    return Err(self.cancel_error("prompt loop lost its pending prompt"));
                };
                self.state = RunState::AwaitingModel { recorded: false };
                Ok(AgentRunStep::CallModel {
                    prompt: Arc::clone(prompt),
                    history: self.input_chat_history().iter().chain(history).cloned().collect(),
                    turn: self.current_turn,
                })
            }
            RunState::AwaitingAdvance(_) => {
                let mut turn = self.take_turn("next_step")?;
                let has_tool_calls = has_tool_calls(&turn.items);
                // Failed calls remain visible for display but never execute.
                let finish = self
                    .completion_calls
                    .last()
                    .and_then(|call| call.finish_reason.as_ref());
                if let Some(message) = turn_failure(&turn.items, turn.head.stop.as_ref(), finish) {
                    let error = PromptError::failed_turn(turn.head.stop.as_ref(), message);
                    if has_tool_calls {
                        self.history.commit(assistant_turn(turn.head, turn.items));
                    }
                    return Err(error);
                }

                if let Some((position, tool_call, output_tool_calls)) = turn.submission() {
                    let output = tool_call.function.raw_arguments();
                    if let Some((feedback, problems)) =
                        self.output_refusal(tool_call, turn.cut_off.contains(&position), &output)
                    {
                        return self.reprompt_for_output(
                            turn, Some(position), output, problems, feedback,
                        );
                    }

                    // History keeps prose while the answer replaces both prose and tool calls.
                    let mut history: Vec<_> = turn.items
                        .iter()
                        .filter(|item| item.as_tool_call().is_none())
                        .cloned()
                        .collect();
                    history.push(AssistantContent::text(output.clone()));
                    self.history.commit(assistant_message(turn.head, history));
                    let content = response::output_content(turn.items, output);
                    return Ok(self.finish(settlement, content, output_tool_calls));
                }

                // A turn past the malformed-call limit never enters history.
                if has_tool_calls {
                    let batch = ToolBatch::for_turn(&mut turn);
                    self.count_malformed_tool_calls(&batch.slots)?;
                    self.history.commit(assistant_turn(turn.head, turn.items));
                    // Output retries are budgeted per finalization attempt, not per run.
                    self.output_retries = 0;
                    self.state = RunState::ExecutingTools(batch, turn.policy);
                    // A whole-turn skip may have answered the entire batch.
                    self.answer_all([])?;
                    return self.advance(settlement);
                }

                if let Some((text, problems, feedback)) = turn.text_refusal(self.output_schema.as_ref())
                {
                    return self.reprompt_for_output(turn, None, text, problems, feedback);
                }
                self.history.commit(assistant_turn(turn.head, turn.items.clone()));
                Ok(self.finish(settlement, turn.items, 0))
            }
            RunState::ExecutingTools(batch, _) => Ok(AgentRunStep::CallTools {
                calls: batch.pending(self.current_turn),
            }),
            RunState::Done(response) => Ok(AgentRunStep::Done(response.clone())),
            RunState::ResolvingToolCalls(_) => Err(self.protocol_violation(
                "next_step called while an invalid tool-call resolution is pending; answer it via resolve_invalid_tool_call first",
            )),
            RunState::Failed => Err(self.protocol_violation(
                "next_step called after the run already failed or was misdriven",
            )),
        }
    }

    /// Feed the model's response for the pending [`AgentRunStep::CallModel`].
    ///
    /// Records the completion call and aggregates usage, then validates the
    /// turn's tool calls against the advertised tool names. See
    /// [`ModelTurnOutcome`] for what the driver must do next.
    pub fn model_response(&mut self, turn: ModelTurn) -> Result<ModelTurnOutcome, PromptError> {
        if self.pending_attempt("model_response")? {
            return Err(self.protocol_violation(
                "model_response called after record_streamed_completion_call for the same turn; feed streamed turns via streamed_turn",
            ));
        }

        self.record_completion(
            turn.head.origin.clone(),
            turn.usage,
            turn.identity,
            turn.finish_reason,
            turn.raw,
        );
        let cut_off = cut_positions(&turn.choice, &turn.cut_off_ids);
        let turn = TurnState::new(turn.head, turn.choice, turn.policy, cut_off);
        Ok(self.advance_resolution(turn, 0, None, false))
    }

    /// Bill the attempt once, returning the same entry for a streamed receipt.
    fn record_completion(
        &mut self,
        origin: Option<Origin>,
        usage: Usage,
        identity: ResponseIdentity,
        finish_reason: Option<FinishReason>,
        raw: serde_json::Value,
    ) -> &CompletionCall {
        self.usage += usage;
        let call_index = self.completion_call_index;
        self.completion_call_index += 1;
        self.completion_calls.push_mut(CompletionCall {
            call_index,
            origin,
            usage,
            identity,
            finish_reason,
            raw,
        })
    }

    fn finish(
        &mut self,
        settlement: Settlement,
        content: Vec<AssistantContent>,
        output_tool_calls: usize,
    ) -> AgentRunStep {
        let response = PromptResponse {
            usage: self.usage,
            completion_calls: match settlement {
                Settlement::Checkpoint => self.completion_calls.clone(),
                _ => std::mem::take(&mut self.completion_calls),
            },
            messages: match settlement {
                Settlement::Consume => self.history.take_messages(),
                _ => self.history.iter().map(|m| Message::clone(m)).collect(),
            },
            content,
            output_tool_calls,
        };
        if settlement == Settlement::Checkpoint {
            self.state = RunState::Done(response.clone());
        }
        AgentRunStep::Done(response)
    }

    /// Count a tool step that answers a call whose arguments are not a JSON
    /// object, or reset the count when every executed call parsed. Past
    /// [`RunSpec::max_consecutive_malformed_tool_calls`] consecutive steps, when
    /// set, fails the run naming the tool and the parse error.
    fn count_malformed_tool_calls(&mut self, slots: &[ToolSlot]) -> Result<(), PromptError> {
        let malformed = slots.iter().find_map(|slot| match slot {
            ToolSlot::Malformed(tool_call) => tool_call
                .function
                .invalid_arguments
                .as_deref()
                .map(|raw| (tool_call, raw)),
            _ => None,
        });
        let Some((tool_call, raw)) = malformed else {
            self.malformed_tool_call_retries = 0;
            return Ok(());
        };
        self.malformed_tool_call_retries = self.malformed_tool_call_retries.saturating_add(1);
        let Some(limit) = self
            .max_consecutive_malformed_tool_calls
            .filter(|limit| self.malformed_tool_call_retries > *limit)
        else {
            return Ok(());
        };
        Err(PromptError::malformed_call(
            &tool_call.function.name,
            raw,
            self.malformed_tool_call_retries,
            Some(limit),
        ))
    }

    /// The invalid-call context for a malformed pending call, for the driver
    /// to offer its invalid-call hook before answering the call. Outside a
    /// [`AgentRunStep::CallTools`] step the context lists no tools.
    pub fn malformed_context(
        &self,
        call: &MalformedCall,
        is_streaming: bool,
    ) -> InvalidToolCallContext {
        let policy = match &self.state {
            RunState::ExecutingTools(_, policy) => std::borrow::Cow::Borrowed(policy),
            _ => std::borrow::Cow::Owned(TurnPolicy::default()),
        };
        let raw = call.raw_arguments();
        policy.invalid_call_context(
            call.tool_call(),
            Some(raw.to_owned()),
            // Ends at the turn carrying the call: the hook decides how it is
            // answered, so the closure of pending calls is not part of it.
            self.owned_history(None),
            is_streaming,
            InvalidToolCallReason::malformed_arguments(raw),
        )
    }

    /// Validate the recovery policy shared by buffered and streamed turns.
    /// Medium-specific rollback, repair, and skip effects remain at the call
    /// sites; rejection, retry budgeting, and tool-choice checks live here so
    /// the two surfaces cannot drift.
    fn validate_invalid_tool_call_action(
        &mut self,
        action: InvalidToolCallAction,
        tool_call: &ToolCall,
        policy: &TurnPolicy,
        history: impl Fn(&Self) -> Vec<Message>,
    ) -> Result<Recovery, PromptError> {
        let unknown = |name| policy.unknown_call(name, history(self));
        let error = match action {
            InvalidToolCallAction::Retry { feedback }
                if self.invalid_tool_call_retries < self.max_invalid_tool_call_retries =>
            {
                self.invalid_tool_call_retries += 1;
                return Ok(Recovery::Retry(feedback));
            }
            InvalidToolCallAction::Skip { reason } if !policy.forbids_calls() => {
                return Ok(Recovery::Skip(reason));
            }
            InvalidToolCallAction::Repair { tool_name } => {
                if policy.allows(&tool_name)
                    && let Ok(name) = ToolName::new(&tool_name)
                {
                    return Ok(Recovery::Repair(name));
                }
                unknown(tool_name)
            }
            InvalidToolCallAction::Stop { reason } => self.cancel_error(reason),
            InvalidToolCallAction::Fail
            | InvalidToolCallAction::Retry { .. }
            | InvalidToolCallAction::Skip { .. } => unknown(tool_call.function.name.to_string()),
        };
        self.state = RunState::Failed;
        Err(error)
    }

    /// Answer a pending [`ModelTurnOutcome::NeedsResolution`].
    ///
    /// Applies the agent loop's recovery semantics:
    /// - [`InvalidToolCallAction::Fail`] fails the run with
    ///   [`PromptError::UnknownToolCall`].
    /// - [`InvalidToolCallAction::Retry`] rolls the turn back with
    ///   corrective feedback while budget remains, consuming the total
    ///   model-call budget.
    /// - [`InvalidToolCallAction::Repair`] renames the tool call; the
    ///   repaired name is revalidated against the allowed tools.
    /// - [`InvalidToolCallAction::Stop`] cancels the run with
    ///   `PromptError::cancelled` and the supplied reason.
    /// - [`InvalidToolCallAction::Skip`] records a synthetic tool result
    ///   and suppresses execution of every tool call in the turn. Rejected
    ///   under a turn whose policy [`forbids_calls`](TurnPolicy::forbids_calls).
    pub fn resolve_invalid_tool_call(
        &mut self,
        action: InvalidToolCallAction,
    ) -> Result<ModelTurnOutcome, PromptError> {
        self.resolve_pending(Some(action), "resolve_invalid_tool_call")
    }

    /// Apply the configured unhandled-call policy after hooks decline resolution.
    /// `Fail` reports the invalid call; `Ignore` removes it without suppressing
    /// response hooks or sibling calls. Errors without a pending invalid call.
    pub fn resolve_unhandled_invalid_tool_call(&mut self) -> Result<ModelTurnOutcome, PromptError> {
        match self.unhandled_action() {
            Some(action) => self.resolve_invalid_tool_call(action),
            None => self.ignore_invalid_tool_call(),
        }
    }

    /// Resolve the pending invalid tool call by ignoring it: the turn
    /// proceeds as if the model had not made the call.
    pub fn ignore_invalid_tool_call(&mut self) -> Result<ModelTurnOutcome, PromptError> {
        self.resolve_pending(None, "ignore_invalid_tool_call")
    }

    fn resolve_pending(
        &mut self,
        action: Option<InvalidToolCallAction>,
        op: &str,
    ) -> Result<ModelTurnOutcome, PromptError> {
        let violation = |run: &Self| {
            run.protocol_violation(format_args!(
                "{op} called without a pending invalid tool call"
            ))
        };
        let state = std::mem::replace(&mut self.state, RunState::Failed);
        let RunState::ResolvingToolCalls(mut resolving) = state else {
            self.state = state;
            return Err(violation(self));
        };
        let at = resolving.next_index;
        let Some(call) = resolving.turn.invalid_at(at) else {
            self.state = RunState::ResolvingToolCalls(resolving);
            return Err(violation(self));
        };
        if let Some(action) = action {
            match self.validate_invalid_tool_call_action(
                action,
                call,
                &resolving.turn.policy,
                |run| run.diagnostic_history(&resolving.turn, &resolving.original_choice),
            )? {
                Recovery::Retry(feedback) => {
                    let position = resolving.original_position();
                    self.history.commit(feedback_messages(
                        resolving.turn.head,
                        resolving.original_choice,
                        position,
                        &feedback,
                    ));
                    self.state = RunState::READY;
                    return Ok(ModelTurnOutcome::TurnRetried);
                }
                Recovery::Repair(tool_name) => {
                    if let Some(AssistantContent::ToolCall(call)) = resolving.turn.items.get_mut(at)
                    {
                        call.function.name = tool_name;
                    }
                }
                Recovery::Skip(reason) => {
                    let result =
                        tool_result_message(call.id.clone(), call.function.name.clone(), reason);
                    resolving.turn.skipped.insert(at, result);
                }
            }
            resolving.recovered = true;
            resolving.next_index += 1;
        } else {
            resolving.turn.ignore_invalid(at);
        }
        Ok(self.advance_resolution(
            resolving.turn,
            resolving.next_index,
            Some(resolving.original_choice),
            resolving.recovered,
        ))
    }

    /// Apply one [`ToolAnswer`] for the pending [`AgentRunStep::CallTools`].
    /// See [`answer_all`](Self::answer_all).
    pub fn answer(&mut self, answer: ToolAnswer) -> Result<(), PromptError> {
        self.answer_all([answer])
    }

    /// Apply answers for the pending [`AgentRunStep::CallTools`], all or none.
    /// The run builds each result; once every call is answered they are
    /// committed as one user message in call order.
    ///
    /// # Errors
    /// A protocol violation, storing nothing, for an answer whose call is not
    /// open with the same turn, position, kind, id, name and arguments.
    /// A malformed call's `Stop`, `Fail` or `Repair` ends the run once
    /// every answer is checked; the run keeps the other answers, and the
    /// first such answer in call order wins.
    pub fn answer_all(
        &mut self,
        answers: impl IntoIterator<Item = ToolAnswer>,
    ) -> Result<(), PromptError> {
        let RunState::ExecutingTools(batch, _) = &mut self.state else {
            return Err(self.protocol_violation("answer called without a pending CallTools step"));
        };
        let turn = self.current_turn;
        // Stage only this submission. Call order decides which stop wins,
        // but submission order decides which protocol violation to report.
        let mut first = None;
        let mut rest = BTreeMap::new();
        let mut any_executed = false;
        for ToolAnswer { ticket, kind } in answers {
            let issued = ticket.turn;
            let index = ticket.index;
            let call = &ticket.tool_call.id;
            let content = match (batch.slots.get(index), kind) {
                _ if issued != turn => {
                    return Err(self.protocol_violation(format_args!(
                        "answer for tool call id `{call}` of model turn {issued}, but the pending calls are from turn {turn}"
                    )));
                }
                (slot, _)
                    if matches!(slot, Some(ToolSlot::Answered(_)))
                        || matches!(first, Some((i, _)) if i == index)
                        || rest.contains_key(&index) =>
                {
                    return Err(self.protocol_violation(format_args!(
                        "answer for tool call id `{call}` that is already answered"
                    )));
                }
                (Some(ToolSlot::Execute(tool_call)), AnswerKind::Executed(result))
                    if ticket.matches(tool_call) =>
                {
                    any_executed |= !result.is_skipped();
                    Ok(UserContent::ToolResult(tool_call.answer(&result)))
                }
                (Some(ToolSlot::Malformed(tool_call)), AnswerKind::Malformed(action))
                    if ticket.matches(tool_call) =>
                {
                    malformed_answer(tool_call, action)
                }
                _ => {
                    return Err(self.protocol_violation(format_args!(
                        "answer for tool call id `{call}` does not match the pending call at position {index}"
                    )));
                }
            };
            if first.is_none() {
                first = Some((index, content));
            } else {
                rest.insert(index, content);
            }
        }
        self.effect_committed |= any_executed;
        let first_end = first
            .into_iter()
            .chain(rest)
            .filter_map(|(index, answer)| match answer {
                Ok(content) => {
                    *batch.slots.get_mut(index)? = ToolSlot::Answered(content);
                    None
                }
                Err(end) => Some((index, end)),
            })
            .min_by_key(|(index, _)| *index);
        if first_end.is_none() && !batch.complete() {
            return Ok(());
        }
        self.history
            .commit([ToolBatch::close(batch.slots.drain(..))]);
        if let Some((_, end)) = first_end {
            self.state = RunState::Failed;
            return Err(match end {
                Ok(reason) => self.cancel_error(reason),
                Err(error) => error,
            });
        }
        self.state = RunState::READY;
        Ok(())
    }

    /// Only a suspended turn needs a second copy for diagnostics and retries.
    fn advance_resolution(
        &mut self,
        turn: TurnState,
        start: usize,
        original: Option<Vec<AssistantContent>>,
        recovered: bool,
    ) -> ModelTurnOutcome {
        if let Some((next_index, call)) = turn.next_invalid(start) {
            self.pin_output_tool(&turn.policy);
            let original_choice = original.unwrap_or_else(|| turn.items.clone());
            let context = self.invalid_context(&turn, &original_choice, call);
            self.state = RunState::ResolvingToolCalls(ResolvingState {
                original_choice,
                next_index,
                recovered,
                any_skipped: !turn.skipped.is_empty(),
                turn,
            });
            return ModelTurnOutcome::NeedsResolution(context);
        }
        self.accept_turn(turn);
        ModelTurnOutcome::Continue {
            response_hook_suppressed: recovered,
        }
    }

    fn accept_turn(&mut self, mut turn: TurnState) {
        self.pin_output_tool(&turn.policy);
        // A skip suppresses execution of every peer in the turn.
        if !turn.skipped.is_empty() {
            for (index, item) in turn.items.iter().enumerate() {
                if let AssistantContent::ToolCall(tool_call) = item {
                    turn.skipped
                        .entry(index)
                        .or_insert_with(|| not_executed(tool_call));
                }
            }
        }
        self.state = RunState::AwaitingAdvance(turn);
    }

    /// Record a streamed attempt's terminal metadata and aggregate its usage.
    /// All arguments must come from that attempt's final event; do not record a
    /// stream that ended without one. All-`None` counters mean unreported usage.
    ///
    /// Allowed once per model attempt: while awaiting its response, or after
    /// its streamed rollback before the next model step. Other states and
    /// duplicate records return a cancellation error. Abandoned streams must
    /// still be drained for usage.
    ///
    /// Origin remains unset; use [`Self::record_streamed_completion_response`]
    /// when the driver has the folded response.
    pub fn record_streamed_completion_call(
        &mut self,
        usage: Usage,
        identity: ResponseIdentity,
        finish_reason: Option<FinishReason>,
        raw: serde_json::Value,
    ) -> Result<CompletionCall, PromptError> {
        self.record_streamed_call(None, usage, identity, finish_reason, raw)
    }

    /// Record a streamed attempt's terminal response, including its origin.
    /// Only pass a response from a stream that ended successfully. The same
    /// once-per-attempt rules as [`Self::record_streamed_completion_call`] apply.
    pub fn record_streamed_completion_response(
        &mut self,
        response: &CompletionResponse,
    ) -> Result<CompletionCall, PromptError> {
        self.record_streamed_response_with_raw(response, response.raw.clone())
    }

    /// [`Self::record_streamed_completion_response`] with `raw` supplied by
    /// the caller, which may have moved it out of `response`.
    pub(crate) fn record_streamed_response_with_raw(
        &mut self,
        response: &CompletionResponse,
        raw: serde_json::Value,
    ) -> Result<CompletionCall, PromptError> {
        self.record_streamed_call(
            Some(response.origin.clone()),
            response.usage,
            response.identity(),
            response.finish_reason(),
            raw,
        )
    }

    fn record_streamed_call(
        &mut self,
        origin: Option<Origin>,
        usage: Usage,
        identity: ResponseIdentity,
        finish_reason: Option<FinishReason>,
        raw: serde_json::Value,
    ) -> Result<CompletionCall, PromptError> {
        let recordable = match &mut self.state {
            RunState::AwaitingModel { recorded } => !std::mem::replace(recorded, true),
            RunState::PreparingRequest { rollback_owed } => std::mem::take(rollback_owed),
            _ => false,
        };
        if !recordable {
            return Err(self.protocol_violation(
                "record_streamed_completion_call called without a pending or rolled-back model attempt, or twice for one",
            ));
        }

        Ok(self
            .record_completion(origin, usage, identity, finish_reason, raw)
            .clone())
    }

    /// The recovery-hook context for an invalid tool call surfaced
    /// mid-stream by a [`streamed::StreamedTurnAssembler`].
    pub fn streamed_invalid_tool_call_context(
        &self,
        partial: &PartialStreamedTurn,
        invalid: &StreamedInvalidToolCall,
    ) -> InvalidToolCallContext {
        invalid.policy.invalid_call_context(
            &invalid.tool_call,
            invalid.args.clone(),
            self.streamed_diagnostic_history(partial, &invalid.tool_call),
            true,
            invalid.policy.name_reason(&invalid.tool_call),
        )
    }

    /// Feed the assembled streamed turn for the pending
    /// [`AgentRunStep::CallModel`].
    ///
    /// Rejects remaining disallowed tool names without further recovery. Requires
    /// a pending model step and exactly one prior call to
    /// [`AgentRun::record_streamed_completion_call`] for this attempt; otherwise
    /// returns a protocol error. Accepted turns await [`AgentRun::next_step`].
    pub fn streamed_turn(&mut self, turn: StreamedTurn) -> Result<(), PromptError> {
        if !self.pending_attempt("streamed_turn")? {
            return Err(self.protocol_violation(
                "streamed_turn called before record_streamed_completion_call recorded the turn's completion call",
            ));
        }

        let turn = TurnState::new(turn.head, turn.choice, turn.policy, turn.cut_off);
        if let Some((_, call)) = turn.next_invalid(0) {
            let name = call.function.name.to_string();
            let history = self.owned_history(assistant_turn(turn.head, turn.items));
            self.state = RunState::Failed;
            return Err(turn.policy.unknown_call(name, history));
        }
        self.accept_turn(turn);
        Ok(())
    }

    /// Diagnostic history for a streamed turn: the run's messages plus the
    /// partial assistant turn under inspection.
    fn streamed_diagnostic_history(
        &self,
        partial: &PartialStreamedTurn,
        invalid: &ToolCall,
    ) -> Vec<Message> {
        self.owned_history(partial.assistant_message(Some(invalid.clone())))
    }

    /// History used for invalid tool-call diagnostics: the run's messages plus
    /// the unmodified assistant turn under inspection.
    fn diagnostic_history(&self, turn: &TurnState, original: &[AssistantContent]) -> Vec<Message> {
        self.owned_history(assistant_message(turn.head.clone(), original.to_vec()))
    }

    /// Whether the pending model attempt's streamed completion call is
    /// recorded; a protocol violation naming `op` when no attempt is pending.
    fn pending_attempt(&self, op: &str) -> Result<bool, PromptError> {
        match self.state {
            RunState::AwaitingModel { recorded } => Ok(recorded),
            _ => Err(self
                .protocol_violation(format_args!("{op} called without a pending CallModel step"))),
        }
    }

    fn protocol_violation(&self, reason: impl std::fmt::Display) -> PromptError {
        self.cancel_error(format!("agent run driver protocol violation: {reason}"))
    }
}

impl AgentRun {
    /// Build a run from a [`RunSpec`], a prompt and an optional prior history.
    ///
    /// Applies the spec's budget, invalid-call retries and output validation;
    /// everything else in the spec is request-shaping the driver reads when it
    /// prepares each model call. `spec.tool_choice` reaches invalid-call
    /// validation only through the turn's [`TurnPolicy`]: pass
    /// `prepared.policy` from [`prepare_request`] to
    /// [`ModelTurn::from_response`] or [`ModelTurn::from_policy`].
    pub fn from_spec(
        spec: &RunSpec,
        prompt: impl Into<Message>,
        history: Option<Vec<Arc<Message>>>,
    ) -> Self {
        Self {
            max_turns: spec.effective_max_turns(),
            max_invalid_tool_call_retries: spec.max_invalid_tool_call_retries,
            max_consecutive_malformed_tool_calls: spec.max_consecutive_malformed_tool_calls,
            unhandled_invalid_tool_call: spec.unhandled_invalid_tool_call,
            output_schema: spec
                .output_schema
                .as_ref()
                .map(|schema| schema.as_value().clone()),
            max_output_retries: spec.max_output_retries,
            output_tool_name: spec.output_tool_name.clone(),
            chat_history: history,
            ..Self::new(prompt)
        }
    }
}

// Compile-time contract: run state is plain, owned data a host can keep in
// shared state (worker pools, ECS components) on native targets.
#[cfg(not(target_family = "wasm"))]
const _: fn() = || {
    fn assert_send_sync_static<T: Send + Sync + 'static>() {}
    assert_send_sync_static::<AgentRun>();
    assert_send_sync_static::<AgentRunStep>();
    assert_send_sync_static::<PendingToolCall>();
    assert_send_sync_static::<ModelTurn>();
    assert_send_sync_static::<StreamedTurn>();
    assert_send_sync_static::<StreamedTurnAssembler>();
    assert_send_sync_static::<PromptResponse>();
    assert_send_sync_static::<CompletionCall>();
    assert_send_sync_static::<PromptError>();
    assert_send_sync_static::<TurnTools>();
};

/// The result content for a malformed call answered with `action`, or how
/// the answer ends the run: `Ok` with a stop reason, or `Err` with the failure.
fn malformed_answer(
    tool_call: &ToolCall,
    action: Option<InvalidToolCallAction>,
) -> Result<UserContent, Result<String, PromptError>> {
    let name = &tool_call.function.name;
    let raw = tool_call
        .function
        .invalid_arguments
        .as_deref()
        .unwrap_or_default();
    let feedback = match action {
        None => invalid_arguments_feedback(name.as_str(), raw),
        Some(InvalidToolCallAction::Retry { feedback }) => feedback,
        Some(InvalidToolCallAction::Skip { reason }) => reason,
        Some(InvalidToolCallAction::Stop { reason }) => return Err(Ok(reason)),
        Some(InvalidToolCallAction::Fail | InvalidToolCallAction::Repair { .. }) => {
            return Err(Err(PromptError::malformed_call(name, raw, 1, None)));
        }
    };
    Ok(tool_result_message(
        tool_call.id.clone(),
        name.clone(),
        feedback,
    ))
}

#[cfg(test)]
mod tests;
