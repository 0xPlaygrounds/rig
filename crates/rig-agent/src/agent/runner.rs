//! Hook-aware execution of [`AgentRun`] with per-run overrides, completion
//! requests and tools.
//!
//! ```rust,no_run
//! # use rig_agent::Agent;
//! # async fn example(agent: Agent) -> Result<(), Box<dyn std::error::Error>> {
//! let response = agent
//!     .prompt("What is 2 + 2?")
//!     .max_turns(3)
//!     .run()
//!     .await?;
//! println!("{}", response.output());
//! # Ok(())
//! # }
//! ```

use std::sync::Arc;

use tracing_futures::Instrument;

use super::{AgentSettings, completion::Agent, hook::HookContext, telemetry::acquire_agent_span};
use crate::run::{AgentRun, response::PromptResponse, spec::UnhandledInvalidToolCall};
use rig_core::completion::{ModelRef, ProviderOptions};
use rig_core::error::ProviderError;

use crate::{
    completion::{Document, Message, PromptError},
    tool::{ToolContext, server::ToolServerHandle},
};

use super::UNKNOWN_AGENT_NAME;

/// A hook-aware driver over [`AgentRun`]: [`AgentSettings`] at the
/// [`Running`] stage, on a copy of the agent's settings.
///
/// Construct one with [`Agent::prompt`] (a fresh run) or [`Agent::resume`]
/// (a persisted one), attach hooks with [`add_hook`](Self::add_hook), then
/// call [`run`](Self::run) (blocking), [`stream`](Self::stream)
/// (incremental) or [`run_channel`](Self::run_channel) (a future plus an
/// event feed). Hooks are held in a [`HookStack`](super::hook::HookStack), an ordered,
/// runtime-composable list; `run()` and `stream()` share the same loop and fire
/// the same events, so they behave identically apart from the streamed delta
/// events the medium adds.
///
/// `O` is what `.await` recovers: `()` for the raw [`PromptResponse`], or a
/// [`TypedOutput`](super::TypedOutput) for a typed run.
pub type AgentRunner<O = ()> = AgentSettings<Running<O>>;

/// What only an [`AgentRunner`] holds: where its run starts, how it
/// dispatches tools, and the output `O` that `.await` recovers.
#[derive(Clone)]
pub struct Running<O = ()> {
    /// Where the run starts: a prompt ([`Agent::prompt`]) or a persisted
    /// run to continue ([`Agent::resume`]).
    pub(crate) origin: RunOrigin,
    pub(crate) chat_history: Option<Vec<Arc<Message>>>,
    pub(crate) tool_server_handle: ToolServerHandle,
    /// Typed context cloned freshly for every tool dispatch.
    pub(crate) tool_context: ToolContext,
    pub(crate) concurrency: usize,
    /// Whether a tool call waits for the earlier calls of its reply it
    /// conflicts with ([`ordered_by_footprint`](AgentRunner::ordered_by_footprint)).
    pub(crate) ordered: bool,
    pub(crate) output: O,
}

/// Where a run starts. A prompt builds a fresh [`AgentRun`]; a persisted run
/// is continued as it is, so neither a prompt nor a history applies to it.
#[derive(Clone)]
pub(crate) enum RunOrigin {
    Prompt(Message),
    Resume(AgentRun),
}

impl AgentRunner {
    /// Build a runner from an agent, seeding it with the agent's default hook
    /// stack. The one construction site behind [`Agent::prompt`] and the
    /// typed and extractor runs.
    pub(crate) fn from_agent(agent: &Agent, prompt: impl Into<Message>) -> Self {
        Self::new(agent, RunOrigin::Prompt(prompt.into()))
    }

    /// Build a runner that continues `run` ([`Agent::resume`]).
    pub(crate) fn resuming(agent: &Agent, run: AgentRun) -> Self {
        Self::new(agent, RunOrigin::Resume(run))
    }

    fn new(agent: &Agent, origin: RunOrigin) -> Self {
        Self {
            config: agent.config.clone(),
            stage: Running {
                origin,
                chat_history: None,
                tool_server_handle: agent.tool_server_handle.clone(),
                tool_context: ToolContext::new(),
                concurrency: 1,
                ordered: false,
                output: (),
            },
        }
    }

    /// Configure the synthetic tool used by an internal Tool-output flow.
    pub(crate) fn output_tool(
        mut self,
        name: impl Into<String>,
        description: impl Into<String>,
        augment_preamble: bool,
    ) -> Self {
        let spec = self.config.spec_mut();
        spec.output_tool_name = Some(name.into());
        spec.output_tool_description = Some(description.into());
        spec.augment_output_preamble = augment_preamble;
        self
    }

    /// Set the policy for invalid tool calls that no hook resolves. A resumed
    /// run keeps the policy it persisted.
    pub fn unhandled_invalid_tool_call(mut self, policy: UnhandledInvalidToolCall) -> Self {
        self.config.spec_mut().unhandled_invalid_tool_call = policy;
        self
    }
}

impl<O> AgentRunner<O> {
    /// The store and log this run keeps its conversation in: none without a
    /// store, or with an explicit [`history`](AgentRunner::history).
    pub(crate) fn memory_log(&self) -> Option<(Arc<dyn super::memory::Persist>, String)> {
        let memory = self
            .config
            .memory
            .clone()
            .filter(|_| self.stage.chat_history.is_none())?;
        let log = self
            .config
            .conversation
            .as_ref()
            .or(self.config.name.as_ref());
        Some((memory, log.map_or_else(|| "agent".to_owned(), Clone::clone)))
    }

    /// Set the default model candidate for this run.
    ///
    /// This does not suppress registered model-selection hooks, which may
    /// replace the candidate before each model call (including retries).
    /// Append an unconditional selecting hook last when the run must always
    /// use one model.
    pub fn using_model(mut self, label: impl Into<ModelRef>) -> Self {
        self.config.select_model_label(label.into());
        self
    }

    /// Register `model` in the agent's table under a generated label and use
    /// it as this run's default. The registration is scoped to this runner
    /// and the run it produces: it leaves the table when they drop.
    pub fn using_model_value(
        mut self,
        model: impl Into<rig_core::DynModel<rig_core::operation::Completion>>,
    ) -> Self {
        self.config.select_anonymous_model(model);
        self
    }

    /// Set the typed context cloned for every tool dispatch in this run.
    pub fn tool_context(mut self, context: ToolContext) -> Self {
        self.stage.tool_context = context;
        self
    }

    /// Set the chat history preceding the prompt. The run then neither
    /// loads nor saves a memory store's conversation.
    pub fn history<I, T>(mut self, history: I) -> Self
    where
        I: IntoIterator<Item = T>,
        T: Into<Message>,
    {
        let history = history.into_iter().map(|message| Arc::new(message.into()));
        self.stage.chat_history = Some(history.collect());
        self
    }

    /// Append one static context document for this run.
    pub fn document(mut self, document: Document) -> Self {
        self.config.spec_mut().static_context.push(document);
        self
    }

    /// Append static context documents for this run.
    pub fn documents(mut self, documents: impl IntoIterator<Item = Document>) -> Self {
        self.config.spec_mut().static_context.extend(documents);
        self
    }

    /// Shallow-merge object fields into the provider-specific parameters for
    /// this run. Later fields win. A non-object baseline is replaced by the
    /// supplied object. A later completion-call hook patch has final
    /// precedence: object values shallow-merge, while a non-object on either
    /// side causes wholesale replacement by the hook value.
    pub fn merge_additional_params(
        mut self,
        params: serde_json::Map<String, serde_json::Value>,
    ) -> Self {
        let spec = self.config.spec_mut();
        spec.additional_params = crate::run::patch::overlay_params(
            spec.additional_params.take(),
            Some(serde_json::Value::Object(params)),
        );
        self
    }

    /// Overlay `options` on the agent's generation options for this run:
    /// each field `options` sets wins, every other field keeps the agent's
    /// ([`GenerationOptions::overlay`](rig_core::completion::GenerationOptions::overlay)).
    /// A policy `options` sets wins too, so a run can restore
    /// [`OnUnsupported::Error`](rig_core::completion::OnUnsupported::Error)
    /// over an agent's `Ignore`.
    ///
    /// Calls apply in order: this overlays only the fields `options` sets,
    /// so it wins over a shortcut such as [`Self::seed`] called before it
    /// for those fields, and a shortcut called after it sets its one field
    /// on top.
    pub fn options(mut self, options: rig_core::completion::GenerationOptions) -> Self {
        let spec = self.config.spec_mut();
        spec.options = std::mem::take(&mut spec.options).overlay(&options);
        self
    }

    /// Set the stop sequences in this run's generation options, keeping its
    /// other fields: the same as
    /// `.options(GenerationOptions::new().stop(stop))`. As with that overlay,
    /// an empty list means "not set" and keeps the agent's stop sequences;
    /// it does not clear them. See [`Self::options`] for the order of calls.
    pub fn stop<S: Into<String>>(self, stop: impl IntoIterator<Item = S>) -> Self {
        self.options(rig_core::completion::GenerationOptions::new().stop(stop))
    }

    /// Overlay `options` on the agent's provider options for this run: each
    /// value `options` sets replaces the agent's at the same provider,
    /// section and pointer, and every other value keeps the agent's
    /// ([`ProviderOptions::overlay`]). A list is one value, replaced whole.
    pub fn provider_options(mut self, options: ProviderOptions) -> Self {
        let spec = self.config.spec_mut();
        spec.provider_options = std::mem::take(&mut spec.provider_options).overlay(&options);
        self
    }

    /// Limit concurrent tool calls in awaited and streamed runs. Defaults to one;
    /// zero is clamped to one. Sequential execution follows call order and stops
    /// at the first terminating error; concurrent hooks and side effects may interleave.
    /// Committed history always retains call order.
    ///
    /// Streams emit model tool calls when the turn commits. Execution confirmations
    /// and results appear in call order only after the whole batch succeeds;
    /// execution confirmations exclude calls whose bodies did not run.
    pub fn tool_concurrency(mut self, concurrency: usize) -> Self {
        self.stage.concurrency = concurrency.max(1);
        self
    }

    /// Order the tool calls of one reply by what each touches, for this run:
    /// a call waits to start until every earlier call of its reply that it
    /// conflicts with has settled ([`Touches::must_wait`]), and a waiting
    /// call holds no [`tool_concurrency`](Self::tool_concurrency) slot, so
    /// later calls that conflict with nothing unsettled before them start
    /// beside it. A call's footprint is what its tool says of it
    /// ([`Tool::footprint`](crate::tool::Tool::footprint)), read from the
    /// arguments the model sent, so a dispatch hook that rewrites them does
    /// not change whom the call waits for. A tool that cannot say may change
    /// anything ([`Touches::default`]). Off by default: calls start in call order
    /// as slots free up. The setting is not saved with the run.
    ///
    /// [`Touches::must_wait`]: rig_core::tool::Touches::must_wait
    /// [`Touches::default`]: rig_core::tool::Touches::default
    pub fn ordered_by_footprint(mut self, ordered: bool) -> Self {
        self.stage.ordered = ordered;
        self
    }

    /// Set the retry budget for invalid tool-call recovery. Invalid tool-call
    /// retries also consume the total model-call budget.
    pub fn max_invalid_tool_call_retries(mut self, retries: usize) -> Self {
        self.config.spec_mut().max_invalid_tool_call_retries = retries;
        self
    }

    /// Set how many consecutive turns may call a tool with arguments that are
    /// not a JSON object. Each such call is answered with feedback, or as the
    /// invalid-call hook decides; a turn whose calls all parse resets the
    /// count. Past the limit the run fails. `None`, the default, sets no
    /// limit. A resumed run keeps the limit it persisted.
    pub fn max_consecutive_malformed_tool_calls(mut self, limit: impl Into<Option<usize>>) -> Self {
        self.config.spec_mut().max_consecutive_malformed_tool_calls = limit.into();
        self
    }

    /// This runner recovering `output` instead, and the output it replaced.
    pub(crate) fn replace_output<P>(self, output: P) -> (AgentRunner<P>, O) {
        let stage = Running {
            origin: self.stage.origin,
            chat_history: self.stage.chat_history,
            tool_server_handle: self.stage.tool_server_handle,
            tool_context: self.stage.tool_context,
            concurrency: self.stage.concurrency,
            ordered: self.stage.ordered,
            output,
        };
        (
            AgentSettings {
                config: self.config,
                stage,
            },
            self.stage.output,
        )
    }

    pub(crate) fn agent_name_or_default(&self) -> &str {
        self.config.name.as_deref().unwrap_or(UNKNOWN_AGENT_NAME)
    }

    /// The [`AgentRun`] this runner drives: the persisted run it continues,
    /// or a fresh one from its prompt and configuration. The one construction
    /// site, so the blocking and streaming drivers configure runs identically.
    pub(crate) fn build_run(&self) -> AgentRun {
        let prompt = match &self.stage.origin {
            RunOrigin::Resume(run) => return run.clone(),
            RunOrigin::Prompt(prompt) => prompt.clone(),
        };
        AgentRun::from_spec(&self.config.spec, prompt, self.stage.chat_history.clone())
    }
}

impl AgentRunner {
    /// Open the per-run agent span, recording the prompt when content
    /// telemetry is enabled. Shared by the blocking and streaming surfaces.
    pub(crate) fn open_agent_span(&self, ambient: tracing::Span) -> (tracing::Span, bool) {
        let (agent_span, created_agent_span) = acquire_agent_span(
            ambient,
            self.agent_name_or_default(),
            self.config.spec.preamble.as_deref(),
            self.config.record_telemetry_content,
        );

        // A resumed run's prompt is inside its state: the span records none.
        if self.config.record_telemetry_content
            && let RunOrigin::Prompt(prompt) = &self.stage.origin
            && let Some(text) = prompt.rag_text()
        {
            agent_span.record("gen_ai.prompt", text);
        }

        (agent_span, created_agent_span)
    }

    /// The run-scoped hook context: minted once per run, shared by every
    /// hook event.
    pub(crate) fn hook_context(&self, is_streaming: bool) -> HookContext {
        HookContext::new(is_streaming, self.config.handlers.clone())
    }

    /// Drive the agent loop to completion, returning the aggregated
    /// [`PromptResponse`]. Hooks fire at every observable point; the first hook
    /// to terminate cancels the run. The run belongs to the span this method
    /// (or `.await`) was called in, wherever the future is polled.
    pub fn run(
        self,
    ) -> impl Future<Output = Result<PromptResponse, PromptError>> + rig_core::wasm_compat::WasmCompatSend
    {
        // Like `stream()`: the run belongs to the span it was started in,
        // not to whichever task first polls the future.
        let ambient = tracing::Span::current();
        let run_under = ambient.clone();
        async move { self.run_under(run_under).await.map_err(|(err, _)| err) }.instrument(ambient)
    }
}

/// `.await`ing a runner is [`run`](AgentRunner::run).
impl std::future::IntoFuture for AgentRunner {
    type Output = Result<PromptResponse, PromptError>;
    type IntoFuture = rig_core::wasm_compat::WasmBoxedFuture<'static, Self::Output>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.run())
    }
}

/// The error of a run that ended without a final response.
pub(crate) fn no_final_response() -> PromptError {
    PromptError::Provider(ProviderError::Response(
        "agent run ended without producing a final response".to_string(),
    ))
}

#[cfg(test)]
mod empty_turn_tests;
#[cfg(test)]
mod entry_tests;
#[cfg(test)]
mod ignore_tests;
#[cfg(test)]
mod settled_tests;
#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) mod prompt_tests;
