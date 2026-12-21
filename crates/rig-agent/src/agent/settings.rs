//! The settings an agent's builder and its runs share: one owner of the
//! agent's configuration and the data of its stage, [`Building`] an agent
//! or `Running` one run of it.
//!
//! ```
//! use rig_core::{DynModel, operation::Completion};
//! use rig_agent::{Agent, AgentBuilder};
//! fn careful(model: impl Into<DynModel<Completion>>) -> Agent {
//!     AgentBuilder::new(model).temperature(0.2).max_output_retries(1).build()
//! }
//! ```

use std::sync::Arc;

use rig_core::completion::{IntoOpt, KeyTarget, MapOptionKey, OptionKey};
use rig_core::message::ToolChoice;
use rig_core::wasm_compat::{WasmCompatSend, WasmCompatSync};

use super::{Building, completion::AgentConfig, hook::AgentHook};

/// Configure an agent before registration or a single prompt after registration.
/// The default stage, [`Building`], owns the pending handlers. The
/// [`Running`](super::Running) stage owns its settings. [`Self::prompt`]
/// moves them into one run. [`Agent::prompt`](super::Agent::prompt) copies
/// them from a reusable agent.
///
/// Apply shortcuts after `options` when building: it replaces all fields.
/// On a prompt, `options` overlays only the fields it sets.
#[derive(Clone)]
#[must_use = "settings do nothing until built or run"]
pub struct AgentBuilder<S = Building> {
    pub(crate) config: AgentConfig,
    /// What only this stage holds.
    pub(crate) stage: S,
}

macro_rules! option_setter {
    ($($(#[$doc:meta])* $name:ident($arg:ident: $ty:ty) => $($path:ident).+;)*) => {
        $(
            $(#[$doc])*
            pub fn $name(mut self, $arg: $ty) -> Self {
                self.config.spec_mut().$($path).+ = Some($arg);
                self
            }
        )*
    };
}

impl<S> AgentBuilder<S> {
    /// Set the system prompt.
    pub fn preamble(mut self, preamble: impl Into<String>) -> Self {
        self.config.spec_mut().preamble = Some(preamble.into());
        self
    }

    /// Remove the system prompt.
    pub fn without_preamble(mut self) -> Self {
        self.config.spec_mut().preamble = None;
        self
    }

    /// Remove the configured temperature.
    pub fn without_temperature(mut self) -> Self {
        self.config.spec_mut().temperature = None;
        self
    }

    /// Set the reasoning level or budget, keeping other generation options.
    pub fn reasoning(mut self, reasoning: impl Into<rig_core::completion::Reasoning>) -> Self {
        self.config.spec_mut().options.reasoning = Some(reasoning.into());
        self
    }

    option_setter! {
        /// Set the tool-choice policy.
        tool_choice(tool_choice: ToolChoice) => tool_choice;
        /// Set the sampling temperature.
        temperature(temperature: f64) => temperature;
        /// Set the output-token cap.
        max_tokens(max_tokens: u64) => max_tokens;
        /// Set the total model-call budget, including the initial call and every
        /// retry or continuation. Zero emits no model calls; one permits only the
        /// initial call. Exceeding the budget returns [`PromptError::MaxTurns`](crate::completion::PromptError::MaxTurns),
        /// which a typed run wraps in
        /// [`StructuredOutputError::Prompt`](crate::completion::StructuredOutputError::Prompt).
        max_turns(max_turns: usize) => max_turns;
        /// Set the cache retention, keeping other generation options.
        cache(cache: rig_core::completion::CacheRetention) => options.cache;
        /// Set the service tier, keeping other generation options.
        service_tier(tier: rig_core::completion::ServiceTier) => options.service_tier;
        /// Set the answer verbosity, keeping other generation options.
        verbosity(verbosity: rig_core::completion::Verbosity) => options.verbosity;
        /// Set whether the model may call several tools in one turn, keeping other generation options.
        parallel_tool_calls(parallel: bool) => options.parallel_tool_calls;
        /// Set the nucleus sampling probability mass, keeping other generation options.
        top_p(top_p: f64) => options.top_p;
        /// Set the sampling seed, keeping other generation options.
        seed(seed: u64) => options.seed;
        /// Set what happens to an option the wire or model cannot honour, keeping other generation options.
        /// Each model checks its calls at encode time, including after a route
        /// change. `Error` refuses the call before sending it. `Ignore` drops
        /// unsupported fields with a warning. Use [`DynModel::check`](rig_core::DynModel::check)
        /// to inspect all refusals before starting a run.
        on_unsupported(policy: rig_core::completion::OnUnsupported) => options.on_unsupported;
    }

    /// Set the typed provider option `key` to `value`, replacing the value
    /// there and keeping the others ([`ProviderOptions::set`]). A value
    /// that does not serialize fails each request's encode.
    ///
    /// [`ProviderOptions::set`]: rig_core::completion::ProviderOptions::set
    pub fn opt<V>(mut self, key: OptionKey<impl KeyTarget, V>, value: impl IntoOpt<V>) -> Self {
        let spec = self.config.spec_mut();
        spec.provider_options = std::mem::take(&mut spec.provider_options).set(key, value);
        self
    }

    /// Append `item` to the typed list option `key`, after the items
    /// already there ([`ProviderOptions::push`]).
    ///
    /// [`ProviderOptions::push`]: rig_core::completion::ProviderOptions::push
    pub fn push_opt<T>(
        mut self,
        key: OptionKey<impl KeyTarget, Vec<T>>,
        item: impl IntoOpt<T>,
    ) -> Self {
        let spec = self.config.spec_mut();
        spec.provider_options = std::mem::take(&mut spec.provider_options).push(key, item);
        self
    }

    /// Set entry `name` of the typed map option `key`, beside the entries
    /// already there ([`ProviderOptions::insert`]).
    ///
    /// [`ProviderOptions::insert`]: rig_core::completion::ProviderOptions::insert
    pub fn insert_opt<K: ToString, V: serde::Serialize>(
        mut self,
        key: MapOptionKey<impl KeyTarget, K, V>,
        name: impl IntoOpt<K>,
        value: impl IntoOpt<V>,
    ) -> Self {
        let spec = self.config.spec_mut();
        spec.provider_options = std::mem::take(&mut spec.provider_options).insert(key, name, value);
        self
    }

    /// Record sensitive request, response, and tool content on GenAI
    /// telemetry spans, or not. Off unless the agent turned it on. Enabling
    /// it can expose prompts, retrieved context, tool results, model
    /// responses, the tool definitions sent with each completion
    /// (`gen_ai.tool.definitions`), and other sensitive or high-cardinality
    /// data through OpenTelemetry span attributes, which can raise
    /// observability storage and query costs. Structural metadata and token
    /// usage are recorded either way.
    pub fn record_content_telemetry(mut self, enabled: bool) -> Self {
        self.config.record_telemetry_content = enabled;
        self
    }

    /// Accept finish reasons outside the normalized vocabulary
    /// ([`FinishReason::Other`](rig_core::completion::FinishReason::Other))
    /// as a normal stop. Off by default: such a turn fails the run,
    /// and history replay leaves it out. When on, the turn succeeds, its
    /// tool calls run, and it replays.
    ///
    /// `Other` also holds genuine failures, such as Gemini's
    /// `MALFORMED_FUNCTION_CALL` and `RECITATION` or Bedrock's
    /// `malformed_tool_use`, so tool calls from a malformed reply may run.
    /// Filtered content still fails the turn.
    pub fn accept_unknown_finish_reasons(mut self, accept: bool) -> Self {
        self.config.spec_mut().accept_unknown_finish_reasons = accept;
        self
    }

    /// Set how many times a final answer that fails the output schema may
    /// be reprompted before failing the run.
    pub fn max_output_retries(mut self, retries: usize) -> Self {
        self.config.spec_mut().max_output_retries = retries;
        self
    }

    /// Retry failed model turns according to `retry` while no tool body has run
    /// and no answer text has been forwarded to the caller.
    pub fn turn_retry(mut self, retry: impl Into<rig_core::driver::RetryPolicy>) -> Self {
        self.config.turn_retry = Some(retry.into());
        self
    }

    /// Keep each run's conversation in `store`: a run loads it before its
    /// first model call and saves its messages there once it finished, so
    /// the next run goes on from them. A runner's store replaces the
    /// agent's for that run, such as a store chosen per request; one store
    /// also holds every user's conversation, a log each
    /// ([`conversation`](Self::conversation)).
    ///
    /// A run that fails or is cancelled before saving stores nothing. A failed
    /// load or save fails the run with
    /// [`PromptError::Memory`](crate::completion::PromptError::Memory); a
    /// failed save leaves persistence uncertain, since a remote store may have
    /// applied the append before failing to answer. Of
    /// two runs that loaded the same log, even at once, the second to save
    /// fails with [`SessionError::Changed`](rig_memory::SessionError::Changed)
    /// and adds nothing to it. A run with an explicit
    /// [`history`](AgentBuilder::history) neither loads nor saves. Any
    /// rig-memory store will do, a host's `Arc<dyn Store>` among them.
    ///
    /// ```
    /// use rig_agent::AgentBuilder;
    /// use rig_core::Model;
    /// use rig_core::test_utils::MockTurn;
    /// use rig_memory::{MemoryStore, load};
    ///
    /// # tokio_test::block_on(async {
    /// let store = MemoryStore::default();
    /// let model = Model::from_turns([MockTurn::text("Hi Alice!")]);
    /// let agent = AgentBuilder::new(model).memory(store.clone()).build();
    /// agent.prompt("I am Alice.").conversation("alice").await?;
    /// assert_eq!(load(&store, "alice")?.messages().len(), 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// # }).unwrap();
    /// ```
    pub fn memory(
        mut self,
        store: impl rig_memory::AsyncStore + WasmCompatSend + WasmCompatSync + 'static,
    ) -> Self {
        self.config.memory = Some(Arc::new(store));
        self
    }

    /// The log of the [`memory`](Self::memory) store that runs load and
    /// save, one conversation per log: by default the agent's
    /// [`name`](AgentBuilder::name), or `agent`, so agents sharing a store
    /// keep apart; renaming the agent then starts a new conversation, so
    /// name the log for one that must outlive a rename. A log name is one
    /// part of a [`check_name`](rig_memory::check_name) name; a run on one
    /// that is not fails before its first model call.
    pub fn conversation(mut self, log: impl Into<String>) -> Self {
        self.config.conversation = Some(log.into());
        self
    }

    /// Append a hook, after the hooks already on the stack. Hooks run in
    /// registration order; how their results compose is event-dependent
    /// (model selections and `ToolCall`/`ToolResult` rewrites chain,
    /// `CompletionCall` request patches accumulate and merge, while
    /// model-turn steering and observe-only/recovery events use their
    /// event-specific terminal action). See the [`hook`](crate::agent::hook)
    /// module docs.
    pub fn add_hook<H>(mut self, hook: H) -> Self
    where
        H: AgentHook + 'static,
    {
        self.config.hooks.push(hook);
        self
    }
}
