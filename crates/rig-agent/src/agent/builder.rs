//! Agent construction over its own or a host's handler table, with the
//! builder's tools, a shared tool server, or both (the builder's tools join
//! the shared server at build).
//!
//! ```
//! use rig_core::{DynModel, operation::Completion};
//! use rig_agent::{Agent, AgentBuilder};
//! fn assistant(model: impl Into<DynModel<Completion>>) -> Agent {
//!     AgentBuilder::new(model).preamble("Be concise.").build()
//! }
//! ```

use std::sync::{Arc, OnceLock};

use crate::handlers::Handlers;
use rig_core::serve::adapters::{ModelAdapter, RetrieveAdapter};
use rig_core::serve::{ErasedHandler, Recorder};
use rig_core::{
    completion::{Document, ModelRef, ProviderOptions, ProviderToolDefinition},
    effect::{HandlerKey, Key, RetrieveQuery},
    vector_store::{VectorSearchRequest, VectorStoreIndex, request::DynamicSearchFilter},
    wasm_compat::{WasmCompatSend, WasmCompatSync},
};
use schemars::{JsonSchema, Schema, schema_for};

use crate::{
    agent::{AgentHook, CompletionCallEvent, HookAction, HookContext, RequestPatch},
    tool::{
        RegisteredTool, ToolSet,
        server::{ToolServer, ToolServerHandle},
    },
};

use super::{
    Agent, AgentSettings, OutputMode,
    completion::{AgentConfig, default_owner, register_generated},
};

/// The `dynamic_context` hook: retrieves documents for the prompt through
/// the agent's handlers (a `Handle<RetrieveQuery>` bound to the index registered at
/// build) and patches them into the request as extra context.
struct DynamicContext {
    samples: usize,
    /// The index's key, minted at build once the agent's owner is known.
    key: Arc<OnceLock<Key<RetrieveQuery>>>,
}

impl AgentHook for DynamicContext {
    async fn on_completion_call(
        &self,
        ctx: &HookContext,
        event: CompletionCallEvent<'_>,
    ) -> HookAction<RequestPatch> {
        let Some(query) = super::completion::retrieval_query(event.prompt, event.history) else {
            return HookAction::Continue;
        };
        let Some(key) = self.key.get() else {
            return HookAction::stop("dynamic context is keyed at build; this hook was not built");
        };
        let index = match ctx.bind(key) {
            Ok(index) => index,
            Err(report) => {
                return HookAction::stop(format!(
                    "failed to bind the dynamic context index: {report}"
                ));
            }
        };

        let request = VectorSearchRequest::new(query, self.samples as u64);
        match index.top_n::<serde_json::Value>(request).await {
            Ok(results) => HookAction::Apply(RequestPatch::new().extra_context(
                results.into_iter().map(|result| {
                    Document {
                        text: serde_json::to_string_pretty(&result.document)
                            .unwrap_or_else(|_| result.document.to_string()),
                        id: result.id,
                        additional_props: Default::default(),
                    }
                }),
            )),
            Err(error) => HookAction::stop(format!("failed to retrieve dynamic context: {error}")),
        }
    }
}

/// Each pending handler owns the destination for its owner-qualified key.
enum Binding {
    Default(ModelRef),
    Route(ModelRef),
    Context(Arc<OnceLock<Key<RetrieveQuery>>>),
}

/// Builds an [`Agent`]: [`AgentSettings`] at the [`Building`] stage.
///
/// Every handler the builder registers (the default model, model routes,
/// dynamic-context indexes) is minted a key under the agent's owner label at
/// build: `<owner>/model:<label>` and `<owner>/retrieve:context#<n>`. Hosts sharing a table must choose distinct
/// owners to avoid replacing each other's bindings. The explicit owner takes
/// precedence over the agent name, then a generated `agent#<n>` label.
pub type AgentBuilder = AgentSettings<Building>;

/// What only an [`AgentBuilder`] holds: what [`build`](AgentBuilder::build)
/// registers, under the owner it settles. Not `Clone`: the tools and
/// pending handlers are registered once.
pub struct Building {
    /// The tools added through the builder.
    tools: ToolServer,
    /// The shared registry, if any; the builder's tools join it at build.
    shared: Option<ToolServerHandle>,
    owner: Option<String>,
    pending: Vec<(Binding, ErasedHandler)>,
    recorder: Option<Arc<dyn Recorder + Send + Sync>>,
}

impl AgentBuilder {
    /// Name the agent.
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.config.name = Some(name.into());
        self
    }

    /// Describe the agent.
    pub fn description(mut self, description: impl Into<String>) -> Self {
        self.config.description = Some(description.into());
        self
    }

    /// Append a paragraph to the system prompt.
    pub fn append_preamble(mut self, doc: &str) -> Self {
        let preamble = &mut self.config.spec_mut().preamble;
        *preamble = Some(format!("{}\n{doc}", preamble.take().unwrap_or_default()));
        self
    }

    /// Add a static context document.
    pub fn context(mut self, doc: impl Into<String>) -> Self {
        let documents = &mut self.config.spec_mut().static_context;
        documents.push(Document {
            id: format!("static_doc_{}", documents.len()),
            text: doc.into(),
            additional_props: Default::default(),
        });
        self
    }

    /// Retrieve `samples` documents from `index` for every prompt and add
    /// them as context. The index is registered in the agent's table.
    pub fn dynamic_context<I, F>(self, samples: usize, index: I) -> Self
    where
        I: VectorStoreIndex<Filter = F> + 'static,
        F: DynamicSearchFilter + WasmCompatSend + WasmCompatSync + 'static,
    {
        self.dynamic_context_handler(samples, RetrieveAdapter::new(index))
    }

    /// Retrieve `samples` documents through a retrieval-family handler registered
    /// under the next context key, using the dynamic-context hook lifecycle.
    pub fn dynamic_context_handler(
        mut self,
        samples: usize,
        handler: impl rig_core::serve::Serve + 'static,
    ) -> Self {
        let key = Arc::new(OnceLock::new());
        self.stage
            .pending
            .push((Binding::Context(key.clone()), ErasedHandler::new(handler)));
        self.add_hook(DynamicContext { samples, key })
    }

    /// Set provider passthrough parameters.
    pub fn additional_params(mut self, params: serde_json::Value) -> Self {
        self.config.spec_mut().additional_params = Some(params);
        self
    }

    /// Add a provider-hosted tool (web search, code execution and the like)
    /// to every request, after the agent's function tools. The provider runs
    /// it; the agent never dispatches it. Calls accumulate. A
    /// [`RequestPatch`]'s `active_tools` does not filter it; a turn's
    /// [`ToolChoice::None`](crate::completion::message::ToolChoice::None)
    /// keeps the model off it.
    pub fn provider_tool(self, tool: ProviderToolDefinition) -> Self {
        self.provider_tools([tool])
    }

    /// Add provider-hosted tools in order, as [`Self::provider_tool`] does.
    pub fn provider_tools(
        mut self,
        tools: impl IntoIterator<Item = ProviderToolDefinition>,
    ) -> Self {
        self.config.spec_mut().provider_tools.extend(tools);
        self
    }

    /// Set the portable generation options every request of this agent
    /// carries. A run's [`AgentRunner::options`](crate::agent::AgentRunner::options)
    /// overlays them field by field. Calls apply in order: this replaces
    /// every field, so a shortcut such as [`Self::seed`] called before it is
    /// lost, and one called after it sets its one field on top.
    pub fn options(mut self, options: rig_core::completion::GenerationOptions) -> Self {
        self.config.spec_mut().options = options;
        self
    }

    /// Set the stop sequences in the agent's generation options, as
    /// [`GenerationOptions::stop`](rig_core::completion::GenerationOptions::stop) does,
    /// keeping its other fields. See
    /// [`Self::options`] for the order of calls.
    pub fn stop<S: Into<String>>(mut self, stop: impl IntoIterator<Item = S>) -> Self {
        self.config.spec_mut().options =
            std::mem::take(&mut self.config.spec_mut().options).stop(stop);
        self
    }

    /// Set the typed per-provider options every request of this agent
    /// carries. A run's
    /// [`AgentRunner::provider_options`](crate::agent::AgentRunner::provider_options)
    /// replaces each value it sets and keeps the others.
    ///
    /// Calls apply in order: this replaces every entry, so a value set by
    /// an earlier [`Self::opt`] is lost, and a later [`Self::opt`] sets its
    /// value on top.
    pub fn provider_options(mut self, options: ProviderOptions) -> Self {
        self.config.spec_mut().provider_options = options;
        self
    }

    /// Constrain the output to `T`'s JSON schema.
    pub fn output_schema<T: JsonSchema>(self) -> Self {
        self.output_schema_raw(schema_for!(T))
    }

    /// Constrain the output to a raw JSON schema.
    pub fn output_schema_raw(self, schema: Schema) -> Self {
        self.with_output_schema(rig_core::completion::OutputSchema::new(schema))
    }

    /// Constrain the output to a configured
    /// [`OutputSchema`](rig_core::completion::OutputSchema) (with explicit wire
    /// name or sanitization override).
    pub fn with_output_schema(mut self, schema: rig_core::completion::OutputSchema) -> Self {
        self.config.spec_mut().output_schema = Some(schema);
        self
    }

    /// Set the structured-output mode.
    pub fn output_mode(mut self, mode: OutputMode) -> Self {
        self.config.spec_mut().output_mode = mode;
        self
    }

    /// Register another model the run can select by label
    /// (`HookAction::select(label)`, `using_model(label)`).
    pub fn model_route(
        self,
        label: impl Into<ModelRef>,
        model: impl Into<rig_core::DynModel<rig_core::operation::Completion>>,
    ) -> Self {
        let label = label.into();
        let adapter = ModelAdapter::new(label.clone(), model);
        self.model_route_handler(label, adapter)
    }

    /// Register a completion-family handler under the route key for `label`.
    /// Includes that route in the program's required effect row.
    pub fn model_route_handler(
        mut self,
        label: impl Into<ModelRef>,
        handler: impl rig_core::serve::Serve + 'static,
    ) -> Self {
        self.stage
            .pending
            .push((Binding::Route(label.into()), ErasedHandler::new(handler)));
        self
    }

    /// Name the agent's keys: `<owner>/model:<label>`,
    /// `<owner>/retrieve:context#<n>`, and its own tools' `<owner>/tool:…`.
    /// Defaults to the agent's name, or a process-local `agent#<n>` counter.
    /// Use stable, distinct owners for replay and agents sharing a table.
    pub fn owner(mut self, label: impl Into<String>) -> Self {
        self.stage.owner = Some(label.into());
        self
    }

    /// Observe every dispatch with a caller-owned recorder, installed on
    /// the agent's handler table at build ([`Handlers::record_to`]). Over a
    /// host's table that is the host's: it replaces the host's recorder.
    /// Keep a clone of a shared recorder to inspect its observations.
    /// Agents that each own a table must not share one recorder, since each
    /// table numbers its dispatches from 1: build them over one table.
    pub fn record_to(mut self, recorder: impl Recorder + Send + Sync) -> Self {
        self.stage.recorder = Some(Arc::new(recorder));
        self
    }

    /// Build the agent.
    pub fn build(self) -> Agent {
        let Self { mut config, stage } = self;
        // Named agents need stable keys across processes for replay.
        config.owner = Arc::from(
            stage
                .owner
                .or_else(|| config.name.clone())
                .unwrap_or_else(default_owner),
        );
        for (binding, handler) in stage.pending {
            let key = match binding {
                Binding::Default(label) => {
                    config.model_key = config.model_key_for(label.as_str());
                    config.model_key.raw().clone()
                }
                Binding::Route(label) => {
                    let key = config.model_key_for(label.as_str());
                    config.route_keys.push(key.clone());
                    key.into_raw()
                }
                Binding::Context(slot) => {
                    let key =
                        config.key(&format!("retrieve:context#{}", config.context_keys.len()));
                    config.context_keys.push(key.clone());
                    let _ = slot.set(key.clone());
                    key.into_raw()
                }
            };
            register_generated(config.handlers.register_erased(key, handler));
        }
        if let Some(recorder) = stage.recorder {
            config.handlers.record_with(recorder);
        }
        let tool_server_handle = match stage.shared {
            Some(handle) => {
                handle.extend(stage.tools);
                handle
            }
            // The builder's own registry takes the agent's owner, so a
            // named agent's tool keys are stable too.
            None => stage.tools.owner(config.owner.to_string()).run(),
        };
        tool_server_handle.attach(&config.handlers);
        Agent {
            tool_server_handle,
            config,
        }
    }

    /// An agent over its own handler table, with `model` registered as the
    /// default model (label `default`).
    pub fn new(model: impl Into<rig_core::DynModel<rig_core::operation::Completion>>) -> Self {
        Self::named_model("default", model)
    }

    /// An agent over its own handler table, with `model` registered under
    /// `label`.
    pub fn named_model(
        label: impl Into<ModelRef>,
        model: impl Into<rig_core::DynModel<rig_core::operation::Completion>>,
    ) -> Self {
        let label = label.into();
        let handler = ErasedHandler::new(ModelAdapter::new(label.clone(), model.into()));
        // Register first so an explicit route of the same name still wins.
        let mut builder = Self::start(Handlers::default(), HandlerKey::from(label.as_str()));
        builder
            .stage
            .pending
            .push((Binding::Default(label), handler));
        builder
    }

    /// An agent over a host's handler table, using the model under `model`
    /// verbatim and owner-qualified keys for the handlers it registers. The
    /// host registers the completion model before running the agent.
    pub fn over_handlers(handlers: Handlers, owner: impl Into<String>, model: HandlerKey) -> Self {
        Self::start(handlers, model).owner(owner)
    }

    fn start(handlers: Handlers, model: HandlerKey) -> Self {
        Self {
            config: AgentConfig::new(handlers, Key::new_unchecked(model)),
            stage: Building {
                tools: ToolServer::new(),
                shared: None,
                owner: None,
                pending: Vec::new(),
                recorder: None,
            },
        }
    }

    /// Use a pre-existing shared registry; tools added through the builder
    /// join it at build.
    pub fn tool_server_handle(mut self, handle: ToolServerHandle) -> Self {
        self.stage.shared = Some(handle);
        self
    }

    fn map_tools(mut self, add: impl FnOnce(ToolServer) -> ToolServer) -> Self {
        self.stage.tools = add(std::mem::take(&mut self.stage.tools));
        self
    }

    /// Add a typed tool, dynamic tool or existing registration.
    pub fn tool(self, tool: impl Into<RegisteredTool>) -> Self {
        self.map_tools(|tools| tools.tool(tool))
    }

    /// Add tools in iteration order.
    pub fn tools<T: Into<RegisteredTool>>(self, tools: impl IntoIterator<Item = T>) -> Self {
        self.map_tools(|server| server.tools(tools))
    }

    /// Add retrievable tools chosen per request by `index`.
    pub fn retrieved_tools<I, F>(self, sample: usize, index: I, toolset: ToolSet) -> Self
    where
        I: VectorStoreIndex<Filter = F> + 'static,
        F: DynamicSearchFilter + WasmCompatSend + WasmCompatSync + 'static,
    {
        self.map_tools(|tools| tools.retrieved_tools(sample, index, toolset))
    }
}

#[cfg(test)]
mod tests;
