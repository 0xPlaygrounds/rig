//! Mutable tool registries that publish their registrations to attached
//! handler tables.
//!
//! A registration under the default `tool:<name>` key is served under a fresh
//! generation key (`<owner>/tool:<name>#<n>`); an explicit key is used
//! verbatim. A replaced generation leaves the tables at once: a request
//! catalog keeps the registration it pinned and runs it directly.
//!
//! ```
//! use rig_agent::tool::server::ToolServer;
//! let registry = ToolServer::new().owner("assistant").run();
//! assert!(registry.snapshot().is_empty());
//! ```

use std::collections::{BTreeMap, HashMap};
use std::sync::{
    Arc, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard,
    atomic::{AtomicU64, Ordering},
};

use super::registry::ToolRegistration;
use crate::handlers::{Handlers, WeakHandlers};
use rig_core::error::{ErrorKind, ErrorReport, ProviderError};
use rig_core::serve::{ErasedHandler, adapters::RetrieveAdapter};
use rig_core::{
    effect::{
        Answered, EffectFamily, EffectKind, Family, HandlerKey, Key, RetrieveQuery,
        RetrievedDocuments, ToolCallRequest,
    },
    vector_store::{VectorSearchRequest, VectorStoreIndex, request::DynamicSearchFilter},
    wasm_compat::{WasmCompatSend, WasmCompatSync},
};

use crate::{
    agent::register_generated,
    completion::ToolDefinition,
    tool::{DynamicTool, RegisteredTool, ToolCatalog, ToolSet},
};

/// The per-process counter behind a registry's default owner label.
static NEXT_REGISTRY: AtomicU64 = AtomicU64::new(0);

/// A retrieval index registered for tool retrieval: its key and how many
/// tools to sample.
struct RetrievalIndex {
    samples: usize,
    key: HandlerKey,
    handler: ErasedHandler,
}

#[derive(Default)]
struct ToolServerState {
    /// The registry's label, the owner segment of every key it mints.
    owner: String,
    retrieval_indexes: Vec<RetrievalIndex>,
    toolset: ToolSet,
    /// The name whose registration was published last under each key: an
    /// explicit key can be reused across names.
    bindings: HashMap<HandlerKey, Arc<str>>,
    /// The tables this registry publishes onto, while they live.
    tables: Vec<WeakHandlers>,
    next_generation: u64,
}

impl ToolServerState {
    fn generation_key(&mut self, name: &str) -> Key<ToolCallRequest> {
        let n = self.next_generation;
        self.next_generation += 1;
        Key::new_unchecked(HandlerKey::from(format!("{}/tool:{name}#{n}", self.owner)))
    }

    /// Visit attached tables without keeping dropped tables alive.
    fn for_each_table(&mut self, mut visit: impl FnMut(Handlers)) {
        self.tables.retain(|table| {
            let Some(table) = table.upgrade() else {
                return false;
            };
            visit(table);
            true
        });
    }

    fn publish(&mut self, key: &HandlerKey, handler: &ErasedHandler) {
        self.for_each_table(|table| {
            register_generated(table.register_erased(key.clone(), handler.clone()));
        });
    }

    fn published(&self, name: &str, key: &HandlerKey) -> bool {
        self.bindings.get(key).map(AsRef::as_ref) == Some(name)
    }

    /// Take the key of `name`'s registration off the tables, unless a later
    /// registration was published under it.
    fn unpublish(&mut self, name: &str, replacement: Option<&HandlerKey>) {
        if let Some(tool) = self.toolset.get(name)
            && Some(tool.key().raw()) != replacement
            && self.published(name, tool.key().raw())
            && let Some((key, _)) = self.bindings.remove_entry(tool.key().raw())
        {
            self.for_each_table(|table| {
                table.deregister(&key);
            });
        }
    }

    /// Insert a registration under a fresh generation, publishing it.
    fn register(&mut self, name: Arc<str>, mut entry: ToolRegistration) {
        if entry.tool.key().as_str().strip_prefix("tool:") == Some(name.as_ref()) {
            entry.tool = entry.tool.with_key(self.generation_key(&name));
        }
        // An explicit key that is the live key replaces the handler in place.
        let key = entry.tool.key().raw();
        self.unpublish(&name, Some(key));
        self.publish(key, entry.tool.handler());
        self.bindings.insert(key.clone(), name.clone());
        self.toolset.insert_registration(name, entry);
    }

    fn register_managed(
        &mut self,
        name: Arc<str>,
        tool: DynamicTool,
    ) -> (String, ManagedToolToken) {
        let token = ManagedToolToken::new();
        let entry = ToolRegistration::exposed(tool.into(), Some(token.clone()));
        self.register(name.clone(), entry);
        (name.to_string(), token)
    }

    fn remove(&mut self, name: &str) {
        self.unpublish(name, None);
        self.toolset.remove_tool(name);
    }

    fn retire_disconnected_tools(&mut self) {
        let disconnected = self
            .toolset
            .tools
            .iter()
            .filter(|(_, entry)| !entry.tool.is_live())
            .map(|(name, _)| name.clone())
            .collect::<Vec<_>>();

        for name in disconnected {
            self.remove(&name);
            tracing::debug!(tool_name = %name, "retired disconnected tool registration");
        }
    }

    fn attach(&mut self, table: &Handlers) {
        for (name, tool) in self.toolset.iter() {
            if self.published(name, tool.key().raw()) {
                register_generated(
                    table.register_erased(tool.key().raw().clone(), tool.handler().clone()),
                );
            }
        }
        for index in &self.retrieval_indexes {
            register_generated(table.register_erased(index.key.clone(), index.handler.clone()));
        }
        self.tables.push(table.downgrade());
    }
}

pub use rig_core::tool::{ManagedToolSink, ManagedToolToken};

/// A tool registry under construction; [`ToolServer::run`] turns it into
/// the shareable [`ToolServerHandle`].
#[derive(Default)]
pub struct ToolServer {
    pub(crate) owner: Option<String>,
    /// Retrieval indexes by sample count, keyed once the registry knows its
    /// owner label.
    retrieval_indexes: Vec<(usize, ErasedHandler)>,
    toolset: ToolSet,
}

impl ToolServer {
    /// An empty tool server.
    pub fn new() -> Self {
        Self::default()
    }

    /// Name the registry: the owner segment of every key it mints
    /// (`<owner>/tool:<name>#<n>`, `<owner>/retrieve:tools#<n>`). The
    /// default is `tools#<m>` from a per-process counter, distinct per
    /// registry; name it when a host shares one table between registries and
    /// wants to read the keys.
    pub fn owner(mut self, label: impl Into<String>) -> Self {
        self.owner = Some(label.into());
        self
    }

    /// Add a typed tool, dynamic tool or existing registration.
    pub fn tool(mut self, tool: impl Into<RegisteredTool>) -> Self {
        self.toolset.insert(tool.into());
        self
    }

    /// Add tools in iteration order.
    pub fn tools<T: Into<RegisteredTool>>(self, tools: impl IntoIterator<Item = T>) -> Self {
        tools.into_iter().fold(self, Self::tool)
    }

    /// Add retrievable tools: `sample` of them are advertised per request,
    /// chosen by `index`.
    pub fn retrieved_tools<I, F>(self, sample: usize, index: I, toolset: ToolSet) -> Self
    where
        I: VectorStoreIndex<Filter = F> + 'static,
        F: DynamicSearchFilter + WasmCompatSend + WasmCompatSync + 'static,
    {
        self.retrieved_tools_handler(sample, RetrieveAdapter::new(index), toolset)
    }

    /// Add tools selected per request by a retrieval-family handler answering
    /// `TopNIds`, registered under a generated retrieval index key.
    pub fn retrieved_tools_handler(
        mut self,
        sample: usize,
        handler: impl rig_core::serve::Serve + 'static,
        toolset: ToolSet,
    ) -> Self {
        self.retrieval_indexes
            .push((sample, ErasedHandler::new(handler)));
        self.toolset.add_retrievable_tools(toolset);
        self
    }

    /// Start the registry.
    pub fn run(mut self) -> ToolServerHandle {
        let owner = self
            .owner
            .take()
            .unwrap_or_else(|| format!("tools#{}", NEXT_REGISTRY.fetch_add(1, Ordering::Relaxed)));
        let handle = ToolServerHandle(Arc::new(RwLock::new(ToolServerState {
            owner,
            ..Default::default()
        })));
        handle.extend(self);
        handle
    }
}

/// The shareable, runtime-mutable tool registry.
#[derive(Clone)]
pub struct ToolServerHandle(Arc<RwLock<ToolServerState>>);

impl ToolServerHandle {
    fn state(&self) -> RwLockReadGuard<'_, ToolServerState> {
        self.0.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn state_mut(&self) -> RwLockWriteGuard<'_, ToolServerState> {
        self.0.write().unwrap_or_else(PoisonError::into_inner)
    }

    /// Publish every registration onto `table`, now and as they change.
    pub fn attach(&self, table: &Handlers) {
        self.state_mut().attach(table);
    }

    /// The registry's label: the owner segment of the keys it mints.
    pub fn owner(&self) -> String {
        self.state().owner.clone()
    }

    /// Add a typed tool, dynamic tool or existing registration.
    pub fn add_tool(&self, tool: impl Into<RegisteredTool>) {
        let tool = tool.into();
        let name = tool.definition().name.as_str().into();
        self.state_mut()
            .register(name, ToolRegistration::exposed(tool, None));
    }

    /// Add `server`'s tools and retrieval indexes, keyed under this
    /// registry's owner (`server`'s own owner label is not used).
    pub(crate) fn extend(&self, server: ToolServer) {
        {
            let mut state = self.state_mut();
            for (samples, handler) in server.retrieval_indexes {
                let n = state.retrieval_indexes.len();
                let key = HandlerKey::from(format!("{}/retrieve:tools#{n}", state.owner));
                state.publish(&key, &handler);
                state.retrieval_indexes.push(RetrievalIndex {
                    samples,
                    key,
                    handler,
                });
            }
        }
        self.add_tools(server.toolset);
    }

    /// Merge a tool set's registrations.
    pub fn add_tools(&self, toolset: ToolSet) {
        let mut state = self.state_mut();
        for (name, mut entry) in toolset.tools {
            // A fork carries implementations and exposure, not refresh authority.
            entry.generation = None;
            state.register(name, entry);
        }
    }

    /// Remove the tool named `tool_name`.
    pub fn remove_tool(&self, tool_name: &str) {
        self.state_mut().remove(tool_name);
    }

    /// Run `f` over the registry, retiring disconnected tools first: under
    /// the read lock while every tool is live, the write lock otherwise.
    fn with_registry<R>(&self, f: impl FnOnce(&ToolServerState) -> R) -> R {
        {
            let state = self.state();
            if state.toolset.iter().all(|(_, tool)| tool.is_live()) {
                return f(&state);
            }
        }
        let mut state = self.state_mut();
        state.retire_disconnected_tools();
        f(&state)
    }

    /// The always-exposed registrations, pinned.
    pub fn snapshot(&self) -> ToolCatalog {
        self.snapshot_with_dynamic(&[])
    }

    /// A fork of the registry's tool set.
    pub fn toolset(&self) -> ToolSet {
        self.with_registry(|state| state.toolset.clone())
    }

    /// Include retrieval-only tools as well as the always-exposed ones.
    pub(crate) fn add_required_keys(&self, row: &mut BTreeMap<HandlerKey, EffectFamily>) {
        self.with_registry(|state| {
            for (_, tool) in state.toolset.iter() {
                row.insert(tool.key().raw().clone(), EffectFamily::Tool);
            }
            for index in &state.retrieval_indexes {
                row.insert(index.key.clone(), EffectFamily::Retrieve);
            }
        });
    }

    /// Retrieve advertised definitions for `prompt`, returning retrieval failures
    /// or incompatible result shapes as [`ProviderError::Request`]. The retrieval
    /// queries run inline on the registry's own handlers: this is a registry
    /// read, while the engine dispatches the same queries through its handlers.
    pub async fn tool_defs(
        &self,
        prompt: Option<String>,
    ) -> Result<Vec<Arc<ToolDefinition>>, ProviderError> {
        let searches = self
            .retrieval_queries(prompt, |index| index.handler.clone())
            .into_iter()
            .map(|(handler, kind)| async move {
                rig_core::serve::serve_inline(&handler, kind)
                    .await
                    .and_then(retrieved_ids)
                    .map_err(|report| {
                        rig_core::vector_store::VectorStoreError::DatastoreError(Box::new(report))
                    })
            });
        let ids = futures::future::try_join_all(searches)
            .await
            .map_err(ProviderError::request)?;
        let ids = ids.iter().flatten().map(|(_, id)| id);
        let definitions = self.with_registry(|state| {
            state
                .toolset
                .advertised(ids, |tool| tool.definition().clone())
        });
        Ok(definitions.into_values().collect())
    }

    /// Return registered retrieval index keys in registration order.
    pub fn retrieval_keys(&self) -> Vec<HandlerKey> {
        self.state()
            .retrieval_indexes
            .iter()
            .map(|index| index.key.clone())
            .collect()
    }

    /// Build one `TopNIds` effect per retrieval index for the supplied prompt.
    /// Returns no effects without a prompt; pass returned IDs to
    /// [`Self::snapshot_with_dynamic`] after dispatch.
    pub fn retrieval_effects(&self, prompt: Option<String>) -> Vec<(HandlerKey, EffectKind)> {
        self.retrieval_queries(prompt, |index| index.key.clone())
    }

    /// One `TopNIds` retrieval per index for `prompt`, none without one.
    fn retrieval_queries<T>(
        &self,
        prompt: Option<String>,
        target: impl Fn(&RetrievalIndex) -> T,
    ) -> Vec<(T, EffectKind)> {
        let Some(text) = prompt else {
            return Vec::new();
        };
        let indexes = &self.state().retrieval_indexes;
        indexes
            .iter()
            .zip(std::iter::repeat_n(text, indexes.len()))
            .map(|(index, text)| {
                let query = RetrieveQuery::TopNIds {
                    req: VectorSearchRequest::new(text, index.samples as u64),
                };
                (target(index), EffectKind::Retrieve { query })
            })
            .collect()
    }

    /// Pin retrieved tools in ID order, then always-exposed tools in registration
    /// order. Deduplicates names and skips missing registrations.
    pub fn snapshot_with_dynamic(&self, dynamic_tool_ids: &[String]) -> ToolCatalog {
        self.with_registry(|state| {
            ToolCatalog::from_registered(state.toolset.advertised(dynamic_tool_ids, Clone::clone))
        })
    }
}

/// The tool ids a `TopNIds` retrieval answered, or the report for any other
/// answer.
pub(crate) fn retrieved_ids(outcome: Answered) -> Result<Vec<(f64, String)>, ErrorReport> {
    match RetrieveQuery::unwrap(outcome)? {
        RetrievedDocuments::Ids(ids) => Ok(ids),
        RetrievedDocuments::Scored(_) => Err(ErrorReport::new(
            ErrorKind::Internal,
            "expected retrieved ids, the handler answered scored documents",
        )),
    }
}

#[cfg(not(target_family = "wasm"))]
const _: () = {
    const fn assert_send_sync_static<T: Send + Sync + 'static>() {}
    assert_send_sync_static::<ToolSet>();
    assert_send_sync_static::<ToolCatalog>();
    assert_send_sync_static::<ToolServerHandle>();
};

fn live_tools(tools: Vec<DynamicTool>) -> impl Iterator<Item = (Arc<str>, DynamicTool)> {
    tools.into_iter().filter_map(|tool| {
        if !tool.is_live() {
            tracing::debug!(tool_name = %tool.name(), "ignored registration from disconnected MCP owner");
            return None;
        }
        Some((Arc::from(tool.name().as_str()), tool))
    })
}

impl ManagedToolSink for ToolServerHandle {
    fn add_managed_tools(&self, tools: Vec<DynamicTool>) -> HashMap<String, ManagedToolToken> {
        let mut state = self.state_mut();
        let mut managed = HashMap::with_capacity(tools.len());

        managed.extend(live_tools(tools).map(|(name, tool)| state.register_managed(name, tool)));
        managed
    }

    fn reconcile_managed_tools(
        &self,
        mut expected: HashMap<String, ManagedToolToken>,
        tools: Vec<DynamicTool>,
    ) -> HashMap<String, ManagedToolToken> {
        let mut state = self.state_mut();
        let mut refreshed = HashMap::with_capacity(tools.len());
        let mut seen = std::collections::HashSet::with_capacity(tools.len());

        state.retire_disconnected_tools();

        for (name, tool) in live_tools(tools) {
            if !seen.insert(name.clone()) {
                tracing::warn!(tool_name = %name, "ignoring duplicate MCP tool definition");
                continue;
            }
            let previous = expected.remove(name.as_ref());
            let current = state.toolset.tools.get_full(name.as_ref());
            if let Some((_, _, entry)) = current
                && !entry.owned_by(previous)
            {
                tracing::debug!(tool_name = %name, "MCP refresh left a newer same-name registration intact");
                continue;
            }
            // Replacement preserves the old index. Refreshed tools follow the source's order.
            let index = current.map(|(index, _, _)| index);
            let (name, token) = state.register_managed(name, tool);
            if let Some(index) = index {
                let entries = &mut state.toolset.tools;
                entries.move_index(index, entries.len() - 1);
            }
            refreshed.insert(name, token);
        }

        for (name, token) in expected {
            if let Some(entry) = state.toolset.tools.get(name.as_str())
                && entry.owned_by(Some(token))
            {
                state.remove(&name);
            }
        }

        refreshed
    }
}

#[cfg(test)]
mod tests;
