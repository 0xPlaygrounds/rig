//! Ordered tool registrations, request catalogs, and inline dispatch by name.
//!
//! ```
//! use rig_agent::tool::ToolSet;
//! let tools = ToolSet::default();
//! assert!(tools.catalog().is_empty());
//! ```

use std::sync::Arc;

use indexmap::IndexMap;
use rig_core::serve::adapters::ToolAdapter;
use rig_core::serve::{ErasedHandler, Serve};
use rig_core::{
    completion::ToolDefinition,
    effect::{
        EffectKind, Family, FamilyDescriptor, Key, ToolCallRequest, ToolEmbeddingDescriptor,
        tool_key,
    },
    embeddings::{embed::EmbedError, tool::ToolSchema},
    error::{ErrorKind, ErrorReport},
    message::ToolName,
    tool::{
        DynamicTool, Tool, ToolContext, ToolEmbedding, ToolExecutionError, ToolLiveness, ToolResult,
        tool_definition,
    },
};

use super::catalog::ToolCatalog;

/// One registration: the tool's serde description, the key it is (or will
/// be) served under, and the erased handler a table takes. Cloning shares the
/// handler.
#[derive(Clone)]
pub struct RegisteredTool {
    definition: Arc<ToolDefinition>,
    embedding: Option<ToolEmbeddingDescriptor>,
    key: Key<ToolCallRequest>,
    handler: ErasedHandler,
    liveness: ToolLiveness,
}

impl std::fmt::Debug for RegisteredTool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RegisteredTool")
            .field("name", &self.definition.name)
            .field("key", &self.key)
            .field("retrievable", &self.embedding.is_some())
            .finish_non_exhaustive()
    }
}

impl RegisteredTool {
    /// Register a typed tool.
    pub fn from_tool<T>(tool: T) -> Self
    where
        T: Tool + 'static,
    {
        let definition = tool_definition(&tool);
        Self::from_parts(
            definition,
            None,
            ErasedHandler::new(ToolAdapter::new(tool)),
            ToolLiveness::default(),
        )
    }

    /// Register a retrievable tool with embedding context in its descriptor.
    /// Returns an error if the context cannot be serialized.
    pub fn from_retrievable<T>(tool: T) -> Result<Self, serde_json::Error>
    where
        T: ToolEmbedding + 'static,
    {
        let adapter = ToolAdapter::retrievable(tool)?;
        let definition = tool_definition(adapter.tool());
        let embedding = adapter.embedding().cloned();
        Ok(Self::from_parts(
            definition,
            embedding,
            ErasedHandler::new(adapter),
            ToolLiveness::default(),
        ))
    }

    /// Register a runtime-defined tool.
    pub fn from_dynamic(tool: DynamicTool) -> Self {
        let (definition, handler, liveness) = tool.into_parts();
        Self::from_parts(definition, None, handler, liveness)
    }

    /// Register a handler under its descriptor's key.
    /// Returns `HandlerUnavailable` if the descriptor is not tool-family.
    pub fn from_handler(handler: impl Serve + 'static) -> Result<Self, ErrorReport> {
        let descriptor = handler.descriptor();
        let FamilyDescriptor::Tool {
            name,
            description,
            parameters,
            embedding,
        } = descriptor.family
        else {
            return Err(ErrorReport::new(
                ErrorKind::HandlerUnavailable,
                format!(
                    "handler `{}` serves the {} family, not tool_call",
                    descriptor.key,
                    descriptor.family.family()
                ),
            ));
        };
        let name = ToolName::new(name).map_err(|_| {
            ErrorReport::new(
                ErrorKind::HandlerUnavailable,
                format!(
                    "handler `{}` serves a tool with an empty name",
                    descriptor.key
                ),
            )
        })?;
        Ok(Self {
            definition: Arc::new(ToolDefinition {
                name,
                description,
                parameters,
                annotations: Default::default(),
                strict: None,
                provenance: None,
            }),
            embedding,
            key: Key::new_unchecked(descriptor.key),
            handler: ErasedHandler::new(handler),
            liveness: ToolLiveness::default(),
        })
    }

    /// Whether this registration is served under the default `tool:<name>`
    /// key (a registry that pins generations re-keys only those).
    pub(crate) fn has_default_key(&self) -> bool {
        *self.key.raw() == tool_key(&self.definition.name)
    }

    fn from_parts(
        definition: ToolDefinition,
        embedding: Option<ToolEmbeddingDescriptor>,
        handler: ErasedHandler,
        liveness: ToolLiveness,
    ) -> Self {
        let key = Key::new_unchecked(tool_key(&definition.name));
        Self {
            definition: Arc::new(definition),
            embedding,
            key,
            handler,
            liveness,
        }
    }

    /// Serve this registration under `key` instead of the default
    /// `tool:<name>` (a registry that pins generations does this).
    pub fn with_key(mut self, key: Key<ToolCallRequest>) -> Self {
        self.key = key;
        self
    }

    /// The tool's name.
    pub fn name(&self) -> String {
        self.definition.name.to_string()
    }

    /// The key the handler is served under: a tool key, proven at
    /// construction (the descriptor was checked to be tool-family).
    pub fn key(&self) -> &Key<ToolCallRequest> {
        &self.key
    }

    /// The erased handler.
    pub fn handler(&self) -> &ErasedHandler {
        &self.handler
    }

    /// Borrow the shared definition advertised to the model.
    pub fn definition(&self) -> &Arc<ToolDefinition> {
        &self.definition
    }

    /// The embedding context, for retrievable tools.
    pub fn embedding(&self) -> Option<&ToolEmbeddingDescriptor> {
        self.embedding.as_ref()
    }

    /// Whether the tool's owner still serves it (`true` without a probe).
    pub fn is_live(&self) -> bool {
        self.liveness.is_live()
    }

    /// Execute inline on a dispatch snapshot of inbound context. On completion,
    /// replace result metadata with what the tool published, or an empty result
    /// map if nothing was published. Inbound values remain unchanged; dropping
    /// the future mid-call leaves the caller's entire context unchanged.
    /// Handler errors and wrong-family outcomes become failed tool results.
    pub async fn execute(&self, args: String, context: &mut ToolContext) -> ToolResult {
        let name = self.definition.name.to_string();
        // Context travels outside the serializable effect payload.
        let published = rig_core::tool::PublishedContext::new();
        let outcome = rig_core::serve::serve_inline_with(
            &self.handler,
            EffectKind::ToolCall { name, args },
            vec![
                std::sync::Arc::new(context.for_dispatch()),
                published.clone() as std::sync::Arc<dyn std::any::Any + Send + Sync>,
            ],
        )
        .await;
        // What the tool published is this call's result metadata; a handler
        // that published nothing (or never ran) leaves an empty result map.
        context.accept_dispatch_result(published.take().unwrap_or_default());
        outcome
            .and_then(ToolCallRequest::unwrap)
            .unwrap_or_else(|report| ToolResult::failed(report.into()))
    }
}

/// One entry of a [`ToolSet`]: the registration plus whether it is
/// advertised on every request or only when retrieved.
#[derive(Clone)]
pub(crate) struct ToolRegistration {
    pub(crate) tool: RegisteredTool,
    pub(crate) always_exposed: bool,
}

/// Insertion-ordered named tool registrations and their advertisement policy.
/// Direct execution is inline; hosts may install the registrations in a table.
#[derive(Clone, Default)]
pub struct ToolSet {
    pub(crate) tools: IndexMap<String, ToolRegistration>,
}

impl ToolSet {
    /// A set from typed tools.
    pub fn from_tools<T>(tools: Vec<T>) -> Self
    where
        T: Tool + 'static,
    {
        let mut set = Self::default();
        for tool in tools {
            set.add_tool(tool);
        }
        set
    }

    /// Whether a tool named `name` is registered.
    pub fn contains(&self, name: &str) -> bool {
        self.tools.contains_key(name)
    }

    /// Register a typed tool; returns its name.
    pub fn add_tool<T>(&mut self, tool: T) -> String
    where
        T: Tool + 'static,
    {
        self.insert(RegisteredTool::from_tool(tool), true)
    }

    /// Register a runtime-defined tool; returns its name.
    pub fn add_dynamic_tool(&mut self, tool: DynamicTool) -> String {
        self.insert(RegisteredTool::from_dynamic(tool), true)
    }

    /// Register a retrievable tool; returns its name. A context that does
    /// not serialize is the error, and nothing is registered.
    pub fn add_retrieved_tool<T>(&mut self, tool: T) -> Result<String, serde_json::Error>
    where
        T: ToolEmbedding + 'static,
    {
        RegisteredTool::from_retrievable(tool).map(|registered| self.insert(registered, true))
    }

    /// Register an already-built registration; returns its name.
    pub fn add_registered_tool(&mut self, tool: RegisteredTool) -> String {
        self.insert(tool, true)
    }

    /// Register `tool`, advertised on every request or only when retrieved;
    /// a replaced registration that was always exposed stays so.
    pub(crate) fn insert(&mut self, tool: RegisteredTool, always_exposed: bool) -> String {
        let name = tool.name();
        let registration = ToolRegistration {
            tool,
            always_exposed,
        };
        self.insert_registration(name.clone(), registration);
        name
    }

    fn insert_registration(&mut self, name: String, mut registration: ToolRegistration) {
        if let Some(current) = self.tools.get_mut(&name) {
            registration.always_exposed |= current.always_exposed;
            *current = registration;
            tracing::warn!(tool_name = %name, "replacing an existing tool registration");
        } else {
            self.tools.insert(name, registration);
        }
    }

    /// Remove the tool named `name`.
    pub fn remove_tool(&mut self, name: &str) {
        self.tools.shift_remove(name);
    }

    /// Merge `set`'s registrations, keeping their exposure.
    pub fn add_tools(&mut self, set: ToolSet) {
        for (name, registration) in set.tools {
            self.insert_registration(name, registration);
        }
    }

    /// Merge `set`'s registrations as retrieval-only (not always exposed).
    pub fn add_retrievable_tools(&mut self, set: ToolSet) {
        for (name, mut registration) in set.tools {
            registration.always_exposed = false;
            self.insert_registration(name, registration);
        }
    }

    /// The registration named `name`.
    pub fn get(&self, name: &str) -> Option<&RegisteredTool> {
        self.tools.get(name).map(|registration| &registration.tool)
    }

    /// Every registration, in insertion order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &RegisteredTool)> {
        self.tools
            .iter()
            .map(|(name, registration)| (name.as_str(), &registration.tool))
    }

    /// Every name, in insertion order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tools.keys().map(String::as_str)
    }

    /// Number of registrations.
    pub fn len(&self) -> usize {
        self.tools.len()
    }

    /// Whether the set is empty.
    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    /// Names advertised on every request.
    pub fn always_exposed_names(&self) -> impl Iterator<Item = &str> {
        self.tools
            .iter()
            .filter_map(|(name, registration)| registration.always_exposed.then_some(name.as_str()))
    }

    /// Move `name` to the end of the insertion order.
    pub(crate) fn move_to_end(&mut self, name: &str) -> bool {
        self.tools
            .shift_remove_entry(name)
            .is_some_and(|(name, registration)| {
                self.tools.insert(name, registration);
                true
            })
    }

    /// The always-exposed registrations as a catalog.
    pub fn catalog(&self) -> ToolCatalog {
        self.catalog_with_dynamic(&[])
    }

    /// Pin retrieved names first, then always-exposed registrations in insertion order.
    pub(crate) fn catalog_with_dynamic(&self, dynamic_tool_ids: &[String]) -> ToolCatalog {
        let mut tools = IndexMap::new();
        let mut pin = |name: &str, registered: Option<&RegisteredTool>| {
            if tools.contains_key(name) {
                tracing::debug!(
                    tool_name = %name,
                    "dropping duplicate tool definition from the request"
                );
                return;
            }
            if let Some(tool) = registered.or_else(|| self.get(name)) {
                tools.insert(name.to_owned(), tool.clone());
            } else {
                tracing::warn!("Tool implementation not found in toolset: {name}");
            }
        };

        for name in dynamic_tool_ids {
            pin(name, None);
        }
        for (name, registration) in &self.tools {
            if registration.always_exposed {
                pin(name, Some(&registration.tool));
            }
        }
        ToolCatalog::from_registered(tools)
    }

    /// Every definition, in insertion order.
    pub fn tool_definitions(&self) -> Vec<Arc<ToolDefinition>> {
        self.tools
            .values()
            .map(|registration| Arc::clone(registration.tool.definition()))
            .collect()
    }

    /// Run the tool named `name` inline ([`RegisteredTool::execute`]),
    /// publishing its result metadata into `context`; a name nothing is
    /// registered under is a `not_found` failure, with no metadata.
    pub async fn execute(
        &self,
        name: &str,
        args: impl Into<String>,
        context: &mut ToolContext,
    ) -> ToolResult {
        let Some(tool) = self.get(name) else {
            context.clear_dispatch_result();
            return ToolResult::failed(
                ToolExecutionError::not_found(format!("no tool named `{name}` is registered"))
                    .with_model_feedback(format!("tool `{name}` not found")),
            );
        };
        tracing::debug!(target: "rig", tool_name = name, "calling tool");
        tool.execute(args.into(), context).await
    }

    /// The embedding schemas of the retrievable registrations.
    pub fn schemas(&self) -> Result<Vec<ToolSchema>, EmbedError> {
        Ok(self
            .tools
            .iter()
            .filter_map(|(name, registration)| {
                registration.tool.embedding().map(|embedding| ToolSchema {
                    name: name.clone(),
                    context: embedding.context.clone(),
                    embedding_docs: embedding.embedding_docs.clone(),
                })
            })
            .collect())
    }
}

#[cfg(test)]
mod tests;
