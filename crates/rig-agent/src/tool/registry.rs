//! Ordered tool registrations, request catalogs, and inline dispatch by name.
//!
//! ```
//! use rig_agent::tool::ToolSet;
//! let tools = ToolSet::default();
//! assert!(tools.catalog().is_empty());
//! ```

use std::sync::Arc;

use super::catalog::ToolCatalog;
use indexmap::{IndexMap, map::Entry};
use rig_core::{
    completion::ToolDefinition,
    embeddings::tool::ToolSchema,
    tool::{
        ManagedToolToken, RegisteredTool, ToolContext, ToolEmbedding, ToolExecutionError,
        ToolResult,
    },
};

/// One entry of a [`ToolSet`]: the registration plus whether it is
/// advertised on every request or only when retrieved.
#[derive(Clone)]
pub(super) struct ToolRegistration {
    pub(super) tool: RegisteredTool,
    always_exposed: bool,
    /// Only the server that installed this registration may refresh it.
    pub(super) generation: Option<ManagedToolToken>,
}

impl ToolRegistration {
    pub(super) fn exposed(tool: RegisteredTool, generation: Option<ManagedToolToken>) -> Self {
        Self {
            tool,
            always_exposed: true,
            generation,
        }
    }

    pub(super) fn owned_by(&self, expected: Option<ManagedToolToken>) -> bool {
        expected.is_some() && expected == self.generation
    }
}

/// Insertion-ordered named tool registrations and their advertisement policy.
/// Direct execution is inline; hosts may install the registrations in a table.
#[derive(Clone, Default)]
pub struct ToolSet {
    pub(super) tools: IndexMap<Arc<str>, ToolRegistration>,
}

impl<T: Into<RegisteredTool>> FromIterator<T> for ToolSet {
    fn from_iter<I: IntoIterator<Item = T>>(tools: I) -> Self {
        let mut set = Self::default();
        for tool in tools {
            set.insert(tool.into());
        }
        set
    }
}

impl ToolSet {
    /// Whether a tool named `name` is registered.
    pub fn contains(&self, name: &str) -> bool {
        self.tools.contains_key(name)
    }

    /// Register a retrievable tool; returns its name. A context that does
    /// not serialize is the error, and nothing is registered.
    pub fn add_retrieved_tool<T>(&mut self, tool: T) -> Result<String, serde_json::Error>
    where
        T: ToolEmbedding + 'static,
    {
        RegisteredTool::from_retrievable(tool).map(|registered| self.add_tool(registered))
    }

    /// Register a typed tool, dynamic tool or existing registration; returns its name.
    pub fn add_tool(&mut self, tool: impl Into<RegisteredTool>) -> String {
        self.insert(tool.into()).to_string()
    }

    pub(super) fn insert(&mut self, tool: RegisteredTool) -> Arc<str> {
        let name: Arc<str> = tool.definition().name.as_str().into();
        self.insert_registration(name.clone(), ToolRegistration::exposed(tool, None));
        name
    }

    pub(super) fn insert_registration(
        &mut self,
        name: Arc<str>,
        mut registration: ToolRegistration,
    ) {
        match self.tools.entry(name) {
            Entry::Occupied(mut entry) => {
                registration.always_exposed |= entry.get().always_exposed;
                entry.insert(registration);
                tracing::warn!(tool_name = %entry.key(), "replacing an existing tool registration");
            }
            Entry::Vacant(entry) => {
                entry.insert(registration);
            }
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
            .map(|(name, registration)| (name.as_ref(), &registration.tool))
    }

    /// Every name, in insertion order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tools.keys().map(AsRef::as_ref)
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
            .filter_map(|(name, registration)| registration.always_exposed.then_some(name.as_ref()))
    }

    /// The always-exposed registrations as a catalog.
    pub fn catalog(&self) -> ToolCatalog {
        ToolCatalog::from_registered(self.advertised([], Clone::clone))
    }

    /// Retrieved names first, then always-exposed ones in insertion order.
    /// Only a dispatch snapshot needs to pin handlers alongside the definitions.
    pub(super) fn advertised<'a, T>(
        &self,
        ids: impl IntoIterator<Item = &'a String>,
        pin: impl Fn(&RegisteredTool) -> T,
    ) -> IndexMap<Arc<str>, T> {
        let retrieved = ids.into_iter().filter_map(|name| {
            self.tools.get_key_value(name.as_str()).or_else(|| {
                tracing::warn!("Tool implementation not found in toolset: {name}");
                None
            })
        });
        let always = self.tools.iter().filter(|(_, entry)| entry.always_exposed);
        let mut tools = IndexMap::new();
        for (name, entry) in retrieved.chain(always) {
            if let Entry::Vacant(slot) = tools.entry(name.clone()) {
                slot.insert(pin(&entry.tool));
            } else {
                tracing::debug!(tool_name = %name, "dropping duplicate tool definition from the request");
            }
        }
        tools
    }

    /// Every definition, in insertion order.
    pub fn tool_definitions(&self) -> Vec<Arc<ToolDefinition>> {
        self.iter()
            .map(|(_, tool)| tool.definition().clone())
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
    pub fn schemas(&self) -> Vec<ToolSchema> {
        self.iter()
            .filter_map(|(name, tool)| {
                tool.embedding().map(|embedding| ToolSchema {
                    name: name.to_owned(),
                    context: embedding.context.clone(),
                    embedding_docs: embedding.embedding_docs.clone(),
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests;
