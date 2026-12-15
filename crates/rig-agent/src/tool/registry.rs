//! Ordered tool registrations, request catalogs, and inline dispatch by name.
//!
//! ```
//! use rig_agent::tool::ToolSet;
//! let tools = ToolSet::default();
//! assert!(tools.catalog().is_empty());
//! ```

use std::sync::Arc;

use super::catalog::ToolCatalog;
use indexmap::IndexMap;
use rig_core::{
    completion::ToolDefinition,
    embeddings::tool::ToolSchema,
    tool::{RegisteredTool, ToolContext, ToolEmbedding, ToolExecutionError, ToolResult},
};

/// One entry of a [`ToolSet`]: the registration plus whether it is
/// advertised on every request or only when retrieved.
#[derive(Clone)]
pub(crate) struct ToolRegistration {
    pub(crate) tool: RegisteredTool,
    pub(crate) always_exposed: bool,
    /// Only the server that installed this registration may refresh it.
    pub(super) generation: Option<rig_core::tool::ManagedToolToken>,
}

/// Insertion-ordered named tool registrations and their advertisement policy.
/// Direct execution is inline; hosts may install the registrations in a table.
#[derive(Clone, Default)]
pub struct ToolSet {
    pub(crate) tools: IndexMap<String, ToolRegistration>,
}

impl<T: Into<RegisteredTool>> FromIterator<T> for ToolSet {
    fn from_iter<I: IntoIterator<Item = T>>(tools: I) -> Self {
        let mut set = Self::default();
        for tool in tools {
            set.add_tool(tool);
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
        self.register(tool.into(), true, None)
    }

    pub(super) fn register(
        &mut self,
        tool: RegisteredTool,
        always_exposed: bool,
        generation: Option<rig_core::tool::ManagedToolToken>,
    ) -> String {
        let name = tool.name();
        let registration = ToolRegistration {
            tool,
            always_exposed,
            generation,
        };
        self.insert_registration(name.clone(), registration);
        name
    }

    fn insert_registration(&mut self, name: String, mut registration: ToolRegistration) {
        match self.tools.entry(name) {
            indexmap::map::Entry::Occupied(mut entry) => {
                registration.always_exposed |= entry.get().always_exposed;
                entry.insert(registration);
                tracing::warn!(tool_name = %entry.key(), "replacing an existing tool registration");
            }
            indexmap::map::Entry::Vacant(entry) => {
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
    pub(super) fn move_to_end(&mut self, name: &str) {
        if let Some(index) = self.tools.get_index_of(name) {
            self.tools.move_index(index, self.tools.len() - 1);
        }
    }

    /// The always-exposed registrations as a catalog.
    pub fn catalog(&self) -> ToolCatalog {
        self.catalog_with_dynamic(&[])
    }

    /// Pin retrieved names first, then always-exposed registrations in insertion order.
    pub(super) fn catalog_with_dynamic<'a>(
        &'a self,
        dynamic_tool_ids: impl IntoIterator<Item = &'a String>,
    ) -> ToolCatalog {
        let mut tools = IndexMap::new();
        let retrieved = dynamic_tool_ids.into_iter().filter_map(|name| {
            let Some(entry) = self.tools.get(name) else {
                tracing::warn!("Tool implementation not found in toolset: {name}");
                return None;
            };
            Some((name, entry))
        });
        let always = self.tools.iter().filter(|(_, entry)| entry.always_exposed);
        for (name, entry) in retrieved.chain(always) {
            if tools.contains_key(name) {
                tracing::debug!(tool_name = %name, "dropping duplicate tool definition from the request");
            } else {
                tools.insert(name.clone(), entry.tool.clone());
            }
        }
        ToolCatalog::from_registered(tools)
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
