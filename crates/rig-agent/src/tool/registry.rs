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
        let tool = tool.into();
        let name = tool.name();
        let registration = ToolRegistration {
            tool,
            always_exposed: true,
            generation: None,
        };
        self.insert_registration(name.clone(), registration);
        name
    }

    pub(super) fn insert_registration(&mut self, name: String, mut registration: ToolRegistration) {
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
    pub fn schemas(&self) -> Vec<ToolSchema> {
        self.tools
            .iter()
            .filter_map(|(name, registration)| {
                registration.tool.embedding().map(|embedding| ToolSchema {
                    name: name.clone(),
                    context: embedding.context.clone(),
                    embedding_docs: embedding.embedding_docs.clone(),
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests;
