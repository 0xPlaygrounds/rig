//! Request-scoped tool advertisements and their pinned registrations.
//!
//! ```
//! use rig_agent::tool::ToolCatalog;
//! fn advertised_names(catalog: &ToolCatalog) -> Vec<&str> {
//!     catalog.names().collect()
//! }
//! ```

use std::collections::BTreeSet;
use std::sync::Arc;

use indexmap::IndexMap;

use rig_core::completion::ToolDefinition;

use super::RegisteredTool;

/// The tools one request advertises, with the exact registrations that
/// serve them: a call runs the registration the catalog pinned, even after
/// the registry replaced or removed it.
#[derive(Clone)]
pub struct ToolCatalog {
    tools: IndexMap<Arc<str>, RegisteredTool>,
}

impl ToolCatalog {
    /// A catalog over `tools`, advertised under their own definitions.
    pub(crate) fn from_registered(tools: IndexMap<Arc<str>, RegisteredTool>) -> Self {
        Self { tools }
    }

    /// Collect the pinned definitions in advertisement order, cloning only the `Arc`s.
    /// To borrow them instead, use [`Self::iter`] and [`RegisteredTool::definition`].
    pub fn definitions(&self) -> Vec<Arc<ToolDefinition>> {
        self.tools
            .values()
            .map(RegisteredTool::definition)
            .cloned()
            .collect()
    }

    /// The advertised names.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tools.keys().map(AsRef::as_ref)
    }

    /// Number of tools.
    pub fn len(&self) -> usize {
        self.tools.len()
    }

    /// Whether the catalog is empty.
    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    /// Whether `name` is in the catalog.
    pub fn contains(&self, name: &str) -> bool {
        self.tools.contains_key(name)
    }

    /// The registration behind `name`.
    pub fn get(&self, name: &str) -> Option<&RegisteredTool> {
        self.tools.get(name)
    }

    /// Every registration, in advertisement order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &RegisteredTool)> {
        self.tools.iter().map(|(name, tool)| (name.as_ref(), tool))
    }

    /// Keep only `names`.
    pub(crate) fn retain_names(&mut self, names: &BTreeSet<String>) {
        self.tools.retain(|name, _| names.contains(name.as_ref()));
    }
}

#[cfg(test)]
mod tests;
