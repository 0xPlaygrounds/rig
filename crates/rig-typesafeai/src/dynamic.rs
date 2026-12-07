//! Explicit runtime-defined evaluation queries.
use crate::{Query, types::Question};
use rig_core::error::ProviderError;
use std::collections::BTreeMap;

/// Runtime-defined questions with runtime-keyed answers. Choose this explicitly
/// when the application cannot know the question set at compile time.
#[derive(Debug, Clone, serde::Serialize)]
#[serde(transparent)]
pub struct DynamicQuery {
    definitions: BTreeMap<String, Question>,
}
impl DynamicQuery {
    /// Validate runtime question definitions before accepting them.
    pub fn new(definitions: BTreeMap<String, Question>) -> Result<Self, ProviderError> {
        if definitions.is_empty() {
            return Err(ProviderError::request("at least one question is required"));
        }
        for (id, question) in &definitions {
            crate::questions::validate_definition(id, question)?;
        }
        Ok(Self { definitions })
    }
}
impl Query for DynamicQuery {
    type Output = BTreeMap<String, crate::types::Answer>;
    type Response = BTreeMap<String, crate::types::Answer>;
    fn decode(&self, response: Self::Response) -> Result<Self::Output, ProviderError> {
        if !self.definitions.keys().eq(response.keys()) {
            return Err(ProviderError::Response(
                "response question IDs differ from request".into(),
            ));
        }
        // Equal ordered key sets pair each question with its answer.
        self.definitions
            .values()
            .zip(response.values())
            .try_for_each(|(question, answer)| crate::questions::validate(question, answer))?;
        Ok(response)
    }
}
