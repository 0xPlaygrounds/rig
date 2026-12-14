//! Perplexity's typed reply keys. Perplexity has no typed request
//! option: its Sonar Chat API was retired on 2026-09-27, so its request
//! fields are left to `additional_params` and its replies are read from
//! recordings.
//!
//! ```
//! use rig_core::completion::CompletionResponse;
//! use rig_core::providers::perplexity::extension::reply;
//!
//! fn sources(response: &CompletionResponse) -> Vec<String> {
//!     response
//!         .extra(reply::CITATIONS)
//!         .ok()
//!         .flatten()
//!         .unwrap_or_default()
//! }
//! # let _ = sources;
//! ```

use serde::Deserialize;

use crate::completion::{OptionSchema, ProviderExtension, SHARED, Supports};

/// Perplexity's extension marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PerplexityExt;

impl ProviderExtension for PerplexityExt {
    const PROVIDER: &'static str = super::PROVIDER_NAME;
}

/// The reply fields Perplexity returns.
#[derive(Clone, Copy, Debug)]
pub struct PerplexityReply(());

impl Supports<PerplexityReply> for PerplexityExt {
    const SECTION: &'static str = SHARED;
}

impl OptionSchema for PerplexityReply {
    type Provider = PerplexityExt;
}

/// Perplexity's reply keys.
pub mod reply {
    use serde_json::Value;

    use super::{PerplexityCost, PerplexityReply, SearchResult};
    use crate::completion::{ExtraKey, Schema};

    /// `citations`: the URLs the answer cites, in citation order.
    pub const CITATIONS: ExtraKey<Schema<PerplexityReply>, Vec<String>> =
        ExtraKey::new(PerplexityReply(()), &["citations"]);
    /// `search_results`: the search results the answer drew on.
    pub const SEARCH_RESULTS: ExtraKey<Schema<PerplexityReply>, Vec<SearchResult>> =
        ExtraKey::new(PerplexityReply(()), &["search_results"]);
    /// `images`: the images the search returned.
    pub const IMAGES: ExtraKey<Schema<PerplexityReply>, Vec<Value>> =
        ExtraKey::new(PerplexityReply(()), &["images"]);
    /// `related_questions`: follow-up questions Perplexity suggests.
    pub const RELATED_QUESTIONS: ExtraKey<Schema<PerplexityReply>, Vec<String>> =
        ExtraKey::new(PerplexityReply(()), &["related_questions"]);
    /// `usage.cost`: what the request cost.
    pub const COST: ExtraKey<Schema<PerplexityReply>, PerplexityCost> =
        ExtraKey::new(PerplexityReply(()), &["usage", "cost"]);
    /// `usage.search_context_size`: how much search context went into the
    /// prompt.
    pub const SEARCH_CONTEXT_SIZE: ExtraKey<Schema<PerplexityReply>, String> =
        ExtraKey::new(PerplexityReply(()), &["usage", "search_context_size"]);
}

/// One search result.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
pub struct SearchResult {
    /// The page title.
    pub title: Option<String>,
    /// The page URL.
    pub url: Option<String>,
    /// The publication date.
    pub date: Option<String>,
    /// When the page last changed.
    pub last_updated: Option<String>,
    /// The excerpt the answer drew on.
    pub snippet: Option<String>,
    /// Where the result came from, such as `web`.
    pub source: Option<String>,
}

/// What a Perplexity request cost, in USD.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
pub struct PerplexityCost {
    /// For the prompt tokens.
    pub input_tokens_cost: Option<f64>,
    /// For the completion tokens.
    pub output_tokens_cost: Option<f64>,
    /// Per request.
    pub request_cost: Option<f64>,
    /// In all.
    pub total_cost: Option<f64>,
}

#[cfg(test)]
mod tests;
