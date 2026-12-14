//! Venice's typed request options and reply keys. Turning reasoning off
//! is [`Reasoning::Off`](crate::completion::Reasoning::Off), not a Venice
//! parameter.
//!
//! ```
//! use rig_core::completion::CompletionRequest;
//! use rig_core::providers::venice::extension::{self as venice, WebSearchMode};
//!
//! let request = CompletionRequest::new("Summarize today's Rust news.")
//!     .opt(venice::ENABLE_WEB_SEARCH, WebSearchMode::On)
//!     .opt(venice::ENABLE_WEB_CITATIONS, true);
//! # let _ = request;
//! ```

use serde::{Deserialize, Serialize};

use crate::completion::{OptionKey, OptionSchema, ProviderExtension, SHARED, Schema, Supports};

/// Venice's extension marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VeniceExt;

impl ProviderExtension for VeniceExt {
    const PROVIDER: &'static str = super::PROVIDER_NAME;
}

/// The keys Venice takes, on every route. Each `venice_parameters` entry
/// is its own key; an unset one keeps Venice's default
/// (`include_venice_system_prompt` defaults to `true`).
#[derive(Clone, Copy, Debug)]
pub struct VeniceShared(());

impl Supports<VeniceShared> for VeniceExt {
    const SECTION: &'static str = SHARED;
}

impl OptionSchema for VeniceShared {
    type Provider = VeniceExt;
}

/// `prompt_cache_key`: the prompt-cache routing key.
pub const PROMPT_CACHE_KEY: OptionKey<Schema<VeniceShared>, String> =
    OptionKey::new(VeniceShared(()), &["prompt_cache_key"]);
/// `venice_parameters.character_slug`: a public character to converse
/// with, by slug.
pub const CHARACTER_SLUG: OptionKey<Schema<VeniceShared>, String> =
    OptionKey::new(VeniceShared(()), &["venice_parameters", "character_slug"]);
/// `venice_parameters.strip_thinking_response`: strip `<think>` blocks
/// from the reply.
pub const STRIP_THINKING_RESPONSE: OptionKey<Schema<VeniceShared>, bool> = OptionKey::new(
    VeniceShared(()),
    &["venice_parameters", "strip_thinking_response"],
);
/// `venice_parameters.enable_web_search`: the web-search mode.
pub const ENABLE_WEB_SEARCH: OptionKey<Schema<VeniceShared>, WebSearchMode> = OptionKey::new(
    VeniceShared(()),
    &["venice_parameters", "enable_web_search"],
);
/// `venice_parameters.enable_web_scraping`: scrape URLs found in the
/// prompt.
pub const ENABLE_WEB_SCRAPING: OptionKey<Schema<VeniceShared>, bool> = OptionKey::new(
    VeniceShared(()),
    &["venice_parameters", "enable_web_scraping"],
);
/// `venice_parameters.enable_x_search`: use xAI's own search on Grok
/// models.
pub const ENABLE_X_SEARCH: OptionKey<Schema<VeniceShared>, bool> =
    OptionKey::new(VeniceShared(()), &["venice_parameters", "enable_x_search"]);
/// `venice_parameters.enable_web_citations`: cite sources as `[REF]`
/// markers.
pub const ENABLE_WEB_CITATIONS: OptionKey<Schema<VeniceShared>, bool> = OptionKey::new(
    VeniceShared(()),
    &["venice_parameters", "enable_web_citations"],
);
/// `venice_parameters.include_search_results_in_stream`: stream the search
/// results too.
pub const INCLUDE_SEARCH_RESULTS_IN_STREAM: OptionKey<Schema<VeniceShared>, bool> = OptionKey::new(
    VeniceShared(()),
    &["venice_parameters", "include_search_results_in_stream"],
);
/// `venice_parameters.return_search_results_as_documents`: return the
/// search results as tool-call documents.
pub const RETURN_SEARCH_RESULTS_AS_DOCUMENTS: OptionKey<Schema<VeniceShared>, bool> =
    OptionKey::new(
        VeniceShared(()),
        &["venice_parameters", "return_search_results_as_documents"],
    );
/// `venice_parameters.include_venice_system_prompt`: include Venice's
/// default system prompt.
pub const INCLUDE_VENICE_SYSTEM_PROMPT: OptionKey<Schema<VeniceShared>, bool> = OptionKey::new(
    VeniceShared(()),
    &["venice_parameters", "include_venice_system_prompt"],
);

/// How Venice's web search behaves for a request.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WebSearchMode {
    /// Never search.
    Off,
    /// Always search.
    On,
    /// Let the model decide.
    Auto,
}

/// The `venice_parameters` block a reply echoes: the values Venice applied
/// and its reply-only fields.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
pub struct VeniceParametersEcho {
    /// The character conversed with.
    pub character_slug: Option<String>,
    /// Whether `<think>` blocks were stripped.
    pub strip_thinking_response: Option<bool>,
    /// Whether reasoning was off.
    pub disable_thinking: Option<bool>,
    /// The web-search mode.
    pub enable_web_search: Option<WebSearchMode>,
    /// Whether prompt URLs were scraped.
    pub enable_web_scraping: Option<bool>,
    /// Whether xAI's search was used.
    pub enable_x_search: Option<bool>,
    /// Whether sources were cited.
    pub enable_web_citations: Option<bool>,
    /// Whether search results were streamed.
    pub include_search_results_in_stream: Option<bool>,
    /// Whether search results came back as documents.
    pub return_search_results_as_documents: Option<bool>,
    /// Whether Venice's system prompt was included.
    pub include_venice_system_prompt: Option<bool>,
    /// Whether end-to-end encryption applied.
    pub enable_e2ee: Option<bool>,
    /// The sources web search consulted.
    pub web_search_citations: Option<Vec<WebSearchCitation>>,
}

/// A source Venice's web search consulted.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
pub struct WebSearchCitation {
    /// The page title.
    pub title: Option<String>,
    /// The source URL.
    pub url: Option<String>,
    /// The page content Venice extracted.
    pub content: Option<String>,
    /// The publication date, when Venice found one.
    pub date: Option<String>,
}

/// What Venice charged for a request.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
pub struct VeniceCost {
    /// In USD credits.
    pub usd: Option<f64>,
    /// In DIEM.
    pub diem: Option<f64>,
}

/// Venice's reply keys.
pub mod reply {
    use super::{VeniceCost, VeniceParametersEcho, VeniceShared};
    use crate::completion::{ExtraKey, Schema};

    /// `venice_parameters`: the parameters Venice applied, echoed.
    pub const VENICE_PARAMETERS: ExtraKey<Schema<VeniceShared>, VeniceParametersEcho> =
        ExtraKey::new(VeniceShared(()), &["venice_parameters"]);
    /// `cost`: what the request cost.
    pub const COST: ExtraKey<Schema<VeniceShared>, VeniceCost> =
        ExtraKey::new(VeniceShared(()), &["cost"]);
}

#[cfg(test)]
mod tests;
