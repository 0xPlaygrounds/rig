//! Groq's typed request options and reply keys
//! (<https://console.groq.com/docs/api-reference>).
//!
//! ```
//! use rig_core::completion::CompletionRequest;
//! use rig_core::providers::groq::extension::{self as groq, ReasoningFormat};
//!
//! let request = CompletionRequest::new("hi").opt(groq::REASONING_FORMAT, ReasoningFormat::Parsed);
//! # let _ = request;
//! ```

use serde::Serialize;

use crate::completion::{OptionKey, OptionSchema, ProviderExtension, SHARED, Schema, Supports};

/// Groq's extension marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GroqExt;

impl ProviderExtension for GroqExt {
    const PROVIDER: &'static str = super::PROVIDER_NAME;
}

/// The keys Groq takes, on every route.
#[derive(Clone, Copy, Debug)]
pub struct GroqShared(());

impl Supports<GroqShared> for GroqExt {
    const SECTION: &'static str = SHARED;
}

impl OptionSchema for GroqShared {
    type Provider = GroqExt;
}

/// `reasoning_format`: how the reply carries the reasoning. Groq refuses
/// it beside [`INCLUDE_REASONING`].
pub const REASONING_FORMAT: OptionKey<Schema<GroqShared>, ReasoningFormat> =
    OptionKey::new(GroqShared(()), &["reasoning_format"]);
/// `include_reasoning`: whether the reply carries the reasoning. Groq
/// refuses it beside [`REASONING_FORMAT`], so the Chat wire refuses it
/// there, and under `OnUnsupported::Ignore` sends the format alone.
pub const INCLUDE_REASONING: OptionKey<Schema<GroqShared>, bool> =
    OptionKey::new(GroqShared(()), &["include_reasoning"]);
/// `search_settings`: which sites the built-in web search may read.
pub const SEARCH_SETTINGS: OptionKey<Schema<GroqShared>, SearchSettings> =
    OptionKey::new(GroqShared(()), &["search_settings"]);
/// `citation_options`: whether the reply cites its documents.
pub const CITATION_OPTIONS: OptionKey<Schema<GroqShared>, CitationOptions> =
    OptionKey::new(GroqShared(()), &["citation_options"]);

/// How a reply carries the reasoning.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningFormat {
    /// Not at all.
    Hidden,
    /// Inline in the content, in `<think>` tags.
    Raw,
    /// In the message's `reasoning` field.
    Parsed,
}

/// Whether a reply cites its documents.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum CitationOptions {
    /// Cite them.
    Enabled,
    /// Do not.
    Disabled,
}

/// Which sites the built-in web search may read.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct SearchSettings {
    /// Domains never searched.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub exclude_domains: Vec<String>,
    /// The only domains searched.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub include_domains: Vec<String>,
    /// The country results are boosted for.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub country: Option<String>,
}

impl SearchSettings {
    /// No restriction.
    pub fn new() -> Self {
        Self::default()
    }

    /// Never search `domains`.
    pub fn exclude_domains(mut self, domains: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.exclude_domains = domains.into_iter().map(Into::into).collect();
        self
    }

    /// Search only `domains`.
    pub fn include_domains(mut self, domains: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.include_domains = domains.into_iter().map(Into::into).collect();
        self
    }

    /// Boost results for `country`.
    pub fn country(mut self, country: impl Into<String>) -> Self {
        self.country = Some(country.into());
        self
    }
}

/// Groq's reply keys.
pub mod reply {
    use serde_json::Value;

    use super::GroqShared;
    use crate::completion::{ExtraKey, Schema};

    /// `x_groq`: Groq's own envelope, such as the request id.
    pub const X_GROQ: ExtraKey<Schema<GroqShared>, Value> =
        ExtraKey::new(GroqShared(()), &["x_groq"]);
    /// `usage.queue_time`: seconds the request queued.
    pub const QUEUE_TIME: ExtraKey<Schema<GroqShared>, f64> =
        ExtraKey::new(GroqShared(()), &["usage", "queue_time"]);
    /// `usage.prompt_time`: seconds spent on the prompt.
    pub const PROMPT_TIME: ExtraKey<Schema<GroqShared>, f64> =
        ExtraKey::new(GroqShared(()), &["usage", "prompt_time"]);
    /// `usage.completion_time`: seconds spent on the completion.
    pub const COMPLETION_TIME: ExtraKey<Schema<GroqShared>, f64> =
        ExtraKey::new(GroqShared(()), &["usage", "completion_time"]);
    /// `usage.total_time`: seconds in all.
    pub const TOTAL_TIME: ExtraKey<Schema<GroqShared>, f64> =
        ExtraKey::new(GroqShared(()), &["usage", "total_time"]);
    /// `usage_breakdown`: usage per model, for compound systems.
    pub const USAGE_BREAKDOWN: ExtraKey<Schema<GroqShared>, Value> =
        ExtraKey::new(GroqShared(()), &["usage_breakdown"]);
    /// `service_tier`: the service tier that served the request.
    pub const SERVICE_TIER: ExtraKey<Schema<GroqShared>, String> =
        ExtraKey::new(GroqShared(()), &["service_tier"]);
    /// The first choice's `message.executed_tools`: the built-in tools the
    /// model ran.
    pub const EXECUTED_TOOLS: ExtraKey<Schema<GroqShared>, Vec<Value>> = ExtraKey::new(
        GroqShared(()),
        &["choices", "0", "message", "executed_tools"],
    );
    /// `system_fingerprint`: the backend configuration's fingerprint.
    pub const SYSTEM_FINGERPRINT: ExtraKey<Schema<GroqShared>, String> =
        ExtraKey::new(GroqShared(()), &["system_fingerprint"]);
}

#[cfg(test)]
mod tests;
