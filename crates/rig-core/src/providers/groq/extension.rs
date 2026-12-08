//! Groq's typed request options and reply extras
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
use serde_json::Value;

use crate::completion::provider_options::reply_field;
use crate::completion::{Opt, OptionSchema, ProviderExtension, ReplyExtras, SHARED, Supports};
use crate::message::Api;

/// Groq's extension marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GroqExt;

impl ProviderExtension for GroqExt {
    const PROVIDER: &'static str = super::PROVIDER_NAME;
    type Extras = GroqExtras;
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
pub const REASONING_FORMAT: Opt<GroqShared, ReasoningFormat> =
    Opt::new(GroqShared(()), &["reasoning_format"]);
/// `include_reasoning`: whether the reply carries the reasoning. Groq
/// refuses it beside [`REASONING_FORMAT`], so the Chat wire refuses it
/// there, and under `OnUnsupported::Ignore` sends the format alone.
pub const INCLUDE_REASONING: Opt<GroqShared, bool> =
    Opt::new(GroqShared(()), &["include_reasoning"]);
/// `search_settings`: which sites the built-in web search may read.
pub const SEARCH_SETTINGS: Opt<GroqShared, SearchSettings> =
    Opt::new(GroqShared(()), &["search_settings"]);
/// `citation_options`: whether the reply cites its documents.
pub const CITATION_OPTIONS: Opt<GroqShared, CitationOptions> =
    Opt::new(GroqShared(()), &["citation_options"]);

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

/// Groq's reply fields. Each is `None` when the reply lacks it.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GroqExtras {
    /// Groq's own envelope, such as the request id.
    pub x_groq: Option<Value>,
    /// Seconds the request queued.
    pub queue_time: Option<f64>,
    /// Seconds spent on the prompt.
    pub prompt_time: Option<f64>,
    /// Seconds spent on the completion.
    pub completion_time: Option<f64>,
    /// Seconds in all.
    pub total_time: Option<f64>,
    /// Usage per model, for compound systems.
    pub usage_breakdown: Option<Value>,
    /// The service tier that served the request.
    pub service_tier: Option<String>,
    /// The built-in tools the model ran.
    pub executed_tools: Option<Vec<Value>>,
    /// The backend configuration's fingerprint.
    pub system_fingerprint: Option<String>,
}

impl ReplyExtras for GroqExtras {
    fn from_reply(_api: &Api, raw: &Value) -> Result<Self, serde_json::Error> {
        Ok(Self {
            x_groq: reply_field(raw, "/x_groq")?,
            queue_time: reply_field(raw, "/usage/queue_time")?,
            prompt_time: reply_field(raw, "/usage/prompt_time")?,
            completion_time: reply_field(raw, "/usage/completion_time")?,
            total_time: reply_field(raw, "/usage/total_time")?,
            usage_breakdown: reply_field(raw, "/usage_breakdown")?,
            service_tier: reply_field(raw, "/service_tier")?,
            executed_tools: reply_field(raw, "/choices/0/message/executed_tools")?,
            system_fingerprint: reply_field(raw, "/system_fingerprint")?,
        })
    }
}

#[cfg(test)]
mod tests;
