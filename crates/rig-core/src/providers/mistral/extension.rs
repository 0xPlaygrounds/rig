//! Mistral's typed request options and reply extras
//! (<https://docs.mistral.ai/api/endpoint/chat>).
//!
//! ```
//! use rig_core::completion::CompletionRequest;
//! use rig_core::providers::mistral::extension::{self as mistral, PromptMode};
//!
//! let request = CompletionRequest::new("hi")
//!     .opt(mistral::PROMPT_MODE, PromptMode::Reasoning)
//!     .opt(mistral::SAFE_PROMPT, true);
//! # let _ = request;
//! ```

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::completion::provider_options::reply_field;
use crate::completion::{Opt, OptionSchema, ProviderExtension, ReplyExtras, SHARED, Supports};
use crate::message::Api;
use crate::providers::openai::extension::Prediction;

/// Mistral's extension marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MistralExt;

impl ProviderExtension for MistralExt {
    const PROVIDER: &'static str = super::PROVIDER_NAME;
    type Extras = MistralExtras;
}

/// The keys Mistral takes, on every route.
#[derive(Clone, Copy, Debug)]
pub struct MistralShared(());

impl Supports<MistralShared> for MistralExt {
    const SECTION: &'static str = SHARED;
}

impl OptionSchema for MistralShared {
    type Provider = MistralExt;
}

/// `prompt_mode`: the system prompt Mistral adds for a reasoning model.
pub const PROMPT_MODE: Opt<MistralShared, PromptMode> =
    Opt::new(MistralShared(()), &["prompt_mode"]);
/// `safe_prompt`: whether Mistral prepends its safety prompt.
pub const SAFE_PROMPT: Opt<MistralShared, bool> = Opt::new(MistralShared(()), &["safe_prompt"]);
/// `prompt_cache_key`: the prompt-cache routing key.
pub const PROMPT_CACHE_KEY: Opt<MistralShared, String> =
    Opt::new(MistralShared(()), &["prompt_cache_key"]);
/// `frequency_penalty`: penalizes tokens by how often they already appear.
pub const FREQUENCY_PENALTY: Opt<MistralShared, f64> =
    Opt::new(MistralShared(()), &["frequency_penalty"]);
/// `presence_penalty`: penalizes tokens that already appear.
pub const PRESENCE_PENALTY: Opt<MistralShared, f64> =
    Opt::new(MistralShared(()), &["presence_penalty"]);
/// `prediction`: predicted output.
pub const PREDICTION: Opt<MistralShared, Prediction> = Opt::new(MistralShared(()), &["prediction"]);

/// The system prompt Mistral adds.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum PromptMode {
    /// The reasoning system prompt.
    Reasoning,
}

/// Mistral's reply fields. Each is `None` when the reply lacks it.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MistralExtras {
    /// The service tier that served the request.
    pub service_tier: Option<String>,
    /// Seconds of audio in the prompt.
    pub prompt_audio_seconds: Option<u64>,
    /// Prompt tokens read from the cache, as older replies report them.
    pub num_cached_tokens: Option<u64>,
    /// Prompt token details.
    pub prompt_tokens_details: Option<MistralPromptTokens>,
}

/// Where a Mistral reply's prompt tokens went.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
pub struct MistralPromptTokens {
    /// Tokens read from the cache.
    pub cached_tokens: Option<u64>,
    /// Audio tokens.
    pub audio_tokens: Option<u64>,
}

impl ReplyExtras for MistralExtras {
    fn from_reply(_api: &Api, raw: &Value) -> Result<Self, serde_json::Error> {
        Ok(Self {
            service_tier: reply_field(raw, "/usage/service_tier")?,
            prompt_audio_seconds: reply_field(raw, "/usage/prompt_audio_seconds")?,
            num_cached_tokens: reply_field(raw, "/usage/num_cached_tokens")?,
            prompt_tokens_details: reply_field(raw, "/usage/prompt_tokens_details")?,
        })
    }
}

#[cfg(test)]
mod tests;
