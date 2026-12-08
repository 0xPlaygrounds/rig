//! Mistral's typed request options and reply keys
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

use crate::completion::{Opt, OptionSchema, ProviderExtension, SHARED, Supports};
use crate::providers::openai::extension::Prediction;

/// Mistral's extension marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MistralExt;

impl ProviderExtension for MistralExt {
    const PROVIDER: &'static str = super::PROVIDER_NAME;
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

/// Where a Mistral reply's prompt tokens went.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
pub struct MistralPromptTokens {
    /// Tokens read from the cache.
    pub cached_tokens: Option<u64>,
    /// Audio tokens.
    pub audio_tokens: Option<u64>,
}

/// Mistral's reply keys, from `usage`.
pub mod reply {
    use super::{MistralPromptTokens, MistralShared};
    use crate::completion::Extra;

    /// `usage.service_tier`: the service tier that served the request.
    pub const SERVICE_TIER: Extra<MistralShared, String> =
        Extra::new(MistralShared(()), &["usage", "service_tier"]);
    /// `usage.prompt_audio_seconds`: seconds of audio in the prompt.
    pub const PROMPT_AUDIO_SECONDS: Extra<MistralShared, u64> =
        Extra::new(MistralShared(()), &["usage", "prompt_audio_seconds"]);
    /// `usage.num_cached_tokens`: prompt tokens read from the cache, as
    /// older replies report them.
    pub const NUM_CACHED_TOKENS: Extra<MistralShared, u64> =
        Extra::new(MistralShared(()), &["usage", "num_cached_tokens"]);
    /// `usage.prompt_tokens_details`.
    pub const PROMPT_TOKENS_DETAILS: Extra<MistralShared, MistralPromptTokens> =
        Extra::new(MistralShared(()), &["usage", "prompt_tokens_details"]);
}

#[cfg(test)]
mod tests;
