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

use crate::completion::{OptionKey, OptionSchema, ProviderExtension, SHARED, Schema, Supports};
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
pub const PROMPT_MODE: OptionKey<Schema<MistralShared>, PromptMode> =
    OptionKey::new(MistralShared(()), &["prompt_mode"]);
/// `safe_prompt`: whether Mistral prepends its safety prompt.
pub const SAFE_PROMPT: OptionKey<Schema<MistralShared>, bool> =
    OptionKey::new(MistralShared(()), &["safe_prompt"]);
/// `prompt_cache_key`: the prompt-cache routing key.
pub const PROMPT_CACHE_KEY: OptionKey<Schema<MistralShared>, String> =
    OptionKey::new(MistralShared(()), &["prompt_cache_key"]);
/// `frequency_penalty`: penalizes tokens by how often they already appear.
pub const FREQUENCY_PENALTY: OptionKey<Schema<MistralShared>, f64> =
    OptionKey::new(MistralShared(()), &["frequency_penalty"]);
/// `presence_penalty`: penalizes tokens that already appear.
pub const PRESENCE_PENALTY: OptionKey<Schema<MistralShared>, f64> =
    OptionKey::new(MistralShared(()), &["presence_penalty"]);
/// `prediction`: predicted output.
pub const PREDICTION: OptionKey<Schema<MistralShared>, Prediction> =
    OptionKey::new(MistralShared(()), &["prediction"]);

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
    use crate::completion::{ExtraKey, Schema};

    /// `usage.service_tier`: the service tier that served the request.
    pub const SERVICE_TIER: ExtraKey<Schema<MistralShared>, String> =
        ExtraKey::new(MistralShared(()), &["usage", "service_tier"]);
    /// `usage.prompt_audio_seconds`: seconds of audio in the prompt.
    pub const PROMPT_AUDIO_SECONDS: ExtraKey<Schema<MistralShared>, u64> =
        ExtraKey::new(MistralShared(()), &["usage", "prompt_audio_seconds"]);
    /// `usage.num_cached_tokens`: prompt tokens read from the cache, as
    /// older replies report them.
    pub const NUM_CACHED_TOKENS: ExtraKey<Schema<MistralShared>, u64> =
        ExtraKey::new(MistralShared(()), &["usage", "num_cached_tokens"]);
    /// `usage.prompt_tokens_details`.
    pub const PROMPT_TOKENS_DETAILS: ExtraKey<Schema<MistralShared>, MistralPromptTokens> =
        ExtraKey::new(MistralShared(()), &["usage", "prompt_tokens_details"]);
}

#[cfg(test)]
mod tests;
