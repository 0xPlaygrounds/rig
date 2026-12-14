//! DeepSeek's typed reply keys. DeepSeek has no typed request option:
//! thinking and its effort are generation options.
//!
//! ```
//! use rig_core::completion::CompletionResponse;
//! use rig_core::providers::deepseek::extension::reply;
//!
//! fn cache_hits(response: &CompletionResponse) -> Option<u64> {
//!     response.extra(reply::PROMPT_CACHE_HIT_TOKENS).ok().flatten()
//! }
//! # let _ = cache_hits;
//! ```

use crate::completion::{OptionSchema, ProviderExtension, SHARED, Supports};

/// DeepSeek's extension marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeepSeekExt;

impl ProviderExtension for DeepSeekExt {
    const PROVIDER: &'static str = super::PROVIDER_NAME;
}

/// The reply fields DeepSeek returns.
#[derive(Clone, Copy, Debug)]
pub struct DeepSeekReply(());

impl Supports<DeepSeekReply> for DeepSeekExt {
    const SECTION: &'static str = SHARED;
}

impl OptionSchema for DeepSeekReply {
    type Provider = DeepSeekExt;
}

/// DeepSeek's reply keys.
pub mod reply {
    use super::DeepSeekReply;
    use crate::completion::{ExtraKey, Schema};

    /// `usage.prompt_cache_hit_tokens`: prompt tokens read from the context
    /// cache.
    pub const PROMPT_CACHE_HIT_TOKENS: ExtraKey<Schema<DeepSeekReply>, u64> =
        ExtraKey::new(DeepSeekReply(()), &["usage", "prompt_cache_hit_tokens"]);
    /// `usage.prompt_cache_miss_tokens`: prompt tokens not in the context
    /// cache.
    pub const PROMPT_CACHE_MISS_TOKENS: ExtraKey<Schema<DeepSeekReply>, u64> =
        ExtraKey::new(DeepSeekReply(()), &["usage", "prompt_cache_miss_tokens"]);
    /// `usage.completion_tokens_details.reasoning_tokens`: completion
    /// tokens spent reasoning.
    pub const REASONING_TOKENS: ExtraKey<Schema<DeepSeekReply>, u64> = ExtraKey::new(
        DeepSeekReply(()),
        &["usage", "completion_tokens_details", "reasoning_tokens"],
    );
    /// `system_fingerprint`: the backend configuration's fingerprint.
    pub const SYSTEM_FINGERPRINT: ExtraKey<Schema<DeepSeekReply>, String> =
        ExtraKey::new(DeepSeekReply(()), &["system_fingerprint"]);
}

#[cfg(test)]
mod tests;
