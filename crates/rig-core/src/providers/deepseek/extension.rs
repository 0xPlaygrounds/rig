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

use crate::completion::{ProviderExtension, SHARED};

crate::completion::provider_options::provider_extension! {
    /// DeepSeek's extension marker.
    DeepSeekExt = super::PROVIDER_NAME;
    /// The reply fields DeepSeek returns.
    KEYS: DeepSeekReply = SHARED;
}

/// DeepSeek's reply keys.
pub mod reply {
    use super::{DeepSeekReply, KEYS};
    use crate::completion::{ExtraKey, Schema};

    /// `usage.prompt_cache_hit_tokens`: prompt tokens read from the context
    /// cache.
    pub const PROMPT_CACHE_HIT_TOKENS: ExtraKey<Schema<DeepSeekReply>, u64> =
        KEYS.extra(&["usage", "prompt_cache_hit_tokens"]);
    /// `usage.prompt_cache_miss_tokens`: prompt tokens not in the context
    /// cache.
    pub const PROMPT_CACHE_MISS_TOKENS: ExtraKey<Schema<DeepSeekReply>, u64> =
        KEYS.extra(&["usage", "prompt_cache_miss_tokens"]);
    /// `usage.completion_tokens_details.reasoning_tokens`: completion
    /// tokens spent reasoning.
    pub const REASONING_TOKENS: ExtraKey<Schema<DeepSeekReply>, u64> =
        KEYS.extra(&["usage", "completion_tokens_details", "reasoning_tokens"]);
    /// `system_fingerprint`: the backend configuration's fingerprint.
    pub const SYSTEM_FINGERPRINT: ExtraKey<Schema<DeepSeekReply>, String> =
        KEYS.extra(&["system_fingerprint"]);
}

#[cfg(test)]
mod tests;
