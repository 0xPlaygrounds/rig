//! Candle's typed request options and reply keys: the sampler settings
//! with no portable [`GenerationOptions`] form, over the model's
//! [`GenerationConfig`](crate::GenerationConfig) defaults, and the local
//! generation record each reply carries.
//!
//! [`GenerationOptions`]: rig_core::completion::GenerationOptions
//!
//! ```
//! use rig_candle::extension as candle;
//! use rig_core::completion::CompletionRequest;
//!
//! let request = CompletionRequest::new("hi")
//!     .opt(candle::TOP_K, 40)
//!     .opt(candle::REPEAT_PENALTY, 1.2);
//! # let _ = request;
//! ```

use rig_core::completion::{Opt, OptionSchema, ProviderExtension, SHARED, Supports};

/// The `candle` provider: its key, which its options and [`reply`] keys
/// name.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CandleExt;

impl ProviderExtension for CandleExt {
    const PROVIDER: &'static str = crate::types::PROVIDER_NAME;
}

/// The sampler keys every generation reads. A key left unset keeps the
/// model's default.
#[derive(Clone, Copy, Debug)]
pub struct CandleShared(());

impl Supports<CandleShared> for CandleExt {
    const SECTION: &'static str = SHARED;
}

impl OptionSchema for CandleShared {
    type Provider = CandleExt;
}

/// `top_k`: sample from the `top_k` most likely tokens. It must be positive
/// and no larger than the vocabulary.
pub const TOP_K: Opt<CandleShared, usize> = Opt::new(CandleShared(()), &["top_k"]);
/// `repeat_penalty`: penalize tokens repeated in the recent context; `1.0`
/// disables it.
pub const REPEAT_PENALTY: Opt<CandleShared, f32> = Opt::new(CandleShared(()), &["repeat_penalty"]);
/// `repeat_last_n`: how many recent tokens the repeat penalty considers.
pub const REPEAT_LAST_N: Opt<CandleShared, usize> = Opt::new(CandleShared(()), &["repeat_last_n"]);

/// The local generation record of a reply, the fields of
/// [`CandleCompletionResponse`](crate::CandleCompletionResponse).
pub mod reply {
    use rig_core::completion::Extra;

    use super::CandleShared;
    use crate::FinishReason;

    /// `text`: the decoded text, without the prompt and the stop token.
    pub const TEXT: Extra<CandleShared, String> = Extra::new(CandleShared(()), &["text"]);
    /// `prompt_tokens`: the prompt's token count.
    pub const PROMPT_TOKENS: Extra<CandleShared, u64> =
        Extra::new(CandleShared(()), &["prompt_tokens"]);
    /// `generated_tokens`: the sampled tokens, an end token included.
    pub const GENERATED_TOKENS: Extra<CandleShared, u64> =
        Extra::new(CandleShared(()), &["generated_tokens"]);
    /// `requested_max_tokens`: the output limit the request and the
    /// defaults chose.
    pub const REQUESTED_MAX_TOKENS: Extra<CandleShared, u64> =
        Extra::new(CandleShared(()), &["requested_max_tokens"]);
    /// `effective_max_tokens`: the output limit left by the model's context.
    pub const EFFECTIVE_MAX_TOKENS: Extra<CandleShared, u64> =
        Extra::new(CandleShared(()), &["effective_max_tokens"]);
    /// `finish_reason`: why generation ended.
    pub const FINISH_REASON: Extra<CandleShared, FinishReason> =
        Extra::new(CandleShared(()), &["finish_reason"]);
    /// `prefill_duration_ms`: the prompt's prefill time, in milliseconds.
    pub const PREFILL_DURATION_MS: Extra<CandleShared, u64> =
        Extra::new(CandleShared(()), &["prefill_duration_ms"]);
    /// `time_to_first_token_ms`: the time to the first sampled token, in
    /// milliseconds.
    pub const TIME_TO_FIRST_TOKEN_MS: Extra<CandleShared, u64> =
        Extra::new(CandleShared(()), &["time_to_first_token_ms"]);
    /// `generation_duration_ms`: the prefill and generation time, in
    /// milliseconds.
    pub const GENERATION_DURATION_MS: Extra<CandleShared, u64> =
        Extra::new(CandleShared(()), &["generation_duration_ms"]);
    /// `tokens_per_second`: the generated tokens per second.
    pub const TOKENS_PER_SECOND: Extra<CandleShared, f64> =
        Extra::new(CandleShared(()), &["tokens_per_second"]);
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod tests;
