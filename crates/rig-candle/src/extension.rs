//! Candle's typed request options and reply extras: the sampler settings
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

use rig_core::completion::{Opt, OptionSchema, ProviderExtension, ReplyExtras, SHARED, Supports};
use rig_core::message::Api;
use serde::Deserialize;
use serde_json::Value;

use crate::FinishReason;

/// The `candle` provider: its key and [`CandleExtras`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CandleExt;

impl ProviderExtension for CandleExt {
    const PROVIDER: &'static str = crate::types::PROVIDER_NAME;
    type Extras = CandleExtras;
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
/// [`CandleCompletionResponse`](crate::CandleCompletionResponse). A field
/// the record does not carry is `None`.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct CandleExtras {
    /// The decoded text, without the prompt and the stop token.
    pub text: Option<String>,
    /// The prompt's token count.
    pub prompt_tokens: Option<u64>,
    /// The sampled tokens, an end token included.
    pub generated_tokens: Option<u64>,
    /// The output limit the request and the defaults chose.
    pub requested_max_tokens: Option<u64>,
    /// The output limit left by the model's context.
    pub effective_max_tokens: Option<u64>,
    /// Why generation ended.
    pub finish_reason: Option<FinishReason>,
    /// The prompt's prefill time, in milliseconds.
    pub prefill_duration_ms: Option<u64>,
    /// The time to the first sampled token, in milliseconds.
    pub time_to_first_token_ms: Option<u64>,
    /// The prefill and generation time, in milliseconds.
    pub generation_duration_ms: Option<u64>,
    /// The generated tokens per second.
    pub tokens_per_second: Option<f64>,
}

impl ReplyExtras for CandleExtras {
    fn from_reply(_api: &Api, raw: &Value) -> Result<Self, serde_json::Error> {
        rig_core::json_utils::from_value(raw)
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod tests;
