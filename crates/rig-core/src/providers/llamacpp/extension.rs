//! llama.cpp's typed request options and reply keys
//! (<https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md>).
//!
//! ```
//! use rig_core::completion::CompletionRequest;
//! use rig_core::providers::llamacpp::extension as llamacpp;
//!
//! let request = CompletionRequest::new("hi")
//!     .opt(llamacpp::TOP_K, 40)
//!     .opt(llamacpp::MIN_P, 0.05);
//! # let _ = request;
//! ```

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::completion::{
    MapOptionKey, OptionKey, OptionSchema, ProviderExtension, SHARED, Schema, Supports,
};

/// llama.cpp's extension marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LlamaCppExt;

impl ProviderExtension for LlamaCppExt {
    const PROVIDER: &'static str = super::PROVIDER_NAME;
}

/// The keys `llama-server` takes, on every route.
#[derive(Clone, Copy, Debug)]
pub struct LlamaCppShared(());

impl Supports<LlamaCppShared> for LlamaCppExt {
    const SECTION: &'static str = SHARED;
}

impl OptionSchema for LlamaCppShared {
    type Provider = LlamaCppExt;
}

/// `chat_template_kwargs`: arguments to the model's chat template, such as
/// `enable_thinking`.
pub const CHAT_TEMPLATE_KWARGS: MapOptionKey<Schema<LlamaCppShared>, String, Value> =
    MapOptionKey::new(LlamaCppShared(()), &["chat_template_kwargs"]);
/// `reasoning_format`: how the reply carries the reasoning.
pub const REASONING_FORMAT: OptionKey<Schema<LlamaCppShared>, ReasoningFormat> =
    OptionKey::new(LlamaCppShared(()), &["reasoning_format"]);
/// `n_probs`: how many of the most likely tokens to report per position.
pub const N_PROBS: OptionKey<Schema<LlamaCppShared>, u32> =
    OptionKey::new(LlamaCppShared(()), &["n_probs"]);
/// `samplers`: the samplers, in the order they run.
pub const SAMPLERS: OptionKey<Schema<LlamaCppShared>, Vec<String>> =
    OptionKey::new(LlamaCppShared(()), &["samplers"]);
/// `top_k`: sample from the `k` most likely tokens.
pub const TOP_K: OptionKey<Schema<LlamaCppShared>, i32> =
    OptionKey::new(LlamaCppShared(()), &["top_k"]);
/// `min_p`: the minimum probability of a token, relative to the most likely
/// one.
pub const MIN_P: OptionKey<Schema<LlamaCppShared>, f64> =
    OptionKey::new(LlamaCppShared(()), &["min_p"]);
/// `typical_p`: locally typical sampling.
pub const TYPICAL_P: OptionKey<Schema<LlamaCppShared>, f64> =
    OptionKey::new(LlamaCppShared(()), &["typical_p"]);
/// `mirostat`: Mirostat sampling, 0 off, 1 Mirostat, 2 Mirostat 2.0.
pub const MIROSTAT: OptionKey<Schema<LlamaCppShared>, u8> =
    OptionKey::new(LlamaCppShared(()), &["mirostat"]);
/// `mirostat_tau`: Mirostat's target entropy.
pub const MIROSTAT_TAU: OptionKey<Schema<LlamaCppShared>, f64> =
    OptionKey::new(LlamaCppShared(()), &["mirostat_tau"]);
/// `mirostat_eta`: Mirostat's learning rate.
pub const MIROSTAT_ETA: OptionKey<Schema<LlamaCppShared>, f64> =
    OptionKey::new(LlamaCppShared(()), &["mirostat_eta"]);
/// `id_slot`: the server slot that runs the request.
pub const ID_SLOT: OptionKey<Schema<LlamaCppShared>, i32> =
    OptionKey::new(LlamaCppShared(()), &["id_slot"]);
/// `timings_per_token`: whether every streamed chunk carries timings.
pub const TIMINGS_PER_TOKEN: OptionKey<Schema<LlamaCppShared>, bool> =
    OptionKey::new(LlamaCppShared(()), &["timings_per_token"]);

/// How a reply carries the reasoning.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ReasoningFormat {
    /// Left in the content.
    None,
    /// In `reasoning_content`.
    Deepseek,
    /// In `reasoning_content`, and in the content's `<think>` tags too.
    DeepseekLegacy,
    /// As the server's template decides.
    Auto,
}

/// llama.cpp's reply keys.
pub mod reply {
    use super::{LlamaCppShared, Timings};
    use crate::completion::{ExtraKey, Schema};

    /// `timings`: how long the prompt and the completion took.
    pub const TIMINGS: ExtraKey<Schema<LlamaCppShared>, Timings> =
        ExtraKey::new(LlamaCppShared(()), &["timings"]);
}

/// How long a `llama-server` request took.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
pub struct Timings {
    /// Prompt tokens reused from the cache.
    pub cache_n: Option<u64>,
    /// Prompt tokens evaluated.
    pub prompt_n: Option<u64>,
    /// Milliseconds spent on the prompt.
    pub prompt_ms: Option<f64>,
    /// Milliseconds per prompt token.
    pub prompt_per_token_ms: Option<f64>,
    /// Prompt tokens per second.
    pub prompt_per_second: Option<f64>,
    /// Tokens generated.
    pub predicted_n: Option<u64>,
    /// Milliseconds spent generating.
    pub predicted_ms: Option<f64>,
    /// Milliseconds per generated token.
    pub predicted_per_token_ms: Option<f64>,
    /// Generated tokens per second.
    pub predicted_per_second: Option<f64>,
}

#[cfg(test)]
mod tests;
