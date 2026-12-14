//! Ollama's typed request options and reply keys. The shared section
//! goes to the OpenAI-compatible `/v1` and the native `/api/chat`, and is
//! refused on the Anthropic-compatible `/v1/messages`, which reads none of
//! it; the `"ollama.chat"` section, with the model parameters, goes to the
//! native route only and is skipped on the others.
//!
//! ```
//! use rig_core::completion::CompletionRequest;
//! use rig_core::providers::ollama::extension::{self as ollama, KeepAlive};
//!
//! let request = CompletionRequest::new("hi")
//!     .opt(ollama::KEEP_ALIVE, KeepAlive::duration("5m"))
//!     .opt(ollama::NUM_CTX, 8192);
//! # let _ = request;
//! ```

use serde::{Deserialize, Serialize};

use crate::completion::{OptionKey, OptionSchema, ProviderExtension, SHARED, Schema, Supports};

/// The `ollama` provider: its key, which its options and [`reply`] keys
/// name.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OllamaExt;

impl ProviderExtension for OllamaExt {
    const PROVIDER: &'static str = super::PROVIDER_NAME;
}

/// The keys the OpenAI-compatible and native routes take.
#[derive(Clone, Copy, Debug)]
pub struct OllamaShared(());

impl Supports<OllamaShared> for OllamaExt {
    const SECTION: &'static str = SHARED;
}

impl OptionSchema for OllamaShared {
    type Provider = OllamaExt;
}

/// The keys only `/api/chat` takes. The `options` ones are model
/// parameters beside the ones the request and its generation options set
/// (`temperature`, `num_predict`, `top_p`, `seed` and `stop`).
#[derive(Clone, Copy, Debug)]
pub struct OllamaChat(());

impl Supports<OllamaChat> for OllamaExt {
    const SECTION: &'static str = "ollama.chat";
}

impl OptionSchema for OllamaChat {
    type Provider = OllamaExt;
}

/// `keep_alive`: how long the daemon keeps the model loaded after the
/// request.
pub const KEEP_ALIVE: OptionKey<Schema<OllamaShared>, KeepAlive> =
    OptionKey::new(OllamaShared(()), &["keep_alive"]);
/// `options.num_ctx`: the context window, in tokens.
pub const NUM_CTX: OptionKey<Schema<OllamaChat>, u32> =
    OptionKey::new(OllamaChat(()), &["options", "num_ctx"]);
/// `options.num_keep`: the prompt tokens kept when the context is shifted.
pub const NUM_KEEP: OptionKey<Schema<OllamaChat>, u32> =
    OptionKey::new(OllamaChat(()), &["options", "num_keep"]);
/// `options.top_k`: sample from the `top_k` most likely tokens.
pub const TOP_K: OptionKey<Schema<OllamaChat>, u32> =
    OptionKey::new(OllamaChat(()), &["options", "top_k"]);
/// `options.min_p`: drop tokens below `min_p` times the likeliest token's
/// probability.
pub const MIN_P: OptionKey<Schema<OllamaChat>, f64> =
    OptionKey::new(OllamaChat(()), &["options", "min_p"]);
/// `options.repeat_penalty`: penalize repeated tokens.
pub const REPEAT_PENALTY: OptionKey<Schema<OllamaChat>, f64> =
    OptionKey::new(OllamaChat(()), &["options", "repeat_penalty"]);
/// `options.repeat_last_n`: how far back the repeat penalty looks, in
/// tokens; `0` disables it and `-1` is the context window.
pub const REPEAT_LAST_N: OptionKey<Schema<OllamaChat>, i32> =
    OptionKey::new(OllamaChat(()), &["options", "repeat_last_n"]);
/// `options.num_gpu`: the model layers offloaded to the GPU.
pub const NUM_GPU: OptionKey<Schema<OllamaChat>, i32> =
    OptionKey::new(OllamaChat(()), &["options", "num_gpu"]);
/// `options.num_thread`: the CPU threads generation uses.
pub const NUM_THREAD: OptionKey<Schema<OllamaChat>, u32> =
    OptionKey::new(OllamaChat(()), &["options", "num_thread"]);
/// `logprobs`: return each generated token's log probability, read back
/// as [`reply::LOGPROBS`].
pub const LOGPROBS: OptionKey<Schema<OllamaChat>, bool> =
    OptionKey::new(OllamaChat(()), &["logprobs"]);
/// `top_logprobs`: the most likely alternatives returned beside each
/// token.
pub const TOP_LOGPROBS: OptionKey<Schema<OllamaChat>, u32> =
    OptionKey::new(OllamaChat(()), &["top_logprobs"]);

/// How long the daemon keeps a model loaded after a request.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum KeepAlive {
    /// A duration string such as `"5m"`; a negative one keeps the model
    /// loaded.
    Duration(String),
    /// A number of seconds; `0` unloads the model at once and a negative
    /// number keeps it loaded.
    Seconds(i64),
}

impl KeepAlive {
    /// A duration string such as `"5m"` or `"1h"`.
    pub fn duration(duration: impl Into<String>) -> Self {
        Self::Duration(duration.into())
    }

    /// A number of seconds.
    pub fn seconds(seconds: i64) -> Self {
        Self::Seconds(seconds)
    }
}

/// The fields of an `/api/chat` reply Rig does not normalize, read from
/// the whole reply or a stream's final record. A `/v1` reply carries only
/// [`MODEL`](reply::MODEL), and every other key reads `None` of it.
pub mod reply {
    use super::{Logprob, OllamaShared};
    use crate::completion::{ExtraKey, Schema};

    /// `model`, on both routes.
    pub const MODEL: ExtraKey<Schema<OllamaShared>, String> =
        ExtraKey::new(OllamaShared(()), &["model"]);
    /// `created_at`.
    pub const CREATED_AT: ExtraKey<Schema<OllamaShared>, String> =
        ExtraKey::new(OllamaShared(()), &["created_at"]);
    /// `done_reason` as the daemon spells it (`stop`, `length`, ...).
    pub const DONE_REASON: ExtraKey<Schema<OllamaShared>, String> =
        ExtraKey::new(OllamaShared(()), &["done_reason"]);
    /// `total_duration`, in nanoseconds.
    pub const TOTAL_DURATION: ExtraKey<Schema<OllamaShared>, u64> =
        ExtraKey::new(OllamaShared(()), &["total_duration"]);
    /// `load_duration`, in nanoseconds.
    pub const LOAD_DURATION: ExtraKey<Schema<OllamaShared>, u64> =
        ExtraKey::new(OllamaShared(()), &["load_duration"]);
    /// `prompt_eval_duration`, in nanoseconds.
    pub const PROMPT_EVAL_DURATION: ExtraKey<Schema<OllamaShared>, u64> =
        ExtraKey::new(OllamaShared(()), &["prompt_eval_duration"]);
    /// `eval_duration`, in nanoseconds.
    pub const EVAL_DURATION: ExtraKey<Schema<OllamaShared>, u64> =
        ExtraKey::new(OllamaShared(()), &["eval_duration"]);
    /// `prompt_eval_count`.
    pub const PROMPT_EVAL_COUNT: ExtraKey<Schema<OllamaShared>, u64> =
        ExtraKey::new(OllamaShared(()), &["prompt_eval_count"]);
    /// `prompt_eval_cached_count`: the prompt tokens read from the cache.
    pub const PROMPT_EVAL_CACHED_COUNT: ExtraKey<Schema<OllamaShared>, u64> =
        ExtraKey::new(OllamaShared(()), &["prompt_eval_cached_count"]);
    /// `eval_count`.
    pub const EVAL_COUNT: ExtraKey<Schema<OllamaShared>, u64> =
        ExtraKey::new(OllamaShared(()), &["eval_count"]);
    /// `logprobs`, when [`LOGPROBS`](super::LOGPROBS) asked for them.
    pub const LOGPROBS: ExtraKey<Schema<OllamaShared>, Vec<Logprob>> =
        ExtraKey::new(OllamaShared(()), &["logprobs"]);
}

/// One generated token's log probability.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct Logprob {
    /// `token`.
    pub token: Option<String>,
    /// `logprob`.
    pub logprob: Option<f64>,
    /// `bytes`, the token's UTF-8 bytes.
    pub bytes: Option<Vec<u8>>,
    /// `top_logprobs`, the likeliest alternatives, when [`TOP_LOGPROBS`]
    /// asked for them.
    pub top_logprobs: Option<Vec<Logprob>>,
}

#[cfg(test)]
mod tests;
