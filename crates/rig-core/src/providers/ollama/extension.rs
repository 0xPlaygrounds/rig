//! Ollama's typed request options and reply extras. The shared section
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
use serde_json::Value;

use crate::completion::{Opt, OptionSchema, ProviderExtension, ReplyExtras, SHARED, Supports};
use crate::message::Api;

/// The `ollama` provider: its key and [`OllamaExtras`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OllamaExt;

impl ProviderExtension for OllamaExt {
    const PROVIDER: &'static str = super::PROVIDER_NAME;
    type Extras = OllamaExtras;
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
pub const KEEP_ALIVE: Opt<OllamaShared, KeepAlive> = Opt::new(OllamaShared(()), &["keep_alive"]);
/// `options.num_ctx`: the context window, in tokens.
pub const NUM_CTX: Opt<OllamaChat, u32> = Opt::new(OllamaChat(()), &["options", "num_ctx"]);
/// `options.num_keep`: the prompt tokens kept when the context is shifted.
pub const NUM_KEEP: Opt<OllamaChat, u32> = Opt::new(OllamaChat(()), &["options", "num_keep"]);
/// `options.top_k`: sample from the `top_k` most likely tokens.
pub const TOP_K: Opt<OllamaChat, u32> = Opt::new(OllamaChat(()), &["options", "top_k"]);
/// `options.min_p`: drop tokens below `min_p` times the likeliest token's
/// probability.
pub const MIN_P: Opt<OllamaChat, f64> = Opt::new(OllamaChat(()), &["options", "min_p"]);
/// `options.repeat_penalty`: penalize repeated tokens.
pub const REPEAT_PENALTY: Opt<OllamaChat, f64> =
    Opt::new(OllamaChat(()), &["options", "repeat_penalty"]);
/// `options.repeat_last_n`: how far back the repeat penalty looks, in
/// tokens; `0` disables it and `-1` is the context window.
pub const REPEAT_LAST_N: Opt<OllamaChat, i32> =
    Opt::new(OllamaChat(()), &["options", "repeat_last_n"]);
/// `options.num_gpu`: the model layers offloaded to the GPU.
pub const NUM_GPU: Opt<OllamaChat, i32> = Opt::new(OllamaChat(()), &["options", "num_gpu"]);
/// `options.num_thread`: the CPU threads generation uses.
pub const NUM_THREAD: Opt<OllamaChat, u32> = Opt::new(OllamaChat(()), &["options", "num_thread"]);
/// `logprobs`: return each generated token's log probability, read back
/// as [`OllamaExtras::logprobs`].
pub const LOGPROBS: Opt<OllamaChat, bool> = Opt::new(OllamaChat(()), &["logprobs"]);
/// `top_logprobs`: the most likely alternatives returned beside each
/// token.
pub const TOP_LOGPROBS: Opt<OllamaChat, u32> = Opt::new(OllamaChat(()), &["top_logprobs"]);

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
/// [`Self::model`] and leaves the rest `None`.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct OllamaExtras {
    /// `model`, on both routes.
    pub model: Option<String>,
    /// `created_at`.
    pub created_at: Option<String>,
    /// `done_reason` as the daemon spells it (`stop`, `length`, ...).
    pub done_reason: Option<String>,
    /// `total_duration`, in nanoseconds.
    pub total_duration: Option<u64>,
    /// `load_duration`, in nanoseconds.
    pub load_duration: Option<u64>,
    /// `prompt_eval_duration`, in nanoseconds.
    pub prompt_eval_duration: Option<u64>,
    /// `eval_duration`, in nanoseconds.
    pub eval_duration: Option<u64>,
    /// `prompt_eval_count`.
    pub prompt_eval_count: Option<u64>,
    /// `prompt_eval_cached_count`: the prompt tokens read from the cache.
    pub prompt_eval_cached_count: Option<u64>,
    /// `eval_count`.
    pub eval_count: Option<u64>,
    /// `logprobs`, when [`LOGPROBS`] asked for them.
    pub logprobs: Option<Vec<Logprob>>,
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

impl ReplyExtras for OllamaExtras {
    fn from_reply(_api: &Api, raw: &Value) -> Result<Self, serde_json::Error> {
        crate::json_utils::from_value(raw)
    }
}

#[cfg(test)]
mod tests;
