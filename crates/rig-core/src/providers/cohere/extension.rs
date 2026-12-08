//! Cohere's typed request options and reply extras. The shared section
//! goes to both APIs, the Compatibility API and the native chat API; the
//! `"cohere.chat"` section goes to the native API only and is skipped on a
//! request the Compatibility API takes.
//!
//! ```
//! use rig_core::completion::CompletionRequest;
//! use rig_core::providers::cohere::extension::{self as cohere, CitationMode};
//!
//! let request = CompletionRequest::new("hi")
//!     .opt(cohere::FREQUENCY_PENALTY, 0.2)
//!     .opt(cohere::CITATION_MODE, CitationMode::Fast);
//! # let _ = request;
//! ```

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::completion::provider_options::reply_field;
use crate::completion::{Opt, OptionSchema, ProviderExtension, ReplyExtras, SHARED, Supports};
use crate::message::Api;

/// The `cohere` provider: its key and [`CohereExtras`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CohereExt;

impl ProviderExtension for CohereExt {
    const PROVIDER: &'static str = super::PROVIDER_NAME;
    type Extras = CohereExtras;
}

/// The keys both Cohere APIs take.
#[derive(Clone, Copy, Debug)]
pub struct CohereShared(());

impl Supports<CohereShared> for CohereExt {
    const SECTION: &'static str = SHARED;
}

impl OptionSchema for CohereShared {
    type Provider = CohereExt;
}

/// The keys only the native chat API takes.
#[derive(Clone, Copy, Debug)]
pub struct CohereChat(());

impl Supports<CohereChat> for CohereExt {
    const SECTION: &'static str = "cohere.chat";
}

impl OptionSchema for CohereChat {
    type Provider = CohereExt;
}

/// `frequency_penalty`: penalizes tokens by how often they appeared, 0.0
/// to 1.0.
pub const FREQUENCY_PENALTY: Opt<CohereShared, f64> =
    Opt::new(CohereShared(()), &["frequency_penalty"]);
/// `presence_penalty`: penalizes tokens that appeared at all, 0.0 to 1.0.
pub const PRESENCE_PENALTY: Opt<CohereShared, f64> =
    Opt::new(CohereShared(()), &["presence_penalty"]);
/// `citation_options.mode`: how the native API cites the documents.
pub const CITATION_MODE: Opt<CohereChat, CitationMode> =
    Opt::new(CohereChat(()), &["citation_options", "mode"]);
/// `safety_mode`: the safety instruction the native API adds.
pub const SAFETY_MODE: Opt<CohereChat, SafetyMode> = Opt::new(CohereChat(()), &["safety_mode"]);
/// `priority`: the request's queue priority on the native API. Lower is
/// served first, and 0 is the default.
pub const PRIORITY: Opt<CohereChat, u32> = Opt::new(CohereChat(()), &["priority"]);
/// `k`: sample from the `k` most likely tokens on the native API, 0 to
/// 500.
pub const TOP_K: Opt<CohereChat, u32> = Opt::new(CohereChat(()), &["k"]);
/// `logprobs`: return each generated token's log probability on the native
/// API, read back as [`CohereExtras::logprobs`].
pub const LOGPROBS: Opt<CohereChat, bool> = Opt::new(CohereChat(()), &["logprobs"]);

/// How the native API cites the documents a reply uses.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum CitationMode {
    /// `ENABLED`.
    Enabled,
    /// `DISABLED`.
    Disabled,
    /// `FAST`.
    Fast,
    /// `ACCURATE`.
    Accurate,
    /// `OFF`.
    Off,
}

/// The safety instruction the native API adds to the prompt.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum SafetyMode {
    /// `CONTEXTUAL`, the default.
    Contextual,
    /// `STRICT`.
    Strict,
    /// `OFF`.
    Off,
}

/// The fields of a Cohere reply Rig does not normalize. Every field but
/// [`Self::id`] comes from a native chat API reply; a Compatibility API
/// reply leaves it `None`.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CohereExtras {
    /// `id`, on both APIs.
    pub id: Option<String>,
    /// `finish_reason` as Cohere spells it (`COMPLETE`, `MAX_TOKENS`, ...).
    pub finish_reason: Option<String>,
    /// `usage.billed_units`.
    pub billed_units: Option<BilledUnits>,
    /// `usage.tokens`.
    pub tokens: Option<Tokens>,
    /// `usage.cached_tokens`: the part of `tokens.input_tokens` read from
    /// the cache, which `billed_units` leaves out.
    pub cached_tokens: Option<f64>,
    /// `message.tool_plan`: the model's plan before its tool calls.
    pub tool_plan: Option<String>,
    /// `logprobs`, when [`LOGPROBS`] asked for them.
    pub logprobs: Option<Vec<Logprob>>,
}

/// The units Cohere bills a request by.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct BilledUnits {
    /// `input_tokens`.
    pub input_tokens: Option<f64>,
    /// `output_tokens`.
    pub output_tokens: Option<f64>,
    /// `search_units`.
    pub search_units: Option<f64>,
    /// `classifications`.
    pub classifications: Option<f64>,
}

/// The tokens a request read and wrote, system overhead included.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct Tokens {
    /// `input_tokens`.
    pub input_tokens: Option<f64>,
    /// `output_tokens`.
    pub output_tokens: Option<f64>,
}

/// The log probabilities of one stretch of generated text.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct Logprob {
    /// `token_ids`.
    pub token_ids: Vec<u32>,
    /// `text`, the tokens decoded.
    pub text: Option<String>,
    /// `logprobs`, one per token.
    pub logprobs: Vec<f64>,
}

impl ReplyExtras for CohereExtras {
    fn from_reply(_api: &Api, raw: &Value) -> Result<Self, serde_json::Error> {
        Ok(Self {
            id: reply_field(raw, "/id")?,
            finish_reason: reply_field(raw, "/finish_reason")?,
            billed_units: reply_field(raw, "/usage/billed_units")?,
            tokens: reply_field(raw, "/usage/tokens")?,
            cached_tokens: reply_field(raw, "/usage/cached_tokens")?,
            tool_plan: reply_field(raw, "/message/tool_plan")?,
            logprobs: reply_field(raw, "/logprobs")?,
        })
    }
}

#[cfg(test)]
mod tests;
