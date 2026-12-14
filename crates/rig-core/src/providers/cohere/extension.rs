//! Cohere's typed request options and reply keys. The shared section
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

use crate::completion::{OptionKey, OptionSchema, ProviderExtension, SHARED, Schema, Supports};

/// The `cohere` provider: its key, which its options and [`reply`] keys
/// name.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CohereExt;

impl ProviderExtension for CohereExt {
    const PROVIDER: &'static str = super::PROVIDER_NAME;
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
pub const FREQUENCY_PENALTY: OptionKey<Schema<CohereShared>, f64> =
    OptionKey::new(CohereShared(()), &["frequency_penalty"]);
/// `presence_penalty`: penalizes tokens that appeared at all, 0.0 to 1.0.
pub const PRESENCE_PENALTY: OptionKey<Schema<CohereShared>, f64> =
    OptionKey::new(CohereShared(()), &["presence_penalty"]);
/// `citation_options.mode`: how the native API cites the documents.
pub const CITATION_MODE: OptionKey<Schema<CohereChat>, CitationMode> =
    OptionKey::new(CohereChat(()), &["citation_options", "mode"]);
/// `safety_mode`: the safety instruction the native API adds.
pub const SAFETY_MODE: OptionKey<Schema<CohereChat>, SafetyMode> =
    OptionKey::new(CohereChat(()), &["safety_mode"]);
/// `priority`: the request's queue priority on the native API. Lower is
/// served first, and 0 is the default.
pub const PRIORITY: OptionKey<Schema<CohereChat>, u32> =
    OptionKey::new(CohereChat(()), &["priority"]);
/// `k`: sample from the `k` most likely tokens on the native API, 0 to
/// 500.
pub const TOP_K: OptionKey<Schema<CohereChat>, u32> = OptionKey::new(CohereChat(()), &["k"]);
/// `logprobs`: return each generated token's log probability on the native
/// API, read back as [`reply::LOGPROBS`].
pub const LOGPROBS: OptionKey<Schema<CohereChat>, bool> =
    OptionKey::new(CohereChat(()), &["logprobs"]);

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

/// The fields of a Cohere reply Rig does not normalize. Every key but
/// [`ID`](reply::ID) reads a native chat API reply; a Compatibility API
/// reply reads `None`.
pub mod reply {
    use super::{BilledUnits, CohereShared, Logprob, Tokens};
    use crate::completion::{ExtraKey, Schema};

    /// `id`, on both APIs.
    pub const ID: ExtraKey<Schema<CohereShared>, String> = ExtraKey::new(CohereShared(()), &["id"]);
    /// `finish_reason` as Cohere spells it (`COMPLETE`, `MAX_TOKENS`, ...).
    pub const FINISH_REASON: ExtraKey<Schema<CohereShared>, String> =
        ExtraKey::new(CohereShared(()), &["finish_reason"]);
    /// `usage.billed_units`.
    pub const BILLED_UNITS: ExtraKey<Schema<CohereShared>, BilledUnits> =
        ExtraKey::new(CohereShared(()), &["usage", "billed_units"]);
    /// `usage.tokens`.
    pub const TOKENS: ExtraKey<Schema<CohereShared>, Tokens> =
        ExtraKey::new(CohereShared(()), &["usage", "tokens"]);
    /// `usage.cached_tokens`: the part of `tokens.input_tokens` read from
    /// the cache, which `billed_units` leaves out.
    pub const CACHED_TOKENS: ExtraKey<Schema<CohereShared>, f64> =
        ExtraKey::new(CohereShared(()), &["usage", "cached_tokens"]);
    /// `message.tool_plan`: the model's plan before its tool calls.
    pub const TOOL_PLAN: ExtraKey<Schema<CohereShared>, String> =
        ExtraKey::new(CohereShared(()), &["message", "tool_plan"]);
    /// `logprobs`, when [`LOGPROBS`](super::LOGPROBS) asked for them.
    pub const LOGPROBS: ExtraKey<Schema<CohereShared>, Vec<Logprob>> =
        ExtraKey::new(CohereShared(()), &["logprobs"]);
}

#[cfg(test)]
mod tests;
