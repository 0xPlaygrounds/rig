//! GitHub Copilot's typed reply keys, on Chat Completions and Responses
//! alike. Copilot has no typed request option.
//!
//! ```
//! use rig_core::completion::CompletionResponse;
//! use rig_core::providers::copilot::extension::reply;
//!
//! fn billed(response: &CompletionResponse) -> Option<u64> {
//!     response.extra(reply::COPILOT_USAGE).ok()??.total_nano_aiu
//! }
//! # let _ = billed;
//! ```

use serde::Deserialize;

use crate::completion::{OptionSchema, ProviderExtension, SHARED, Schema, Supports};

/// Copilot's extension marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CopilotExt;

impl ProviderExtension for CopilotExt {
    const PROVIDER: &'static str = super::PROVIDER_NAME;
}

/// The reply fields Copilot returns.
#[derive(Clone, Copy, Debug)]
pub struct CopilotReply(());
const KEYS: Schema<CopilotReply> = Schema::new(CopilotReply(()));

impl Supports<CopilotReply> for CopilotExt {
    const SECTION: &'static str = SHARED;
}

impl OptionSchema for CopilotReply {
    type Provider = CopilotExt;
}

/// Copilot's reply keys.
pub mod reply {
    use serde_json::Value;

    use super::{CopilotReply, CopilotUsage, KEYS};
    use crate::completion::{ExtraKey, Schema};

    /// `copilot_usage`: what the request was billed. Both routes.
    pub const COPILOT_USAGE: ExtraKey<Schema<CopilotReply>, CopilotUsage> =
        KEYS.extra(&["copilot_usage"]);
    /// `prompt_filter_results`: the content filter's verdicts on the
    /// prompt. Chat only.
    pub const PROMPT_FILTER_RESULTS: ExtraKey<Schema<CopilotReply>, Vec<Value>> =
        KEYS.extra(&["prompt_filter_results"]);
}

/// What a Copilot request was billed.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
pub struct CopilotUsage {
    /// The tokens billed, by kind.
    pub token_details: Option<Vec<TokenDetail>>,
    /// The total, in billionths of an AI unit.
    pub total_nano_aiu: Option<u64>,
}

/// The tokens of one kind a request was billed.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
pub struct TokenDetail {
    /// The kind, such as `input`, `output` or `cache_read`.
    pub token_type: Option<String>,
    /// How many tokens.
    pub token_count: Option<u64>,
    /// The tokens one price applies to.
    pub batch_size: Option<u64>,
    /// The price per batch, in billionths of an AI unit.
    pub cost_per_batch: Option<u64>,
}

#[cfg(test)]
mod tests;
