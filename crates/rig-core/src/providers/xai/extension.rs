//! xAI's typed request options and reply keys, on Chat Completions and
//! Responses alike (<https://docs.x.ai/developers/cost-tracking>).
//!
//! ```
//! use rig_core::completion::CompletionRequest;
//! use rig_core::providers::xai::extension as xai;
//!
//! let request = CompletionRequest::new("hi").opt(xai::PROMPT_CACHE_KEY, "conversation-42");
//! # let _ = request;
//! ```

use crate::completion::{OptionKey, OptionSchema, ProviderExtension, SHARED, Schema, Supports};

/// xAI's extension marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XaiExt;

impl ProviderExtension for XaiExt {
    const PROVIDER: &'static str = super::PROVIDER_NAME;
}

/// The keys xAI takes, on both routes.
#[derive(Clone, Copy, Debug)]
pub struct XaiShared(());

impl Supports<XaiShared> for XaiExt {
    const SECTION: &'static str = SHARED;
}

impl OptionSchema for XaiShared {
    type Provider = XaiExt;
}

/// `prompt_cache_key`: routes requests that share a prefix to the same
/// cache.
pub const PROMPT_CACHE_KEY: OptionKey<Schema<XaiShared>, String> =
    OptionKey::new(XaiShared(()), &["prompt_cache_key"]);

/// xAI's reply keys, from `usage` on both routes.
pub mod reply {
    use serde_json::Value;

    use super::XaiShared;
    use crate::completion::{ExtraKey, Schema};

    /// `usage.cost_in_usd_ticks`: the request's cost in ticks of 10^-10 USD.
    pub const COST_IN_USD_TICKS: ExtraKey<Schema<XaiShared>, u64> =
        ExtraKey::new(XaiShared(()), &["usage", "cost_in_usd_ticks"]);
    /// `usage.num_sources_used`: search sources the request read.
    pub const NUM_SOURCES_USED: ExtraKey<Schema<XaiShared>, u64> =
        ExtraKey::new(XaiShared(()), &["usage", "num_sources_used"]);
    /// `usage.num_server_side_tools_used`: server-side tool calls the
    /// request made.
    pub const NUM_SERVER_SIDE_TOOLS_USED: ExtraKey<Schema<XaiShared>, u64> =
        ExtraKey::new(XaiShared(()), &["usage", "num_server_side_tools_used"]);
    /// `usage.server_side_tool_usage_details`: server-side tool calls per
    /// tool, such as `web_search_calls`.
    pub const SERVER_SIDE_TOOL_USAGE_DETAILS: ExtraKey<Schema<XaiShared>, Value> =
        ExtraKey::new(XaiShared(()), &["usage", "server_side_tool_usage_details"]);
}

#[cfg(test)]
mod tests;
