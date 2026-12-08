//! xAI's typed request options and reply extras, on Chat Completions and
//! Responses alike (<https://docs.x.ai/developers/cost-tracking>).
//!
//! ```
//! use rig_core::completion::CompletionRequest;
//! use rig_core::providers::xai::extension as xai;
//!
//! let request = CompletionRequest::new("hi").opt(xai::PROMPT_CACHE_KEY, "conversation-42");
//! # let _ = request;
//! ```

use serde_json::Value;

use crate::completion::provider_options::reply_field;
use crate::completion::{Opt, OptionSchema, ProviderExtension, ReplyExtras, SHARED, Supports};
use crate::message::Api;

/// xAI's extension marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XaiExt;

impl ProviderExtension for XaiExt {
    const PROVIDER: &'static str = super::PROVIDER_NAME;
    type Extras = XaiExtras;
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
pub const PROMPT_CACHE_KEY: Opt<XaiShared, String> = Opt::new(XaiShared(()), &["prompt_cache_key"]);

/// xAI's reply fields, from `usage` on both routes. Each is `None` when
/// the reply lacks it.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct XaiExtras {
    /// The request's cost in ticks of 10^-10 USD.
    pub cost_in_usd_ticks: Option<u64>,
    /// Search sources the request read.
    pub num_sources_used: Option<u64>,
    /// Server-side tool calls the request made.
    pub num_server_side_tools_used: Option<u64>,
    /// Server-side tool calls per tool, such as `web_search_calls`.
    pub server_side_tool_usage_details: Option<Value>,
}

impl ReplyExtras for XaiExtras {
    fn from_reply(_api: &Api, raw: &Value) -> Result<Self, serde_json::Error> {
        Ok(Self {
            cost_in_usd_ticks: reply_field(raw, "/usage/cost_in_usd_ticks")?,
            num_sources_used: reply_field(raw, "/usage/num_sources_used")?,
            num_server_side_tools_used: reply_field(raw, "/usage/num_server_side_tools_used")?,
            server_side_tool_usage_details: reply_field(
                raw,
                "/usage/server_side_tool_usage_details",
            )?,
        })
    }
}

#[cfg(test)]
mod tests;
