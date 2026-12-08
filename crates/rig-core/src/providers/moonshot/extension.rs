//! Moonshot's typed request options and reply extras. One entry serves its
//! OpenAI-format API (<https://platform.kimi.ai/docs/api/chat>) and its
//! Anthropic-format Messages API, which takes no Moonshot field of its own.
//!
//! ```
//! use rig_core::completion::CompletionRequest;
//! use rig_core::providers::moonshot::extension as moonshot;
//!
//! let request = CompletionRequest::new("hi").opt(moonshot::PROMPT_CACHE_KEY, "session-7");
//! # let _ = request;
//! ```

use serde::Serialize;
use serde_json::Value;

use crate::completion::provider_options::reply_field;
use crate::completion::{Opt, OptionSchema, ProviderExtension, ReplyExtras, Supports};
use crate::message::Api;
use crate::providers::anthropic::extension::MessagesStop;

/// Moonshot's extension marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MoonshotExt;

impl ProviderExtension for MoonshotExt {
    const PROVIDER: &'static str = super::PROVIDER_NAME;
    type Extras = MoonshotExtras;
}

/// The keys Moonshot's OpenAI-format API takes; the Messages API takes
/// none of them.
#[derive(Clone, Copy, Debug)]
pub struct MoonshotChat(());

impl Supports<MoonshotChat> for MoonshotExt {
    const SECTION: &'static str = "openai.chat";
}

impl OptionSchema for MoonshotChat {
    type Provider = MoonshotExt;
}

/// `thinking.keep`: which earlier turns' thinking the model keeps in
/// context, sent beside the thinking type the generation options map.
pub const THINKING_KEEP: Opt<MoonshotChat, ThinkingKeep> =
    Opt::new(MoonshotChat(()), &["thinking", "keep"]);
/// `prompt_cache_key`: routes requests that share a prefix to the same
/// cache.
pub const PROMPT_CACHE_KEY: Opt<MoonshotChat, String> =
    Opt::new(MoonshotChat(()), &["prompt_cache_key"]);

/// Which earlier turns' thinking the model keeps in context.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingKeep {
    /// Every turn's.
    All,
}

/// Moonshot's reply fields. Each is `None` when the reply lacks it.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MoonshotExtras {
    /// The first choice's own usage. OpenAI-format API only.
    pub choice_usage: Option<Value>,
    /// Prompt token details. OpenAI-format API only.
    pub prompt_tokens_details: Option<Value>,
    /// `stop_reason`, verbatim. Messages route.
    pub stop_reason: Option<String>,
    /// `stop_sequence`: the stop sequence the turn ended on. Messages route.
    pub stop_sequence: Option<String>,
}

impl ReplyExtras for MoonshotExtras {
    fn from_reply(api: &Api, raw: &Value) -> Result<Self, serde_json::Error> {
        if let Some(stop) = MessagesStop::of(api, raw)? {
            return Ok(Self {
                stop_reason: stop.stop_reason,
                stop_sequence: stop.stop_sequence,
                ..Self::default()
            });
        }
        if api.as_str() != "openai.chat" {
            return Ok(Self::default());
        }
        Ok(Self {
            choice_usage: reply_field(raw, "/choices/0/usage")?,
            prompt_tokens_details: reply_field(raw, "/usage/prompt_tokens_details")?,
            ..Self::default()
        })
    }
}

#[cfg(test)]
mod tests;
