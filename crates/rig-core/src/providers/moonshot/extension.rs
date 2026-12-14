//! Moonshot's typed request options and reply keys. One entry serves its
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

use crate::completion::{OptionKey, OptionSchema, ProviderExtension, Schema, Supports};
use crate::providers::anthropic::extension::AnthropicReply;

/// Moonshot's extension marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MoonshotExt;

impl ProviderExtension for MoonshotExt {
    const PROVIDER: &'static str = super::PROVIDER_NAME;
}

/// The keys Moonshot's OpenAI-format API takes; the Messages API takes
/// none of them.
#[derive(Clone, Copy, Debug)]
pub struct MoonshotChat(());

impl Supports<MoonshotChat> for MoonshotExt {
    const SECTION: &'static str = crate::providers::openai::extension::CHAT_API;
}

impl OptionSchema for MoonshotChat {
    type Provider = MoonshotExt;
}

/// `thinking.keep`: which earlier turns' thinking the model keeps in
/// context, sent beside the thinking type the generation options map.
pub const THINKING_KEEP: OptionKey<Schema<MoonshotChat>, ThinkingKeep> =
    OptionKey::new(MoonshotChat(()), &["thinking", "keep"]);
/// `prompt_cache_key`: routes requests that share a prefix to the same
/// cache.
pub const PROMPT_CACHE_KEY: OptionKey<Schema<MoonshotChat>, String> =
    OptionKey::new(MoonshotChat(()), &["prompt_cache_key"]);

/// Which earlier turns' thinking the model keeps in context.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingKeep {
    /// Every turn's.
    All,
}

impl Supports<AnthropicReply> for MoonshotExt {
    const SECTION: &'static str = crate::providers::anthropic::wire::MESSAGES_API;
}

/// Moonshot's reply keys: its own on the OpenAI-format API, and Anthropic's
/// stop fields on the Messages API.
pub mod reply {
    use serde_json::Value;

    use super::{MoonshotChat, MoonshotExt};
    use crate::completion::{ExtraKey, On, Schema};
    use crate::providers::anthropic::extension::reply as anthropic;

    /// The first choice's own `usage`.
    pub const CHOICE_USAGE: ExtraKey<Schema<MoonshotChat>, Value> =
        ExtraKey::new(MoonshotChat(()), &["choices", "0", "usage"]);
    /// `usage.prompt_tokens_details`.
    pub const PROMPT_TOKENS_DETAILS: ExtraKey<Schema<MoonshotChat>, Value> =
        ExtraKey::new(MoonshotChat(()), &["usage", "prompt_tokens_details"]);
    /// Anthropic's [`STOP_REASON`](anthropic::STOP_REASON) on Moonshot.
    pub const STOP_REASON: ExtraKey<On<MoonshotExt>, String> = anthropic::STOP_REASON.on();
    /// Anthropic's [`STOP_SEQUENCE`](anthropic::STOP_SEQUENCE) on Moonshot.
    pub const STOP_SEQUENCE: ExtraKey<On<MoonshotExt>, String> = anthropic::STOP_SEQUENCE.on();
}

#[cfg(test)]
mod tests;
