//! MiniMax's typed request options and reply keys. One entry serves its
//! OpenAI-format API
//! (<https://platform.minimax.io/docs/api-reference/text-openai-api>) and its
//! Anthropic-format Messages API; each key goes only to its route.
//!
//! ```
//! use rig_core::completion::CompletionRequest;
//! use rig_core::providers::minimax::extension as minimax;
//!
//! let request = CompletionRequest::new("hi").opt(minimax::REASONING_SPLIT, true);
//! # let _ = request;
//! ```

use crate::completion::{OptionKey, OptionSchema, ProviderExtension, Schema, Supports};
use crate::providers::anthropic::extension::AnthropicReply;

/// MiniMax's extension marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MiniMaxExt;

impl ProviderExtension for MiniMaxExt {
    const PROVIDER: &'static str = super::PROVIDER_NAME;
}

/// The keys MiniMax's OpenAI-format API takes.
#[derive(Clone, Copy, Debug)]
pub struct MiniMaxChat(());

impl Supports<MiniMaxChat> for MiniMaxExt {
    const SECTION: &'static str = crate::providers::openai::extension::CHAT_API;
}

impl OptionSchema for MiniMaxChat {
    type Provider = MiniMaxExt;
}

/// The keys MiniMax's Messages API takes.
#[derive(Clone, Copy, Debug)]
pub struct MiniMaxMessages(());

impl Supports<MiniMaxMessages> for MiniMaxExt {
    const SECTION: &'static str = crate::providers::anthropic::wire::MESSAGES_API;
}

impl OptionSchema for MiniMaxMessages {
    type Provider = MiniMaxExt;
}

/// `reasoning_split`: whether the reasoning comes back in
/// `reasoning_details` rather than in `<think>` tags in the content.
pub const REASONING_SPLIT: OptionKey<Schema<MiniMaxChat>, bool> =
    OptionKey::new(MiniMaxChat(()), &["reasoning_split"]);
/// `metadata.user_id`: an opaque id of the end user.
pub const METADATA_USER_ID: OptionKey<Schema<MiniMaxMessages>, String> =
    OptionKey::new(MiniMaxMessages(()), &["metadata", "user_id"]);

impl Supports<AnthropicReply> for MiniMaxExt {
    const SECTION: &'static str = crate::providers::anthropic::wire::MESSAGES_API;
}

/// MiniMax's reply keys: its own on the OpenAI-format API, and Anthropic's
/// stop fields on the Messages API.
pub mod reply {
    use serde_json::Value;

    use super::{MiniMaxChat, MiniMaxExt};
    use crate::completion::{ExtraKey, On, Schema};
    use crate::providers::anthropic::extension::reply as anthropic;

    /// The first choice's `message.reasoning_details`: the reasoning, split
    /// from the content.
    pub const REASONING_DETAILS: ExtraKey<Schema<MiniMaxChat>, Vec<Value>> = ExtraKey::new(
        MiniMaxChat(()),
        &["choices", "0", "message", "reasoning_details"],
    );
    /// `base_resp`: MiniMax's status envelope.
    pub const BASE_RESP: ExtraKey<Schema<MiniMaxChat>, Value> =
        ExtraKey::new(MiniMaxChat(()), &["base_resp"]);
    /// Anthropic's [`STOP_REASON`](anthropic::STOP_REASON) on MiniMax.
    pub const STOP_REASON: ExtraKey<On<MiniMaxExt>, String> = anthropic::STOP_REASON.on();
    /// Anthropic's [`STOP_SEQUENCE`](anthropic::STOP_SEQUENCE) on MiniMax.
    pub const STOP_SEQUENCE: ExtraKey<On<MiniMaxExt>, String> = anthropic::STOP_SEQUENCE.on();
}

#[cfg(test)]
mod tests;
