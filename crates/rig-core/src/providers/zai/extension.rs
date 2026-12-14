//! Z.AI's typed request options and reply keys. One entry serves its
//! OpenAI-format API (<https://docs.z.ai/api-reference/llm/chat-completion>)
//! and its Anthropic-format Messages API, which takes no Z.AI field of its
//! own.
//!
//! ```
//! use rig_core::completion::CompletionRequest;
//! use rig_core::providers::zai::extension as zai;
//!
//! let request = CompletionRequest::new("hi").opt(zai::USER_ID, "user-1");
//! # let _ = request;
//! ```

use crate::completion::{Opt, OptionSchema, ProviderExtension, Supports};
use crate::providers::anthropic::extension::AnthropicReply;

/// Z.AI's extension marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZaiExt;

impl ProviderExtension for ZaiExt {
    const PROVIDER: &'static str = super::PROVIDER_NAME;
}

/// The keys Z.AI's OpenAI-format API takes; the Messages API takes none of
/// them.
#[derive(Clone, Copy, Debug)]
pub struct ZaiChat(());

impl Supports<ZaiChat> for ZaiExt {
    const SECTION: &'static str = "openai.chat";
}

impl OptionSchema for ZaiChat {
    type Provider = ZaiExt;
}

/// `do_sample`: whether to sample; `false` decodes greedily.
pub const DO_SAMPLE: Opt<ZaiChat, bool> = Opt::new(ZaiChat(()), &["do_sample"]);
/// `request_id`: the caller's id for the request.
pub const REQUEST_ID: Opt<ZaiChat, String> = Opt::new(ZaiChat(()), &["request_id"]);
/// `user_id`: a stable id of the end user.
pub const USER_ID: Opt<ZaiChat, String> = Opt::new(ZaiChat(()), &["user_id"]);
/// `thinking.clear_thinking`: whether earlier turns' thinking is dropped
/// from context, sent beside the thinking type the generation options map.
pub const CLEAR_THINKING: Opt<ZaiChat, bool> =
    Opt::new(ZaiChat(()), &["thinking", "clear_thinking"]);

impl Supports<AnthropicReply> for ZaiExt {
    const SECTION: &'static str = "anthropic.messages";
}

/// Z.AI's reply keys: Anthropic's stop fields on the Messages API, and its
/// own on the OpenAI-format API.
pub mod reply {
    use super::{ZaiChat, ZaiExt};
    use crate::completion::{Extra, ExtraKey, On};
    use crate::providers::anthropic::extension::reply as anthropic;

    /// `request_id`: the request's id.
    pub const REQUEST_ID: Extra<ZaiChat, String> = Extra::new(ZaiChat(()), &["request_id"]);
    /// Anthropic's [`STOP_REASON`](anthropic::STOP_REASON) on Z.AI.
    pub const STOP_REASON: ExtraKey<On<ZaiExt>, String> = anthropic::STOP_REASON.on();
    /// Anthropic's [`STOP_SEQUENCE`](anthropic::STOP_SEQUENCE) on Z.AI.
    pub const STOP_SEQUENCE: ExtraKey<On<ZaiExt>, String> = anthropic::STOP_SEQUENCE.on();
}

#[cfg(test)]
mod tests;
