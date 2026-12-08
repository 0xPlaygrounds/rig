//! MiniMax's typed request options and reply extras. One entry serves its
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

use serde_json::Value;

use crate::completion::provider_options::reply_field;
use crate::completion::{Opt, OptionSchema, ProviderExtension, ReplyExtras, Supports};
use crate::message::Api;
use crate::providers::anthropic::extension::MessagesStop;

/// MiniMax's extension marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MiniMaxExt;

impl ProviderExtension for MiniMaxExt {
    const PROVIDER: &'static str = super::PROVIDER_NAME;
    type Extras = MiniMaxExtras;
}

/// The keys MiniMax's OpenAI-format API takes.
#[derive(Clone, Copy, Debug)]
pub struct MiniMaxChat(());

impl Supports<MiniMaxChat> for MiniMaxExt {
    const SECTION: &'static str = "openai.chat";
}

impl OptionSchema for MiniMaxChat {
    type Provider = MiniMaxExt;
}

/// The keys MiniMax's Messages API takes.
#[derive(Clone, Copy, Debug)]
pub struct MiniMaxMessages(());

impl Supports<MiniMaxMessages> for MiniMaxExt {
    const SECTION: &'static str = "anthropic.messages";
}

impl OptionSchema for MiniMaxMessages {
    type Provider = MiniMaxExt;
}

/// `reasoning_split`: whether the reasoning comes back in
/// `reasoning_details` rather than in `<think>` tags in the content.
pub const REASONING_SPLIT: Opt<MiniMaxChat, bool> = Opt::new(MiniMaxChat(()), &["reasoning_split"]);
/// `metadata.user_id`: an opaque id of the end user.
pub const METADATA_USER_ID: Opt<MiniMaxMessages, String> =
    Opt::new(MiniMaxMessages(()), &["metadata", "user_id"]);

/// MiniMax's reply fields. Each is `None` when the reply lacks it.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MiniMaxExtras {
    /// The first choice's reasoning, split from the content. OpenAI-format
    /// API only.
    pub reasoning_details: Option<Vec<Value>>,
    /// MiniMax's status envelope. OpenAI-format API only.
    pub base_resp: Option<Value>,
    /// `stop_reason`, verbatim. Messages route.
    pub stop_reason: Option<String>,
    /// `stop_sequence`: the stop sequence the turn ended on. Messages route.
    pub stop_sequence: Option<String>,
}

impl ReplyExtras for MiniMaxExtras {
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
            reasoning_details: reply_field(raw, "/choices/0/message/reasoning_details")?,
            base_resp: reply_field(raw, "/base_resp")?,
            ..Self::default()
        })
    }
}

#[cfg(test)]
mod tests;
