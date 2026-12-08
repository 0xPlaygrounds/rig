//! Z.AI's typed request options and reply extras. One entry serves its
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

use serde_json::Value;

use crate::completion::provider_options::reply_field;
use crate::completion::{Opt, OptionSchema, ProviderExtension, ReplyExtras, Supports};
use crate::message::Api;
use crate::providers::anthropic::extension::MessagesStop;

/// Z.AI's extension marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZaiExt;

impl ProviderExtension for ZaiExt {
    const PROVIDER: &'static str = super::PROVIDER_NAME;
    type Extras = ZaiExtras;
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

/// Z.AI's reply fields. Each is `None` when the reply lacks it.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ZaiExtras {
    /// The request's id. OpenAI-format API only.
    pub request_id: Option<String>,
    /// `stop_reason`, verbatim. Messages route.
    pub stop_reason: Option<String>,
    /// `stop_sequence`: the stop sequence the turn ended on. Messages route.
    pub stop_sequence: Option<String>,
}

impl ReplyExtras for ZaiExtras {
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
            request_id: reply_field(raw, "/request_id")?,
            ..Self::default()
        })
    }
}

#[cfg(test)]
mod tests;
