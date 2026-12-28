//! Xiaomi MiMo's typed reply keys on its OpenAI-format and Messages APIs.
//! MiMo has no typed request option: its web search is a server tool,
//! declared in `additional_params.tools`.
//!
//! ```
//! use rig_core::completion::CompletionResponse;
//! use rig_core::providers::xiaomimimo::extension::reply;
//!
//! fn annotations(response: &CompletionResponse) -> usize {
//!     response
//!         .extra(reply::ANNOTATIONS)
//!         .ok()
//!         .flatten()
//!         .map_or(0, |annotations| annotations.len())
//! }
//! # let _ = annotations;
//! ```

use crate::completion::{ProviderExtension, Supports};
use crate::providers::anthropic::extension::AnthropicReply;

crate::completion::provider_options::provider_extension! {
    /// Xiaomi MiMo's extension marker.
    XiaomiMimoExt = super::PROVIDER_NAME;
    /// The reply fields of MiMo's OpenAI-format API.
    CHAT: XiaomiMimoChat = crate::providers::openai::extension::CHAT_API;
}

impl Supports<AnthropicReply> for XiaomiMimoExt {
    const SECTION: &'static str = crate::providers::anthropic::wire::MESSAGES_API;
}

/// Xiaomi MiMo's reply keys: its own on the OpenAI-format API, and
/// Anthropic's stop fields on the Messages API.
pub mod reply {
    use serde_json::Value;

    use super::{XiaomiMimoChat, XiaomiMimoExt};
    use crate::completion::{ExtraKey, On, Schema};
    use crate::providers::anthropic::extension::reply as anthropic;

    /// The first choice's `message.annotations`, such as web-search
    /// citations.
    pub const ANNOTATIONS: ExtraKey<Schema<XiaomiMimoChat>, Vec<Value>> =
        super::CHAT.extra(&["choices", "0", "message", "annotations"]);
    /// Anthropic's [`STOP_REASON`](anthropic::STOP_REASON) on Xiaomi MiMo.
    pub const STOP_REASON: ExtraKey<On<XiaomiMimoExt>, String> = anthropic::STOP_REASON.on();
    /// Anthropic's [`STOP_SEQUENCE`](anthropic::STOP_SEQUENCE) on Xiaomi
    /// MiMo.
    pub const STOP_SEQUENCE: ExtraKey<On<XiaomiMimoExt>, String> = anthropic::STOP_SEQUENCE.on();
}

#[cfg(test)]
mod tests;
