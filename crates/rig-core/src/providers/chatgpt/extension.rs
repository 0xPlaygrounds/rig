//! ChatGPT's typed request options and reply keys, keyed by
//! [`PROVIDER_NAME`](crate::providers::chatgpt::PROVIDER_NAME). The backend
//! speaks only the Responses format, so its keys go to the
//! `"openai.responses"` section. An `openai` entry is not read here. The
//! backend stores nothing, so there is no `store` key: the wire always
//! sends `false`.
//!
//! ```
//! use rig_core::completion::CompletionRequest;
//! use rig_core::providers::chatgpt::extension as chatgpt;
//!
//! let request = CompletionRequest::new("hi").opt(chatgpt::PROMPT_CACHE_KEY, "conversation-1");
//! # let _ = request;
//! ```

use crate::completion::{
    MapOptionKey, OptionKey, OptionSchema, ProviderExtension, Schema, Supports,
};
use crate::providers::openai::extension::{
    AccessPrograms, OpenAiReply, OpenAiResponsesReply, RESPONSES_API,
};

/// ChatGPT's provider extension.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChatGptExt;

impl ProviderExtension for ChatGptExt {
    const PROVIDER: &'static str = crate::providers::chatgpt::PROVIDER_NAME;
}

/// The keys the ChatGPT backend takes at the top level of a Responses
/// body.
#[derive(Clone, Copy, Debug)]
pub struct ChatGptResponses(());

impl Supports<ChatGptResponses> for ChatGptExt {
    const SECTION: &'static str = RESPONSES_API;
}

impl OptionSchema for ChatGptResponses {
    type Provider = ChatGptExt;
}

/// `prompt_cache_key`: the key the backend routes cached prompts by. A
/// stable one, such as a conversation id, keeps a conversation's cache.
pub const PROMPT_CACHE_KEY: OptionKey<Schema<ChatGptResponses>, String> =
    OptionKey::new(ChatGptResponses(()), &["prompt_cache_key"]);
/// `client_metadata`: string pairs describing the client.
pub const CLIENT_METADATA: MapOptionKey<Schema<ChatGptResponses>, String, String> =
    MapOptionKey::new(ChatGptResponses(()), &["client_metadata"]);
/// `access_programs`: the access programs the request runs under.
pub const ACCESS_PROGRAMS: OptionKey<Schema<ChatGptResponses>, AccessPrograms> =
    OptionKey::new(ChatGptResponses(()), &["access_programs"]);

impl Supports<OpenAiReply> for ChatGptExt {
    const SECTION: &'static str = RESPONSES_API;
}

impl Supports<OpenAiResponsesReply> for ChatGptExt {
    const SECTION: &'static str = RESPONSES_API;
}

/// ChatGPT's reply keys: OpenAI's Responses ones bound to [`ChatGptExt`],
/// read from the terminal response object of its event stream.
pub mod reply {
    use super::ChatGptExt;
    use crate::completion::{ExtraKey, On};
    use crate::providers::openai::extension::ItemPhase;
    use crate::providers::openai::extension::reply as openai;

    /// OpenAI's [`SERVICE_TIER`](openai::SERVICE_TIER) on ChatGPT.
    pub const SERVICE_TIER: ExtraKey<On<ChatGptExt>, String> = openai::SERVICE_TIER.on();
    /// OpenAI's [`REASONING_EFFORT`](openai::REASONING_EFFORT) on ChatGPT.
    pub const REASONING_EFFORT: ExtraKey<On<ChatGptExt>, String> = openai::REASONING_EFFORT.on();
    /// OpenAI's [`REASONING_SUMMARY`](openai::REASONING_SUMMARY) on ChatGPT.
    pub const REASONING_SUMMARY: ExtraKey<On<ChatGptExt>, String> = openai::REASONING_SUMMARY.on();
    /// OpenAI's [`REASONING_MODE`](openai::REASONING_MODE) on ChatGPT.
    pub const REASONING_MODE: ExtraKey<On<ChatGptExt>, String> = openai::REASONING_MODE.on();
    /// OpenAI's [`REASONING_CONTEXT`](openai::REASONING_CONTEXT) on ChatGPT.
    pub const REASONING_CONTEXT: ExtraKey<On<ChatGptExt>, String> = openai::REASONING_CONTEXT.on();
    /// OpenAI's [`PROMPT_CACHE_RETENTION`](openai::PROMPT_CACHE_RETENTION)
    /// on ChatGPT; the backend keeps prompts for `24h`.
    pub const PROMPT_CACHE_RETENTION: ExtraKey<On<ChatGptExt>, String> =
        openai::PROMPT_CACHE_RETENTION.on();
    /// OpenAI's [`INCOMPLETE_REASON`](openai::INCOMPLETE_REASON) on ChatGPT.
    pub const INCOMPLETE_REASON: ExtraKey<On<ChatGptExt>, String> = openai::INCOMPLETE_REASON.on();
    /// OpenAI's [`PHASES`](openai::PHASES) on ChatGPT, read from the items
    /// the stream finished.
    pub const PHASES: ExtraKey<On<ChatGptExt>, Vec<ItemPhase>> = openai::PHASES.on();
}

#[cfg(test)]
mod tests;
