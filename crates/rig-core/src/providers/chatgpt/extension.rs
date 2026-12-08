//! ChatGPT's typed request options and reply extras, keyed by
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

use serde_json::Value;

use crate::completion::{MapOpt, Opt, OptionSchema, ProviderExtension, ReplyExtras, Supports};
use crate::message::Api;
use crate::providers::openai::extension::{AccessPrograms, Envelope, ItemPhase};

/// ChatGPT's provider extension.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChatGptExt;

impl ProviderExtension for ChatGptExt {
    const PROVIDER: &'static str = crate::providers::chatgpt::PROVIDER_NAME;
    type Extras = ChatGptExtras;
}

/// The keys the ChatGPT backend takes at the top level of a Responses
/// body.
#[derive(Clone, Copy, Debug)]
pub struct ChatGptResponses(());

impl Supports<ChatGptResponses> for ChatGptExt {
    const SECTION: &'static str = "openai.responses";
}

impl OptionSchema for ChatGptResponses {
    type Provider = ChatGptExt;
}

/// `prompt_cache_key`: the key the backend routes cached prompts by. A
/// stable one, such as a conversation id, keeps a conversation's cache.
pub const PROMPT_CACHE_KEY: Opt<ChatGptResponses, String> =
    Opt::new(ChatGptResponses(()), &["prompt_cache_key"]);
/// `client_metadata`: string pairs describing the client.
pub const CLIENT_METADATA: MapOpt<ChatGptResponses, String, String> =
    MapOpt::new(ChatGptResponses(()), &["client_metadata"]);
/// `access_programs`: the access programs the request runs under.
pub const ACCESS_PROGRAMS: Opt<ChatGptResponses, AccessPrograms> =
    Opt::new(ChatGptResponses(()), &["access_programs"]);

/// The typed view of a ChatGPT reply: the terminal response object of its
/// event stream. A field the reply does not carry is `None`.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ChatGptExtras {
    /// `/service_tier`: the tier that served the request.
    pub service_tier: Option<String>,
    /// `/reasoning/effort`: the effort the model used.
    pub reasoning_effort: Option<String>,
    /// `/reasoning/summary`: `auto`, `concise` or `detailed`.
    pub reasoning_summary: Option<String>,
    /// `/reasoning/mode`: `standard` or `pro`.
    pub reasoning_mode: Option<String>,
    /// `/reasoning/context`: `auto`, `all_turns` or `current_turn`.
    pub reasoning_context: Option<String>,
    /// `/prompt_cache_retention`: the backend keeps prompts for `24h`.
    pub prompt_cache_retention: Option<String>,
    /// `/incomplete_details/reason`, such as `max_output_tokens`.
    pub incomplete_reason: Option<String>,
    /// The `phase` of each `message` item in `/output`, which the reply's
    /// `raw` rebuilds from the items the stream finished; `None` when the
    /// output holds no message.
    pub phases: Option<Vec<ItemPhase>>,
}

impl ReplyExtras for ChatGptExtras {
    fn from_reply(_api: &Api, raw: &Value) -> Result<Self, serde_json::Error> {
        let envelope = Envelope::from_reply(raw)?;
        Ok(Self {
            service_tier: envelope.service_tier,
            reasoning_effort: envelope.reasoning_effort,
            reasoning_summary: envelope.reasoning_summary,
            reasoning_mode: envelope.reasoning_mode,
            reasoning_context: envelope.reasoning_context,
            prompt_cache_retention: envelope.prompt_cache_retention,
            incomplete_reason: envelope.incomplete_reason,
            phases: envelope.phases,
        })
    }
}

#[cfg(test)]
mod tests;
