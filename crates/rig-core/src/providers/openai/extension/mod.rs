//! OpenAI's typed request options and reply keys. [`OpenAiExt`] keys one
//! entry that serves both routes. Each key belongs to one schema, which
//! names the section it is sent from: [`OpenAiShared`] keys (`"*"`) go to
//! whichever route the request takes, [`OpenAiChat`] keys
//! (`"openai.chat"`) only to Chat Completions and [`OpenAiResponses`] keys
//! (`"openai.responses"`) only to the Responses route. Route keys are
//! declared in [`chat`] and [`responses`] and re-exported here, but for
//! `TOP_LOGPROBS`, which both routes take and which is reached only as
//! `chat::TOP_LOGPROBS` or `responses::TOP_LOGPROBS`. Another provider
//! speaking Chat Completions, such as Azure, implements
//! `Supports<OpenAiChat>` and sets the same keys with `.on::<P>()`. The
//! reply keys in [`reply`] read a reply the same way, by route.
//!
//! ```
//! use rig_core::completion::CompletionRequest;
//! use rig_core::providers::openai::extension::{self as openai, ReasoningSummary};
//!
//! let request = CompletionRequest::new("hi")
//!     .opt(openai::STORE, false)
//!     .opt(openai::REASONING_SUMMARY, ReasoningSummary::Auto);
//! # let _ = request;
//! ```

use crate::completion::{
    MapOptionKey, OptionKey, OptionSchema, ProviderExtension, SHARED, Schema, Supports,
};

pub mod chat;
pub mod responses;

pub use chat::{
    AUDIO, ApproximateLocation, AudioFormat, AudioOutput, CompletionTokensDetails,
    FREQUENCY_PENALTY, LOGIT_BIAS, LOGPROBS, MODALITIES, Modality, OpenAiChat, PREDICTION,
    PRESENCE_PENALTY, Prediction, PromptTokensDetails, SearchContextSize, UserLocation,
    WEB_SEARCH_OPTIONS, WebSearchOptions,
};
pub use responses::{
    ACCESS_PROGRAMS, AccessPrograms, BACKGROUND, CONTEXT_MANAGEMENT, CONVERSATION,
    ContextManagement, CyberAccess, INCLUDE, INPUT, Include, ItemPhase, MAX_TOOL_CALLS,
    OpenAiResponses, PROMPT_CACHE_COMPARISON, REASONING_CONTEXT, REASONING_MODE, REASONING_SUMMARY,
    ReasoningContext, ReasoningMode, ReasoningSummary, TRUNCATION, Truncation,
};

/// OpenAI's provider extension, keyed by
/// [`PROVIDER_NAME`](crate::providers::openai::PROVIDER_NAME).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OpenAiExt;

impl ProviderExtension for OpenAiExt {
    const PROVIDER: &'static str = crate::providers::openai::PROVIDER_NAME;
}

/// The keys both OpenAI routes take at the top level of the body.
#[derive(Clone, Copy, Debug)]
pub struct OpenAiShared(());

impl Supports<OpenAiShared> for OpenAiExt {
    const SECTION: &'static str = SHARED;
}

impl OptionSchema for OpenAiShared {
    type Provider = OpenAiExt;
}

pub(crate) const CHAT_API: &str = "openai.chat";
pub(crate) const RESPONSES_API: &str = "openai.responses";

impl Supports<OpenAiChat> for OpenAiExt {
    const SECTION: &'static str = CHAT_API;
}

impl OptionSchema for OpenAiChat {
    type Provider = OpenAiExt;
}

impl Supports<OpenAiResponses> for OpenAiExt {
    const SECTION: &'static str = RESPONSES_API;
}

impl OptionSchema for OpenAiResponses {
    type Provider = OpenAiExt;
}

/// `store`: whether the provider keeps the response. On Responses, `false`
/// also sends prior reasoning with its ciphertext instead of by reference.
pub const STORE: OptionKey<Schema<OpenAiShared>, bool> =
    OptionKey::new(OpenAiShared(()), &["store"]);
/// `metadata`: string pairs the provider keeps with the response.
pub const METADATA: MapOptionKey<Schema<OpenAiShared>, String, String> =
    MapOptionKey::new(OpenAiShared(()), &["metadata"]);
/// `prompt_cache_key`: the key the provider routes cached prompts by.
pub const PROMPT_CACHE_KEY: OptionKey<Schema<OpenAiShared>, String> =
    OptionKey::new(OpenAiShared(()), &["prompt_cache_key"]);
/// `safety_identifier`: a stable, hashed id of the end user.
pub const SAFETY_IDENTIFIER: OptionKey<Schema<OpenAiShared>, String> =
    OptionKey::new(OpenAiShared(()), &["safety_identifier"]);

/// The reply fields both OpenAI routes return. Azure reads them on both
/// as well.
#[derive(Clone, Copy, Debug)]
pub struct OpenAiReply(());

impl Supports<OpenAiReply> for OpenAiExt {
    const SECTION: &'static str = SHARED;
}

impl OptionSchema for OpenAiReply {
    type Provider = OpenAiExt;
}

/// The reply fields only a Responses reply carries. ChatGPT reads them
/// without taking OpenAI's Responses request keys.
#[derive(Clone, Copy, Debug)]
pub struct OpenAiResponsesReply(());

impl Supports<OpenAiResponsesReply> for OpenAiExt {
    const SECTION: &'static str = RESPONSES_API;
}

impl OptionSchema for OpenAiResponsesReply {
    type Provider = OpenAiExt;
}

/// OpenAI's reply keys, read with
/// [`CompletionResponse::extra`](crate::completion::CompletionResponse::extra).
/// A key of one route reads `None` on a reply of the other.
pub mod reply {
    use serde::Deserialize;
    use serde_json::Value;

    use super::{
        CompletionTokensDetails, ItemPhase, OpenAiChat, OpenAiReply, OpenAiResponsesReply,
        PromptTokensDetails,
    };
    use crate::completion::{ExtraKey, Schema};

    /// `service_tier`: the tier that served the request.
    pub const SERVICE_TIER: ExtraKey<Schema<OpenAiReply>, String> =
        ExtraKey::new(OpenAiReply(()), &["service_tier"]);
    /// `system_fingerprint` on Chat: the backend configuration's
    /// fingerprint.
    pub const SYSTEM_FINGERPRINT: ExtraKey<Schema<OpenAiChat>, String> =
        ExtraKey::new(OpenAiChat(()), &["system_fingerprint"]);
    /// `usage.prompt_tokens_details` on Chat.
    pub const PROMPT_TOKENS_DETAILS: ExtraKey<Schema<OpenAiChat>, PromptTokensDetails> =
        ExtraKey::new(OpenAiChat(()), &["usage", "prompt_tokens_details"]);
    /// `usage.completion_tokens_details` on Chat.
    pub const COMPLETION_TOKENS_DETAILS: ExtraKey<Schema<OpenAiChat>, CompletionTokensDetails> =
        ExtraKey::new(OpenAiChat(()), &["usage", "completion_tokens_details"]);
    /// The first choice's `message.annotations` on Chat, such as URL
    /// citations.
    pub const ANNOTATIONS: ExtraKey<Schema<OpenAiChat>, Vec<Value>> =
        ExtraKey::new(OpenAiChat(()), &["choices", "0", "message", "annotations"]);
    /// `reasoning.effort` on Responses: the effort the model used.
    pub const REASONING_EFFORT: ExtraKey<Schema<OpenAiResponsesReply>, String> =
        ExtraKey::new(OpenAiResponsesReply(()), &["reasoning", "effort"]);
    /// `reasoning.summary` on Responses: `auto`, `concise` or `detailed`.
    pub const REASONING_SUMMARY: ExtraKey<Schema<OpenAiResponsesReply>, String> =
        ExtraKey::new(OpenAiResponsesReply(()), &["reasoning", "summary"]);
    /// `reasoning.mode` on Responses: `standard` or `pro`.
    pub const REASONING_MODE: ExtraKey<Schema<OpenAiResponsesReply>, String> =
        ExtraKey::new(OpenAiResponsesReply(()), &["reasoning", "mode"]);
    /// `reasoning.context` on Responses: `auto`, `all_turns` or
    /// `current_turn`.
    pub const REASONING_CONTEXT: ExtraKey<Schema<OpenAiResponsesReply>, String> =
        ExtraKey::new(OpenAiResponsesReply(()), &["reasoning", "context"]);
    /// `prompt_cache_retention` on Responses: `in_memory` or `24h`.
    pub const PROMPT_CACHE_RETENTION: ExtraKey<Schema<OpenAiResponsesReply>, String> =
        ExtraKey::new(OpenAiResponsesReply(()), &["prompt_cache_retention"]);
    /// `incomplete_details.reason` on Responses, such as
    /// `max_output_tokens`.
    pub const INCOMPLETE_REASON: ExtraKey<Schema<OpenAiResponsesReply>, String> =
        ExtraKey::new(OpenAiResponsesReply(()), &["incomplete_details", "reason"]);
    /// `billing.payer` on a unary Responses reply: who pays for it.
    pub const BILLING_PAYER: ExtraKey<Schema<OpenAiResponsesReply>, String> =
        ExtraKey::new(OpenAiResponsesReply(()), &["billing", "payer"]);
    /// The `phase` of each `message` item in `output` on Responses, in
    /// order; `None` when the output holds no message.
    pub const PHASES: ExtraKey<Schema<OpenAiResponsesReply>, Vec<ItemPhase>> =
        ExtraKey::with_codec(OpenAiResponsesReply(()), &["output"], phases);

    fn phases(output: &Value) -> Result<Option<Vec<ItemPhase>>, serde_json::Error> {
        let Some(items) = output.as_array() else {
            return Err(serde::de::Error::invalid_type(
                serde::de::Unexpected::Other("a value other than a list"),
                &"a list of output items",
            ));
        };
        let phases = items
            .iter()
            .filter(|item| item.get("type").and_then(Value::as_str) == Some("message"))
            .map(ItemPhase::deserialize)
            .collect::<Result<Vec<_>, _>>()?;
        Ok((!phases.is_empty()).then_some(phases))
    }
}

#[cfg(test)]
mod tests;
