//! OpenAI's typed request options and reply extras. [`OpenAiExt`] keys one
//! entry that serves both routes. Each key belongs to one schema, which
//! names the section it is sent from: [`OpenAiShared`] keys (`"*"`) go to
//! whichever route the request takes, [`OpenAiChat`] keys
//! (`"openai.chat"`) only to Chat Completions and [`OpenAiResponses`] keys
//! (`"openai.responses"`) only to the Responses route. Route keys are
//! declared in [`chat`] and [`responses`] and re-exported here, but for
//! `TOP_LOGPROBS`, which both routes take and which is reached only as
//! `chat::TOP_LOGPROBS` or `responses::TOP_LOGPROBS`. Another provider
//! speaking Chat Completions, such as Azure, implements
//! `Supports<OpenAiChat>` and sets the same keys with `.on::<P>()`.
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

use serde_json::Value;

use crate::completion::provider_options::reply_field;
use crate::completion::{
    MapOpt, Opt, OptionSchema, ProviderExtension, ReplyExtras, SHARED, Supports,
};
use crate::message::Api;

pub mod chat;
pub mod responses;

pub use chat::{
    AUDIO, ApproximateLocation, AudioFormat, AudioOutput, CompletionTokensDetails,
    FREQUENCY_PENALTY, LOGIT_BIAS, LOGPROBS, MODALITIES, Modality, OpenAiChat, PREDICTION,
    PRESENCE_PENALTY, Prediction, PromptTokensDetails, SearchContextSize, UserLocation,
    WEB_SEARCH_OPTIONS, WebSearchOptions,
};
pub(crate) use responses::Envelope;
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
    type Extras = OpenAiExtras;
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

impl Supports<OpenAiChat> for OpenAiExt {
    const SECTION: &'static str = "openai.chat";
}

impl OptionSchema for OpenAiChat {
    type Provider = OpenAiExt;
}

impl Supports<OpenAiResponses> for OpenAiExt {
    const SECTION: &'static str = "openai.responses";
}

impl OptionSchema for OpenAiResponses {
    type Provider = OpenAiExt;
}

/// `store`: whether the provider keeps the response. On Responses, `false`
/// also sends prior reasoning with its ciphertext instead of by reference.
pub const STORE: Opt<OpenAiShared, bool> = Opt::new(OpenAiShared(()), &["store"]);
/// `metadata`: string pairs the provider keeps with the response.
pub const METADATA: MapOpt<OpenAiShared, String, String> =
    MapOpt::new(OpenAiShared(()), &["metadata"]);
/// `prompt_cache_key`: the key the provider routes cached prompts by.
pub const PROMPT_CACHE_KEY: Opt<OpenAiShared, String> =
    Opt::new(OpenAiShared(()), &["prompt_cache_key"]);
/// `safety_identifier`: a stable, hashed id of the end user.
pub const SAFETY_IDENTIFIER: Opt<OpenAiShared, String> =
    Opt::new(OpenAiShared(()), &["safety_identifier"]);

/// The typed view of an OpenAI reply. A field the reply does not carry,
/// including one only the other route returns, is `None`.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OpenAiExtras {
    /// `/service_tier`: the tier that served the request, on both routes.
    pub service_tier: Option<String>,
    /// `/reasoning/effort` on Responses: the effort the model used.
    pub reasoning_effort: Option<String>,
    /// `/reasoning/summary` on Responses: `auto`, `concise` or `detailed`.
    pub reasoning_summary: Option<String>,
    /// `/reasoning/mode` on Responses: `standard` or `pro`.
    pub reasoning_mode: Option<String>,
    /// `/reasoning/context` on Responses: `auto`, `all_turns` or
    /// `current_turn`.
    pub reasoning_context: Option<String>,
    /// `/prompt_cache_retention` on Responses: `in_memory` or `24h`.
    pub prompt_cache_retention: Option<String>,
    /// `/incomplete_details/reason` on Responses, such as
    /// `max_output_tokens`.
    pub incomplete_reason: Option<String>,
    /// The `phase` of each `message` item in `/output` on Responses, in
    /// order; `None` when the output holds no message.
    pub phases: Option<Vec<ItemPhase>>,
    /// `/billing/payer` on a unary Responses reply: who pays for it.
    pub billing_payer: Option<String>,
    /// `/system_fingerprint` on Chat: the backend configuration's
    /// fingerprint.
    pub system_fingerprint: Option<String>,
    /// `/usage/prompt_tokens_details` on Chat.
    pub prompt_tokens_details: Option<PromptTokensDetails>,
    /// `/usage/completion_tokens_details` on Chat.
    pub completion_tokens_details: Option<CompletionTokensDetails>,
    /// `/choices/0/message/annotations` on Chat, such as URL citations.
    pub annotations: Option<Vec<Value>>,
}

impl ReplyExtras for OpenAiExtras {
    fn from_reply(api: &Api, raw: &Value) -> Result<Self, serde_json::Error> {
        if api.as_str() == "openai.chat" {
            return Ok(Self {
                service_tier: reply_field(raw, "/service_tier")?,
                system_fingerprint: reply_field(raw, "/system_fingerprint")?,
                prompt_tokens_details: reply_field(raw, "/usage/prompt_tokens_details")?,
                completion_tokens_details: reply_field(raw, "/usage/completion_tokens_details")?,
                annotations: reply_field(raw, "/choices/0/message/annotations")?,
                ..Self::default()
            });
        }
        let envelope = responses::Envelope::from_reply(raw)?;
        Ok(Self {
            service_tier: envelope.service_tier,
            reasoning_effort: envelope.reasoning_effort,
            reasoning_summary: envelope.reasoning_summary,
            reasoning_mode: envelope.reasoning_mode,
            reasoning_context: envelope.reasoning_context,
            prompt_cache_retention: envelope.prompt_cache_retention,
            incomplete_reason: envelope.incomplete_reason,
            phases: envelope.phases,
            billing_payer: reply_field(raw, "/billing/payer")?,
            ..Self::default()
        })
    }
}

#[cfg(test)]
mod tests;
