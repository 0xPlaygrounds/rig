//! Azure OpenAI's typed request options and reply keys, on Chat
//! Completions: OpenAI's Chat keys, re-exported here bound to
//! [`AzureExt`], and Azure's own data sources. Its reply keys are in
//! [`reply`].
//!
//! ```
//! use rig_core::completion::CompletionRequest;
//! use rig_core::providers::azure::extension as azure;
//!
//! let request = CompletionRequest::new("hi")
//!     .opt(azure::LOGPROBS, true)
//!     .opt(azure::TOP_LOGPROBS, 2);
//! # let _ = request;
//! ```

use serde_json::Value;

use crate::completion::{
    MapOptionKey, On, OptionKey, OptionSchema, ProviderExtension, SHARED, Schema, Supports,
};
use crate::providers::openai::extension::{
    self as openai, AudioOutput, Modality, OpenAiChat, OpenAiReply, Prediction, WebSearchOptions,
};

/// Azure OpenAI's extension marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AzureExt;

impl ProviderExtension for AzureExt {
    const PROVIDER: &'static str = super::PROVIDER_NAME;
}

impl Supports<OpenAiChat> for AzureExt {
    const SECTION: &'static str = openai::CHAT_API;
}

/// The Chat Completions keys only Azure takes.
#[derive(Clone, Copy, Debug)]
pub struct AzureChat(());
const CHAT: Schema<AzureChat> = Schema::new(AzureChat(()));

impl Supports<AzureChat> for AzureExt {
    const SECTION: &'static str = openai::CHAT_API;
}

impl OptionSchema for AzureChat {
    type Provider = AzureExt;
}

/// OpenAI's [`LOGIT_BIAS`](openai::LOGIT_BIAS) on Azure.
pub const LOGIT_BIAS: MapOptionKey<On<AzureExt>, u32, i32> = openai::LOGIT_BIAS.on();
/// OpenAI's [`PREDICTION`](openai::PREDICTION) on Azure.
pub const PREDICTION: OptionKey<On<AzureExt>, Prediction> = openai::PREDICTION.on();
/// OpenAI's [`LOGPROBS`](openai::LOGPROBS) on Azure.
pub const LOGPROBS: OptionKey<On<AzureExt>, bool> = openai::LOGPROBS.on();
/// OpenAI's [`chat::TOP_LOGPROBS`](openai::chat::TOP_LOGPROBS) on Azure.
pub const TOP_LOGPROBS: OptionKey<On<AzureExt>, u8> = openai::chat::TOP_LOGPROBS.on();
/// OpenAI's [`FREQUENCY_PENALTY`](openai::FREQUENCY_PENALTY) on Azure.
pub const FREQUENCY_PENALTY: OptionKey<On<AzureExt>, f64> = openai::FREQUENCY_PENALTY.on();
/// OpenAI's [`PRESENCE_PENALTY`](openai::PRESENCE_PENALTY) on Azure.
pub const PRESENCE_PENALTY: OptionKey<On<AzureExt>, f64> = openai::PRESENCE_PENALTY.on();
/// OpenAI's [`MODALITIES`](openai::MODALITIES) on Azure.
pub const MODALITIES: OptionKey<On<AzureExt>, Vec<Modality>> = openai::MODALITIES.on();
/// OpenAI's [`AUDIO`](openai::AUDIO) on Azure.
pub const AUDIO: OptionKey<On<AzureExt>, AudioOutput> = openai::AUDIO.on();
/// OpenAI's [`WEB_SEARCH_OPTIONS`](openai::WEB_SEARCH_OPTIONS) on Azure.
pub const WEB_SEARCH_OPTIONS: OptionKey<On<AzureExt>, WebSearchOptions> =
    openai::WEB_SEARCH_OPTIONS.on();

/// `data_sources`: the data sources the model answers from
/// (<https://learn.microsoft.com/en-us/azure/ai-foundry/openai/references/on-your-data>),
/// each sent as given.
pub const DATA_SOURCES: OptionKey<Schema<AzureChat>, Vec<Value>> = CHAT.option(&["data_sources"]);

impl Supports<OpenAiReply> for AzureExt {
    const SECTION: &'static str = SHARED;
}

/// Azure OpenAI's reply keys: OpenAI's bound to [`AzureExt`], and Azure's
/// content filter verdicts. [`SERVICE_TIER`](reply::SERVICE_TIER) reads on
/// Chat and Responses replies; the others read on Chat alone.
pub mod reply {
    use serde_json::Value;

    use super::{AzureChat, AzureExt, CHAT};
    use crate::completion::{ExtraKey, On, Schema};
    use crate::providers::openai::extension::reply as openai;
    use crate::providers::openai::extension::{CompletionTokensDetails, PromptTokensDetails};

    /// OpenAI's [`SERVICE_TIER`](openai::SERVICE_TIER) on Azure.
    pub const SERVICE_TIER: ExtraKey<On<AzureExt>, String> = openai::SERVICE_TIER.on();
    /// OpenAI's [`SYSTEM_FINGERPRINT`](openai::SYSTEM_FINGERPRINT) on Azure.
    pub const SYSTEM_FINGERPRINT: ExtraKey<On<AzureExt>, String> = openai::SYSTEM_FINGERPRINT.on();
    /// OpenAI's [`PROMPT_TOKENS_DETAILS`](openai::PROMPT_TOKENS_DETAILS) on
    /// Azure.
    pub const PROMPT_TOKENS_DETAILS: ExtraKey<On<AzureExt>, PromptTokensDetails> =
        openai::PROMPT_TOKENS_DETAILS.on();
    /// OpenAI's [`COMPLETION_TOKENS_DETAILS`](openai::COMPLETION_TOKENS_DETAILS)
    /// on Azure.
    pub const COMPLETION_TOKENS_DETAILS: ExtraKey<On<AzureExt>, CompletionTokensDetails> =
        openai::COMPLETION_TOKENS_DETAILS.on();
    /// `prompt_filter_results`: the content filter's verdicts on the
    /// prompt, one per prompt.
    pub const PROMPT_FILTER_RESULTS: ExtraKey<Schema<AzureChat>, Vec<Value>> =
        CHAT.extra(&["prompt_filter_results"]);
    /// The first choice's `content_filter_results`: the content filter's
    /// verdict on it.
    pub const CONTENT_FILTER_RESULTS: ExtraKey<Schema<AzureChat>, Value> =
        CHAT.extra(&["choices", "0", "content_filter_results"]);
}

#[cfg(test)]
mod tests;
