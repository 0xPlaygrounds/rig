//! Azure OpenAI's typed request options and reply extras, on Chat
//! Completions: OpenAI's Chat keys, re-exported here bound to
//! [`AzureExt`], and Azure's own data sources.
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

use crate::completion::provider_options::reply_field;
use crate::completion::{
    BoundMapOpt, BoundOpt, Opt, OptionSchema, ProviderExtension, ReplyExtras, Supports,
};
use crate::message::Api;
use crate::providers::openai::extension::{
    self as openai, AudioOutput, CompletionTokensDetails, Modality, OpenAiChat, Prediction,
    PromptTokensDetails, WebSearchOptions,
};

/// Azure OpenAI's extension marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AzureExt;

impl ProviderExtension for AzureExt {
    const PROVIDER: &'static str = super::PROVIDER_NAME;
    type Extras = AzureExtras;
}

impl Supports<OpenAiChat> for AzureExt {
    const SECTION: &'static str = "openai.chat";
}

/// The Chat Completions keys only Azure takes.
#[derive(Clone, Copy, Debug)]
pub struct AzureChat(());

impl Supports<AzureChat> for AzureExt {
    const SECTION: &'static str = "openai.chat";
}

impl OptionSchema for AzureChat {
    type Provider = AzureExt;
}

/// OpenAI's [`LOGIT_BIAS`](openai::LOGIT_BIAS) on Azure.
pub const LOGIT_BIAS: BoundMapOpt<AzureExt, u32, i32> = openai::LOGIT_BIAS.on();
/// OpenAI's [`PREDICTION`](openai::PREDICTION) on Azure.
pub const PREDICTION: BoundOpt<AzureExt, Prediction> = openai::PREDICTION.on();
/// OpenAI's [`LOGPROBS`](openai::LOGPROBS) on Azure.
pub const LOGPROBS: BoundOpt<AzureExt, bool> = openai::LOGPROBS.on();
/// OpenAI's [`chat::TOP_LOGPROBS`](openai::chat::TOP_LOGPROBS) on Azure.
pub const TOP_LOGPROBS: BoundOpt<AzureExt, u8> = openai::chat::TOP_LOGPROBS.on();
/// OpenAI's [`FREQUENCY_PENALTY`](openai::FREQUENCY_PENALTY) on Azure.
pub const FREQUENCY_PENALTY: BoundOpt<AzureExt, f64> = openai::FREQUENCY_PENALTY.on();
/// OpenAI's [`PRESENCE_PENALTY`](openai::PRESENCE_PENALTY) on Azure.
pub const PRESENCE_PENALTY: BoundOpt<AzureExt, f64> = openai::PRESENCE_PENALTY.on();
/// OpenAI's [`MODALITIES`](openai::MODALITIES) on Azure.
pub const MODALITIES: BoundOpt<AzureExt, Vec<Modality>> = openai::MODALITIES.on();
/// OpenAI's [`AUDIO`](openai::AUDIO) on Azure.
pub const AUDIO: BoundOpt<AzureExt, AudioOutput> = openai::AUDIO.on();
/// OpenAI's [`WEB_SEARCH_OPTIONS`](openai::WEB_SEARCH_OPTIONS) on Azure.
pub const WEB_SEARCH_OPTIONS: BoundOpt<AzureExt, WebSearchOptions> =
    openai::WEB_SEARCH_OPTIONS.on();

/// `data_sources`: the data sources the model answers from
/// (<https://learn.microsoft.com/en-us/azure/ai-foundry/openai/references/on-your-data>),
/// each sent as given.
pub const DATA_SOURCES: Opt<AzureChat, Vec<Value>> = Opt::new(AzureChat(()), &["data_sources"]);

/// Azure OpenAI's Chat reply fields. Each is `None` when the reply lacks
/// it.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AzureExtras {
    /// The service tier that served the request.
    pub service_tier: Option<String>,
    /// The backend configuration's fingerprint.
    pub system_fingerprint: Option<String>,
    /// Prompt token details.
    pub prompt_tokens_details: Option<PromptTokensDetails>,
    /// Completion token details.
    pub completion_tokens_details: Option<CompletionTokensDetails>,
    /// The content filter's verdicts on the prompt, one per prompt.
    pub prompt_filter_results: Option<Vec<Value>>,
    /// The content filter's verdict on the first choice.
    pub content_filter_results: Option<Value>,
}

impl ReplyExtras for AzureExtras {
    fn from_reply(_api: &Api, raw: &Value) -> Result<Self, serde_json::Error> {
        Ok(Self {
            service_tier: reply_field(raw, "/service_tier")?,
            system_fingerprint: reply_field(raw, "/system_fingerprint")?,
            prompt_tokens_details: reply_field(raw, "/usage/prompt_tokens_details")?,
            completion_tokens_details: reply_field(raw, "/usage/completion_tokens_details")?,
            prompt_filter_results: reply_field(raw, "/prompt_filter_results")?,
            content_filter_results: reply_field(raw, "/choices/0/content_filter_results")?,
        })
    }
}

#[cfg(test)]
mod tests;
