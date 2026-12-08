//! Typed request options and reply extras for the Gemini gRPC API, keyed by
//! `"gemini-grpc"`. It takes the Gemini API's shared, `generationConfig` and
//! GenerateContent keys, bound with `.on::<GeminiGrpcExt>()`, of which the
//! gRPC request sends the ones its proto declares: the wire refuses `store`,
//! `labels` and a `HARM_CATEGORY_JAILBREAK` safety setting through the
//! request's unsupported-option policy. [`GeminiGrpcExtras`] reads its
//! reply.
//!
//! ```
//! use rig_core::completion::CompletionRequest;
//! use rig_core::providers::gemini::extension as gemini;
//! use rig_gemini_grpc::extension::GeminiGrpcExt;
//!
//! let request = CompletionRequest::new("hi").opt(gemini::TOP_K.on::<GeminiGrpcExt>(), 40);
//! # let _ = request;
//! ```

use rig_core::completion::{ProviderExtension, ReplyExtras, Supports};
use rig_core::message::Api;
use rig_core::providers::gemini::extension::{
    CitationMetadata, GeminiExtras, GeminiGenerateContent, GeminiShared, GenerationConfig,
    GroundingMetadata, LogprobsResult, ModalityTokenCount, PromptFeedback, SafetyRating,
};
use rig_core::serde::de::Error as _;
use serde_json::Value;

/// The API name of the gRPC route, the GenerateContent one.
const API: &str = "gemini.generate_content";

/// The Gemini gRPC API's extension: the Gemini API's keys and
/// [`GeminiGrpcExtras`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GeminiGrpcExt;

impl ProviderExtension for GeminiGrpcExt {
    const PROVIDER: &'static str = crate::completion::PROVIDER_NAME;
    type Extras = GeminiGrpcExtras;
}

impl Supports<GeminiShared> for GeminiGrpcExt {}

impl Supports<GenerationConfig> for GeminiGrpcExt {
    const SECTION: &'static str = API;
}

impl Supports<GeminiGenerateContent> for GeminiGrpcExt {
    const SECTION: &'static str = API;
}

/// The Gemini gRPC API's reply fields rig does not normalize. A candidate
/// field is the first candidate's, the one rig reads. A field the reply
/// left out reads `None`.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GeminiGrpcExtras {
    /// `modelVersion`.
    pub model_version: Option<String>,
    /// `responseId`.
    pub response_id: Option<String>,
    /// `usageMetadata.promptTokensDetails`.
    pub prompt_tokens_details: Option<Vec<ModalityTokenCount>>,
    /// `usageMetadata.cacheTokensDetails`.
    pub cache_tokens_details: Option<Vec<ModalityTokenCount>>,
    /// `usageMetadata.candidatesTokensDetails`.
    pub candidates_tokens_details: Option<Vec<ModalityTokenCount>>,
    /// `usageMetadata.toolUsePromptTokensDetails`.
    pub tool_use_prompt_tokens_details: Option<Vec<ModalityTokenCount>>,
    /// `promptFeedback`.
    pub prompt_feedback: Option<PromptFeedback>,
    /// `safetyRatings` of the candidate.
    pub safety_ratings: Option<Vec<SafetyRating>>,
    /// `finishMessage` of the candidate.
    pub finish_message: Option<String>,
    /// `citationMetadata` of the candidate.
    pub citation_metadata: Option<CitationMetadata>,
    /// `groundingMetadata` of the candidate: its chunks and supports, the
    /// parts the proto declares.
    pub grounding_metadata: Option<GroundingMetadata>,
    /// `avgLogprobs` of the candidate.
    pub avg_logprobs: Option<f64>,
    /// `logprobsResult` of the candidate.
    pub logprobs_result: Option<LogprobsResult>,
}

impl ReplyExtras for GeminiGrpcExtras {
    fn from_reply(api: &Api, raw: &Value) -> Result<Self, serde_json::Error> {
        if api.as_str() != API {
            return Err(serde_json::Error::custom(format!(
                "the Gemini gRPC API returns no `{}` reply",
                api.as_str()
            )));
        }
        // The reply is kept as its REST JSON, a GenerateContent document.
        let shared = GeminiExtras::from_reply(api, raw)?;
        Ok(Self {
            model_version: shared.model_version,
            response_id: shared.response_id,
            prompt_tokens_details: shared.prompt_tokens_details,
            cache_tokens_details: shared.cache_tokens_details,
            candidates_tokens_details: shared.candidates_tokens_details,
            tool_use_prompt_tokens_details: shared.tool_use_prompt_tokens_details,
            prompt_feedback: shared.prompt_feedback,
            safety_ratings: shared.safety_ratings,
            finish_message: shared.finish_message,
            citation_metadata: shared.citation_metadata,
            grounding_metadata: shared.grounding_metadata,
            avg_logprobs: shared.avg_logprobs,
            logprobs_result: shared.logprobs_result,
        })
    }
}

#[cfg(test)]
mod tests;
