//! Typed request options and reply extras for the Gemini gRPC API, keyed by
//! `"gemini-grpc"`. It takes the Gemini API's shared, `generationConfig` and
//! GenerateContent keys. The ones its proto declares are re-exported here,
//! bound to [`GeminiGrpcExt`]; the wire refuses the shared `store` and
//! `labels`, set with `.on::<GeminiGrpcExt>()`, and a
//! `HARM_CATEGORY_JAILBREAK` safety setting through the request's
//! unsupported-option policy. [`GeminiGrpcExtras`] reads its reply.
//!
//! ```
//! use rig_core::completion::CompletionRequest;
//! use rig_gemini_grpc::extension as grpc;
//!
//! let request = CompletionRequest::new("hi").opt(grpc::TOP_K, 40);
//! # let _ = request;
//! ```

use rig_core::completion::{BoundOpt, ProviderExtension, ReplyExtras, SHARED, Supports};
use rig_core::message::Api;
use rig_core::providers::gemini::extension::{
    self as gemini, CandidateCount, CitationMetadata, GeminiExtras, GeminiGenerateContent,
    GeminiShared, GenerationConfig, GroundingMetadata, ImageConfig, LogprobsResult,
    MediaResolution, ModalityTokenCount, PromptFeedback, ResponseModality, SafetyRating,
    SafetySetting, SpeechConfig,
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

impl Supports<GeminiShared> for GeminiGrpcExt {
    const SECTION: &'static str = SHARED;
}

impl Supports<GenerationConfig> for GeminiGrpcExt {
    const SECTION: &'static str = API;
}

impl Supports<GeminiGenerateContent> for GeminiGrpcExt {
    const SECTION: &'static str = API;
}

/// Gemini's [`INCLUDE_THOUGHTS`](gemini::INCLUDE_THOUGHTS) on the gRPC API.
pub const INCLUDE_THOUGHTS: BoundOpt<GeminiGrpcExt, bool> = gemini::INCLUDE_THOUGHTS.on();
/// Gemini's [`TOP_K`](gemini::TOP_K) on the gRPC API.
pub const TOP_K: BoundOpt<GeminiGrpcExt, u32> = gemini::TOP_K.on();
/// Gemini's [`PRESENCE_PENALTY`](gemini::PRESENCE_PENALTY) on the gRPC API.
pub const PRESENCE_PENALTY: BoundOpt<GeminiGrpcExt, f64> = gemini::PRESENCE_PENALTY.on();
/// Gemini's [`FREQUENCY_PENALTY`](gemini::FREQUENCY_PENALTY) on the gRPC API.
pub const FREQUENCY_PENALTY: BoundOpt<GeminiGrpcExt, f64> = gemini::FREQUENCY_PENALTY.on();
/// Gemini's [`RESPONSE_LOGPROBS`](gemini::RESPONSE_LOGPROBS) on the gRPC API.
pub const RESPONSE_LOGPROBS: BoundOpt<GeminiGrpcExt, bool> = gemini::RESPONSE_LOGPROBS.on();
/// Gemini's [`LOGPROBS`](gemini::LOGPROBS) on the gRPC API.
pub const LOGPROBS: BoundOpt<GeminiGrpcExt, u32> = gemini::LOGPROBS.on();
/// Gemini's [`CANDIDATE_COUNT`](gemini::CANDIDATE_COUNT) on the gRPC API.
pub const CANDIDATE_COUNT: BoundOpt<GeminiGrpcExt, CandidateCount> = gemini::CANDIDATE_COUNT.on();
/// Gemini's [`RESPONSE_MODALITIES`](gemini::RESPONSE_MODALITIES) on the gRPC
/// API.
pub const RESPONSE_MODALITIES: BoundOpt<GeminiGrpcExt, Vec<ResponseModality>> =
    gemini::RESPONSE_MODALITIES.on();
/// Gemini's [`IMAGE_CONFIG`](gemini::IMAGE_CONFIG) on the gRPC API.
pub const IMAGE_CONFIG: BoundOpt<GeminiGrpcExt, ImageConfig> = gemini::IMAGE_CONFIG.on();
/// Gemini's [`generate_content::SPEECH_CONFIG`](gemini::generate_content::SPEECH_CONFIG)
/// on the gRPC API.
pub const SPEECH_CONFIG: BoundOpt<GeminiGrpcExt, SpeechConfig> =
    gemini::generate_content::SPEECH_CONFIG.on();
/// Gemini's [`MEDIA_RESOLUTION`](gemini::MEDIA_RESOLUTION) on the gRPC API.
pub const MEDIA_RESOLUTION: BoundOpt<GeminiGrpcExt, MediaResolution> =
    gemini::MEDIA_RESOLUTION.on();
/// Gemini's [`ENABLE_ENHANCED_CIVIC_ANSWERS`](gemini::ENABLE_ENHANCED_CIVIC_ANSWERS)
/// on the gRPC API.
pub const ENABLE_ENHANCED_CIVIC_ANSWERS: BoundOpt<GeminiGrpcExt, bool> =
    gemini::ENABLE_ENHANCED_CIVIC_ANSWERS.on();
/// Gemini's [`generate_content::SAFETY_SETTINGS`](gemini::generate_content::SAFETY_SETTINGS)
/// on the gRPC API.
pub const SAFETY_SETTINGS: BoundOpt<GeminiGrpcExt, Vec<SafetySetting>> =
    gemini::generate_content::SAFETY_SETTINGS.on();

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
