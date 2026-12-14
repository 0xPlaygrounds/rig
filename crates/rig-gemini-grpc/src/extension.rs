//! Typed request options and reply keys for the Gemini gRPC API, keyed by
//! `"gemini-grpc"`. It takes the Gemini API's shared, `generationConfig` and
//! GenerateContent keys. The ones its proto declares are re-exported here,
//! bound to [`GeminiGrpcExt`]; the wire refuses the shared `store` and
//! `labels`, set with `.on::<GeminiGrpcExt>()`, and a
//! `HARM_CATEGORY_JAILBREAK` safety setting through the request's
//! unsupported-option policy. The keys in [`reply`] read its reply.
//!
//! ```
//! use rig_core::completion::CompletionRequest;
//! use rig_gemini_grpc::extension as grpc;
//!
//! let request = CompletionRequest::new("hi").opt(grpc::TOP_K, 40);
//! # let _ = request;
//! ```

use rig_core::completion::{On, OptionKey, ProviderExtension, SHARED, Supports};
use rig_core::providers::gemini::extension::{
    self as gemini, CandidateCount, GeminiGenerateContent, GeminiShared, GenerateContentReply,
    GenerationConfig, ImageConfig, MediaResolution, ResponseModality, SafetySetting, SpeechConfig,
};

/// The API name of the gRPC route, the GenerateContent one.
const API: &str = "gemini.generate_content";

/// The Gemini gRPC API's extension: the Gemini API's keys.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GeminiGrpcExt;

impl ProviderExtension for GeminiGrpcExt {
    const PROVIDER: &'static str = crate::completion::PROVIDER_NAME;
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
pub const INCLUDE_THOUGHTS: OptionKey<On<GeminiGrpcExt>, bool> = gemini::INCLUDE_THOUGHTS.on();
/// Gemini's [`TOP_K`](gemini::TOP_K) on the gRPC API.
pub const TOP_K: OptionKey<On<GeminiGrpcExt>, u32> = gemini::TOP_K.on();
/// Gemini's [`PRESENCE_PENALTY`](gemini::PRESENCE_PENALTY) on the gRPC API.
pub const PRESENCE_PENALTY: OptionKey<On<GeminiGrpcExt>, f64> = gemini::PRESENCE_PENALTY.on();
/// Gemini's [`FREQUENCY_PENALTY`](gemini::FREQUENCY_PENALTY) on the gRPC API.
pub const FREQUENCY_PENALTY: OptionKey<On<GeminiGrpcExt>, f64> = gemini::FREQUENCY_PENALTY.on();
/// Gemini's [`RESPONSE_LOGPROBS`](gemini::RESPONSE_LOGPROBS) on the gRPC API.
pub const RESPONSE_LOGPROBS: OptionKey<On<GeminiGrpcExt>, bool> = gemini::RESPONSE_LOGPROBS.on();
/// Gemini's [`LOGPROBS`](gemini::LOGPROBS) on the gRPC API.
pub const LOGPROBS: OptionKey<On<GeminiGrpcExt>, u32> = gemini::LOGPROBS.on();
/// Gemini's [`CANDIDATE_COUNT`](gemini::CANDIDATE_COUNT) on the gRPC API.
pub const CANDIDATE_COUNT: OptionKey<On<GeminiGrpcExt>, CandidateCount> =
    gemini::CANDIDATE_COUNT.on();
/// Gemini's [`RESPONSE_MODALITIES`](gemini::RESPONSE_MODALITIES) on the gRPC
/// API.
pub const RESPONSE_MODALITIES: OptionKey<On<GeminiGrpcExt>, Vec<ResponseModality>> =
    gemini::RESPONSE_MODALITIES.on();
/// Gemini's [`IMAGE_CONFIG`](gemini::IMAGE_CONFIG) on the gRPC API.
pub const IMAGE_CONFIG: OptionKey<On<GeminiGrpcExt>, ImageConfig> = gemini::IMAGE_CONFIG.on();
/// Gemini's [`generate_content::SPEECH_CONFIG`](gemini::generate_content::SPEECH_CONFIG)
/// on the gRPC API.
pub const SPEECH_CONFIG: OptionKey<On<GeminiGrpcExt>, SpeechConfig> =
    gemini::generate_content::SPEECH_CONFIG.on();
/// Gemini's [`MEDIA_RESOLUTION`](gemini::MEDIA_RESOLUTION) on the gRPC API.
pub const MEDIA_RESOLUTION: OptionKey<On<GeminiGrpcExt>, MediaResolution> =
    gemini::MEDIA_RESOLUTION.on();
/// Gemini's [`ENABLE_ENHANCED_CIVIC_ANSWERS`](gemini::ENABLE_ENHANCED_CIVIC_ANSWERS)
/// on the gRPC API.
pub const ENABLE_ENHANCED_CIVIC_ANSWERS: OptionKey<On<GeminiGrpcExt>, bool> =
    gemini::ENABLE_ENHANCED_CIVIC_ANSWERS.on();
/// Gemini's [`generate_content::SAFETY_SETTINGS`](gemini::generate_content::SAFETY_SETTINGS)
/// on the gRPC API.
pub const SAFETY_SETTINGS: OptionKey<On<GeminiGrpcExt>, Vec<SafetySetting>> =
    gemini::generate_content::SAFETY_SETTINGS.on();

impl Supports<GenerateContentReply> for GeminiGrpcExt {
    const SECTION: &'static str = API;
}

/// The Gemini API's GenerateContent reply keys the gRPC API returns, bound
/// to [`GeminiGrpcExt`]. A candidate key reads the first candidate, the one
/// rig reads.
pub mod reply {
    use rig_core::completion::{ExtraKey, On};
    use rig_core::providers::gemini::extension::reply as gemini;
    use rig_core::providers::gemini::extension::{
        CitationMetadata, GroundingMetadata, LogprobsResult, ModalityTokenCount, PromptFeedback,
        SafetyRating,
    };

    use super::GeminiGrpcExt;

    /// Gemini's [`MODEL_VERSION`](gemini::MODEL_VERSION) on the gRPC API.
    pub const MODEL_VERSION: ExtraKey<On<GeminiGrpcExt>, String> = gemini::MODEL_VERSION.on();
    /// Gemini's [`RESPONSE_ID`](gemini::RESPONSE_ID) on the gRPC API.
    pub const RESPONSE_ID: ExtraKey<On<GeminiGrpcExt>, String> = gemini::RESPONSE_ID.on();
    /// Gemini's [`PROMPT_TOKENS_DETAILS`](gemini::PROMPT_TOKENS_DETAILS) on the
    /// gRPC API.
    pub const PROMPT_TOKENS_DETAILS: ExtraKey<On<GeminiGrpcExt>, Vec<ModalityTokenCount>> =
        gemini::PROMPT_TOKENS_DETAILS.on();
    /// Gemini's [`CACHE_TOKENS_DETAILS`](gemini::CACHE_TOKENS_DETAILS) on the
    /// gRPC API.
    pub const CACHE_TOKENS_DETAILS: ExtraKey<On<GeminiGrpcExt>, Vec<ModalityTokenCount>> =
        gemini::CACHE_TOKENS_DETAILS.on();
    /// Gemini's [`CANDIDATES_TOKENS_DETAILS`](gemini::CANDIDATES_TOKENS_DETAILS)
    /// on the gRPC API.
    pub const CANDIDATES_TOKENS_DETAILS: ExtraKey<On<GeminiGrpcExt>, Vec<ModalityTokenCount>> =
        gemini::CANDIDATES_TOKENS_DETAILS.on();
    /// Gemini's [`TOOL_USE_PROMPT_TOKENS_DETAILS`](gemini::TOOL_USE_PROMPT_TOKENS_DETAILS)
    /// on the gRPC API.
    pub const TOOL_USE_PROMPT_TOKENS_DETAILS: ExtraKey<On<GeminiGrpcExt>, Vec<ModalityTokenCount>> =
        gemini::TOOL_USE_PROMPT_TOKENS_DETAILS.on();
    /// Gemini's [`PROMPT_FEEDBACK`](gemini::PROMPT_FEEDBACK) on the gRPC API.
    pub const PROMPT_FEEDBACK: ExtraKey<On<GeminiGrpcExt>, PromptFeedback> =
        gemini::PROMPT_FEEDBACK.on();
    /// Gemini's [`SAFETY_RATINGS`](gemini::SAFETY_RATINGS) on the gRPC API.
    pub const SAFETY_RATINGS: ExtraKey<On<GeminiGrpcExt>, Vec<SafetyRating>> =
        gemini::SAFETY_RATINGS.on();
    /// Gemini's [`FINISH_MESSAGE`](gemini::FINISH_MESSAGE) on the gRPC API.
    pub const FINISH_MESSAGE: ExtraKey<On<GeminiGrpcExt>, String> = gemini::FINISH_MESSAGE.on();
    /// Gemini's [`CITATION_METADATA`](gemini::CITATION_METADATA) on the gRPC
    /// API.
    pub const CITATION_METADATA: ExtraKey<On<GeminiGrpcExt>, CitationMetadata> =
        gemini::CITATION_METADATA.on();
    /// Gemini's [`GROUNDING_METADATA`](gemini::GROUNDING_METADATA) on the gRPC
    /// API: its chunks and supports, the parts the proto declares.
    pub const GROUNDING_METADATA: ExtraKey<On<GeminiGrpcExt>, GroundingMetadata> =
        gemini::GROUNDING_METADATA.on();
    /// Gemini's [`AVG_LOGPROBS`](gemini::AVG_LOGPROBS) on the gRPC API.
    pub const AVG_LOGPROBS: ExtraKey<On<GeminiGrpcExt>, f64> = gemini::AVG_LOGPROBS.on();
    /// Gemini's [`LOGPROBS_RESULT`](gemini::LOGPROBS_RESULT) on the gRPC API.
    pub const LOGPROBS_RESULT: ExtraKey<On<GeminiGrpcExt>, LogprobsResult> =
        gemini::LOGPROBS_RESULT.on();
}

#[cfg(test)]
mod tests;
