//! Typed request options and reply keys for Vertex AI, keyed by
//! `"vertexai"`. Vertex AI takes the Gemini API's [`GenerationConfig`]
//! keys, re-exported here bound to [`VertexExt`], and its own [`Vertex`]
//! keys; the keys in [`reply`] read its reply.
//!
//! ```
//! use rig_core::completion::CompletionRequest;
//! use rig_vertexai::extension as vertex;
//!
//! let request = CompletionRequest::new("hi")
//!     .insert_opt(vertex::LABELS, "team", "rig")
//!     .opt(vertex::TOP_K, 40);
//! # let _ = request;
//! ```

use std::collections::BTreeMap;

use rig_core::completion::{
    MapOptionKey, On, OptionKey, OptionSchema, ProviderExtension, Schema, Supports,
};
use rig_core::providers::gemini::extension::{
    self as gemini, CandidateCount, GenerateContentReply, GenerationConfig, HarmBlockThreshold,
    HarmCategory, ImageConfig, MediaResolution, ResponseModality, SpeechConfig,
};
use serde::ser::SerializeMap;
use serde::{Deserialize, Serialize, Serializer};

/// The API name of the Vertex AI route.
const API: &str = "vertexai.generate_content";

/// Vertex AI's extension: its keys.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VertexExt;

impl ProviderExtension for VertexExt {
    const PROVIDER: &'static str = crate::types::completion_response::PROVIDER_NAME;
}

impl Supports<GenerationConfig> for VertexExt {
    const SECTION: &'static str = API;
}

/// Gemini's [`INCLUDE_THOUGHTS`](gemini::INCLUDE_THOUGHTS) on Vertex AI.
pub const INCLUDE_THOUGHTS: OptionKey<On<VertexExt>, bool> = gemini::INCLUDE_THOUGHTS.on();
/// Gemini's [`TOP_K`](gemini::TOP_K) on Vertex AI.
pub const TOP_K: OptionKey<On<VertexExt>, u32> = gemini::TOP_K.on();
/// Gemini's [`PRESENCE_PENALTY`](gemini::PRESENCE_PENALTY) on Vertex AI.
pub const PRESENCE_PENALTY: OptionKey<On<VertexExt>, f64> = gemini::PRESENCE_PENALTY.on();
/// Gemini's [`FREQUENCY_PENALTY`](gemini::FREQUENCY_PENALTY) on Vertex AI.
pub const FREQUENCY_PENALTY: OptionKey<On<VertexExt>, f64> = gemini::FREQUENCY_PENALTY.on();
/// Gemini's [`RESPONSE_LOGPROBS`](gemini::RESPONSE_LOGPROBS) on Vertex AI.
pub const RESPONSE_LOGPROBS: OptionKey<On<VertexExt>, bool> = gemini::RESPONSE_LOGPROBS.on();
/// Gemini's [`LOGPROBS`](gemini::LOGPROBS) on Vertex AI.
pub const LOGPROBS: OptionKey<On<VertexExt>, u32> = gemini::LOGPROBS.on();
/// Gemini's [`CANDIDATE_COUNT`](gemini::CANDIDATE_COUNT) on Vertex AI.
pub const CANDIDATE_COUNT: OptionKey<On<VertexExt>, CandidateCount> = gemini::CANDIDATE_COUNT.on();
/// Gemini's [`RESPONSE_MODALITIES`](gemini::RESPONSE_MODALITIES) on Vertex AI.
pub const RESPONSE_MODALITIES: OptionKey<On<VertexExt>, Vec<ResponseModality>> =
    gemini::RESPONSE_MODALITIES.on();
/// Gemini's [`IMAGE_CONFIG`](gemini::IMAGE_CONFIG) on Vertex AI.
pub const IMAGE_CONFIG: OptionKey<On<VertexExt>, ImageConfig> = gemini::IMAGE_CONFIG.on();
/// Gemini's [`generate_content::SPEECH_CONFIG`](gemini::generate_content::SPEECH_CONFIG)
/// on Vertex AI.
pub const SPEECH_CONFIG: OptionKey<On<VertexExt>, SpeechConfig> =
    gemini::generate_content::SPEECH_CONFIG.on();
/// Gemini's [`MEDIA_RESOLUTION`](gemini::MEDIA_RESOLUTION) on Vertex AI.
pub const MEDIA_RESOLUTION: OptionKey<On<VertexExt>, MediaResolution> =
    gemini::MEDIA_RESOLUTION.on();

/// The fields of Vertex AI's `GenerateContentRequest` rig does not set and
/// the Gemini API does not share.
#[derive(Clone, Copy, Debug)]
pub struct Vertex(());

impl Supports<Vertex> for VertexExt {
    const SECTION: &'static str = API;
}

impl OptionSchema for Vertex {
    type Provider = VertexExt;
}

/// `generationConfig.routingConfig`: how Vertex AI picks the model.
pub const ROUTING: OptionKey<Schema<Vertex>, RoutingConfig> =
    OptionKey::new(Vertex(()), &["generationConfig", "routingConfig"]);
/// `generationConfig.audioTimestamp`: read timestamps in audio inputs.
pub const AUDIO_TIMESTAMP: OptionKey<Schema<Vertex>, bool> =
    OptionKey::new(Vertex(()), &["generationConfig", "audioTimestamp"]);
/// `safetySettings`, which take the place of the `null` sent otherwise.
pub const SAFETY_SETTINGS: OptionKey<Schema<Vertex>, Vec<VertexSafetySetting>> =
    OptionKey::new(Vertex(()), &["safetySettings"]);
/// `labels`: user metadata Vertex AI reports billing by.
pub const LABELS: MapOptionKey<Schema<Vertex>, String, String> =
    MapOptionKey::new(Vertex(()), &["labels"]);
/// `modelArmorConfig`: the Model Armor templates that screen the prompt and
/// the reply.
pub const MODEL_ARMOR: OptionKey<Schema<Vertex>, ModelArmorConfig> =
    OptionKey::new(Vertex(()), &["modelArmorConfig"]);

/// How Vertex AI picks the model that answers.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RoutingConfig {
    /// `autoMode`: Vertex AI picks by the preference.
    Auto(ModelRoutingPreference),
    /// `manualMode`: the named model answers.
    Manual(String),
}

impl Serialize for RoutingConfig {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(1))?;
        match self {
            Self::Auto(preference) => map.serialize_entry(
                "autoMode",
                &BTreeMap::from([("modelRoutingPreference", preference)]),
            )?,
            Self::Manual(model) => {
                map.serialize_entry("manualMode", &BTreeMap::from([("modelName", model)]))?;
            }
        }
        map.end()
    }
}

/// What automatic routing favours.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ModelRoutingPreference {
    /// `PRIORITIZE_QUALITY`.
    PrioritizeQuality,
    /// `BALANCED`.
    Balanced,
    /// `PRIORITIZE_COST`.
    PrioritizeCost,
}

/// How a safety threshold is measured.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum HarmBlockMethod {
    /// `SEVERITY`: by probability and severity.
    Severity,
    /// `PROBABILITY`: by probability alone.
    Probability,
}

/// Block `category` at `threshold`, measured by `method` when set.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct VertexSafetySetting {
    /// The category.
    pub category: HarmCategory,
    /// The threshold.
    pub threshold: HarmBlockThreshold,
    /// The method, Vertex AI's default when `None`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub method: Option<HarmBlockMethod>,
}

impl VertexSafetySetting {
    /// Block `category` at `threshold`.
    pub fn new(category: HarmCategory, threshold: HarmBlockThreshold) -> Self {
        Self {
            category,
            threshold,
            method: None,
        }
    }

    /// Measure the threshold by `method`.
    pub fn method(mut self, method: HarmBlockMethod) -> Self {
        self.method = Some(method);
        self
    }
}

/// The Model Armor templates that screen a request.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelArmorConfig {
    /// `promptTemplateName`: the template that screens the prompt.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_template_name: Option<String>,
    /// `responseTemplateName`: the template that screens the reply.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_template_name: Option<String>,
}

impl ModelArmorConfig {
    /// No template.
    pub fn new() -> Self {
        Self::default()
    }

    /// Screen the prompt with the template `name`
    /// (`projects/{p}/locations/{l}/templates/{t}`).
    pub fn prompt_template(mut self, name: impl Into<String>) -> Self {
        self.prompt_template_name = Some(name.into());
        self
    }

    /// Screen the reply with the template `name`.
    pub fn response_template(mut self, name: impl Into<String>) -> Self {
        self.response_template_name = Some(name.into());
        self
    }
}

impl Supports<GenerateContentReply> for VertexExt {
    const SECTION: &'static str = API;
}

/// Vertex AI's reply keys: the Gemini API's GenerateContent ones bound to
/// [`VertexExt`], and Vertex AI's own. A candidate key reads the first
/// candidate, the one rig reads.
pub mod reply {
    use rig_core::completion::{ExtraKey, On, Schema};
    use rig_core::providers::gemini::extension::reply as gemini;
    use rig_core::providers::gemini::extension::{
        GroundingMetadata, LogprobsResult, ModalityTokenCount, PromptFeedback, SafetyRating,
        UrlContextMetadata,
    };

    use super::{Vertex, VertexCitation, VertexExt};

    /// Gemini's [`MODEL_VERSION`](gemini::MODEL_VERSION) on Vertex AI.
    pub const MODEL_VERSION: ExtraKey<On<VertexExt>, String> = gemini::MODEL_VERSION.on();
    /// Gemini's [`RESPONSE_ID`](gemini::RESPONSE_ID) on Vertex AI.
    pub const RESPONSE_ID: ExtraKey<On<VertexExt>, String> = gemini::RESPONSE_ID.on();
    /// `createTime`, an RFC 3339 timestamp.
    pub const CREATE_TIME: ExtraKey<Schema<Vertex>, String> =
        ExtraKey::new(Vertex(()), &["createTime"]);
    /// `usageMetadata.trafficType`, such as `ON_DEMAND`.
    pub const TRAFFIC_TYPE: ExtraKey<Schema<Vertex>, String> =
        ExtraKey::new(Vertex(()), &["usageMetadata", "trafficType"]);
    /// Gemini's [`PROMPT_TOKENS_DETAILS`](gemini::PROMPT_TOKENS_DETAILS) on
    /// Vertex AI.
    pub const PROMPT_TOKENS_DETAILS: ExtraKey<On<VertexExt>, Vec<ModalityTokenCount>> =
        gemini::PROMPT_TOKENS_DETAILS.on();
    /// Gemini's [`CACHE_TOKENS_DETAILS`](gemini::CACHE_TOKENS_DETAILS) on
    /// Vertex AI.
    pub const CACHE_TOKENS_DETAILS: ExtraKey<On<VertexExt>, Vec<ModalityTokenCount>> =
        gemini::CACHE_TOKENS_DETAILS.on();
    /// Gemini's [`CANDIDATES_TOKENS_DETAILS`](gemini::CANDIDATES_TOKENS_DETAILS)
    /// on Vertex AI.
    pub const CANDIDATES_TOKENS_DETAILS: ExtraKey<On<VertexExt>, Vec<ModalityTokenCount>> =
        gemini::CANDIDATES_TOKENS_DETAILS.on();
    /// Gemini's [`TOOL_USE_PROMPT_TOKENS_DETAILS`](gemini::TOOL_USE_PROMPT_TOKENS_DETAILS)
    /// on Vertex AI.
    pub const TOOL_USE_PROMPT_TOKENS_DETAILS: ExtraKey<On<VertexExt>, Vec<ModalityTokenCount>> =
        gemini::TOOL_USE_PROMPT_TOKENS_DETAILS.on();
    /// Gemini's [`PROMPT_FEEDBACK`](gemini::PROMPT_FEEDBACK) on Vertex AI.
    pub const PROMPT_FEEDBACK: ExtraKey<On<VertexExt>, PromptFeedback> =
        gemini::PROMPT_FEEDBACK.on();
    /// Gemini's [`SAFETY_RATINGS`](gemini::SAFETY_RATINGS) on Vertex AI.
    pub const SAFETY_RATINGS: ExtraKey<On<VertexExt>, Vec<SafetyRating>> =
        gemini::SAFETY_RATINGS.on();
    /// Gemini's [`FINISH_MESSAGE`](gemini::FINISH_MESSAGE) on Vertex AI.
    pub const FINISH_MESSAGE: ExtraKey<On<VertexExt>, String> = gemini::FINISH_MESSAGE.on();
    /// `citationMetadata.citations` of the candidate.
    pub const CITATIONS: ExtraKey<Schema<Vertex>, Vec<VertexCitation>> = ExtraKey::new(
        Vertex(()),
        &["candidates", "0", "citationMetadata", "citations"],
    );
    /// Gemini's [`GROUNDING_METADATA`](gemini::GROUNDING_METADATA) on Vertex
    /// AI.
    pub const GROUNDING_METADATA: ExtraKey<On<VertexExt>, GroundingMetadata> =
        gemini::GROUNDING_METADATA.on();
    /// Gemini's [`URL_CONTEXT_METADATA`](gemini::URL_CONTEXT_METADATA) on
    /// Vertex AI.
    pub const URL_CONTEXT_METADATA: ExtraKey<On<VertexExt>, UrlContextMetadata> =
        gemini::URL_CONTEXT_METADATA.on();
    /// Gemini's [`AVG_LOGPROBS`](gemini::AVG_LOGPROBS) on Vertex AI.
    pub const AVG_LOGPROBS: ExtraKey<On<VertexExt>, f64> = gemini::AVG_LOGPROBS.on();
    /// Gemini's [`LOGPROBS_RESULT`](gemini::LOGPROBS_RESULT) on Vertex AI.
    pub const LOGPROBS_RESULT: ExtraKey<On<VertexExt>, LogprobsResult> =
        gemini::LOGPROBS_RESULT.on();
}

/// A source a Vertex AI candidate recites.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VertexCitation {
    /// `startIndex` of the reciting text.
    pub start_index: Option<u64>,
    /// `endIndex` of the reciting text.
    pub end_index: Option<u64>,
    /// `uri` of the source.
    pub uri: Option<String>,
    /// `title` of the source.
    pub title: Option<String>,
    /// `license` of the source.
    pub license: Option<String>,
    /// `publicationDate` of the source.
    pub publication_date: Option<PublicationDate>,
}

/// A calendar date; a part the source left out reads `None`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
pub struct PublicationDate {
    /// `year`.
    pub year: Option<i32>,
    /// `month`, from 1.
    pub month: Option<u32>,
    /// `day`, from 1.
    pub day: Option<u32>,
}

#[cfg(test)]
mod tests;
