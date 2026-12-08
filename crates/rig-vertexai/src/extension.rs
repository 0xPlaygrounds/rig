//! Typed request options and reply extras for Vertex AI, keyed by
//! `"vertexai"`. Vertex AI takes the Gemini API's
//! [`GenerationConfig`] keys, bound with `.on::<VertexExt>()`, and its own
//! [`Vertex`] keys; [`VertexExtras`] reads its reply.
//!
//! ```
//! use rig_core::completion::CompletionRequest;
//! use rig_core::providers::gemini::extension as gemini;
//! use rig_vertexai::extension::{self as vertex, VertexExt};
//!
//! let request = CompletionRequest::new("hi")
//!     .insert_opt(vertex::LABELS, "team", "rig")
//!     .opt(gemini::TOP_K.on::<VertexExt>(), 40);
//! # let _ = request;
//! ```

use std::collections::BTreeMap;

use rig_core::completion::{MapOpt, Opt, OptionSchema, ProviderExtension, ReplyExtras, Supports};
use rig_core::message::Api;
use rig_core::providers::gemini::extension::{
    GeminiExtras, GenerationConfig, GroundingMetadata, HarmBlockThreshold, HarmCategory,
    LogprobsResult, ModalityTokenCount, PromptFeedback, SafetyRating, UrlContextMetadata,
};
use serde::de::Error as _;
use serde::ser::SerializeMap;
use serde::{Deserialize, Serialize, Serializer};
use serde_json::Value;

/// The API name of the Vertex AI route.
const API: &str = "vertexai.generate_content";

/// Vertex AI's extension: its keys and [`VertexExtras`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VertexExt;

impl ProviderExtension for VertexExt {
    const PROVIDER: &'static str = crate::types::completion_response::PROVIDER_NAME;
    type Extras = VertexExtras;
}

impl Supports<GenerationConfig> for VertexExt {
    const SECTION: &'static str = API;
}

/// The fields of Vertex AI's `GenerateContentRequest` rig does not set and
/// the Gemini API does not share.
#[derive(Clone, Copy, Debug)]
pub enum Vertex {}

impl Supports<Vertex> for VertexExt {
    const SECTION: &'static str = API;
}

impl OptionSchema for Vertex {
    type Provider = VertexExt;
}

/// `generationConfig.routingConfig`: how Vertex AI picks the model.
pub const ROUTING: Opt<Vertex, RoutingConfig> = Opt::new(&["generationConfig", "routingConfig"]);
/// `generationConfig.audioTimestamp`: read timestamps in audio inputs.
pub const AUDIO_TIMESTAMP: Opt<Vertex, bool> = Opt::new(&["generationConfig", "audioTimestamp"]);
/// `safetySettings`, which take the place of the `null` sent otherwise.
pub const SAFETY_SETTINGS: Opt<Vertex, Vec<VertexSafetySetting>> = Opt::new(&["safetySettings"]);
/// `labels`: user metadata Vertex AI reports billing by.
pub const LABELS: MapOpt<Vertex, String, String> = MapOpt::new(&["labels"]);
/// `modelArmorConfig`: the Model Armor templates that screen the prompt and
/// the reply.
pub const MODEL_ARMOR: Opt<Vertex, ModelArmorConfig> = Opt::new(&["modelArmorConfig"]);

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

/// Vertex AI's reply fields rig does not normalize. A candidate field is
/// the first candidate's, the one rig reads. A field the reply left out
/// reads `None`.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VertexExtras {
    /// `modelVersion`.
    pub model_version: Option<String>,
    /// `responseId`.
    pub response_id: Option<String>,
    /// `createTime`, an RFC 3339 timestamp.
    pub create_time: Option<String>,
    /// `usageMetadata.trafficType`, such as `ON_DEMAND`.
    pub traffic_type: Option<String>,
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
    /// `citationMetadata.citations` of the candidate.
    pub citations: Option<Vec<VertexCitation>>,
    /// `groundingMetadata` of the candidate.
    pub grounding_metadata: Option<GroundingMetadata>,
    /// `urlContextMetadata` of the candidate.
    pub url_context_metadata: Option<UrlContextMetadata>,
    /// `avgLogprobs` of the candidate.
    pub avg_logprobs: Option<f64>,
    /// `logprobsResult` of the candidate.
    pub logprobs_result: Option<LogprobsResult>,
}

impl ReplyExtras for VertexExtras {
    fn from_reply(api: &Api, raw: &Value) -> Result<Self, serde_json::Error> {
        if api.as_str() != API {
            return Err(serde_json::Error::custom(format!(
                "Vertex AI returns no `{}` reply",
                api.as_str()
            )));
        }
        // The reply is a GenerateContent document, as rig keeps it.
        let shared = GeminiExtras::from_reply(&Api::from_static("gemini.generate_content"), raw)?;
        let own: VertexReply = rig_core::json_utils::from_value(raw)?;
        let candidate = own.candidates.into_iter().next();
        Ok(Self {
            model_version: shared.model_version,
            response_id: shared.response_id,
            create_time: own.create_time,
            traffic_type: own.usage_metadata.and_then(|usage| usage.traffic_type),
            prompt_tokens_details: shared.prompt_tokens_details,
            cache_tokens_details: shared.cache_tokens_details,
            candidates_tokens_details: shared.candidates_tokens_details,
            tool_use_prompt_tokens_details: shared.tool_use_prompt_tokens_details,
            prompt_feedback: shared.prompt_feedback,
            safety_ratings: shared.safety_ratings,
            finish_message: shared.finish_message,
            citations: candidate
                .and_then(|candidate| candidate.citation_metadata)
                .and_then(|metadata| metadata.citations),
            grounding_metadata: shared.grounding_metadata,
            url_context_metadata: shared.url_context_metadata,
            avg_logprobs: shared.avg_logprobs,
            logprobs_result: shared.logprobs_result,
        })
    }
}

/// The parts of a Vertex AI reply only Vertex AI returns.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct VertexReply {
    create_time: Option<String>,
    usage_metadata: Option<VertexUsage>,
    #[serde(default)]
    candidates: Vec<VertexCandidate>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct VertexUsage {
    traffic_type: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct VertexCandidate {
    citation_metadata: Option<VertexCitationMetadata>,
}

#[derive(Deserialize)]
struct VertexCitationMetadata {
    citations: Option<Vec<VertexCitation>>,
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
