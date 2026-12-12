//! Embedding, transcription, image, speech, listing, reranking, and verification wires.
//! Each operation consumes a whole reply, using its dialect's JSON or binary format.
//!
//! ```
//! use rig_core::providers::openai::{OpenAI, TEXT_EMBEDDING_3_SMALL};
//! let wire = OpenAI::new("key").embedding(TEXT_EMBEDDING_3_SMALL, None);
//! ```

use crate::wire::Flow;
use serde::{Deserialize, Serialize};

use crate::embeddings;
use crate::error::EncodeError;
use crate::error::ProviderError;
use crate::model::{ModelInfo, ModelList};
use crate::operation::{
    Embedding, ModelListing, Rerank as RerankOp, Transcription, Verify as VerifyOp,
};
use crate::providers::internal::set_fields;
use crate::providers::internal::wire::classify_untyped_line;
use crate::providers::openai::embedding::{
    CompatibleEmbeddingResponse, model_dimensions_from_identifier,
};
use crate::transcription::TranscriptionRequest;
use crate::wire::{
    Body, Capabilities, Decoder, Descriptor, DocumentDecoder, Encoded, Framing, Mode, Out, Wire,
    WireEvent, WireFrame,
};

use super::OpenAIConfig;

/// Paired request and response formats for image generation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ImageBody {
    /// `{model, prompt, size}`, answered with `data[].b64_json`.
    #[default]
    OpenAi,
    /// xAI: `{model, prompt, response_format, aspect_ratio}` and no `size`,
    /// answered with `data[].b64_json` and no `created`.
    Xai,
    /// `{model_name, prompt, height, width}`, answered with `images[].image`.
    Hyperbolic,
    /// `{model, prompt, width, height}`, answered with base64 strings in `images`.
    Venice,
    /// `{inputs, parameters: {width, height}}`, answered with raw image bytes.
    /// The model is addressed through the URL path.
    HuggingFace,
    /// MiniMax: `{model, prompt, response_format: "base64"}`, with `image-01`'s
    /// size as `width` and `height` unless an `aspect_ratio` replaces it, answered
    /// with `data.image_base64[]` beside a `base_resp` status that can report
    /// a failure under HTTP 200.
    MiniMax,
}

/// Which body a speech endpoint takes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpeechBody {
    /// OpenAI: `{model, input, voice, speed}`.
    #[default]
    OpenAi,
    /// xAI: `{text, voice_id, language}`, with `eve` as the default voice.
    Xai,
    /// Hyperbolic: `{language, speaker, text, speed}`, answered with
    /// `{"audio": "<base64>"}` rather than the audio bytes themselves.
    ///
    /// It addresses this endpoint by *language*, so the identifier a caller
    /// passes as the model is the language tag (`"EN"`).
    Hyperbolic,
    /// MiniMax: `{model, text, stream, output_format, voice_setting: {voice_id,
    /// speed}}`, answered with hex-encoded audio under `data.audio` beside a
    /// `base_resp` status that can report a failure under HTTP 200.
    MiniMax,
}

/// Which body a transcription endpoint takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TranscriptionBody {
    /// OpenAI: a `multipart/form-data` upload with the audio as a file part
    /// beside `model`, `language`, `prompt` and `temperature`.
    Multipart,
    /// OpenRouter: a JSON body whose audio rides base64-encoded under
    /// `input_audio`, with its container format beside it
    /// (`{"input_audio": {"data": "…", "format": "mp3"}, "model": …}`).
    /// The gateway's speech-to-text route serves only this shape, and has no
    /// top-level `prompt` field at all.
    InputAudioJson,
}

/// Which field a dialect takes an embedding width in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DimensionsField {
    /// The OpenAI-compatible `dimensions` field.
    Dimensions,
    /// Mistral's `output_dimension`.
    OutputDimension,
    /// The server ignores any width field, so none is sent (`llama-server`
    /// reads no such field and would answer 200 with the native width).
    Ignored,
}

impl DimensionsField {
    /// The body field a requested width goes in, or `None` when the dialect
    /// reads no width field at all.
    ///
    /// The encoder puts a width in this field and a refusal names it, so
    /// both spell it from here rather than from two matching literals.
    pub const fn name(self) -> Option<&'static str> {
        match self {
            Self::Dimensions => Some("dimensions"),
            Self::OutputDimension => Some("output_dimension"),
            Self::Ignored => None,
        }
    }
}

/// Which widths a request may name for one embedding model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcceptedWidths {
    /// The model emits one width and reads no width field, so any value but
    /// its own native width is a request for a parameter the provider does
    /// not accept there, and is refused as a request error.
    Fixed,
    /// The model truncates to any width in `min..=max`, and anything else is
    /// refused with [`requirement`](Self::Range::requirement).
    Range {
        /// Narrowest width the provider honours.
        min: usize,
        /// Widest width the provider honours.
        max: usize,
        /// Static error clause describing the accepted bounds.
        /// Must agree with `min` and `max`.
        requirement: &'static str,
    },
}

/// One embedding model's width contract: the width it returns unasked, and
/// the widths it will honour when asked.
///
/// Stated per model rather than per dialect because a dialect serves models
/// of different widths, and a model's default is not always its maximum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ModelWidth {
    /// The model identifier, as the `model` field spells it.
    pub model: &'static str,
    /// Default width reported when no width is requested, or `None` if unknown.
    /// Unknown widths report zero as the embedding model's `ndims`.
    pub default: Option<usize>,
    /// The widths a request may name.
    pub accepted: AcceptedWidths,
}

/// Reranking endpoint policy. An empty [`Self::path`] disables reranking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct RerankQuirks {
    /// The rerank path, or empty when the dialect offers none.
    pub path: &'static str,
    /// Most documents the provider accepts in one request.
    pub max_documents: usize,
    /// Whether the model is a body field.
    pub sends_model_field: bool,
}

impl RerankQuirks {
    /// The signal for a dialect with no reranking endpoint.
    pub const fn unsupported() -> Self {
        Self {
            path: "",
            max_documents: 0,
            sends_model_field: true,
        }
    }
}

/// What a dialect's embeddings endpoint accepts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct EmbeddingQuirks {
    /// Most inputs the provider embeds in one request.
    pub max_documents: usize,
    /// Whether a successful reply must carry usage.
    pub requires_usage: bool,
    /// Whether the model is a body field (false for Azure, which addresses a
    /// deployment through the URL).
    pub sends_model_field: bool,
    /// Which field a requested width goes in.
    pub dimensions: DimensionsField,
    /// Model width contracts used for capability reporting and request validation.
    /// Consulted before the shared OpenAI model-width table.
    pub widths: &'static [ModelWidth],
    /// The `requirement` clause refusing a declared width of zero, or
    /// `None` for a dialect that lets zero through as rig's own "unknown"
    /// sentinel rather than a claim.
    pub refuse_zero_width: Option<&'static str>,
}

impl EmbeddingQuirks {
    /// OpenAI's own embeddings contract, which most dialects inherit.
    pub const fn openai() -> Self {
        Self {
            max_documents: 1024,
            requires_usage: true,
            sends_model_field: true,
            dimensions: DimensionsField::Dimensions,
            // Shared OpenAI model widths are resolved separately.
            widths: &[],
            // Zero represents an unknown width, not a requested dimension.
            refuse_zero_width: None,
        }
    }
}

impl super::SubRoute {
    /// Whether this sub-provider serves the endpoints that address the model
    /// through the URL (transcription, image generation).
    pub fn serves_model_routed_endpoints(&self) -> bool {
        matches!(self, Self::HFInference)
    }
}

impl OpenAIConfig {
    /// The embeddings wire for `model`.
    pub(crate) fn embedding(&self, model: impl Into<String>, ndims: Option<usize>) -> Embeddings {
        Embeddings::new(self.clone(), model, ndims)
    }

    /// The rerank wire for `model`.
    pub(crate) fn rerank(&self, model: impl Into<String>) -> Rerank {
        Rerank::new(self.clone(), model)
    }

    /// The transcription wire for `model`.
    pub(crate) fn transcription(&self, model: impl Into<String>) -> Transcriptions {
        Transcriptions::new(self.clone(), model)
    }

    /// The model-listing wire.
    pub(crate) fn models(&self) -> Models {
        Models::new(self.clone())
    }

    /// The credential-check wire.
    pub(crate) fn verify(&self) -> Verify {
        Verify::new(self.clone())
    }

    /// The image-generation wire for `model`.
    pub(crate) fn image_generation(&self, model: impl Into<String>) -> Images {
        Images::new(self.clone(), model)
    }

    /// The speech wire for `model`.
    pub(crate) fn audio_generation(&self, model: impl Into<String>) -> Speech {
        Speech::new(self.clone(), model)
    }

    /// The `api-version` a speech request carries.
    pub(crate) fn speech_api_version(&self) -> Option<&str> {
        self.audio_api_version
            .as_deref()
            .or(self.api_version.as_deref())
    }

    /// Resolve a fixed or model-addressed modality URL.
    /// Return an error if the selected sub-route does not serve model-routed endpoints.
    pub(crate) fn modality_uri(
        &self,
        endpoint: &str,
        fixed: &'static str,
        model: &str,
    ) -> Result<String, String> {
        if !self.dialect.quirks.model_is_modality_path {
            return Ok(self.uri(fixed, self.deployment(model)));
        }
        let route = self.route();
        if !route.serves_model_routed_endpoints() {
            return Err(format!(
                "{endpoint} endpoint is not supported yet for {route}"
            ));
        }
        Ok(format!(
            "{}/{}/models/{}",
            self.base_url.trim_end_matches('/'),
            route.slug(),
            model.trim_start_matches('/')
        ))
    }
}

/// The width contract of Mistral's embedding models.
///
/// `mistral-embed` is fixed at 1024 and reads no width field: Mistral
/// answers any other value with an error rather than truncating, so a
/// request naming one is refused before it is built. Codestral Embed is
/// configurable up to 3072, takes its width as `output_dimension`, and
/// returns 1536-wide vectors when a request names none.
///
/// The dated aliases are listed beside their rolling names because a caller
/// pinning `mistral-embed-2312` gets the same model, and a model absent from
/// this table reports `ndims() == 0`.
pub(super) const MISTRAL_EMBEDDING_WIDTHS: &[ModelWidth] = &[
    ModelWidth {
        model: crate::providers::mistral::embedding::MISTRAL_EMBED,
        default: Some(1_024),
        accepted: AcceptedWidths::Fixed,
    },
    ModelWidth {
        model: "mistral-embed-2312",
        default: Some(1_024),
        accepted: AcceptedWidths::Fixed,
    },
    ModelWidth {
        model: crate::providers::mistral::embedding::CODESTRAL_EMBED,
        default: Some(1_536),
        accepted: AcceptedWidths::Range {
            // Mistral documents only a ceiling. The floor is rig's own
            // "unknown" sentinel, which never reaches the wire.
            min: 0,
            max: 3_072,
            requirement: "to be at most 3072 for Codestral Embed",
        },
    },
    ModelWidth {
        model: "codestral-embed-2505",
        default: Some(1_536),
        accepted: AcceptedWidths::Range {
            min: 0,
            max: 3_072,
            requirement: "to be at most 3072 for Codestral Embed",
        },
    },
];

/// Doubleword embedding widths: 32 through 4096, defaulting to 4096.
/// Validate both bounds locally because out-of-range requests can be clamped or
/// inconsistently rejected by the service.
pub(super) const DOUBLEWORD_EMBEDDING_WIDTHS: &[ModelWidth] = &[ModelWidth {
    model: crate::providers::doubleword::QWEN3_EMBEDDING_8B,
    default: Some(4_096),
    accepted: AcceptedWidths::Range {
        min: 32,
        max: 4_096,
        requirement: "to be between 32 and 4096",
    },
}];

/// Encode an authenticated JSON POST with whole-response framing.
pub(crate) fn json_post(
    provider: &OpenAIConfig,
    path: &str,
    deployment: Option<&str>,
    body: &serde_json::Value,
) -> Result<Encoded, EncodeError> {
    json_post_to(provider, provider.uri(path, deployment), body)
}

/// [`json_post`] against an already-resolved URL, for the endpoints whose
/// URL is derived rather than a fixed path under the base.
fn json_post_to(
    provider: &OpenAIConfig,
    uri: String,
    body: &serde_json::Value,
) -> Result<Encoded, EncodeError> {
    let bytes = serde_json::to_vec(body)?;
    let builder = http::Request::post(uri).header("Content-Type", "application/json");
    encoded(provider, builder, Body::Bytes(bytes))
}

/// The `GET` whose status is the answer, for the two endpoints that send no
/// body: the model catalogue and the credential check.
fn get(provider: &OpenAIConfig, path: &str) -> Result<Encoded, EncodeError> {
    encoded(
        provider,
        http::Request::get(provider.uri(path, None)),
        Body::empty(),
    )
}

/// Authenticate and build a request, then apply its modality envelope hook.
/// Return construction or hook errors. Use whole-response framing and the
/// dialect's request-ID header.
pub(crate) fn encoded(
    provider: &OpenAIConfig,
    builder: http::request::Builder,
    body: Body,
) -> Result<Encoded, EncodeError> {
    let mut request = provider.authenticate(builder).body(body)?;
    if let Some(envelope) = provider
        .dialect
        .quirks
        .hooks
        .and_then(|hooks| hooks.modality_envelope)
    {
        envelope(provider, &mut request)?;
    }
    Ok(Encoded::new(request, Framing::Whole)
        .with_request_id_header(provider.dialect.request_id_header))
}

/// Refuse an embeddings request parameter the dialect does not accept.
fn unsupported_parameter(provider: &str, parameter: &str) -> EncodeError {
    EncodeError::request(format!(
        "{provider} embeddings do not support the `{parameter}` parameter"
    ))
}

/// The embeddings wire.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Embeddings {
    /// Which provider, and how to reach it.
    pub provider: OpenAIConfig,
    /// The embedding model.
    pub model: String,
    /// The width the caller asked for, when they named one rather than
    /// taking the model's default.
    pub ndims: Option<usize>,
}

impl Embeddings {
    /// The embeddings wire for `model`.
    pub fn new(provider: OpenAIConfig, model: impl Into<String>, ndims: Option<usize>) -> Self {
        Self {
            provider,
            model: model.into(),
            ndims,
        }
    }

    /// This model's width contract on this dialect, or `None` for a model
    /// the dialect does not document.
    fn model_width(&self) -> Option<&'static ModelWidth> {
        self.provider
            .dialect
            .quirks
            .embedding
            .widths
            .iter()
            .find(|width| width.model == self.model)
    }

    /// Resolve width from the caller, dialect table, then shared model table.
    /// Return zero when all are absent.
    fn resolved_ndims(&self) -> usize {
        self.ndims
            .or_else(|| self.model_width().and_then(|width| width.default))
            .or_else(|| model_dimensions_from_identifier(&self.model))
            .unwrap_or_default()
    }

    /// Validate declared widths against the dialect's zero-width and model policies.
    /// Return a request error for unsupported widths; unknown models are unchecked.
    fn refuse_unhonourable_width(&self) -> Result<(), EncodeError> {
        let quirks = &self.provider.dialect.quirks.embedding;
        let provider = self.provider.dialect.name;
        let invalid = |requirement, parameter| {
            EncodeError::request(format!(
                "{provider} embeddings require `{parameter}` {requirement}"
            ))
        };
        // A dialect that reads no width field has nothing to refuse: the
        // caller's number never reaches the wire, and the shared driver
        // catches the disagreement against the reply instead.
        let Some(parameter) = quirks.dimensions.name() else {
            return Ok(());
        };
        let Some(declared) = self.ndims else {
            return Ok(());
        };
        if declared == 0 {
            return match quirks.refuse_zero_width {
                Some(requirement) => Err(invalid(requirement, parameter)),
                None => Ok(()),
            };
        }
        // A model the dialect does not document: the caller's width is the
        // only width there is, so it goes out unvalidated and the API rules.
        let Some(width) = self.model_width() else {
            return Ok(());
        };
        // Native widths require no truncation parameter.
        if width.default == Some(declared) {
            return Ok(());
        }
        match width.accepted {
            AcceptedWidths::Fixed => Err(unsupported_parameter(provider, parameter)),
            AcceptedWidths::Range { min, max, .. } if (min..=max).contains(&declared) => Ok(()),
            AcceptedWidths::Range { requirement, .. } => Err(invalid(requirement, parameter)),
        }
    }

    /// The width to send, in the field this dialect spells it with.
    ///
    /// OpenAI's legacy Ada model does not accept a width at all, and
    /// `llama-server` reads no width field, so neither is sent one.
    fn requested_width(&self) -> Option<(&'static str, usize)> {
        let field = self.provider.dialect.quirks.embedding.dimensions.name()?;
        if self.model == crate::providers::openai::embedding::TEXT_EMBEDDING_ADA_002 {
            return None;
        }
        // Unknown widths are metadata sentinels, not request parameters.
        let ndims = match self.resolved_ndims() {
            0 => return None,
            ndims => ndims,
        };
        // A fixed-width model reads no width field, and a documented model
        // asked for nothing emits its native width unasked. A width the
        // caller named goes out as asked.
        if self.model_width().is_some_and(|width| {
            width.accepted == AcceptedWidths::Fixed
                || (self.ndims.is_none() && width.default == Some(ndims))
        }) {
            return None;
        }
        Some((field, ndims))
    }
}

/// Decode embedding vectors and usage, enforcing the dialect's usage requirement.
#[derive(Default)]
pub struct EmbeddingsDecoder {
    /// Whether this dialect's reply must carry usage.
    requires_usage: bool,
    provider: &'static str,
    model: String,
}

/// A reply's vectors in request order. Every entry must name a distinct input
/// position `0..n`; dialects that omit `index` on every entry are normalized
/// to arrival positions in [`EmbeddingsDecoder::classify`].
fn in_request_order(
    data: Vec<super::super::embedding::EmbeddingData>,
    provider: &str,
) -> Result<Vec<Vec<f64>>, ProviderError> {
    let mut ordered: Vec<Option<Vec<f64>>> = vec![None; data.len()];
    for datum in data {
        let slot = ordered
            .get_mut(datum.index)
            .filter(|slot| slot.is_none())
            .ok_or_else(|| {
                ProviderError::Response(format!(
                    "{provider} embedding response has a missing, repeated or out-of-range index"
                ))
            })?;
        *slot = Some(datum.embedding);
    }
    Ok(ordered.into_iter().flatten().collect())
}

impl Decoder<Embedding> for EmbeddingsDecoder {
    type Event = CompatibleEmbeddingResponse;

    fn classify(&self, frame: WireFrame) -> WireEvent<Self::Event> {
        #[derive(Deserialize)]
        struct Indexed {
            data: Vec<Entry>,
        }
        #[derive(Deserialize)]
        struct Entry {
            index: Option<usize>,
        }
        let frame = frame.as_str();
        let mut event = match classify_untyped_line::<Self::Event>(frame.as_bytes()) {
            WireEvent::Known(event) => event,
            other => return other,
        };
        let indexed = match classify_untyped_line::<Indexed>(frame.as_bytes()) {
            WireEvent::Known(indexed) => indexed,
            WireEvent::Corrupt(err) => return WireEvent::Corrupt(err),
            WireEvent::Unknown { event_type, value } => {
                return WireEvent::Unknown { event_type, value };
            }
        };
        if indexed.data.len() != event.data.len() {
            let invalid = event.data.len();
            for datum in &mut event.data {
                datum.index = invalid;
            }
        } else if indexed.data.iter().all(|entry| entry.index.is_none()) {
            for (position, datum) in event.data.iter_mut().enumerate() {
                datum.index = position;
            }
        } else {
            let invalid = event.data.len();
            for (datum, entry) in event.data.iter_mut().zip(indexed.data) {
                if entry.index.is_none() {
                    datum.index = invalid;
                }
            }
        }
        WireEvent::Known(event)
    }

    fn decode(
        &mut self,
        event: Self::Event,
        out: Out<'_, Embedding>,
    ) -> Result<Flow, ProviderError> {
        if event.usage.is_none() && self.requires_usage {
            return Err(ProviderError::Response(format!(
                "{} embedding response omitted required usage",
                self.provider
            )));
        }
        let usage = event.usage.as_ref().map(Into::into).unwrap_or_default();
        let vectors = in_request_order(event.data, self.provider)?;
        let model = if event.model.is_empty() {
            self.model.clone()
        } else {
            event.model
        };
        Ok(out.end(embeddings::EmbeddingResponse {
            model: Some(model),
            usage,
            ..embeddings::EmbeddingResponse::from_vectors(vectors)
        }))
    }
}

impl Wire for Embeddings {
    type Op = Embedding;
    type Payload = crate::wire::Encoded;
    type Frame = crate::wire::WireFrame;
    type Event = CompatibleEmbeddingResponse;
    type Decoder = EmbeddingsDecoder;
    type Reassembler = crate::wire::document::Unreassembled;

    /// Only an explicit nonzero declaration permits reply-width mismatch checks.
    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new(self.provider.dialect.name)
            .model(self.model.as_str())
            .capabilities(
                Capabilities::embedding(
                    self.provider.dialect.quirks.embedding.max_documents,
                    self.resolved_ndims(),
                )
                .declaring(self.ndims),
            )
    }

    fn encode(&self, request: Vec<String>, _mode: Mode) -> Result<Encoded, EncodeError> {
        let quirks = &self.provider.dialect.quirks.embedding;
        self.refuse_unhonourable_width()?;

        let mut body = set_fields([
            ("input", Some(serde_json::json!(request))),
            (
                "model",
                quirks
                    .sends_model_field
                    .then(|| serde_json::json!(self.model)),
            ),
        ]);
        if let Some((field, ndims)) = self.requested_width() {
            body.insert(field.to_owned(), serde_json::json!(ndims));
        }

        json_post(
            &self.provider,
            self.provider.dialect.quirks.embeddings_path,
            self.provider.deployment(&self.model),
            &serde_json::Value::Object(body),
        )
    }

    fn decoder(&self) -> Self::Decoder {
        EmbeddingsDecoder {
            requires_usage: self.provider.dialect.quirks.embedding.requires_usage,
            provider: self.provider.dialect.name,
            model: self.model.clone(),
        }
    }
}

/// Transcription requests encoded as multipart or input-audio JSON.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Transcriptions {
    /// Which provider, and how to reach it.
    pub provider: OpenAIConfig,
    /// Transcription model or Azure deployment identifier.
    pub model: String,
}

impl Transcriptions {
    /// The transcription wire for `model`.
    pub fn new(provider: OpenAIConfig, model: impl Into<String>) -> Self {
        Self {
            provider,
            model: model.into(),
        }
    }

    /// OpenAI's multipart upload: the audio as a file part beside the
    /// per-request options.
    fn multipart_body(&self, request: TranscriptionRequest) -> Result<Body, EncodeError> {
        use crate::http_client::MultipartForm;
        use crate::http_client::multipart::Part;

        let mut form = MultipartForm::new();
        // Azure addresses its deployment through the URL rather than the form.
        if self.provider.deployment(&self.model).is_none() {
            form = form.text("model", self.model.clone());
        }
        let mut file_part = Part::bytes("file", request.data).filename(request.filename.clone());
        if let Some(mime_str) = request.content_type.as_deref() {
            let parsed: mime::Mime = mime_str.parse().map_err(|err| {
                EncodeError::request(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("invalid transcription content_type: {err}"),
                ))
            })?;
            file_part = file_part.content_type(parsed);
        }
        form = form.part(file_part);
        if let Some(language) = request.language {
            form = form.text("language", language);
        }
        if let Some(prompt) = request.prompt {
            form = form.text("prompt", prompt);
        }
        if let Some(temperature) = request.temperature {
            form = form.text("temperature", temperature.to_string());
        }
        if let Some(additional_params) = request.additional_params {
            for (name, value) in additional_params_object(&additional_params)? {
                match value {
                    // Arrays go as one `name[]` field per item, the form
                    // encoding these endpoints read for lists such as
                    // `timestamp_granularities`.
                    serde_json::Value::Array(items) => {
                        for item in items {
                            form = form.text(format!("{name}[]"), form_text(item));
                        }
                    }
                    other => form = form.text(name.clone(), form_text(other)),
                }
            }
        }
        Ok(Body::Multipart(form))
    }

    /// Encode base64 audio under `input_audio`, inferring format from the filename.
    /// Reject top-level prompts and non-object additional parameters.
    fn input_audio_body(&self, request: TranscriptionRequest) -> Result<Body, EncodeError> {
        use base64::Engine;

        if request.prompt.is_some() {
            return Err(EncodeError::request(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "OpenRouter STT does not support a top-level prompt field. \
                     Provider-specific prompt options can be passed via `additional_params`. \
                     Example: {\"provider\": {\"options\": {\"<provider>\": {\"prompt\": \"<text>\"}}}}",
            )));
        }

        let format = request
            .content_type
            .as_deref()
            .and_then(audio_format_from_mime)
            .unwrap_or_else(|| audio_format_of(&request.filename));
        let mut body = serde_json::Map::new();
        body.insert("model".to_owned(), serde_json::json!(self.model));
        body.insert(
            "input_audio".to_owned(),
            serde_json::json!({
                "data": base64::engine::general_purpose::STANDARD.encode(&request.data),
                "format": format,
            }),
        );
        if let Some(language) = request.language {
            body.insert("language".to_owned(), serde_json::json!(language));
        }
        if let Some(temperature) = request.temperature {
            body.insert("temperature".to_owned(), serde_json::json!(temperature));
        }
        if let Some(additional_params) = request.additional_params {
            for (name, value) in additional_params_object(&additional_params)? {
                body.insert(name.clone(), value.clone());
            }
        }
        Ok(Body::Bytes(serde_json::to_vec(
            &serde_json::Value::Object(body),
        )?))
    }
}

/// A form field's text: strings as they are, without JSON quotation marks,
/// and other values as JSON.
fn form_text(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::String(value) => value.clone(),
        other => other.to_string(),
    }
}

/// A transcription request's `additional_params`, as an object.
fn additional_params_object(
    params: &serde_json::Value,
) -> Result<&serde_json::Map<String, serde_json::Value>, EncodeError> {
    params.as_object().ok_or_else(|| {
        EncodeError::request(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "additional transcription parameters must be a JSON object",
        ))
    })
}

/// Map a container MIME type to the short format name `input_audio.format` expects.
fn audio_format_from_mime(content_type: &str) -> Option<&'static str> {
    let base = content_type
        .split(';')
        .next()
        .unwrap_or(content_type)
        .trim()
        .to_ascii_lowercase();
    match base.as_str() {
        "audio/wav" | "audio/wave" | "audio/x-wav" => Some("wav"),
        "audio/webm" => Some("webm"),
        "audio/mpeg" | "audio/mp3" => Some("mp3"),
        "audio/flac" | "audio/x-flac" => Some("flac"),
        "audio/mp4" | "audio/m4a" | "audio/x-m4a" => Some("m4a"),
        "audio/ogg" | "audio/opus" => Some("ogg"),
        "audio/aac" => Some("aac"),
        _ => None,
    }
}

/// Infer the audio container from a case-insensitive filename extension.
/// Unknown or absent extensions default to `wav`.
fn audio_format_of(filename: &str) -> &'static str {
    let extension = std::path::Path::new(filename)
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .map(str::to_ascii_lowercase);
    match extension.as_deref() {
        Some("mp3") => "mp3",
        Some("flac") => "flac",
        Some("m4a") => "m4a",
        Some("ogg") => "ogg",
        Some("webm") => "webm",
        Some("aac") => "aac",
        _ => "wav",
    }
}

impl Wire for Transcriptions {
    type Op = Transcription;
    type Payload = crate::wire::Encoded;
    type Frame = crate::wire::WireFrame;
    type Event = crate::providers::openai::transcription::TranscriptionResponse;
    type Decoder = DocumentDecoder<Transcription, Self::Event>;
    type Reassembler = crate::wire::document::Unreassembled;

    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new(self.provider.dialect.name).model(self.model.as_str())
    }

    fn encode(&self, request: TranscriptionRequest, _mode: Mode) -> Result<Encoded, EncodeError> {
        let uri = self
            .provider
            .modality_uri(
                "transcription",
                self.provider.dialect.quirks.transcription_path,
                &self.model,
            )
            .map_err(EncodeError::request)?;
        let builder = http::Request::post(uri);
        let (builder, body) = match self.provider.dialect.quirks.transcription_body {
            TranscriptionBody::Multipart => (builder, self.multipart_body(request)?),
            TranscriptionBody::InputAudioJson => (
                builder.header(http::header::CONTENT_TYPE, "application/json"),
                self.input_audio_body(request)?,
            ),
        };
        encoded(&self.provider, builder, body)
    }

    fn decoder(&self) -> Self::Decoder {
        DocumentDecoder::new(
            |body| classify_untyped_line(body.as_bytes()),
            |event| event.normalize(),
        )
    }
}

/// The image-generation wire.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Images {
    /// Which provider, and how to reach it.
    pub provider: OpenAIConfig,
    /// The image model.
    pub model: String,
}

impl Images {
    /// The image-generation wire for `model`.
    pub fn new(provider: OpenAIConfig, model: impl Into<String>) -> Self {
        Self {
            provider,
            model: model.into(),
        }
    }
}

/// The image-generation decoder.
///
/// Carries the dialect's [`ImageBody`] because the request shape names the
/// reply shape: most of this family answers with a JSON envelope, and
/// Hugging Face's router answers with the image bytes themselves.
#[derive(Default)]
pub struct ImagesDecoder {
    /// Which reply shape this dialect answers with.
    body: ImageBody,
}

/// One generated image, as every dialect on this wire returns it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageDatum {
    /// The image, base64-encoded.
    pub b64_json: String,
}

/// Base64 image represented as a string or an object with an `image` field.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ImagesReplyImage {
    /// Hyperbolic: `{"image": "<base64>"}`.
    Keyed {
        /// The image, base64-encoded.
        image: String,
    },
    /// Venice: the base64 payload itself.
    Bare(String),
}

impl ImagesReplyImage {
    /// The image's base64 payload, whichever form the dialect sent.
    pub fn base64(&self) -> &str {
        match self {
            Self::Keyed { image } => image,
            Self::Bare(image) => image,
        }
    }
}

/// JSON image reply accepting `data` and `images` arrays with optional metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImagesReply {
    /// The generated images, as OpenAI and xAI key them.
    #[serde(default)]
    pub data: Vec<ImageDatum>,
    /// The generated images, as Hyperbolic and Venice key them.
    #[serde(default)]
    pub images: Vec<ImagesReplyImage>,
    /// Whatever else the dialect sent (`created`, Venice's `id`/`timing`, and
    /// any field this build does not model), so the raw payload loses
    /// nothing.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl ImagesReply {
    /// The first image's base64 payload, whichever key the dialect used.
    pub fn first_base64(&self) -> Option<&str> {
        self.data
            .first()
            .map(|image| image.b64_json.as_str())
            .or_else(|| self.images.first().map(ImagesReplyImage::base64))
            .filter(|encoded| !encoded.is_empty())
    }
}

/// Generated images in a decoded JSON envelope or as raw bytes.
#[derive(Debug, Clone)]
pub enum ImagesEvent {
    /// A JSON envelope, as OpenAI, xAI and Hyperbolic answer.
    Json(ImagesReply),
    /// The image bytes themselves, with no envelope at all.
    Raw(Vec<u8>),
    /// A MiniMax reply body, decoded once its status envelope is checked.
    MiniMax(Vec<u8>),
}

impl Decoder<crate::operation::ImageGeneration> for ImagesDecoder {
    type Event = ImagesEvent;

    fn classify(&self, frame: WireFrame) -> WireEvent<Self::Event> {
        match self.body {
            // Preserve raw image bytes even when framing recognized valid UTF-8.
            ImageBody::HuggingFace => WireEvent::Known(ImagesEvent::Raw(frame.into_bytes())),
            ImageBody::MiniMax => WireEvent::Known(ImagesEvent::MiniMax(frame.into_bytes())),
            ImageBody::OpenAi | ImageBody::Xai | ImageBody::Hyperbolic | ImageBody::Venice => {
                classify_untyped_line(frame.as_str().as_bytes()).map(ImagesEvent::Json)
            }
        }
    }

    fn decode(
        &mut self,
        event: Self::Event,
        out: Out<'_, crate::operation::ImageGeneration>,
    ) -> Result<Flow, ProviderError> {
        use crate::image_generation::ImageGenerationResponse;
        use base64::Engine;

        let reply = match event {
            // The image is already the payload, and the reply is not a
            // document, so `raw` stays null rather than restating the bytes.
            ImagesEvent::Raw(image) => {
                return Ok(out.end(ImageGenerationResponse::new(image)));
            }
            ImagesEvent::MiniMax(body) => {
                let reply = crate::providers::minimax::decode_reply::<
                    crate::providers::minimax::image_generation::ImageGenerationReply,
                >(&body)?;
                return Ok(out.end(reply.into_response()?));
            }
            ImagesEvent::Json(reply) => reply,
        };
        let Some(encoded) = reply.first_base64() else {
            return Err(ProviderError::Response("missing image data".to_owned()));
        };
        let image = base64::prelude::BASE64_STANDARD
            .decode(encoded)
            .map_err(|error| ProviderError::Response(error.to_string()))?;
        Ok(out.end(ImageGenerationResponse::new(image)))
    }
}

impl Wire for Images {
    type Op = crate::operation::ImageGeneration;
    type Payload = crate::wire::Encoded;
    type Frame = crate::wire::WireFrame;
    type Event = ImagesEvent;
    type Decoder = ImagesDecoder;
    type Reassembler = crate::wire::document::Unreassembled;

    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new(self.provider.dialect.name).model(self.model.as_str())
    }

    fn encode(
        &self,
        request: crate::image_generation::ImageGenerationRequest,
        _mode: Mode,
    ) -> Result<Encoded, EncodeError> {
        if !request.images.is_empty() {
            return Err(EncodeError::request(
                "this image generation endpoint takes no reference images",
            ));
        }
        let mut body = match self.provider.dialect.quirks.image_body {
            // `response_format` is deliberately absent: it is no longer part
            // of OpenAI's request schema, which rejects it before it even
            // looks at the model. A compatible endpoint that still takes the
            // field gets it through `additional_params`.
            ImageBody::OpenAi => serde_json::json!({
                "model": self.model,
                "prompt": request.prompt,
                "size": format!("{}x{}", request.width, request.height),
            }),
            // xAI takes no `size` and answers with a URL unless asked for
            // base64, which is the only form this wire decodes.
            ImageBody::Xai => serde_json::json!({
                "model": self.model,
                "prompt": request.prompt,
                "response_format": "b64_json",
                "aspect_ratio": "1:1",
            }),
            ImageBody::Hyperbolic => serde_json::json!({
                "model_name": self.model,
                "prompt": request.prompt,
                "height": request.height,
                "width": request.width,
            }),
            ImageBody::Venice => serde_json::json!({
                "model": self.model,
                "prompt": request.prompt,
                "width": request.width,
                "height": request.height,
            }),
            ImageBody::MiniMax => {
                crate::providers::minimax::image_generation::request_body(&self.model, &request)?
            }
            // The model is addressed through the URL, not the body.
            ImageBody::HuggingFace => serde_json::json!({
                "inputs": request.prompt,
                "parameters": {
                    "width": request.width,
                    "height": request.height,
                },
            }),
        };
        // Merged last, so a caller can reach the endpoint's other parameters
        // and override what is derived above.
        if let Some(additional_params) = request.additional_params {
            body = crate::json_utils::merge(body, additional_params);
        }

        let uri = self
            .provider
            .modality_uri(
                "image generation",
                self.provider.dialect.quirks.image_generation_path,
                &self.model,
            )
            .map_err(EncodeError::request)?;
        json_post_to(&self.provider, uri, &body)
    }

    fn decoder(&self) -> Self::Decoder {
        ImagesDecoder {
            body: self.provider.dialect.quirks.image_body,
        }
    }
}

/// The speech wire.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Speech {
    /// Which provider, and how to reach it.
    pub provider: OpenAIConfig,
    /// The speech model.
    pub model: String,
}

impl Speech {
    /// The speech wire for `model`.
    pub fn new(provider: OpenAIConfig, model: impl Into<String>) -> Self {
        Self {
            provider,
            model: model.into(),
        }
    }
}

/// Decode raw audio or the dialect's base64 JSON envelope.
#[derive(Default)]
pub struct SpeechDecoder {
    /// Which reply shape this dialect answers with.
    body: SpeechBody,
}

/// Hyperbolic's speech reply: base64 in a JSON envelope rather than the
/// audio bytes themselves.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeechReply {
    /// The audio, base64-encoded.
    pub audio: String,
}

impl Decoder<crate::operation::AudioGeneration> for SpeechDecoder {
    type Event = Vec<u8>;

    fn classify(&self, frame: WireFrame) -> WireEvent<Self::Event> {
        // Interpretation selects raw audio or JSON decoding from the dialect.
        WireEvent::Known(frame.into_bytes())
    }

    fn decode(
        &mut self,
        event: Self::Event,
        mut out: Out<'_, crate::operation::AudioGeneration>,
    ) -> Result<Flow, ProviderError> {
        use base64::Engine;

        match self.body {
            // OpenAI and xAI answer with raw audio bytes; emit incrementally so
            // streaming calls yield chunks before EOF and unary calls fold them.
            SpeechBody::OpenAi | SpeechBody::Xai => {
                if !event.is_empty() {
                    out.event(bytes::Bytes::from(event));
                }
                Ok(Flow::More)
            }
            SpeechBody::MiniMax => {
                let reply = crate::providers::minimax::decode_reply::<
                    crate::providers::minimax::audio_generation::SpeechReply,
                >(&event)?;
                Ok(out.end(reply.into_response()?))
            }
            // Hyperbolic wraps it, base64-encoded, in a JSON envelope.
            SpeechBody::Hyperbolic => {
                let reply = serde_json::from_slice::<SpeechReply>(&event)
                    .map_err(|error| ProviderError::Response(error.to_string()))?;
                let audio = base64::prelude::BASE64_STANDARD
                    .decode(&reply.audio)
                    .map_err(|error| ProviderError::Response(error.to_string()))?;
                Ok(out.end(crate::audio_generation::AudioGenerationResponse::new(audio)))
            }
        }
    }

    fn eof(
        &mut self,
        out: Out<'_, crate::operation::AudioGeneration>,
    ) -> Result<Flow, ProviderError> {
        match self.body {
            SpeechBody::OpenAi | SpeechBody::Xai => Ok(out.end(
                crate::audio_generation::AudioGenerationResponse::new(Vec::new()),
            )),
            SpeechBody::MiniMax | SpeechBody::Hyperbolic => Ok(Flow::More),
        }
    }
}

impl Wire for Speech {
    type Op = crate::operation::AudioGeneration;
    type Payload = crate::wire::Encoded;
    type Frame = crate::wire::WireFrame;
    type Event = Vec<u8>;
    type Decoder = SpeechDecoder;
    type Reassembler = crate::wire::document::Unreassembled;

    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new(self.provider.dialect.name).model(self.model.as_str())
    }

    fn encode(
        &self,
        request: crate::audio_generation::AudioGenerationRequest,
        mode: Mode,
    ) -> Result<Encoded, EncodeError> {
        let mut additional_params = request.additional_params;
        if !matches!(self.provider.dialect.quirks.speech_body, SpeechBody::OpenAi) {
            if request.format.is_some() {
                return Err(EncodeError::request(format!(
                    "{} audio generation does not support typed `format`; pass provider-specific options via `additional_params`",
                    self.provider.dialect.name
                )));
            }
            if request.instructions.is_some() {
                return Err(EncodeError::request(format!(
                    "{} audio generation does not support `instructions`",
                    self.provider.dialect.name
                )));
            }
        }
        let mut body = match self.provider.dialect.quirks.speech_body {
            SpeechBody::OpenAi => {
                let mut obj = serde_json::Map::new();
                obj.insert("model".to_owned(), serde_json::json!(self.model));
                obj.insert("input".to_owned(), serde_json::json!(request.text));
                obj.insert("voice".to_owned(), serde_json::json!(request.voice));
                obj.insert("speed".to_owned(), serde_json::json!(request.speed));
                if let Some(format) = request.format {
                    obj.insert(
                        "response_format".to_owned(),
                        serde_json::json!(format.as_str()),
                    );
                }
                if let Some(instructions) = request.instructions {
                    obj.insert("instructions".to_owned(), serde_json::json!(instructions));
                }
                serde_json::Value::Object(obj)
            }
            // xAI requires a default voice when the caller leaves it empty.
            SpeechBody::Xai => serde_json::json!({
                "text": request.text,
                "voice_id": if request.voice.is_empty() { "eve" } else { request.voice.as_str() },
                "language": "en",
            }),
            // Hyperbolic addresses this endpoint by language, so the
            // identifier the caller passes as the model IS the language tag.
            SpeechBody::Hyperbolic => serde_json::json!({
                "language": self.model,
                "speaker": request.voice,
                "text": request.text,
                "speed": request.speed,
            }),
            // Only the non-streaming reply's hex audio is decoded.
            SpeechBody::MiniMax => serde_json::json!({
                "model": self.model,
                "text": request.text,
                "stream": false,
                "output_format": "hex",
                "voice_setting": {
                    "voice_id": request.voice,
                    "speed": request.speed,
                },
            }),
        };
        // A caller's `voice_setting` adds to the derived one, so setting the
        // volume keeps the voice.
        if let Some(derived) = body
            .get_mut("voice_setting")
            .and_then(serde_json::Value::as_object_mut)
            && let Some(params) = additional_params
                .as_mut()
                .and_then(serde_json::Value::as_object_mut)
            && let Some(serde_json::Value::Object(caller)) = params.get("voice_setting")
        {
            derived.extend(caller.clone());
            crate::json_utils::remove_preserving_order(params, "voice_setting");
        }
        // Caller parameters take precedence, including response format and instructions.
        if let Some(additional_params) = additional_params {
            body = crate::json_utils::merge(body, additional_params);
        }

        // Azure versions its speech endpoint separately from every other
        // route, so this one request carries its own `api-version`.
        let uri = self.provider.uri_versioned(
            self.provider.dialect.quirks.audio_generation_path,
            self.provider.deployment(&self.model),
            self.provider.speech_api_version(),
        );
        let mut encoded = json_post_to(&self.provider, uri, &body)?;
        if mode == Mode::Streaming
            && matches!(
                self.provider.dialect.quirks.speech_body,
                SpeechBody::OpenAi | SpeechBody::Xai
            )
        {
            encoded.framing = crate::wire::Framing::Chunks;
        }
        Ok(encoded)
    }

    fn decoder(&self) -> Self::Decoder {
        SpeechDecoder {
            body: self.provider.dialect.quirks.speech_body,
        }
    }
}

/// The model-listing wire.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Models {
    /// Which provider, and how to reach it.
    pub provider: OpenAIConfig,
}

impl Models {
    /// The model-listing wire.
    pub fn new(provider: OpenAIConfig) -> Self {
        Self { provider }
    }
}

/// Model-list entry with required `id` and optional metadata.
/// Context length prefers `context_window`, then `context_length`, then
/// `max_context_length`, then `max_model_len`, then `meta.n_ctx`. Top-level
/// output limits take precedence over `top_provider`.
#[derive(Debug, Deserialize)]
pub struct ModelEntry {
    pub id: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    /// Mistral labels the model kind `type` (`base`, `fine-tuned`).
    #[serde(default, rename = "type")]
    pub kind: Option<String>,
    #[serde(default)]
    pub created: Option<u64>,
    #[serde(default)]
    pub owned_by: Option<String>,
    #[serde(default)]
    pub context_window: Option<u32>,
    #[serde(default)]
    pub context_length: Option<u32>,
    #[serde(default)]
    pub max_context_length: Option<u32>,
    /// vLLM's window, as `--max-model-len` sets it.
    #[serde(default)]
    pub max_model_len: Option<u32>,
    #[serde(default)]
    pub meta: Option<LlamaCppMeta>,
    #[serde(default)]
    pub max_completion_tokens: Option<u32>,
    #[serde(default)]
    pub top_provider: Option<TopProvider>,
}

/// llama.cpp's per-model block. Only `n_ctx`, the window one request gets,
/// is read: `n_ctx_train` is the length the model was trained to, which the
/// server may run shorter.
#[derive(Debug, Deserialize)]
pub struct LlamaCppMeta {
    #[serde(default)]
    pub n_ctx: Option<u32>,
}

/// OpenRouter's per-entry routing block. Only the output ceiling is read;
/// the rest of the block is routing detail [`ModelInfo`] has no slot for.
#[derive(Debug, Deserialize)]
pub struct TopProvider {
    #[serde(default)]
    pub max_completion_tokens: Option<u32>,
}

impl From<ModelEntry> for ModelInfo {
    fn from(entry: ModelEntry) -> Self {
        let mut model = ModelInfo::from_id(entry.id);
        model.name = entry.name;
        model.description = entry.description;
        model.r#type = entry.kind;
        model.created_at = entry.created;
        model.owned_by = entry.owned_by;
        model.context_length = entry
            .context_window
            .or(entry.context_length)
            .or(entry.max_context_length)
            .or(entry.max_model_len)
            .or(entry.meta.and_then(|meta| meta.n_ctx));
        model.max_output_tokens = entry.max_completion_tokens.or_else(|| {
            entry
                .top_provider
                .and_then(|provider| provider.max_completion_tokens)
        });
        model
    }
}

/// The `{ "data": [...] }` envelope.
#[derive(Debug, Deserialize)]
pub struct ModelsReply {
    #[serde(default)]
    pub data: Vec<ModelEntry>,
}

/// Reads a listing reply with the dialect's `model_listing` hook, or as
/// the `{ "data": [...] }` envelope when the dialect has none.
pub struct ModelsDecoder(Option<super::ModelCatalogue>);

impl Decoder<ModelListing> for ModelsDecoder {
    type Event = ModelList;

    fn classify(&self, frame: WireFrame) -> WireEvent<Self::Event> {
        let body = frame.as_str();
        match self.0 {
            Some(read) => classify_untyped_line(body.as_bytes()).map(read),
            None => classify_untyped_line::<ModelsReply>(body.as_bytes())
                .map(|reply| reply.data.into_iter().map(ModelInfo::from).collect())
                .map(ModelList::new),
        }
    }

    fn decode(
        &mut self,
        models: Self::Event,
        out: Out<'_, ModelListing>,
    ) -> Result<Flow, ProviderError> {
        Ok(out.end(ModelList::new(models.data)))
    }
}

impl Wire for Models {
    type Op = ModelListing;
    type Payload = crate::wire::Encoded;
    type Frame = crate::wire::WireFrame;
    type Event = ModelList;
    type Decoder = ModelsDecoder;
    type Reassembler = crate::wire::document::Unreassembled;

    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new(self.provider.dialect.name)
    }

    /// The catalogue is one page, so a cursor never follows.
    fn encode(&self, _cursor: Option<String>, _mode: Mode) -> Result<Encoded, EncodeError> {
        get(&self.provider, self.provider.dialect.quirks.models_path)
    }

    fn decoder(&self) -> Self::Decoder {
        ModelsDecoder(
            self.provider
                .dialect
                .quirks
                .hooks
                .and_then(|hooks| hooks.model_listing),
        )
    }
}

/// Rerank documents with `{model, query, documents, top_n}` requests.
/// The dialect must configure a nonempty reranking path.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rerank {
    /// Which provider, and how to reach it.
    pub provider: OpenAIConfig,
    /// The reranker model.
    pub model: String,
    /// Return only the `top_n` highest-scoring documents, when the caller
    /// asked for a cut.
    pub top_n: Option<usize>,
}

impl Rerank {
    /// The rerank wire for `model`.
    pub fn new(provider: OpenAIConfig, model: impl Into<String>) -> Self {
        Self {
            provider,
            model: model.into(),
            top_n: None,
        }
    }

    /// Ask the server to return only the `top_n` highest-scoring documents.
    pub fn with_top_n(mut self, top_n: usize) -> Self {
        self.top_n = Some(top_n);
        self
    }
}

/// Scored input document accepting `relevance_score` or `score` as its score key.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankResultEntry {
    /// Which input document this scored.
    pub index: usize,
    /// The score.
    #[serde(alias = "score")]
    pub relevance_score: f64,
    /// Present only on servers that echo the document back; llama.cpp does
    /// not on this path.
    #[serde(default, alias = "text")]
    pub document: Option<String>,
}

/// What a rerank reply reports besides its ranking.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RerankUsage {
    /// Tokens the query and documents cost.
    #[serde(default)]
    pub prompt_tokens: u64,
    /// Total tokens, as the provider reported them.
    #[serde(default)]
    pub total_tokens: u64,
}

/// The rerank reply.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankReply {
    /// The model the server ranked with, when it named one.
    #[serde(default)]
    pub model: Option<String>,
    /// The ranking.
    pub results: Vec<RerankResultEntry>,
    /// What it cost.
    #[serde(default)]
    pub usage: Option<RerankUsage>,
}

impl Wire for Rerank {
    type Op = RerankOp;
    type Payload = crate::wire::Encoded;
    type Frame = crate::wire::WireFrame;
    type Event = RerankReply;
    type Decoder = DocumentDecoder<RerankOp, Self::Event>;
    type Reassembler = crate::wire::document::Unreassembled;

    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new(self.provider.dialect.name)
            .model(self.model.as_str())
            .capabilities(Capabilities::rerank(
                self.provider.dialect.quirks.rerank.max_documents,
            ))
    }

    fn encode(
        &self,
        request: crate::operation::RerankRequest,
        _mode: Mode,
    ) -> Result<Encoded, EncodeError> {
        let quirks = &self.provider.dialect.quirks.rerank;
        // An empty path explicitly disables reranking.
        if quirks.path.is_empty() {
            return Err(EncodeError::request(format!(
                "{} offers no reranking endpoint",
                self.provider.dialect.name
            )));
        }
        let body = set_fields([
            ("query", Some(serde_json::json!(request.query))),
            ("documents", Some(serde_json::json!(request.documents))),
            (
                "model",
                quirks
                    .sends_model_field
                    .then(|| serde_json::json!(self.model)),
            ),
            ("top_n", self.top_n.map(|top_n| serde_json::json!(top_n))),
        ]);

        json_post(
            &self.provider,
            quirks.path,
            self.provider.deployment(&self.model),
            &serde_json::Value::Object(body),
        )
    }

    fn decoder(&self) -> Self::Decoder {
        DocumentDecoder::new(
            |body| classify_untyped_line(body.as_bytes()),
            |event| {
                let usage = event
                    .usage
                    .map(|usage| crate::completion::Usage {
                        input_tokens: Some(usage.prompt_tokens),
                        total_tokens: Some(usage.total_tokens),
                        ..Default::default()
                    })
                    .unwrap_or_default();
                let results = event
                    .results
                    .into_iter()
                    .map(|result| crate::rerank::RerankResult {
                        index: result.index,
                        document: result.document,
                        relevance_score: result.relevance_score,
                    })
                    .collect();
                Ok(crate::rerank::RerankResponse {
                    model: event.model,
                    usage,
                    ..crate::rerank::RerankResponse::new(results)
                })
            },
        )
    }
}

/// The credential-check wire: a `GET` whose status is the answer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Verify {
    /// Which provider, and how to reach it.
    pub provider: OpenAIConfig,
}

impl Verify {
    /// The credential-check wire.
    pub fn new(provider: OpenAIConfig) -> Self {
        Self { provider }
    }
}

pub use crate::operation::VerifyDecoder;

impl Wire for Verify {
    type Op = VerifyOp;
    type Payload = crate::wire::Encoded;
    type Frame = crate::wire::WireFrame;
    type Event = ();
    type Decoder = VerifyDecoder;
    type Reassembler = crate::wire::document::Unreassembled;

    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new(self.provider.dialect.name)
    }

    fn encode(&self, _request: (), _mode: Mode) -> Result<Encoded, EncodeError> {
        let path = self.provider.dialect.quirks.verify_path;
        if path.is_empty() {
            return Err(EncodeError::request(format!(
                "{} offers no endpoint that checks a credential without consuming tokens",
                self.provider.dialect.name
            )));
        }
        get(&self.provider, path)
    }

    fn decoder(&self) -> Self::Decoder {
        VerifyDecoder
    }
}

#[cfg(test)]
mod tests;
