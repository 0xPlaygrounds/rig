//! Google Cloud Text-to-Speech wire (`POST /text:synthesize`) for the
//! [`AudioGeneration`] operation.
//!
//! Supports both Chirp 3 HD voices and Gemini TTS models served through Cloud
//! TTS, with configurable regional endpoints (such as
//! `https://us-texttospeech.googleapis.com/v1`) and transport-level signing
//! via [`Signed`](crate::driver::Signed) / [`HttpCredentialSource`](crate::driver::HttpCredentialSource).
//!
//! ```no_run
//! use rig_core::audio_generation::AudioGenerationRequestBuilder;
//! use rig_core::driver::{Model, Signed, StaticBearer};
//! use rig_core::providers::google_tts::GoogleTts;
//!
//! # async fn example(http: rig_core::http_client::DynHttpClient) -> Result<(), Box<dyn std::error::Error>> {
//! let wire = GoogleTts::regional("us")?.with_language("en-US");
//! let transport = Signed::new(http, StaticBearer::new("ya29.example"));
//! let model = Model::new(wire, transport);
//! let req = AudioGenerationRequestBuilder::new("Hello.", "en-US-Chirp3-HD-Aoede").build();
//! let reply = model.call(req).await?;
//! # let _ = reply;
//! # Ok(())
//! # }
//! ```

use base64::Engine as _;
use base64::prelude::BASE64_STANDARD;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::audio_generation::{AudioEncoding, AudioGenerationRequest, AudioGenerationResponse};
use crate::error::{EncodeError, ProviderError};
use crate::operation::AudioGeneration;
use crate::wire::{
    Body, Descriptor, DocumentDecoder, Encoded, Framing, Mode, Wire, WireEvent, WireFrame,
};

/// Default global Google Cloud Text-to-Speech endpoint.
pub const DEFAULT_BASE_URL: &str = "https://texttospeech.googleapis.com/v1";

/// Provider descriptor name used in normalized responses and telemetry.
pub const PROVIDER_NAME: &str = "gcp.tts";

/// Wire for Google Cloud Text-to-Speech (`POST {base_url}/text:synthesize`).
///
/// Credentials are not stored on the wire: attach an
/// [`HttpCredentialSource`](crate::driver::HttpCredentialSource) through
/// [`Signed`](crate::driver::Signed) (or `rig_vertexai::VertexAi::google_tts`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoogleTts {
    /// Base API URL (default [`DEFAULT_BASE_URL`]).
    pub base_url: String,
    /// Optional BCP-47 language code sent as `voice.languageCode` (for example
    /// `"en-US"` or `"es-US"`).
    pub language_code: Option<String>,
    /// Optional Gemini TTS model name sent as `voice.modelName` (for example
    /// `"gemini-2.5-flash-tts"`). Leave `None` for Chirp 3 HD and standard
    /// Cloud TTS voices.
    pub model: Option<String>,
    /// Optional sample rate in Hz sent as `audioConfig.sampleRateHertz`.
    pub sample_rate_hz: Option<u32>,
}

impl Default for GoogleTts {
    fn default() -> Self {
        Self::global()
    }
}

impl GoogleTts {
    /// Wire targeting the global endpoint ([`DEFAULT_BASE_URL`]).
    #[must_use]
    pub fn global() -> Self {
        Self {
            base_url: DEFAULT_BASE_URL.to_owned(),
            language_code: None,
            model: None,
            sample_rate_hz: None,
        }
    }

    /// Wire targeting a regional Cloud TTS endpoint
    /// (`https://{region}-texttospeech.googleapis.com/v1`, for example `"us"`
    /// or `"eu"`).
    ///
    /// # Errors
    /// Returns [`EncodeError`] when `region` is empty or contains invalid
    /// hostname characters.
    pub fn regional(region: &str) -> Result<Self, EncodeError> {
        let valid = !region.is_empty()
            && region
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-')
            && !region.starts_with('-')
            && !region.ends_with('-');
        if !valid {
            return Err(EncodeError::request(format!(
                "invalid Google Cloud TTS region `{region}`"
            )));
        }
        Ok(Self {
            base_url: format!("https://{region}-texttospeech.googleapis.com/v1"),
            ..Self::global()
        })
    }

    /// Override the base URL explicitly (for regional endpoints, proxies, or
    /// local test servers).
    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into();
        self
    }

    /// Set the BCP-47 language code sent in `voice.languageCode`.
    #[must_use]
    pub fn with_language(mut self, language_code: impl Into<String>) -> Self {
        self.language_code = Some(language_code.into());
        self
    }

    /// Set the Gemini TTS model name sent in `voice.modelName`.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Set `audioConfig.sampleRateHertz`.
    #[must_use]
    pub fn with_sample_rate_hz(mut self, sample_rate_hz: u32) -> Self {
        self.sample_rate_hz = Some(sample_rate_hz);
        self
    }
}

/// JSON reply from `POST /text:synthesize`.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SynthesizeResponse {
    /// Base64-encoded synthesized audio bytes.
    pub audio_content: String,
}

fn cloud_tts_encoding(format: Option<&AudioEncoding>) -> &str {
    match format {
        // Default LINEAR16 returns a RIFF/WAVE container.
        None | Some(AudioEncoding::Wav) => "LINEAR16",
        Some(AudioEncoding::Pcm) => "PCM",
        Some(AudioEncoding::Mp3) => "MP3",
        Some(AudioEncoding::Opus) => "OGG_OPUS",
        Some(AudioEncoding::Aac) => "AAC",
        Some(AudioEncoding::Flac) => "FLAC",
        Some(AudioEncoding::Other(other)) => other.as_str(),
    }
}

fn infer_language_from_voice(voice: &str) -> Option<String> {
    let mut parts = voice.split('-');
    let lang = parts.next()?;
    let region = parts.next()?;
    if (lang.len() == 2 || lang.len() == 3)
        && lang.bytes().all(|b| b.is_ascii_alphabetic())
        && (region.len() == 2 || region.len() == 3)
        && region.bytes().all(|b| b.is_ascii_alphanumeric())
    {
        Some(format!("{lang}-{region}"))
    } else {
        None
    }
}

fn validate_base_url(base_url: &str) -> Result<String, EncodeError> {
    let trimmed = base_url.trim().trim_end_matches('/');
    let parsed = url::Url::parse(trimmed)
        .map_err(|err| EncodeError::request(format!("invalid Google Cloud TTS base_url: {err}")))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(EncodeError::request(
            "Google Cloud TTS base_url must use http or https",
        ));
    }
    Ok(format!("{trimmed}/text:synthesize"))
}

impl Wire for GoogleTts {
    type Op = AudioGeneration;
    type Payload = Encoded;
    type Frame = WireFrame;
    type Event = SynthesizeResponse;
    type Decoder = DocumentDecoder<AudioGeneration, SynthesizeResponse>;
    type Reassembler = crate::wire::document::Unreassembled;

    fn describe(&self) -> Descriptor<'_> {
        let desc = Descriptor::new(PROVIDER_NAME);
        match &self.model {
            Some(model) => desc.model(model.as_str()),
            None => desc,
        }
    }

    fn encode(&self, request: AudioGenerationRequest, _mode: Mode) -> Result<Encoded, EncodeError> {
        let uri = validate_base_url(&self.base_url)?;
        if request.text.trim().is_empty() {
            return Err(EncodeError::request(
                "Google Cloud TTS input text must not be empty",
            ));
        }
        let mut input = Map::new();
        input.insert("text".to_owned(), Value::String(request.text));
        if let Some(instructions) = request.instructions {
            input.insert("prompt".to_owned(), Value::String(instructions));
        }

        let mut voice = Map::new();
        let language = self
            .language_code
            .clone()
            .or_else(|| infer_language_from_voice(&request.voice));
        if let Some(language) = language {
            voice.insert("languageCode".to_owned(), Value::String(language));
        }
        if !request.voice.trim().is_empty() {
            voice.insert("name".to_owned(), Value::String(request.voice));
        }
        if let Some(model) = &self.model {
            voice.insert("modelName".to_owned(), Value::String(model.clone()));
        }

        let mut audio_config = Map::new();
        audio_config.insert(
            "audioEncoding".to_owned(),
            Value::String(cloud_tts_encoding(request.format.as_ref()).to_owned()),
        );
        if (request.speed - 1.0).abs() > f32::EPSILON {
            audio_config.insert(
                "speakingRate".to_owned(),
                serde_json::json!(f64::from(request.speed)),
            );
        }
        if let Some(hz) = self.sample_rate_hz {
            audio_config.insert("sampleRateHertz".to_owned(), Value::from(hz));
        }

        let mut body = Value::Object(Map::from_iter([
            ("input".to_owned(), Value::Object(input)),
            ("voice".to_owned(), Value::Object(voice)),
            ("audioConfig".to_owned(), Value::Object(audio_config)),
        ]));
        if let Some(additional_params) = request.additional_params {
            if !additional_params.is_object() {
                return Err(EncodeError::request(
                    "Google Cloud TTS additional_params must be a JSON object",
                ));
            }
            body = crate::json_utils::merge(body, additional_params);
        }

        let bytes = serde_json::to_vec(&body)?;
        let http_request = http::Request::post(uri)
            .header(http::header::CONTENT_TYPE, "application/json")
            .body(Body::Bytes(bytes))?;
        Ok(Encoded::new(http_request, Framing::Whole))
    }

    fn decoder(&self) -> Self::Decoder {
        DocumentDecoder::new(
            |body| match serde_json::from_str::<SynthesizeResponse>(body) {
                Ok(parsed) => WireEvent::Known(parsed),
                Err(err) => WireEvent::Corrupt(err),
            },
            |reply| {
                let bytes = BASE64_STANDARD
                    .decode(reply.audio_content.trim())
                    .map_err(|err| {
                        ProviderError::Response(format!(
                            "invalid base64 audioContent in Google Cloud TTS response: {err}"
                        ))
                    })?;
                Ok(AudioGenerationResponse::new(bytes))
            },
        )
    }
}
