//! Google Cloud Text-to-Speech wire (`POST /text:synthesize`) for the
//! [`AudioGeneration`] operation.
//!
//! Supports both Chirp 3 HD voices and Gemini TTS models served through Cloud
//! TTS, with configurable regional endpoints (such as
//! `https://us-texttospeech.googleapis.com/v1`) and transport-level signing
//! via [`VertexAi::google_tts`] or
//! [`Signed`](rig_core::driver::Signed) + [`AdcCredentials`](crate::AdcCredentials).
//!
//! ```no_run
//! use rig_core::audio_generation::AudioGenerationRequestBuilder;
//! use rig_vertexai::VertexAi;
//! use rig_vertexai::google_tts::GoogleTts;
//!
//! # async fn example() -> Result<(), Box<dyn std::error::Error>> {
//! let client = VertexAi::from_env()?;
//! let model = client.google_tts(GoogleTts::regional("us")?.with_language("en-US"));
//! let req = AudioGenerationRequestBuilder::new("Hello.", "en-US-Chirp3-HD-Aoede").build();
//! let reply = model.call(req).await?;
//! # let _ = reply;
//! # Ok(())
//! # }
//! ```

use base64::Engine as _;
use base64::prelude::BASE64_STANDARD;
use rig_core::audio_generation::{AudioEncoding, AudioGenerationRequest, AudioGenerationResponse};
use rig_core::driver::{Exchange, Opening, Transport};
use rig_core::error::{EncodeError, ProviderError};
use rig_core::operation::AudioGeneration;
use rig_core::wire::{
    Body, Descriptor, DocumentDecoder, Encoded, Framing, Mode, Wire, WireEvent, WireFrame,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::VertexAi;
use crate::client::{validate_https_or_loopback_origin, validate_location};

/// Default global Google Cloud Text-to-Speech endpoint.
pub const DEFAULT_BASE_URL: &str = "https://texttospeech.googleapis.com/v1";

/// Provider descriptor name used in normalized responses and telemetry.
pub const PROVIDER_NAME: &str = "gcp.tts";

/// Wire for Google Cloud Text-to-Speech (`POST {base_url}/text:synthesize`).
///
/// Credentials are not stored on the wire: bind through
/// [`VertexAi::google_tts`] or attach an
/// [`HttpCredentialSource`](rig_core::driver::HttpCredentialSource) through
/// [`Signed`](rig_core::driver::Signed).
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
    /// Returns [`EncodeError`] when `region` is not a valid single DNS label.
    pub fn regional(region: &str) -> Result<Self, EncodeError> {
        validate_location(region)
            .map_err(|_| EncodeError::request("invalid Google Cloud TTS region"))?;
        Ok(Self {
            base_url: format!("https://{region}-texttospeech.googleapis.com/v1"),
            ..Self::global()
        })
    }

    /// Override the base URL explicitly (must be `https://` or a loopback
    /// `http://` URL, validated on encode).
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

/// JSON reply returned by `POST /v1/text:synthesize`.
#[derive(Debug, Clone, Deserialize)]
pub struct SynthesizeResponse {
    /// Base64-encoded audio bytes.
    #[serde(rename = "audioContent")]
    pub audio_content: String,
}

fn cloud_tts_encoding(format: Option<&AudioEncoding>) -> Result<&str, EncodeError> {
    match format {
        None | Some(AudioEncoding::Wav) => Ok("LINEAR16"),
        Some(AudioEncoding::Pcm) => Ok("PCM"),
        Some(AudioEncoding::Mp3) => Ok("MP3"),
        Some(AudioEncoding::Opus) => Ok("OGG_OPUS"),
        Some(AudioEncoding::Aac) => Ok("M4A"),
        Some(AudioEncoding::Flac) => Err(EncodeError::request(
            "Google Cloud TTS does not support FLAC audio encoding",
        )),
        Some(AudioEncoding::Other(other)) => Ok(other.as_str()),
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

impl Wire for GoogleTts {
    type Op = AudioGeneration;
    type Payload = Encoded;
    type Frame = WireFrame;
    type Event = SynthesizeResponse;
    type Decoder = DocumentDecoder<AudioGeneration, SynthesizeResponse>;
    type Reassembler = rig_core::wire::document::Unreassembled;

    fn describe(&self) -> Descriptor<'_> {
        let desc = Descriptor::new(PROVIDER_NAME);
        match &self.model {
            Some(model) => desc.model(model.as_str()),
            None => desc,
        }
    }

    fn encode(&self, request: AudioGenerationRequest, _mode: Mode) -> Result<Encoded, EncodeError> {
        let origin = validate_https_or_loopback_origin(&self.base_url).map_err(|_| {
            EncodeError::request(
                "Google Cloud TTS base_url must be a valid https:// or loopback http:// URL without query parameters",
            )
        })?;
        let uri = format!("{origin}/text:synthesize");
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

        let encoding = cloud_tts_encoding(request.format.as_ref())?;
        let mut audio_config = Map::new();
        audio_config.insert(
            "audioEncoding".to_owned(),
            Value::String(encoding.to_owned()),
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

        let mut body = Map::from_iter([
            ("input".to_owned(), Value::Object(input)),
            ("voice".to_owned(), Value::Object(voice)),
            ("audioConfig".to_owned(), Value::Object(audio_config)),
        ]);
        if let Some(additional_params) = request.additional_params {
            let Value::Object(extra_map) = additional_params else {
                return Err(EncodeError::request(
                    "Google Cloud TTS additional_params must be a JSON object",
                ));
            };
            rig_core::json_utils::deep_merge(&mut body, extra_map);
        }

        let bytes = serde_json::to_vec(&Value::Object(body))?;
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
                if bytes.is_empty() {
                    return Err(ProviderError::Response(
                        "Google Cloud TTS returned empty audioContent".to_owned(),
                    ));
                }
                Ok(AudioGenerationResponse::new(bytes))
            },
        )
    }
}

impl Transport<GoogleTts> for VertexAi {
    fn send(&self, payload: Encoded, exchange: Exchange) -> Opening<WireFrame> {
        self.send_signed_http::<GoogleTts>(payload, exchange)
    }
}
