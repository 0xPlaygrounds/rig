//! Text-to-speech requests and normalized audio responses.
//!
//! ```no_run
//! use rig_core::DynModel;
//! use rig_core::audio_generation::AudioGenerationRequestBuilder;
//! use rig_core::operation::AudioGeneration;
//!
//! # async fn example(model: DynModel<AudioGeneration>, voice: &str) -> Result<(), Box<dyn std::error::Error>> {
//! let request = AudioGenerationRequestBuilder::new("Hello", voice).build();
//! let response = model.call(request).await?;
//! # let _ = response;
//! # Ok(())
//! # }
//! ```
use crate::completion::Usage;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Output container or sample encoding requested for text-to-speech.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AudioEncoding {
    /// MP3 audio.
    Mp3,
    /// Opus audio (typically Ogg Opus).
    Opus,
    /// AAC audio.
    Aac,
    /// Lossless FLAC audio.
    Flac,
    /// Uncompressed WAV (RIFF/WAVE) audio.
    Wav,
    /// Raw 16-bit signed little-endian PCM samples with no container header.
    Pcm,
    /// Any other provider-defined format identifier.
    #[serde(untagged)]
    Other(String),
}

impl AudioEncoding {
    /// Canonical lowercase wire spelling (for example `"pcm"`, `"wav"`, `"mp3"`).
    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::Mp3 => "mp3",
            Self::Opus => "opus",
            Self::Aac => "aac",
            Self::Flac => "flac",
            Self::Wav => "wav",
            Self::Pcm => "pcm",
            Self::Other(other) => other.as_str(),
        }
    }
}

/// Generated audio and normalized provider metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioGenerationResponse {
    /// The generated audio bytes.
    pub audio: Vec<u8>,
    /// Usage as the provider reported it; every counter is `None` when the
    /// provider reported none (see [`Usage`]).
    #[serde(default)]
    pub usage: Usage,
    /// Stable descriptor name of the provider that produced this response,
    /// for example `"openai"`. Always populated.
    pub provider: String,
    /// Provider-reported model identifier, when the wire response named one.
    #[serde(default)]
    pub model: Option<String>,
    /// Provider-assigned response-scoped identifier, when reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_id: Option<String>,
    /// Transport request ID from HTTP headers, or `None` when unreported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_request_id: Option<String>,
    /// Provider response metadata. May be null for byte-only responses or
    /// responses constructed without metadata; audio bytes remain in [`Self::audio`].
    #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
    pub raw: serde_json::Value,
}

impl AudioGenerationResponse {
    /// A response carrying `audio`. The driver writes the provider, the
    /// transport request id and the reply document; decoders set what the
    /// provider reported.
    pub fn new(audio: Vec<u8>) -> Self {
        Self {
            audio,
            usage: Usage::default(),
            provider: String::new(),
            model: None,
            response_id: None,
            provider_request_id: None,
            raw: serde_json::Value::Null,
        }
    }
}

pub struct AudioGenerationRequest {
    pub text: String,
    pub voice: String,
    pub speed: f32,
    /// Requested output audio encoding, or the provider's default when `None`.
    pub format: Option<AudioEncoding>,
    /// Optional style or delivery instructions (supported by instruction-capable
    /// speech models such as `gpt-4o-mini-tts` and Gemini TTS).
    pub instructions: Option<String>,
    pub additional_params: Option<Value>,
}

/// Builds a speech request for a text and voice. The speed defaults to 1.0.
pub struct AudioGenerationRequestBuilder {
    request: AudioGenerationRequest,
}

impl AudioGenerationRequestBuilder {
    /// A request to speak `text` in `voice`.
    pub fn new(text: impl Into<String>, voice: impl Into<String>) -> Self {
        Self {
            request: AudioGenerationRequest {
                text: text.into(),
                voice: voice.into(),
                speed: 1.0,
                format: None,
                instructions: None,
                additional_params: None,
            },
        }
    }

    /// The speed of the generated audio.
    pub fn speed(mut self, speed: f32) -> Self {
        self.request.speed = speed;
        self
    }

    /// Sets the requested output [`AudioEncoding`].
    pub fn format(mut self, format: AudioEncoding) -> Self {
        self.request.format = Some(format);
        self
    }

    /// Sets style or delivery instructions for instruction-capable speech models.
    pub fn instructions(mut self, instructions: impl Into<String>) -> Self {
        self.request.instructions = Some(instructions.into());
        self
    }

    /// Merges provider-specific parameters over earlier ones, key by key for
    /// JSON objects; `None` clears existing parameters.
    pub fn additional_params(mut self, params: impl Into<Option<Value>>) -> Self {
        self.request.additional_params =
            crate::json_utils::merge_params(self.request.additional_params.take(), params.into());
        self
    }

    /// Builds the audio generation request.
    pub fn build(self) -> AudioGenerationRequest {
        self.request
    }
}

#[cfg(test)]
mod builder_tests;
