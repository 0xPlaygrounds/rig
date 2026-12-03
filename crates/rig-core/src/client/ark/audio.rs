//! Generate audio, separate tracks, or dub video with Ark Seed Audio.
//!
//! ```no_run
//! use rig_core::providers::ark::{Ark, audio::SeedAudioRequest};
//!
//! # async fn example(ark: &Ark) -> Result<(), Box<dyn std::error::Error>> {
//! let request = SeedAudioRequest::text("Gentle rain on a roof, followed by a bell.");
//! let reply = ark.audio(None).call(request).await?;
//! for track in reply.content.audios {
//!     println!("{}", track.url);
//! }
//! # Ok(())
//! # }
//! ```

use std::convert::Infallible;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    error::{EncodeError, ProviderError},
    operation::Whole,
    providers::{
        ark,
        internal::wire::classify_untyped_line,
        openai::wire::{OpenAIConfig, json_post},
    },
    wire::{
        Call, Descriptor, DocumentDecoder, Encoded, Free, Mode, Operation, Wire, WireEvent,
        WireFrame, document::Unreassembled,
    },
};

/// Request body for one synchronous Seed Audio generation.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SeedAudioRequest {
    /// Ordered Ark content objects with their documented media roles.
    pub content: Vec<Value>,
    /// Optional output format such as `wav`, `mp3`, `pcm`, or `ogg_opus`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_format: Option<String>,
    /// Audio settings such as `sample_rate` or `speech_rate`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_config: Option<Value>,
    /// Dubbing settings such as `target_language`, `custom_subtitle`, or `glossaries`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dubbing_config: Option<Value>,
    /// Extra outputs such as `video_url` or `subtitles.srt`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub include: Vec<String>,
    /// Whether to add the provider's audio watermark.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub watermark: Option<bool>,
}

impl SeedAudioRequest {
    /// Generate audio from a text prompt.
    pub fn text(prompt: impl Into<String>) -> Self {
        Self::from_content(vec![json!({"type":"text", "text":prompt.into()})])
    }

    /// Add a reference audio URL, data URI, speaker ID, or registered file ID.
    /// Use this with a text generation request.
    pub fn with_reference_audio(mut self, url: impl Into<String>) -> Self {
        self.content.push(json!({
            "type":"audio_url", "audio_url":{"url":url.into()}, "role":"reference_audio"
        }));
        self
    }

    /// Add a reference image URL or data URI to a text generation request.
    pub fn with_reference_image(mut self, url: impl Into<String>) -> Self {
        self.content.push(json!({
            "type":"image_url", "image_url":{"url":url.into()}, "role":"reference_image"
        }));
        self
    }

    /// Add a reference video URL or TOS URI to a text generation request.
    pub fn with_reference_video(mut self, url: impl Into<String>) -> Self {
        self.content.push(json!({
            "type":"video_url", "video_url":{"url":url.into()}, "role":"reference_video"
        }));
        self
    }

    /// Separate the tracks of an audio file according to the prompt.
    pub fn separate(prompt: impl Into<String>, audio_url: impl Into<String>) -> Self {
        let mut request = Self::text(prompt);
        request.content.push(json!({
            "type":"audio_url", "audio_url":{"url":audio_url.into()}, "role":"separate_audio"
        }));
        request
    }

    /// Dub a video into the given target language. Set `include` to request video or subtitles.
    pub fn dub(video_url: impl Into<String>, target_language: impl Into<String>) -> Self {
        let mut request = Self::from_content(vec![json!({
            "type":"video_url", "video_url":{"url":video_url.into()}, "role":"dubbing_video"
        })]);
        request.dubbing_config = Some(json!({"target_language":target_language.into()}));
        request
    }

    fn from_content(content: Vec<Value>) -> Self {
        Self {
            content,
            output_format: None,
            audio_config: None,
            dubbing_config: None,
            include: Vec::new(),
            watermark: None,
        }
    }
}

/// The result of one Seed Audio request.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SeedAudioResponse {
    /// Ark request identifier.
    pub id: String,
    /// Model version reported by Ark.
    pub model: String,
    /// Generated media and subtitles.
    pub content: SeedAudioOutputs,
    /// Actual audio output format.
    pub output_format: Option<String>,
    /// Effective audio settings.
    pub audio_config: Option<Value>,
    /// Effective dubbing settings, when applicable.
    pub dubbing_config: Option<Value>,
    /// Unix timestamp of request creation.
    pub created: Option<u64>,
    /// Provider-reported audio durations.
    pub usage: Option<SeedAudioUsage>,
}

/// Download links returned by Ark.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SeedAudioOutputs {
    /// Generated audio or separated tracks in the provider's order.
    pub audios: Vec<SeedAudioTrack>,
    /// Generated video link when requested and supported by the task.
    pub video_url: Option<String>,
    /// Subtitles for the generated audio.
    #[serde(default)]
    pub subtitles: Vec<SeedAudioSubtitle>,
    /// Source subtitles for video dubbing.
    #[serde(default)]
    pub subtitles_source: Vec<SeedAudioSubtitle>,
}

/// A generated audio file.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SeedAudioTrack {
    /// Temporary download link.
    pub url: String,
    /// Track category such as `speaker`, `bgm`, `sfx`, or `composite`.
    #[serde(rename = "type")]
    pub kind: Option<String>,
    /// Provider description for a separated track.
    pub description: Option<String>,
}

/// A generated subtitle file.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SeedAudioSubtitle {
    /// File format, usually `srt` or `jsonl`.
    pub format: String,
    /// Temporary download link.
    pub url: String,
}

/// Audio duration counters in milliseconds.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SeedAudioUsage {
    /// Original duration used for billing.
    pub duration_ms: Option<u64>,
    /// Duration after post-processing.
    pub final_duration_ms: Option<u64>,
}

/// Ark's synchronous audio generation operation.
pub struct SeedAudioGeneration;

impl Operation for SeedAudioGeneration {
    type Request = SeedAudioRequest;
    type Event = Infallible;
    type End = SeedAudioResponse;
    type Response = SeedAudioResponse;
    type Fold = Whole<Self>;
    type Emit = Free;

    fn fold(_request: &Self::Request, _call: &mut Call<'_>) -> Self::Fold {
        Whole::new()
    }
}

/// A Seed Audio model on Ark's native content generation endpoint.
#[derive(Clone, Debug)]
pub struct SeedAudio {
    config: OpenAIConfig,
    model: String,
}

impl SeedAudio {
    pub(super) fn new(config: OpenAIConfig, model: &str) -> Self {
        Self {
            config,
            model: model.trim().to_owned(),
        }
    }
}

impl Wire for SeedAudio {
    type Op = SeedAudioGeneration;
    type Event = Result<SeedAudioResponse, ProviderError>;
    type Payload = Encoded;
    type Frame = WireFrame;
    type Decoder<'id> = DocumentDecoder<SeedAudioGeneration, Self::Event>;
    type Reassembler = Unreassembled;

    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new(ark::PROVIDER_NAME).model(self.model.as_str())
    }

    fn encode(&self, request: SeedAudioRequest, _mode: Mode) -> Result<Encoded, EncodeError> {
        if self.model.is_empty() {
            return Err(EncodeError::request(
                "Seed Audio model ID must not be empty",
            ));
        }
        if request.content.is_empty() {
            return Err(EncodeError::request("Seed Audio requires input content"));
        }

        #[derive(Serialize)]
        struct Body<'a> {
            model: &'a str,
            #[serde(flatten)]
            request: SeedAudioRequest,
        }

        json_post(
            &self.config,
            "/contents/generations",
            None,
            &Body {
                model: &self.model,
                request,
            },
        )
    }

    fn decoder<'id>(&self) -> Self::Decoder<'id> {
        DocumentDecoder::new(classify_reply, std::convert::identity)
    }
}

fn classify_reply(body: &str) -> WireEvent<Result<SeedAudioResponse, ProviderError>> {
    classify_untyped_line::<Value>(body.as_bytes()).map(|reply| {
        if reply.get("error").is_some_and(|error| !error.is_null()) {
            return Err(ProviderError::from_provider_body(body));
        }
        Ok(crate::json_utils::from_value(&reply)?)
    })
}

#[cfg(test)]
mod tests;
