//! Text-to-speech through the Interactions API. A request speaks its text
//! in its voice; a [`Script`] speaks turns, each with an optional speaker
//! and style, in one voice or one voice per speaker. [`format_of`] reads the
//! format of the audio a reply carries.
//!
//! ```no_run
//! use rig_core::audio_generation::AudioGenerationRequest;
//! use rig_core::providers::gemini::Gemini;
//! use rig_core::providers::gemini::audio_generation::{
//!     AudioFormat, GEMINI_3_8_FLASH_TTS, Script, Turn,
//! };
//!
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let model = Gemini::from_env()?.audio_generation(GEMINI_3_8_FLASH_TTS);
//! let hello = AudioGenerationRequest::new("Have a wonderful day!", "Kore");
//! let wav = model.call(hello).await?.audio;
//!
//! let podcast = Script::speakers([("Joe", "Puck"), ("Jane", "Kore")])
//!     .turn(Turn::new("How's it going, Jane?").speaker("Joe").style("cheerful"))
//!     .turn(Turn::new("Not bad at all.").speaker("Jane"))
//!     .format(AudioFormat::pcm(24_000))
//!     .build();
//! let pcm = model.call(podcast).await?.audio;
//! # let _ = (wav, pcm);
//! # Ok(())
//! # }
//! ```

use base64::Engine;
use base64::prelude::BASE64_STANDARD;
use serde::Serialize;
use serde_json::{Value, json};

use super::interactions_api::streaming::usage_of;
use super::interactions_api::{InteractionSpeech, InteractionSpeechConfig, user_input};
use crate::audio_generation::{AudioGenerationRequest, AudioGenerationResponse};
use crate::error::{EncodeError, ProviderError, ResponseError, ResponseFault};
use crate::json_utils::Lenient;
use crate::operation::AudioGeneration;
use crate::providers::internal::wire::classify_marker_keyed_frame;
use crate::providers::internal::{chat, set_fields};
use crate::wire::{Descriptor, DocumentDecoder, Encoded, Framing, Mode, Reader, Wire, WireFrame};

/// `gemini-3.8-flash-tts`: the most expressive speech model.
pub const GEMINI_3_8_FLASH_TTS: &str = "gemini-3.8-flash-tts";
/// `gemini-3.8-flash-lite-tts`: the fast, low-cost speech model.
pub const GEMINI_3_8_FLASH_LITE_TTS: &str = "gemini-3.8-flash-lite-tts";

/// One turn of a [`Script`]: its text, read verbatim, and how to read it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Turn {
    /// The words to speak. Inline tags such as `<laugh>` mark momentary
    /// sounds.
    pub text: String,
    /// The speaker, one of the script's speakers. Every turn of a
    /// multi-speaker script names one.
    pub speaker: Option<String>,
    /// How the whole turn sounds, such as `"whispered urgently"`.
    pub style: Option<String>,
}

impl Turn {
    /// A turn that speaks `text`.
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            ..Self::default()
        }
    }

    /// The speaker.
    pub fn speaker(mut self, speaker: impl Into<String>) -> Self {
        self.speaker = Some(speaker.into());
        self
    }

    /// The style.
    pub fn style(mut self, style: impl Into<String>) -> Self {
        self.style = Some(style.into());
        self
    }
}

impl Serialize for Turn {
    /// A text content item, with a `speech_metadata` annotation when the
    /// turn names a speaker or a style.
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        #[serde(tag = "type", rename = "speech_metadata")]
        struct Metadata<'a> {
            #[serde(skip_serializing_if = "Option::is_none")]
            speaker: Option<&'a str>,
            #[serde(skip_serializing_if = "Option::is_none")]
            style: Option<&'a str>,
        }
        #[derive(Serialize)]
        #[serde(tag = "type", rename = "text")]
        struct Text<'a> {
            text: &'a str,
            #[serde(skip_serializing_if = "Option::is_none")]
            annotations: Option<[Metadata<'a>; 1]>,
        }
        let annotations = match (&self.speaker, &self.style) {
            (None, None) => None,
            (speaker, style) => Some([Metadata {
                speaker: speaker.as_deref(),
                style: style.as_deref(),
            }]),
        };
        Text {
            text: &self.text,
            annotations,
        }
        .serialize(serializer)
    }
}

/// The encoding of the audio a reply carries.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum AudioEncoding {
    /// `audio/wav`, the API's default: 16-bit PCM with a RIFF header.
    #[serde(rename = "audio/wav")]
    Wav,
    /// `audio/l16`: headerless 16-bit signed little-endian PCM, which
    /// joins by concatenation.
    #[serde(rename = "audio/l16")]
    L16,
    /// `audio/mulaw`: 8-bit G.711 mu-law.
    #[serde(rename = "audio/mulaw")]
    Mulaw,
    /// `audio/alaw`: 8-bit G.711 A-law.
    #[serde(rename = "audio/alaw")]
    Alaw,
    /// `audio/mp3`.
    #[serde(rename = "audio/mp3")]
    Mp3,
    /// `audio/ogg_opus`.
    #[serde(rename = "audio/ogg_opus")]
    OggOpus,
}

/// The audio format to answer in: the request's `response_format`. A field
/// left unset takes the API's default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct AudioFormat {
    /// `mime_type`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<AudioEncoding>,
    /// `sample_rate`, in hertz.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_rate: Option<u32>,
}

impl AudioFormat {
    /// Audio in `encoding`.
    pub fn new(encoding: AudioEncoding) -> Self {
        Self {
            mime_type: Some(encoding),
            sample_rate: None,
        }
    }

    /// Headerless PCM ([`AudioEncoding::L16`]) at `sample_rate` hertz.
    pub fn pcm(sample_rate: u32) -> Self {
        Self::new(AudioEncoding::L16).sample_rate(sample_rate)
    }

    /// `sample_rate`, in hertz.
    pub fn sample_rate(mut self, hertz: u32) -> Self {
        self.sample_rate = Some(hertz);
        self
    }
}

/// `response_format` for audio.
fn response_format(format: AudioFormat) -> Value {
    #[derive(Serialize)]
    #[serde(tag = "type", rename_all = "lowercase")]
    enum Format {
        Audio(AudioFormat),
    }
    json!(Format::Audio(format))
}

fn single_voice(voice: impl Into<String>) -> InteractionSpeechConfig {
    InteractionSpeechConfig::voice(InteractionSpeech::voice(voice))
}

fn generation_config(speech: InteractionSpeechConfig) -> Value {
    json!({ "speech_config": speech })
}

/// Turns spoken in one voice or one voice per speaker, in a format: a
/// speech request [`build`](Self::build) turns into an
/// [`AudioGenerationRequest`] for the [`Speech`] wire.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Script {
    speech: InteractionSpeechConfig,
    turns: Vec<Turn>,
    format: Option<AudioFormat>,
}

impl Script {
    /// A script spoken in `voice`, such as `"Kore"` or a custom voice id.
    pub fn voice(voice: impl Into<String>) -> Self {
        Self::with(single_voice(voice))
    }

    /// A script whose turns each speaker of the `(speaker, voice)` pairs
    /// speaks in its voice. The API takes up to two speakers.
    pub fn speakers<S: Into<String>, V: Into<String>>(
        speakers: impl IntoIterator<Item = (S, V)>,
    ) -> Self {
        Self::with(InteractionSpeechConfig::speakers(speakers))
    }

    /// A script spoken as `speech` configures.
    pub fn with(speech: InteractionSpeechConfig) -> Self {
        Self {
            speech,
            turns: Vec::new(),
            format: None,
        }
    }

    /// Add a turn.
    pub fn turn(mut self, turn: Turn) -> Self {
        self.turns.push(turn);
        self
    }

    /// The audio format.
    pub fn format(mut self, format: AudioFormat) -> Self {
        self.format = Some(format);
        self
    }

    /// The request that speaks this script. Its text is the turns' text,
    /// one per line, and its `additional_params` carry the turns, the
    /// voices and the format.
    pub fn build(self) -> AudioGenerationRequest {
        let text = self
            .turns
            .iter()
            .map(|turn| turn.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let voice = match &self.speech {
            InteractionSpeechConfig::Voice([voice]) => voice.voice.clone().unwrap_or_default(),
            InteractionSpeechConfig::Speakers { .. } => String::new(),
        };
        let items = self.turns.iter().map(|turn| json!(turn)).collect();
        let params = set_fields([
            ("input", Some(Value::Array(vec![user_input(items)]))),
            ("generation_config", Some(generation_config(self.speech))),
            ("response_format", self.format.map(response_format)),
        ]);
        AudioGenerationRequest::new(text, voice).additional_params(Value::Object(params))
    }
}

/// The audio content item a reply ends with: the last `audio` item of its
/// model output steps.
fn last_audio(reply: &Value) -> Option<&Value> {
    reply
        .arr("steps")
        .iter()
        .filter(|step| step.str("type") == Some("model_output"))
        .flat_map(|step| step.arr("content"))
        .rfind(|content| content.str("type") == Some("audio"))
}

/// The format of the audio a reply carries, as the API states it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpeechFormat {
    /// The media type, with its parameters, such as
    /// `audio/l16; rate=24000; channels=1`.
    pub mime_type: Option<String>,
    /// The sample rate in hertz, which the API states for headerless
    /// audio.
    pub sample_rate: Option<u64>,
    /// The number of channels, which the API states for headerless audio.
    pub channels: Option<u64>,
}

/// The format of the audio in `response`, read from its reply document.
pub fn format_of(response: &AudioGenerationResponse) -> Option<SpeechFormat> {
    let audio = last_audio(&response.raw)?;
    Some(SpeechFormat {
        mime_type: audio.str("mime_type").map(str::to_owned),
        sample_rate: audio.u64("sample_rate"),
        channels: audio.u64("channels"),
    })
}

/// The text-to-speech wire: `POST /v1beta/interactions` with audio output.
///
/// Both [`Mode`]s send a unary request and decode the whole interaction.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Speech {
    /// The provider this wire speaks to.
    pub provider: super::GeminiConfig,
    /// Name of the model, for example [`GEMINI_3_8_FLASH_TTS`].
    pub model: String,
}

/// The interaction `request` creates: its text as one turn in its voice,
/// with `additional_params` merged over it key by key. An `input` there,
/// such as a [`Script`]'s, takes the place of the text.
fn create_request_body(model: &str, request: AudioGenerationRequest) -> Value {
    // Keep the input's slot in wire order, but do not build a turn the script replaces.
    let params = request.additional_params;
    let input = match params.as_ref().and_then(|params| params.get("input")) {
        Some(_) => Value::Null,
        None => Value::Array(vec![user_input(vec![chat::text(request.text)])]),
    };
    let voice = request.voice;
    let config = (!voice.is_empty()).then(|| generation_config(single_voice(voice)));
    let mut body = Value::Object(set_fields([
        ("model", Some(Value::from(model))),
        ("input", Some(input)),
        (
            "response_format",
            Some(response_format(AudioFormat::default())),
        ),
        ("generation_config", config),
    ]));
    if let Some(params) = params {
        crate::json_utils::merge_value(&mut body, params);
    }
    body
}

impl Wire for Speech {
    type Op = AudioGeneration;
    type Payload = Encoded;
    type Frame = WireFrame;

    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new(super::PROVIDER_NAME).model(super::bare_model(&self.model))
    }

    /// # Errors
    ///
    /// When the request asks for a speed other than 1.0: the API has none,
    /// and a turn's style sets the pace instead.
    fn encode(&self, request: AudioGenerationRequest, _mode: Mode) -> Result<Encoded, EncodeError> {
        if request.speed != 1.0 {
            return Err(EncodeError::request(
                "Gemini speech takes no speed; ask for the pace in a turn's style",
            ));
        }
        let model = super::model_id(&self.model)?;
        let body = serde_json::to_vec(&create_request_body(model, request))?;
        let request = self
            .provider
            .post_json("/v1beta/interactions", crate::wire::Body::Bytes(body))?;
        // Gemini reports no transport request-id header.
        Ok(Encoded::new(request, Framing::Whole))
    }

    /// The last audio item of an interaction, with its usage and identity.
    /// An interaction with no inline audio is a response error.
    fn decoder(&self) -> Reader<Self::Op, Self::Frame> {
        Reader::free(DocumentDecoder::new(
            |body| classify_marker_keyed_frame(body, &["steps", "status", "usage", "id"]),
            speech_of,
        ))
    }
}

/// The speech an interaction carried.
fn speech_of(mut event: Value) -> Result<AudioGenerationResponse, ProviderError> {
    let data = last_audio(&event)
        .and_then(|audio| audio.str("data"))
        .ok_or_else(|| {
            ProviderError::response(
                ResponseFault::Missing,
                format!(
                    "the Gemini speech interaction ({}) carried no inline audio",
                    event.str("status").unwrap_or("no status")
                ),
            )
        })?;
    let audio = BASE64_STANDARD.decode(data).map_err(|err| {
        ResponseError::new(
            ResponseFault::Malformed,
            "Gemini audio data was not valid base64",
        )
        .caused_by(err)
    })?;
    Ok(AudioGenerationResponse {
        model: super::take_string(&mut event, "model"),
        response_id: super::take_string(&mut event, "id"),
        usage: event
            .get("usage")
            .map(usage_of)
            .transpose()?
            .unwrap_or_default(),
        ..AudioGenerationResponse::new(audio)
    })
}

#[cfg(test)]
mod tests;
