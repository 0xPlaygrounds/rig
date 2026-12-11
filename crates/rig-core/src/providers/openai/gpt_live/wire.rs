//! Wire payload builders and borrowed frame types for OpenAI GPT Live.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json, value::RawValue};

use crate::live::{AudioFormat, AudioRoute, LiveSetup, LiveWire, OptObj, OptStr, OptU64, merged};

fn audio_format_json(format: AudioFormat) -> Value {
    match format {
        AudioFormat::Pcm16 { rate } => json!({"type": "audio/pcm", "rate": rate.get()}),
        AudioFormat::G711Mu => json!({"type": "audio/pcmu"}),
        AudioFormat::G711A => json!({"type": "audio/pcma"}),
    }
}

/// The session `setup` starts on the wire `W` with `input_format`.
pub(super) fn start<W: LiveWire>(setup: LiveSetup, input_format: AudioFormat) -> Value {
    // A track's codec is its offer's: the format is named only where audio is in the events.
    let format = json!({"format": audio_format_json(input_format)});
    let audio = (W::AUDIO == AudioRoute::Events).then_some(format);
    let voice = setup.voice.map(|voice| json!({"output": {"voice": voice}}));
    let audio = merged(merged(json!({}), audio), voice);
    let session = json!({"model": setup.model, "instructions": setup.instructions});
    let audio = Some(json!({"audio": audio})).filter(|audio| audio != &json!({"audio": {}}));
    // The provider is given no tool list: with tools it delegates to the client.
    let delegation = (!setup.tools.is_empty()).then(|| json!({"delegation": {"type": "client"}}));
    merged(merged(merged(session, audio), delegation), setup.extra)
}

#[derive(Deserialize)]
pub(super) struct GptLiveFrame<'a> {
    #[serde(rename = "type", default, borrow)]
    pub(super) kind: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) event_id: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) client_event_id: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) delta: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) reason: OptStr<'a>,
    #[serde(default)]
    pub(super) start_ms: OptU64,
    #[serde(default)]
    pub(super) end_ms: OptU64,
    #[serde(default, borrow)]
    pub(super) session: OptObj<GptLiveSession<'a>>,
    #[serde(default, borrow)]
    pub(super) delegation: OptObj<GptLiveDelegation<'a>>,
    #[serde(default, borrow)]
    pub(super) error: Option<&'a RawValue>,
}

#[derive(Deserialize)]
pub(super) struct GptLiveSession<'a> {
    #[serde(default, borrow)]
    pub(super) id: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) model: OptStr<'a>,
}

#[derive(Deserialize)]
pub(super) struct GptLiveDelegation<'a> {
    #[serde(default, borrow)]
    pub(super) id: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) target: OptStr<'a>,
}

#[derive(Serialize)]
pub(super) struct TextItemCreate<'a> {
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
    pub(super) client_event_id: &'a str,
    pub(super) item: TextItem<'a>,
}

#[derive(Serialize)]
pub(super) struct TextItem<'a> {
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
    pub(super) role: &'static str,
    pub(super) content: [TextPart<'a>; 1],
}

#[derive(Serialize)]
pub(super) struct TextPart<'a> {
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
    pub(super) text: &'a str,
}

#[derive(Serialize)]
pub(super) struct CommentaryAppend<'a> {
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
    pub(super) client_event_id: &'a str,
    pub(super) delegation_id: &'a str,
    pub(super) content: &'a str,
}
