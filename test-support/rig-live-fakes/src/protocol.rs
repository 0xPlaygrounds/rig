//! The protocols a fake speaks: how events are framed, stamped and turned into audio.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};
use tokio_tungstenite::tungstenite::Message;

use crate::script::Encoding;

/// The wire a fake speaks on its WebSockets. Every fake also answers plain HTTP
/// requests on the same port, so one fake serves a provider's HTTP endpoints and its
/// socket together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Protocol {
    /// OpenAI Realtime (`/v1/realtime`): JSON text frames; server events get an
    /// `event_id`; audio is `response.output_audio.delta`, 24 kHz PCM16, 100 ms frames.
    OpenAiRealtime,
    /// OpenAI GPT Live (`/v1/live/sessions`): JSON text frames; audio is
    /// `session.output_audio.delta` with `start_ms` and `end_ms`, 24 kHz PCM16, 100 ms
    /// frames.
    GptLive,
    /// Gemini Live (`BidiGenerateContent`): server frames are binary WebSocket frames
    /// of UTF-8 JSON; audio is `serverContent.modelTurn` inline data, 24 kHz PCM16,
    /// 100 ms frames.
    GeminiLive,
    /// A Twilio-style phone media stream: JSON text frames; server events get a
    /// string `sequenceNumber`; audio is `media` events, 8 kHz mu-law, 20 ms frames.
    PhoneMedia,
    /// Plain HTTP and server-sent events; sockets carry JSON text frames and audio is
    /// a bare `{"delta": base64}` event, 24 kHz PCM16, 100 ms frames.
    Http,
}

impl Protocol {
    pub(crate) fn encoding(self) -> Encoding {
        match self {
            Self::PhoneMedia => Encoding::Mulaw,
            _ => Encoding::Pcm16 { rate: 24_000 },
        }
    }

    pub(crate) fn frame_ms(self) -> u32 {
        match self {
            Self::PhoneMedia => 20,
            _ => 100,
        }
    }

    /// Adds the per-event counter the protocol's server events carry, unless the
    /// script set it. `n` counts the server events sent on the connection from 1.
    pub(crate) fn stamp(self, event: &mut Value, n: u64) {
        let key = match self {
            Self::OpenAiRealtime => "event_id",
            Self::PhoneMedia => "sequenceNumber",
            _ => return,
        };
        if let Value::Object(fields) = event {
            let value = match self {
                Self::OpenAiRealtime => format!("event_{n}"),
                _ => n.to_string(),
            };
            fields.entry(key).or_insert(Value::String(value));
        }
    }

    /// Frames a server event.
    pub(crate) fn encode(self, event: &Value) -> Message {
        match self {
            Self::GeminiLive => Message::binary(event.to_string().into_bytes()),
            _ => Message::text(event.to_string()),
        }
    }

    /// The JSON of a client frame; text that is not JSON is a string, and binary that
    /// is not UTF-8 JSON is a base64 string.
    pub(crate) fn decode(message: &Message) -> Value {
        match message {
            Message::Text(text) => serde_json::from_str(text.as_str())
                .unwrap_or_else(|_| Value::String(text.as_str().to_owned())),
            Message::Binary(bytes) => serde_json::from_slice(bytes)
                .unwrap_or_else(|_| Value::String(STANDARD.encode(bytes))),
            _ => Value::Null,
        }
    }

    /// The event of audio frame `index` that starts at `start_ms` and lasts `frame_ms`.
    pub(crate) fn audio_event(
        self,
        encoding: Encoding,
        index: u32,
        start_ms: u64,
        frame_ms: u32,
        samples: &[u8],
    ) -> Value {
        let data = STANDARD.encode(samples);
        match self {
            Self::OpenAiRealtime => json!({
                "type": "response.output_audio.delta",
                "output_index": 0,
                "content_index": 0,
                "delta": data,
            }),
            Self::GptLive => json!({
                "type": "session.output_audio.delta",
                "delta": data,
                "start_ms": start_ms,
                "end_ms": start_ms + u64::from(frame_ms),
            }),
            Self::GeminiLive => {
                let mime = match encoding {
                    Encoding::Pcm16 { rate } => format!("audio/pcm;rate={rate}"),
                    Encoding::Mulaw => "audio/pcmu".to_owned(),
                    Encoding::Alaw => "audio/pcma".to_owned(),
                };
                json!({"serverContent": {"modelTurn": {"parts": [
                    {"inlineData": {"mimeType": mime, "data": data}}
                ]}}})
            }
            Self::PhoneMedia => json!({
                "event": "media",
                "media": {
                    "track": "inbound",
                    "chunk": (index + 1).to_string(),
                    "timestamp": start_ms.to_string(),
                    "payload": data,
                },
            }),
            Self::Http => json!({"delta": data}),
        }
    }
}
