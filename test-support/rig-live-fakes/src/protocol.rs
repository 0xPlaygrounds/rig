//! The protocols a fake speaks: how events are framed, stamped and turned into audio.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Map, Value, json};
use tokio_tungstenite::tungstenite::Message;

use crate::script::Encoding;

/// The wire a fake speaks on its WebSockets. Every fake also answers plain HTTP
/// requests on the same port, so one fake serves a provider's HTTP endpoints and its
/// socket together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Protocol {
    /// OpenAI Realtime (`/v1/realtime`): JSON text frames and the `realtime`
    /// subprotocol; server events get an `event_id`; audio is
    /// `response.output_audio.delta` with the ids of the last `response.created` and
    /// `response.output_item.added` sent and the latter's `output_index` (`resp_0`,
    /// `item_0` and 0 before any), and the `content_index` of the last
    /// audio `response.content_part.added` sent for that item (0 before any).
    /// A new response resets the item and part ids. Audio is 24 kHz PCM16, 100 ms frames.
    OpenAiRealtime,
    /// OpenAI GPT Live (`/v1/live/sessions`, and the sideband
    /// `/v1/live/sessions/{id}/attach`): JSON text frames; server events get an
    /// `event_id`, except audio; audio is `session.output_audio.delta`, 24 kHz PCM16,
    /// 100 ms frames. On a sideband it is reflected audio with `start_ms` and `end_ms`
    /// from the socket's opening; on the primary socket it has no timing fields. The
    /// shapes follow OpenAI's GPT Live WebSocket, SIP and server-controls guides and
    /// the `openai.types.live` event types of the openai-python SDK.
    GptLive,
    /// Gemini Live (`BidiGenerateContent`): client frames are UTF-8 JSON in text or
    /// binary frames, server frames are binary; audio is `serverContent.modelTurn`
    /// inline data, 24 kHz PCM16, 100 ms frames.
    GeminiLive,
    /// A Twilio media stream: JSON text frames; server events after `connected` get a
    /// string `sequenceNumber` from 1; audio is `media` events with the `streamSid` of
    /// the last `start` sent and a `chunk` from 1 and a `timestamp` from 0 counted from
    /// that `start`, 8 kHz mu-law, 20 ms frames.
    PhoneMedia,
    /// Plain HTTP and server-sent events. Its sockets carry JSON text frames, and its
    /// audio is a synthetic `{"delta": base64}` event that models no provider, 24 kHz
    /// PCM16, 100 ms frames.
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

    /// The WebSocket subprotocols the provider answers with.
    pub(crate) fn subprotocols(self) -> &'static [&'static str] {
        match self {
            Self::OpenAiRealtime => &["realtime"],
            _ => &[],
        }
    }

    /// Adds the per-event counter the protocol's server events carry, unless the
    /// script set it. `count` is the connection's counter, bumped for each stamped event.
    pub(crate) fn stamp(self, event: &mut Value, count: &mut u64) {
        let key = match self {
            Self::OpenAiRealtime => "event_id",
            // Reflected and output audio carry no `event_id`.
            Self::GptLive
                if !matches!(
                    event.get("type").and_then(Value::as_str),
                    Some("session.output_audio.delta" | "session.input_audio.append")
                ) =>
            {
                "event_id"
            }
            Self::PhoneMedia if event.get("event").and_then(Value::as_str) != Some("connected") => {
                "sequenceNumber"
            }
            _ => return,
        };
        let Value::Object(fields) = event else {
            return;
        };
        *count = count.saturating_add(1);
        let value = match self {
            Self::OpenAiRealtime | Self::GptLive => format!("event_{count}"),
            _ => count.to_string(),
        };
        fields.entry(key).or_insert(Value::String(value));
    }

    /// Whether a sent server event starts a new audio stream on its connection.
    pub(crate) fn starts_stream(self, event: &Value) -> bool {
        self == Self::PhoneMedia && event.get("event").and_then(Value::as_str) == Some("start")
    }

    /// Notes the ids a sent server event gives the audio events that follow it.
    pub(crate) fn observe(self, event: &Value, context: &mut Map<String, Value>) {
        let at = |pointer: &str| event.pointer(pointer).filter(|v| !v.is_null()).cloned();
        let kind = |key: &str| event.get(key).and_then(Value::as_str);
        let found = match (self, kind("type"), kind("event")) {
            (Self::OpenAiRealtime, Some("response.created"), _) => {
                let response_id = at("/response/id");
                if response_id
                    .as_ref()
                    .is_some_and(|id| context.get("response_id") != Some(id))
                {
                    context.retain(|key, _| {
                        !matches!(key.as_str(), "item_id" | "output_index" | "content_index")
                    });
                }
                vec![("response_id", response_id)]
            }
            // A new item's audio is in its first part until another is announced.
            (Self::OpenAiRealtime, Some("response.output_item.added"), _) => vec![
                ("response_id", at("/response_id")),
                ("item_id", at("/item/id")),
                ("output_index", at("/output_index")),
                ("content_index", Some(json!(0))),
            ],
            (Self::OpenAiRealtime, Some("response.content_part.added"), _)
                if event.pointer("/part/type").and_then(Value::as_str) == Some("audio") =>
            {
                vec![
                    ("response_id", at("/response_id")),
                    ("item_id", at("/item_id")),
                    ("output_index", at("/output_index")),
                    ("content_index", at("/content_index")),
                ]
            }
            (Self::PhoneMedia, _, Some("start")) => {
                vec![(
                    "streamSid",
                    at("/streamSid").or_else(|| at("/start/streamSid")),
                )]
            }
            _ => Vec::new(),
        };
        for (key, value) in found {
            if let Some(value) = value {
                context.insert(key.to_owned(), value);
            }
        }
    }

    /// Frames a server event.
    pub(crate) fn encode(self, event: &Value) -> Message {
        match self {
            Self::GeminiLive => Message::binary(event.to_string().into_bytes()),
            _ => Message::text(event.to_string()),
        }
    }

    /// The JSON of a client frame. Text that is not JSON is an error with its value
    /// the text as a string and the reason. A binary frame is an error with its value
    /// `{"binary": base64}` and the reason, unless the protocol carries JSON in binary
    /// frames and it parses.
    pub(crate) fn decode(self, message: &Message) -> Result<Value, (Value, &'static str)> {
        match message {
            Message::Text(text) => serde_json::from_str(text.as_str()).map_err(|_| {
                (
                    Value::String(text.as_str().to_owned()),
                    "a text frame that is not JSON",
                )
            }),
            Message::Binary(bytes) if self == Self::GeminiLive => serde_json::from_slice(bytes)
                .map_err(|_| (binary(bytes), "a binary frame that is not JSON")),
            Message::Binary(bytes) => Err((binary(bytes), "a binary frame on a text protocol")),
            _ => Ok(Value::Null),
        }
    }

    /// Whether a client frame of microphone audio holds sound, or `None` for any
    /// other client frame.
    pub(crate) fn sounds(self, frame: &Value) -> Option<bool> {
        let of_type = |kind: &str| frame.get("type").and_then(Value::as_str) == Some(kind);
        let data = match self {
            Self::OpenAiRealtime if of_type("input_audio_buffer.append") => frame.get("audio"),
            Self::GptLive if of_type("session.input_audio.append") => frame.get("audio"),
            Self::GeminiLive => frame.pointer("/realtimeInput/audio/data"),
            Self::PhoneMedia => frame.pointer("/media/payload"),
            _ => None,
        };
        let bytes = STANDARD.decode(data?.as_str()?).ok()?;
        let silence = |byte: &u8| match self {
            Self::PhoneMedia => matches!(byte, 0x7F | 0xFF),
            _ => *byte == 0,
        };
        Some(!bytes.iter().all(silence))
    }

    /// The event of the audio frame numbered `chunk` from 1 on its stream, which
    /// starts `start_ms` after the stream's opening and lasts `frame_ms`, on a socket
    /// opened at `path`.
    pub(crate) fn audio_event(
        self,
        encoding: Encoding,
        path: &str,
        chunk: u64,
        start_ms: u64,
        frame_ms: u32,
        samples: &[u8],
    ) -> Value {
        let data = STANDARD.encode(samples);
        match self {
            Self::OpenAiRealtime => json!({
                "type": "response.output_audio.delta",
                "response_id": "resp_0",
                "item_id": "item_0",
                "output_index": 0,
                "content_index": 0,
                "delta": data,
            }),
            Self::GptLive if path.ends_with("/attach") => json!({
                "type": "session.output_audio.delta",
                "delta": data,
                "start_ms": start_ms,
                "end_ms": start_ms.saturating_add(u64::from(frame_ms)),
            }),
            Self::GptLive => json!({"type": "session.output_audio.delta", "delta": data}),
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
                    "chunk": chunk.to_string(),
                    "timestamp": start_ms.to_string(),
                    "payload": data,
                },
            }),
            Self::Http => json!({"delta": data}),
        }
    }
}

/// Bytes that are not JSON, as a recorded value.
pub(crate) fn binary(bytes: &[u8]) -> Value {
    json!({"binary": STANDARD.encode(bytes)})
}
