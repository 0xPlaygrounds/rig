//! Scripts as data: the steps a fake takes and the patterns it matches client frames with.

use std::time::Duration;

use serde_json::{Value, json};

use crate::engine::FrameKind;

/// The largest audio frame a step may stream, in bytes.
const MAX_AUDIO_FRAME: u64 = 1 << 20;

/// What a fake does, in order, and which client frames it lets pass unmatched.
///
/// Every client frame is recorded. A frame that matches an [`ignore`](Script::ignore)
/// pattern is never offered to an `expect` step or an [`Audio::until`] pattern; every
/// other frame must match the next `expect` step, or the script fails. An opening or
/// HTTP request matches only an [`expect_open`](Script::expect_open) step and a
/// message only an [`expect`](Script::expect) step. A socket's ending is never
/// ignored and matches only an [`expect_close`](Script::expect_close) step. A frame
/// that reached the fake before the script ended and is still unmatched then fails it
/// too, a client's close included; only a socket's answer to a [`close`](Script::close) step
/// needs no match. A frame that breaks the protocol (an invalid handshake or request,
/// or a wrong opcode) fails the script before any pattern sees it. Patterns match as a
/// subset: every key of a pattern object must be present and match recursively,
/// arrays match element by element at equal length, and anything else must be equal.
#[derive(Clone, Debug, Default)]
pub struct Script {
    pub(crate) steps: Vec<Step>,
    pub(crate) ignore: Vec<Value>,
}

/// One step of a [`Script`].
#[derive(Clone, Debug)]
pub(crate) enum Step {
    Expect { kind: FrameKind, pattern: Value },
    Hear { speech: bool },
    Send(Value),
    Respond { status: u16, body: Value },
    Audio(Audio),
    Wait(Duration),
    Busy(Duration),
    Close { code: u16, reason: String },
    Dial(String),
}

/// An [`audio`](Script::audio) step: `frames` frames of the protocol's frame length.
///
/// A connection's audio is one stream: its frames are numbered and timestamped from
/// the connection's opening (a phone stream's from its `start` event), and a step
/// continues where the previous one ended. A paced step sends each frame once the
/// clock reaches the frame's start; a burst sends them all at once, as a model that
/// generates faster than real time does.
#[derive(Clone, Debug)]
pub struct Audio {
    pub(crate) frames: u32,
    pub(crate) frame_ms: Option<u32>,
    pub(crate) encoding: Option<Encoding>,
    pub(crate) speech: bool,
    pub(crate) paced: bool,
    pub(crate) fields: Value,
    pub(crate) until: Option<Value>,
}

/// The sample encoding of streamed audio.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    /// Signed 16-bit little-endian mono PCM at the rate in hertz.
    Pcm16 { rate: u32 },
    /// G.711 mu-law at 8 kHz.
    Mulaw,
    /// G.711 A-law at 8 kHz.
    Alaw,
}

impl Script {
    /// An empty script.
    pub fn new() -> Self {
        Self::default()
    }

    /// Lets client frames matching `pattern` pass unmatched (they are still recorded).
    pub fn ignore(mut self, pattern: Value) -> Self {
        self.ignore.push(pattern);
        self
    }

    fn step(mut self, step: Step) -> Self {
        self.steps.push(step);
        self
    }

    /// Takes the next client frame and fails the script unless it is a WebSocket
    /// opening or an HTTP request that `pattern` matches. Its connection becomes the
    /// one later steps send on. A message that looks like an opening does not match.
    pub fn expect_open(self, pattern: Value) -> Self {
        self.step(Step::Expect {
            kind: FrameKind::Open,
            pattern,
        })
    }

    /// Takes the next client frame and fails the script unless it is a message on a
    /// socket that `pattern` matches. Its connection becomes the one later steps send on.
    pub fn expect(self, pattern: Value) -> Self {
        self.step(Step::Expect {
            kind: FrameKind::Sent,
            pattern,
        })
    }

    /// Takes the next client frame and fails the script unless it is a socket's ending
    /// that `pattern` matches: its Close frame's `{"code", "reason"}`, `{}` for an
    /// empty Close frame, or null when the socket ended without a Close frame. So null
    /// matches only an ending without a Close frame, and `{}` any Close frame. A
    /// client message that looks like an ending does not match.
    pub fn expect_close(self, pattern: Value) -> Self {
        self.step(Step::Expect {
            kind: FrameKind::Close,
            pattern: json!({ "close": pattern }),
        })
    }

    /// Takes the client's microphone in until a frame of it is speech or, with
    /// `speech` false, digital silence, as a provider's voice detection does, and fails
    /// the script on any other client frame an `ignore` pattern does not match. It
    /// hears the frames that come from this step on, also those an `ignore` pattern
    /// matches.
    pub fn hear(self, speech: bool) -> Self {
        self.step(Step::Hear { speech })
    }

    /// Sends each event on the current connection. On a WebSocket the protocol stamps
    /// and frames it; on an HTTP request it is one server-sent event.
    pub fn send(self, events: impl IntoIterator<Item = Value>) -> Self {
        events
            .into_iter()
            .fold(self, |script, event| script.step(Step::Send(event)))
    }

    /// Answers the current HTTP request with a status and a body: a JSON string is
    /// sent as `text/plain`, anything else as `application/json`.
    pub fn respond(self, status: u16, body: Value) -> Self {
        self.step(Step::Respond { status, body })
    }

    /// Streams audio frames on the current connection, timed by the virtual clock.
    pub fn audio(self, audio: Audio) -> Self {
        self.step(Step::Audio(audio))
    }

    /// Waits until the virtual clock has moved on by `duration` from when the step began.
    pub fn wait(self, duration: Duration) -> Self {
        self.step(Step::Wait(duration))
    }

    /// Waits as [`wait`](Script::wait) does, and fails the script on any client frame that
    /// comes meanwhile and no `ignore` pattern matches: the provider would refuse it.
    pub fn busy(self, duration: Duration) -> Self {
        self.step(Step::Busy(duration))
    }

    /// Closes the current connection. On a WebSocket it sends a close frame with the
    /// code and reason. On an HTTP response code 1000 ends the body cleanly and any
    /// other code drops the connection mid-body.
    pub fn close(self, code: u16, reason: &str) -> Self {
        self.step(Step::Close {
            code,
            reason: reason.to_owned(),
        })
    }

    /// Opens a WebSocket to `url` as the client side, the way a phone gateway dials an
    /// application's media endpoint, and makes it the current connection.
    pub fn dial(self, url: &str) -> Self {
        self.step(Step::Dial(url.to_owned()))
    }

    /// Changes every event the script sends, and drops those `change` returns false
    /// for: a fake that is wrong in one way. Streamed audio is left as it is.
    pub fn change(mut self, mut change: impl FnMut(&mut Value) -> bool) -> Self {
        self.steps.retain_mut(|step| match step {
            Step::Send(event) => change(event),
            _ => true,
        });
        self
    }

    pub(crate) fn ignores(&self, value: &Value) -> bool {
        self.ignore.iter().any(|pattern| matches(pattern, value))
    }
}

impl Audio {
    /// `frames` paced frames of non-silent samples.
    pub fn speech(frames: u32) -> Self {
        Self {
            frames,
            frame_ms: None,
            encoding: None,
            speech: true,
            paced: true,
            fields: Value::Null,
            until: None,
        }
    }

    /// `frames` paced frames of digital silence.
    pub fn silence(frames: u32) -> Self {
        Self {
            speech: false,
            ..Self::speech(frames)
        }
    }

    /// Merges `fields` into every frame's event, over the protocol's defaults.
    pub fn fields(mut self, fields: Value) -> Self {
        self.fields = fields;
        self
    }

    /// Stops before the next frame once a client frame matches `pattern`. The frame
    /// stays queued for the next `expect`.
    pub fn until(mut self, pattern: Value) -> Self {
        self.until = Some(pattern);
        self
    }

    /// Sends every frame at once instead of pacing them on the clock.
    pub fn burst(mut self) -> Self {
        self.paced = false;
        self
    }

    /// Sets the frame length instead of the protocol's.
    pub fn frame_ms(mut self, frame_ms: u32) -> Self {
        self.frame_ms = Some(frame_ms);
        self
    }

    /// Sets the sample encoding instead of the protocol's.
    pub fn encoding(mut self, encoding: Encoding) -> Self {
        self.encoding = Some(encoding);
        self
    }
}

impl Encoding {
    /// Bytes of `ms` milliseconds of audio in whole samples, or `None` above the
    /// per-frame limit.
    pub(crate) fn bytes(self, ms: u32) -> Option<usize> {
        let (rate, width) = match self {
            Self::Pcm16 { rate } => (u64::from(rate), 2),
            Self::Mulaw | Self::Alaw => (8_000, 1),
        };
        let bytes = rate.checked_mul(u64::from(ms))? / 1000 * width;
        (bytes <= MAX_AUDIO_FRAME)
            .then(|| usize::try_from(bytes).ok())
            .flatten()
    }

    /// `len` bytes of silence, or of a square wave around zero.
    pub(crate) fn fill(self, len: usize, speech: bool) -> Vec<u8> {
        let (silence, high, low): (&[u8], &[u8], &[u8]) = match self {
            Self::Pcm16 { .. } => (&[0, 0], &[0x00, 0x10], &[0x00, 0xF0]),
            Self::Mulaw => (&[0xFF], &[0x20], &[0xA0]),
            Self::Alaw => (&[0xD5], &[0x20], &[0xA0]),
        };
        let samples = len / silence.len();
        (0..samples)
            .flat_map(|index| match (speech, index % 2) {
                (false, _) => silence,
                (true, 0) => high,
                (true, _) => low,
            })
            .copied()
            .collect()
    }
}

/// Whether `value` contains `pattern`, as [`Script`] describes.
pub(crate) fn matches(pattern: &Value, value: &Value) -> bool {
    match (pattern, value) {
        (Value::Object(want), Value::Object(have)) => want
            .iter()
            .all(|(key, want)| have.get(key).is_some_and(|have| matches(want, have))),
        (Value::Array(want), Value::Array(have)) => {
            want.len() == have.len() && want.iter().zip(have).all(|(w, h)| matches(w, h))
        }
        _ => pattern == value,
    }
}

/// Merges `patch` into `base`: objects key by key, anything else replaced.
pub(crate) fn merge(base: &mut Value, patch: &Value) {
    match (base, patch) {
        (_, Value::Null) => {}
        (Value::Object(base), Value::Object(patch)) => {
            for (key, value) in patch {
                merge(base.entry(key.clone()).or_insert(Value::Null), value);
            }
        }
        (base, patch) => *base = patch.clone(),
    }
}
