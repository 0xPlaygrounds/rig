//! Scripts as data: the steps a fake takes and the patterns it matches client frames with.

use std::time::Duration;

use serde_json::Value;

/// What a fake does, in order, and which client frames it lets pass unmatched.
///
/// Every client frame is recorded. A frame that matches an [`ignore`](Script::ignore)
/// pattern is never offered to an [`Step::Expect`] or an [`Audio::until`] pattern;
/// every other frame must match the next `Expect` step or the script fails.
#[derive(Clone, Debug, Default)]
pub struct Script {
    pub(crate) steps: Vec<Step>,
    pub(crate) ignore: Vec<Value>,
}

/// One step of a [`Script`].
#[derive(Clone, Debug)]
pub enum Step {
    /// Takes the next client frame and fails the script unless the pattern [`matches()`] it.
    /// The frame's connection becomes the one later steps send on.
    Expect(Value),
    /// Sends one server event on the current connection. On a WebSocket the protocol
    /// stamps and frames it; on an HTTP request it is one server-sent event.
    Send(Value),
    /// Answers the current HTTP request with a status and a body: a JSON string is
    /// sent as `text/plain`, anything else as `application/json`.
    Respond { status: u16, body: Value },
    /// Streams audio frames on the current connection, timed by the virtual clock.
    Audio(Audio),
    /// Waits until the virtual clock has moved on by the duration.
    Wait(Duration),
    /// Closes the current connection. On a WebSocket it sends a close frame with the
    /// code and reason. On an HTTP response code 1000 ends the body cleanly and any
    /// other code drops the connection mid-body.
    Close { code: u16, reason: String },
    /// Opens a WebSocket to the URL as the client side, the way a phone gateway dials
    /// an application's media endpoint, and makes it the current connection.
    Dial(String),
}

/// An [`Step::Audio`] step: `frames` frames of `frame_ms` each.
///
/// Frame `k` carries the virtual time `start + k * frame_ms`, where `start` is the
/// clock when the step began. A paced step sends frame `k` once the clock reaches that
/// time; a burst sends them all at once, as a model that generates faster than real
/// time does. `fields` is merged into every frame's event (ids a client correlates on).
#[derive(Clone, Debug)]
pub struct Audio {
    pub frames: u32,
    /// The protocol's default when `None`.
    pub frame_ms: Option<u32>,
    /// The protocol's default when `None`.
    pub encoding: Option<Encoding>,
    /// Non-silent samples when true, the encoding's digital silence when false.
    pub speech: bool,
    pub paced: bool,
    pub fields: Value,
    /// Stops before the next frame once a client frame matching this pattern has
    /// arrived. The frame stays queued for the next `Expect`.
    pub until: Option<Value>,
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

    /// Appends a step.
    pub fn step(mut self, step: Step) -> Self {
        self.steps.push(step);
        self
    }

    /// Appends [`Step::Expect`].
    pub fn expect(self, pattern: Value) -> Self {
        self.step(Step::Expect(pattern))
    }

    /// Appends one [`Step::Send`] per event.
    pub fn send(self, events: impl IntoIterator<Item = Value>) -> Self {
        events
            .into_iter()
            .fold(self, |script, event| script.step(Step::Send(event)))
    }

    /// Appends [`Step::Respond`].
    pub fn respond(self, status: u16, body: Value) -> Self {
        self.step(Step::Respond { status, body })
    }

    /// Appends [`Step::Audio`].
    pub fn audio(self, audio: Audio) -> Self {
        self.step(Step::Audio(audio))
    }

    /// Appends [`Step::Wait`].
    pub fn wait(self, duration: Duration) -> Self {
        self.step(Step::Wait(duration))
    }

    /// Appends [`Step::Close`].
    pub fn close(self, code: u16, reason: &str) -> Self {
        self.step(Step::Close {
            code,
            reason: reason.to_owned(),
        })
    }

    /// Appends [`Step::Dial`].
    pub fn dial(self, url: &str) -> Self {
        self.step(Step::Dial(url.to_owned()))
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

    /// Merges `fields` into every frame's event.
    pub fn fields(mut self, fields: Value) -> Self {
        self.fields = fields;
        self
    }

    /// Stops early once a client frame matches `pattern`.
    pub fn until(mut self, pattern: Value) -> Self {
        self.until = Some(pattern);
        self
    }

    /// Sends every frame at once instead of pacing them on the clock.
    pub fn burst(mut self) -> Self {
        self.paced = false;
        self
    }

    /// Sets the frame length.
    pub fn frame_ms(mut self, frame_ms: u32) -> Self {
        self.frame_ms = Some(frame_ms);
        self
    }

    /// Sets the sample encoding.
    pub fn encoding(mut self, encoding: Encoding) -> Self {
        self.encoding = Some(encoding);
        self
    }
}

impl Encoding {
    /// Bytes of `ms` milliseconds of audio.
    pub(crate) fn bytes(self, ms: u32) -> usize {
        let per_second = match self {
            Self::Pcm16 { rate } => u64::from(rate) * 2,
            Self::Mulaw | Self::Alaw => 8_000,
        };
        usize::try_from(per_second * u64::from(ms) / 1000).unwrap_or(0)
    }

    /// `len` bytes of silence or of a constant non-silent signal.
    pub(crate) fn fill(self, len: usize, speech: bool) -> Vec<u8> {
        match (self, speech) {
            (Self::Pcm16 { .. }, false) => vec![0; len],
            (Self::Pcm16 { .. }, true) => [0x00, 0x10].repeat(len / 2),
            (Self::Mulaw, false) => vec![0xFF; len],
            (Self::Alaw, false) => vec![0xD5; len],
            (Self::Mulaw | Self::Alaw, true) => vec![0x20; len],
        }
    }
}

/// Whether `value` contains `pattern`: every key of a pattern object is present in the
/// value and matches recursively, arrays match element by element at equal length, and
/// anything else must be equal.
pub fn matches(pattern: &Value, value: &Value) -> bool {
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
