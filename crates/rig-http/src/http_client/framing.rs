//! Incremental SSE and newline-delimited framing of response bytes.
//! SSE dispatch requires a blank line; incomplete events are not flushed at EOF.
//! NDJSON permits a final unterminated line through [`NdjsonFramer::finish`].
//! A framer holds at most its limit ([`FRAME_LIMIT`] unless given another)
//! plus one byte of a frame: a larger frame is refused as [`TooLarge`].
//!
//! ```
//! use rig_http::http_client::framing::NdjsonFramer;
//!
//! let mut framer = NdjsonFramer::new();
//! assert_eq!(framer.push(b"{}\n").collect::<Vec<_>>(), vec![Ok(b"{}".to_vec())]);
//! ```

use std::borrow::Cow;

/// The most bytes one frame of a streamed reply may hold: an SSE event's
/// lines since the last blank line that a framer keeps (its data and any
/// unfinished line), or an NDJSON line. Far above any real frame, and
/// below what would exhaust memory.
pub const FRAME_LIMIT: usize = 64 * 1024 * 1024;

/// A frame, line or input larger than its reader's limit, refused before
/// the reader's buffer grew past it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("more than {limit} bytes")]
pub struct TooLarge {
    /// The most bytes the reader takes.
    pub limit: usize,
    /// The bytes it held when it refused: past `limit`, and the whole size
    /// only when the input ended there.
    pub asked: usize,
}

fn check_size(limit: usize, asked: usize) -> Result<(), TooLarge> {
    if asked > limit {
        Err(TooLarge { limit, asked })
    } else {
        Ok(())
    }
}

/// How a reply's bytes are split into wire frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Framing {
    /// `text/event-stream`: WHATWG event-stream grammar ([`SseFramer`]).
    Sse,
    /// Newline-delimited JSON ([`NdjsonFramer`]).
    Ndjson,
    /// Raw byte chunks delivered incrementally as the transport yields them
    /// (for example streamed binary audio).
    Chunks,
    /// The whole body is one frame.
    Whole,
}

impl Framing {
    /// The incremental framer of a streamed reply. A whole body is one
    /// frame, so it has none.
    pub fn framer(self) -> Option<Framer> {
        self.framer_with_limit(FRAME_LIMIT)
    }

    /// The incremental framer of a streamed reply, refusing a frame past
    /// `limit`.
    fn framer_with_limit(self, limit: usize) -> Option<Framer> {
        let lines = match self {
            Self::Sse => Lines::Sse(SseFramer::with_limit(limit)),
            Self::Ndjson => Lines::Ndjson(NdjsonFramer::with_limit(limit)),
            Self::Chunks => Lines::Chunks { limit },
            Self::Whole => return None,
        };
        Some(Framer { lines })
    }

    /// Split a whole reply body into the frames a decoder reads: one per SSE
    /// event with a non-blank `data` field, one per NDJSON line, or the
    /// whole body. The body is in memory already, so no frame of it is
    /// refused for its size.
    ///
    /// ```
    /// use rig_http::http_client::framing::{Framing, WireFrame};
    ///
    /// let frames = Framing::Sse.split(b"data: {}\n\ndata: [DONE]\n\n");
    /// assert_eq!(frames.len(), 2);
    /// assert_eq!(frames[1].as_str(), "[DONE]");
    /// ```
    pub fn split(&self, bytes: &[u8]) -> Vec<WireFrame> {
        let Some(mut framer) = self.framer_with_limit(usize::MAX) else {
            return (!bytes.is_empty())
                .then(|| WireFrame::from_bytes(bytes.to_vec()))
                .into_iter()
                .collect();
        };
        let mut frames: Vec<WireFrame> = framer.push(bytes).flatten().collect();
        frames.extend(framer.finish());
        frames
    }
}

/// One transport frame, after framing but before decoding.
///
/// The transport layer (SSE framer, NDJSON splitter, websocket reader) owns
/// byte splitting and yields these; a decoder never splits bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WireFrame {
    /// Text payload, such as an SSE `data:` field or WebSocket message.
    Text(String),
    /// Byte payload, such as an NDJSON line or binary frame.
    Bytes(Vec<u8>),
}

impl WireFrame {
    /// The frame payload as text (lossy for byte frames).
    pub fn as_str(&self) -> Cow<'_, str> {
        match self {
            Self::Text(text) => Cow::Borrowed(text),
            Self::Bytes(bytes) => String::from_utf8_lossy(bytes),
        }
    }

    /// The frame payload's bytes.
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Text(text) => text.as_bytes(),
            Self::Bytes(bytes) => bytes,
        }
    }

    /// The frame payload's bytes, owned.
    pub fn into_bytes(self) -> Vec<u8> {
        match self {
            Self::Text(text) => text.into_bytes(),
            Self::Bytes(bytes) => bytes,
        }
    }

    /// A frame of `bytes`: text when they are UTF-8.
    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        match String::from_utf8(bytes) {
            Ok(text) => Self::Text(text),
            Err(error) => Self::Bytes(error.into_bytes()),
        }
    }
}

/// The incremental framer of one streamed reply, from [`Framing::framer`].
#[derive(Debug)]
pub struct Framer {
    lines: Lines,
}

#[derive(Debug)]
enum Lines {
    Sse(SseFramer),
    Ndjson(NdjsonFramer),
    Chunks { limit: usize },
}

impl Framer {
    /// Feed one transport chunk; yields every frame it completed, and
    /// [`TooLarge`] in the place of a frame past the limit: SSE yields
    /// nothing after it, NDJSON reads on after that line, and raw chunk
    /// framing emits each non-empty transport chunk directly. An SSE event
    /// whose data is only whitespace is a heartbeat, not a frame.
    pub fn push(&mut self, chunk: &[u8]) -> impl Iterator<Item = Result<WireFrame, TooLarge>> + '_ {
        let (sse, ndjson, raw) = match &mut self.lines {
            Lines::Sse(framer) => (Some(framer.push(chunk)), None, None),
            Lines::Ndjson(framer) => (None, Some(framer.push(chunk)), None),
            Lines::Chunks { limit } => {
                let item = (!chunk.is_empty()).then(|| {
                    check_size(*limit, chunk.len()).map(|()| WireFrame::Bytes(chunk.to_vec()))
                });
                (None, None, item)
            }
        };
        let events = sse.into_iter().flatten().filter_map(|event| match event {
            Ok(event) if event.data.trim().is_empty() => None,
            other => Some(other.map(|event| WireFrame::Text(event.data))),
        });
        let lines = ndjson.into_iter().flatten();
        events
            .chain(lines.map(|line| line.map(WireFrame::from_bytes)))
            .chain(raw)
    }

    /// The stream ended: NDJSON's unterminated last line. SSE dispatches
    /// only on a blank line, and chunk framing emits immediately, so neither
    /// retains trailing bytes.
    pub fn finish(&mut self) -> Option<WireFrame> {
        match &mut self.lines {
            Lines::Sse(_) | Lines::Chunks { .. } => None,
            Lines::Ndjson(framer) => framer.finish().map(WireFrame::from_bytes),
        }
    }

    /// Bytes pushed but not yet part of a frame, for truncation
    /// diagnostics: [`SseFramer::pending`] or [`NdjsonFramer::pending`].
    pub fn pending(&self) -> usize {
        match &self.lines {
            Lines::Sse(framer) => framer.pending(),
            Lines::Ndjson(framer) => framer.pending(),
            Lines::Chunks { .. } => 0,
        }
    }
}

/// One dispatched `text/event-stream` event.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SseEvent {
    /// The `event:` field, `"message"` when the stream named none.
    pub event: Cow<'static, str>,
    /// The joined `data:` fields, without the terminating newline.
    pub data: String,
    /// The stream's last event id, empty when none was ever set.
    pub id: String,
    /// Most recent parsed `retry:` value since the previous emitted event,
    /// saturating at `u64::MAX`. This value does not trigger automatic
    /// reconnection.
    pub retry: Option<u64>,
}

/// A field recognized by the SSE grammar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SseField {
    /// A payload line.
    Data,
    /// An event type.
    Event,
    /// An accepted event id.
    Id,
    /// A blank dispatch line.
    Blank,
    /// A comment, retry, ignored id or unknown field.
    Other,
}

/// Original byte ranges of one line consumed by [`SseFramer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseLine {
    /// Whole line, including its line ending, at saturating stream offsets.
    pub span: std::ops::Range<usize>,
    /// Line content without its ending or an initial BOM.
    pub content: std::ops::Range<usize>,
    /// Field value after a colon and optional space, when present.
    pub value: Option<std::ops::Range<usize>>,
    /// The field accepted by the grammar.
    pub field: SseField,
}

/// Parsed events and source lines consumed by a recording operation.
#[derive(Debug, Default)]
pub struct SseBatch {
    /// Events emitted in order, each paired with the saturating stream offset
    /// of its completing line ending or retained EOF.
    pub events: Vec<(SseEvent, usize)>,
    /// Source lines in order, including non-dispatching lines.
    pub lines: Vec<SseLine>,
}

/// Whether one SSE push enforces the live frame limit or records an in-memory
/// body with source spans.
enum SseMode<'a> {
    Live,
    Recording(&'a mut SseBatch),
}

/// The optional leading byte-order mark, which the grammar ignores.
const BOM: [u8; 3] = [0xef, 0xbb, 0xbf];

/// A push parser for the WHATWG `text/event-stream` grammar, which holds at
/// most its limit plus one byte of an event ([`TooLarge`]).
#[derive(Debug)]
pub struct SseFramer {
    /// Bytes not yet consumed as a complete line.
    buffer: Vec<u8>,
    /// The last line ended at a CR that was the last byte pushed, so an LF
    /// opening the next chunk completes that CRLF.
    after_cr: bool,
    /// Events completed by the current `push`, and its refusal.
    ready: Vec<Result<SseEvent, TooLarge>>,
    event_type: String,
    data: String,
    last_event_id: String,
    retry: Option<u64>,
    /// Number of matching bytes while the leading BOM is undecided.
    bom_prefix: Option<u8>,
    /// Bytes of complete lines consumed since the last blank line.
    since_dispatch: usize,
    /// Absolute byte position after the last consumed line or BOM.
    offset: usize,
    /// The most bytes of an event it holds: its unfinished line and its data.
    limit: usize,
    /// The bytes of the ids copied into the events of the current push.
    copied: usize,
    /// Whether it refused an event, after which it reads nothing more.
    refused: bool,
}

impl Default for SseFramer {
    fn default() -> Self {
        Self::with_limit(FRAME_LIMIT)
    }
}

impl SseFramer {
    /// A framer at the start of a stream, refusing an event past
    /// [`FRAME_LIMIT`].
    pub fn new() -> Self {
        Self::default()
    }

    /// A framer at the start of a stream, refusing an event that holds more
    /// than `limit` bytes.
    pub fn with_limit(limit: usize) -> Self {
        Self {
            buffer: Vec::new(),
            after_cr: false,
            ready: Vec::new(),
            event_type: String::new(),
            data: String::new(),
            last_event_id: String::new(),
            retry: None,
            bom_prefix: Some(0),
            since_dispatch: 0,
            offset: 0,
            limit,
            copied: 0,
            refused: false,
        }
    }

    /// Feed one transport chunk; yields every event it completed, then
    /// [`TooLarge`] once an event holds more than the limit, after which it
    /// yields nothing. The chunk goes in by pieces no larger than the room
    /// left, so the framer never holds more than one byte past the limit.
    /// An event holds its unfinished line, data, type and its copies of the
    /// last id; comments and heartbeats hold nothing.
    pub fn push(&mut self, chunk: &[u8]) -> std::vec::Drain<'_, Result<SseEvent, TooLarge>> {
        let mut rest = chunk;
        self.copied = 0;
        while !self.refused && !rest.is_empty() {
            let room = self.limit.saturating_sub(self.held()).saturating_add(1);
            let (piece, after) = rest.split_at(room.min(rest.len()));
            self.push_inner(piece, &mut SseMode::Live);
            rest = after;
            if !self.refused {
                self.check_room(0);
            }
        }
        self.ready.drain(..)
    }

    /// The bytes of the current event it holds: its unfinished line, its
    /// data, type and last id, and the ids copied into the events of this
    /// push.
    fn held(&self) -> usize {
        self.buffer
            .len()
            .saturating_add(self.data.len())
            .saturating_add(self.event_type.len())
            .saturating_add(self.last_event_id.len())
            .saturating_add(self.copied)
    }

    /// Refuse once, before retaining the next field or copying the id.
    fn check_room(&mut self, extra: usize) -> bool {
        let Err(error) = check_size(self.limit, self.held().saturating_add(extra)) else {
            return true;
        };
        self.refused = true;
        self.buffer = Vec::new();
        self.data = String::new();
        self.event_type = String::new();
        self.last_event_id = String::new();
        self.copied = 0;
        self.ready.push(Err(error));
        false
    }

    /// Visit one block of a UTF-8 recording at a time, including blocks with
    /// no dispatch and an unterminated tail. Ranges refer to `text`. Like
    /// [`Self::push_recording`], this does not enforce the live frame limit.
    pub fn visit_recording(text: &str, mut visit: impl FnMut(&[SseLine], Option<&SseEvent>)) {
        let mut framer = Self::new();
        let mut rest = framer.strip_bom(text.as_bytes());
        let mut batch = SseBatch::default();
        while !rest.is_empty() {
            let (line, tail) = terminated_line(rest, 0).unwrap_or((rest, &[]));
            let mut mode = SseMode::Recording(&mut batch);
            framer.consume_line(line, rest.len() - tail.len(), &mut mode);
            rest = tail;
            if line.is_empty() || rest.is_empty() {
                if !line.is_empty() {
                    framer.dispatch(&mut mode);
                }
                visit(&batch.lines, batch.events.first().map(|(event, _)| event));
                batch.lines.clear();
                batch.events.clear();
            }
        }
    }

    /// Feed a chunk and retain parsed events with source ranges for recording.
    pub fn push_recording(&mut self, chunk: &[u8]) -> SseBatch {
        if self.refused {
            return SseBatch::default();
        }
        let mut batch = SseBatch::default();
        self.push_inner(chunk, &mut SseMode::Recording(&mut batch));
        batch
    }

    /// Retain an incomplete final event for a recording, without changing
    /// the normal SSE rule that EOF does not dispatch it.
    pub fn finish_recording(&mut self) -> SseBatch {
        if self.refused {
            return SseBatch::default();
        }
        let mut batch = SseBatch::default();
        if let Some(matched @ 1..) = self.bom_prefix {
            self.buffer
                .extend_from_slice(BOM.get(..usize::from(matched)).unwrap_or_default());
            self.bom_prefix = None;
        }
        if !self.buffer.is_empty() {
            let buffer = std::mem::take(&mut self.buffer);
            self.consume_line(&buffer, buffer.len(), &mut SseMode::Recording(&mut batch));
        }
        self.dispatch(&mut SseMode::Recording(&mut batch));
        batch
    }

    fn push_inner(&mut self, chunk: &[u8], mode: &mut SseMode<'_>) {
        let mut chunk = self.strip_bom(chunk);
        if self.after_cr
            && let Some((&first, rest)) = chunk.split_first()
        {
            self.after_cr = false;
            if first == b'\n' {
                chunk = rest;
                self.offset = self.offset.saturating_add(1);
                // Pending bytes are counted as if the CRLF had arrived whole.
                if self.since_dispatch > 0 {
                    self.since_dispatch = self.since_dispatch.saturating_add(1);
                }
            }
        }
        let buffer = std::mem::take(&mut self.buffer);
        let tail = scan_lines(buffer, chunk, |mut rest, mut scanned| {
            while let Some((line, next)) = terminated_line(rest, scanned) {
                scanned = 0;
                self.after_cr = next.is_empty() && rest.last() == Some(&b'\r');
                self.consume_line(line, rest.len() - next.len(), mode);
                if self.refused {
                    return &[];
                }
                rest = next;
            }
            rest
        });
        if !self.refused {
            self.buffer = tail;
        }
    }

    /// `consumed` includes the line ending, if any. `line` does not.
    fn consume_line(&mut self, line: &[u8], consumed: usize, mode: &mut SseMode<'_>) {
        let start = self.offset;
        self.offset = self.offset.saturating_add(consumed);
        self.since_dispatch = self.since_dispatch.saturating_add(consumed);
        let text = std::str::from_utf8(line);
        if matches!(mode, SseMode::Live) {
            // Count replacement characters before allocating the lossy string.
            let len = text.map_or_else(|_| decoded_len(line), str::len);
            if !self.check_room(len) {
                return;
            }
        }
        let text = text
            .map(Cow::Borrowed)
            .unwrap_or_else(|_| String::from_utf8_lossy(line));
        let (field, value) = self.line(&text, mode);
        if let SseMode::Recording(batch) = mode {
            let end = start.saturating_add(line.len());
            batch.lines.push(SseLine {
                span: start..self.offset,
                content: start..end,
                value: value.map(|at| start.saturating_add(at)..end),
                field,
            });
        }
    }

    /// Saturating count of buffered bytes and complete lines since the last
    /// blank line. Excludes any undecided leading BOM prefix; exposes no frame data.
    pub fn pending(&self) -> usize {
        self.since_dispatch.saturating_add(self.buffer.len())
    }

    /// Consume the stream's optional leading BOM, which may itself be split
    /// across chunks. Returns the chunk with any BOM bytes removed.
    fn strip_bom<'a>(&mut self, chunk: &'a [u8]) -> &'a [u8] {
        let Some(matched) = self.bom_prefix.take() else {
            return chunk;
        };
        let (prefix, remaining) = BOM.split_at(usize::from(matched));
        if let Some(rest) = chunk.strip_prefix(remaining) {
            self.offset = self.offset.saturating_add(BOM.len());
            rest
        } else if remaining.starts_with(chunk) {
            self.bom_prefix = u8::try_from(prefix.len() + chunk.len()).ok();
            &[]
        } else {
            // Only bytes withheld from earlier chunks need replaying.
            self.buffer.extend_from_slice(prefix);
            chunk
        }
    }

    /// Process one complete line of the grammar.
    fn line(&mut self, line: &str, mode: &mut SseMode<'_>) -> (SseField, Option<usize>) {
        if line.is_empty() {
            self.dispatch(mode);
            return (SseField::Blank, None);
        }
        // A line starting with a colon is a comment.
        if line.starts_with(':') {
            return (SseField::Other, None);
        }
        let (field, value, at) = match line.split_once(':') {
            Some((field, value)) => {
                let value = value.strip_prefix(' ').unwrap_or(value);
                (field, value, Some(line.len() - value.len()))
            }
            None => (line, "", None),
        };
        let field = match field {
            "event" => {
                self.event_type.clear();
                self.event_type.push_str(value);
                SseField::Event
            }
            "data" => {
                if self.data.is_empty() {
                    self.data.reserve_exact(value.len().saturating_add(1));
                }
                self.data.push_str(value);
                self.data.push('\n');
                SseField::Data
            }
            // A NUL in an id is ignored outright, per the grammar.
            "id" if !value.contains('\0') => {
                self.last_event_id.clear();
                self.last_event_id.push_str(value);
                SseField::Id
            }
            "retry" if !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit()) => {
                // Digits only is a valid field, so a value past `u64` saturates.
                self.retry = Some(value.parse().unwrap_or(u64::MAX));
                SseField::Other
            }
            _ => SseField::Other,
        };
        (field, at)
    }

    /// A blank line ends an event. An event with no data is not dispatched:
    /// it only resets the event type, as the grammar says.
    fn dispatch(&mut self, mode: &mut SseMode<'_>) {
        self.since_dispatch = 0;
        if self.data.is_empty() {
            self.event_type.clear();
            return;
        }
        self.data.pop();
        if matches!(mode, SseMode::Live) {
            // The event copies the last id: refuse before a copy passes the
            // limit.
            if !self.check_room(self.last_event_id.len()) {
                return;
            }
            self.copied = self.copied.saturating_add(self.last_event_id.len());
        }
        let event = if self.event_type.is_empty() {
            Cow::Borrowed("message")
        } else {
            Cow::Owned(std::mem::take(&mut self.event_type))
        };
        let event = SseEvent {
            event,
            data: std::mem::take(&mut self.data),
            id: self.last_event_id.clone(),
            retry: self.retry.take(),
        };
        self.event_type.clear();
        match mode {
            SseMode::Live => self.ready.push(Ok(event)),
            SseMode::Recording(batch) => batch.events.push((event, self.offset)),
        }
    }
}

/// Splits nonempty newline-delimited payloads without validating JSON.
/// A nonempty unterminated last line is available through [`Self::finish`].
/// A line counts its bytes before its line end, LF or CRLF.
#[derive(Debug)]
pub struct NdjsonFramer {
    buffer: Vec<u8>,
    ready: Vec<Result<Vec<u8>, TooLarge>>,
    /// The most bytes of a line it holds.
    limit: usize,
    /// Whether it refused the line it reads, whose rest it skips.
    skipping: bool,
}

impl Default for NdjsonFramer {
    fn default() -> Self {
        Self::with_limit(FRAME_LIMIT)
    }
}

impl NdjsonFramer {
    /// A framer at the start of a stream, refusing a line past
    /// [`FRAME_LIMIT`].
    pub fn new() -> Self {
        Self::default()
    }

    /// A framer at the start of a stream, refusing a line of more than
    /// `limit` bytes.
    pub fn with_limit(limit: usize) -> Self {
        Self {
            buffer: Vec::new(),
            ready: Vec::new(),
            limit,
            skipping: false,
        }
    }

    /// Feed one transport chunk; yields every line it completed, and
    /// [`TooLarge`] in the place of a line longer than the limit, whose
    /// rest up to its LF it skips. Blank lines are not frames. The chunk
    /// goes in by pieces no larger than the room left, so the framer never
    /// holds more than one byte past the limit.
    pub fn push(&mut self, chunk: &[u8]) -> std::vec::Drain<'_, Result<Vec<u8>, TooLarge>> {
        let mut rest = chunk;
        while !rest.is_empty() {
            if self.skipping {
                let Some(end) = memchr::memchr(b'\n', rest) else {
                    break;
                };
                self.skipping = false;
                rest = rest.get(end + 1..).unwrap_or_default();
                continue;
            }
            let room = self.limit.saturating_sub(self.held()).saturating_add(1);
            let (piece, after) = rest.split_at(room.min(rest.len()));
            self.lines(piece);
            rest = after;
            if let Err(error) = check_size(self.limit, self.held()) {
                self.buffer = Vec::new();
                self.skipping = true;
                self.ready.push(Err(error));
            }
        }
        self.ready.drain(..)
    }

    /// The bytes of the line it holds; a CR at its end may be half of its
    /// line end, so it does not count yet.
    fn held(&self) -> usize {
        let cr = self.buffer.last() == Some(&b'\r');
        self.buffer.len() - usize::from(cr)
    }

    /// Takes the lines `chunk` completes, keeping its unterminated end.
    fn lines(&mut self, chunk: &[u8]) {
        let buffer = std::mem::take(&mut self.buffer);
        self.buffer = scan_lines(buffer, chunk, |mut rest, mut scanned| {
            while let Some((line, end)) = split_lf(rest, scanned) {
                scanned = 0;
                let line = line.strip_suffix(b"\r").unwrap_or(line);
                // A CR that was not the line's end counts after all.
                if !line.is_empty() {
                    self.ready
                        .push(check_size(self.limit, line.len()).map(|()| line.to_vec()));
                }
                rest = end.get(1..).unwrap_or_default();
            }
            rest
        });
    }

    /// The unterminated last line, if the stream ended with a nonempty one,
    /// none after a refused one. A CR ending it is part of the line end, as
    /// in [`Self::push`].
    pub fn finish(&mut self) -> Option<Vec<u8>> {
        let mut line = std::mem::take(&mut self.buffer);
        if line.last() == Some(&b'\r') {
            line.pop();
        }
        (!line.is_empty()).then_some(line)
    }

    /// Bytes of an unterminated trailing line, for truncation diagnostics.
    pub fn pending(&self) -> usize {
        self.buffer.len()
    }
}

/// Scan a chunk in place unless it continues a partial line. The scanner
/// skips the known prefix and returns the unconsumed suffix to keep.
fn scan_lines(
    mut buffer: Vec<u8>,
    chunk: &[u8],
    scan: impl FnOnce(&[u8], usize) -> &[u8],
) -> Vec<u8> {
    let scanned = buffer.len();
    if scanned == 0 {
        buffer.extend_from_slice(scan(chunk, 0));
    } else {
        buffer.extend_from_slice(chunk);
        let remaining = scan(&buffer, scanned).len();
        buffer.drain(..buffer.len() - remaining);
    }
    buffer
}

/// The bytes `line` takes once decoded, each run that is not UTF-8 as one
/// replacement character.
fn decoded_len(line: &[u8]) -> usize {
    let replacement = char::REPLACEMENT_CHARACTER.len_utf8();
    line.utf8_chunks().fold(0, |len, chunk| {
        let invalid = if chunk.invalid().is_empty() {
            0
        } else {
            replacement
        };
        len.saturating_add(chunk.valid().len())
            .saturating_add(invalid)
    })
}

/// The first complete line in `buffer`, without its line end, and the
/// bytes after that line end; the first `scanned` bytes hold no line end.
///
/// A CR ends a line at once, as the grammar says; an LF right after it in
/// `buffer` belongs to the same line end.
fn terminated_line(buffer: &[u8], scanned: usize) -> Option<(&[u8], &[u8])> {
    let tail = buffer.get(scanned..)?;
    let offset = memchr::memchr2(b'\n', b'\r', tail)?;
    let (line, end) = buffer.split_at_checked(scanned + offset)?;
    let rest = end.strip_prefix(b"\r\n").or_else(|| end.get(1..));
    Some((line, rest.unwrap_or_default()))
}

/// `buffer` split before its first LF byte; the first `scanned` bytes hold none.
fn split_lf(buffer: &[u8], scanned: usize) -> Option<(&[u8], &[u8])> {
    let tail = buffer.get(scanned..)?;
    let offset = memchr::memchr(b'\n', tail)?;
    buffer.split_at_checked(scanned + offset)
}

#[cfg(test)]
mod tests;
