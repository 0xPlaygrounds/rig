//! The one engine every protocol runs a script on. It is the only consumer of client
//! frames: it records each one as it takes it in, so the log is in match order.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Map, Value};
use tokio::sync::{mpsc, watch};
use tokio::task::JoinSet;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::protocol::CloseFrame;

use crate::clock::Clock;
use crate::net;
use crate::protocol::Protocol;
use crate::script::{Audio, Script, Step, matches, merge};

/// Client frames a fake records before it stops recording and fails the script.
const MAX_FRAMES: usize = 1 << 16;
/// Client payload bytes a fake records before it stops recording and fails the script.
const MAX_BYTES: usize = 256 << 20;
/// Client frames that may wait for an `expect` step while the script sends or waits.
const MAX_PENDING: usize = 4096;

/// One thing a client did, as JSON, with its kind, the connection and the virtual time.
///
/// A WebSocket opening is `{"method", "path", "query", "headers", "upgrade":
/// "websocket"}`, or `"upgrade": "rejected"` when the handshake is invalid. An HTTP
/// request is the same with `"body"` instead of `"upgrade"`: its JSON when it parses,
/// else its text, else `{"binary": base64}`, or null when it could not be read. A
/// request head that could not be read is `{"request": null}`. These are
/// [`FrameKind::Open`] frames. A message is its JSON (the text for a text frame that
/// is not JSON, `{"binary": base64}` for a binary frame that does not carry JSON, null
/// for a frame that breaks RFC 6455). A socket ending is a [`FrameKind::Close`] frame:
/// `{"close": {"code", "reason"}}` for a Close frame with a status, `{"close": {}}`
/// for an empty Close frame, or `{"close": null}` when the socket ended without a
/// Close frame. Header names are lowercase; query values are not percent-decoded; a
/// repeated header or query key has an array of its values.
#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    pub kind: FrameKind,
    /// The connection, numbered from 0 in the order the fake saw them.
    pub conn: usize,
    /// The virtual time the engine took the frame in.
    pub at: Duration,
    pub value: Value,
}

/// Whether a [`Frame`] opens a connection, is a message on a socket or is a socket's
/// ending. Only the fake's sockets make `Open` and `Close` frames, from a handshake
/// or request and from the socket's end, so no message can pass for either.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameKind {
    /// A WebSocket opening or an HTTP request, valid or not.
    Open,
    /// A message on a socket.
    Sent,
    /// A socket's ending.
    Close,
}

/// Why a script failed. `step` is the index of the failing step.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum ScriptError {
    #[error("step {step}: expected a client frame matching {expected}, got {actual}")]
    Unexpected {
        step: usize,
        expected: Value,
        actual: Value,
    },
    #[error("step {step}: busy, and got {actual}")]
    Refused { step: usize, actual: Value },
    #[error("step {step}: listening for {expected}, got {actual}")]
    Unheard {
        step: usize,
        expected: &'static str,
        actual: Value,
    },
    #[error("step {step}: connection {conn} sent an invalid frame ({reason}): {actual}")]
    Invalid {
        step: usize,
        conn: usize,
        reason: String,
        actual: Value,
    },
    #[error("step {step}: the script ended with the client frame {actual} unmatched")]
    Unmatched { step: usize, actual: Value },
    #[error("step {step}: no client frame has been matched yet, so there is no connection")]
    NoConnection { step: usize },
    #[error("step {step}: connection {conn} is closed")]
    Closed { step: usize, conn: usize },
    #[error("step {step}: connection {conn} is not an HTTP request")]
    NotHttp { step: usize, conn: usize },
    #[error("step {step}: the event type {kind:?} has a line break, so it is no SSE event name")]
    EventName { step: usize, kind: String },
    #[error("step {step}: an audio frame is larger than 1 MiB")]
    Audio { step: usize },
    #[error("step {step}: dialing {url} failed: {reason}")]
    Dial {
        step: usize,
        url: String,
        reason: String,
    },
    #[error("more than {0} client frames or bytes are recorded or waiting")]
    Overflow(usize),
    #[error("the engine stopped before the script ended")]
    Stopped,
}

/// What connections hand the engine.
pub(crate) enum Inbound {
    /// A connection the engine can send on, always before that connection's frames,
    /// with the path of its WebSocket opening, empty for an HTTP request.
    Open { conn: usize, tx: Tx, path: String },
    /// A client frame of `size` payload bytes; a `Close` one is a socket's last, and
    /// `invalid` says why the client broke the protocol sending it.
    Frame {
        conn: usize,
        kind: FrameKind,
        value: Value,
        size: usize,
        invalid: Option<String>,
    },
}

/// The sending half of a connection.
pub(crate) enum Tx {
    Ws(mpsc::Sender<Message>),
    Http(mpsc::Sender<HttpPart>),
}

/// One part of an HTTP response.
pub(crate) enum HttpPart {
    Respond(u16, Value),
    Event(Value),
    Abort,
}

/// A connection the engine sends on, with its stream state.
struct Out {
    tx: Tx,
    /// Where its audio stream starts: its opening, or a phone stream's `start`.
    origin: Duration,
    /// Stamped server events sent.
    events: u64,
    /// Audio frames sent.
    chunks: u64,
    /// Where its audio stream has got to, from `origin`.
    audio_end: Duration,
    /// Ids that sent events give later audio events.
    context: Map<String, Value>,
    /// The path of its WebSocket opening, empty on an HTTP request or a dialled socket.
    path: String,
}

impl Out {
    fn new(tx: Tx, origin: Duration, path: String) -> Self {
        Self {
            tx,
            origin,
            events: 0,
            chunks: 0,
            audio_end: Duration::ZERO,
            context: Map::new(),
            path,
        }
    }
}

/// What a test can wait on: whether the engine is idle until a client frame or the
/// clock moves it on.
#[derive(Default)]
struct Status {
    /// Inbound items handed over and not yet taken in.
    queued: usize,
    /// Client frames taken in.
    taken: usize,
    /// While the engine waits: the virtual time it waits for, if any.
    waiting: Option<Option<Duration>>,
}

#[derive(Default)]
struct Recording {
    frames: Vec<Frame>,
    bytes: usize,
}

/// What the engine and the connections share.
pub(crate) struct Shared {
    pub(crate) clock: Clock,
    pub(crate) protocol: Protocol,
    recording: Mutex<Recording>,
    overflowed: AtomicBool,
    inbound: mpsc::Sender<Inbound>,
    conns: AtomicUsize,
    status: watch::Sender<Status>,
}

impl Shared {
    pub(crate) fn new(clock: Clock, protocol: Protocol, inbound: mpsc::Sender<Inbound>) -> Self {
        Self {
            clock,
            protocol,
            recording: Mutex::default(),
            overflowed: AtomicBool::new(false),
            inbound,
            conns: AtomicUsize::new(0),
            status: watch::Sender::new(Status::default()),
        }
    }

    pub(crate) fn conn(&self) -> usize {
        self.conns.fetch_add(1, Ordering::Relaxed)
    }

    pub(crate) async fn open(&self, conn: usize, tx: Tx, path: String) {
        self.hand(Inbound::Open { conn, tx, path }).await;
    }

    /// Hands a client frame to the engine, which records it.
    pub(crate) async fn push(&self, conn: usize, kind: FrameKind, value: Value, size: usize) {
        self.hand(Inbound::Frame {
            conn,
            kind,
            value,
            size,
            invalid: None,
        })
        .await;
    }

    /// Hands the engine a frame that breaks the protocol, which fails the script
    /// before any pattern sees it.
    pub(crate) async fn reject(
        &self,
        conn: usize,
        kind: FrameKind,
        value: Value,
        size: usize,
        reason: String,
    ) {
        self.hand(Inbound::Frame {
            conn,
            kind,
            value,
            size,
            invalid: Some(reason),
        })
        .await;
    }

    async fn hand(&self, inbound: Inbound) {
        self.status.send_modify(|status| status.queued += 1);
        // The engine outlives every connection, so a failed send only happens on drop.
        if self.inbound.send(inbound).await.is_err() {
            self.status
                .send_modify(|status| status.queued = status.queued.saturating_sub(1));
        }
    }

    fn record(&self, frame: Frame, size: usize) {
        let mut recording = self.recording.lock().unwrap_or_else(|e| e.into_inner());
        let bytes = recording.bytes.saturating_add(size);
        if recording.frames.len() < MAX_FRAMES && bytes <= MAX_BYTES {
            recording.frames.push(frame);
            recording.bytes = bytes;
        } else {
            self.overflowed.store(true, Ordering::Relaxed);
        }
        drop(recording);
        self.status
            .send_modify(|status| status.taken = status.taken.saturating_add(1));
    }

    pub(crate) fn frames(&self) -> Vec<Frame> {
        self.recording
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .frames
            .clone()
    }

    pub(crate) fn overflowed(&self) -> bool {
        self.overflowed.load(Ordering::Relaxed)
    }

    pub(crate) fn recorded(&self) -> usize {
        self.recording
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .frames
            .len()
    }

    /// Resolves once the engine has taken in `frames` client frames, has nothing
    /// handed to it left, and waits for a client frame or a time the clock has not
    /// reached.
    pub(crate) async fn settled(&self, frames: usize) {
        let mut status = self.status.subscribe();
        // `self` holds the sender, so the wait cannot fail.
        let _ = status
            .wait_for(|status| {
                status.queued == 0
                    && status.taken >= frames
                    && match status.waiting {
                        Some(None) => true,
                        Some(Some(at)) => self.clock.now() < at,
                        None => false,
                    }
            })
            .await;
    }
}

pub(crate) struct Engine {
    shared: Arc<Shared>,
    script: Script,
    inbound: mpsc::Receiver<Inbound>,
    conns: HashMap<usize, Out>,
    pending: VecDeque<Frame>,
    current: Option<usize>,
    /// The step in progress listens to the microphone.
    hearing: bool,
    /// Sockets a `close` step closed, whose endings answer that close.
    closed: HashSet<usize>,
    /// Dialed sockets, aborted with the engine.
    sockets: JoinSet<()>,
}

impl Engine {
    pub(crate) fn new(
        shared: Arc<Shared>,
        script: Script,
        inbound: mpsc::Receiver<Inbound>,
    ) -> Self {
        Self {
            shared,
            script,
            inbound,
            conns: HashMap::new(),
            pending: VecDeque::new(),
            current: None,
            hearing: false,
            closed: HashSet::new(),
            sockets: JoinSet::new(),
        }
    }

    /// Plays the script, publishes the outcome, then keeps taking frames in without
    /// recording them, so clients are never blocked and sockets opened later stay open.
    pub(crate) async fn run(mut self, done: watch::Sender<Option<Result<(), ScriptError>>>) {
        let steps = std::mem::take(&mut self.script.steps);
        let mut outcome = Ok(());
        for (index, step) in steps.iter().enumerate() {
            outcome = self.step(index, step).await;
            if outcome.is_err() {
                break;
            }
        }
        if outcome.is_ok() {
            outcome = self.leftover(steps.len());
        }
        let failed = outcome.is_err();
        done.send_replace(Some(outcome));
        loop {
            // HTTP bodies end with the script; sockets stay open until the fake drops,
            // unless the script failed.
            if failed {
                self.conns.clear();
            } else {
                self.conns.retain(|_, out| matches!(out.tx, Tx::Ws(_)));
            }
            while self.sockets.try_join_next().is_some() {}
            match self.take(None).await {
                Some(Inbound::Open { conn, tx, path }) => {
                    let out = Out::new(tx, self.shared.clock.now(), path);
                    self.conns.insert(conn, out);
                }
                Some(Inbound::Frame {
                    conn,
                    kind: FrameKind::Close,
                    ..
                }) => {
                    self.conns.remove(&conn);
                }
                _ => {}
            }
        }
    }

    /// Fails on the first client frame the script took in but never matched, else on
    /// the first one already queued when the script ended. Only what is queued then
    /// is checked, so clients that keep sending cannot hold the outcome back.
    fn leftover(&mut self, step: usize) -> Result<(), ScriptError> {
        let unmatched = |frame: Frame| ScriptError::Unmatched {
            step,
            actual: frame.value,
        };
        if let Some(frame) = self.pending.pop_front() {
            return Err(unmatched(frame));
        }
        for _ in 0..self.inbound.len() {
            let Ok(inbound) = self.inbound.try_recv() else {
                break;
            };
            self.shared
                .status
                .send_modify(|status| status.queued = status.queued.saturating_sub(1));
            if let Some(frame) = self.intake(step, inbound)? {
                return Err(unmatched(frame));
            }
        }
        Ok(())
    }

    async fn step(&mut self, step: usize, action: &Step) -> Result<(), ScriptError> {
        match action {
            Step::Expect { kind, pattern } => {
                // The client reads an HTTP body to its end before it sends again.
                if let Some(conn) = self.current
                    && self
                        .conns
                        .get(&conn)
                        .is_some_and(|out| matches!(out.tx, Tx::Http(_)))
                {
                    self.conns.remove(&conn);
                }
                let frame = self.next(step).await?;
                if frame.kind != *kind || !matches(pattern, &frame.value) {
                    return Err(ScriptError::Unexpected {
                        step,
                        expected: pattern.clone(),
                        actual: frame.value,
                    });
                }
                self.current = Some(frame.conn);
                Ok(())
            }
            Step::Hear { speech } => {
                self.hearing = true;
                let heard = self.hear(step, *speech).await;
                self.hearing = false;
                heard
            }
            Step::Send(event) => self.send(step, event.clone()).await,
            Step::Respond { status, body } => {
                let (conn, tx) = self.http(step)?;
                let _ = tx.send(HttpPart::Respond(*status, body.clone())).await;
                self.conns.remove(&conn);
                Ok(())
            }
            Step::Audio(audio) => self.audio(step, audio).await,
            Step::Wait(duration) => {
                let at = self.shared.clock.now().saturating_add(*duration);
                self.wait_until(step, at, None).await.map(|_| ())
            }
            Step::Busy(duration) => {
                let at = self.shared.clock.now().saturating_add(*duration);
                self.wait_until(step, at, None).await?;
                match self.pending.pop_front() {
                    Some(frame) => Err(ScriptError::Refused {
                        step,
                        actual: frame.value,
                    }),
                    None => Ok(()),
                }
            }
            Step::Close { code, reason } => self.close(step, *code, reason).await,
            Step::Dial(url) => {
                let (ws, _) = tokio_tungstenite::connect_async_with_config(
                    url.as_str(),
                    Some(net::config()),
                    false,
                )
                .await
                .map_err(|e| ScriptError::Dial {
                    step,
                    url: url.clone(),
                    reason: e.to_string(),
                })?;
                let conn = self.shared.conn();
                let (tx, rx) = mpsc::channel(256);
                let origin = self.shared.clock.now();
                self.conns
                    .insert(conn, Out::new(Tx::Ws(tx), origin, String::new()));
                while self.sockets.try_join_next().is_some() {}
                self.sockets
                    .spawn(net::run_socket(ws, conn, self.shared.clone(), rx));
                self.current = Some(conn);
                Ok(())
            }
        }
    }

    /// Takes frames in until one of the microphone is speech, or silence.
    async fn hear(&mut self, step: usize, speech: bool) -> Result<(), ScriptError> {
        loop {
            let frame = self.next(step).await?;
            let sounds = match frame.kind {
                FrameKind::Sent => self.shared.protocol.sounds(&frame.value),
                FrameKind::Open | FrameKind::Close => None,
            };
            match sounds {
                Some(sounds) if sounds == speech => {
                    self.current = Some(frame.conn);
                    return Ok(());
                }
                Some(_) => {}
                None => {
                    return Err(ScriptError::Unheard {
                        step,
                        expected: if speech { "speech" } else { "silence" },
                        actual: frame.value,
                    });
                }
            }
        }
    }

    /// Waits for the next inbound item, or `None` once the clock reaches `deadline`.
    async fn take(&mut self, deadline: Option<Duration>) -> Option<Inbound> {
        let clock = self.shared.clock.clone();
        self.shared
            .status
            .send_modify(|status| status.waiting = Some(deadline));
        let inbound = tokio::select! {
            biased;
            inbound = self.inbound.recv() => match inbound {
                Some(inbound) => Some(inbound),
                // `Shared` keeps a sender alive as long as the engine runs.
                None => std::future::pending().await,
            },
            () = async {
                match deadline {
                    Some(at) => clock.reach(at).await,
                    None => std::future::pending().await,
                }
            } => None,
        };
        self.shared.status.send_modify(|status| {
            status.waiting = None;
            if inbound.is_some() {
                status.queued = status.queued.saturating_sub(1);
            }
        });
        inbound
    }

    /// The next client frame that no ignore pattern matches.
    async fn next(&mut self, step: usize) -> Result<Frame, ScriptError> {
        if let Some(frame) = self.pending.pop_front() {
            return Ok(frame);
        }
        loop {
            if let Some(inbound) = self.take(None).await
                && let Some(frame) = self.intake(step, inbound)?
            {
                return Ok(frame);
            }
        }
    }

    /// Takes an inbound item in: records a frame and returns it unless it is ignored (a
    /// socket's ending never is) or answers a `close` step. Fails when the recording overflows or the frame broke
    /// the protocol, before any pattern sees it.
    fn intake(&mut self, step: usize, inbound: Inbound) -> Result<Option<Frame>, ScriptError> {
        let now = self.shared.clock.now();
        let (conn, kind, value, size, invalid) = match inbound {
            Inbound::Open { conn, tx, path } => {
                self.conns.insert(conn, Out::new(tx, now, path));
                return Ok(None);
            }
            Inbound::Frame {
                conn,
                kind,
                value,
                size,
                invalid,
            } => (conn, kind, value, size, invalid),
        };
        let end = kind == FrameKind::Close;
        if end {
            self.conns.remove(&conn);
        }
        let frame = Frame {
            kind,
            conn,
            at: now,
            value,
        };
        self.shared.record(frame.clone(), size);
        if self.shared.overflowed() {
            return Err(ScriptError::Overflow(self.shared.recorded()));
        }
        if let Some(reason) = invalid {
            return Err(ScriptError::Invalid {
                step,
                conn,
                reason,
                actual: frame.value,
            });
        }
        let answer = end && self.closed.contains(&conn);
        let microphone = self.hearing && self.shared.protocol.sounds(&frame.value).is_some();
        let ignored = !end && !microphone && self.script.ignores(&frame.value);
        Ok((!answer && !ignored).then_some(frame))
    }

    /// Queues client frames until the clock reaches `at`. Returns true early once a
    /// queued frame other than an ending matches `until`. The clock is checked after each frame, so a
    /// client that never stops sending cannot hold a due step back.
    async fn wait_until(
        &mut self,
        step: usize,
        at: Duration,
        until: Option<&Value>,
    ) -> Result<bool, ScriptError> {
        let mut due = false;
        loop {
            if let Some(pattern) = until
                && self
                    .pending
                    .iter()
                    .any(|f| f.kind != FrameKind::Close && matches(pattern, &f.value))
            {
                return Ok(true);
            }
            if due {
                return Ok(false);
            }
            let Some(inbound) = self.take(Some(at)).await else {
                return Ok(false);
            };
            if let Some(frame) = self.intake(step, inbound)? {
                if self.pending.len() >= MAX_PENDING {
                    return Err(ScriptError::Overflow(MAX_PENDING));
                }
                self.pending.push_back(frame);
            }
            due = self.shared.clock.now() >= at;
        }
    }

    /// Streams frames that continue the connection's audio stream where it ended, or
    /// from now when the clock has passed that.
    async fn audio(&mut self, step: usize, audio: &Audio) -> Result<(), ScriptError> {
        let conn = self.current.ok_or(ScriptError::NoConnection { step })?;
        let protocol = self.shared.protocol;
        let encoding = audio.encoding.unwrap_or(protocol.encoding());
        let frame_ms = audio.frame_ms.unwrap_or(protocol.frame_ms());
        let bytes = encoding
            .bytes(frame_ms)
            .ok_or(ScriptError::Audio { step })?;
        let samples = encoding.fill(bytes, audio.speech);
        let length = Duration::from_millis(u64::from(frame_ms));
        let closed = ScriptError::Closed { step, conn };
        let (origin, first) = {
            let out = self.conns.get(&conn).ok_or(closed.clone())?;
            let now = self.shared.clock.now().saturating_sub(out.origin);
            (out.origin, out.audio_end.max(now))
        };
        for index in 0..audio.frames {
            let start = first.saturating_add(length.saturating_mul(index));
            let at = if audio.paced {
                origin.saturating_add(start)
            } else {
                self.shared.clock.now()
            };
            if self.wait_until(step, at, audio.until.as_ref()).await? {
                break;
            }
            let event = {
                let out = self.conns.get_mut(&conn).ok_or(closed.clone())?;
                out.chunks = out.chunks.saturating_add(1);
                out.audio_end = start.saturating_add(length);
                let start_ms = u64::try_from(start.as_millis()).unwrap_or(u64::MAX);
                let mut event = protocol.audio_event(
                    encoding, &out.path, out.chunks, start_ms, frame_ms, &samples,
                );
                merge(&mut event, &Value::Object(out.context.clone()));
                merge(&mut event, &audio.fields);
                event
            };
            self.send(step, event).await?;
        }
        Ok(())
    }

    async fn send(&mut self, step: usize, mut event: Value) -> Result<(), ScriptError> {
        let conn = self.current.ok_or(ScriptError::NoConnection { step })?;
        let protocol = self.shared.protocol;
        let now = self.shared.clock.now();
        let Some(out) = self.conns.get_mut(&conn) else {
            return Err(ScriptError::Closed { step, conn });
        };
        let sent = match &out.tx {
            Tx::Ws(tx) => {
                if protocol.starts_stream(&event) {
                    out.origin = now;
                    out.chunks = 0;
                    out.audio_end = Duration::ZERO;
                }
                protocol.stamp(&mut event, &mut out.events);
                protocol.observe(&event, &mut out.context);
                tx.send(protocol.encode(&event)).await.is_ok()
            }
            Tx::Http(tx) => {
                // A line break in the `event:` line would start another SSE field.
                if let Some(kind) = event.get("type").and_then(Value::as_str)
                    && kind.contains(['\r', '\n'])
                {
                    return Err(ScriptError::EventName {
                        step,
                        kind: kind.to_owned(),
                    });
                }
                tx.send(HttpPart::Event(event)).await.is_ok()
            }
        };
        if sent {
            Ok(())
        } else {
            self.conns.remove(&conn);
            Err(ScriptError::Closed { step, conn })
        }
    }

    /// Closes the current connection and forgets it, so later steps on it fail.
    async fn close(&mut self, step: usize, code: u16, reason: &str) -> Result<(), ScriptError> {
        let conn = self.current.ok_or(ScriptError::NoConnection { step })?;
        let out = self
            .conns
            .remove(&conn)
            .ok_or(ScriptError::Closed { step, conn })?;
        match out.tx {
            Tx::Ws(tx) => {
                self.closed.insert(conn);
                let frame = CloseFrame {
                    code: code.into(),
                    reason: reason.into(),
                };
                let _ = tx.send(Message::Close(Some(frame))).await;
            }
            Tx::Http(tx) => {
                if code != 1000 {
                    let _ = tx.send(HttpPart::Abort).await;
                }
            }
        }
        Ok(())
    }

    fn http(&self, step: usize) -> Result<(usize, mpsc::Sender<HttpPart>), ScriptError> {
        let conn = self.current.ok_or(ScriptError::NoConnection { step })?;
        match self.conns.get(&conn).map(|out| &out.tx) {
            Some(Tx::Http(tx)) => Ok((conn, tx.clone())),
            Some(Tx::Ws(_)) => Err(ScriptError::NotHttp { step, conn }),
            None => Err(ScriptError::Closed { step, conn }),
        }
    }
}
