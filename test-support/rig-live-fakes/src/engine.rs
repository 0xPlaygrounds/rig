//! The one engine every protocol runs a script on.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::Value;
use tokio::sync::{mpsc, watch};
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::protocol::CloseFrame;

use crate::clock::Clock;
use crate::net;
use crate::protocol::Protocol;
use crate::script::{Audio, Script, Step, matches, merge};

/// Client frames a fake records before it stops recording and fails the script.
const MAX_FRAMES: usize = 1 << 16;
/// Client frames that may wait for an `Expect` step while the script sends or waits.
const MAX_PENDING: usize = 4096;

/// One thing a client did, as JSON, with the connection and the virtual time.
///
/// A WebSocket opening is `{"method", "path", "query", "headers", "upgrade": "websocket"}`,
/// an HTTP request is the same with `"body"` (JSON when it parses, else a string) instead
/// of `"upgrade"`, a message is its JSON, and a socket ending is `{"close": {"code",
/// "reason"}}`, or `{"close": null}` when it ended without a close frame. Header names
/// are lowercase; query values are not percent-decoded.
#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    /// The connection, numbered from 0 in the order the fake saw them.
    pub conn: usize,
    /// The virtual time the frame arrived.
    pub at: Duration,
    pub value: Value,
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
    #[error("step {step}: no client frame has been matched yet, so there is no connection")]
    NoConnection { step: usize },
    #[error("step {step}: connection {conn} is closed")]
    Closed { step: usize, conn: usize },
    #[error("step {step}: connection {conn} is not an HTTP request")]
    NotHttp { step: usize, conn: usize },
    #[error("step {step}: dialing {url} failed: {reason}")]
    Dial {
        step: usize,
        url: String,
        reason: String,
    },
    #[error("more than {0} client frames are recorded or waiting")]
    Overflow(usize),
}

pub(crate) type Outcome = Option<Result<(), ScriptError>>;

/// What connections hand the engine.
pub(crate) enum Inbound {
    /// A connection the engine can send on, always before that connection's frames.
    Open(usize, Out),
    Frame(Frame),
}

/// The sending half of a connection.
pub(crate) enum Out {
    Ws(mpsc::Sender<Message>, u64),
    Http(mpsc::Sender<HttpPart>),
}

/// One part of an HTTP response.
pub(crate) enum HttpPart {
    Respond(u16, Value),
    Event(Value),
    Abort,
}

/// What the engine and the connections share.
pub(crate) struct Shared {
    pub(crate) clock: Clock,
    pub(crate) protocol: Protocol,
    frames: Mutex<Vec<Frame>>,
    overflowed: AtomicBool,
    inbound: mpsc::Sender<Inbound>,
    conns: AtomicUsize,
}

impl Shared {
    pub(crate) fn new(clock: Clock, protocol: Protocol, inbound: mpsc::Sender<Inbound>) -> Self {
        Self {
            clock,
            protocol,
            frames: Mutex::default(),
            overflowed: AtomicBool::new(false),
            inbound,
            conns: AtomicUsize::new(0),
        }
    }

    pub(crate) fn conn(&self) -> usize {
        self.conns.fetch_add(1, Ordering::Relaxed)
    }

    pub(crate) async fn open(&self, conn: usize, out: Out) {
        // The engine outlives every connection, so a failed send only happens on drop.
        let _ = self.inbound.send(Inbound::Open(conn, out)).await;
    }

    /// Records a client frame and hands it to the engine.
    pub(crate) async fn push(&self, conn: usize, value: Value) {
        let frame = Frame {
            conn,
            at: self.clock.now(),
            value,
        };
        {
            let mut frames = self.frames.lock().unwrap_or_else(|e| e.into_inner());
            if frames.len() < MAX_FRAMES {
                frames.push(frame.clone());
            } else {
                self.overflowed.store(true, Ordering::Relaxed);
            }
        }
        let _ = self.inbound.send(Inbound::Frame(frame)).await;
    }

    pub(crate) fn frames(&self) -> Vec<Frame> {
        self.frames
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub(crate) fn overflowed(&self) -> bool {
        self.overflowed.load(Ordering::Relaxed)
    }
}

pub(crate) struct Engine {
    shared: Arc<Shared>,
    script: Script,
    inbound: mpsc::Receiver<Inbound>,
    conns: HashMap<usize, Out>,
    pending: VecDeque<Frame>,
    current: Option<usize>,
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
        }
    }

    /// Plays the script, publishes the outcome, then keeps taking frames so clients
    /// are never blocked and sockets opened later stay open.
    pub(crate) async fn run(mut self, done: watch::Sender<Outcome>) {
        let steps = std::mem::take(&mut self.script.steps);
        let mut outcome = Ok(());
        for (index, step) in steps.iter().enumerate() {
            outcome = self.step(index, step).await;
            if outcome.is_err() {
                break;
            }
        }
        done.send_replace(Some(outcome));
        // HTTP bodies end with the script; sockets stay open until the fake drops.
        self.conns.retain(|_, out| matches!(out, Out::Ws(..)));
        while let Some(inbound) = self.inbound.recv().await {
            if let Inbound::Open(conn, out @ Out::Ws(..)) = inbound {
                self.conns.insert(conn, out);
            }
        }
    }

    async fn step(&mut self, step: usize, action: &Step) -> Result<(), ScriptError> {
        match action {
            Step::Expect(pattern) => {
                // The client reads an HTTP body to its end before it sends again.
                if let Some(conn) = self.current
                    && matches!(self.conns.get(&conn), Some(Out::Http(_)))
                {
                    self.conns.remove(&conn);
                }
                let frame = self.next().await;
                if !matches(pattern, &frame.value) {
                    return Err(ScriptError::Unexpected {
                        step,
                        expected: pattern.clone(),
                        actual: frame.value,
                    });
                }
                self.current = Some(frame.conn);
                Ok(())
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
                let at = self.shared.clock.now() + *duration;
                self.wait_until(at, None).await.map(|_| ())
            }
            Step::Close { code, reason } => self.close(step, *code, reason).await,
            Step::Dial(url) => {
                let (ws, _) = tokio_tungstenite::connect_async(url.as_str())
                    .await
                    .map_err(|e| ScriptError::Dial {
                        step,
                        url: url.clone(),
                        reason: e.to_string(),
                    })?;
                let conn = self.shared.conn();
                let (tx, rx) = mpsc::channel(256);
                self.conns.insert(conn, Out::Ws(tx, 0));
                tokio::spawn(net::run_socket(ws, conn, self.shared.clone(), rx));
                self.current = Some(conn);
                Ok(())
            }
        }
    }

    /// The next client frame that no ignore pattern matches.
    async fn next(&mut self) -> Frame {
        if let Some(frame) = self.pending.pop_front() {
            return frame;
        }
        loop {
            // `Shared` keeps a sender alive as long as the engine runs.
            let Some(inbound) = self.inbound.recv().await else {
                return std::future::pending().await;
            };
            if let Some(frame) = self.intake(inbound) {
                return frame;
            }
        }
    }

    fn intake(&mut self, inbound: Inbound) -> Option<Frame> {
        match inbound {
            Inbound::Open(conn, out) => {
                self.conns.insert(conn, out);
                None
            }
            Inbound::Frame(frame) => (!self.script.ignores(&frame.value)).then_some(frame),
        }
    }

    /// Queues client frames until the clock reaches `at`. Returns true early once a
    /// queued frame matches `until`.
    async fn wait_until(
        &mut self,
        at: Duration,
        until: Option<&Value>,
    ) -> Result<bool, ScriptError> {
        let clock = self.shared.clock.clone();
        loop {
            if let Some(pattern) = until
                && self.pending.iter().any(|f| matches(pattern, &f.value))
            {
                return Ok(true);
            }
            tokio::select! {
                biased;
                inbound = self.inbound.recv() => {
                    let Some(inbound) = inbound else {
                        return std::future::pending().await;
                    };
                    if let Some(frame) = self.intake(inbound) {
                        if self.pending.len() >= MAX_PENDING {
                            return Err(ScriptError::Overflow(MAX_PENDING));
                        }
                        self.pending.push_back(frame);
                    }
                }
                () = clock.reach(at) => return Ok(false),
            }
        }
    }

    async fn audio(&mut self, step: usize, audio: &Audio) -> Result<(), ScriptError> {
        let protocol = self.shared.protocol;
        let encoding = audio.encoding.unwrap_or(protocol.encoding());
        let frame_ms = audio.frame_ms.unwrap_or(protocol.frame_ms());
        let samples = encoding.fill(encoding.bytes(frame_ms), audio.speech);
        let start = self.shared.clock.now();
        for index in 0..audio.frames {
            let offset = Duration::from_millis(u64::from(index) * u64::from(frame_ms));
            let at = if audio.paced { start + offset } else { start };
            if self.wait_until(at, audio.until.as_ref()).await? {
                break;
            }
            let start_ms = u64::try_from((start + offset).as_millis()).unwrap_or(u64::MAX);
            let mut event = protocol.audio_event(encoding, index, start_ms, frame_ms, &samples);
            merge(&mut event, &audio.fields);
            self.send(step, event).await?;
        }
        Ok(())
    }

    async fn send(&mut self, step: usize, mut event: Value) -> Result<(), ScriptError> {
        let conn = self.current.ok_or(ScriptError::NoConnection { step })?;
        let protocol = self.shared.protocol;
        let sent = match self.conns.get_mut(&conn) {
            Some(Out::Ws(tx, count)) => {
                *count += 1;
                protocol.stamp(&mut event, *count);
                tx.send(protocol.encode(&event)).await.is_ok()
            }
            Some(Out::Http(tx)) => tx.send(HttpPart::Event(event)).await.is_ok(),
            None => false,
        };
        sent.then_some(()).ok_or(ScriptError::Closed { step, conn })
    }

    async fn close(&mut self, step: usize, code: u16, reason: &str) -> Result<(), ScriptError> {
        let conn = self.current.ok_or(ScriptError::NoConnection { step })?;
        match self.conns.get(&conn) {
            Some(Out::Ws(tx, _)) => {
                let frame = CloseFrame {
                    code: code.into(),
                    reason: reason.into(),
                };
                let _ = tx.send(Message::Close(Some(frame))).await;
            }
            Some(Out::Http(tx)) => {
                if code != 1000 {
                    let _ = tx.send(HttpPart::Abort).await;
                }
                self.conns.remove(&conn);
            }
            None => return Err(ScriptError::Closed { step, conn }),
        }
        Ok(())
    }

    fn http(&self, step: usize) -> Result<(usize, mpsc::Sender<HttpPart>), ScriptError> {
        let conn = self.current.ok_or(ScriptError::NoConnection { step })?;
        match self.conns.get(&conn) {
            Some(Out::Http(tx)) => Ok((conn, tx.clone())),
            Some(Out::Ws(..)) => Err(ScriptError::NotHttp { step, conn }),
            None => Err(ScriptError::Closed { step, conn }),
        }
    }
}
