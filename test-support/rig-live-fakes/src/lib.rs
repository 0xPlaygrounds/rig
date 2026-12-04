//! Scripted fake live-voice servers for offline tests. A [`Fake`] listens on a local
//! port and speaks a live-voice wire ([`Protocol`]): OpenAI Realtime, Gemini Live, a
//! Twilio-style phone media stream or plain HTTP with server-sent events, as their
//! public documentation describes them, or OpenAI GPT Live, as observed in sessions
//! since it has no public specification. It is a socket-level peer and knows no rig
//! types.
//!
//! A [`Script`] is data: expect a client frame, send server events, respond to an HTTP
//! request, stream audio, wait, close, or dial out. One engine plays every script; a
//! protocol only frames, stamps and shapes the events. Time is a [`Clock`] the test
//! moves, so audio is paced and timestamped without wall-clock sleeps. Every client
//! frame (socket openings, HTTP requests, messages and closes) the script takes in is
//! recorded as a [`Frame`], and a frame that does not match the next expected one
//! fails the script with a [`ScriptError`]. [`Fake::settled`] tells a test when the
//! fake has taken in what the client sent and is waiting, so it knows what a clock
//! move releases.
//!
//! The documented shapes follow RFC 6455 and RFC 9112 for the handshake and HTTP
//! framing, the WHATWG HTML standard for server-sent events, the OpenAI API reference
//! for Realtime and Responses events, Google's Live API reference for Gemini Live, and
//! Twilio's Media Streams reference for the phone stream. The GPT Live shapes (the
//! `/v1/live/sessions` endpoints, the session create body and the `session.*` events)
//! have no public reference: they are shapes observed in sessions, unverified against
//! a specification, and may lag the service.
//!
//! ```no_run
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! use rig_live_fakes::{Audio, Clock, Fake, Protocol, Script};
//! use serde_json::json;
//!
//! let script = Script::new()
//!     .ignore(json!({"type": "input_audio_buffer.append"}))
//!     .expect(json!({"path": "/v1/realtime", "query": {"model": "gpt-realtime-2"}}))
//!     .send([json!({"type": "session.created", "session": {}})])
//!     .expect(json!({"type": "response.create"}))
//!     .audio(Audio::speech(20).until(json!({"type": "conversation.item.truncate"})))
//!     .expect(json!({"type": "conversation.item.truncate", "item_id": "item_0"}));
//! let clock = Clock::new();
//! let fake = Fake::start(Protocol::OpenAiRealtime, script, &clock).await?;
//! // Point the client at `fake.ws_url()`. Once the fake has taken in the opening and
//! // `response.create`, the first audio frame is out and the next waits for the clock:
//! fake.settled(2).await?;
//! clock.advance(std::time::Duration::from_millis(100));
//! let frames = fake.finish().await?;
//! # Ok(()) }
//! ```

mod clock;
mod engine;
mod net;
mod protocol;
mod script;

use std::io;
use std::net::{Ipv4Addr, SocketAddr};
use std::sync::Arc;

use tokio::net::TcpListener;
use tokio::sync::{mpsc, watch};
use tokio::task::AbortHandle;

pub use clock::Clock;
pub use engine::{Frame, FrameKind, ScriptError};
pub use protocol::Protocol;
pub use script::{Audio, Encoding, Script};

use engine::{Engine, Outcome, Shared};

/// A running fake on `127.0.0.1`. Dropping it stops the script and its connections.
pub struct Fake {
    addr: SocketAddr,
    shared: Arc<Shared>,
    done: watch::Receiver<Outcome>,
    tasks: [AbortHandle; 2],
}

impl Fake {
    /// Binds a free local port and starts playing `script` on `clock`.
    ///
    /// # Errors
    /// When the port cannot be bound.
    pub async fn start(protocol: Protocol, script: Script, clock: &Clock) -> io::Result<Self> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await?;
        let addr = listener.local_addr()?;
        let (inbound, frames) = mpsc::channel(256);
        let shared = Arc::new(Shared::new(clock.clone(), protocol, inbound));
        let (outcome, done) = watch::channel(None);
        let engine = tokio::spawn(Engine::new(shared.clone(), script, frames).run(outcome));
        let accept = tokio::spawn(net::accept(listener, shared.clone()));
        Ok(Self {
            addr,
            shared,
            done,
            tasks: [engine.abort_handle(), accept.abort_handle()],
        })
    }

    /// `http://127.0.0.1:<port>`, a base URL for HTTP clients.
    pub fn http_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// `ws://127.0.0.1:<port>`, a base URL for WebSocket clients.
    pub fn ws_url(&self) -> String {
        format!("ws://{}", self.addr)
    }

    /// Every client frame recorded so far, in the order the script took them in.
    /// Recording stops when the script ends.
    pub fn frames(&self) -> Vec<Frame> {
        self.shared.frames()
    }

    /// Resolves once the fake has taken in at least `frames` client frames (counting
    /// openings, requests, messages and endings, ignored or not), nothing a connection
    /// handed it is left, and the script waits for a client frame or for a virtual time
    /// the clock has not reached. A [`Clock::advance`] after it acts on a known step.
    /// It also resolves once the script has ended, since no frame it waits for may
    /// come then.
    ///
    /// # Errors
    /// What [`Fake::finish`] returns for a script that has failed, without waiting
    /// for the frames.
    pub async fn settled(&self, frames: usize) -> Result<(), ScriptError> {
        let mut done = self.done.clone();
        tokio::select! {
            () = self.shared.settled(frames) => {}
            // The engine only drops the sender when it panics.
            ended = done.wait_for(Option::is_some) => if ended.is_err() {
                return Err(ScriptError::Stopped);
            },
        }
        match self.done.borrow().clone() {
            Some(Err(error)) => Err(error),
            _ => Ok(()),
        }
    }

    /// Waits until the script has played every step, then returns the frames it
    /// recorded. The outcome and the frames are fixed when the script ends, so every
    /// call returns the same. The fake keeps serving afterwards but records nothing. A
    /// frame queued when the last step ends must have been matched; one that arrives
    /// later fails nothing. So a client must not answer the last step, or the script
    /// expects that answer, its close included.
    ///
    /// # Errors
    /// The first step that failed, [`ScriptError::Invalid`] when a client broke the
    /// protocol, [`ScriptError::Unmatched`] when a client frame was left unmatched,
    /// [`ScriptError::Overflow`] when frames were lost, or [`ScriptError::Stopped`]
    /// when the engine died.
    pub async fn finish(&self) -> Result<Vec<Frame>, ScriptError> {
        let mut done = self.done.clone();
        let outcome = match done.wait_for(Option::is_some).await {
            Ok(outcome) => outcome.clone(),
            // The engine only drops the sender when it panics.
            Err(_) => None,
        };
        outcome.unwrap_or(Err(ScriptError::Stopped))?;
        Ok(self.frames())
    }
}

impl Drop for Fake {
    fn drop(&mut self) {
        for task in &self.tasks {
            task.abort();
        }
    }
}
