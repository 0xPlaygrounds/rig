//! Scripted fake live-voice servers for offline tests. A [`Fake`] listens on a local
//! port and speaks a provider's real wire ([`Protocol`]): OpenAI Realtime, OpenAI GPT
//! Live, Gemini Live, a Twilio-style phone media stream, or plain HTTP with
//! server-sent events. It is a socket-level peer and knows no rig types.
//!
//! A [`Script`] is data: expect a client frame, send server events, respond to an HTTP
//! request, stream audio, wait, close, or dial out. One engine plays every script; a
//! protocol only frames, stamps and shapes the events. Time is a [`Clock`] the test
//! moves, so audio is paced and timestamped without wall-clock sleeps. Every client
//! frame (socket openings, HTTP requests, messages and closes) is recorded as a
//! [`Frame`], and a frame that does not match the next expected one fails the script
//! with a [`ScriptError`].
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
//!     .audio(Audio::speech(20).fields(json!({"item_id": "item_a"}))
//!         .until(json!({"type": "conversation.item.truncate"})))
//!     .expect(json!({"type": "conversation.item.truncate", "item_id": "item_a"}));
//! let clock = Clock::new();
//! let fake = Fake::start(Protocol::OpenAiRealtime, script, &clock).await?;
//! // Point the client at `fake.ws_url()`, then move `clock` on as the test goes.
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
pub use engine::{Frame, ScriptError};
pub use protocol::Protocol;
pub use script::{Audio, Encoding, Script, Step, matches};

use engine::{Engine, Outcome, Shared};

/// A running fake on `127.0.0.1`. Dropping it stops the script and closes its sockets.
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

    /// The bound address.
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// `http://127.0.0.1:<port>`, a base URL for HTTP clients.
    pub fn http_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// `ws://127.0.0.1:<port>`, a base URL for WebSocket clients.
    pub fn ws_url(&self) -> String {
        format!("ws://{}", self.addr)
    }

    /// Every client frame recorded so far, in arrival order.
    pub fn frames(&self) -> Vec<Frame> {
        self.shared.frames()
    }

    /// Waits until the script has played every step, then returns the frames recorded
    /// so far. The fake keeps serving and recording afterwards.
    ///
    /// # Errors
    /// The first step that failed, or [`ScriptError::Overflow`] when frames were lost.
    pub async fn finish(&self) -> Result<Vec<Frame>, ScriptError> {
        let mut done = self.done.clone();
        let outcome = match done.wait_for(Option::is_some).await {
            Ok(outcome) => outcome.clone(),
            // The engine owns the sender and runs until the fake drops.
            Err(_) => None,
        };
        outcome.unwrap_or(Ok(()))?;
        if self.shared.overflowed() {
            return Err(ScriptError::Overflow(self.frames().len()));
        }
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
