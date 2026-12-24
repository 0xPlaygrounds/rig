//! One call, and what the person on it heard.

use std::fmt::Debug;
use std::ops::ControlFlow;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use base64::Engine as _;
use base64::prelude::BASE64_STANDARD;
use futures::future::{Either, select};
use futures::{SinkExt, StreamExt};
use rig_core::http_client::{NoBody, Request};
use rig_core::kit::call::Playback;
use rig_core::link::socket::Sockets;
use rig_core::link::{Ordered, Protocol as Link};
use rig_core::live::{LiveEvent, LiveLane, LiveMedia, LiveSetup, Voice};
use rig_core::providers::gemini::{GeminiConfig, live::GeminiLive};
use rig_core::providers::openai::{OpenAIConfig, gpt_live::GptLive, realtime::Realtime};
use rig_core::session::{Clock, LinkSession};
use rig_http::tungstenite::TungsteniteClient;
use rig_live_fakes::Protocol;
use serde_json::{Value, json};
use tokio_tungstenite::tungstenite::Message;

/// The microphone's frame, and the fakes'.
const FRAME: Duration = Duration::from_millis(100);
/// How much sound a player holds before it starts.
const HOLDS: Duration = Duration::from_millis(100);
/// The shortest silence in the middle of speech that a person notices.
pub const AUDIBLE: Duration = Duration::from_millis(30);

/// Who holds the call.
#[derive(Clone, Copy, Debug)]
pub enum Subject {
    /// A Rig live session.
    Rig,
    /// A socket that reads and writes the same frames, and no more.
    Bare,
}

impl Subject {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Rig => "rig",
            Self::Bare => "bare",
        }
    }
}

/// What people heard.
#[derive(Default)]
pub struct Heard {
    /// How long the player ran dry before each sound.
    pub gaps: Vec<Duration>,
    /// How late each microphone frame was sent.
    pub late: Vec<Duration>,
    /// The longest gap of each call.
    pub calls: Vec<Duration>,
}

impl Heard {
    pub fn add(&mut self, call: Self) {
        self.calls
            .push(call.gaps.iter().max().copied().unwrap_or_default());
        self.gaps.extend(call.gaps);
        self.late.extend(call.late);
    }
}

/// A person who listens to a call and speaks into it.
struct Person {
    clock: Instant,
    playback: Playback,
    heard: Heard,
    /// When the next microphone frame is due.
    next: Duration,
}

impl Person {
    fn new() -> Self {
        Self {
            clock: Instant::now(),
            playback: Playback::default(),
            heard: Heard::default(),
            next: FRAME,
        }
    }

    fn hears(&mut self, length: Duration) {
        self.hears_at(self.clock.elapsed(), length);
    }

    fn hears_at(&mut self, now: Duration, length: Duration) {
        let ends = self.playback.ends();
        // The first sound waits: what a player holds covers for a late one.
        let start = if ends.is_zero() { now + HOLDS } else { now };
        if !ends.is_zero() {
            self.heard.gaps.push(now.saturating_sub(ends));
        }
        self.playback.queue(start, 1, length);
    }

    fn spoke(&mut self) {
        let now = self.clock.elapsed();
        self.heard.late.push(now.saturating_sub(self.next));
        self.next += FRAME;
    }
}

/// Holds one call with the fake at `url` for `length`.
pub async fn run(
    subject: Subject,
    provider: Protocol,
    url: String,
    length: Duration,
) -> Result<Heard> {
    let setup = LiveSetup {
        model: "gpt-live-1.1".into(),
        ..LiveSetup::default()
    };
    let openai = OpenAIConfig::new("key").with_base_url(format!("{url}/v1"));
    let gemini = GeminiConfig::new("key").with_base_url(url);
    match (subject, provider) {
        (Subject::Rig, Protocol::OpenAiRealtime) => {
            rig(Realtime::new(setup), openai.realtime_socket("m")?, length).await
        }
        (Subject::Rig, Protocol::GeminiLive) => {
            rig(GeminiLive::new(setup), gemini.live_socket()?, length).await
        }
        (Subject::Rig, _) => rig(GptLive::new(setup), openai.live_socket()?, length).await,
        (Subject::Bare, Protocol::OpenAiRealtime) => {
            let start = json!({"type": "session.update"});
            bare(openai.realtime_socket("m")?, start, "/delta", length).await
        }
        (Subject::Bare, Protocol::GeminiLive) => {
            let data = "/serverContent/modelTurn/parts/0/inlineData/data";
            bare(gemini.live_socket()?, json!({"setup": {}}), data, length).await
        }
        (Subject::Bare, _) => {
            let start = json!({"type": "session.start"});
            bare(openai.live_socket()?, start, "/delta", length).await
        }
    }
}

async fn rig<M>(machine: M, dial: Request<NoBody>, length: Duration) -> Result<Heard>
where
    M: Voice,
    M::NativeControl: Debug,
    M::Link:
        Link<Dial = Request<NoBody>, Up = String, Down = String, Lane = LiveLane, Mode = Ordered>,
{
    let frame = machine.input_format().bytes_for(FRAME);
    let sockets = Sockets::new(TungsteniteClient::new());
    let mut session = LinkSession::open(machine, &sockets, dial);
    let mut person = Person::new();
    let clock = person.clock;
    let mut ready = false;
    while person.clock.elapsed() < length {
        let turned = {
            let turn = std::pin::pin!(session.turn(&clock));
            let tick = std::pin::pin!(clock.wait_until(if ready { person.next } else { length }));
            match select(tick, turn).await {
                Either::Left(((), _)) => None,
                Either::Right((turned, _)) => Some(turned?),
            }
        };
        while let Some(event) = session.event() {
            match event.into_common() {
                LiveEvent::Ready { .. } => (ready, person.next) = (true, clock.now() + FRAME),
                LiveEvent::Audio(chunk) => {
                    person.hears(chunk.format.duration(chunk.data.len() as u64));
                }
                _ => {}
            }
        }
        match turned {
            None if ready => {
                let sent = session.media(clock.now(), LiveMedia::Audio(vec![0; frame].into()))?;
                person.spoke();
                if sent.is_break() {
                    bail!("the session took no more sound");
                }
            }
            Some(ControlFlow::Break(())) => bail!("the session ended"),
            _ => {}
        }
    }
    if person.heard.gaps.is_empty() {
        bail!("nobody spoke");
    }
    Ok(person.heard)
}

async fn bare(dial: Request<NoBody>, start: Value, data: &str, length: Duration) -> Result<Heard> {
    let url = dial.uri().to_string();
    let (socket, _) = tokio_tungstenite::connect_async(url).await?;
    let (mut sink, mut stream) = socket.split();
    sink.send(Message::text(start.to_string())).await?;
    let sound = BASE64_STANDARD.encode(vec![0; 4_800]);
    let frame = match start.pointer("/type").and_then(Value::as_str) {
        Some("session.update") => json!({"type": "input_audio_buffer.append", "audio": sound}),
        Some(_) => json!({"type": "session.input_audio.append", "audio": sound}),
        None => json!({"realtimeInput": {"audio": {"data": sound}}}),
    };
    let frame = frame.to_string();
    let mut person = Person::new();
    while person.clock.elapsed() < length {
        let tick = tokio::time::sleep_until((person.clock + person.next).into());
        tokio::select! {
            biased;
            () = tick => {
                sink.send(Message::text(frame.clone())).await?;
                person.spoke();
            }
            message = stream.next() => {
                let message = message.context("the socket ended")??;
                let event: Value = serde_json::from_slice(&message.into_data()).unwrap_or_default();
                if let Some(sound) = event.pointer(data).and_then(Value::as_str) {
                    let bytes = BASE64_STANDARD.decode(sound)?;
                    person.hears(Duration::from_micros(bytes.len() as u64 * 1_000 / 48));
                }
            }
        }
    }
    if person.heard.gaps.is_empty() {
        bail!("nobody spoke");
    }
    Ok(person.heard)
}

#[cfg(test)]
mod tests;
