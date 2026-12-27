//! One spoken question to a live voice model and its spoken answer, from a
//! file to a file, on any provider's machine.
//!
//! [`converse`] plays a clip into a session on a WebSocket as a microphone
//! would, a frame every 100 ms with silence after it, prints what the
//! provider heard and said, answers a weather tool call, and writes the
//! replies' audio. It ends the session three seconds after a spoken reply
//! ended with no other begun. [`call::call`] does the same over a peer
//! connection, a frame every 20 ms on its track. Built with the `devices` feature, either takes the name
//! `device` for a file: the default microphone, or the default speaker.

pub mod audio;
pub mod call;
pub mod wav;

use std::error::Error;
use std::future::ready;
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow, bail};
use futures::FutureExt;
use futures::future::{BoxFuture, Either, select};
use rig::calls::{Consent, Desk, End, Host, Kind, Permit, Step};
use rig::completion::ToolDefinition;
use rig::http_client::{NoBody, Request};
use rig::link::socket::Sockets;
use rig::live::{
    LiveControl, LiveEvent, LiveMachine, LiveMedia, LiveSetup, LiveSocket, ReplyStatus,
};
use rig::session::{Clock, LinkSession};
use rig::tungstenite::TungsteniteClient;
use serde_json::json;

/// The clip the examples speak when none is named: "What is the weather in Paris right now".
pub fn default_clip() -> PathBuf {
    let fixtures = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../crates/rig-cassette/fixtures/clips"
    );
    Path::new(fixtures).join("paris_weather.wav")
}

/// The clip and the output file: the first two arguments, or the defaults.
pub fn files(name: &str) -> (PathBuf, PathBuf) {
    let mut arguments = std::env::args().skip(1).map(PathBuf::from);
    let clip = arguments.next().unwrap_or_else(default_clip);
    (
        clip,
        arguments
            .next()
            .unwrap_or_else(|| format!("{name}_reply.wav").into()),
    )
}

/// A setup for `model` with one tool, the weather in a city.
pub fn setup(model: &str) -> Result<LiveSetup> {
    let city =
        json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]});
    let weather = ToolDefinition::new(
        "get_weather".try_into()?,
        "The weather in a city right now.",
        city,
    );
    Ok(LiveSetup {
        model: model.to_owned(),
        instructions:
            "Answer in one short sentence. For a question about the weather, call get_weather, \
            and say what it answers."
                .to_owned(),
        voice: None,
        tools: vec![weather],
        extra: None,
        ..LiveSetup::default()
    })
}

/// How long after a spoken reply the examples wait for another before they end the session.
pub(crate) const LINGER: Duration = Duration::from_secs(3);

/// How a transcript line is marked: a whole transcript, not a piece.
pub(crate) fn mark(done: bool) -> &'static str {
    if done { " (whole)" } else { "" }
}

/// The weather desk: one tool that only looks, a record that is not kept, and nobody to ask.
struct Weather(Vec<ToolDefinition>);

impl Desk for Weather {
    fn tools(&self) -> Vec<(ToolDefinition, Kind)> {
        let tools = self.0.iter().cloned();
        tools.map(|tool| (tool, Kind::reads())).collect()
    }

    fn run(&mut self, permit: Permit) -> BoxFuture<'static, End> {
        println!("tool call: {} {}", permit.tool(), permit.args());
        let sky = json!({"celsius": 18, "sky": "clear"}).to_string();
        ready(End::Done(sky)).boxed()
    }

    fn ask(&mut self, _call: &Step) -> BoxFuture<'static, Consent> {
        ready(Consent::Unanswered).boxed()
    }

    fn save(&mut self, _steps: Vec<Step>) -> Result<(), Box<dyn Error + Send + Sync>> {
        Ok(())
    }

    fn unconfirmed(&mut self, call: &Step) {
        println!("nothing shows that the model heard of `{}`", call.tool());
    }
}

/// Speak `clip` to `machine` over a WebSocket opened with `dial`, and write
/// the audio of its replies to `out`.
pub async fn converse<M>(machine: M, dial: Request<NoBody>, clip: &Path, out: &Path) -> Result<()>
where
    M: LiveMachine<Link = LiveSocket>,
{
    let (input_format, output_format) = (machine.input_format(), machine.output_format());
    let (input_rate, output_rate) = (input_format.rate(), output_format.rate());
    let mut microphone = audio::Source::open(clip, input_rate, input_rate as usize / 10)?;
    let mut speaker = audio::Sink::open(out, output_rate)?;

    let clock = Instant::now();
    let session =
        LinkSession::open_validated(machine, &Sockets::new(TungsteniteClient::new()), dial)?;
    let desk = Weather(setup("")?.tools);
    let mut host = Host::open(desk, [], clock.now(), |_first| session);
    let mut next_frame = None::<Duration>;
    // Whether the reply in progress has sounded, and when a spoken reply last ended with none after it.
    let (mut spoke, mut quiet_since) = (false, None::<Duration>);
    let deadline = Duration::from_secs(90);
    loop {
        // Until the microphone's next frame is due, or the deadline is: a session that says
        // nothing is bounded too.
        let event = {
            let event = pin!(host.event(&clock));
            let tick = clock.wait_until(next_frame.unwrap_or(deadline));
            // The frame that is due goes first: an event that is ready too must not hold it back.
            match select(tick, event).await {
                Either::Left(((), _)) => None,
                Either::Right((event, _)) => Some(event?),
            }
        };
        let now = clock.now();
        if now >= deadline {
            bail!("the session did not end within 90 seconds");
        }
        let Some(event) = event else {
            let audio = microphone.next()?.into_iter().flat_map(i16::to_le_bytes);
            let audio: Vec<u8> = audio.collect();
            // Nothing more was said for a while after a spoken reply: end the session.
            if quiet_since.is_some_and(|since| now >= since + LINGER) {
                (next_frame, quiet_since) = (None, None);
                host.control(now, LiveControl::Close)?;
            } else {
                host.media(now, LiveMedia::Audio(audio.into()))?;
                next_frame = next_frame.map(|at| at + Duration::from_millis(100));
            }
            continue;
        };
        // The connection is over.
        let Some(event) = event else { break };
        match event {
            LiveEvent::Ready {
                session,
                model,
                input,
                output,
            } => {
                // The microphone and speaker run at the formats asked for: where the
                // provider reports others, stop before sending or playing any audio.
                if input.is_some_and(|format| format != input_format)
                    || output.is_some_and(|format| format != output_format)
                {
                    bail!("the provider set up {input:?} in and {output:?} out");
                }
                println!("ready: {model} {}", session.unwrap_or_default());
                next_frame = Some(now);
            }
            // A piece adds to what was heard; a whole transcript restates it.
            LiveEvent::Heard { text, done, .. } => println!("heard{}: {text}", mark(done)),
            // The person speaks over a reply: what the speaker holds of it is not played.
            LiveEvent::PersonStarted { .. } => speaker.hush()?,
            LiveEvent::Said {
                reply, text, done, ..
            } => println!("reply {reply}{}: {text}", mark(done)),
            LiveEvent::ReplyStarted { .. } => (spoke, quiet_since) = (false, None),
            LiveEvent::Audio(chunk) => {
                spoke = true;
                speaker.play(&chunk.data)?;
            }
            LiveEvent::ToolCall { .. } => quiet_since = None,
            LiveEvent::ReplyEnded { reply, status, .. } => {
                println!("reply {reply} ended: {status:?}");
                quiet_since = (spoke && status == ReplyStatus::Completed).then_some(now);
            }
            LiveEvent::Error(error) => return Err(anyhow!(error)),
            LiveEvent::Ended(reason) => println!("the provider ended the session: {reason}"),
            _ => {}
        }
    }
    speaker.finish()
}
