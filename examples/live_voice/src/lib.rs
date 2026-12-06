//! One spoken question to a live voice model and its spoken answer, from a
//! file to a file, on any provider's machine.
//!
//! [`converse`] plays a clip into the session as a microphone would, a
//! frame every 100 ms with silence after it, prints what the provider heard
//! and said, answers a weather tool call, and writes the replies' audio. It
//! ends the session three seconds after a spoken reply ended with no other
//! begun.

pub mod audio;
pub mod call;
pub mod wav;

use std::collections::VecDeque;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow, bail};
use futures::future::{Either, select};
use rig::completion::ToolDefinition;
use rig::http_client::{NoBody, Request};
use rig::link::socket::Sockets;
use rig::link::{Ordered, Protocol};
use rig::live::{LiveEvent, LiveLane, LiveRequest, LiveSetup, ReplyStatus, Voice};
use rig::rig_tungstenite::TungsteniteClient;
use rig::session::{Clock, Session};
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
    })
}

/// How long after a spoken reply the examples wait for another before they end the session.
pub(crate) const LINGER: Duration = Duration::from_secs(3);

/// Ask `request` of a session that goes on.
fn ask<M: Voice>(session: &mut Session<M>, now: Duration, request: LiveRequest) -> Result<()> {
    match session.command(now, request)? {
        ControlFlow::Continue(()) => Ok(()),
        ControlFlow::Break(()) => bail!("the session is over"),
    }
}

/// Speak `clip` to `machine` over a WebSocket opened with `dial`, and write
/// the audio of its replies to `out`.
pub async fn converse<M>(machine: M, dial: Request<NoBody>, clip: &Path, out: &Path) -> Result<()>
where
    M: Voice,
    M::Link: Protocol<
            Dial = Request<NoBody>,
            Up = String,
            Down = String,
            Lane = LiveLane,
            Mode = Ordered,
        >,
{
    let speech = wav::Wav::read(clip)?.at_rate(M::INPUT.rate);
    let speech: Vec<u8> = speech.into_iter().flat_map(i16::to_le_bytes).collect();
    let frame = (M::INPUT.rate as usize / 10) * 2;
    let mut microphone: VecDeque<Vec<u8>> = speech.chunks(frame).map(<[u8]>::to_vec).collect();
    println!(
        "speaking {} ({:.1} s)",
        clip.display(),
        speech.len() as f64 / f64::from(M::INPUT.rate * 2)
    );

    let clock = Instant::now();
    let mut session = Session::open(machine, &Sockets::new(TungsteniteClient::new()), dial);
    let (mut next_frame, mut answer) = (None::<Duration>, Vec::new());
    // Whether the reply in progress has sounded, and when a spoken reply last ended with none after it.
    let (mut spoke, mut quiet_since) = (false, None::<Duration>);
    let deadline = Duration::from_secs(90);
    loop {
        // Turn the session until the microphone's next frame is due, or the
        // deadline is: a turn that never ends is bounded too.
        let turned = {
            let turn = pin!(session.turn(&clock));
            let tick = pin!(clock.wait_until(next_frame.unwrap_or(deadline)));
            // The frame that is due goes first: a turn that is ready too must not hold it back.
            match select(tick, turn).await {
                Either::Left(((), _)) => None,
                Either::Right((turned, _)) => Some(turned?),
            }
        };
        if clock.now() >= deadline {
            bail!("the session did not end within 90 seconds");
        }
        let over = turned.is_some_and(|turned| turned.is_break());
        match turned {
            Some(_) => {}
            None => {
                let audio = microphone.pop_front().unwrap_or_else(|| vec![0; frame]);
                let now = clock.now();
                // Nothing more was said for a while after a spoken reply: end the session.
                if quiet_since.is_some_and(|since| now >= since + LINGER) {
                    (next_frame, quiet_since) = (None, None);
                    ask(&mut session, now, LiveRequest::Close)?;
                } else {
                    ask(&mut session, now, LiveRequest::Audio(audio.into()))?;
                    next_frame = next_frame.map(|at| at + Duration::from_millis(100));
                }
            }
        }
        while let Some(event) = session.event() {
            let now = clock.now();
            match event {
                LiveEvent::Ready { session, model } => {
                    println!("ready: {model} {}", session.unwrap_or_default());
                    next_frame = Some(now);
                }
                LiveEvent::Heard(text) => println!("heard: {text}"),
                LiveEvent::Said { reply, text } => println!("reply {reply}: {text}"),
                LiveEvent::ReplyStarted { .. } => (spoke, quiet_since) = (false, None),
                LiveEvent::Audio(chunk) => {
                    spoke = true;
                    answer.extend_from_slice(&chunk.data);
                }
                LiveEvent::ToolCall {
                    call,
                    name,
                    arguments,
                    ..
                } => {
                    println!("tool call {call}: {name} {arguments}");
                    let output = json!({"celsius": 18, "sky": "clear"}).to_string();
                    ask(&mut session, now, LiveRequest::ToolResult { call, output })?;
                    quiet_since = None;
                }
                LiveEvent::ReplyEnded { reply, status } => {
                    println!("reply {reply} ended: {status:?}");
                    quiet_since = (spoke && status == ReplyStatus::Completed).then_some(now);
                }
                LiveEvent::Error(error) => return Err(anyhow!(error)),
                LiveEvent::Ended(reason) => println!("the provider ended the session: {reason}"),
                _ => {}
            }
        }
        // What the last turn told was read before the session is left.
        if over {
            break;
        }
    }
    wav::Wav::write(out, M::OUTPUT.rate, &answer)?;
    let seconds = answer.len() as f64 / f64::from(M::OUTPUT.rate * 2);
    println!(
        "wrote {} ({} bytes, {seconds:.1} s)",
        out.display(),
        answer.len()
    );
    Ok(())
}
