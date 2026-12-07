//! One spoken question to a live voice model over a peer connection: the
//! events on its data channel, the question on the track this side sends
//! on, the answer on the track it reads.
//!
//! [`call`] runs three sessions on the one connection, and a fourth when a
//! socket is attached to the call. Each frame read from the track is
//! decoded and handed to the machine of the data channel, which places it
//! in a reply.

use std::future::{Future, poll_fn};
use std::ops::ControlFlow;
use std::path::Path;
use std::task::Poll;
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow, bail};
use rig::ProviderError;
use rig::link::Protocol;
use rig::live::{Answer, LiveChannel, LiveEvent, LiveLane, LiveRequest, ReplyStatus};
use rig::rig_webrtc::g711::Law;
use rig::rig_webrtc::{Audio, Hush, Microphone, Speaker, Udp, WebRtc};
use rig::session::{Clock, Machine, Session};
use serde_json::json;

use crate::audio::{Sink, Source};

/// A track frame of G.711: 20 ms at 8 kHz.
const FRAME: usize = 160;

/// What one wait gave: events, each with whether the attached socket told
/// it, frames read from the track, and whether the call is over.
type Woke = (Vec<(bool, LiveEvent)>, Vec<Audio>, bool);

/// A machine that speaks the live vocabulary on some wire.
pub trait Live: Machine<Command = LiveRequest, Event = LiveEvent> {}

impl<M: Machine<Command = LiveRequest, Event = LiveEvent>> Live for M {}

/// What a session told, and whether it is over.
fn told<M: Live>(
    session: &mut Session<M>,
    turned: rig::session::Turn,
) -> Result<(Vec<LiveEvent>, bool)> {
    let over = turned?.is_break();
    Ok((std::iter::from_fn(|| session.event()).collect(), over))
}

/// Ask `request` of a session that goes on.
fn ask<M: Live>(session: &mut Session<M>, now: Duration, request: LiveRequest) -> Result<()> {
    match session.command(now, request)? {
        ControlFlow::Continue(()) => Ok(()),
        ControlFlow::Break(()) => bail!("the session is over"),
    }
}

/// Speak `clip` on a call and write the audio of its replies to `out`.
/// Returns the call's machine once the call is over.
///
/// `exchange` posts the offer and returns the answer; `label` is the data
/// channel's. `attach` is given the answer's id once the call is ready, and
/// may return a session on a socket attached to it: that session then
/// answers the tool call, and the call's own does not. The person speaks
/// once that session is ready, and it is closed before the call is.
pub async fn call<M, S>(
    machine: M,
    label: &str,
    exchange: impl AsyncFnOnce(String) -> Result<Answer, ProviderError>,
    attach: impl FnOnce(Option<&str>) -> Result<Option<Session<S>>>,
    (clip, out): (&Path, &Path),
) -> Result<M>
where
    M: Live<Link = LiveChannel>,
    S: Live,
    S::Link: Protocol<Lane = LiveLane>,
{
    let clock = Instant::now();
    let edge = WebRtc::new(Udp::bind()?, clock).label(label);
    let mut id = None;
    let connection = edge
        .dial(async |offer| {
            let answer = exchange(offer).await?;
            id.clone_from(&answer.id);
            Ok(answer)
        })
        .await?;
    let mut agreed = connection.codecs.iter().copied();
    let agreed = agreed.find_map(|codec| Some((codec, Law::of(codec)?)));
    let (codec, law) = agreed.ok_or_else(|| anyhow!("the answer agreed on no G.711 codec"))?;
    println!("connected: {} {codec:?}", id.as_deref().unwrap_or("no id"));

    let mut microphone = Source::open(clip, 8_000, FRAME)?;
    let mut sink = Sink::open(out, 8_000)?;
    let mut control = Session::new(machine, connection.channel.opening::<LiveLane>());
    let mut mic = Session::new(Microphone, connection.publish.opening());
    let mut speaker = Session::new(Speaker::default(), connection.subscribe.opening());
    let (mut attach, mut sideband) = (Some(attach), None::<Session<S>>);

    let (mut next_frame, mut sent) = (None::<Duration>, 0_u64);
    // Whether the reply in progress has sounded, and when a spoken reply last ended with none after it.
    let (mut spoke, mut quiet_since, mut closing) = (false, None::<Duration>, false);
    let mut closed = false;
    let deadline = Duration::from_secs(90);
    loop {
        let mut tick = std::pin::pin!(clock.wait_until(next_frame.unwrap_or(deadline)));
        // Whichever session is polled drives the connection: all are, every time.
        let (events, heard, over) = poll_fn(|cx| -> Poll<Result<Woke>> {
            if tick.as_mut().poll(cx).is_ready() {
                return Poll::Ready(Ok((Vec::new(), Vec::new(), false)));
            }
            if let Poll::Ready(turned) = control.poll_turn(cx, &clock) {
                let told = told(&mut control, turned);
                return Poll::Ready(told.map(|(told, over)| {
                    (
                        told.into_iter().map(|event| (false, event)).collect(),
                        Vec::new(),
                        over,
                    )
                }));
            }
            if let Some(Poll::Ready(turned)) =
                sideband.as_mut().map(|side| side.poll_turn(cx, &clock))
            {
                let Some(side) = sideband.as_mut() else {
                    return Poll::Pending;
                };
                let (events, ended) = match told(side, turned) {
                    Ok(told) => told,
                    Err(error) => return Poll::Ready(Err(error)),
                };
                if ended {
                    sideband = None;
                }
                return Poll::Ready(Ok((
                    events.into_iter().map(|event| (true, event)).collect(),
                    Vec::new(),
                    false,
                )));
            }
            if let Poll::Ready(turned) = speaker.poll_turn(cx, &clock) {
                let heard = std::iter::from_fn(|| speaker.event()).collect();
                return Poll::Ready(
                    turned
                        .map(|turned| (Vec::new(), heard, turned.is_break()))
                        .map_err(Into::into),
                );
            }
            // The sent track tells nothing: a turn of it wakes the loop, and its end is the call's.
            match mic.poll_turn(cx, &clock) {
                Poll::Ready(Err(error)) => Poll::Ready(Err(error.into())),
                Poll::Ready(Ok(turned)) => {
                    Poll::Ready(Ok((Vec::new(), Vec::new(), turned.is_break())))
                }
                Poll::Pending => Poll::Pending,
            }
        })
        .await?;
        let now = clock.now();
        if now >= deadline {
            bail!("the call did not end within 90 seconds");
        }
        if next_frame.is_some_and(|at| now >= at) {
            if quiet_since.is_some_and(|since| now >= since + crate::LINGER) && !closing {
                (next_frame, closing) = (None, true);
                if let Some(side) = &mut sideband {
                    ask(side, now, LiveRequest::Close)?;
                }
            } else {
                let frame = law.encode(&microphone.next()?);
                // The track's clock counts samples: one a tick.
                if mic.command(now, Audio::new(codec, sent, frame))?.is_break() {
                    bail!("the track this side sends on is over");
                }
                sent += FRAME as u64;
                next_frame = next_frame.map(|at| at + Duration::from_millis(20));
            }
        }
        // The attached session ends first, where there is one.
        if closing && sideband.is_none() && !std::mem::replace(&mut closed, true) {
            ask(&mut control, now, LiveRequest::Close)?;
        }
        for frame in heard {
            let Some(law) = Law::of(frame.codec) else {
                continue;
            };
            let pcm: Vec<u8> = law
                .decode(&frame.data)
                .into_iter()
                .flat_map(i16::to_le_bytes)
                .collect();
            ask(&mut control, now, LiveRequest::Track(pcm.into()))?;
        }
        let placed = std::iter::from_fn(|| control.event()).map(|event| (false, event));
        for (attached, event) in events.into_iter().chain(placed.collect::<Vec<_>>()) {
            let who = if attached { "sideband " } else { "" };
            match event {
                LiveEvent::Ready { session, model } if attached => {
                    println!("sideband ready: {model} {}", session.unwrap_or_default());
                    next_frame = Some(now);
                }
                LiveEvent::Ready { session, model } => {
                    println!("ready: {model} {}", session.unwrap_or_default());
                    if let Some(attach) = attach.take() {
                        sideband = attach(id.as_deref())?;
                    }
                    // With a socket attached the person speaks once it set the call up.
                    next_frame = sideband.is_none().then_some(now);
                }
                // The attached socket is told what the call is: say it once.
                _ if attached
                    && !matches!(event, LiveEvent::ToolCall { .. } | LiveEvent::Error(_)) => {}
                LiveEvent::Heard(text) => println!("heard: {text}"),
                LiveEvent::Said { reply, text } => println!("reply {reply}: {text}"),
                LiveEvent::ReplyStarted { .. } => (spoke, quiet_since) = (false, None),
                LiveEvent::Audio(chunk) => {
                    spoke = true;
                    sink.play(&chunk.data)?;
                }
                LiveEvent::PersonStarted => {
                    // The person speaks over a reply: what the edge and the speaker hold of it is not played.
                    sink.hush()?;
                    if speaker.command(now, Hush)?.is_break() {
                        bail!("the track this side reads is over");
                    }
                }
                LiveEvent::ToolCall {
                    call,
                    name,
                    arguments,
                    ..
                } => {
                    println!("{who}tool call {call}: {name} {arguments}");
                    let output = json!({"celsius": 18, "sky": "clear"}).to_string();
                    let result = LiveRequest::ToolResult { call, output };
                    // One owner answers: the attached socket when there is one.
                    match (&mut sideband, attached) {
                        (Some(side), true) => ask(side, now, result)?,
                        (None, false) => ask(&mut control, now, result)?,
                        _ => {}
                    }
                    quiet_since = None;
                }
                LiveEvent::ReplyEnded { reply, status } => {
                    println!("reply {reply} ended: {status:?}");
                    quiet_since = (spoke && status == ReplyStatus::Completed).then_some(now);
                }
                LiveEvent::Error(error) => return Err(anyhow!("{who}{error}")),
                LiveEvent::Ended(reason) => println!("the provider ended the session: {reason}"),
                _ => {}
            }
        }
        if over {
            break;
        }
        // The person speaks only once the attached session is ready: one that ended before is the call's failure.
        if attach.is_none() && sideband.is_none() && next_frame.is_none() && !closing {
            bail!("the attached session ended before it was ready");
        }
    }
    // The provider ended the call with its socket still attached: that session ends in order too.
    if let Some(side) = sideband {
        let left = deadline.saturating_sub(clock.now());
        let ended = tokio::time::timeout(left, side.close(&clock)).await;
        ended.map_err(|_| anyhow!("the attached session did not end within 90 seconds"))??;
    }
    sink.finish()?;
    Ok(control.into_machine())
}

/// No socket is attached to the call.
pub fn alone(_: Option<&str>) -> Result<Option<Session<Unattached>>> {
    Ok(None)
}

/// The machine of a socket that is never opened.
pub enum Unattached {}

impl Machine for Unattached {
    type Link = rig::live::LiveSideband;
    type Command = LiveRequest;
    type Event = LiveEvent;

    fn step(
        &mut self,
        _: Duration,
        _: rig::session::Input<LiveRequest, Self::Link>,
        _: &mut rig::session::Tx<Self::Link, LiveEvent>,
    ) -> rig::session::Turn {
        match *self {}
    }
}
