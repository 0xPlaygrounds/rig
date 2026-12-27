//! One spoken question to a live voice model over a peer connection: the
//! events on its data channel, the question on the track this side sends
//! on, the answer on the track it reads.
//!
//! [`call`] runs three sessions on the one connection, and a fourth when a
//! socket is attached to the call. Each frame read from the track is
//! decoded and handed to the machine of the data channel, which places it
//! in a reply.

use std::convert::Infallible;
use std::future::poll_fn;
use std::ops::ControlFlow;
use std::path::Path;
use std::task::Poll;
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow, bail};
use rig::ProviderError;
use rig::calls::{Act, Asked, Calls, End, Kind};
use rig::live::{
    Answer, CommandId, LiveChannel, LiveControl, LiveEvent, LiveInput, LiveLane, LiveMachine,
    LiveMedia, ReplyStatus,
};
use rig::rig_webrtc::g711::Law;
use rig::rig_webrtc::{Audio, Hush, Microphone, Speaker, Udp, WebRtc};
use rig::session::{Clock, LinkSession, Machine};
use serde_json::json;

use crate::audio::{Sink, Source};

/// A track frame of G.711: 20 ms at 8 kHz.
const FRAME: usize = 160;

/// What ended one wait: the clock, or a turn of one of the sessions.
enum Woke {
    Tick,
    Control,
    Sideband,
    Speaker,
    Mic,
}

/// What a session told and its owner has not taken.
fn told<M: Machine>(session: &mut LinkSession<M>) -> Vec<M::Event> {
    std::iter::from_fn(|| session.event()).collect()
}

/// Send a control command to a session that goes on.
fn control<M: LiveMachine>(
    session: &mut LinkSession<M>,
    now: Duration,
    cmd: LiveControl<M::NativeControl>,
) -> Result<()> {
    match session.control(now, cmd)? {
        ControlFlow::Continue(_) => Ok(()),
        ControlFlow::Break(()) => bail!("the session is over"),
    }
}

/// Send media input to a session that goes on.
fn media<M: LiveMachine>(
    session: &mut LinkSession<M>,
    now: Duration,
    input: LiveMedia,
) -> Result<()> {
    match session.media(now, input)? {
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
    attach: impl FnOnce(Option<&str>) -> Result<Option<LinkSession<S>>>,
    (clip, out): (&Path, &Path),
) -> Result<M>
where
    M: LiveMachine<Link = LiveChannel>,
    S: LiveMachine,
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
    let mut control_session = LinkSession::new(machine, connection.channel.opening::<LiveLane>());
    let mut mic = LinkSession::new(Microphone, connection.publish.opening());
    let mut speaker = LinkSession::new(Speaker::default(), connection.subscribe.opening());
    let (mut attach, mut sideband) = (Some(attach), None::<LinkSession<S>>);
    let mut calls = Calls::new(control_session.machine().capabilities().habits);

    let (mut next_frame, mut sent) = (None::<Duration>, 0_u64);
    // Whether the reply in progress has sounded, and when a spoken reply last ended with none after it.
    let (mut spoke, mut quiet_since, mut closing) = (false, None::<Duration>, false);
    let mut closed = false;
    let deadline = Duration::from_secs(90);
    loop {
        let mut tick = clock.wait_until(next_frame.unwrap_or(deadline));
        // Whichever session is polled drives the connection. They are polled in this order,
        // up to the first that has something.
        let (woke, turned) = poll_fn(|cx| {
            if tick.as_mut().poll(cx).is_ready() {
                return Poll::Ready((Woke::Tick, Ok(ControlFlow::Continue(()))));
            }
            if let Poll::Ready(turned) = control_session.poll_turn(cx, &clock) {
                return Poll::Ready((Woke::Control, turned));
            }
            let side = sideband.as_mut().map(|side| side.poll_turn(cx, &clock));
            if let Some(Poll::Ready(turned)) = side {
                return Poll::Ready((Woke::Sideband, turned));
            }
            if let Poll::Ready(turned) = speaker.poll_turn(cx, &clock) {
                return Poll::Ready((Woke::Speaker, turned));
            }
            // The sent track tells nothing: a turn of it wakes the loop, and its end is the call's.
            mic.poll_turn(cx, &clock).map(|turned| (Woke::Mic, turned))
        })
        .await;
        let (ended, attached) = (turned?.is_break(), matches!(woke, Woke::Sideband));
        let (events, heard) = match woke {
            Woke::Control => (
                told(&mut control_session)
                    .into_iter()
                    .map(LiveEvent::into_common)
                    .collect(),
                Vec::new(),
            ),
            Woke::Sideband => (
                sideband
                    .as_mut()
                    .map(told)
                    .unwrap_or_default()
                    .into_iter()
                    .map(LiveEvent::into_common)
                    .collect(),
                Vec::new(),
            ),
            Woke::Speaker => (Vec::new(), told(&mut speaker)),
            Woke::Tick | Woke::Mic => (Vec::new(), Vec::new()),
        };
        // The attached session's end is its own: any other's is the call's.
        if ended && attached {
            sideband = None;
        }
        let now = clock.now();
        if now >= deadline {
            bail!("the call did not end within 90 seconds");
        }
        if next_frame.is_some_and(|at| now >= at) {
            if quiet_since.is_some_and(|since| now >= since + crate::LINGER) && !closing {
                (next_frame, closing) = (None, true);
                if let Some(side) = &mut sideband {
                    control(side, now, LiveControl::Close)?;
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
            control(&mut control_session, now, LiveControl::Close)?;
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
            media(&mut control_session, now, LiveMedia::Track(pcm.into()))?;
        }
        let events = events.into_iter().map(|event| (attached, event));
        let placed = told(&mut control_session)
            .into_iter()
            .map(|event| (false, event.into_common()));
        for (attached, event) in events.chain(placed) {
            let who = if attached { "sideband " } else { "" };
            let owns = attached == sideband.is_some();
            if owns {
                calls.hears(now, &event);
            }
            match event {
                // A call's track has its own codec: no echo of a format is read here.
                LiveEvent::Ready { session, model, .. } if attached => {
                    println!("sideband ready: {model} {}", session.unwrap_or_default());
                    next_frame = Some(now);
                }
                LiveEvent::Ready { session, model, .. } => {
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
                LiveEvent::Heard { text, done, .. } => {
                    println!("heard{}: {text}", crate::mark(done))
                }
                LiveEvent::Said {
                    reply, text, done, ..
                } => println!("reply {reply}{}: {text}", crate::mark(done)),
                LiveEvent::ReplyStarted { .. } => (spoke, quiet_since) = (false, None),
                LiveEvent::Audio(chunk) => {
                    spoke = true;
                    sink.play(&chunk.data)?;
                }
                LiveEvent::PersonStarted { .. } => {
                    // The person speaks over a reply: what the edge and the speaker hold of it is not played.
                    sink.hush()?;
                    if speaker.command(now, Hush)?.is_break() {
                        bail!("the track this side reads is over");
                    }
                }
                LiveEvent::ToolCall {
                    reply,
                    call,
                    name,
                    arguments,
                } => {
                    println!("{who}tool call {call}: {name} {arguments}");
                    // One owner answers: the attached socket when there is one.
                    if owns {
                        let asked = Asked {
                            reply,
                            call,
                            tool: name,
                            args: serde_json::from_str(&arguments).unwrap_or_default(),
                            quotes: None,
                        };
                        calls.asked(now, asked, Kind::reads());
                    }
                    quiet_since = None;
                }
                LiveEvent::ReplyEnded { reply, status, .. } => {
                    println!("reply {reply} ended: {status:?}");
                    quiet_since = (spoke && status == ReplyStatus::Completed).then_some(now);
                }
                LiveEvent::Error(error) => return Err(anyhow!("{who}{error}")),
                LiveEvent::Ended(reason) => println!("the provider ended the session: {reason}"),
                _ => {}
            }
        }
        // The record says when a tool may run, and when the model can hear what came of it.
        while let Some(act) = calls.next(now) {
            match act {
                Act::Run(permit) => {
                    let output = json!({"celsius": 18, "sky": "clear"}).to_string();
                    calls.ended(now, permit.id(), End::Done(output))?;
                }
                Act::Tell(tells) if !ended => {
                    let over = match &mut sideband {
                        Some(side) => side.tell(now, tells)?.is_break(),
                        None => control_session.tell(now, tells)?.is_break(),
                    };
                    if over {
                        bail!("the session is over");
                    }
                }
                // This record is not kept, and nobody has to agree to a look at the weather.
                Act::Save(_) => calls.saved(),
                Act::Unconfirmed(id) => println!("nothing shows that the model heard of call {id}"),
                Act::Tell(_) | Act::Ask(_) | Act::Stop(_) => {}
            }
        }
        if ended && !attached {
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
    Ok(control_session.into_machine())
}

/// No socket is attached to the call.
pub fn alone(_: Option<&str>) -> Result<Option<LinkSession<Unattached>>> {
    Ok(None)
}

/// The machine of a socket that is never opened.
pub enum Unattached {}

impl LiveMachine for Unattached {
    type NativeControl = Infallible;
    type NativeEvent = Infallible;

    fn next_command_id(&self) -> CommandId {
        match *self {}
    }

    fn command_id_prefix(&self) -> &'static str {
        match *self {}
    }

    fn capabilities(&self) -> rig::live::LiveCapabilities {
        match *self {}
    }

    fn input_format(&self) -> rig::live::AudioFormat {
        match *self {}
    }

    fn output_format(&self) -> rig::live::AudioFormat {
        match *self {}
    }

    fn is_audio_wire_frame(_: &serde_json::Map<String, serde_json::Value>) -> bool {
        false
    }

    fn is_startup_wire_frame(_: &serde_json::Map<String, serde_json::Value>) -> bool {
        false
    }
}

impl Machine for Unattached {
    type Link = rig::live::LiveSideband;
    type Command = LiveInput;
    type Event = LiveEvent;

    fn step(
        &mut self,
        _: Duration,
        _: rig::session::Input<LiveInput, Self::Link>,
        _: &mut rig::session::Tx<Self::Link, LiveEvent>,
    ) -> Result<ControlFlow<()>, ProviderError> {
        match *self {}
    }
}
