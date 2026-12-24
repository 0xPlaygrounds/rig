//! One call: an application that plays a [`Scene`] on a Rig live machine, and
//! the trace of what it did and what crossed the wire.

use std::collections::{BTreeMap, VecDeque};
use std::fmt::Debug;
use std::ops::ControlFlow;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use futures::future::{Either, select};
use rig_core::http_client::{NoBody, Request};
use rig_core::kit::call::{Asked, Fact, Timeline};
use rig_core::link::socket::Sockets;
use rig_core::link::{Ordered, Protocol};
use rig_core::live::{
    LinkObservation, LinkObserver, LiveControl, LiveError, LiveEvent, LiveLane, LiveMedia,
    ObserverOptions, ReplyStatus, Voice,
};
use rig_core::session::{Clock, LinkSession};
use rig_http::tungstenite::TungsteniteClient;
use rig_live_fakes::calls::Scene;
use serde_json::Value;

/// The microphone's frame.
const FRAME: Duration = Duration::from_millis(100);
/// How long a refused command waits for its answer.
const ANSWER: Duration = Duration::from_secs(4);
/// The longest any call lasts, which bounds what one can cost.
pub const LONGEST: Duration = Duration::from_secs(45);

/// What the application does in `scene`. A call to a model that does not exist
/// only waits for its end.
fn steps(scene: Scene, refusals: usize) -> Vec<Step> {
    match scene {
        Scene::Turn => vec![Step::Say(Clip::Capital), Step::Answered, Step::Close],
        Scene::Interruption => vec![
            Step::Say(Clip::Story),
            Step::Heard(Duration::from_millis(800)),
            Step::Say(Clip::Capital),
            Step::Cut,
            Step::Answered,
            Step::Close,
        ],
        Scene::Tool => vec![
            Step::Say(Clip::Weather),
            Step::Called,
            Step::Pause(Duration::from_secs(6)),
            Step::Return,
            Step::Answered,
            Step::Close,
        ],
        Scene::Refusals => (0..refusals)
            .map(Step::Refused)
            .chain([Step::Say(Clip::Capital), Step::Answered, Step::Close])
            .collect(),
        Scene::Hangup => vec![
            Step::Say(Clip::Story),
            Step::Heard(Duration::from_millis(800)),
            Step::Close,
        ],
        Scene::BadModel => Vec::new(),
    }
}

/// What the person says, as synthetic speech.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Clip {
    /// "Please tell me a long story about the sea."
    Story,
    /// "What is the capital of France?"
    Capital,
    /// "What is the weather in Paris right now?"
    Weather,
}

impl Clip {
    /// Its samples at 16 kHz.
    fn samples(self) -> Vec<i16> {
        let file: &[u8] = match self {
            Self::Story => include_bytes!("../clips/story.wav"),
            Self::Capital => include_bytes!("../clips/capital.wav"),
            Self::Weather => include_bytes!("../clips/weather.wav"),
        };
        let samples = file.get(44..).unwrap_or_default().as_chunks::<2>().0;
        samples
            .iter()
            .map(|pair| i16::from_le_bytes(*pair))
            .collect()
    }

    /// Its microphone frames at `rate`, resampled along straight lines. No frame is
    /// digital silence, which only comes between clips.
    fn frames(self, rate: u32) -> VecDeque<Vec<u8>> {
        let from = self.samples();
        let (rate, of) = (rate as usize, 16_000);
        let bytes: Vec<u8> = (0..from.len() * rate / of)
            .flat_map(|at| {
                let (index, rest) = (at * of / rate, at * of % rate);
                let here = from.get(index).copied().map_or(0, i64::from);
                let next = from.get(index + 1).copied().map_or(here, i64::from);
                let between = here + (next - here) * rest as i64 / rate as i64;
                i16::try_from(between).unwrap_or_default().to_le_bytes()
            })
            .collect();
        let mut frames: VecDeque<_> = bytes.chunks(rate / 5).map(<[u8]>::to_vec).collect();
        for frame in &mut frames {
            if let (true, Some(first)) = (frame.iter().all(|byte| *byte == 0), frame.first_mut()) {
                *first = 1;
            }
        }
        frames
    }
}

/// What the application does, or waits for, before its next step.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Step {
    Say(Clip),
    /// This much of the latest reply came.
    Heard(Duration),
    /// Cut the latest reply once the person is heard, or at once.
    Cut,
    /// A reply that gave sound was said to its end.
    Answered,
    /// The model called a tool.
    Called,
    Pause(Duration),
    /// The tool's result.
    Return,
    /// The provider's refused command of this index, and its answer.
    Refused(usize),
    Close,
}

/// One line of the trace of a [`Call`].
#[derive(Clone, Debug, PartialEq)]
pub enum Entry {
    /// The application did this.
    Act(String),
    /// Rig sent this frame, its audio left out.
    Sent(Value),
    /// The provider sent this frame, its audio left out.
    Got(Value),
}

/// What happened in one call, in order.
#[derive(Clone, Debug, Default)]
pub struct Call {
    pub trace: Vec<Entry>,
    pub timeline: Timeline,
    /// The code the provider closed the socket with.
    pub closed: Option<u64>,
    /// How long it lasted.
    pub lasted: Duration,
    /// Why it never got to what its scene tests, if it did not.
    pub invalid: Option<String>,
}

/// What a provider's machine is driven with.
pub struct Subject<M: Voice> {
    pub machine: M,
    pub dial: Request<NoBody>,
    /// The provider reports the person's speech, so a cut waits for it.
    pub hears_the_person: bool,
    /// The commands it refuses, by name.
    pub refusals: Vec<(&'static str, LiveControl<M::NativeControl>)>,
}

#[derive(Default)]
struct Recorder(Mutex<Vec<Entry>>);

impl Recorder {
    fn push(&self, entry: Entry) {
        let mut trace = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        trace.push(entry);
    }
}

/// Empties the audio of a frame: the trace is kept in files and read by people.
fn without_audio(value: &mut Value) {
    match value {
        Value::Object(fields) => {
            for (key, value) in fields {
                match value {
                    Value::String(data)
                        if data.len() > 400
                            && matches!(key.as_str(), "audio" | "data" | "delta") =>
                    {
                        data.clear();
                    }
                    value => without_audio(value),
                }
            }
        }
        Value::Array(items) => items.iter_mut().for_each(without_audio),
        _ => {}
    }
}

impl LinkObserver for Recorder {
    fn observe(&self, observation: LinkObservation<'_>) {
        let parse = |frame: &str| {
            let mut frame = serde_json::from_str(frame).unwrap_or(Value::Null);
            without_audio(&mut frame);
            frame
        };
        match observation {
            LinkObservation::Startup { frame } | LinkObservation::Sent { frame, .. } => {
                self.push(Entry::Sent(parse(frame)));
            }
            LinkObservation::Received { frame } => self.push(Entry::Got(parse(frame))),
            _ => {}
        }
    }
}

/// What the application knows of its call so far.
#[derive(Default)]
struct Known {
    /// Each reply's sound, and whether it was said to its end.
    replies: BTreeMap<u64, (Duration, bool)>,
    /// The replies that began before the latest question or tool result.
    before: u64,
    person: bool,
    tool: Option<(u64, String)>,
}

/// Plays `scene` on `subject`, on `clock`. A provider that fails the call is a
/// fact of the trace; an `Err` is a fault of this side.
pub async fn play<M>(scene: Scene, subject: Subject<M>, clock: &impl Clock) -> Result<Call>
where
    M: Voice,
    M::NativeControl: Debug + Clone,
    M::Link: Protocol<
            Dial = Request<NoBody>,
            Up = String,
            Down = String,
            Lane = LiveLane,
            Mode = Ordered,
        >,
{
    let rate = subject.machine.input_format().rate();
    let silence = vec![0; rate as usize / 5];
    let recorder = Arc::new(Recorder::default());
    let every_frame = ObserverOptions {
        observe_audio: true,
    };
    let sockets = Sockets::new(TungsteniteClient::new());
    let mut session = LinkSession::open(subject.machine, &sockets, subject.dial)
        .with_observer_options(recorder.clone(), every_frame);
    let mut steps: VecDeque<_> = steps(scene, subject.refusals.len()).into();
    if !steps.is_empty() {
        // What a provider says of a new session is not the answer to anything.
        steps.push_front(Step::Pause(Duration::from_secs(1)));
    }
    let (mut call, mut known) = (Call::default(), Known::default());
    let (mut microphone, mut speaking) = (VecDeque::new(), false);
    let mut next_frame = None::<Duration>;
    // When the step in progress began, for one that waits.
    let mut since = None::<Duration>;
    recorder.push(Entry::Act("dials".into()));
    let ended = loop {
        let turned = {
            let turn = std::pin::pin!(session.turn(clock));
            let tick = std::pin::pin!(clock.wait_until(next_frame.unwrap_or(LONGEST)));
            match select(tick, turn).await {
                Either::Left(((), _)) => None,
                Either::Right((turned, _)) => Some(turned),
            }
        };
        let now = clock.now();
        if now >= LONGEST {
            break Err(format!("nothing ended it, at {:?}", steps.front()));
        }
        while let Some(event) = session.event() {
            let event = event.into_common();
            call.timeline.told(now, event.clone());
            match event {
                LiveEvent::Ready { .. } => next_frame = Some(now + FRAME),
                LiveEvent::ReplyStarted { reply } => {
                    known.replies.insert(reply, (Duration::ZERO, false));
                }
                LiveEvent::Audio(chunk) => {
                    if let Some((sound, _)) = known.replies.get_mut(&chunk.reply) {
                        *sound = chunk.at + chunk.format.duration(chunk.data.len() as u64);
                    }
                }
                LiveEvent::ReplyEnded { reply, status, .. } => {
                    if let Some((_, said)) = known.replies.get_mut(&reply) {
                        *said = status == ReplyStatus::Completed;
                    }
                }
                LiveEvent::PersonStarted { .. } => known.person = true,
                LiveEvent::ToolCall { reply, call, .. } => known.tool = Some((reply, call)),
                LiveEvent::Error(LiveError::Closed { code, .. }) => call.closed = Some(code),
                _ => {}
            }
        }
        match turned {
            Some(Ok(ControlFlow::Break(()))) => {
                call.timeline.over(now, None);
                break Ok(());
            }
            Some(Err(error)) => {
                call.timeline.over(now, Some(error.to_string()));
                break Ok(());
            }
            Some(Ok(ControlFlow::Continue(()))) => {}
            None => {
                let audio = microphone.pop_front();
                if audio.is_none() && std::mem::take(&mut speaking) {
                    recorder.push(Entry::Act("falls silent".into()));
                }
                let audio = audio.unwrap_or_else(|| silence.clone());
                let _ends = session.media(now, LiveMedia::Audio(audio.into()))?;
                next_frame = next_frame.map(|at| at + FRAME);
            }
        }
        // Nothing is asked before the session is ready.
        while let (Some(step), Some(_)) = (steps.front().copied(), next_frame) {
            let began = *since.get_or_insert(now);
            let latest = known.replies.keys().next_back().copied().unwrap_or(0);
            let (act, command) = match step {
                Step::Say(clip) => {
                    // The session is up a moment before anyone speaks.
                    if now < began + FRAME * 5 {
                        break;
                    }
                    (microphone, speaking) = (clip.frames(rate), true);
                    known.person = false;
                    known.before = latest;
                    ("speaks", None)
                }
                Step::Heard(sound) => {
                    let came = known
                        .replies
                        .get(&latest)
                        .is_some_and(|(came, _)| *came >= sound);
                    if !came {
                        break;
                    }
                    ("", None)
                }
                Step::Cut if subject.hears_the_person && !known.person => break,
                Step::Cut => {
                    let played = Duration::from_millis(600);
                    let reply = known.before;
                    ("cuts", Some(LiveControl::Cut { reply, played }))
                }
                Step::Answered => {
                    let mut replies = known.replies.range(known.before + 1..);
                    if !replies.any(|(_, (sound, said))| *said && !sound.is_zero()) {
                        break;
                    }
                    ("", None)
                }
                Step::Called if known.tool.is_none() => break,
                Step::Called => ("", None),
                Step::Pause(time) if now < began + time => break,
                Step::Pause(_) => ("", None),
                Step::Return => {
                    let (reply, call) = known.tool.clone().context("no call to answer")?;
                    // The answer may come in the reply that called.
                    known.before = reply.saturating_sub(1);
                    if let Some((sound, said)) = known.replies.get_mut(&reply) {
                        (*sound, *said) = (Duration::ZERO, false);
                    }
                    let output = r#"{"celsius":18,"sky":"clear"}"#.to_owned();
                    let result = LiveControl::ToolResult {
                        reply,
                        call,
                        output,
                    };
                    ("answers the call", Some(result))
                }
                Step::Refused(index) => {
                    let (name, command) = subject.refusals.get(index).context("no command")?;
                    let asked = |entry: &Entry| matches!(entry, Entry::Act(act) if act == name);
                    let trace = recorder.0.lock().unwrap_or_else(PoisonError::into_inner);
                    let asked = trace.iter().any(asked);
                    drop(trace);
                    if !asked {
                        ask(
                            &recorder,
                            &mut call,
                            &mut session,
                            now,
                            name,
                            command.clone(),
                        )?;
                    }
                    if now < began + ANSWER {
                        break;
                    }
                    ("", None)
                }
                Step::Close => {
                    next_frame = None;
                    ("closes", Some(LiveControl::Close))
                }
            };
            steps.pop_front();
            since = None;
            match command {
                Some(command) => ask(&recorder, &mut call, &mut session, now, act, command)?,
                None if act.is_empty() => {}
                None => recorder.push(Entry::Act(act.into())),
            }
        }
    };
    call.lasted = clock.now();
    call.trace = std::mem::take(&mut *recorder.0.lock().unwrap_or_else(PoisonError::into_inner));
    call.invalid = match (ended, steps.front()) {
        (Err(why), _) => Some(why),
        (Ok(()), Some(step)) => Some(format!("the session ended before {step:?}")),
        (Ok(()), None) => None,
    };
    Ok(call)
}

/// Asks `session` for `command`, and records the act that asks it.
fn ask<M>(
    recorder: &Recorder,
    call: &mut Call,
    session: &mut LinkSession<M>,
    now: Duration,
    act: &'static str,
    command: LiveControl<M::NativeControl>,
) -> Result<()>
where
    M: Voice,
    M::NativeControl: Debug,
    M::Link: Protocol<
            Dial = Request<NoBody>,
            Up = String,
            Down = String,
            Lane = LiveLane,
            Mode = Ordered,
        >,
{
    recorder.push(Entry::Act(act.into()));
    let what = Asked::of(&command);
    let ControlFlow::Continue(id) = session.control(now, command)? else {
        bail!("the session was over before {act}");
    };
    call.timeline.asked(now, id, what);
    Ok(())
}

impl Call {
    /// The laws of a live call it broke, with the fact that broke each.
    pub fn broken(&self) -> impl Iterator<Item = String> + '_ {
        self.timeline
            .judge()
            .filter_map(|(law, verdict)| match verdict {
                rig_core::kit::call::Verdict::Broken(at, why) => {
                    let fact: Option<&(Duration, Fact)> = self.timeline.0.get(at);
                    Some(format!("{}: {why}, at {fact:?}", law.id))
                }
                _ => None,
            })
    }
}

/// A call as lines of text, one an entry, and back.
impl Call {
    /// The text [`Call::from_text`] reads. Its timeline is left out.
    #[must_use]
    pub fn to_text(&self) -> String {
        let lines = self.trace.iter().map(|entry| match entry {
            Entry::Act(act) => format!("# {act}\n"),
            Entry::Sent(frame) => format!("> {frame}\n"),
            Entry::Got(frame) => format!("< {frame}\n"),
        });
        let closed = self.closed.map(|code| format!("closed {code}\n"));
        let invalid = self.invalid.as_ref().map(|why| format!("invalid {why}\n"));
        lines.chain(closed).chain(invalid).collect()
    }

    /// The call `text` describes.
    ///
    /// # Errors
    /// When a line is none that [`Call::to_text`] writes.
    pub fn from_text(text: &str) -> Result<Self> {
        let mut call = Self::default();
        for line in text.lines() {
            match line.split_once(' ') {
                Some(("#", act)) => call.trace.push(Entry::Act(act.to_owned())),
                Some((">", frame)) => call.trace.push(Entry::Sent(serde_json::from_str(frame)?)),
                Some(("<", frame)) => call.trace.push(Entry::Got(serde_json::from_str(frame)?)),
                Some(("closed", code)) => call.closed = Some(code.parse()?),
                Some(("invalid", why)) => call.invalid = Some(why.to_owned()),
                _ => bail!("a call has no line {line:?}"),
            }
        }
        Ok(call)
    }
}
