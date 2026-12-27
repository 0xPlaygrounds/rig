//! One call: an application that plays a [`Scene`] on a Rig live machine, and
//! the trace of what it did and what crossed the wire.

use std::collections::VecDeque;
use std::fmt::Debug;
use std::ops::ControlFlow;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use super::scenes::{Act, Caller, Clip, FRAME, Step};
use anyhow::{Context, Result, bail};
use futures::future::{Either, select};
use rig_core::calls::{self, Calls, End, Kind};
use rig_core::http_client::{NoBody, Request};
use rig_core::kit::call::{Asked, Fact, Timeline, Verdict};
use rig_core::link::socket::Sockets;
use rig_core::live::{
    Activity, LinkObservation, LinkObserver, LiveControl, LiveError, LiveEvent, LiveMachine,
    LiveMedia, LiveSocket, LiveWire, ObserverOptions,
};
use rig_core::session::{Clock, LinkSession};
use rig_http::tungstenite::TungsteniteClient;
use rig_live_fakes::calls::Scene;
use serde_json::Value;

/// How long a refused command waits for its answer.
const ANSWER: Duration = Duration::from_secs(4);
/// The longest most calls last, which bounds what one can cost.
pub const LONGEST: Duration = Duration::from_secs(45);

/// How long `scene` may last.
#[must_use]
pub const fn longest(scene: Scene) -> Duration {
    match scene {
        Scene::LongSpeech => Duration::from_secs(80),
        _ => LONGEST,
    }
}

/// What the person and the application do in `scene`, where the provider refuses the
/// commands named `refused`. A call to a model that does not exist only waits for
/// its end.
fn steps(scene: Scene, once_heard: bool, refused: &[&'static str]) -> Vec<Step> {
    // "Please tell me a long story about the sea."
    let story = || say(include_bytes!("clips/story.wav"));
    // "What is the capital of France?"
    let capital = || say(CAPITAL);
    // "What is the weather in Paris right now?"
    let weather = || say(include_bytes!("clips/weather.wav"));
    // "What is seven plus five?"
    let sum = || say(SUM);
    let came = || vec![Step::Came(Duration::from_millis(800))];
    let end = || vec![Step::Answered, Step::Close];
    // What a provider says of a new session is not the answer to anything.
    let settled = vec![Step::Pause(Duration::from_secs(1))];
    let parts = match scene {
        Scene::Turn => vec![settled, capital(), end()],
        Scene::Interruption => {
            let cut = vec![Step::Cut { once_heard }];
            vec![settled, story(), came(), capital(), cut, end()]
        }
        Scene::TwoInterruptions => {
            let cut = || vec![Step::Cut { once_heard }];
            let first = [settled, story(), came(), say_now(CAPITAL), cut()].concat();
            let sound = vec![Step::Came(Duration::from_millis(200))];
            let told = vec![Step::Told(&["12", "twelve"]), Step::Close];
            vec![first, sound, say_now(SUM), cut(), told]
        }
        Scene::Written => {
            let written = Step::Write("What is seven plus five? Answer in one word.");
            // Some providers would answer it only once they have told the whole story.
            let cut = Step::Cut { once_heard: false };
            let told = vec![Step::Told(&["12", "twelve"]), Step::Close];
            vec![settled, story(), came(), vec![cut, written], told]
        }
        Scene::Noted => {
            // "What is my lucky number?"
            let lucky = say(include_bytes!("clips/lucky.wav"));
            let noted = vec![Step::Ask(NOTES), Step::Pause(Duration::from_secs(1))];
            let told = vec![Step::Told(&["12", "twelve"]), Step::Close];
            vec![
                settled,
                story(),
                came(),
                noted,
                lucky,
                vec![Step::Cut { once_heard }],
                told,
            ]
        }
        Scene::Remembers => {
            // "What is my lucky number?"
            let lucky = say(include_bytes!("clips/lucky.wav"));
            let told = vec![Step::Told(&["12", "twelve"]), Step::Close];
            vec![settled, lucky, told]
        }
        Scene::WrittenOver => {
            let written = Step::Write("What is seven plus five? Answer in one word.");
            let told = [&["paris"][..], &["12", "twelve"]].map(Step::Told);
            // Long enough for an answer that nobody asked for.
            let left = vec![Step::Pause(Duration::from_secs(3)), Step::Close];
            vec![
                settled,
                story(),
                came(),
                vec![written],
                capital(),
                told.to_vec(),
                left,
            ]
        }
        Scene::Talking => {
            // "Tell me about the sea while you check the weather in Paris."
            let both = say(include_bytes!("clips/while.wav"));
            let wait = Step::Pause(Duration::from_secs(3));
            let result = Step::Return(r#"{"celsius":18,"sky":"clear"}"#.to_owned());
            let called = vec![Step::Called { again: None }, wait, result];
            let told = vec![Step::Told(&["18", "eighteen"]), Step::Close];
            vec![settled, both, called, told]
        }
        // The rest is played on the second link.
        Scene::Resumes => {
            let handle = vec![
                Step::Answered,
                Step::Pause(Duration::from_secs(1)),
                Step::Lose,
            ];
            vec![settled, capital(), handle]
        }
        Scene::Pressed => {
            let told = vec![Step::Told(&["12", "twelve"]), Step::Close];
            // Whoever presses to talk stops what is playing.
            let cut = vec![Step::Cut { once_heard: false }];
            vec![settled, story(), came(), sum(), cut, told]
        }
        Scene::PressedOver => {
            let told = vec![Step::Told(&["12", "twelve"]), Step::Close];
            vec![settled, story(), came(), sum(), told]
        }
        Scene::PressedAtTool => {
            let wait = |ms| Step::Pause(Duration::from_millis(ms));
            let called = vec![Step::Called { again: None }, wait(1_000)];
            let result = Step::Return(r#"{"celsius":18,"sky":"clear"}"#.to_owned());
            let told = [&["18", "eighteen"], &["12", "twelve"]].map(|words| Step::Told(words));
            let given = vec![wait(600), result];
            vec![
                settled,
                weather(),
                called,
                sum(),
                given,
                told.to_vec(),
                vec![Step::Close],
            ]
        }
        Scene::Tool => {
            let wait = Step::Pause(Duration::from_secs(6));
            let result = Step::Return(r#"{"celsius":18,"sky":"clear"}"#.to_owned());
            let tool = vec![Step::Called { again: None }, wait, result];
            vec![settled, weather(), tool, end()]
        }
        Scene::Meantime => {
            let wait = |ms| Step::Pause(Duration::from_millis(ms));
            let result = Step::Return(r#"{"celsius":18,"sky":"clear"}"#.to_owned());
            let called = vec![Step::Called { again: None }, wait(1_000)];
            // The result comes while the second question is being answered.
            let result = vec![wait(2_300), result];
            let told = vec![Step::Told(&["18", "eighteen"]), Step::Close];
            vec![settled, weather(), called, capital(), result, told]
        }
        Scene::Overlap => {
            let wait = |ms| Step::Pause(Duration::from_millis(ms));
            let called = vec![Step::Called { again: None }, wait(1_000)];
            let result = Step::Return(r#"{"celsius":18,"sky":"clear"}"#.to_owned());
            // Both questions are answered, in either order.
            let told = [&["18", "eighteen"], &["12", "twelve"]].map(|words| Step::Told(words));
            let given = vec![wait(600), result];
            vec![
                settled,
                weather(),
                called,
                sum(),
                given,
                told.to_vec(),
                vec![Step::Close],
            ]
        }
        Scene::TwoTools => {
            // "Compare the weather in Paris and London."
            let both = say(include_bytes!("clips/both.wav"));
            let weather = Step::Give(&[
                ("Paris", r#"{"celsius":18,"sky":"clear"}"#),
                ("London", r#"{"celsius":7,"sky":"rain"}"#),
            ]);
            let wait = Step::Pause(Duration::from_secs(2));
            // The second call is answered first.
            let given = vec![Step::Calls(2), wait.clone(), weather.clone(), wait, weather];
            vec![settled, both, given, end()]
        }
        Scene::Refusals => {
            let ask = refused.iter().map(|name| Step::Ask(name));
            let asked = ask.flat_map(|ask| [ask, Step::Pause(ANSWER)]).collect();
            vec![settled, asked, capital(), end()]
        }
        Scene::Hangup => vec![settled, story(), came(), vec![Step::Close]],
        Scene::BadModel => Vec::new(),
        Scene::LongSpeech => {
            let wait = |ms| Step::Pause(Duration::from_millis(ms));
            let long = say(include_bytes!("clips/long.wav"));
            let called = vec![Step::Called { again: None }, wait(1_000)];
            let result = Step::Return(r#"{"celsius":18,"sky":"clear"}"#.to_owned());
            let told = [&["18", "eighteen"], &["12", "twelve"]].map(|words| Step::Told(words));
            let given = vec![wait(5_000), result];
            vec![
                settled,
                weather(),
                called,
                long,
                given,
                told.to_vec(),
                vec![Step::Close],
            ]
        }
        Scene::CancelTool => {
            let wait = |ms| Step::Pause(Duration::from_millis(ms));
            let cancel = say(include_bytes!("clips/cancel.wav"));
            let called = vec![Step::Called { again: None }, wait(1_000)];
            // cancel.wav is 2.44 s; 5.0 s after it starts is ~2.5 s after it ends.
            let result = Step::ReturnLate(r#"{"celsius":18,"sky":"clear"}"#.to_owned());
            let given = vec![wait(5_000), result];
            let told = vec![Step::Told(&["12", "twelve"]), wait(4_000), Step::Close];
            vec![settled, weather(), called, cancel, given, told]
        }
        Scene::UhHuhReply | Scene::UhHuhReplyMarked => {
            let marked = scene == Scene::UhHuhReplyMarked;
            let noise = Step::Noise {
                clip: Clip::wav(UH_HUH, 8_000),
                marked,
            };
            vec![
                settled,
                story(),
                came(),
                vec![noise, Step::Pause(Duration::from_secs(8)), Step::Close],
            ]
        }
        Scene::UhHuhTool | Scene::UhHuhToolMarked => {
            let wait = |ms| Step::Pause(Duration::from_millis(ms));
            let marked = scene == Scene::UhHuhToolMarked;
            let noise = Step::Noise {
                clip: Clip::wav(UH_HUH, 8_000),
                marked,
            };
            let called = vec![Step::Called { again: None }, wait(1_000)];
            let result = Step::Return(r#"{"celsius":18,"sky":"clear"}"#.to_owned());
            let told = vec![Step::Told(&["18", "eighteen"]), Step::Close];
            vec![
                settled,
                weather(),
                called,
                vec![noise, wait(500), result],
                told,
            ]
        }
        Scene::BystanderReply | Scene::BystanderReplyMarked => {
            let marked = scene == Scene::BystanderReplyMarked;
            let noise = Step::Noise {
                clip: Clip::wav(BYSTANDER, 16_000),
                marked,
            };
            vec![
                settled,
                story(),
                came(),
                vec![noise, Step::Pause(Duration::from_secs(10)), Step::Close],
            ]
        }
        Scene::BystanderTool | Scene::BystanderToolMarked => {
            let wait = |ms| Step::Pause(Duration::from_millis(ms));
            let marked = scene == Scene::BystanderToolMarked;
            let noise = Step::Noise {
                clip: Clip::wav(BYSTANDER, 16_000),
                marked,
            };
            let called = vec![Step::Called { again: None }, wait(1_000)];
            let result = Step::Return(r#"{"celsius":18,"sky":"clear"}"#.to_owned());
            let told = vec![Step::Told(&["18", "eighteen"]), Step::Close];
            vec![
                settled,
                weather(),
                called,
                vec![noise, wait(1_500), result],
                told,
            ]
        }
        Scene::TvReply => {
            let bg = vec![Step::Background(Clip::wav(TV, 16_000))];
            vec![
                bg,
                settled,
                story(),
                came(),
                vec![Step::Pause(Duration::from_secs(10)), Step::Close],
            ]
        }
        Scene::TvTool => {
            let wait = |ms| Step::Pause(Duration::from_millis(ms));
            let bg = vec![Step::Background(Clip::wav(TV, 16_000))];
            let called = vec![Step::Called { again: None }, wait(3_000)];
            let result = Step::Return(r#"{"celsius":18,"sky":"clear"}"#.to_owned());
            let told = vec![Step::Told(&["18", "eighteen"]), Step::Close];
            vec![bg, settled, weather(), called, vec![result], told]
        }
    };
    parts.concat()
}

/// The act that gives the provider [`NOTE`].
const NOTES: &str = "notes a fact";
/// What the application tells the model in the middle of a call.
pub const NOTE: &str = "My lucky number is twelve.";

const CAPITAL: &[u8] = include_bytes!("clips/capital.wav");
const SUM: &[u8] = include_bytes!("clips/sum.wav");
const UH_HUH: &[u8] = include_bytes!("../../fixtures/clips/uh_huh.wav");
const BYSTANDER: &[u8] = include_bytes!("clips/bystander.wav");
const TV: &[u8] = include_bytes!("clips/tv.wav");

/// The clip in `file`, at once.
fn say_now(file: &[u8]) -> Vec<Step> {
    vec![Step::Say(Clip::wav(file, 16_000))]
}

/// Half a second, and then the clip in `file`.
fn say(file: &[u8]) -> Vec<Step> {
    let pause = Step::Pause(Duration::from_millis(500));
    vec![pause, Step::Say(Clip::wav(file, 16_000))]
}

/// `frame` at `rate`, as the bytes a session takes. None of speech is digital silence,
/// which only comes between clips.
fn sound(frame: Option<Vec<i16>>, rate: u32) -> Vec<u8> {
    let Some(frame) = frame else {
        return vec![0; rate as usize / 5];
    };
    let mut bytes: Vec<u8> = frame.into_iter().flat_map(i16::to_le_bytes).collect();
    if let (true, Some(first)) = (bytes.iter().all(|byte| *byte == 0), bytes.first_mut()) {
        *first = 1;
    }
    bytes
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
    pub trace: Vec<(Duration, Entry)>,
    pub timeline: Timeline,
    /// The laws of a live call it broke, with the fact that broke each.
    pub broken: Vec<String>,
    /// The code the provider closed the socket with.
    pub closed: Option<u64>,
    /// How long it lasted.
    pub lasted: Duration,
    /// Why it never got to what its scene tests, if it did not.
    pub invalid: Option<String>,
}

/// What a provider's machine is driven with.
pub struct Subject<M: LiveMachine<Link = LiveSocket>> {
    pub machine: M,
    pub dial: Request<NoBody>,
    /// The machine that takes the session of another one up, where one can.
    pub resumes: Option<fn(&M) -> M>,
    /// The provider reports the person's speech, so a cut waits for it.
    pub hears_the_person: bool,
    /// What gives it [`NOTE`] without asking for an answer.
    pub note: LiveControl<M::NativeControl>,
    /// The commands it refuses, by name.
    pub refusals: Vec<(&'static str, LiveControl<M::NativeControl>)>,
}

/// The trace so far. An observer has no clock: what it saw gets its time from
/// [`Recorder::stamp`].
#[derive(Default)]
struct Recorder(Mutex<(Vec<(Duration, Entry)>, Vec<Entry>)>);

impl Recorder {
    fn push(&self, entry: Entry) {
        let mut trace = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        trace.1.push(entry);
    }

    /// What came since the last stamp came at `now`.
    fn stamp(&self, now: Duration) {
        let mut trace = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let (stamped, fresh) = &mut *trace;
        stamped.extend(fresh.drain(..).map(|entry| (now, entry)));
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

/// The application around a [`Caller`]: what differs between those that play one.
pub trait Application<N> {
    /// It did `what` at `now`.
    fn did(&mut self, _what: &str) {}
    /// All that crossed the wire until now did so by `now`.
    fn at(&mut self, _now: Duration) {}
    /// The command it asks for under `name`.
    fn command(&self, _name: &str) -> Option<LiveControl<N>> {
        None
    }
    /// Its own detector marks the person's speech, where the provider does not tell it.
    fn marks(&self) -> bool {
        false
    }
    /// The person holds a key while they speak: nothing else is heard, and the application
    /// ends their turn.
    fn presses(&self) -> bool {
        false
    }
}

/// Plays the scene of `caller` in `session`, whose microphone takes `rate`, until the
/// session is over or `longest` passed. Tells whether it was over. How is on the
/// caller's timeline. An `Err` is a fault of this side.
pub async fn drive<M>(
    session: &mut LinkSession<M>,
    caller: &mut Caller,
    app: &mut impl Application<M::NativeControl>,
    clock: &impl Clock,
    (rate, longest): (u32, Duration),
) -> Result<bool>
where
    M: LiveMachine,
    M::NativeControl: Debug,
    M::Link: LiveWire,
{
    let mut next_frame = None::<Duration>;
    let mut marks = None::<Activity>;
    // It says when a result goes to the model.
    let mut calls = Calls::new(session.machine().capabilities().habits);
    loop {
        app.at(clock.now());
        // Turn the session until the microphone's next frame is due, or the end is: a turn
        // that never ends is bounded too.
        let turned = {
            let turn = std::pin::pin!(session.turn(clock));
            let tick = clock.wait_until(next_frame.unwrap_or(longest));
            // The frame that is due goes first: a turn that is ready must not hold it back.
            match select(tick, turn).await {
                Either::Left(((), _)) => None,
                Either::Right((turned, _)) => Some(turned),
            }
        };
        let now = clock.now();
        app.at(now);
        if now >= longest {
            caller.hangs_up(now);
            return Ok(false);
        }
        if turned.is_none() {
            let spoke = caller.speaks();
            let noised = caller.making_noise();
            let marked_before = caller.marks_speech();
            let frame = caller.microphone(now);
            let heard = frame.is_some() || !app.presses();
            let frame = sound(frame, rate);
            if spoke && !caller.speaks() {
                app.did("falls silent");
            } else if noised && !caller.making_noise() {
                app.did("noise ends");
            }
            if marked_before && !caller.marks_speech() {
                marks = Some(Activity::Ended);
            }
            if heard {
                let _ends = session.media(now, LiveMedia::Audio(frame.into()))?;
            }
            next_frame = next_frame.map(|at| at + FRAME);
        }
        // What the last turn told is read before the session is left.
        while let Some(event) = session.event() {
            let event = event.into_common();
            calls.hears(now, &event);
            asked(&mut calls, now, &event);
            if matches!(event, LiveEvent::Ready { .. }) {
                next_frame = Some(now + FRAME);
            }
            caller.told(now, event);
        }
        match turned {
            Some(Ok(ControlFlow::Break(()))) => {
                caller.timeline.over(now, None);
                return Ok(true);
            }
            Some(Err(error)) => {
                caller.timeline.over(now, Some(error.to_string()));
                return Ok(true);
            }
            Some(Ok(ControlFlow::Continue(()))) | None => {}
        }
        // A tool runs before it has a result.
        follow(session, &mut caller.timeline, &mut calls, now)?;
        while let Some(next) = caller.next(now) {
            let (name, command) = match next {
                Act::Speaks => {
                    app.did("speaks");
                    marks = Some(Activity::Started);
                    continue;
                }
                Act::Noise { marked } => {
                    app.did("noise");
                    if marked {
                        marks = Some(Activity::Started);
                    }
                    continue;
                }
                Act::Lose => {
                    app.did("loses the link");
                    return Ok(true);
                }
                Act::Ask(name) => (name, app.command(name)),
                Act::Cut { .. } => ("cuts", next.control()),
                Act::Return {
                    reply,
                    call,
                    output,
                } => {
                    app.did("answers the call");
                    if let Some(id) = calls.made_by(reply, &call) {
                        calls.ended(now, id, End::Done(output))?;
                    }
                    continue;
                }
                Act::Write(_) => ("writes", next.control()),
                Act::Close => ("closes", next.control()),
            };
            app.did(name);
            let command = command.with_context(|| format!("no command for {name}"))?;
            let what = Asked::of(&command);
            let ControlFlow::Continue(id) = session.control(now, command)? else {
                bail!("the session was over before it {name}");
            };
            caller.timeline.asked(now, id, what);
        }
        if let Some(mark) = marks.take().filter(|_| app.marks() || app.presses()) {
            caller.timeline.marked(now, mark);
            calls.marked(now, mark);
            let _ends = session.media(now, LiveMedia::Activity(mark))?;
            if app.presses() && mark == Activity::Ended {
                let _ends = session.media(now, LiveMedia::EndOfSpeech)?;
            }
        }
        follow(session, &mut caller.timeline, &mut calls, now)?;
        next_frame = next_frame.filter(|_| caller.listens());
    }
}

/// Put the tool call that `event` tells of, if it does, on the record.
pub fn asked<E>(calls: &mut Calls, now: Duration, event: &LiveEvent<E>) {
    if let LiveEvent::ToolCall {
        reply, call, name, ..
    } = event
    {
        let asked = calls::Asked {
            reply: *reply,
            call: call.clone(),
            tool: name.clone(),
            args: Value::Null,
            quotes: None,
        };
        calls.asked(now, asked, Kind::reads());
    }
}

/// Do what the record of calls says. The scene gives the results: no tool is run.
pub fn follow<M: LiveMachine>(
    session: &mut LinkSession<M>,
    timeline: &mut Timeline,
    calls: &mut Calls,
    now: Duration,
) -> Result<()> {
    while let Some(act) = calls.next(now) {
        match act {
            calls::Act::Save(_) => calls.saved(),
            calls::Act::Tell(tells) => {
                let asked: Vec<_> = tells.iter().filter_map(|tell| tell.call.clone()).collect();
                let ControlFlow::Continue(ids) = session.tell(now, tells)? else {
                    bail!("the session was over before it was told");
                };
                // One command may take several results.
                let last = ids.last().copied();
                let ids = ids.into_iter().map(Some).chain(std::iter::repeat(last));
                for ((reply, call), id) in asked.into_iter().zip(ids) {
                    let id = id.context("a result took no command")?;
                    let what = Asked::ToolResult(reply, call);
                    timeline.asked(now, id, what);
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// The application of the check: it keeps a trace.
struct Traced<N> {
    recorder: Arc<Recorder>,
    commands: Vec<(&'static str, LiveControl<N>)>,
    marks: bool,
    presses: bool,
}

impl<N: Clone> Application<N> for Traced<N> {
    fn did(&mut self, what: &str) {
        self.recorder.push(Entry::Act(what.to_owned()));
    }

    fn at(&mut self, now: Duration) {
        self.recorder.stamp(now);
    }

    fn command(&self, name: &str) -> Option<LiveControl<N>> {
        let found = self.commands.iter().find(|(of, _)| *of == name);
        found.map(|(_, command)| command.clone())
    }

    fn marks(&self) -> bool {
        self.marks
    }

    fn presses(&self) -> bool {
        self.presses
    }
}

/// Plays `scene` on `subject`, on `clock`. A provider that fails the call is a
/// fact of the trace; an `Err` is a fault of this side.
pub async fn play<M>(scene: Scene, subject: Subject<M>, clock: &impl Clock) -> Result<Call>
where
    M: LiveMachine<Link = LiveSocket>,
    M::NativeControl: Debug + Clone,
{
    let rate = subject.machine.input_format().rate();
    let recorder = Arc::new(Recorder::default());
    let every_frame = ObserverOptions {
        observe_audio: true,
    };
    let sockets = Sockets::new(TungsteniteClient::new());
    let refused: Vec<_> = subject.refusals.iter().map(|(name, _)| *name).collect();
    let mut commands = subject.refusals;
    commands.push((NOTES, subject.note));
    let mut app = Traced {
        recorder: recorder.clone(),
        commands,
        marks: !subject.hears_the_person,
        presses: scene.presses(),
    };
    let mut parts = VecDeque::from([steps(scene, subject.hears_the_person, &refused)]);
    if scene == Scene::Resumes {
        // "Which country did I ask you about before?"
        let country = say(include_bytes!("clips/before.wav"));
        let settled = vec![Step::Pause(Duration::from_secs(1))];
        let told = vec![Step::Told(&["france"]), Step::Pause(Duration::from_secs(3))];
        let lucky = steps(Scene::Remembers, subject.hears_the_person, &refused);
        parts.push_back([settled, country, told, lucky].concat());
    }
    let (mut machine, mut call) = (subject.machine, Call::default());
    while let Some(steps) = parts.pop_front() {
        let mut caller = Caller::new(steps.into_iter().map(|step| match step {
            Step::Say(clip) => Step::Say(clip.at(rate)),
            Step::Noise { clip, marked } => Step::Noise {
                clip: clip.at(rate),
                marked,
            },
            Step::Background(clip) => Step::Background(clip.at(rate)),
            step => step,
        }));
        app.did("dials");
        let mut session = LinkSession::open(machine, &sockets, subject.dial.clone())
            .with_observer_options(recorder.clone(), every_frame);
        let over = drive(
            &mut session,
            &mut caller,
            &mut app,
            clock,
            (rate, longest(scene)),
        )
        .await?;
        recorder.stamp(clock.now());
        call.closed = caller.timeline.0.iter().find_map(|(_, fact)| match fact {
            Fact::Told(LiveEvent::Error(LiveError::Closed { code, .. })) => Some(*code),
            _ => None,
        });
        call.invalid = match (over, caller.step()) {
            (false, step) => Some(format!("nothing ended it, at {step:?}")),
            (true, Some(step)) => Some(format!("the session ended before {step:?}")),
            (true, None) => None,
        };
        call.broken.extend(broken(&caller.timeline));
        call.timeline = caller.timeline;
        machine = match (subject.resumes, &call.invalid) {
            (Some(resumes), None) if !parts.is_empty() => resumes(session.machine()),
            _ => break,
        };
    }
    call.lasted = clock.now();
    let mut trace = recorder.0.lock().unwrap_or_else(PoisonError::into_inner);
    call.trace = std::mem::take(&mut trace.0);
    Ok(call)
}

/// The laws of a live call `timeline` breaks, with the fact that broke each.
fn broken(timeline: &Timeline) -> Vec<String> {
    let judged = timeline.judge().filter_map(|(law, verdict)| match verdict {
        Verdict::Broken(at, why) => {
            let fact: Option<&(Duration, Fact)> = timeline.0.get(at);
            Some(format!("{}: {why}, at {fact:?}", law.id))
        }
        _ => None,
    });
    judged.collect()
}

/// A call as lines of text, one an entry after its millisecond, and back.
impl Call {
    /// The text [`Call::from_text`] reads. Its timeline is left out.
    #[must_use]
    pub fn to_text(&self) -> String {
        let lines = self.trace.iter().map(|(at, entry)| {
            let at = at.as_millis();
            match entry {
                Entry::Act(act) => format!("{at} # {act}\n"),
                Entry::Sent(frame) => format!("{at} > {frame}\n"),
                Entry::Got(frame) => format!("{at} < {frame}\n"),
            }
        });
        let broken = self.broken.iter().map(|law| format!("broke {law}\n"));
        let closed = self.closed.map(|code| format!("closed {code}\n"));
        let invalid = self.invalid.as_ref().map(|why| format!("invalid {why}\n"));
        lines.chain(closed).chain(broken).chain(invalid).collect()
    }

    /// The call `text` describes. An entry without a time came with the one before it.
    ///
    /// # Errors
    /// When a line is none that [`Call::to_text`] writes.
    pub fn from_text(text: &str) -> Result<Self> {
        let (mut call, mut at) = (Self::default(), Duration::ZERO);
        for line in text.lines() {
            let timed = line.split_once(' ');
            let timed = timed.and_then(|(at, rest)| Some((at.parse().ok()?, rest)));
            let entry = timed.map_or(line, |(ms, rest)| {
                at = Duration::from_millis(ms);
                rest
            });
            let mut push = |entry| call.trace.push((at, entry));
            match entry.split_once(' ') {
                Some(("#", act)) => push(Entry::Act(act.to_owned())),
                Some((">", frame)) => push(Entry::Sent(serde_json::from_str(frame)?)),
                Some(("<", frame)) => push(Entry::Got(serde_json::from_str(frame)?)),
                Some(("closed", code)) => call.closed = Some(code.parse()?),
                Some(("broke", law)) => call.broken.push(law.to_owned()),
                Some(("invalid", why)) => call.invalid = Some(why.to_owned()),
                _ => bail!("a call has no line {line:?}"),
            }
        }
        Ok(call)
    }
}
