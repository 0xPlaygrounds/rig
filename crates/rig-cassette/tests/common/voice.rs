//! The voice cell every live provider records: a spoken question that gets a
//! long answer, a second question spoken over that answer, one tool call,
//! its result, the answer to it, and an orderly close. One driver runs it on
//! any [`LiveMachine`] on a [`LiveSocket`]; the microphone is a committed synthetic clip.

use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use crate::live_calls::call::{Application, asked, drive, follow};
use crate::live_calls::scenes::{Act, Caller, Clip, FRAME, Step};
use futures::{FutureExt, SinkExt, StreamExt};
use rig::calls::{Calls, End};
use rig::completion::ToolDefinition;
use rig::http_client::{NoBody, Request};
use rig::kit::call::{Asked, Fact, Timeline};
use rig::link::socket::Sockets;
use rig::live::{
    CallEnd, LiveControl, LiveEvent, LiveMachine, LiveMedia, LiveSetup, LiveSocket, LiveWire,
    ReplyStatus,
};
use rig::session::{Clock, LinkSession};
use rig::ws_client::{ConnectOptions, Frame, WebSocket, WebSocketClientExt};
use rig_cassette::http::link::{Like, LinkRules, Links};
use rig_cassette::http::{CassetteError, LinkFault, ProviderCassette};
use serde::Deserialize;
use serde_json::{Value, json};

/// How much of the first reply has come when the person speaks over it.
pub const CAME: Step = Step::Came(Duration::from_millis(800));

/// How much of it they heard, on a wire that brings sound faster than it plays and is
/// told where a cut reply was heard to.
pub const HEARD: Step = Step::Heard(Duration::from_millis(800));

/// The longest the scene lasts.
const DEADLINE: Duration = Duration::from_secs(90);

fn clips() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/clips")
}

/// The clip `name`, at 8 kHz.
fn clip(name: &str) -> Clip {
    let file = std::fs::read(clips().join(format!("{name}.wav"))).expect("the clip");
    Clip::wav(&file, 8_000)
}

/// The scene: a question that gets a long answer, a second one spoken over it, the
/// cut of that answer, a tool call answered at once, the reply to the result, and
/// the close. The person speaks at `rate`, and asks the second question `again`
/// where no call comes. They interrupt after the step `barge`.
fn scene(rate: u32, barge: Step, cut_at_barge: bool, again: bool) -> Caller {
    let second = clip("paris_weather").at(rate);
    // Just short of five seconds: the next frame of the microphone is the clip's.
    let again = again.then(|| (second.clone(), Duration::from_millis(4_850), 2));
    let once_heard = !cut_at_barge;
    Caller::new([
        Step::Say(clip("sea_story").at(rate)),
        barge,
        Step::Say(second),
        Step::Cut { once_heard },
        Step::Called { again },
        Step::Return(json!({"celsius": 18, "sky": "clear"}).to_string()),
        Step::Answered,
        Step::Close,
    ])
}

/// What the cell's session is set up with, on any provider.
pub fn setup(model: &str) -> LiveSetup {
    let city =
        json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]});
    let name = "get_weather".try_into().expect("a tool name");
    let instructions = "When asked for a story, tell a long one. Answer any other question in one short \
        sentence. For any question about the weather, call get_weather, and say what it answers.";
    LiveSetup {
        model: model.to_owned(),
        instructions: instructions.to_owned(),
        voice: None,
        tools: vec![ToolDefinition::new(
            name,
            "The weather in a city right now.",
            city,
        )],
        extra: None,
        ..LiveSetup::default()
    }
}

/// [`setup`] for a cell whose replies are played out in real time: the
/// answer to the tool's result is the last thing said.
pub fn setup_for_a_call(model: &str) -> LiveSetup {
    let mut setup = setup(model);
    setup.instructions += " Once you have said the weather, stop: never go back to the story.";
    setup
}

/// What the scenario gave: the timeline of each session, and what is on none.
#[derive(Debug, Default)]
pub struct Told {
    /// The call's own, and the attached one's.
    pub calls: Vec<Timeline>,
    /// On a call: the frames of the track handed to the machine.
    pub handed: u64,
    /// Chunks of the cut reply that came after the cut and were held back.
    pub held: u64,
}

impl Told {
    /// What the call's own session told.
    fn events(&self) -> impl Iterator<Item = &LiveEvent<()>> {
        let own = self.calls.first().into_iter().flat_map(|call| &call.0);
        own.filter_map(|(_, fact)| match fact {
            Fact::Told(event) => Some(event),
            _ => None,
        })
    }

    pub fn session(&self) -> Option<&str> {
        self.events().find_map(|event| match event {
            LiveEvent::Ready { session, .. } => session.as_deref(),
            _ => None,
        })
    }

    /// The words of `reply`, or of the person: a piece adds to its item's, and a
    /// whole transcript replaces them.
    fn words(&self, of: Option<u64>) -> String {
        let mut parts: Vec<((&Option<String>, &Option<u64>), String)> = Vec::new();
        for event in self.events() {
            let (reply, key, text, done) = match event {
                LiveEvent::Heard {
                    item,
                    content_index,
                    text,
                    done,
                } => (None, (item, content_index), text, *done),
                LiveEvent::Said {
                    reply,
                    item,
                    content_index,
                    text,
                    done,
                } => (Some(*reply), (item, content_index), text, *done),
                _ => continue,
            };
            if reply != of {
                continue;
            }
            match parts.iter_mut().find(|(at, _)| *at == key) {
                Some((_, words)) if done => text.clone_into(words),
                Some((_, words)) => words.push_str(text),
                None => parts.push((key, text.clone())),
            }
        }
        parts.into_iter().map(|(_, words)| words).collect()
    }

    /// How each reply ended, in order.
    fn ends(&self) -> Vec<(u64, ReplyStatus)> {
        let ends = self.events().filter_map(|event| match event {
            LiveEvent::ReplyEnded { reply, status, .. } => Some((*reply, status.clone())),
            _ => None,
        });
        ends.collect()
    }

    /// The chunks of audio told, of one reply or of all.
    pub fn placed(&self, of: Option<u64>) -> u64 {
        let chunk = |event: &&LiveEvent<()>| match event {
            LiveEvent::Audio(chunk) => of.is_none_or(|reply| reply == chunk.reply),
            _ => false,
        };
        self.events().filter(chunk).count() as u64
    }

    /// How often the provider reported the person speaking.
    pub fn person_started(&self) -> usize {
        let started = |event: &&LiveEvent<()>| matches!(event, LiveEvent::PersonStarted { .. });
        self.events().filter(started).count()
    }

    /// The reply the provider said it cut, and where.
    pub fn truncated(&self) -> Option<(u64, Duration)> {
        self.events().find_map(|event| match event {
            LiveEvent::Truncated { reply, played } => Some((*reply, *played)),
            _ => None,
        })
    }

    /// The reason the provider gave when it ended the session itself.
    pub fn ended(&self) -> Option<&str> {
        self.events().find_map(|event| match event {
            LiveEvent::Ended(reason) => Some(reason.as_str()),
            _ => None,
        })
    }
}

/// Run the [`scene`] on `machine` over the cassette's links, and return what
/// the session told. `held` reads the machine's count of held-back audio.
///
/// The microphone sends one frame every 100 ms from the moment the session is
/// ready. The person interrupts after `barge`. The first reply is cut when the provider reports the person, or, with
/// `cut_at_barge`, when the second question starts. The session's sockets are
/// `backend`: the links' own, or ones made wrong on purpose.
pub async fn two_turns_a_cut_and_a_tool<M>(
    machine: M,
    dial: Request<NoBody>,
    (links, backend): (&Links, impl WebSocketClientExt),
    (barge, cut_at_barge): (Step, bool),
    held: fn(&M) -> u64,
) -> Told
where
    M: LiveMachine<Link = LiveSocket>,
    M::NativeControl: std::fmt::Debug,
{
    let clock = links.clone();
    let rate = machine.input_format().rate();
    let mut caller = scene(rate, barge, cut_at_barge, false);
    let mut session = LinkSession::open(machine, &Sockets::new(backend), dial);
    let limits = (rate, DEADLINE);
    let over = drive(&mut session, &mut caller, &mut Plain, &clock, limits).await;
    // A failure names its step only: the record command keeps this output.
    assert!(matches!(over, Ok(true)), "the scenario did not end");
    let failed = |(_, fact): &(Duration, Fact)| matches!(fact, Fact::Over(Some(_)));
    assert!(!caller.timeline.0.iter().any(failed), "the session failed");
    Told {
        calls: vec![caller.timeline],
        handed: 0,
        held: held(session.machine()),
    }
}

/// An application that asks for nothing of its own.
struct Plain;

impl<N> Application<N> for Plain {}

/// What every provider's cell holds of the scenario, beside the laws of any call.
pub fn assert_two_turns_a_cut_and_a_tool(told: &Told) {
    assert_two_turns_a_cut_and_a_tool_but(told, &[]);
}

/// The same of a call that broke the laws `broken`, and no others. The cell says how
/// the provider came to break them.
pub fn assert_two_turns_a_cut_and_a_tool_but(told: &Told, broken: &[&str]) {
    let judged = told.calls.iter().flat_map(Timeline::judge);
    let found: Vec<_> = judged.filter(|(_, verdict)| verdict.is_broken()).collect();
    let laws: Vec<_> = found.iter().map(|(law, _)| law.id).collect();
    let why: Vec<_> = found.iter().map(|(law, why)| (law.says, why)).collect();
    assert_eq!(laws, broken, "{why:?}");
    let facts = || {
        told.calls
            .iter()
            .flat_map(|call| &call.0)
            .map(|(_, fact)| fact)
    };
    let count = |is: fn(&Fact) -> bool| facts().filter(|fact| is(fact)).count();
    let refused = count(|fact| {
        matches!(
            fact,
            Fact::Told(LiveEvent::Error(_) | LiveEvent::Refused { .. })
        )
    });
    assert_eq!(refused, 0, "the provider told an error");
    assert_eq!(
        count(|fact| matches!(fact, Fact::Asked(_, Asked::ToolResult(..)))),
        1,
        "one tool call was answered"
    );
    let queued = |fact: &Fact| {
        matches!(
            fact,
            Fact::Told(LiveEvent::ToolCallEnded {
                end: CallEnd::Queued,
                ..
            })
        )
    };
    assert_eq!(count(queued), 1, "its answer was queued");
    let ends = told.ends();
    assert_eq!(
        ends.first(),
        Some(&(1, ReplyStatus::Cut)),
        "the first reply was cut"
    );
    assert!(told.placed(Some(1)) > 0, "some of it came before the cut");
    let answer = ends
        .iter()
        .rev()
        .find(|(_, end)| *end == ReplyStatus::Completed);
    let answer = answer.expect("a reply said to its end").0;
    assert!(
        answer > 1 && told.placed(Some(answer)) > 0,
        "a later reply has audio"
    );
    let said = told.words(Some(answer)).to_lowercase();
    assert!(
        said.contains("18") || said.contains("eighteen"),
        "the answer says what the tool gave"
    );
    assert!(
        told.words(None).to_lowercase().contains("paris"),
        "the second question was heard"
    );
}

/// Whether a voice message that is kept whole may be: it holds no string
/// under a key named `audio` or `data`, and nothing under a key that names
/// a handle, a secret, or a part of a session description.
pub fn kept_whole(message: &Value) -> bool {
    let named =
        |key: &str, words: [&str; 4]| words.iter().any(|word| key.to_lowercase().contains(word));
    // A model's `system_fingerprint` is no certificate's.
    let described = |key: &str| matches!(key, "sdp" | "fingerprint" | "fingerprints");
    match message {
        Value::Array(items) => items.iter().all(kept_whole),
        Value::Object(fields) => fields.iter().all(|(key, value)| {
            let payload = matches!(key.as_str(), "audio" | "data") && value.is_string();
            let credential =
                named(key, ["handle", "secret", "candidate", "ufrag"]) || described(key);
            let credential = credential && !value.is_null();
            !payload && !credential && kept_whole(value)
        }),
        _ => true,
    }
}

/// How a session is made wrong: counted in its text sends, from 0.
#[derive(Clone, Copy, Debug)]
pub enum Fault {
    /// Right after `.0` sends it makes one more, before it read anything new.
    Hasty(usize),
    /// It makes `.0` sends and then no other, and goes on reading.
    Mute(usize),
}

/// A session's sockets, made wrong by a [`Fault`]. It counts what the session read.
#[derive(Clone)]
pub struct Wrong {
    backend: Links,
    fault: Fault,
    reads: Arc<AtomicUsize>,
    /// Which of the session's dials is made wrong, from 0, and how many it
    /// made. A track's dial is not counted: a track is never made wrong.
    link: usize,
    dials: Arc<AtomicUsize>,
}

impl WebSocketClientExt for Wrong {
    async fn connect(
        &self,
        request: Request<NoBody>,
        options: ConnectOptions,
    ) -> Result<WebSocket, rig::http_client::Error> {
        let query = request.uri().query().unwrap_or_default();
        let track = query.starts_with("track=");
        let mut socket = self.backend.connect(request, options).await?;
        if track || self.dials.fetch_add(1, Ordering::SeqCst) != self.link {
            return Ok(socket);
        }
        let (fault, reads, mut made) = (self.fault, self.reads.clone(), 0);
        let extra = || Frame::Text("{}".to_owned());
        if matches!(fault, Fault::Hasty(0)) {
            // The replay keeps why it refused this send; the session goes on to meet it.
            let _refused = socket.sink.send(extra()).await;
        }
        let sink = socket.sink.with_flat_map(move |frame| {
            made += 1;
            let sent = match fault {
                Fault::Hasty(after) if made == after => vec![frame, extra()],
                Fault::Mute(after) if made > after => Vec::new(),
                Fault::Hasty(_) | Fault::Mute(_) => vec![frame],
            };
            futures::stream::iter(sent.into_iter().map(Ok))
        });
        let stream = socket.stream.inspect(move |_| {
            reads.fetch_add(1, Ordering::SeqCst);
        });
        Ok(WebSocket {
            sink: Box::pin(sink),
            stream: Box::pin(stream),
            ..socket
        })
    }
}

/// Run `session` on sockets made wrong by `fault` over a replayed fixture.
/// Returns how many messages it read, and what the replay failed with.
pub async fn wrong<S: Future>(
    replay: (ProviderCassette, Links),
    fault: Fault,
    session: impl FnOnce(Wrong) -> S,
) -> (usize, Option<CassetteError>) {
    wrong_on(0, replay, fault, session).await
}

/// Whether a replay ended as it must for `fault` on the link that
/// `interaction` holds, given what [`wrong`] returned: a hasty send is
/// refused on that link's own tape, and a mute session fails the replay
/// after the wrong link read something. No track is ever made wrong.
pub fn refused_on(
    interaction: usize,
    fault: Fault,
    (read, failed): &(usize, Option<CassetteError>),
) -> bool {
    use LinkFault::{Early, Mismatch, Unexpected};
    let failed = failed.as_ref().map(|failed| match failed {
        CassetteError::Link { fault, .. } => Some(fault),
        _ => None,
    });
    match (fault, failed) {
        (Fault::Hasty(_), Some(Some(Mismatch { at, .. } | Early { at, .. }))) => {
            at.interaction == interaction
        }
        (
            Fault::Hasty(_),
            Some(Some(Unexpected {
                interaction: at, ..
            })),
        ) => *at == interaction,
        (Fault::Mute(_), Some(_)) => *read > 0,
        _ => false,
    }
}

/// [`wrong`] for the session's dial number `link`, from 0, tracks not
/// counted: the messages that link read.
pub async fn wrong_on<S: Future>(
    link: usize,
    (cassette, links): (ProviderCassette, Links),
    fault: Fault,
    session: impl FnOnce(Wrong) -> S,
) -> (usize, Option<CassetteError>) {
    let (backend, reads) = (links.clone(), Arc::default());
    let wrong = Wrong {
        backend,
        fault,
        reads: Arc::clone(&reads),
        link,
        dials: Arc::default(),
    };
    // The wrong session fails or never ends: what the replay kept is what is asked.
    let _failed = AssertUnwindSafe(links.try_drive(session(wrong)))
        .catch_unwind()
        .await;
    (
        reads.load(Ordering::SeqCst),
        cassette.try_finish().await.err(),
    )
}

/// Pin the causes and needs of `rules` on the committed tape of the link
/// that interaction `tape` of `provider`'s `scenario` holds, each by a
/// session made wrong for it on that link, which `run` replays.
///
/// A send that is a cause is not made, nor any after it: the session reads
/// nothing recorded after that send. A send that needs an event is made
/// before that event was read: the replay fails with `LinkFault::Early`, at that
/// send and naming that event. Returns each cause and need as `pinned`, or
/// as `unpinned` where the tape cannot pin it: a cause with no event
/// recorded right after it, and a need whose event was never recorded
/// between two sends.
pub async fn pin_causes_and_needs<R: Future<Output = (usize, Option<CassetteError>)>>(
    (provider, scenario, tape): (&str, &str, usize),
    rules: LinkRules,
    run: impl Fn(Fault) -> R,
) -> Vec<String> {
    let path = rig_test_support::cassettes::cassette_path(provider, scenario);
    let fixture = std::fs::read_to_string(path).expect("the fixture");
    let mut links = serde_yaml::Deserializer::from_str(&fixture).map(Value::deserialize);
    let (link, fixture) = (tape, links.nth(tape).expect("the link").expect("YAML"));
    let tape = fixture.pointer("/then/link/tape").and_then(Value::as_array);
    let entry = |entry: &Value| {
        let text = entry.get("text").and_then(Value::as_str);
        let json = text.and_then(|text| serde_json::from_str::<Value>(text).ok());
        (entry.get("dir") == Some(&json!("up")), json)
    };
    let tape: Vec<_> = tape.expect("a tape").iter().map(entry).collect();
    let is = |like: &Like, values: &[&str], at: usize, up: bool| {
        let json = tape.get(at).filter(|entry| entry.0 == up);
        let value = json.and_then(|entry| entry.1.as_ref()?.pointer(like.pointer));
        match values.is_empty() {
            true => value.is_some(),
            false => value
                .and_then(Value::as_str)
                .is_some_and(|value| values.contains(&value)),
        }
    };
    let ups = |before: usize| tape.iter().take(before).filter(|entry| entry.0).count();
    let mut pins = Vec::new();
    for cause in rules.causes {
        // Each kind a cause lists is one cause; a cause that lists none is one.
        let kinds: Vec<&[&str]> = match cause.values.is_empty() {
            true => vec![&[]],
            false => cause.values.chunks(1).collect(),
        };
        for kind in kinds {
            let followed = |at: &usize| tape.get(at + 1).is_some_and(|next| !next.0);
            let sent = (0..tape.len()).filter(|at| is(cause, kind, *at, true));
            let Some(at) = sent.into_iter().find(followed) else {
                pins.push(format!("unpinned cause {}{kind:?}", cause.pointer));
                continue;
            };
            // The `open` is the dial's: what the session reads comes after it.
            let (read, _) = run(Fault::Mute(ups(at))).await;
            assert_eq!(
                read,
                at - ups(at) - 1,
                "{}{kind:?}: muted at entry {at}",
                cause.pointer
            );
            pins.push(format!("pinned cause {}{kind:?}", cause.pointer));
        }
    }
    for (send, event) in rules.needs {
        let pinned = (0..tape.len()).filter(|at| is(send, send.values, *at, true));
        let pinned = pinned.into_iter().find_map(|at| {
            let needs = (0..at)
                .rev()
                .find(|before| is(event, event.values, *before, false))?;
            let between =
                (needs..at).all(|between| tape.get(between).is_some_and(|entry| !entry.0));
            between.then_some((at, needs))
        });
        let Some((at, needs)) = pinned else {
            pins.push(format!("unpinned need {}{:?}", send.pointer, send.values));
            continue;
        };
        let (_, fault) = run(Fault::Hasty(ups(at))).await;
        assert!(
            matches!(&fault, Some(CassetteError::Link { fault: LinkFault::Early { at: sent, needs: read, .. }, .. })
                if (sent.interaction, sent.entry, read.entry) == (link, at, needs)),
            "{}{:?} at entry {at} needs entry {needs}: {fault:?}",
            send.pointer,
            send.values
        );
        pins.push(format!("pinned need {}{:?}", send.pointer, send.values));
    }
    pins
}

/// Ask `session` for `cmd`, on its timeline too.
fn ask<M>(
    session: &mut LinkSession<M>,
    call: &mut Timeline,
    now: Duration,
    cmd: LiveControl<M::NativeControl>,
) where
    M: LiveMachine,
    M::Link: LiveWire,
    M::NativeControl: std::fmt::Debug,
{
    let what = Asked::of(&cmd);
    let Ok(std::ops::ControlFlow::Continue(id)) = session.control(now, cmd) else {
        panic!("a request was refused");
    };
    call.asked(now, id, what);
}

/// Whether a turn ended its session. A failure names its step only: the
/// record command keeps this output.
fn said(turned: Result<std::ops::ControlFlow<()>, rig::ProviderError>, step: &str) -> bool {
    turned.unwrap_or_else(|_| panic!("{step}")).is_break()
}

/// Do what the record of the session that owns the calls says: the attached one, if there is
/// one, or else the call's own, unless that is `over`.
fn goes_on<M: LiveMachine, S: LiveMachine>(
    own: (&mut LinkSession<M>, &mut Timeline, &mut Calls),
    over: bool,
    beside: (&mut Option<LinkSession<S>>, &mut Timeline, &mut Calls),
    now: Duration,
) {
    let told = match beside {
        (Some(side), timeline, calls) => follow(side, timeline, calls, now),
        _ if over => Ok(()),
        _ => follow(own.0, own.1, own.2, now),
    };
    assert!(told.is_ok(), "a result was refused");
}

/// The scenario of [`two_turns_a_cut_and_a_tool`] on a peer connection:
/// `machine` on the data channel of `call`, the microphone on the track
/// this side sends on, five frames of 20 ms every 100 ms, and each frame
/// read from the other track handed to the machine, which places it.
///
/// `attached` is a session on a socket attached to the call, opened once
/// the call is ready with the id its answer came with. Where there is one
/// it answers the tool call, and the call's own session does not; each has a
/// record of its calls, which says when a result goes. It is
/// closed first, and the call once it ended. The reply is cut when the
/// provider reports the person, or, with `cut_at_barge`, when the second
/// clip starts. A second question that gets no tool call within five
/// seconds of its end is asked again, twice at most: a provider that
/// speaks may not hear what is said over it. Every session is turned until
/// all are over.
pub async fn two_turns_a_cut_and_a_tool_on_a_call<M, S>(
    machine: M,
    call: crate::peer::Call,
    links: &Links,
    attach: impl FnOnce(Option<&str>) -> Option<LinkSession<S>>,
    cut_at_barge: bool,
    held: fn(&M) -> u64,
) -> Told
where
    M: LiveMachine<Link = rig::live::LiveChannel>,
    M::NativeControl: std::fmt::Debug,
    S: LiveMachine,
    S::NativeControl: std::fmt::Debug,
    S::Link: LiveWire,
{
    use rig::rig_webrtc::g711::Law;
    use rig::rig_webrtc::{Audio, Codec, Microphone, Speaker};
    use std::task::Poll;
    const SAMPLES: usize = 160;
    let clock = links.clone();
    let mut caller = scene(8_000, CAME, cut_at_barge, true);
    let id = call.id;
    let mut control = LinkSession::new(machine, call.channel);
    let mut mic = LinkSession::new(Microphone, call.publish);
    let mut speaker = LinkSession::new(Speaker::default(), call.subscribe);
    let (mut attach, mut side) = (Some(attach), None::<LinkSession<S>>);
    let (mut beside, mut handed) = (Timeline::default(), 0);
    let mut calls = Calls::new(control.machine().capabilities().habits);
    let mut side_calls = Calls::default();
    let (mut next_frame, mut sent) = (None::<Duration>, 0_u64);
    // The scene closed the call, and the call's own session was told so.
    let (mut closing, mut closed) = (false, false);
    // Which sessions are over: the channel's, the two tracks'.
    let mut over = [false; 3];
    while over != [true; 3] {
        // A sent track that is over takes no frame: only the deadline is waited for then.
        let due = next_frame.filter(|_| !over[1]);
        let mut tick = clock.wait_until(due.unwrap_or(DEADLINE));
        // The frame that is due goes first, then every session is polled:
        // while recording, whichever is polled drives the connection.
        let (events, heard) = std::future::poll_fn(|cx| {
            if tick.as_mut().poll(cx).is_ready() {
                return Poll::Ready((Vec::new(), Vec::new()));
            }
            let mut events = Vec::new();
            if !over[0]
                && let Poll::Ready(turned) = control.poll_turn(cx, &clock)
            {
                over[0] = said(turned, "the channel's session failed");
                events.extend(
                    std::iter::from_fn(|| control.event())
                        .map(|event| (false, event.into_common())),
                );
                return Poll::Ready((events, Vec::new()));
            }
            if let Some(Poll::Ready(turned)) = side.as_mut().map(|side| side.poll_turn(cx, &clock))
            {
                let ended = said(turned, "the attached session failed");
                let attached = side.as_mut().expect("polled");
                events.extend(
                    std::iter::from_fn(|| attached.event())
                        .map(|event| (true, event.into_common())),
                );
                if ended {
                    side = None;
                }
                return Poll::Ready((events, Vec::new()));
            }
            if !over[2]
                && let Poll::Ready(turned) = speaker.poll_turn(cx, &clock)
            {
                over[2] = said(turned, "the read track's session failed");
                return Poll::Ready((events, std::iter::from_fn(|| speaker.event()).collect()));
            }
            if !over[1]
                && let Poll::Ready(turned) = mic.poll_turn(cx, &clock)
            {
                over[1] = said(turned, "the sent track's session failed");
                return Poll::Ready((events, Vec::new()));
            }
            Poll::Pending
        })
        .await;
        let now = clock.now();
        assert!(now < DEADLINE, "the scenario did not end");
        if next_frame.is_some_and(|at| now >= at) && !over[1] {
            let frame = caller.microphone(now).unwrap_or_default();
            let mut frames = frame.chunks(SAMPLES);
            for _ in 0..crate::peer::RUN {
                let frame = Law::Mu.encode(frames.next().unwrap_or(&[0; SAMPLES]));
                let asked = mic.command(now, Audio::new(Codec::Pcmu, sent, frame));
                assert!(asked.is_ok(), "a microphone frame was refused");
                sent += SAMPLES as u64;
            }
            next_frame = next_frame.map(|at| at + FRAME);
        }
        for frame in heard.into_iter().filter(|_| !over[0]) {
            let law = Law::of(frame.codec).expect("G.711");
            let pcm: Vec<u8> = law
                .decode(&frame.data)
                .into_iter()
                .flat_map(i16::to_le_bytes)
                .collect();
            let asked = control.media(now, LiveMedia::Track(pcm.into()));
            assert!(asked.is_ok(), "a track frame was refused");
            handed += 1;
        }
        // The attached session ends first, where there is one.
        if closing && side.is_none() && !std::mem::replace(&mut closed, true) {
            ask(&mut control, &mut caller.timeline, now, LiveControl::Close);
        }
        let placed_now: Vec<_> = std::iter::from_fn(|| control.event())
            .map(|event| (false, event.into_common()))
            .collect();
        for (attached, event) in events.into_iter().chain(placed_now) {
            // One owner answers the tool: the attached session, once there is one.
            let tool = matches!(event, LiveEvent::ToolCall { .. });
            let record = if attached {
                &mut side_calls
            } else {
                &mut calls
            };
            record.hears(now, &event);
            if attached || side.is_none() {
                asked(record, now, &event);
            }
            match (attached, tool && side.is_some()) {
                (true, owns) => {
                    if owns {
                        caller.learns(now, &event);
                    }
                    beside.told(now, event);
                }
                (false, true) => caller.timeline.told(now, event),
                (false, false) => {
                    if matches!(event, LiveEvent::Ready { .. }) {
                        next_frame = Some(now + FRAME);
                        side = attach.take().and_then(|attach| attach(id.as_deref()));
                        if let Some(side) = &side {
                            side_calls = Calls::new(side.machine().capabilities().habits);
                        }
                    }
                    caller.told(now, event);
                }
            }
            // A tool runs before it has a result.
            let own = (&mut control, &mut caller.timeline, &mut calls);
            goes_on(own, over[0], (&mut side, &mut beside, &mut side_calls), now);
            while let Some(act) = caller.next(now) {
                closing |= act == Act::Close;
                if let Act::Return {
                    reply,
                    call,
                    output,
                } = act
                {
                    let owner = side.as_ref().map_or(&mut calls, |_| &mut side_calls);
                    let id = owner.made_by(reply, &call).expect("a call on the record");
                    let ended = owner.ended(now, id, End::Done(output));
                    assert!(ended.is_ok(), "a result of a call that did not run");
                    continue;
                }
                match (&mut side, &act) {
                    (Some(side), Act::Close) => {
                        let command = act.control().expect("a command");
                        ask(side, &mut beside, now, command);
                    }
                    // The call's own session is closed above.
                    (None, Act::Close) => {}
                    _ => {
                        if let Some(command) = act.control() {
                            ask(&mut control, &mut caller.timeline, now, command);
                        }
                    }
                }
            }
            next_frame = next_frame.filter(|_| caller.listens());
        }
        let own = (&mut control, &mut caller.timeline, &mut calls);
        goes_on(own, over[0], (&mut side, &mut beside, &mut side_calls), now);
    }
    let mut told = vec![caller.timeline, beside];
    told.retain(|call| !call.0.is_empty());
    for call in &mut told {
        call.over(clock.now(), None);
    }
    Told {
        calls: told,
        handed,
        held: held(control.machine()),
    }
}

/// Words that come late replace those of their own reply, item and part, and no others.
#[test]
fn a_late_final_replaces_only_its_own_reply_item_and_part() {
    let mut call = Timeline::default();
    let mut says = |reply, item: &str, part, text: &str, done| {
        let event = LiveEvent::Said {
            reply,
            item: Some(item.to_owned()),
            content_index: Some(part),
            text: text.to_owned(),
            done,
        };
        call.told(Duration::ZERO, event);
        let calls = vec![call.clone()];
        let told = Told {
            calls,
            ..Told::default()
        };
        (told.words(Some(1)), told.words(Some(2)))
    };
    says(1, "a", 0, "he", false);
    says(1, "a", 0, "lo", false);
    says(1, "a", 1, "!", false);
    assert_eq!(says(1, "b", 0, " Bye", false).0, "helo! Bye");
    says(2, "a", 0, "next", false);
    for _ in 0..2 {
        assert_eq!(says(1, "a", 0, "hello", true).0, "hello! Bye");
    }
    let (first, second) = says(1, "a", 1, "", true);
    assert_eq!((first.as_str(), second.as_str()), ("hello Bye", "next"));
}
