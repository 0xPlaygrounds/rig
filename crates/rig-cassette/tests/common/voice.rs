//! The voice cell every live provider records: a spoken question that gets a
//! long answer, a second question spoken over that answer, one tool call,
//! its result, the answer to it, and an orderly close. One driver runs it on
//! any [`Voice`] machine; the microphone is a committed synthetic clip.

use std::collections::VecDeque;
use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::path::PathBuf;
use std::pin::pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use futures::future::{Either, select};
use futures::{FutureExt, SinkExt, StreamExt};
use rig::completion::ToolDefinition;
use rig::http_client::{NoBody, Request};
use rig::link::socket::Sockets;
use rig::link::{Ordered, Protocol};
use rig::live::{
    CallClosed, CallEnd, LiveControl, LiveEvent, LiveLane, LiveMachine, LiveMedia, LiveSetup,
    LiveWire, ReplyStatus, Voice,
};
use rig::session::{Clock, LinkSession};
use rig::ws_client::{ConnectOptions, Frame, WebSocket, WebSocketClientExt};
use rig_cassette::http::link::{Like, LinkRules, Links};
use rig_cassette::http::{CassetteError, LinkFault, ProviderCassette};
use serde::Deserialize;
use serde_json::{Value, json};

/// The microphone's frame: 100 ms.
const FRAME: Duration = Duration::from_millis(100);

/// How much of the first reply the person is taken to have heard at the cut.
const HEARD: Duration = Duration::from_millis(600);

/// How much of the first reply has come when the person speaks over it.
const BARGE: Duration = Duration::from_millis(800);

fn clips() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/clips")
}

/// The samples of the clip `name`, at 8 kHz.
fn clip(name: &str) -> Vec<i16> {
    let file = std::fs::read(clips().join(format!("{name}.wav"))).expect("the clip");
    let samples = file.get(44..).expect("a header").chunks_exact(2);
    samples
        .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
        .collect()
}

/// `samples` at `factor` times their rate, each gap filled along a straight line.
fn upsampled(samples: &[i16], factor: i32) -> Vec<u8> {
    let next = samples.iter().skip(1).chain(samples.last());
    let steps = samples.iter().zip(next).flat_map(|(from, to)| {
        let (from, to) = (i32::from(*from), i32::from(*to));
        (0..factor).map(move |step| (from + (to - from) * step / factor) as i16)
    });
    steps.flat_map(i16::to_le_bytes).collect()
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

// Reply (None for the person), item and content index, in first-seen order.
/// What the scenario gave.
#[derive(Debug, Default)]
pub struct Told {
    pub session: Option<String>,
    pub model: String,
    /// What the provider heard the person say.
    pub heard: String,
    parts: Vec<((Option<u64>, Option<String>, Option<u64>), String)>,
    /// Each reply by its number: how it ended, the bytes of audio emitted
    /// for it, and what it said.
    pub replies: Vec<(u64, Option<ReplyStatus>, usize, String)>,
    pub tool_calls: Vec<(String, String)>,
    answered_calls: Vec<(u64, String)>,
    queued_calls: Vec<(u64, String)>,
    /// The provider reported the person speaking.
    pub person_started: usize,
    pub truncated: Option<Duration>,
    /// The reply the provider said it cut.
    pub truncated_of: Option<u64>,
    /// The replies that began and have not ended, and the chunks of audio
    /// emitted for any other.
    pub live: Vec<u64>,
    pub astray: usize,
    /// On a call: the frames handed to the machine, and the chunks it placed.
    pub handed: u64,
    pub placed: u64,
    /// Chunks of the cut reply that came after the cut and were held back.
    pub held: u64,
    /// Chunks of the first reply that were emitted after its cut was asked.
    pub after_cut: usize,
    /// The reason the provider gave when it ended the session itself.
    pub ended: Option<String>,
    /// Every chunk of a reply began where the one before it ended.
    pub contiguous: bool,
    pub errors: Vec<String>,
}

impl Told {
    fn reply(&mut self, reply: u64) -> &mut (u64, Option<ReplyStatus>, usize, String) {
        if !self.replies.iter().any(|(number, ..)| *number == reply) {
            self.replies.push((reply, None, 0, String::new()));
        }
        let at = self
            .replies
            .iter()
            .position(|(number, ..)| *number == reply);
        &mut self.replies[at.expect("just pushed")]
    }

    /// A piece adds to its item's words; a whole transcript replaces them.
    fn words(&mut self, key: (Option<u64>, Option<String>, Option<u64>), text: &str, done: bool) {
        let reply = key.0;
        match self.parts.iter_mut().find(|(at, _)| *at == key) {
            Some((_, words)) if done => text.clone_into(words),
            Some((_, words)) => words.push_str(text),
            None => self.parts.push((key, text.to_owned())),
        }
        let transcript = self
            .parts
            .iter()
            .filter(|(at, _)| at.0 == reply)
            .map(|(_, words)| words.as_str())
            .collect();
        match reply {
            Some(reply) => self.reply(reply).3 = transcript,
            None => self.heard = transcript,
        }
    }

    /// A chunk of `reply`'s audio was emitted.
    fn audio(&mut self, reply: u64, bytes: usize) {
        self.astray += usize::from(!self.live.contains(&reply));
        self.placed += 1;
        self.reply(reply).2 += bytes;
    }

    /// `reply` began.
    fn began(&mut self, reply: u64) {
        self.live.push(reply);
        let _row = self.reply(reply);
    }

    /// The reply that answered the tool's result: the last one said to its end.
    pub fn answer(&self) -> Option<&(u64, Option<ReplyStatus>, usize, String)> {
        let said = |reply: &&(u64, Option<ReplyStatus>, usize, String)| {
            reply.1 == Some(ReplyStatus::Completed)
        };
        self.replies.iter().rev().find(said)
    }
}

/// Run the scenario on `machine` over the cassette's links, and return what
/// the session told. `held` reads the machine's count of held-back audio.
///
/// The microphone sends one frame every 100 ms from the moment the session
/// is ready: the first clip, silence, the second clip once 800 ms of the
/// first reply has come, then silence. The reply is cut when the provider
/// reports the person, or, with `cut_at_barge`, when the second clip
/// starts. The tool call is answered at once, and the session is closed when
/// a reply after the tool's result was said to its end. The session's
/// sockets are `backend`: the links' own, or ones made wrong on purpose.
pub async fn two_turns_a_cut_and_a_tool<M>(
    machine: M,
    dial: <M::Link as Protocol>::Dial,
    (links, backend): (&Links, impl WebSocketClientExt),
    cut_at_barge: bool,
    held: fn(&M) -> u64,
) -> Told
where
    M: Voice,
    M::Link: Protocol<
            Dial = rig::http_client::Request<rig::http_client::NoBody>,
            Up = String,
            Down = String,
            Lane = LiveLane,
            Mode = Ordered,
        >,
{
    let clock = links.clone();
    let input_rate = machine.input_format().rate();
    let factor = i32::try_from(input_rate / 8_000).expect("a small factor");
    let frame = (input_rate as usize / 10) * 2;
    let frames = |name: &str| -> VecDeque<Vec<u8>> {
        let audio = upsampled(&clip(name), factor);
        audio.chunks(frame).map(<[u8]>::to_vec).collect()
    };
    let mut session = LinkSession::open(machine, &Sockets::new(backend), dial);
    let mut told = Told {
        contiguous: true,
        ..Told::default()
    };
    let (mut microphone, mut next_frame) = (VecDeque::new(), None::<Duration>);
    let (mut barged, mut cut, mut answered, mut closing) = (false, false, false, false);
    let mut placed: Vec<(u64, Duration)> = Vec::new();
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
                Either::Right((turned, _)) => Some(turned),
            }
        };
        // A failure names its step only: the record command keeps this output.
        assert!(clock.now() < deadline, "the scenario did not end");
        let over = match turned {
            Some(Ok(over)) => over.is_break(),
            Some(Err(_)) => panic!("the session failed"),
            None => {
                let audio = microphone.pop_front().unwrap_or_else(|| vec![0; frame]);
                let sent = session.media(clock.now(), LiveMedia::Audio(audio.into()));
                assert!(sent.is_ok(), "a microphone frame was refused");
                next_frame = next_frame.map(|at| at + FRAME);
                false
            }
        };
        // What the last turn told is read before the session is left.
        while let Some(event) = session.event() {
            let now = clock.now();
            let mut ask = |cmd: LiveControl<M::NativeControl>| {
                let asked = session.control(now, cmd);
                assert!(asked.is_ok(), "a request was refused");
            };
            match event {
                LiveEvent::Ready { session, model, .. } => {
                    (told.session, told.model) = (session, model);
                    microphone = frames("sea_story");
                    next_frame = Some(now + FRAME);
                }
                LiveEvent::Audio(chunk) => {
                    told.after_cut += usize::from(cut && chunk.reply == 1);
                    let end = chunk.at + chunk.format.duration(chunk.data.len() as u64);
                    let before = placed.iter_mut().find(|(reply, _)| *reply == chunk.reply);
                    match before {
                        Some((_, at)) => told.contiguous &= std::mem::replace(at, end) == chunk.at,
                        None => {
                            told.contiguous &= chunk.at.is_zero();
                            placed.push((chunk.reply, end));
                        }
                    }
                    told.audio(chunk.reply, chunk.data.len());
                    if chunk.reply == 1 && end >= BARGE && !std::mem::replace(&mut barged, true) {
                        microphone = frames("paris_weather");
                        if cut_at_barge && !std::mem::replace(&mut cut, true) {
                            ask(LiveControl::Cut {
                                reply: 1,
                                played: HEARD,
                            });
                        }
                    }
                }
                LiveEvent::PersonStarted { .. } => {
                    told.person_started += 1;
                    if barged && !std::mem::replace(&mut cut, true) {
                        ask(LiveControl::Cut {
                            reply: 1,
                            played: HEARD,
                        });
                    }
                }
                LiveEvent::ToolCall {
                    reply,
                    call,
                    name,
                    arguments,
                } => {
                    told.answered_calls.push((reply, call.clone()));
                    told.tool_calls.push((name, arguments));
                    let output = json!({"celsius": 18, "sky": "clear"}).to_string();
                    ask(LiveControl::ToolResult {
                        reply,
                        call,
                        output,
                    });
                    answered = true;
                }
                LiveEvent::ReplyEnded { reply, status, .. } => {
                    let said = status == ReplyStatus::Completed && told.reply(reply).2 > 0;
                    told.reply(reply).1 = Some(status);
                    told.live.retain(|live| *live != reply);
                    if answered && said && !std::mem::replace(&mut closing, true) {
                        next_frame = None;
                        ask(LiveControl::Close);
                    }
                }
                LiveEvent::Heard {
                    item,
                    content_index,
                    text,
                    done,
                } => told.words((None, item, content_index), &text, done),
                LiveEvent::Said {
                    reply,
                    item,
                    content_index,
                    text,
                    done,
                } => told.words((Some(reply), item, content_index), &text, done),
                LiveEvent::Truncated { played, reply } => {
                    (told.truncated, told.truncated_of) = (Some(played), Some(reply));
                }
                LiveEvent::Error(error)
                | LiveEvent::Refused { error, .. }
                | LiveEvent::ToolCallEnded {
                    end:
                        CallEnd::Closed {
                            why: CallClosed::Session(error),
                            ..
                        },
                    ..
                } => told.errors.push(error.to_string()),
                LiveEvent::ToolCallEnded {
                    reply,
                    call,
                    end: CallEnd::Queued,
                } => told.queued_calls.push((reply, call)),
                LiveEvent::ToolCallEnded { .. } => {}
                LiveEvent::ReplyStarted { reply } => told.began(reply),
                LiveEvent::Ended(reason) => told.ended = Some(reason),
                LiveEvent::PersonStopped
                | LiveEvent::PersonSaid { .. }
                | LiveEvent::InputBacklog { .. }
                | LiveEvent::NotTruncated { .. }
                | LiveEvent::Accepted { .. }
                | LiveEvent::Usage { .. }
                | LiveEvent::Native(_)
                | LiveEvent::Raw(_) => {}
            }
        }
        if over {
            break;
        }
    }
    told.held = held(session.machine());
    told
}

/// What every provider's cell holds of the scenario.
pub fn assert_two_turns_a_cut_and_a_tool(told: &Told) {
    assert!(told.errors.is_empty(), "the provider told an error");
    assert!(told.contiguous, "a reply's audio has no gap and no overlap");
    let first = told.replies.first().expect("a first reply");
    assert_eq!(
        (first.0, &first.1),
        (1, &Some(ReplyStatus::Cut)),
        "the first reply was cut"
    );
    assert!(first.2 > 0, "some of it was heard before the cut");
    assert_eq!(told.after_cut, 0, "none of it was emitted after the cut");
    assert_eq!(
        told.astray, 0,
        "audio only of a reply that began and has not ended"
    );
    assert_eq!(told.tool_calls.len(), 1, "one tool call");
    assert_eq!(told.answered_calls.len(), 1);
    assert_eq!(
        told.queued_calls, told.answered_calls,
        "one queued result for the answered call"
    );
    let answer = told.answer().expect("a reply said to its end");
    assert!(answer.0 > 1 && answer.2 > 0, "a later reply has audio");
    let said = answer.3.to_lowercase();
    assert!(
        said.contains("18") || said.contains("eighteen"),
        "the answer says what the tool gave"
    );
    assert!(
        told.heard.to_lowercase().contains("paris"),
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

/// Whether a turn ended its session. A failure names its step only: the
/// record command keeps this output.
fn said(turned: Result<std::ops::ControlFlow<()>, rig::ProviderError>, step: &str) -> bool {
    turned.unwrap_or_else(|_| panic!("{step}")).is_break()
}

/// The scenario of [`two_turns_a_cut_and_a_tool`] on a peer connection:
/// `machine` on the data channel of `call`, the microphone on the track
/// this side sends on, five frames of 20 ms every 100 ms, and each frame
/// read from the other track handed to the machine, which places it.
///
/// `attached` is a session on a socket attached to the call, opened once
/// the call is ready with the id its answer came with. Where there is one
/// it answers the tool call, and the call's own session does not; it is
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
    S: LiveMachine,
    S::Link: LiveWire,
{
    use rig::rig_webrtc::g711::Law;
    use rig::rig_webrtc::{Audio, Codec, Microphone, Speaker};
    use std::task::Poll;
    const SAMPLES: usize = 160;
    let clock = links.clone();
    let frames = |name: &str| -> VecDeque<Vec<u8>> {
        let frames = clip(name);
        let frames = frames.chunks(SAMPLES).map(|frame| Law::Mu.encode(frame));
        frames.collect()
    };
    let id = call.id;
    let mut control = LinkSession::new(machine, call.channel);
    let mut mic = LinkSession::new(Microphone, call.publish);
    let mut speaker = LinkSession::new(Speaker::default(), call.subscribe);
    let (mut attach, mut side) = (Some(attach), None::<LinkSession<S>>);
    let mut told = Told {
        contiguous: true,
        ..Told::default()
    };
    let (mut microphone, mut next_frame, mut sent) = (VecDeque::new(), None::<Duration>, 0_u64);
    let (mut barged, mut cut, mut answered, mut closing) = (false, false, false, false);
    let mut closed = false;
    // Runs of silence since the second question ran out, and how often it was asked again.
    let (mut unanswered, mut again) = (0_u32, 0_u32);
    let mut placed: Vec<(u64, Duration)> = Vec::new();
    // Which sessions are over: the channel's, the two tracks'.
    let mut over = [false; 3];
    let deadline = Duration::from_secs(90);
    while over != [true; 3] {
        // A sent track that is over takes no frame: only the deadline is waited for then.
        let due = next_frame.filter(|_| !over[1]);
        let mut tick = pin!(clock.wait_until(due.unwrap_or(deadline)));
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
        assert!(now < deadline, "the scenario did not end");
        if next_frame.is_some_and(|at| now >= at) && !over[1] {
            unanswered = match barged && !answered && microphone.is_empty() {
                true => unanswered + 1,
                false => 0,
            };
            if unanswered > 50 && again < 2 {
                (microphone, unanswered, again) = (frames("paris_weather"), 0, again + 1);
            }
            for _ in 0..crate::peer::RUN {
                let frame = microphone
                    .pop_front()
                    .unwrap_or_else(|| Law::Mu.encode(&[0; SAMPLES]));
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
            told.handed += 1;
        }
        // The attached session ends first, where there is one.
        if closing && side.is_none() && !std::mem::replace(&mut closed, true) {
            let asked = control.control(now, LiveControl::Close);
            assert!(asked.is_ok(), "the close was refused");
        }
        let placed_now: Vec<_> = std::iter::from_fn(|| control.event())
            .map(|event| (false, event.into_common()))
            .collect();
        for (attached, event) in events.into_iter().chain(placed_now) {
            let mut ask = |cmd: LiveControl<M::NativeControl>| {
                let asked = control.control(now, cmd);
                assert!(asked.is_ok(), "a request was refused");
            };
            match event {
                LiveEvent::Ready { .. } if attached => {}
                LiveEvent::Ready { session, model, .. } => {
                    (told.session, told.model) = (session, model);
                    microphone = frames("sea_story");
                    next_frame = Some(now + FRAME);
                    side = attach.take().and_then(|attach| attach(id.as_deref()));
                }
                LiveEvent::ToolCall {
                    reply,
                    call,
                    name,
                    arguments,
                } => {
                    let output = json!({"celsius": 18, "sky": "clear"}).to_string();
                    let key = (reply, call.clone());
                    // One owner answers: the attached session when there is one.
                    match (&mut side, attached) {
                        (Some(side), true) => {
                            let result = LiveControl::ToolResult {
                                reply,
                                call,
                                output,
                            };
                            let asked = side.control(now, result);
                            assert!(asked.is_ok(), "the attached session refused the result");
                        }
                        (None, false) => ask(LiveControl::ToolResult {
                            reply,
                            call,
                            output,
                        }),
                        _ => continue,
                    }
                    told.answered_calls.push(key);
                    told.tool_calls.push((name, arguments));
                    answered = true;
                }
                LiveEvent::Error(error)
                | LiveEvent::Refused { error, .. }
                | LiveEvent::ToolCallEnded {
                    end:
                        CallEnd::Closed {
                            why: CallClosed::Session(error),
                            ..
                        },
                    ..
                } => told.errors.push(error.to_string()),
                LiveEvent::ToolCallEnded {
                    reply,
                    call,
                    end: CallEnd::Queued,
                } => told.queued_calls.push((reply, call)),
                LiveEvent::ToolCallEnded { .. } => {}
                // The attached session is told what the call's is: it is counted once.
                _ if attached => {}
                LiveEvent::Audio(chunk) => {
                    told.after_cut += usize::from(cut && chunk.reply == 1);
                    let end = chunk.at + chunk.format.duration(chunk.data.len() as u64);
                    let before = placed.iter_mut().find(|(reply, _)| *reply == chunk.reply);
                    match before {
                        Some((_, at)) => told.contiguous &= std::mem::replace(at, end) == chunk.at,
                        None => {
                            told.contiguous &= chunk.at.is_zero();
                            placed.push((chunk.reply, end));
                        }
                    }
                    told.audio(chunk.reply, chunk.data.len());
                    if chunk.reply == 1 && end >= BARGE && !std::mem::replace(&mut barged, true) {
                        microphone = frames("paris_weather");
                        if cut_at_barge && !std::mem::replace(&mut cut, true) {
                            ask(LiveControl::Cut {
                                reply: 1,
                                played: HEARD,
                            });
                        }
                    }
                }
                LiveEvent::PersonStarted { .. } => {
                    told.person_started += 1;
                    if barged && !std::mem::replace(&mut cut, true) {
                        ask(LiveControl::Cut {
                            reply: 1,
                            played: HEARD,
                        });
                    }
                }
                LiveEvent::ReplyEnded { reply, status, .. } => {
                    let said = status == ReplyStatus::Completed && told.reply(reply).2 > 0;
                    told.reply(reply).1 = Some(status);
                    told.live.retain(|live| *live != reply);
                    if answered && said && !std::mem::replace(&mut closing, true) {
                        next_frame = None;
                        if let Some(side) = &mut side {
                            let asked = side.control(now, LiveControl::Close);
                            assert!(asked.is_ok(), "the attached session refused its close");
                        }
                    }
                }
                LiveEvent::Heard {
                    item,
                    content_index,
                    text,
                    done,
                } => told.words((None, item, content_index), &text, done),
                LiveEvent::Said {
                    reply,
                    item,
                    content_index,
                    text,
                    done,
                } => told.words((Some(reply), item, content_index), &text, done),
                LiveEvent::Truncated { played, reply } => {
                    (told.truncated, told.truncated_of) = (Some(played), Some(reply));
                }
                LiveEvent::ReplyStarted { reply } => told.began(reply),
                LiveEvent::Ended(reason) => told.ended = Some(reason),
                LiveEvent::PersonStopped
                | LiveEvent::PersonSaid { .. }
                | LiveEvent::InputBacklog { .. }
                | LiveEvent::NotTruncated { .. }
                | LiveEvent::Accepted { .. }
                | LiveEvent::Usage { .. }
                | LiveEvent::Native(_)
                | LiveEvent::Raw(_) => {}
            }
        }
    }
    told.held = held(control.machine());
    told
}

#[test]
fn a_late_final_replaces_only_its_own_reply_item_and_part() {
    let mut told = Told::default();
    let item = || Some("a".to_owned());
    told.words((Some(1), item(), Some(0)), "he", false);
    told.words((Some(1), item(), Some(0)), "lo", false);
    told.words((Some(1), item(), Some(1)), "!", false);
    told.words((Some(1), Some("b".into()), Some(0)), " Bye", false);
    assert_eq!(told.reply(1).3, "helo! Bye");
    told.reply(1).1 = Some(ReplyStatus::Completed);
    told.words((Some(2), item(), Some(0)), "next", false);
    for _ in 0..2 {
        told.words((Some(1), item(), Some(0)), "hello", true);
        assert_eq!(told.reply(1).3, "hello! Bye");
    }
    told.words((Some(1), item(), Some(1)), "", true);
    assert_eq!(told.reply(1).3, "hello Bye");
    assert_eq!(told.reply(2).3, "next");
}
