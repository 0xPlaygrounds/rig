//! Calls nobody thought of. A seed picks what a person and an application do, and when;
//! a small model of each provider answers what Rig sends, on a virtual clock. Every law
//! of a call is held against each, and what a provider would lose or refuse is a fault.
//!
//! `RIG_LIVE_CALLS=100000 cargo test -p rig-core --all-features search` looks for longer.
//! A failure names its seed and the shortest call that still fails.

use super::*;
use crate::calls::{Act, Asked as Called, Calls, End, Kind};
use crate::kit::call::{Person, Playback};
use crate::kit::{draws, sequences};
use crate::providers::gemini::live::GeminiLive;
use crate::providers::openai::{gpt_live::GptLive, realtime::Realtime};
use serde_json::json;
use std::fmt::Write as _;
use std::sync::OnceLock;

/// Both a step of the clock and the time a frame takes to reach the provider.
const TICK: Duration = Duration::from_millis(100);
/// How long nothing answers what the person said before a result may go anyway.
const COUGH: Duration = Duration::from_secs(5);
/// How long a call goes on once nobody does anything more.
const SETTLES: u32 = 900;

/// What Realtime says to a request during a response.
const ACTIVE: &str = "conversation_already_has_active_response";
/// What Realtime says to the cancel of a response that is over.
const NOT_ACTIVE: &str = "response_cancel_not_active";

/// What the person, the application or the provider does next.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Op {
    /// The person says something for as many ticks. The answer calls as many tools.
    Speak(u16, u8),
    /// The provider takes a noise for speech, and either answers it or ignores it.
    Cough(bool),
    /// The person writes. The answer calls as many tools.
    Write(u8),
    /// The application gives one of the results that wait.
    Give(u8),
    /// The application cuts the reply that is heard.
    Cut,
    /// The provider takes back a call, where it does so.
    Withdraw(u8),
    /// As many ticks pass.
    Pass(u8),
    /// The provider's socket ends, with a close code or without.
    Drop(bool),
}

fn ops(seed: u64) -> Vec<Op> {
    let mut draw = draws(seed);
    let many = 3 + draw(14);
    let mut ops = Vec::new();
    for _ in 0..many {
        let mut byte = |below| u8::try_from(draw(below)).unwrap_or_default();
        ops.push(match byte(16) {
            0..=3 => {
                let ticks = if byte(12) == 0 {
                    310 + u16::from(byte(140))
                } else {
                    1 + u16::from(byte(30))
                };
                Op::Speak(ticks, byte(4).saturating_sub(1))
            }
            4 => Op::Cough(byte(2) == 0),
            5 | 6 => Op::Write(byte(3)),
            7..=9 => Op::Give(byte(8)),
            10 => Op::Give(byte(8)),
            11 => Op::Cut,
            12 => Op::Withdraw(byte(8)),
            _ => Op::Pass(1 + byte(40)),
        });
        ops.push(Op::Pass(byte(12)));
    }
    if draw(4) == 0 {
        ops.push(Op::Drop(draw(2) == 0));
    }
    ops
}

/// A tool call the session announced.
#[derive(Clone, Debug)]
struct Asks {
    reply: u64,
    call: String,
    /// Whether the application gave its result.
    given: bool,
    ended: bool,
    /// Its result was in a frame that went out.
    went: bool,
    /// Its id in the record.
    step: u64,
}

impl Asks {
    /// What its tool answers, unlike that of any other.
    fn result(&self) -> String {
        format!("<{} is done>", self.call)
    }
}

/// The person's turn, as the session was told of it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum Turn {
    #[default]
    Free,
    Speaks,
    /// They stopped at this time, and nothing answers yet.
    Asked(Duration),
    Answered,
}

impl Turn {
    /// Nothing answers a noise.
    fn passes(&mut self, now: Duration) {
        if matches!(self, Self::Asked(at) if now >= *at + COUGH) {
            *self = Self::Free;
        }
    }

    /// Whether a result that goes now is lost in what the person said.
    fn swallows(self, now: Duration) -> bool {
        match self {
            Self::Free => false,
            Self::Speaks | Self::Answered => true,
            Self::Asked(at) => now < at + COUGH,
        }
    }
}

/// What a provider does.
#[derive(Default)]
struct Common {
    now: Duration,
    /// What it tells next, in order.
    says: Vec<Value>,
    /// What it was asked and has not begun to answer, with the tools it will call for it.
    asked: Vec<(String, u8)>,
    /// What the client did that costs the person something.
    faults: Vec<String>,
    turn: Turn,
    speaks: bool,
    names: u32,
    answer: Option<Answer>,
}

/// An answer in the making.
struct Answer {
    id: String,
    /// Ticks until it is heard.
    waits: u8,
    /// Ticks of sound to come.
    sounds: u8,
    calls: u8,
}

impl Common {
    fn name(&mut self, kind: &str) -> String {
        self.names += 1;
        format!("{kind}_{}", self.names)
    }

    fn fault(&mut self, why: impl Into<String>) {
        self.faults.push(why.into());
    }

    /// Begin to answer all that was asked.
    fn answers(&mut self) -> String {
        let calls = self.asked.drain(..).map(|(_, calls)| calls).sum();
        let id = self.name("resp");
        self.answer = Some(Answer {
            id: id.clone(),
            waits: 5,
            sounds: if calls == 0 { 6 } else { 0 },
            calls,
        });
        id
    }
}

/// A provider that reacts, and the machine that talks to it.
trait Peer: Default {
    type Machine: LiveMachine<Link = LiveSocket>;
    /// The provider hears nobody: the application marks their speech.
    const DEAF: bool = false;
    const TEXT: bool = true;
    /// The application ends the person's turns.
    const PRESSED: bool = false;
    /// The record decides when a result goes. If not, a planted fault: it goes as it comes.
    const RECORDS: bool = true;

    fn machine() -> Self::Machine;
    fn common(&mut self) -> &mut Common;
    /// What it tells as the session opens.
    fn opens() -> Vec<Value>;
    /// The person begins to speak, or stops, having `asked` something or not.
    fn hears(&mut self, speaks: bool, asked: Option<u8>);
    /// A frame of the client's arrives. `calls` are the tools an answer to it calls.
    fn takes(&mut self, frame: &Value, calls: u8);
    fn tick(&mut self);
    /// The client reads `event`.
    fn read(&mut self, event: &Value);
    /// The client sends `frame`, knowing what it has read.
    fn sent(&mut self, frame: &Value, calls: &[Asks]);
    fn withdraws(&mut self, _call: &str) {}
}

fn setup(model: &str) -> LiveSetup {
    LiveSetup {
        model: model.into(),
        ..LiveSetup::default()
    }
}

fn sound() -> &'static str {
    static SOUND: OnceLock<String> = OnceLock::new();
    SOUND.get_or_init(|| encode(&[1; 4_800]))
}

fn silence() -> &'static str {
    static SILENCE: OnceLock<String> = OnceLock::new();
    SILENCE.get_or_init(|| encode(&[0; 4_800]))
}

fn is(event: &Value, kind: &str) -> bool {
    text(event, "/type") == kind
}

#[derive(Default)]
struct RealtimePeer<const PRESSED: bool> {
    common: Common,
    /// The client knows of a response in progress.
    generates: bool,
    /// The client ended the person's turn, and asks for the answer next.
    ended: bool,
    /// The client knows that a request was refused, and of no response since.
    refused: bool,
    /// The calls of the latest response the client knows of.
    made: Vec<String>,
    /// When the client learned that this response ended.
    done: Duration,
    /// Sound has gone out for the current response.
    sounded: bool,
    /// An un-sounded reply interrupted before audio went out, to answer once quiet.
    interrupted: Option<u8>,
}

impl<const PRESSED: bool> RealtimePeer<PRESSED> {
    fn respond(&mut self) {
        self.sounded = false;
        self.interrupted = None;
        let id = self.common.answers();
        self.common
            .says
            .push(json!({"type": "response.created", "response": {"id": id}}));
    }

    fn ends(&mut self, status: &str) {
        self.sounded = false;
        if let Some(answer) = self.common.answer.take() {
            self.common.says.push(json!({"type": "response.done",
                "response": {"id": answer.id, "status": status}}));
        }
    }

    fn item(&mut self, item: &Value) {
        for kind in ["conversation.item.added", "conversation.item.done"] {
            self.common.says.push(json!({"type": kind, "item": item}));
        }
    }
}

impl<const PRESSED: bool> Peer for RealtimePeer<PRESSED> {
    type Machine = Realtime;
    const PRESSED: bool = PRESSED;

    fn machine() -> Realtime {
        let machine = Realtime::new(setup("gpt-realtime-2.1"));
        match PRESSED {
            true => machine.manual_turns(),
            false => machine,
        }
    }

    fn common(&mut self) -> &mut Common {
        &mut self.common
    }

    fn opens() -> Vec<Value> {
        let session = json!({"id": "sess_1", "model": "gpt-realtime-2.1"});
        ["session.created", "session.updated"]
            .map(|kind| json!({"type": kind, "session": session}))
            .into()
    }

    fn hears(&mut self, speaks: bool, asked: Option<u8>) {
        if PRESSED {
            self.common.turn = match speaks {
                true => Turn::Speaks,
                false => Turn::Asked(self.common.now),
            };
            return;
        }
        if speaks {
            let item = self.common.name("item");
            self.common
                .says
                .push(json!({"type": "input_audio_buffer.speech_started", "item_id": item}));
            if let Some(answer) = &self.common.answer
                && !self.sounded
            {
                self.interrupted = Some(answer.calls);
            }
            self.ends("cancelled");
            return;
        }
        self.common
            .says
            .push(json!({"type": "input_audio_buffer.speech_stopped"}));
        let resumed = self.interrupted.take();
        if let Some(calls) = asked {
            self.item(&json!({"type": "message", "role": "user",
                "content": [{"type": "input_audio"}]}));
            self.common.asked.push(("the person".into(), calls));
            self.respond();
        } else if let Some(calls) = resumed
            && self.common.answer.is_none()
        {
            self.common.asked.push(("a question".into(), calls));
            self.respond();
        }
    }

    fn takes(&mut self, frame: &Value, calls: u8) {
        match text(frame, "/type") {
            "response.create" if self.common.answer.is_some() => {
                self.common.says.push(json!({"type": "error", "error": {
                    "code": ACTIVE, "message": "busy"}}));
            }
            "response.create" => {
                if self.common.asked.is_empty() {
                    self.common
                        .fault("a reply was asked for, and nothing to answer");
                }
                self.respond();
            }
            "conversation.item.create" => {
                let item = frame.pointer("/item").cloned().unwrap_or_default();
                let what = text(&item, "/type").to_owned();
                self.item(&item);
                self.common.asked.push((what, calls));
            }
            "input_audio_buffer.commit" => {
                self.item(&json!({"type": "message", "role": "user",
                    "content": [{"type": "input_audio"}]}));
                self.common.asked.push(("the person".into(), calls));
            }
            "response.cancel" => {
                let running = self.common.answer.as_ref().map(|answer| answer.id.as_str());
                let of = frame.get("response_id").and_then(Value::as_str);
                if running.is_some() && (of.is_none() || of == running) {
                    self.ends("cancelled");
                } else {
                    self.common.says.push(json!({"type": "error", "error": {
                        "code": NOT_ACTIVE, "message": "not active"}}));
                }
            }
            "conversation.item.truncate" => {
                let mut event = frame.clone();
                event["type"] = json!("conversation.item.truncated");
                self.common.says.push(event);
            }
            _ => {}
        }
    }

    fn tick(&mut self) {
        let Some(answer) = &mut self.common.answer else {
            return;
        };
        let id = answer.id.clone();
        if answer.waits > 0 {
            answer.waits -= 1;
        } else if answer.sounds > 0 {
            answer.sounds -= 1;
            self.sounded = true;
            // It speaks faster than it is heard.
            for _ in 0..3 {
                self.common.says.push(
                    json!({"type": "response.output_audio.delta", "response_id": id,
                    "item_id": format!("item_{id}"), "content_index": 0, "delta": sound()}),
                );
            }
        } else {
            for _ in 0..answer.calls {
                let call = self.common.name("call");
                self.common
                    .says
                    .push(json!({"type": "response.function_call_arguments.done",
                    "response_id": id, "call_id": call, "name": "tool", "arguments": "{}"}));
            }
            self.ends("completed");
        }
    }

    fn read(&mut self, event: &Value) {
        let (now, turn) = (self.common.now, &mut self.common.turn);
        match text(event, "/type") {
            "input_audio_buffer.speech_started" => *turn = Turn::Speaks,
            "input_audio_buffer.speech_stopped" => *turn = Turn::Asked(now),
            "response.created" => {
                (self.generates, self.refused, *turn) = (true, false, Turn::Free);
                self.made.clear();
            }
            "response.function_call_arguments.done" => {
                self.made.push(text(event, "/call_id").to_owned());
            }
            "response.done" => (self.generates, self.done) = (false, now),
            "error" if text(event, "/error/code") == ACTIVE => {
                self.refused = true;
                // The response in progress is not the answer to them.
                if PRESSED && *turn == Turn::Free {
                    *turn = Turn::Asked(now);
                }
            }
            _ => {}
        }
    }

    fn sent(&mut self, frame: &Value, calls: &[Asks]) {
        // What is told during a reply, or before what the person says is answered, stands
        // before that answer, and real models then leave it out.
        let result = is(frame, "conversation.item.create");
        let ended = std::mem::replace(&mut self.ended, is(frame, "input_audio_buffer.commit"));
        let create = is(frame, "response.create") && !ended;
        // Nobody but the client asks for the answer to a turn it ended. It may answer the
        // calls of the response that was in the way with the same request.
        let told = self
            .made
            .iter()
            .any(|call| call == text(frame, "/item/call_id"));
        let asked = matches!(self.common.turn, Turn::Asked(_));
        let again = PRESSED && (create || told) && self.refused && asked;
        let waits = |call: &Asks| self.made.contains(&call.call) && !call.given && !call.ended;
        if PRESSED
            && create
            && self.refused
            && self.common.now < self.done + COUGH
            && calls.iter().any(waits)
        {
            self.common
                .fault("the answer is asked for before a result that it needs");
        }
        let swallowed = self.common.turn.swallows(self.common.now) && !again;
        if (result || create) && (self.generates || swallowed) {
            let what = if result {
                "a result"
            } else {
                "a request for a reply"
            };
            self.common
                .fault(format!("{what} over the person or a reply"));
        }
    }
}

#[derive(Default)]
struct GeminiPeer<const PLANT: bool> {
    common: Common,
    sounded: bool,
}

impl<const PLANT: bool> GeminiPeer<PLANT> {
    fn content(&mut self, content: Value) {
        self.common.says.push(json!({"serverContent": content}));
    }

    fn stops(&mut self) {
        let Some(answer) = self.common.answer.take() else {
            return;
        };
        if std::mem::take(&mut self.sounded) {
            self.content(json!({"interrupted": true}));
            self.content(json!({"turnComplete": true}));
        } else {
            // It has not begun, and answers this with what comes.
            self.common.asked.push(("a question".into(), answer.calls));
        }
    }
}

impl<const PLANT: bool> Peer for GeminiPeer<PLANT> {
    type Machine = GeminiLive;
    const RECORDS: bool = !PLANT;

    fn machine() -> GeminiLive {
        GeminiLive::new(setup("gemini-4-live"))
    }

    fn common(&mut self) -> &mut Common {
        &mut self.common
    }

    fn opens() -> Vec<Value> {
        vec![json!({"setupComplete": {}})]
    }

    fn hears(&mut self, speaks: bool, asked: Option<u8>) {
        let kind = if speaks {
            "ACTIVITY_START"
        } else {
            "ACTIVITY_END"
        };
        self.common
            .says
            .push(json!({"voiceActivity": {"type": kind}}));
        if speaks {
            self.stops();
        } else if let Some(calls) = asked {
            self.common.asked.push(("the person".into(), calls));
        }
    }

    fn takes(&mut self, frame: &Value, calls: u8) {
        if frame.get("toolResponse").is_some() {
            self.common.asked.push(("a result".into(), 0));
        } else if frame.pointer("/realtimeInput/text").is_some() {
            self.stops();
            self.common.asked.push(("a text".into(), calls));
        }
    }

    fn tick(&mut self) {
        if self.common.answer.is_none() && !self.common.speaks && !self.common.asked.is_empty() {
            self.common.answers();
        }
        let Some(answer) = &mut self.common.answer else {
            return;
        };
        if answer.waits > 0 {
            answer.waits -= 1;
        } else if answer.sounds > 0 {
            answer.sounds -= 1;
            self.sounded = true;
            let data = json!({"mimeType": "audio/pcm;rate=24000", "data": sound()});
            for _ in 0..3 {
                self.content(json!({"modelTurn": {"parts": [{"inlineData": data}]}}));
            }
        } else {
            for _ in 0..answer.calls {
                let id = self.common.name("call");
                self.common.says.push(json!({"toolCall": {"functionCalls": [
                    {"id": id, "name": "tool", "args": {}}]}}));
            }
            (self.common.answer, self.sounded) = (None, false);
            self.content(json!({"turnComplete": true}));
        }
    }

    fn read(&mut self, event: &Value) {
        let (now, turn) = (self.common.now, &mut self.common.turn);
        match text(event, "/voiceActivity/type") {
            "ACTIVITY_START" => *turn = Turn::Speaks,
            "ACTIVITY_END" => *turn = Turn::Asked(now),
            _ => {}
        }
        let asked = matches!(turn, Turn::Asked(_));
        if event.get("toolCall").is_some() && *turn != Turn::Speaks {
            *turn = Turn::Free;
        } else if event.pointer("/serverContent/modelTurn").is_some() && asked {
            *turn = Turn::Answered;
        } else if event.pointer("/serverContent/turnComplete").is_some() && *turn == Turn::Answered
        {
            *turn = Turn::Free;
        }
    }

    fn sent(&mut self, frame: &Value, calls: &[Asks]) {
        let Some(results) = frame.pointer("/toolResponse/functionResponses") else {
            return;
        };
        if self.common.turn.swallows(self.common.now) {
            self.common
                .fault("a result inside a question, which is never told");
        }
        let results = results.as_array().into_iter().flatten();
        let of = |id: &str| calls.iter().position(|call| call.call == id);
        let sent: Vec<usize> = results
            .filter_map(|result| of(text(result, "/id")))
            .collect();
        if !sent.is_sorted() {
            self.common
                .fault("results in another order than their calls");
        }
        for at in &sent {
            let Some(result) = calls.get(*at) else {
                continue;
            };
            let waits = |other: &Asks| other.reply == result.reply && !other.given && !other.ended;
            if calls.iter().any(waits) {
                self.common
                    .fault("one result of a reply while another waits");
            }
        }
    }

    fn withdraws(&mut self, call: &str) {
        self.common
            .says
            .push(json!({"toolCallCancellation": {"ids": [call]}}));
    }
}

#[derive(Default)]
struct GptLivePeer {
    common: Common,
    /// The ticks of silence the client heard since the last sound.
    quiet: u32,
    /// The model said a word since the person last began or stopped.
    says: bool,
    /// Ticks until it draws breath.
    breath: Option<u8>,
}

impl Peer for GptLivePeer {
    type Machine = GptLive;
    const DEAF: bool = true;
    const TEXT: bool = false;

    fn machine() -> GptLive {
        GptLive::new(setup("gpt-live-1.2"))
    }

    fn common(&mut self) -> &mut Common {
        &mut self.common
    }

    fn opens() -> Vec<Value> {
        vec![json!({"type": "session.started", "session": {"id": "l", "model": "gpt-live-1.2"}})]
    }

    fn hears(&mut self, speaks: bool, asked: Option<u8>) {
        self.says = false;
        if speaks {
            if let Some(answer) = self.common.answer.take()
                && answer.waits > 0
            {
                self.common.asked.push(("a question".into(), answer.calls));
            }
            self.common.turn = Turn::Speaks;
        } else {
            self.common.turn = Turn::Asked(self.common.now);
            self.breath = Some(2);
            if let Some(calls) = asked {
                self.common.asked.push(("the person".into(), calls));
            }
        }
    }

    fn takes(&mut self, frame: &Value, _calls: u8) {
        if is(frame, "session.commentary.append") {
            let id = frame.get("client_event_id").cloned();
            self.common
                .says
                .push(json!({"type": "session.commentary.appended", "client_event_id": id}));
            self.common.asked.push(("a result".into(), 0));
        } else if is(frame, "session.close") {
            self.common
                .says
                .push(json!({"type": "session.closed", "reason": "close_requested"}));
        }
    }

    fn tick(&mut self) {
        if self.common.answer.is_none() && !self.common.speaks && !self.common.asked.is_empty() {
            self.common.answers();
            // Long enough for a pause after the breath.
            if let Some(answer) = &mut self.common.answer {
                answer.waits = 9;
            }
        }
        let mut speaks = false;
        if let Some(answer) = &mut self.common.answer {
            if answer.waits > 0 {
                answer.waits -= 1;
            } else if answer.sounds > 0 {
                answer.sounds -= 1;
                speaks = true;
                self.common
                    .says
                    .push(json!({"type": "session.output_transcript.delta", "delta": " word"}));
            } else {
                for _ in 0..answer.calls {
                    let id = self.common.name("call");
                    self.common
                        .says
                        .push(json!({"type": "session.delegation.created",
                        "delegation": {"id": id, "target": "client"}}));
                }
                self.common.answer = None;
            }
        }
        let breath = self.breath.as_mut().is_some_and(|ticks| {
            *ticks = ticks.saturating_sub(1);
            *ticks == 0
        });
        if breath {
            self.breath = None;
        }
        let delta = if speaks || breath { sound() } else { silence() };
        self.common
            .says
            .push(json!({"type": "session.output_audio.delta", "delta": delta}));
    }

    fn read(&mut self, event: &Value) {
        if is(event, "session.delegation.created") && self.common.turn != Turn::Speaks {
            self.common.turn = Turn::Free;
        }
        self.says |= is(event, "session.output_transcript.delta");
        if !is(event, "session.output_audio.delta") {
            return;
        }
        let speaks = text(event, "/delta") != silence();
        self.quiet = if speaks { 0 } else { self.quiet + 1 };
        match self.common.turn {
            Turn::Asked(_) if speaks && self.says => self.common.turn = Turn::Answered,
            Turn::Answered if self.quiet >= 5 => self.common.turn = Turn::Free,
            _ => {}
        }
    }

    fn sent(&mut self, frame: &Value, _calls: &[Asks]) {
        if is(frame, "session.commentary.append") && self.common.turn.swallows(self.common.now) {
            self.common
                .fault("a result while the person has the floor, which is dropped");
        }
    }
}

/// A call in progress.
struct World<P: Peer> {
    bench: Bench<P::Machine>,
    peer: P,
    /// Frames on their way to the provider, with the tools an answer calls.
    up: VecDeque<(Duration, Value, u8)>,
    calls: Vec<Asks>,
    playback: Playback,
    replies: Vec<(u64, Duration)>,
    /// Until when the person speaks, whether it is the person or a noise, and what for.
    speech: Option<(Duration, bool, Option<u8>)>,
    /// The tools that answers to what is written call.
    writes: u8,
    over: bool,
    faults: Vec<String>,
    record: Calls,
    /// A planted fault: what is told of every third call is lost on its way to the machine.
    loses: bool,
}

impl<P: Peer> World<P>
where
    <P::Machine as LiveMachine>::NativeEvent: Clone + std::fmt::Debug,
    <P::Machine as LiveMachine>::NativeControl: std::fmt::Debug,
{
    fn new() -> Self {
        let mut world = Self {
            bench: Bench::open(P::machine()),
            peer: P::default(),
            up: VecDeque::new(),
            calls: Vec::new(),
            playback: Playback::default(),
            replies: Vec::new(),
            speech: None,
            writes: 0,
            over: false,
            faults: Vec::new(),
            record: Calls::new(P::machine().capabilities().habits),
            loses: false,
        };
        world.bench.read(P::opens());
        world.bench.link.script().sent.clear();
        world.collect();
        world
            .bench
            .call
            .call
            .person(Duration::ZERO, Person::Listens);
        world
    }

    fn now(&self) -> Duration {
        self.bench.clock.now()
    }

    /// Take what the session told and sent.
    fn collect(&mut self) {
        let now = self.now();
        for event in self.bench.told() {
            self.record.hears(now, &event);
            match event {
                LiveEvent::ReplyStarted { reply } => self.replies.push((reply, Duration::ZERO)),
                LiveEvent::Audio(chunk) => {
                    let length = chunk.format.duration(chunk.data.len() as u64);
                    self.playback.queue(now, chunk.reply, length);
                    if let Some((_, came)) =
                        self.replies.iter_mut().find(|(of, _)| *of == chunk.reply)
                    {
                        *came += length;
                    }
                }
                LiveEvent::ToolCall {
                    reply, call, name, ..
                } => {
                    let called = Called {
                        reply,
                        call: call.clone(),
                        tool: name,
                        args: json!({}),
                        quotes: None,
                    };
                    self.calls.push(Asks {
                        reply,
                        call,
                        given: false,
                        ended: false,
                        went: false,
                        step: self.record.asked(now, called, Kind::reads()),
                    });
                }
                LiveEvent::ToolCallEnded { reply, call, .. } => {
                    let ended = |of: &&mut Asks| of.reply == reply && of.call == call;
                    if let Some(call) = self.calls.iter_mut().find(ended) {
                        call.ended = true;
                    }
                }
                // The reply ended before the cut of it came.
                LiveEvent::Error(LiveError::Provider {
                    code: Some(code), ..
                }) if code == NOT_ACTIVE => {}
                LiveEvent::Refused { .. } | LiveEvent::Error(_) if !self.over => {
                    self.faults.push(format!("{event:?}"));
                }
                _ => {}
            }
        }
        while let Some(act) = self.record.next(now) {
            match act {
                Act::Save(_) => self.record.saved(),
                Act::Tell(mut tells) if P::RECORDS && !self.over => {
                    tells.retain(|tell| !self.loses || tell.id % 3 != 0);
                    self.bench.tell(tells);
                    return self.collect();
                }
                _ => {}
            }
        }
        let sent = std::mem::take(&mut self.bench.link.script().sent);
        for (_, frame) in sent {
            let holds = |call: &Asks| call.given && frame.contains(&call.result());
            for call in &mut self.calls {
                call.went |= holds(call);
            }
            let frame: Value = serde_json::from_str(&frame).expect("JSON");
            self.peer.sent(&frame, &self.calls);
            self.up.push_back((now + TICK, frame, self.writes));
        }
    }

    fn tick(&mut self) {
        self.bench.clock.advance(TICK);
        let now = self.now();
        self.peer.common().now = now;
        self.peer.common().turn.passes(now);
        if let Some((_, person, asked)) = self.speech.take_if(|(until, ..)| now >= *until) {
            self.speaks(false, person, asked);
        }
        while let Some((_, frame, calls)) = self.up.pop_front_if(|(due, ..)| *due <= now) {
            self.peer.takes(&frame, calls);
        }
        self.peer.tick();
        self.reads();
        if !self.over {
            let turn = self.bench.turn();
            if matches!(turn, Poll::Ready(Err(_) | Ok(ControlFlow::Break(())))) {
                self.faults.push(format!("the session ended: {turn:?}"));
                self.over = true;
            }
            self.collect();
        }
    }

    fn reads(&mut self) {
        for event in std::mem::take(&mut self.peer.common().says) {
            if self.over {
                return;
            }
            self.peer.read(&event);
            self.bench.read([event]);
            self.collect();
        }
    }

    fn speaks(&mut self, starts: bool, person: bool, asked: Option<u8>) {
        let now = self.now();
        // A noise asks for nothing.
        if person {
            let what = if starts {
                Person::Speaks
            } else {
                Person::Asked
            };
            self.bench.call.call.person(now, what);
        }
        self.peer.common().speaks = starts;
        self.peer.hears(starts, asked);
        if P::DEAF || P::PRESSED {
            let mark = if starts {
                Activity::Started
            } else {
                Activity::Ended
            };
            self.record.marked(now, mark);
            self.bench.media(LiveMedia::Activity(mark));
            if let Some(calls) = asked.filter(|_| P::PRESSED && person) {
                self.writes = calls;
                self.bench.media(LiveMedia::EndOfSpeech);
            }
            self.collect();
            self.writes = 0;
        }
        self.reads();
    }

    fn does(&mut self, op: Op) {
        if self.over {
            return;
        }
        let now = self.now();
        let pick = |calls: &[Asks], at: u8| {
            // What the record gave a receipt for, or the provider took back, still ends.
            let open = |call: &Asks| P::RECORDS || !call.ended;
            let waits = |call: &&Asks| !call.given && open(call);
            let many = calls.iter().filter(waits).count();
            let mut of = calls.iter().filter(waits);
            of.nth(usize::from(at) % many.max(1))
                .map(|call| (call.reply, call.call.clone()))
        };
        match op {
            Op::Speak(ticks, calls) if self.speech.is_none() => {
                self.speech = Some((now + TICK * u32::from(ticks), true, Some(calls)));
                self.speaks(true, true, None);
            }
            Op::Cough(answered) if self.speech.is_none() => {
                let asked = (answered && !P::PRESSED).then_some(0);
                self.speech = Some((now + TICK * 3, false, asked));
                self.speaks(true, false, None);
            }
            Op::Write(calls) if P::TEXT => {
                self.writes = calls;
                self.bench.control(LiveControl::Text("hello".into()));
                self.collect();
                self.writes = 0;
            }
            Op::Give(at) => {
                let Some((reply, call)) = pick(&self.calls, at) else {
                    return;
                };
                if P::RECORDS {
                    if let Some(of) = self.calls.iter_mut().find(|of| of.call == call) {
                        of.given = true;
                        let done = End::Done(of.result());
                        let known = self.record.ended(now, of.step, done);
                        assert_eq!(known, Ok(()));
                    }
                    return self.collect();
                }
                let mut output = String::new();
                if let Some(of) = self.calls.iter_mut().find(|of| of.call == call) {
                    of.given = true;
                    output = of.result();
                }
                self.bench.control(LiveControl::ToolResult {
                    reply,
                    call,
                    output,
                });
                self.collect();
            }
            Op::Cut => {
                let heard = |(reply, came): &&(u64, Duration)| {
                    let heard = self.playback.heard(now, *reply);
                    !heard.is_zero() && heard < *came
                };
                let Some(&(reply, _)) = self.replies.iter().find(heard) else {
                    return;
                };
                let played = self.playback.heard(now, reply);
                self.playback.cut(now, reply);
                if let Some((_, came)) = self.replies.iter_mut().find(|(of, _)| *of == reply) {
                    *came = Duration::ZERO;
                }
                self.bench.control(LiveControl::Cut { reply, played });
                self.collect();
            }
            Op::Withdraw(at) => {
                if let Some((_, call)) = pick(&self.calls, at) {
                    self.peer.withdraws(&call);
                    self.reads();
                }
            }
            Op::Pass(ticks) => (0..ticks).for_each(|_| self.tick()),
            Op::Drop(coded) => {
                self.over = true;
                if coded {
                    let close = crate::link::Close::new(1011, "gone");
                    self.bench
                        .link
                        .script()
                        .inbound
                        .push_back(Recv::Closed(Some(close)));
                } else {
                    self.bench.link.script().cut = true;
                }
                let mut turn = self.bench.turn();
                while matches!(turn, Poll::Ready(Ok(ControlFlow::Continue(())))) {
                    turn = self.bench.turn();
                }
                if turn.is_pending() {
                    self.faults.push("a dropped link was not noticed".into());
                }
                self.collect();
            }
            Op::Speak(..) | Op::Cough(_) | Op::Write(_) => {}
        }
    }

    /// What went wrong, once nobody does anything more and the call was closed.
    fn ends(mut self) -> Option<String> {
        let mut quiet = 0;
        for _ in 0..if self.over { 0 } else { SETTLES } {
            self.tick();
            let idle = self.up.is_empty()
                && self.speech.is_none()
                && self.peer.common().answer.is_none()
                && self.calls.iter().all(|call| !call.given || call.ended);
            quiet = if idle { quiet + 1 } else { 0 };
            // Longer than anyone waits in silence.
            if quiet == 110 {
                break;
            }
        }
        // Results of one reply are answered together: one that is never given holds them.
        let open = |call: &Asks| !call.given && !call.ended;
        if self.calls.iter().any(open) {
            let result = |what: &str| ["a result", "function_call_output"].contains(&what);
            self.peer.common().asked.retain(|(what, _)| !result(what));
        }
        if !self.over {
            for call in &self.calls {
                let waits =
                    |other: &Asks| other.reply == call.reply && !other.given && !other.ended;
                let held = call.given && self.calls.iter().any(waits);
                if call.given && !call.went && !held {
                    self.faults
                        .push(format!("the result of {} never went", call.call));
                }
            }
            for (what, _) in &self.peer.common().asked {
                self.faults.push(format!("nothing answered {what}"));
            }
            self.over = true;
            self.bench.control(LiveControl::Close);
            self.collect();
            for _ in 0..3 {
                self.bench.clock.advance(TICK);
                while let Some((_, frame, calls)) = self.up.pop_front() {
                    self.peer.takes(&frame, calls);
                }
                for event in std::mem::take(&mut self.peer.common().says) {
                    let frame = Recv::Frame(LiveLane::Control, event.to_string());
                    self.bench.link.script().inbound.push_back(frame);
                    let _over = self.bench.turn();
                }
                let _over = self.bench.turn();
                self.collect();
            }
        }
        self.faults.append(&mut self.peer.common().faults);
        let judged = std::mem::take(&mut self.bench.call.call);
        for (law, verdict) in judged.judge() {
            if let Verdict::Broken(at, why) = verdict {
                self.faults
                    .push(format!("{}: {why}, at {:?}", law.id, judged.0.get(at)));
            }
        }
        self.faults.dedup();
        (!self.faults.is_empty()).then(|| self.faults.join("\n  "))
    }
}

fn play<P: Peer>(ops: &[Op]) -> Option<String>
where
    <P::Machine as LiveMachine>::NativeEvent: Clone + std::fmt::Debug,
    <P::Machine as LiveMachine>::NativeControl: std::fmt::Debug,
{
    let mut world = World::<P>::new();
    ops.iter().for_each(|op| world.does(*op));
    world.ends()
}

/// The shortest call that still fails: without any run of its steps, and then with less
/// time in each.
fn shrink(mut ops: Vec<Op>, fails: impl Fn(&[Op]) -> bool) -> Vec<Op> {
    let mut width = ops.len();
    while width > 0 {
        let mut at = 0;
        while at < ops.len() {
            let mut fewer = ops.clone();
            fewer.drain(at..(at + width).min(ops.len()));
            match fails(&fewer) {
                true => ops = fewer,
                false => at += width,
            }
        }
        width /= 2;
    }
    for at in 0..ops.len() {
        while let Some(&op) = ops.get(at) {
            let less = match op {
                Op::Pass(ticks) if ticks > 1 => Op::Pass(ticks / 2),
                Op::Speak(ticks, calls) if ticks > 1 => Op::Speak(ticks / 2, calls),
                Op::Speak(ticks, calls) if calls > 0 => Op::Speak(ticks, calls - 1),
                Op::Cough(true) => Op::Cough(false),
                Op::Write(calls) if calls > 0 => Op::Write(calls - 1),
                _ => break,
            };
            let mut smaller = ops.clone();
            if let Some(op) = smaller.get_mut(at) {
                *op = less;
            }
            if !fails(&smaller) {
                break;
            }
            ops = smaller;
        }
    }
    ops
}

fn search<P: Peer>()
where
    <P::Machine as LiveMachine>::NativeEvent: Clone + std::fmt::Debug,
    <P::Machine as LiveMachine>::NativeControl: std::fmt::Debug,
{
    let (mut kinds, mut report) = (std::collections::BTreeSet::new(), String::new());
    for seed in 0..sequences("RIG_LIVE_CALLS", 100) {
        let calls = ops(seed);
        let Some(why) = play::<P>(&calls) else {
            continue;
        };
        // The first fault, without what differs from call to call.
        let kind = |why: &str| -> String {
            let line = why.lines().next().unwrap_or_default();
            line.chars()
                .filter(|c| !c.is_ascii_digit())
                .take(60)
                .collect()
        };
        let first = kind(&why);
        if !kinds.insert(first.clone()) {
            continue;
        }
        let least = shrink(calls, |ops| {
            play::<P>(ops).is_some_and(|why| kind(&why) == first)
        });
        let why = play::<P>(&least).unwrap_or(why);
        let _ = writeln!(report, "seed {seed}: {least:?}\n  {why}");
        if kinds.len() == 5 {
            break;
        }
    }
    assert!(report.is_empty(), "{report}");
}

#[test]
fn realtime_keeps_every_law_in_calls_nobody_thought_of() {
    search::<RealtimePeer<false>>();
}

#[test]
fn realtime_with_manual_turns_keeps_every_law_in_calls_nobody_thought_of() {
    search::<RealtimePeer<true>>();
}

#[test]
fn gemini_keeps_every_law_in_calls_nobody_thought_of() {
    search::<GeminiPeer<false>>();
}

#[test]
fn gpt_live_keeps_every_law_in_calls_nobody_thought_of() {
    search::<GptLivePeer>();
}

/// The search still sees the faults that the record is there for.
#[test]
fn a_result_that_goes_as_it_comes_is_caught() {
    let faults = (0..60).filter_map(|seed| play::<GeminiPeer<true>>(&ops(seed)));
    let faults = faults.collect::<Vec<_>>().join("\n");
    for fault in [
        "a result inside a question, which is never told",
        "one result of a reply while another waits",
    ] {
        assert!(faults.contains(fault), "{fault}");
    }
}

/// And so is a result that never reaches the wire, whatever the record believes.
#[test]
fn a_result_that_is_lost_on_its_way_is_caught() {
    fn faults<P: Peer>() -> String
    where
        <P::Machine as LiveMachine>::NativeEvent: Clone + std::fmt::Debug,
        <P::Machine as LiveMachine>::NativeControl: std::fmt::Debug,
    {
        let faults = (0..100).filter_map(|seed| {
            let mut world = World::<P>::new();
            world.loses = true;
            ops(seed).iter().for_each(|op| world.does(*op));
            world.ends()
        });
        faults.collect::<Vec<_>>().join("\n")
    }
    let peers = [
        ("Realtime", faults::<RealtimePeer<false>>()),
        ("Realtime, pressed", faults::<RealtimePeer<true>>()),
        ("Gemini", faults::<GeminiPeer<false>>()),
        ("GPT Live", faults::<GptLivePeer>()),
    ];
    for (peer, faults) in peers {
        assert!(faults.contains("never went"), "{peer}: {faults}");
    }
}

/// Calls that once went wrong, the shortest of each.
#[test]
fn calls_that_once_failed_keep_every_law() {
    use Op::{Cough, Cut, Give, Pass, Speak, Write};
    let realtime: [&[Op]; 5] = [
        // A cut that comes as the next reply begins is not that one's.
        &[Speak(1, 0), Pass(11), Cut, Speak(1, 0)],
        // Text written during a reply, which the answer to the next question leaves out.
        &[Speak(9, 0), Pass(16), Write(0), Pass(2), Speak(20, 0)],
        // A request for a reply that crosses the provider's own.
        &[Speak(19, 2), Pass(19), Write(0), Pass(5), Speak(1, 0)],
        // Two texts at once: a reply to the first does not answer the second.
        &[Write(0), Write(0)],
        // Speech longer than 30 seconds while a tool result waits.
        &[Speak(3, 1), Pass(12), Speak(350, 0), Pass(50), Give(0)],
    ];
    let gemini: [&[Op]; 4] = [
        // One result of an earlier reply waits for a tool that never ends.
        &[
            Speak(1, 2),
            Pass(12),
            Give(0),
            Speak(1, 1),
            Pass(20),
            Give(1),
        ],
        // The app sends one of two results on its own while the person speaks.
        &[Speak(1, 2), Pass(12), Speak(9, 0), Pass(2), Give(0)],
        // Speech longer than 30 seconds while a tool result waits.
        &[Speak(3, 1), Pass(12), Speak(350, 0), Pass(50), Give(0)],
        // A noise the provider takes for speech and answers while a tool waits.
        &[Speak(1, 1), Pass(12), Cough(true)],
    ];
    let gpt_live: [&[Op]; 1] = [
        // Speech longer than 30 seconds while a tool result waits.
        &[Speak(3, 1), Pass(12), Speak(350, 0), Pass(50), Give(0)],
    ];
    let realtime = realtime.map(|ops| (ops, play::<RealtimePeer<false>>(ops)));
    let gemini = gemini.map(|ops| (ops, play::<GeminiPeer<false>>(ops)));
    let gpt_live = gpt_live.map(|ops| (ops, play::<GptLivePeer>(ops)));
    let pressed: [&[Op]; 1] = [
        // A reply that was asked for before the person spoke begins once they stopped.
        &[Write(1), Speak(1, 0), Pass(12), Give(0)],
    ];
    let pressed = pressed.map(|ops| (ops, play::<RealtimePeer<true>>(ops)));
    let mut report = String::new();
    let calls = realtime.into_iter().chain(pressed);
    for (ops, why) in calls.chain(gemini).chain(gpt_live) {
        if let Some(why) = why {
            let _ = writeln!(report, "{ops:?}\n  {why}");
        }
    }
    assert!(report.is_empty(), "{report}");
}

/// An application may never answer some of its calls. That costs it those calls, and
/// not the session.
#[test]
fn tools_that_never_end_do_not_end_the_call() {
    let ops = [Op::Speak(3, 1), Op::Pass(25)].repeat(12);
    let ended = [
        ("Realtime", play::<RealtimePeer<false>>(&ops)),
        ("Gemini", play::<GeminiPeer<false>>(&ops)),
        ("GPT Live", play::<GptLivePeer>(&ops)),
    ];
    for (who, why) in ended {
        assert_eq!(why, None, "{who}");
    }
}
