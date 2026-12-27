use std::time::Duration;

use serde_json::{Value, json};

use super::*;
use crate::live::tests::Bench;
use crate::live::{LiveSetup, ReplyEndReason};
use crate::providers::gemini::live::GeminiLive;

/// A call on Rig's own Gemini machine, whose record decides.
struct Desk {
    bench: Bench<GeminiLive>,
    calls: Calls,
    kind: Kind,
    /// The calls that run, by the provider's id.
    ran: Vec<(String, u64)>,
    unconfirmed: usize,
    saved: Vec<Step>,
}

fn order(id: &str) -> Value {
    json!({"toolCall": {"functionCalls": [{"id": id, "name": "order", "args": {"n": 1}}]}})
}

fn voice(kind: &str) -> Value {
    json!({"voiceActivity": {"type": kind}})
}

fn starts() -> Value {
    voice("ACTIVITY_START")
}

fn stops() -> Value {
    voice("ACTIVITY_END")
}

fn says() -> Value {
    json!({"serverContent": {"outputTranscription": {"text": "Paris."}}})
}

fn done() -> Value {
    json!({"serverContent": {"turnComplete": true}})
}

/// A tool that changes something, and that nobody is asked about.
fn free() -> Kind {
    Kind::changes(Approval::NotNeeded)
}

fn second(n: u64) -> Duration {
    Duration::from_secs(n)
}

impl Desk {
    fn new(kind: Kind) -> Self {
        let setup = LiveSetup {
            model: "gemini-4-live".into(),
            ..LiveSetup::default()
        };
        let machine = GeminiLive::new(setup);
        let calls = Calls::new(crate::live::LiveMachine::capabilities(&machine).habits);
        let mut desk = Self {
            bench: Bench::open(machine),
            calls,
            kind,
            ran: Vec::new(),
            unconfirmed: 0,
            saved: Vec::new(),
        };
        desk.read([json!({"setupComplete": {}})]);
        desk
    }

    fn reads() -> Self {
        Self::new(Kind::reads())
    }

    fn now(&self) -> Duration {
        crate::session::Clock::now(&self.bench.clock)
    }

    /// Each frame is judged whole before anything goes out.
    fn read(&mut self, frames: impl IntoIterator<Item = Value>) {
        for frame in frames {
            self.bench.read([frame]);
            self.goes_on();
        }
    }

    fn pass(&mut self, time: Duration) {
        self.bench.clock.advance(time);
        self.goes_on();
    }

    fn goes_on(&mut self) {
        let now = self.now();
        loop {
            for event in self.bench.told() {
                self.calls.hears(now, &event);
                if let LiveEvent::ToolCall {
                    reply,
                    call,
                    name,
                    arguments,
                } = event
                {
                    let mut args = serde_json::from_str(&arguments).unwrap_or_default();
                    let quotes = take_quote(&mut args);
                    let asked = Asked {
                        reply,
                        call,
                        tool: name,
                        args,
                        quotes,
                    };
                    self.calls.asked(now, asked, self.kind.clone());
                }
            }
            match self.calls.next(now) {
                None => return,
                Some(Act::Save(steps)) => {
                    for step in steps {
                        self.saved.retain(|saved| saved.id != step.id);
                        self.saved.push(step);
                    }
                    self.calls.saved();
                }
                Some(Act::Run(permit)) => {
                    let step = self.calls.step(permit.id());
                    let call = step
                        .map(|step| step.made_by.call.clone())
                        .unwrap_or_default();
                    self.ran.push((call, permit.id()));
                }
                Some(Act::Tell(tells)) => self.bench.tell(tells),
                Some(Act::Unconfirmed(_)) => self.unconfirmed += 1,
                Some(Act::Ask(_) | Act::Stop(_)) => {}
            }
        }
    }

    /// The tool of the call `call` is done.
    fn ends(&mut self, call: &str) {
        self.ends_as(call, End::Done("Paris is open.".into()));
    }

    fn ends_as(&mut self, call: &str, end: End) {
        let id = self
            .ran
            .iter()
            .find(|(of, _)| of == call)
            .map(|(_, id)| *id);
        let now = self.now();
        let known = self.calls.ended(now, id.unwrap_or_default(), end);
        assert_eq!(known, Ok(()));
        self.goes_on();
    }

    fn ran(&self) -> Vec<&str> {
        self.ran.iter().map(|(call, _)| call.as_str()).collect()
    }

    /// The calls answered in each message, and what notes said.
    fn told(&self) -> Vec<Vec<String>> {
        let of = |frame: Value| {
            let results = frame.pointer("/toolResponse/functionResponses")?;
            let ids = results.as_array()?.iter();
            let id = |result: &Value| Some(result.get("id")?.as_str()?.to_owned());
            Some(ids.filter_map(id).collect())
        };
        self.bench.sent().into_iter().filter_map(of).collect()
    }

    /// All that was said to the model, a string for each message.
    fn texts(&self) -> Vec<String> {
        let of = |frame: Value| {
            let told = frame
                .get("toolResponse")
                .or(frame.pointer("/realtimeInput/text"))?;
            Some(told.to_string())
        };
        self.bench.sent().into_iter().filter_map(of).collect()
    }
}

/// A result that comes between a question and its answer is taken for part of the
/// question, and never told.
#[test]
fn a_result_waits_for_the_answer_to_what_the_person_asked_meanwhile() {
    let called = || {
        let mut desk = Desk::reads();
        desk.read([starts(), stops(), order("c1"), done()]);
        desk
    };
    let mut desk = called();
    desk.ends("c1");
    assert_eq!(desk.told(), [["c1"]], "nobody asked anything");

    // Done while they speak, before the answer, and during it.
    for given in 0..3 {
        let mut desk = called();
        for (at, frame) in [starts(), stops(), says()].into_iter().enumerate() {
            desk.read([frame]);
            if at == given {
                desk.ends("c1");
            }
            assert!(desk.told().is_empty(), "{given} {at}");
        }
        desk.read([done()]);
        assert_eq!(desk.told(), [["c1"]], "{given}");
    }

    // The end of the reply they speak over does not answer them.
    let mut desk = called();
    let interrupted = json!({"serverContent": {"interrupted": true}});
    desk.read([says(), starts(), interrupted, done()]);
    desk.ends("c1");
    assert!(desk.told().is_empty());

    // A cough gets no answer.
    let mut desk = called();
    desk.read([starts(), stops()]);
    desk.ends("c1");
    desk.pass(second(4));
    assert!(desk.told().is_empty());
    desk.pass(second(1));
    assert_eq!(desk.told(), [["c1"]]);

    // A model that calls a tool waits for this side, also for what is held.
    let mut desk = called();
    desk.read([starts(), stops()]);
    desk.ends("c1");
    desk.read([order("c2")]);
    assert_eq!(desk.told(), [["c1"]]);
    desk.ends("c2");
    assert_eq!(desk.told(), [["c1"], ["c2"]]);

    // A call that crosses the start of speech frees nobody.
    let mut desk = called();
    desk.read([starts()]);
    desk.ends("c1");
    desk.read([order("c2")]);
    assert!(desk.told().is_empty());
}

/// The provider drops the answer to a call it took back. What came of it is told all the same.
#[test]
fn what_a_withdrawn_call_did_is_told_as_a_note() {
    let mut desk = Desk::reads();
    desk.read([starts(), stops(), order("c1"), done(), starts(), stops()]);
    desk.ends("c1");
    desk.read([
        json!({"toolCallCancellation": {"ids": ["c1"]}}),
        says(),
        done(),
    ]);
    assert!(desk.told().is_empty());
    assert_eq!(desk.texts().len(), 1);
    assert!(
        desk.texts()
            .iter()
            .all(|text| text.contains("Paris is open"))
    );
}

/// Speech longer than 30 seconds still holds a result until the person stops and is
/// answered. If the end is never told, it goes after the bound.
#[test]
fn long_speech_holds_a_result() {
    let called = || {
        let mut desk = Desk::reads();
        desk.read([starts(), stops(), order("c1"), done(), starts()]);
        desk.ends("c1");
        desk
    };
    let mut desk = called();
    desk.pass(second(45));
    assert!(desk.told().is_empty(), "still speaking at 45s");
    desk.read([stops(), says(), done()]);
    assert_eq!(desk.told(), [["c1"]]);
    let mut desk = called();
    desk.pass(second(120));
    assert_eq!(desk.told(), [["c1"]]);
}

/// A model that is told one of two results speaks of both.
#[test]
fn the_results_of_one_reply_go_together_and_in_order() {
    let called = || {
        let mut desk = Desk::reads();
        desk.read([order("c1"), order("c2")]);
        desk
    };
    let mut desk = called();
    desk.ends("c2");
    assert!(desk.told().is_empty());
    desk.ends("c1");
    assert_eq!(desk.told(), [["c1", "c2"]]);

    // One that takes long gets a receipt, and its result follows as a note.
    let mut desk = called();
    desk.ends("c2");
    desk.pass(second(3));
    assert_eq!(desk.told(), [["c1", "c2"]]);
    desk.read([says(), done()]);
    desk.ends("c1");
    assert!(
        desk.texts()
            .last()
            .is_some_and(|text| text.contains("About your call c1"))
    );

    // One that is withdrawn is not waited for.
    let mut desk = called();
    desk.ends("c2");
    desk.read([json!({"toolCallCancellation": {"ids": ["c1"]}})]);
    assert_eq!(desk.told(), [["c2"]]);
}

/// The call that started all this: the booking is done while the caller speaks, and the model,
/// which was not told, asks for it again. Its request must not free the held result only to
/// run beside it.
#[test]
fn a_change_asked_for_again_while_its_result_is_held_does_not_run() {
    let mut desk = Desk::new(free());
    desk.read([starts(), stops(), order("c1"), done(), starts()]);
    desk.ends("c1");
    desk.read([stops(), order("c2")]);
    assert_eq!(desk.ran(), ["c1"]);
    assert_eq!(desk.told(), [["c1", "c2"]], "both in one message");
    assert!(desk.texts().iter().all(|text| text.contains("was not run")));
    // Once that was told, one more is a wish.
    desk.read([says()]);
    desk.pass(second(1));
    desk.read([done(), starts(), stops(), order("c3")]);
    assert_eq!(desk.ran(), ["c1", "c3"]);
}

#[test]
fn a_repeat_with_keys_runs_only_for_the_latest_unused_key() {
    let quoting = |id: &str, key: &str| {
        json!({"toolCall": {"functionCalls": [
            {"id": id, "name": "order", "args": {"n": 1, AFTER: key}}]}})
    };
    let mut desk = Desk::new(Kind {
        keyed: true,
        ..free()
    });
    desk.read([order("c1"), done()]);
    desk.ends("c1");
    assert!(desk.texts().iter().all(|text| text.contains("key: k1")));
    desk.pass(second(9));
    // However long ago it was told: without the key, or with another's, it does not run.
    desk.read([order("c2"), done(), quoting("c3", "k7"), done()]);
    assert_eq!(desk.ran(), ["c1"]);
    desk.read([quoting("c4", "k1"), done()]);
    assert_eq!(desk.ran(), ["c1", "c4"]);
    desk.ends("c4");
    // The key is spent. The answer to it names no other.
    desk.read([quoting("c5", "k1"), done()]);
    assert_eq!(desk.ran(), ["c1", "c4"]);
    let last = desk.texts().pop().unwrap_or_default();
    assert!(
        last.contains("Nothing is left to do") && !last.contains(AFTER),
        "{last}"
    );
}

#[test]
fn equal_calls_in_one_breath_all_run() {
    let mut desk = Desk::new(free());
    let two = json!({"toolCall": {"functionCalls": [
        {"id": "c1", "name": "order", "args": {"n": 1}},
        {"id": "c2", "name": "order", "args": {"n": 1}}]}});
    desk.read([two]);
    desk.ends("c1");
    desk.ends("c2");
    assert_eq!(desk.ran(), ["c1", "c2"]);
}

/// What happened, in the words every machine tells it.
struct Talk(Calls, u64);

impl Talk {
    fn new(habits: Habits) -> Self {
        let mut calls = Calls::new(habits);
        calls.opens(Duration::ZERO);
        Self(calls, 0)
    }

    fn at(&self) -> Duration {
        Duration::from_millis(self.1)
    }

    fn hears(&mut self, event: LiveEvent) -> &mut Self {
        self.1 += 1_000;
        self.0.hears(self.at(), &event);
        self
    }

    fn asks(&mut self, reply: u64, call: &str, tool: &str, args: Value, kind: Kind) -> u64 {
        self.1 += 1_000;
        let asked = Asked {
            reply,
            call: call.into(),
            tool: tool.into(),
            args,
            quotes: None,
        };
        self.0.asked(self.at(), asked, kind)
    }

    fn ended(&mut self, now: Duration, id: u64, end: End) {
        assert_eq!(self.0.ended(now, id, end), Ok(()));
    }

    fn acts(&mut self) -> Vec<Act> {
        let now = self.at();
        let mut acts = Vec::new();
        while let Some(act) = self.0.next(now) {
            match act {
                Act::Save(_) => self.0.saved(),
                act => acts.push(act),
            }
        }
        acts
    }

    fn runs(&mut self) -> Vec<u64> {
        let run = |act: Act| match act {
            Act::Run(permit) => Some(permit.id()),
            _ => None,
        };
        self.acts().into_iter().filter_map(run).collect()
    }

    fn told(&mut self) -> Vec<String> {
        let tell = |act: Act| match act {
            Act::Tell(tells) => tells.into_iter().map(|tell| tell.text).collect(),
            _ => Vec::new(),
        };
        self.acts().into_iter().flat_map(tell).collect()
    }
}

fn replies(reply: u64) -> LiveEvent {
    LiveEvent::ReplyStarted { reply }
}

fn over(reply: u64) -> LiveEvent {
    LiveEvent::ReplyEnded {
        reply,
        status: ReplyStatus::Completed,
        why: ReplyEndReason::Provider,
    }
}

fn speaks_in(reply: u64) -> LiveEvent {
    LiveEvent::said_delta(reply, "It is done.".into())
}

const REALTIME: Habits = Habits {
    reads_before_reply: true,
    in_call_order: false,
    duplex: false,
    between_replies: true,
    lasting: false,
};

/// Realtime can begin a reply over ours without a word of the old one's end.
#[test]
fn a_replaced_reply_leaves_nothing_untold() {
    let mut talk = Talk::new(REALTIME);
    talk.hears(replies(1));
    let id = talk.asks(1, "c1", "order", json!({}), free());
    talk.hears(over(1));
    assert_eq!(talk.runs(), [id]);
    let now = talk.at();
    talk.ended(now, id, End::Done("One coffee.".into()));
    assert_eq!(talk.told().len(), 1);
    talk.hears(replies(2)).hears(replies(3));
    assert!(talk.told().is_empty(), "not into the new reply");
    talk.hears(over(3));
    assert_eq!(talk.told().len(), 1, "told again by itself");
    // And a repeat of a model that did not hear of it does not run.
    talk.hears(replies(4)).hears(replies(5));
    talk.asks(5, "c2", "order", json!({}), free());
    assert!(talk.runs().is_empty());
}

/// The end of a reply from before the person spoke does not answer them.
#[test]
fn an_older_reply_does_not_free_the_floor() {
    let mut talk = Talk::new(Habits::default());
    talk.hears(replies(1));
    let id = talk.asks(1, "c1", "look", json!({}), free());
    assert_eq!(talk.runs(), [id]);
    talk.hears(LiveEvent::PersonStarted {
        item: None,
        stop_follows: true,
    });
    talk.hears(LiveEvent::PersonStopped);
    let now = talk.at();
    talk.ended(now, id, End::Done("Open.".into()));
    talk.hears(over(1));
    assert!(talk.told().is_empty());
    talk.hears(replies(2)).hears(speaks_in(2)).hears(over(2));
    assert_eq!(talk.told().len(), 1);
}

/// Told twice, and nothing shows that it was heard: the host hears of it, and a new model does.
#[test]
fn what_nothing_confirms_is_an_event_and_not_silence() {
    let mut talk = Talk::new(Habits::default());
    talk.hears(replies(1));
    let id = talk.asks(1, "c1", "order", json!({}), free());
    talk.hears(over(1));
    assert_eq!(talk.runs(), [id]);
    let now = talk.at();
    talk.ended(now, id, End::Done("One coffee.".into()));
    let mut acts = Vec::new();
    for _ in 0..60 {
        talk.1 += 1_000;
        acts.extend(talk.acts());
    }
    let tells = acts
        .iter()
        .filter(|act| matches!(act, Act::Tell(_)))
        .count();
    let lost = acts
        .iter()
        .filter(|act| matches!(act, Act::Unconfirmed(_)))
        .count();
    assert_eq!((tells, lost), (2, 1), "never a third time");
    talk.0.closes();
    let now = talk.at();
    assert!(
        talk.0
            .facts(now)
            .iter()
            .any(|fact| fact.contains("One coffee."))
    );
}

#[test]
fn a_stop_covers_what_waits_and_the_reply_under_way() {
    let mut talk = Talk::new(Habits::default());
    talk.hears(replies(1));
    let held = Kind {
        approval: Approval::Needed,
        ..free()
    };
    let id = talk.asks(1, "c1", "pay", json!({}), held);
    assert!(matches!(talk.acts().as_slice(), [Act::Ask(asked)] if *asked == id));
    let now = talk.at();
    talk.0.stop(now);
    talk.0.verdict(now, id, Consent::Granted);
    talk.asks(1, "c2", "order", json!({}), free());
    assert!(talk.runs().is_empty(), "a yes does not outlive a stop");
    talk.hears(over(1)).hears(LiveEvent::PersonStarted {
        item: None,
        stop_follows: true,
    });
    talk.hears(LiveEvent::PersonStopped).hears(replies(2));
    let next = talk.asks(2, "c3", "order", json!({}), free());
    assert_eq!(
        talk.runs(),
        [next],
        "what they ask for later is another wish"
    );
}

/// The first call is refused by its service while an equal one waits for it. A later change of
/// the same tool must not be undone by the older wish.
#[test]
fn a_call_that_waited_does_not_land_after_a_later_change() {
    let mut talk = Talk::new(Habits::default());
    talk.hears(replies(1));
    let first = talk.asks(1, "c1", "set", json!({"to": 1}), free());
    assert_eq!(talk.runs(), [first]);
    let waits = talk.asks(1, "c2", "set", json!({"to": 1}), free());
    let later = talk.asks(1, "c3", "set", json!({"to": 2}), free());
    assert!(talk.runs().is_empty(), "one change of a tool at a time");
    let now = talk.at();
    talk.ended(now, first, End::NotRun("Closed.".into()));
    let ran = talk.runs();
    assert_eq!(ran.first(), Some(&waits), "their order is kept: {ran:?}");
    talk.ended(now, waits, End::Done("1".into()));
    assert_eq!(talk.runs(), [later]);
}

#[test]
fn unknown_never_replaces_done_and_a_late_answer_replaces_unknown() {
    let limit = Some(second(3));
    let mut talk = Talk::new(Habits::default());
    talk.hears(replies(1));
    let id = talk.asks(1, "c1", "order", json!({}), Kind { limit, ..free() });
    talk.hears(over(1));
    assert_eq!(talk.runs(), [id]);
    talk.1 += 3_000;
    assert!(talk.told().iter().all(|text| text.contains("unknown")));
    let now = talk.at();
    talk.ended(now, id, End::Done("One coffee.".into()));
    talk.ended(now, id, End::Unknown("Lost.".into()));
    assert!(matches!(
        talk.0.step(id).and_then(Step::end),
        Some(End::Done(_))
    ));
    assert_eq!(talk.told().len(), 1, "it is told, although unknown was");
}

/// The same on a host whose model reads all of it again, where an end may still be replaced
/// until it is told.
#[test]
fn unknown_never_replaces_done_on_a_lasting_record() {
    let mut talk = Talk::new(Habits {
        lasting: true,
        ..Habits::default()
    });
    talk.hears(replies(1));
    let id = talk.asks(1, "c1", "order", json!({}), free());
    talk.hears(over(1));
    assert_eq!(talk.runs(), [id]);
    let now = talk.at();
    talk.ended(now, id, End::Done("One coffee.".into()));
    talk.ended(now, id, End::Unknown("Lost.".into()));
    assert!(matches!(
        talk.0.step(id).and_then(Step::end),
        Some(End::Done(_))
    ));
}

/// Wherever the process ends, a restart from what was saved runs no change again, and every
/// call comes to an end.
#[test]
fn a_restart_runs_no_change_again() {
    let mut desk = Desk::new(free());
    desk.read([order("c1"), done()]);
    let running = desk.saved.clone();
    desk.ends("c1");
    for (saved, word) in [(running, "unknown"), (desk.saved.clone(), "Paris is open")] {
        let saved = serde_json::to_string(&saved).and_then(|text| serde_json::from_str(&text));
        let saved: Vec<Step> = saved.unwrap_or_default();
        assert!(!saved.is_empty());
        let mut calls = Calls::restored(Habits::default(), saved, Duration::ZERO);
        let facts = calls.facts(Duration::ZERO);
        assert!(
            facts.iter().any(|fact| fact.contains(word)),
            "{word}: {facts:?}"
        );
        let mut talk = Talk(calls, 0);
        assert!(talk.runs().is_empty());
    }
}

/// Nothing is handed out before what it follows from is saved.
#[test]
fn a_start_is_saved_first() {
    let mut calls = Calls::new(Habits::default());
    calls.opens(Duration::ZERO);
    let asked = Asked {
        reply: 1,
        call: "c1".into(),
        tool: "order".into(),
        args: json!({}),
        quotes: None,
    };
    calls.asked(Duration::ZERO, asked, free());
    let Some(Act::Save(steps)) = calls.next(Duration::ZERO) else {
        panic!("the start is not saved");
    };
    assert!(steps.iter().all(|step| step.phase == Phase::Running));
    assert!(calls.next(Duration::ZERO).is_none(), "it is not saved yet");
    calls.saved();
    assert!(matches!(calls.next(Duration::ZERO), Some(Act::Run(_))));
}

/// A stop pressed while a connection is being opened counts for what its model goes on with.
#[test]
fn a_stop_counts_while_a_connection_is_opened() {
    let mut talk = Talk::new(Habits::default());
    talk.0.closes();
    let now = talk.at();
    talk.0.stop(now);
    talk.0.opens(now);
    talk.hears(replies(1));
    talk.asks(1, "c1", "order", json!({}), free());
    assert!(talk.runs().is_empty());
    talk.hears(over(1)).hears(replies(2));
    let next = talk.asks(2, "c2", "order", json!({}), free());
    assert_eq!(talk.runs(), [next], "it covers one reply");
}

/// "Was done since" only of what was, "running" only of what runs, and nothing of what was
/// refused.
#[test]
fn a_read_is_out_of_date_only_by_what_may_have_changed() {
    let read = Kind::reads();
    let ends = [
        (Some(End::Done("1".into())), "was done since"),
        (Some(End::Unknown("Lost.".into())), "unknown whether"),
        (None, "is still running"),
        (Some(End::NotRun("Closed.".into())), ""),
    ];
    for (end, says) in ends {
        let mut talk = Talk::new(Habits::default());
        talk.hears(replies(1));
        let look = talk.asks(1, "c1", "look", json!({}), read.clone());
        let change = talk.asks(1, "c2", "order", json!({}), free());
        assert_eq!(talk.runs(), [look, change]);
        let now = talk.at();
        if let Some(end) = end {
            talk.ended(now, change, end);
        }
        talk.ended(now, look, End::Done("Open.".into()));
        talk.1 += 3_000;
        let told = talk.told();
        let text = told.iter().find(|text| text.ends_with("Open.")).cloned();
        let text = text.unwrap_or_default();
        match says {
            "" => assert_eq!(text, "Open."),
            says => assert!(text.contains(says), "{says}: {told:?}"),
        }
    }
}

/// What waits its turn is not said to run, and what may have run is not said not to have.
#[test]
fn a_receipt_says_what_the_call_does() {
    let mut talk = Talk::new(Habits::default());
    talk.hears(replies(1));
    let first = talk.asks(1, "c1", "set", json!({"to": 1}), free());
    talk.asks(1, "c2", "set", json!({"to": 2}), free());
    let look = Kind::reads();
    let look = talk.asks(1, "c3", "look", json!({}), look);
    assert_eq!(talk.runs(), [first, look]);
    let now = talk.at();
    talk.ended(now, look, End::Done("Open.".into()));
    talk.1 += 3_000;
    let told = talk.told();
    let [runs, waits, ..] = told.as_slice() else {
        panic!("{told:?}");
    };
    assert!(
        runs.contains("still running") && waits.contains("waits its turn"),
        "{told:?}"
    );
}

/// A program that ends at any point of a call goes on with the same decision: what the model
/// heard is saved with the step, or follows from it.
#[test]
fn a_repeat_is_judged_the_same_after_a_restart() {
    let heard = |restart: bool| {
        let mut talk = Talk::new(Habits::default());
        talk.hears(replies(1));
        let id = talk.asks(1, "c1", "order", json!({}), free());
        talk.hears(over(1));
        talk.runs();
        let now = talk.at();
        talk.ended(now, id, End::Done("One coffee.".into()));
        talk.acts();
        talk.hears(replies(2)).hears(speaks_in(2)).hears(over(2));
        talk.acts();
        if restart {
            let saved = serde_json::to_string(&talk.0.steps().collect::<Vec<_>>());
            let saved = saved.and_then(|text| serde_json::from_str::<Vec<Step>>(&text));
            talk.0 = Calls::restored(Habits::default(), saved.unwrap_or_default(), now);
        } else {
            talk.0.closes();
        }
        let facts = talk.0.facts(now);
        talk.0.opens(now);
        talk.hears(replies(3));
        talk.asks(3, "c2", "order", json!({}), free());
        (facts, talk.runs())
    };
    assert_eq!(heard(true), heard(false));
}

/// A model that surely read of the first, on any wire, still has to give the key.
#[test]
fn what_a_new_model_was_told_is_no_key() {
    let mut talk = Talk::new(Habits::default());
    let keyed = Kind {
        keyed: true,
        ..free()
    };
    talk.hears(replies(1));
    let id = talk.asks(1, "c1", "order", json!({}), keyed.clone());
    assert_eq!(talk.runs(), [id]);
    let now = talk.at();
    talk.ended(now, id, End::Done("One coffee.".into()));
    talk.0.closes();
    assert!(
        talk.0
            .facts(now)
            .iter()
            .any(|fact| fact.contains("key: k1"))
    );
    talk.0.opens(now);
    talk.hears(replies(2));
    talk.asks(2, "c2", "order", json!({}), keyed);
    assert!(talk.runs().is_empty());
    // Nor is it where the wire proves that the reply had read the result.
    let mut talk = Talk::new(REALTIME);
    let keyed = Kind {
        keyed: true,
        ..free()
    };
    talk.hears(replies(1));
    let id = talk.asks(1, "c1", "order", json!({}), keyed.clone());
    talk.hears(over(1));
    assert_eq!(talk.runs(), [id]);
    let now = talk.at();
    talk.ended(now, id, End::Done("One coffee.".into()));
    assert_eq!(talk.told().len(), 1);
    talk.hears(replies(2))
        .hears(speaks_in(2))
        .hears(over(2))
        .hears(replies(3));
    talk.asks(3, "c2", "order", json!({}), keyed);
    assert!(talk.runs().is_empty());
}

/// A provider may tell only that it stopped a reply for the person, and never when they are
/// done.
#[test]
fn a_bare_interruption_does_not_hold_a_result_for_long() {
    let mut desk = Desk::reads();
    desk.read([starts(), stops(), order("c1"), done()]);
    desk.read([json!({"serverContent": {"interrupted": true}}), done()]);
    desk.ends("c1");
    assert!(desk.told().is_empty());
    desk.pass(second(5));
    assert_eq!(desk.told(), [["c1"]]);
}

/// The provider takes the call back while its result is on the way, and drops that.
#[test]
fn a_result_that_crosses_a_withdrawal_is_told_again() {
    let mut desk = Desk::new(free());
    desk.read([order("c1"), done()]);
    desk.ends("c1");
    let withdrawn = || json!({"toolCallCancellation": {"ids": ["c1"]}});
    desk.read([withdrawn(), withdrawn()]);
    desk.pass(Duration::from_millis(500));
    assert_eq!(
        desk.texts().len(),
        2,
        "once as an answer and once as a note"
    );
}

/// The provider reports speech a little late. A result that was sent into it is lost, and the
/// answer to the person says nothing of it.
#[test]
fn a_result_sent_as_the_person_begins_to_speak_is_told_again() {
    let millis = Duration::from_millis;
    for (reported, times) in [(millis(200), 2), (millis(900), 1)] {
        let mut desk = Desk::new(free());
        desk.read([order("c1"), done()]);
        desk.ends("c1");
        assert_eq!(desk.texts().len(), 1);
        desk.pass(reported);
        desk.read([starts(), stops()]);
        desk.pass(millis(400));
        desk.read([says(), done()]);
        assert_eq!(desk.texts().len(), times, "speech told after {reported:?}");
    }
}

/// Two alike were wanted, the program ended during the first, and nobody knows whether it was
/// done. The second is not run on top of it.
#[test]
fn a_restart_does_not_run_the_twin_of_an_unknown_change() {
    let mut talk = Talk::new(Habits::default());
    talk.hears(replies(1));
    let now = talk.at();
    let asked = |call: &str| Asked {
        reply: 1,
        call: call.into(),
        tool: "order".into(),
        args: json!({}),
        quotes: None,
    };
    let first = talk.0.asked(now, asked("c1"), free());
    talk.0.asked(now, asked("c2"), free());
    assert_eq!(talk.runs(), [first]);
    let saved: Vec<Step> = talk.0.steps().cloned().collect();
    talk.0 = Calls::restored(Habits::default(), saved, now);
    talk.0.opens(now);
    assert!(talk.runs().is_empty());
}

/// Calls on one screen each see what the one before them did.
#[test]
fn calls_in_one_lane_take_turns_whatever_their_tools() {
    let mut talk = Talk::new(Habits::default());
    talk.hears(replies(1));
    let on_screen = |reads| Kind {
        reads,
        lane: Some("screen".into()),
        ..free()
    };
    let calls = [("press", false), ("look", true), ("press", false)];
    let ids = calls.map(|(tool, reads)| {
        let args = json!({"at": talk.1});
        talk.asks(1, &format!("c{}", talk.1), tool, args, on_screen(reads))
    });
    for id in ids {
        assert_eq!(talk.runs(), [id]);
        let now = talk.at();
        talk.ended(now, id, End::Done("ok".into()));
    }
}

/// The call that used the key was refused by its service: the key still counts.
#[test]
fn a_key_is_spent_only_by_what_was_done() {
    let quoting = |id: &str| {
        json!({"toolCall": {"functionCalls": [
            {"id": id, "name": "order", "args": {"n": 1, AFTER: "k1"}}]}})
    };
    let mut desk = Desk::new(Kind {
        keyed: true,
        ..free()
    });
    desk.read([order("c1"), done()]);
    desk.ends("c1");
    desk.read([quoting("c2"), done()]);
    desk.ends_as("c2", End::NotRun("Closed.".into()));
    desk.read([quoting("c3"), done()]);
    assert_eq!(desk.ran(), ["c1", "c2", "c3"]);
}

/// The provider, or the application, may tell of the stop after the model answered it.
#[test]
fn a_call_just_before_the_stop_is_told_answers_the_person() {
    let mut desk = Desk::reads();
    desk.read([starts()]);
    desk.pass(second(2));
    desk.read([order("c1"), stops()]);
    desk.ends("c1");
    assert_eq!(desk.told(), [["c1"]]);
}

/// Nobody answers for long, the result goes, and then comes the answer to the question: the
/// result was taken for a part of that.
#[test]
fn what_was_sent_before_a_late_answer_is_told_once_more() {
    let mut desk = Desk::new(free());
    desk.read([starts(), stops(), order("c1"), done(), starts(), stops()]);
    desk.ends("c1");
    desk.pass(second(5));
    assert_eq!(desk.texts().len(), 1, "nobody waits for ever");
    desk.pass(second(1));
    desk.read([says(), done()]);
    assert_eq!(desk.texts().len(), 2, "told again once the answer is over");
    desk.pass(second(1));
    desk.read([says(), done()]);
    desk.pass(second(60));
    assert_eq!((desk.texts().len(), desk.unconfirmed), (2, 0));
}

/// A conversation that the host sends whole: its own gates let a call begin, and what is in it
/// was told.
const LASTING: Habits = Habits {
    reads_before_reply: false,
    in_call_order: false,
    duplex: false,
    between_replies: false,
    lasting: true,
};

fn gated() -> Kind {
    Kind {
        independent: true,
        approval: Approval::Needed,
        ..free()
    }
}

/// The promise of a receipt outlives the program, whatever the call was doing.
#[test]
fn a_receipt_is_kept_over_a_restart() {
    for (begins, ends, says) in [
        (false, false, "before it started"),
        (true, false, "unknown"),
        (true, true, "One coffee."),
    ] {
        let mut talk = Talk::new(LASTING);
        let id = talk.asks(1, "0", "order", json!({}), gated());
        talk.acts();
        let now = talk.at();
        talk.0.told(now, id);
        if begins {
            talk.0.verdict(now, id, Consent::Granted);
            assert_eq!(talk.runs(), [id]);
        }
        if ends {
            talk.ended(now, id, End::Done("One coffee.".into()));
        }
        let saved: Vec<Step> = talk
            .0
            .steps()
            .filter(|step| step.is_open())
            .cloned()
            .collect();
        assert_eq!(saved.len(), 1);
        talk.0 = Calls::restored(LASTING, saved, now);
        assert_eq!(talk.0.owed().count(), 1);
        assert!(
            talk.0.says(id).is_some_and(|text| text.contains(says)),
            "{says}"
        );
        assert!(talk.runs().is_empty());
        talk.0.told(now, id);
        assert_eq!(talk.0.owed().count(), 0);
        talk.0.forget();
        assert_eq!(talk.0.steps().count(), 0);
    }
}

/// The model got a receipt and asks again: that waits, and is answered with the first.
#[test]
fn a_repeat_after_a_receipt_waits_for_the_first() {
    let mut talk = Talk::new(LASTING);
    let first = talk.asks(1, "0", "order", json!({}), gated());
    talk.acts();
    let now = talk.at();
    talk.0.verdict(now, first, Consent::Granted);
    assert_eq!(talk.runs(), [first]);
    talk.0.told(now, first);
    let again = talk.asks(2, "0", "order", json!({}), gated());
    talk.acts();
    assert!(talk.0.step(again).is_some_and(Step::is_undecided));
    talk.ended(now, first, End::Done("One coffee.".into()));
    assert!(talk.runs().is_empty());
    assert!(talk.0.step(again).is_some_and(Step::is_repeat));
    // Once both are told, one more is a wish.
    talk.0.told(now, first);
    talk.0.told(now, again);
    let more = talk.asks(3, "0", "order", json!({}), gated());
    talk.acts();
    let now = talk.at();
    talk.0.verdict(now, more, Consent::Granted);
    assert_eq!(talk.runs(), [more]);
}

/// A schema that could not take the argument, or has its own, is left alone.
#[test]
fn a_key_is_offered_where_the_schema_takes_it() {
    let mut plain = json!({"type": "object", "additionalProperties": true});
    assert!(offer(&mut plain) && plain.pointer("/properties/rig_after/type").is_some());
    assert!(!offer(&mut plain), "once");
    for other in [
        json!({"type": "string"}),
        json!({"type": "object", "anyOf": []}),
        json!(true),
    ] {
        let mut schema = other.clone();
        assert!(!offer(&mut schema));
        assert_eq!(schema, other);
    }
    let mut args = json!({"pay": 10, AFTER: "k1"});
    assert_eq!(take_quote(&mut args).as_deref(), Some("k1"));
    assert_eq!(args, json!({"pay": 10}));
}

/// Who quotes the key has read the result that carried it: it is not told again.
#[test]
fn a_quoted_key_shows_that_its_result_was_read() {
    let mut desk = Desk::new(Kind {
        keyed: true,
        ..free()
    });
    desk.read([starts(), stops(), order("c1"), done()]);
    desk.ends("c1");
    // They speak right after it was sent, which might have lost it.
    let quoting = json!({"toolCall": {"functionCalls": [
        {"id": "c2", "name": "order", "args": {"n": 1, AFTER: "k1"}}]}});
    desk.read([starts(), stops(), quoting, done()]);
    assert_eq!(desk.ran(), ["c1", "c2"]);
    assert_eq!(desk.texts().len(), 1);
    desk.ends("c2");
    let last = desk.texts().pop().unwrap_or_default();
    assert!(last.contains("key: k2") && !last.contains("k1"), "{last}");
}

/// A model that listens while it talks takes a note during a reply, which may never end.
#[test]
fn a_model_that_listens_while_it_talks_is_told_during_a_reply() {
    for duplex in [false, true] {
        let mut talk = Talk::new(Habits {
            duplex,
            ..Habits::default()
        });
        talk.hears(replies(1));
        let quick = talk.asks(1, "c1", "look", json!({}), free());
        let slow = talk.asks(1, "c2", "order", json!({}), free());
        assert_eq!(talk.runs(), [quick, slow]);
        let now = talk.at();
        talk.ended(now, quick, End::Done("Open.".into()));
        talk.1 += 3_000;
        assert_eq!(talk.told().len(), 2, "the other gets a receipt");
        let now = talk.at();
        talk.ended(now, slow, End::Done("One coffee.".into()));
        assert_eq!(talk.told().len(), usize::from(duplex));
    }
}

/// The first waits to be told with its sibling. The refusal of a repeat names its key all the
/// same, and so that counts.
#[test]
fn a_key_that_a_refusal_names_was_sent() {
    let mut desk = Desk::new(Kind {
        keyed: true,
        ..free()
    });
    let two = json!({"toolCall": {"functionCalls": [
        {"id": "c1", "name": "order", "args": {"n": 1}},
        {"id": "c2", "name": "order", "args": {"n": 2}}]}});
    desk.read([two, done()]);
    desk.ends("c1");
    desk.read([starts(), stops(), order("c3"), done()]);
    let quoting = json!({"toolCall": {"functionCalls": [
        {"id": "c4", "name": "order", "args": {"n": 1, AFTER: "k1"}}]}});
    desk.ends("c2");
    desk.read([quoting, done()]);
    assert_eq!(desk.ran(), ["c1", "c2", "c4"]);
}

/// The person stopped it. A restart does not take it up again, though it only reads.
#[test]
fn a_stop_outlives_a_restart() {
    let mut talk = Talk::new(Habits::default());
    talk.hears(replies(1));
    let reads = Kind::reads();
    let id = talk.asks(1, "c1", "look", json!({}), reads);
    assert_eq!(talk.runs(), [id]);
    let now = talk.at();
    talk.0.stop(now);
    assert!(matches!(talk.acts().as_slice(), [Act::Stop(stopped)] if *stopped == id));
    let saved: Vec<Step> = talk.0.steps().cloned().collect();
    talk.0 = Calls::restored(Habits::default(), saved, now);
    talk.0.opens(now);
    assert!(talk.runs().is_empty());
}

/// A tool may say what makes two requests the same, whatever their wording.
#[test]
fn a_reworded_repeat_is_one_where_the_tool_says_so() {
    for (identity, runs) in [(None, 2), (Some("2027-01-02".to_owned()), 1)] {
        let mut talk = Talk::new(Habits::default());
        let kind = Kind { identity, ..free() };
        talk.hears(replies(1));
        let first = talk.asks(1, "c1", "book", json!({"on": "January 2"}), kind.clone());
        assert_eq!(talk.runs(), [first]);
        let now = talk.at();
        talk.ended(now, first, End::Done("Booked.".into()));
        // It is asked for again before that is told.
        let again = talk.asks(1, "c2", "book", json!({"on": "2nd of January"}), kind);
        let ran = 1 + talk.runs().iter().filter(|id| **id == again).count();
        assert_eq!(ran, runs);
    }
}

/// Only what still runs can be given up, and a late end is told.
#[test]
fn what_ended_in_time_is_not_given_up() {
    let mut talk = Talk::new(Habits::default());
    talk.hears(replies(1));
    let id = talk.asks(1, "c1", "order", json!({}), free());
    talk.hears(over(1));
    assert_eq!(talk.runs(), [id]);
    let now = talk.at();
    talk.0.give_up(now, id, "It gave no answer.".into());
    assert!(talk.told().iter().all(|text| text.contains("unknown")));
    talk.ended(now, id, End::Done("One coffee.".into()));
    talk.0.give_up(now, id, "It gave no answer.".into());
    assert!(talk.told().iter().all(|text| text.contains("One coffee.")));
    assert!(matches!(
        talk.0.step(id).and_then(Step::end),
        Some(End::Done(_))
    ));
}

/// Whoever runs a tool that the person was only asked about hears that it had no leave, and the
/// record goes on waiting for the yes.
#[test]
fn a_call_that_ran_without_its_yes_is_an_error() {
    let pay = Kind::changes(Approval::Needed);
    let mut talk = Talk::new(Habits::default());
    talk.hears(replies(1));
    let id = talk.asks(1, "c1", "pay", json!({}), pay);
    assert!(matches!(talk.acts().as_slice(), [Act::Ask(asked)] if *asked == id));
    let now = talk.at();
    let refused = talk.0.ended(now, id, End::Done("Paid.".into()));
    let why = refused.err().map(|no| no.to_string()).unwrap_or_default();
    assert!(why.contains("has not agreed"), "{why}");
    assert!(talk.0.step(id).is_some_and(|step| step.end().is_none()));
    talk.0
        .verdict(now, id, Consent::Declined("The counter said no.".into()));
    let refused = talk.0.ended(now, id, End::Done("Paid.".into()));
    assert_eq!(refused.err().map(|no| no.id), Some(id));
}

/// Two equal payments of one breath are two questions, and a yes to one is none to the other.
#[test]
fn each_of_two_equal_calls_needs_a_yes_of_its_own() {
    let mut talk = Talk::new(Habits::default());
    talk.hears(replies(1));
    let now = talk.at();
    let asked = |call: &str| Asked {
        reply: 1,
        call: call.into(),
        tool: "pay".into(),
        args: json!({}),
        quotes: None,
    };
    let pay = || Kind {
        keyed: true,
        ..Kind::changes(Approval::Needed)
    };
    let first = talk.0.asked(now, asked("c1"), pay());
    let second = talk.0.asked(now, asked("c2"), pay());
    let asks = talk.acts();
    assert!(matches!(asks.as_slice(), [Act::Ask(a), Act::Ask(b)] if (*a, *b) == (first, second)));
    talk.0.verdict(now, first, Consent::Granted);
    assert_eq!(talk.runs(), [first]);
    talk.ended(now, first, End::Done("Paid.".into()));
    assert!(talk.runs().is_empty(), "nobody agreed to the second");
    talk.0.verdict(now, second, Consent::Granted);
    assert_eq!(talk.runs(), [second]);
}

/// A model is told that the person declined only if they did. Nobody's silence is a no: an
/// equal call that waited for the answer asks again.
#[test]
fn nobody_answered_is_not_a_no() {
    let pay = || Kind::changes(Approval::Needed);
    for consent in [
        Consent::Unanswered,
        Consent::Declined("The counter said no.".into()),
    ] {
        let mut talk = Talk::new(Habits::default());
        talk.hears(replies(1));
        let id = talk.asks(1, "c1", "pay", json!({}), pay());
        talk.hears(over(1)).hears(replies(2));
        let again = talk.asks(2, "c2", "pay", json!({}), pay());
        talk.hears(over(2)).acts();
        let now = talk.at();
        let declined = consent != Consent::Unanswered;
        talk.0.verdict(now, id, consent);
        let acts = talk.acts();
        let asks = |act: &Act| matches!(act, Act::Ask(id) if *id == again);
        assert_eq!(acts.iter().any(asks), !declined, "{acts:?}");
        let said = format!("{acts:?}");
        assert_eq!(said.contains("The counter said no."), declined, "{said}");
        assert_eq!(said.contains("nobody answered"), !declined, "{said}");
    }
}

/// A repeat hears no key while the first is open, and quoting one that it guessed helps nothing.
#[test]
fn no_key_goes_out_while_the_first_call_is_open() {
    let mut talk = Talk::new(Habits::default());
    talk.hears(replies(1));
    let pay = || Kind {
        keyed: true,
        ..Kind::changes(Approval::Needed)
    };
    let first = talk.asks(1, "c1", "pay", json!({}), pay());
    talk.hears(over(1)).hears(replies(2));
    let guess = Asked {
        reply: 2,
        call: "c2".into(),
        tool: "pay".into(),
        args: json!({}),
        quotes: talk.0.step(first).map(Step::key),
    };
    let now = talk.at();
    talk.0.asked(now, guess, pay());
    talk.hears(over(2));
    talk.1 += 20_000;
    let acts = talk.acts();
    let asks = acts.iter().filter(|act| matches!(act, Act::Ask(_))).count();
    assert_eq!(asks, 1, "{acts:?}");
    assert!(!format!("{acts:?}").contains("key"), "{acts:?}");
}

/// A call that ran, was told and was taken, on a connection that is gone now.
fn heard_and_lost() -> (Talk, u64) {
    let mut talk = Talk::new(Habits::default());
    talk.0.opens(Duration::ZERO);
    talk.hears(replies(1));
    let id = talk.asks(1, "c1", "order", json!({}), free());
    talk.hears(over(1)).runs();
    let now = talk.at();
    talk.ended(now, id, End::Done("One coffee.".into()));
    assert_eq!(talk.told().len(), 1);
    talk.hears(replies(2)).hears(speaks_in(2)).hears(over(2));
    talk.0.closes();
    (talk, id)
}

/// A new model hears of the calls before it once: in its setup or, where the application did
/// not think of that, as notes.
#[test]
fn a_new_connection_hears_of_earlier_calls_also_if_nobody_asks_for_the_facts() {
    for asks in [true, false] {
        let (mut talk, _) = heard_and_lost();
        let now = talk.at();
        let facts = if asks { talk.0.facts(now) } else { Vec::new() };
        talk.0.opens(now);
        let told: Vec<String> = facts.into_iter().chain(talk.told()).collect();
        assert_eq!(told.len(), 1, "{told:?}");
        assert!(told.iter().all(|text| text.contains("One coffee.")));
        talk.0.opens(now);
        assert!(talk.told().is_empty(), "once");
    }
}

/// A host that sleeps until then does not spin: with a result to tell, and no connection to
/// tell it on, only an event brings anything.
#[test]
fn the_next_wake_is_never_in_the_past() {
    let mut talk = Talk::new(Habits::default());
    talk.hears(replies(1));
    let id = talk.asks(1, "c1", "order", json!({}), free());
    talk.runs();
    talk.0.closes();
    let now = talk.at();
    talk.ended(now, id, End::Done("One coffee.".into()));
    for _ in 0..20 {
        talk.1 += 1_000;
        assert!(talk.acts().is_empty());
        let now = talk.at();
        assert!(talk.0.wakes_at(now).is_none_or(|at| at > now));
    }
}

/// The provider takes the call back just as the person begins to speak, which is reported
/// late. The second telling does not go into that, and what is lost twice is an event.
#[test]
fn a_second_telling_does_not_follow_a_lost_one_at_once() {
    let millis = Duration::from_millis;
    let mut desk = Desk::new(free());
    desk.read([order("c1"), done()]);
    desk.ends("c1");
    desk.pass(millis(100));
    desk.read([json!({"toolCallCancellation": {"ids": ["c1"]}})]);
    desk.pass(millis(100));
    assert_eq!(desk.texts().len(), 1, "they may be speaking");
    desk.read([starts()]);
    desk.pass(second(2));
    desk.read([stops()]);
    desk.pass(second(1));
    assert_eq!(desk.texts().len(), 1);
    desk.read([says(), done()]);
    assert_eq!(desk.texts().len(), 2, "once they were answered");
    desk.pass(millis(200));
    desk.read([starts(), stops(), says(), done()]);
    desk.pass(second(30));
    assert_eq!((desk.texts().len(), desk.unconfirmed), (2, 1));
}

/// Another payment is no answer to one that nobody knows of.
#[test]
fn after_an_unknown_end_the_model_is_told_to_have_it_checked() {
    for keyed in [true, false] {
        let mut talk = Talk::new(Habits::default());
        talk.hears(replies(1));
        let kind = || Kind { keyed, ..free() };
        let id = talk.asks(1, "c1", "pay", json!({}), kind());
        talk.hears(over(1)).runs();
        talk.hears(replies(2));
        talk.asks(2, "c2", "pay", json!({}), kind());
        talk.hears(over(2));
        let now = talk.at();
        talk.ended(now, id, End::Unknown("The line broke.".into()));
        let told = talk.told().join(" ");
        assert!(told.contains("let somebody check"), "{told}");
        assert!(!told.contains("one more, call it again"), "{told}");
        // Somebody did.
        talk.hears(replies(3)).hears(speaks_in(3)).hears(over(3));
        let now = talk.at();
        talk.ended(now, id, End::Done("It was paid.".into()));
        let told = talk.told().join(" ");
        assert!(told.contains("It was paid."), "{told}");
    }
}

/// One key opens one run, also where two equal calls of one breath quote it. The second is told
/// of the first, and of the key for one more.
#[test]
fn one_key_opens_one_of_two_equal_calls() {
    let two = json!({"toolCall": {"functionCalls": [
        {"id": "c2", "name": "order", "args": {"n": 1, AFTER: "k1"}},
        {"id": "c3", "name": "order", "args": {"n": 1, AFTER: "k1"}}]}});
    let mut desk = Desk::new(Kind {
        keyed: true,
        ..free()
    });
    desk.read([order("c1"), done()]);
    desk.ends("c1");
    desk.read([two, done()]);
    assert_eq!(desk.ran(), ["c1", "c2"]);
    desk.ends("c2");
    assert_eq!(desk.ran(), ["c1", "c2"]);
    let told = desk.texts().concat();
    assert!(told.contains("Done so far: 2"), "{told}");
    assert!(told.contains("set to this key: k2"), "{told}");
}

/// Before the first connection nobody asked for anything that a stop could mean.
#[test]
fn a_stop_before_the_first_connection_covers_nothing() {
    for restarted in [false, true] {
        let mut calls = match restarted {
            true => Calls::restored(Habits::default(), [], Duration::ZERO),
            false => Calls::new(Habits::default()),
        };
        calls.stop(Duration::ZERO);
        calls.opens(Duration::ZERO);
        let mut talk = Talk(calls, 0);
        talk.hears(replies(1));
        let id = talk.asks(1, "c1", "order", json!({}), free());
        assert_eq!(talk.runs(), [id]);
    }
}

/// The application's speech detector dies while the person speaks. It vouches for nothing any
/// more, and what waits is told.
#[test]
fn a_speech_detector_that_dies_frees_the_floor() {
    let mut talk = Talk::new(Habits::default());
    talk.hears(replies(1));
    let id = talk.asks(1, "c1", "order", json!({}), free());
    talk.hears(over(1)).runs();
    let now = talk.at();
    talk.0.marked(now, Activity::Started);
    talk.ended(now, id, End::Done("One coffee.".into()));
    assert!(talk.told().is_empty());
    talk.0.marked(now, Activity::Stopped);
    assert_eq!(talk.told().len(), 1);
}

/// Nobody waits for a person for ever, if the tool says how long.
#[test]
fn a_question_that_nobody_answers_in_time_is_over() {
    let mut talk = Talk::new(Habits::default());
    talk.hears(replies(1));
    let pay = Kind {
        answer_within: Some(second(60)),
        ..Kind::changes(Approval::Needed)
    };
    let id = talk.asks(1, "c1", "pay", json!({}), pay);
    talk.hears(over(1)).acts();
    talk.1 += 50_000;
    assert!(
        talk.told()
            .iter()
            .all(|text| !text.contains("nobody answered"))
    );
    let now = talk.at();
    assert!(talk.0.wakes_at(now).is_some_and(|at| at > now));
    talk.1 += 10_000;
    assert!(talk.told().join(" ").contains("nobody answered"));
    let now = talk.at();
    talk.0.verdict(now, id, Consent::Granted);
    assert!(talk.runs().is_empty(), "a late yes is none");
}

/// A call past its limit still runs. Until it ends no other one follows on its key.
#[test]
fn no_repeat_runs_while_the_first_is_only_overdue() {
    let mut desk = Desk::new(Kind {
        keyed: true,
        limit: Some(second(15)),
        ..free()
    });
    let quoting = |id: &str| {
        json!({"toolCall": {"functionCalls": [
            {"id": id, "name": "order", "args": {"n": 1, AFTER: "k1"}}]}})
    };
    desk.read([order("c1"), done()]);
    desk.pass(second(15));
    assert_eq!(desk.calls.unknown().count(), 1);
    desk.read([says(), done(), quoting("c2"), done()]);
    assert_eq!(desk.ran(), ["c1"]);
    assert!(desk.texts().concat().contains("It still runs"));
    desk.ends("c1");
    assert_eq!(desk.calls.unknown().count(), 0);
    desk.read([says(), done(), quoting("c3"), done()]);
    assert_eq!(desk.ran(), ["c1", "c3"]);
}

/// It ends, and nobody knows any better. That is told too, and nothing waits for it any more.
#[test]
fn an_overdue_call_may_end_unknown() {
    let mut desk = Desk::new(Kind {
        limit: Some(second(15)),
        ..free()
    });
    desk.read([order("c1"), done()]);
    desk.pass(second(15));
    desk.read([says(), done()]);
    desk.ends_as("c1", End::Unknown("The line broke.".into()));
    assert!(desk.texts().concat().contains("The line broke."));
    desk.pass(second(1));
    desk.read([says(), done()]);
    desk.pass(second(1));
    desk.read([order("c2"), done()]);
    assert_eq!(desk.ran(), ["c1", "c2"]);
}

/// Two calls answered in one message each say what became of them, and not of the other.
#[test]
fn an_answer_does_not_repeat_the_one_beside_it() {
    let two = json!({"toolCall": {"functionCalls": [
        {"id": "c1", "name": "order", "args": {"n": 1}},
        {"id": "c2", "name": "order", "args": {"n": 1}}]}});
    let mut desk = Desk::new(Kind {
        independent: true,
        ..free()
    });
    desk.read([two, done(), starts()]);
    desk.ends_as("c2", End::Done("Number 7.".into()));
    desk.ends_as("c1", End::Done("Number 8.".into()));
    desk.read([stops(), says(), done()]);
    let told = desk.texts().concat();
    assert_eq!(told.matches("Number 8.").count(), 1, "{told}");
    assert_eq!(told.matches("Number 7.").count(), 1, "{told}");
}

/// Somebody who has to agree to a price sees the one that the calls before it made.
#[test]
fn a_question_waits_for_the_calls_before_it() {
    let mut talk = Talk::new(Habits::default());
    talk.hears(replies(1));
    let lane = |approval| Kind {
        lane: Some("order".into()),
        ..Kind::changes(approval)
    };
    let add = talk.asks(1, "c1", "add", json!({}), lane(Approval::NotNeeded));
    let pay = talk.asks(1, "c2", "pay", json!({}), lane(Approval::Needed));
    let asks = |acts: &[Act]| {
        acts.iter()
            .any(|act| matches!(act, Act::Ask(id) if *id == pay))
    };
    assert!(!asks(&talk.acts()));
    let now = talk.at();
    talk.ended(now, add, End::Done("One coffee.".into()));
    assert!(asks(&talk.acts()));
}

/// The key of a call whose end was unknown is good for one more, also once it is known that the
/// call did nothing. It is good once.
#[test]
fn a_key_that_went_out_with_an_unknown_end_still_counts() {
    let mut desk = Desk::new(Kind {
        keyed: true,
        limit: Some(second(12)),
        ..free()
    });
    let quoting = |id: &str| {
        json!({"toolCall": {"functionCalls": [
            {"id": id, "name": "order", "args": {"n": 1, AFTER: "k1"}}]}})
    };
    desk.read([order("c1"), done()]);
    desk.pass(second(12));
    assert!(desk.texts().concat().contains("key: k1"));
    desk.ends_as("c1", End::NotRun("The service did nothing.".into()));
    desk.read([says(), done(), quoting("c2"), done()]);
    assert_eq!(desk.ran(), ["c1", "c2"]);
    desk.ends("c2");
    desk.read([says(), done(), quoting("c3"), done()]);
    assert_eq!(desk.ran(), ["c1", "c2"]);
}
