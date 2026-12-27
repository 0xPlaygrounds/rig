use std::num::NonZeroU64;

use super::*;
use crate::live::{
    AudioChunk, AudioFormat, CallClosed, CallEnd, Receipt, ReplyEndReason, UtteranceClose,
};

const ERROR: fn(ErrorClass) -> LiveError = |class| LiveError::Provider {
    code: Some("no".into()),
    message: "no".into(),
    param: None,
    class,
};

fn id(n: u64) -> CommandId {
    CommandId::new(NonZeroU64::new(n).expect("a command number"))
}

fn sound(reply: u64, at: u64) -> LiveEvent<()> {
    LiveEvent::Audio(AudioChunk {
        reply,
        at: Duration::from_millis(at),
        format: AudioFormat::PCM_24K,
        data: vec![1; 4_800].into(),
    })
}

fn ended(reply: u64, status: ReplyStatus) -> LiveEvent<()> {
    let why = ReplyEndReason::Provider;
    LiveEvent::ReplyEnded { reply, status, why }
}

fn call_ended(end: CallEnd) -> LiveEvent<()> {
    let call = "c".to_owned();
    LiveEvent::ToolCallEnded {
        reply: 2,
        call,
        end,
    }
}

fn said(why: UtteranceClose) -> LiveEvent<()> {
    let text = "hi".to_owned();
    LiveEvent::PersonSaid { text, why }
}

/// A question, a reply that is cut, a tool call and its answer, a refused
/// command, and an orderly end.
fn good() -> Vec<Fact> {
    use Fact::{Asked as Ask, Marked, Over, Told};
    let ready = LiveEvent::Ready {
        session: None,
        model: "m".into(),
        input: None,
        output: None,
    };
    let tool = LiveEvent::ToolCall {
        reply: 2,
        call: "c".into(),
        name: "weather".into(),
        arguments: String::new(),
    };
    let refused = LiveEvent::Refused {
        command: id(3),
        error: ERROR(ErrorClass::Survivable),
    };
    let accepted = LiveEvent::Accepted {
        command: id(4),
        receipt: Receipt::default(),
    };
    vec![
        Told(ready),
        Fact::Person(Person::Listens),
        Fact::Person(Person::Speaks),
        Marked(Activity::Started),
        Marked(Activity::Ended),
        Fact::Person(Person::Asked),
        Told(said(UtteranceClose::Quiet)),
        Told(LiveEvent::ReplyStarted { reply: 1 }),
        Told(sound(1, 0)),
        Told(sound(1, 100)),
        Ask(id(1), Asked::Cut(1, Duration::ZERO)),
        Told(ended(1, ReplyStatus::Cut)),
        Told(LiveEvent::ReplyStarted { reply: 2 }),
        Told(tool),
        Told(sound(2, 0)),
        Ask(id(2), Asked::ToolResult(2, "c".into())),
        Told(call_ended(CallEnd::Queued)),
        Told(ended(2, ReplyStatus::Completed)),
        Ask(id(5), Asked::Text),
        Told(LiveEvent::ReplyStarted { reply: 3 }),
        Told(ended(3, ReplyStatus::Completed)),
        Ask(id(3), Asked::Native("Mute".into())),
        Told(refused),
        Ask(id(4), Asked::Native("CloseWithReceipt".into())),
        Told(accepted),
        Told(LiveEvent::Ended("bye".into())),
        Over(None),
    ]
}

fn broken(facts: Vec<Fact>) -> Vec<&'static str> {
    broken_at(facts.into_iter().map(|fact| (0, fact)).collect())
}

/// The laws a call breaks whose facts happened at these milliseconds.
fn broken_at(facts: Vec<(u64, Fact)>) -> Vec<&'static str> {
    let at = |(at, fact)| (Duration::from_millis(at), fact);
    let call = Timeline(facts.into_iter().map(at).collect());
    let broken = call.judge().filter(|(_, verdict)| verdict.is_broken());
    broken.map(|(law, _)| law.id).collect()
}

#[test]
fn a_good_call_puts_every_law_to_the_test_and_keeps_it() {
    let facts = good().into_iter().map(|fact| (Duration::ZERO, fact));
    for (law, verdict) in Timeline(facts.collect()).judge() {
        assert_eq!(verdict, Verdict::Kept, "{}", law.id);
    }
    for (law, verdict) in Timeline::default().judge() {
        assert_eq!(verdict, Verdict::Untested, "{}", law.id);
    }
}

/// Each law is broken on purpose, by the mistake it is there for, and no other
/// law cries out with it.
#[test]
fn each_law_catches_its_mistake() {
    use Fact::{Asked as Ask, Over, Told};
    let at = |found: fn(&Fact) -> bool| good().iter().position(found).expect("in a good call");
    let put = |index: usize, fact: Fact| {
        let mut facts = good();
        facts.insert(index, fact);
        facts
    };
    let without = |index: usize| {
        let mut facts = good();
        facts.remove(index);
        facts
    };
    let swap = |index: usize, fact: Fact| {
        let mut facts = good();
        let old = facts.get_mut(index).expect("in a good call");
        *old = fact;
        facts
    };
    let ready = at(|fact| matches!(fact, Told(LiveEvent::Ready { .. })));
    let first_sound = at(|fact| matches!(fact, Told(LiveEvent::Audio(_))));
    let cut = at(|fact| matches!(fact, Ask(_, Asked::Cut(..))));
    let answered = at(|fact| matches!(fact, Told(LiveEvent::ToolCallEnded { .. })));
    let refusal = at(|fact| matches!(fact, Told(LiveEvent::Refused { .. })));
    let accepted = at(|fact| matches!(fact, Told(LiveEvent::Accepted { .. })));
    let end = at(|fact| matches!(fact, Told(LiveEvent::Ended(_))));
    let marked = at(|fact| matches!(fact, Fact::Marked(Activity::Ended)));
    let last = good().len();
    let failed = CallEnd::Closed {
        why: CallClosed::MachineFailed,
    };
    let fatal = LiveEvent::Refused {
        command: id(3),
        error: ERROR(ErrorClass::EndsSession),
    };
    let mut mistakes = vec![
        (
            "ready-first",
            "it hears before it is ready",
            put(ready, Told(said(UtteranceClose::Guessed))),
        ),
        (
            "ready-first",
            "it is ready twice",
            put(cut, good().swap_remove(ready)),
        ),
        (
            "reply-closes",
            "a number is left out",
            put(end, Told(LiveEvent::ReplyStarted { reply: 5 })),
        ),
        (
            "reply-closes",
            "a reply ends twice",
            put(end, Told(ended(2, ReplyStatus::Completed))),
        ),
        (
            "reply-closes",
            "a reply is left open",
            without(at(|fact| {
                matches!(fact, Told(LiveEvent::ReplyEnded { reply: 2, .. }))
            })),
        ),
        (
            "sound-has-a-home",
            "a reply sounds after its end",
            put(end, Told(sound(2, 100))),
        ),
        ("sound-is-whole", "a sound is lost", without(first_sound)),
        (
            "sound-is-whole",
            "a sound comes twice",
            put(first_sound + 1, Told(sound(1, 0))),
        ),
        (
            "cut-means-quiet",
            "a cut reply sounds on",
            put(cut + 1, Told(sound(1, 200))),
        ),
        (
            "call-ends-once",
            "a call ends twice",
            put(end, Told(call_ended(failed))),
        ),
        ("call-ends-once", "a call is forgotten", without(answered)),
        ("answer-is-awaited", "the end of a reply closes its call", {
            let why = CallClosed::ReplyEnded;
            let mut facts = swap(answered, Told(call_ended(CallEnd::Closed { why })));
            facts.insert(
                answered + 1,
                Told(LiveEvent::Refused {
                    command: id(2),
                    error: LiveError::UnknownCall("c".into()),
                }),
            );
            facts
        }),
        (
            "command-told-once",
            "a command is refused twice",
            put(end, good().swap_remove(refusal)),
        ),
        (
            "command-told-once",
            "nobody asked",
            put(
                accepted,
                Told(LiveEvent::Accepted {
                    command: id(9),
                    receipt: Receipt::default(),
                }),
            ),
        ),
        ("refusal-is-local", "a refusal ends the session", {
            let mut facts = swap(refusal, Told(fatal.clone()));
            facts.truncate(refusal + 1);
            facts.push(Over(None));
            facts
        }),
        (
            "one-end",
            "it speaks after its end",
            put(
                last,
                Told(LiveEvent::Heard {
                    item: None,
                    content_index: None,
                    text: "?".into(),
                    done: true,
                }),
            ),
        ),
        (
            "one-end",
            "it ends for no reason",
            good()
                .into_iter()
                .filter(|fact| matches!(fact, Told(LiveEvent::Ready { .. }) | Over(_)))
                .collect(),
        ),
        (
            "guess-is-labelled",
            "a guess is told as detected",
            without(marked),
        ),
    ];
    for (law, mistake, facts) in &mistakes {
        assert_eq!(broken(facts.clone()), [*law], "{mistake}");
    }
    let heard: Vec<_> = heard_mistakes();
    for (law, mistake, call) in &heard {
        assert_eq!(broken_at(call.clone()), [*law], "{mistake}");
    }
    let place = LAWS.iter().position(|law| law.id == "cut-is-honest");
    let after = mistakes
        .iter()
        .position(|(law, ..)| *law == "call-ends-once");
    assert!(
        place.is_some() && after.is_some(),
        "the laws of what is heard"
    );
    let heard = heard
        .into_iter()
        .map(|(law, mistake, _)| (law, mistake, Vec::new()));
    mistakes.splice(after.unwrap_or(0)..after.unwrap_or(0), heard);
    let mut caught: Vec<_> = mistakes.iter().map(|(law, ..)| *law).collect();
    caught.dedup();
    assert_eq!(caught, LAWS.iter().map(|law| law.id).collect::<Vec<_>>());
    // An error that ends the session refuses first what still waits.
    let mut drained = swap(refusal, Told(fatal));
    drained.truncate(refusal + 1);
    drained.extend([
        Told(LiveEvent::Error(ERROR(ErrorClass::EndsSession))),
        Over(None),
    ]);
    assert!(broken(drained).is_empty());
}

/// Rig places a sound by the bytes before it; Gemini sends some of one sample.
#[test]
fn sounds_of_one_sample_leave_no_gap() {
    let ready = good().swap_remove(0);
    let format = AudioFormat::PCM_24K;
    let mut facts = vec![ready, Fact::Told(LiveEvent::ReplyStarted { reply: 1 })];
    facts.extend((0..5).map(|n| {
        let at = format.duration(2 * n);
        let data = vec![1; 2].into();
        Fact::Told(LiveEvent::Audio(AudioChunk {
            reply: 1,
            at,
            format,
            data,
        }))
    }));
    assert!(!broken(facts).contains(&"sound-is-whole"));
}

/// A question, and 200 ms of a reply that came at once, half a second later.
fn answered() -> Vec<(u64, Fact)> {
    use Fact::Told;
    vec![
        (0, good().swap_remove(0)),
        (0, Fact::Person(Person::Listens)),
        (0, Fact::Person(Person::Asked)),
        (500, Told(LiveEvent::ReplyStarted { reply: 1 })),
        (500, Told(sound(1, 0))),
        (500, Told(sound(1, 100))),
    ]
}

/// A result may wait for as long as another tool of its reply, or the person, takes.
#[test]
fn a_result_that_waits_for_something_is_not_stuck() {
    use Fact::{Asked as Ask, Told};
    let call = |of: &str| {
        let tool = LiveEvent::ToolCall {
            reply: 1,
            call: of.into(),
            name: "weather".into(),
            arguments: String::new(),
        };
        (500, Told(tool))
    };
    let given = (600, Ask(id(1), Asked::ToolResult(1, "c".into())));
    let left = |at| (at, Fact::Person(Person::HangsUp));
    let ended = (600, Told(ended(1, ReplyStatus::Completed)));
    let two = vec![call("c"), call("d"), ended.clone(), given.clone()];
    let other = [answered(), two, vec![left(90_000)]].concat();
    assert!(broken_at(other).is_empty());
    let speaks = vec![(30_000, Fact::Person(Person::Speaks)), left(120_000)];
    let one = vec![call("c"), ended, given];
    assert!(broken_at([answered(), one, speaks].concat()).is_empty());

    // A provider that detects a pause mid-utterance and answers early does not break answers-once.
    let split = vec![
        (1_000, Fact::Person(Person::Speaks)),
        (
            1_100,
            Told(LiveEvent::PersonStarted {
                item: None,
                stop_follows: true,
            }),
        ),
        (5_000, Told(LiveEvent::PersonStopped)),
        (5_100, Told(LiveEvent::ReplyStarted { reply: 2 })),
        (5_200, Told(self::ended(2, ReplyStatus::Cut))),
        (8_000, Fact::Person(Person::Asked)),
        (8_200, Told(LiveEvent::ReplyStarted { reply: 3 })),
        (8_300, Told(self::ended(3, ReplyStatus::Completed))),
    ];
    let mut call = answered();
    call.push((500, Told(self::ended(1, ReplyStatus::Completed))));
    call.extend(split);
    assert!(broken_at(call).is_empty());
}

/// The mistakes that only show in what the person heard, and when.
fn heard_mistakes() -> Vec<(&'static str, &'static str, Vec<(u64, Fact)>)> {
    use Fact::{Asked as Ask, Told};
    let and = |more: Vec<(u64, Fact)>| [answered(), more].concat();
    let cut = |at, played| (at, Ask(id(1), Asked::Cut(1, Duration::from_millis(played))));
    let completed = (500, Told(ended(1, ReplyStatus::Completed)));
    let quiet = |at| (at, Told(LiveEvent::PersonStopped));
    // Nothing at all happens before the person gives up.
    let left = |at| (at, Fact::Person(Person::HangsUp));
    vec![
        (
            "cut-is-honest",
            "a cut says all that came was heard",
            and(vec![cut(550, 200), (550, Told(ended(1, ReplyStatus::Cut)))]),
        ),
        (
            "no-false-cut",
            "a reply is cut after it was heard out",
            and(vec![completed.clone(), cut(900, 200)]),
        ),
        (
            "no-false-cut",
            "the provider cuts what was heard out",
            and(vec![
                completed.clone(),
                (
                    900,
                    Told(LiveEvent::Truncated {
                        reply: 1,
                        played: Duration::from_millis(200),
                    }),
                ),
            ]),
        ),
        (
            "no-dead-air",
            "nobody answers",
            answered()
                .into_iter()
                .take(3)
                .chain([left(10_001)])
                .collect(),
        ),
        ("no-dead-air", "a reply breaks off", and(vec![left(10_701)])),
        ("no-dead-air", "silence after the answer to a tool", {
            let tool = LiveEvent::ToolCall {
                reply: 1,
                call: "c".into(),
                name: "weather".into(),
                arguments: String::new(),
            };
            let queued = LiveEvent::ToolCallEnded {
                reply: 1,
                call: "c".into(),
                end: CallEnd::Queued,
            };
            // The tool itself may take as long as it likes.
            and(vec![
                (500, Told(tool)),
                completed.clone(),
                (30_000, Told(queued)),
                quiet(40_001),
            ])
        }),
        (
            "answers-once",
            "a question is answered again",
            and(vec![
                completed.clone(),
                (3_000, Told(LiveEvent::ReplyStarted { reply: 2 })),
                (3_000, Told(ended(2, ReplyStatus::Completed))),
            ]),
        ),
        ("result-goes", "a result is given and kept", {
            let tool = LiveEvent::ToolCall {
                reply: 1,
                call: "c".into(),
                name: "weather".into(),
                arguments: String::new(),
            };
            let given = (600, Ask(id(1), Asked::ToolResult(1, "c".into())));
            and(vec![(500, Told(tool)), completed, given, left(130_700)])
        }),
    ]
}

#[test]
fn what_is_heard_out_or_cut_where_it_played_breaks_no_law() {
    let cut = |at, played| Fact::Asked(id(at), Asked::Cut(1, Duration::from_millis(played)));
    let mut call = answered();
    // 100 ms of the 200 were played, and one more frame is the application's to miss.
    call.extend([(600, cut(1, 100)), (600, cut(2, 0))]);
    assert!(broken_at(call).is_empty());
    // The provider confirms the cut of a reply it had generated to its end.
    let mut call = answered();
    let played = Duration::from_millis(100);
    let truncated = LiveEvent::Truncated { reply: 1, played };
    call.extend([
        (500, Fact::Told(ended(1, ReplyStatus::Completed))),
        (600, cut(1, 100)),
        (650, Fact::Told(truncated)),
    ]);
    assert!(broken_at(call).is_empty());
    // Nobody listens, so nothing can be said of what was heard.
    let mut call = answered();
    call.retain(|(_, fact)| *fact != Fact::Person(Person::Listens));
    call.push((550, cut(1, 9_000)));
    assert!(broken_at(call).is_empty());
}

#[test]
fn sound_waits_its_turn_and_a_cut_moves_up_what_is_behind_it() {
    let ms = Duration::from_millis;
    let mut playback = Playback::default();
    playback.queue(ms(0), 1, ms(300));
    playback.queue(ms(10), 1, ms(300));
    playback.queue(ms(20), 2, ms(100));
    assert_eq!(playback.ends(), ms(700));
    assert_eq!(playback.heard(ms(400), 1), ms(400));
    assert_eq!(playback.heard(ms(400), 2), ms(0));
    playback.cut(ms(400), 1);
    assert_eq!(playback.heard(ms(900), 1), ms(400));
    assert_eq!(
        (playback.heard(ms(450), 2), playback.ends()),
        (ms(50), ms(500))
    );
    // Sound that comes after a pause starts when it comes.
    playback.queue(ms(2_000), 3, ms(100));
    assert_eq!(playback.heard(ms(2_050), 3), ms(50));
}
