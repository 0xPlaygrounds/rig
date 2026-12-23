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
        Marked(Activity::Started),
        Marked(Activity::Ended),
        Told(said(UtteranceClose::Quiet)),
        Told(LiveEvent::ReplyStarted { reply: 1 }),
        Told(sound(1, 0)),
        Told(sound(1, 100)),
        Ask(id(1), Asked::Cut(1)),
        Told(ended(1, ReplyStatus::Cut)),
        Told(LiveEvent::ReplyStarted { reply: 2 }),
        Told(tool),
        Told(sound(2, 0)),
        Ask(id(2), Asked::ToolResult(2, "c".into())),
        Told(call_ended(CallEnd::Queued)),
        Told(ended(2, ReplyStatus::Completed)),
        Ask(id(3), Asked::Native("Mute".into())),
        Told(refused),
        Ask(id(4), Asked::Native("CloseWithReceipt".into())),
        Told(accepted),
        Told(LiveEvent::Ended("bye".into())),
        Over(None),
    ]
}

fn broken(facts: Vec<Fact>) -> Vec<&'static str> {
    let call = Timeline(
        facts
            .into_iter()
            .map(|fact| (Duration::ZERO, fact))
            .collect(),
    );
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
    let cut = at(|fact| matches!(fact, Ask(_, Asked::Cut(_))));
    let answered = at(|fact| matches!(fact, Told(LiveEvent::ToolCallEnded { .. })));
    let refusal = at(|fact| matches!(fact, Told(LiveEvent::Refused { .. })));
    let accepted = at(|fact| matches!(fact, Told(LiveEvent::Accepted { .. })));
    let end = at(|fact| matches!(fact, Told(LiveEvent::Ended(_))));
    let marked = at(|fact| matches!(fact, Fact::Marked(Activity::Ended)));
    let last = good().len();
    let failed = CallEnd::Closed {
        why: CallClosed::MachineFailed,
        unsent: false,
    };
    let fatal = LiveEvent::Refused {
        command: id(3),
        error: ERROR(ErrorClass::EndsSession),
    };
    let mistakes = [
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
            put(end, Told(LiveEvent::ReplyStarted { reply: 4 })),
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
            let unsent = false;
            let mut facts = swap(answered, Told(call_ended(CallEnd::Closed { why, unsent })));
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
