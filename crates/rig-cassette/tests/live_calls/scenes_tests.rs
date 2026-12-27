//! A caller walks its scene on what it is told, with no session and no clock.

use std::time::Duration;

use super::scenes::{Act, Caller, Clip, FRAME, Step};
use rig_core::live::{AudioChunk, AudioFormat, LiveEvent, ReplyEndReason, ReplyStatus};

const fn ms(ms: u64) -> Duration {
    Duration::from_millis(ms)
}

/// `length` milliseconds of speech.
fn clip(length: usize) -> Clip {
    Clip::wav(&vec![1; 44 + length * 16], 8_000)
}

fn ready() -> LiveEvent<()> {
    LiveEvent::Ready {
        session: None,
        model: "m".into(),
        input: None,
        output: None,
    }
}

/// 100 ms of `reply`.
fn sound(reply: u64, at: u64) -> LiveEvent<()> {
    LiveEvent::Audio(AudioChunk {
        reply,
        at: ms(at),
        format: AudioFormat::PCM_24K,
        data: vec![1; 4_800].into(),
    })
}

fn ended(reply: u64, status: ReplyStatus) -> LiveEvent<()> {
    let why = ReplyEndReason::Provider;
    LiveEvent::ReplyEnded { reply, status, why }
}

fn called(reply: u64) -> LiveEvent<()> {
    LiveEvent::ToolCall {
        reply,
        call: "c".into(),
        name: "weather".into(),
        arguments: String::new(),
    }
}

/// A caller whose session is ready, and who said the first step's clip.
fn asked(steps: Vec<Step>) -> Caller {
    let mut caller = Caller::new(steps);
    assert_eq!(
        caller.next(ms(0)),
        None,
        "nothing before the session is ready"
    );
    caller.told(ms(0), ready());
    assert_eq!(caller.next(ms(0)), Some(Act::Speaks));
    let mut now = ms(0);
    while caller.speaks() {
        now += FRAME;
        let _sound = caller.microphone(now);
    }
    caller
}

fn broken(caller: &Caller) -> Vec<&'static str> {
    let judged = caller.timeline.judge();
    judged
        .filter(|(_, verdict)| verdict.is_broken())
        .map(|(law, _)| law.id)
        .collect()
}

#[test]
fn a_cut_says_what_was_played_and_not_what_came() {
    for once_heard in [false, true] {
        let steps = vec![
            Step::Say(clip(200)),
            Step::Came(ms(800)),
            Step::Say(clip(200)),
            Step::Cut { once_heard },
        ];
        let mut caller = asked(steps);
        caller.told(ms(1_000), LiveEvent::ReplyStarted { reply: 1 });
        // Two seconds come at once, as a model speaks faster than it is heard.
        for at in 0..20 {
            caller.told(ms(1_000), sound(1, at * 100));
        }
        assert_eq!(caller.next(ms(1_300)), Some(Act::Speaks));
        let cut = |played| Some(Act::Cut { reply: 1, played });
        if once_heard {
            assert_eq!(caller.next(ms(1_300)), None);
            caller.told(
                ms(1_760),
                LiveEvent::PersonStarted {
                    item: None,
                    stop_follows: true,
                },
            );
            assert_eq!(caller.next(ms(1_760)), cut(ms(700)), "in whole frames");
        } else {
            assert_eq!(caller.next(ms(1_300)), cut(ms(300)));
        }
        assert_eq!((caller.next(ms(2_000)), caller.step()), (None, None));
    }
}

#[test]
fn only_sound_after_the_tools_result_is_its_answer() {
    let result = "{}".to_owned();
    let steps = vec![
        Step::Say(clip(100)),
        Step::Called { again: None },
        Step::Pause(ms(6_000)),
        Step::Return(result.clone()),
        Step::Answered,
        Step::Close,
    ];
    let mut caller = asked(steps);
    caller.told(ms(500), LiveEvent::ReplyStarted { reply: 1 });
    caller.told(ms(500), sound(1, 0));
    caller.told(ms(500), called(1));
    caller.told(ms(500), ended(1, ReplyStatus::Completed));
    assert_eq!(caller.next(ms(500)), None);
    assert_eq!(caller.next(ms(6_499)), None);
    let (reply, call) = (1, "c".to_owned());
    let output = result;
    let act = Act::Return {
        reply,
        call,
        output,
    };
    assert_eq!(caller.next(ms(6_500)), Some(act));
    assert_eq!(
        caller.next(ms(6_500)),
        None,
        "\"let me check\" is no answer"
    );
    caller.told(ms(7_000), LiveEvent::ReplyStarted { reply: 2 });
    caller.told(ms(7_000), sound(2, 0));
    assert_eq!(caller.next(ms(7_000)), None, "it is not said to its end");
    caller.told(ms(7_100), ended(2, ReplyStatus::Completed));
    assert!(caller.listens());
    assert_eq!(caller.next(ms(7_100)), Some(Act::Close));
    assert!(!caller.listens());
}

#[test]
fn a_question_that_gets_no_call_is_asked_again_and_then_no_more() {
    let again = Some((clip(100), ms(5_000), 2));
    let mut caller = asked(vec![Step::Say(clip(100)), Step::Called { again }]);
    let (mut now, mut times) = (ms(200), 0);
    while now < ms(30_000) {
        times += u32::from(caller.next(now) == Some(Act::Speaks));
        now += FRAME;
        let _sound = caller.microphone(now);
    }
    assert_eq!(times, 2);
    caller.told(now, called(1));
    assert_eq!((caller.next(now), caller.step()), (None, None));
}

/// The rest of the laws hold on a session that never says a word.
#[test]
fn a_provider_that_goes_silent_breaks_a_law() {
    let mut caller = asked(vec![Step::Say(clip(100)), Step::Answered]);
    caller.told(ms(9_000), LiveEvent::PersonStopped);
    assert!(broken(&caller).is_empty());
    // Nothing more happens but that the person gives up.
    caller.hangs_up(ms(12_000));
    assert!(!caller.listens());
    assert_eq!(broken(&caller), ["no-dead-air"]);
}

#[test]
fn a_clip_keeps_its_length_at_another_rate() {
    let frames = |clip: Clip| {
        let mut caller = Caller::new([Step::Say(clip)]);
        caller.told(ms(0), ready());
        assert_eq!(caller.next(ms(0)), Some(Act::Speaks));
        std::iter::from_fn(|| caller.microphone(ms(0))).count()
    };
    for rate in [8_000, 16_000, 24_000] {
        assert_eq!(frames(clip(1_000).at(rate)), 10, "{rate}");
    }
}

#[test]
fn a_person_interrupts_what_they_heard_and_not_what_came() {
    let mut caller = asked(vec![
        Step::Say(clip(100)),
        Step::Heard(ms(300)),
        Step::Close,
    ]);
    caller.told(ms(1_000), LiveEvent::ReplyStarted { reply: 1 });
    for at in 0..20 {
        caller.told(ms(1_000), sound(1, at * 100));
    }
    assert_eq!(caller.next(ms(1_299)), None);
    assert_eq!(caller.next(ms(1_300)), Some(Act::Close));
}

#[test]
fn only_the_words_of_the_result_tell_it() {
    let words = |reply, text: &str| LiveEvent::Said {
        reply,
        item: None,
        content_index: None,
        text: text.into(),
        done: false,
    };
    let steps = vec![
        Step::Say(clip(100)),
        Step::Called { again: None },
        Step::Return("18".into()),
        Step::Told(&["18", "eighteen"]),
        Step::Close,
    ];
    let mut caller = asked(steps);
    caller.told(ms(500), LiveEvent::ReplyStarted { reply: 1 });
    caller.told(ms(500), words(1, "Eighteen? Let me check."));
    caller.told(ms(500), called(1));
    assert!(matches!(caller.next(ms(500)), Some(Act::Return { .. })));
    caller.told(ms(600), LiveEvent::ReplyStarted { reply: 2 });
    caller.told(ms(600), words(2, "The capital is Paris."));
    caller.told(ms(700), ended(2, ReplyStatus::Completed));
    assert_eq!(caller.next(ms(700)), None, "that answers something else");
    caller.told(ms(900), LiveEvent::ReplyStarted { reply: 3 });
    caller.told(ms(900), words(3, "It is eigh"));
    caller.told(ms(900), words(3, "teen degrees."));
    assert_eq!(caller.next(ms(900)), Some(Act::Close));
}

#[test]
fn the_call_that_came_last_is_given_its_own_result_first() {
    let call = |call: &str, city: &str| LiveEvent::ToolCall {
        reply: 1,
        call: call.into(),
        name: "weather".into(),
        arguments: format!("{{\"city\":\"{city}\"}}"),
    };
    let give = || Step::Give(&[("Paris", "18"), ("London", "7")]);
    let steps = vec![
        Step::Say(clip(100)),
        Step::Calls(2),
        give(),
        give(),
        Step::Close,
    ];
    let mut caller = asked(steps);
    caller.told(ms(500), LiveEvent::ReplyStarted { reply: 1 });
    caller.told(ms(500), call("p", "Paris"));
    assert_eq!(caller.next(ms(500)), None);
    caller.told(ms(500), call("l", "London"));
    for (call, output) in [("l", "7"), ("p", "18")] {
        let (reply, call, output) = (1, call.to_owned(), output.to_owned());
        let act = Act::Return {
            reply,
            call,
            output,
        };
        assert_eq!(caller.next(ms(500)), Some(act));
    }
    assert_eq!(caller.next(ms(500)), Some(Act::Close));
}

#[test]
fn noise_plays_without_telling_the_laws_that_the_person_asked() {
    use rig_core::kit::call::{Fact, Person};
    let steps = vec![
        Step::Noise {
            clip: clip(200),
            marked: false,
        },
        Step::Close,
    ];
    let mut caller = Caller::new(steps);
    caller.told(ms(0), ready());
    assert_eq!(caller.next(ms(0)), Some(Act::Noise { marked: false }));
    assert!(!caller.speaks());
    assert!(caller.making_noise());
    assert!(!caller.marks_speech());
    assert!(caller.microphone(ms(100)).is_some());
    assert!(caller.microphone(ms(200)).is_some());
    assert!(caller.microphone(ms(300)).is_none());
    assert!(!caller.making_noise());
    let asked = caller
        .timeline
        .0
        .iter()
        .any(|(_, fact)| matches!(fact, Fact::Person(Person::Speaks | Person::Asked)));
    assert!(!asked, "noise asks nothing");
    assert_eq!(caller.next(ms(300)), Some(Act::Close));
}

#[test]
fn return_late_skips_withdrawn_call_and_keeps_earlier_answer_words() {
    let words = |reply, text: &str| LiveEvent::Said {
        reply,
        item: None,
        content_index: None,
        text: text.into(),
        done: false,
    };
    // Open call: ReturnLate keeps words already spoken for the second question.
    let steps = vec![
        Step::Say(clip(100)),
        Step::Called { again: None },
        Step::Say(clip(100)),
        Step::ReturnLate("18".into()),
        Step::Told(&["12", "twelve"]),
        Step::Close,
    ];
    let mut caller = asked(steps);
    caller.told(ms(500), LiveEvent::ReplyStarted { reply: 1 });
    caller.told(ms(500), called(1));
    assert_eq!(caller.next(ms(600)), Some(Act::Speaks));
    let _ = caller.microphone(ms(700));
    let _ = caller.microphone(ms(800));
    caller.told(ms(900), LiveEvent::ReplyStarted { reply: 2 });
    caller.told(ms(900), words(2, "Seven plus five is twelve."));
    assert!(matches!(caller.next(ms(1_000)), Some(Act::Return { .. })));
    assert_eq!(caller.next(ms(1_000)), Some(Act::Close));

    // Withdrawn call: ReturnLate skips sending and moves on.
    let steps = vec![
        Step::Say(clip(100)),
        Step::Called { again: None },
        Step::Pause(ms(200)),
        Step::ReturnLate("18".into()),
        Step::Close,
    ];
    let mut caller = asked(steps);
    caller.told(ms(500), LiveEvent::ReplyStarted { reply: 1 });
    caller.told(ms(500), called(1));
    assert_eq!(caller.next(ms(500)), None);
    caller.told(
        ms(600),
        LiveEvent::ToolCallEnded {
            reply: 1,
            call: "c".into(),
            end: rig_core::live::CallEnd::Closed {
                why: rig_core::live::CallClosed::Withdrawn,
            },
        },
    );
    assert_eq!(caller.next(ms(700)), Some(Act::Close));
}
