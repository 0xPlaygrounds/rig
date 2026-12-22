use std::task::{Context, Poll, Waker};

use serde_json::json;

use super::*;
use crate::kit::{Manual, Memory};
use crate::link::{Close, Recv};
use crate::session::LinkSession;
use TranscriptionCommand::{Audio, Clear, Commit};
use TranscriptionEvent::{CommitRefused, Committed, Completed, Delta, Failed, Ready, Unreadable};

struct Bench {
    session: LinkSession<RealtimeTranscription<&'static str>>,
    link: Memory<LiveSocket>,
    clock: Manual,
}

impl Bench {
    fn unopened(machine: RealtimeTranscription<&'static str>) -> Self {
        let link = Memory::default();
        let session = LinkSession::from_opened(machine, link.folded());
        let clock = Manual::default();
        Self {
            session,
            link,
            clock,
        }
    }
    fn open() -> Self {
        let mut bench = Self::unopened(RealtimeTranscription::new("m"));
        assert!(bench.turn().is_ready());
        bench
    }
    fn turn(&mut self) -> Poll<Result<ControlFlow<()>, ProviderError>> {
        let mut cx = Context::from_waker(Waker::noop());
        self.session.poll_turn(&mut cx, &self.clock)
    }
    fn ask(&mut self, command: TranscriptionCommand<&'static str>) {
        let asked = self.session.command(Duration::ZERO, command);
        assert!(matches!(asked, Ok(ControlFlow::Continue(()))));
        let _handed_over = self.turn();
    }
    fn hear(&mut self, frame: Value) {
        self.raw(frame.to_string());
    }
    fn raw(&mut self, frame: String) {
        let frame = Recv::Frame(LiveLane::Control, frame);
        self.link.script().inbound.push_back(frame);
        let turn = self.turn();
        assert!(matches!(turn, Poll::Ready(Ok(ControlFlow::Continue(())))));
    }
    fn told(&mut self) -> Vec<TranscriptionEvent<&'static str>> {
        std::iter::from_fn(|| self.session.event()).collect()
    }
    fn sent(&self) -> Vec<Value> {
        let sent = self.link.script().sent.clone();
        let parsed = sent
            .iter()
            .map(|(_, f)| serde_json::from_str(f).expect("JSON"));
        parsed.collect()
    }
    fn kinds(&self) -> Vec<String> {
        let kind = |frame: &Value| frame["type"].as_str().unwrap_or_default().to_owned();
        self.sent().iter().map(kind).collect()
    }
}

fn committed(item: &str) -> Value {
    json!({"type": "input_audio_buffer.committed", "item_id": item})
}

fn taken(item: &str, commit: Option<&'static str>) -> TranscriptionEvent<&'static str> {
    let item = item.to_owned();
    Committed { item, commit }
}

fn empty_commit(fields: Value) -> Value {
    let mut error = json!({"type": "invalid_request_error", "code": EMPTY_COMMIT, "message": "x"});
    if let (Some(error), Value::Object(fields)) = (error.as_object_mut(), fields) {
        error.extend(fields);
    }
    json!({"type": "error", "error": error})
}

#[test]
fn the_setup_goes_first_and_input_keeps_its_order() {
    let mut bench = Bench::unopened(RealtimeTranscription::new("m"));
    for command in [Audio(Bytes::from_static(&[1, 0])), Commit("a"), Clear] {
        let asked = bench.session.command(Duration::ZERO, command);
        assert!(
            asked.is_ok_and(|flow| flow.is_continue()),
            "before the link opened"
        );
    }
    while bench.kinds().len() < 4 {
        let _pending = bench.turn();
    }
    assert_eq!(
        bench.kinds(),
        [
            "session.update",
            "input_audio_buffer.append",
            "input_audio_buffer.commit",
            "input_audio_buffer.clear"
        ]
    );
    assert_eq!(
        bench.sent().first().map(|setup| &setup["session"]),
        Some(&json!({"type": "transcription", "audio": {"input": {
            "format": {"type": "audio/pcm", "rate": 24000},
            "transcription": {"model": "m"},
            "turn_detection": null,
        }}}))
    );
    assert_eq!(bench.sent()[1]["audio"], "AQA=");
}

#[test]
fn a_commit_returns_its_value_with_its_own_item() {
    let mut bench = Bench::open();
    bench.ask(Commit("first"));
    bench.ask(Commit("second"));
    bench.hear(committed("i1"));
    bench.hear(committed("i2"));
    // The provider ended a turn nobody asked it to.
    bench.hear(committed("i3"));
    assert_eq!(
        bench.told(),
        [
            taken("i1", Some("first")),
            taken("i2", Some("second")),
            taken("i3", None)
        ]
    );
}

#[test]
fn a_refused_commit_takes_no_other_commit_with_it() {
    for refusal in [json!({"event_id": "tr-1"}), json!({})] {
        let mut bench = Bench::open();
        bench.ask(Commit("short"));
        bench.ask(Commit("words"));
        bench.hear(empty_commit(refusal));
        bench.hear(committed("i1"));
        let told = bench.told();
        assert!(matches!(
            told.first(),
            Some(CommitRefused {
                commit: "short",
                ..
            })
        ));
        assert_eq!(told.get(1), Some(&taken("i1", Some("words"))));
    }
    // An error that names a later commit settles that one.
    let mut bench = Bench::open();
    bench.ask(Commit("words"));
    bench.ask(Commit("short"));
    bench.hear(empty_commit(json!({"event_id": "tr-2"})));
    bench.hear(committed("i1"));
    let told = bench.told();
    assert!(matches!(
        told.first(),
        Some(CommitRefused {
            commit: "short",
            ..
        })
    ));
    assert_eq!(told.get(1), Some(&taken("i1", Some("words"))));
}

#[test]
fn another_error_settles_no_commit() {
    let mut bench = Bench::open();
    bench.ask(Commit("words"));
    let error = json!({"code": "rate_limited", "message": "x"});
    bench.hear(json!({"type": "error", "error": error}));
    bench.hear(committed("i1"));
    let told = bench.told();
    assert!(matches!(told.first(), Some(TranscriptionEvent::Error(_))));
    assert_eq!(told.get(1), Some(&taken("i1", Some("words"))));
}

#[test]
fn a_link_that_ends_settles_every_open_commit_once() {
    for code in [1000, 1011] {
        let mut bench = Bench::open();
        bench.ask(Commit("a"));
        bench.ask(Commit("b"));
        let reason = String::new();
        let close = Recv::Closed(Some(Close { code, reason }));
        bench.link.script().inbound.push_back(close);
        assert!(matches!(
            bench.turn(),
            Poll::Ready(Ok(ControlFlow::Break(())))
        ));
        let told = bench.told();
        let lost = told.iter().filter_map(|event| match event {
            CommitRefused { commit, .. } => Some(*commit),
            _ => None,
        });
        assert_eq!(lost.collect::<Vec<_>>(), ["a", "b"]);
        assert_eq!(told.len(), if code == 1000 { 2 } else { 3 });
    }
    let mut bench = Bench::open();
    bench.ask(Commit("a"));
    bench.link.script().cut = true;
    assert!(matches!(bench.turn(), Poll::Ready(Err(_))));
    assert!(matches!(
        bench.told().as_slice(),
        [CommitRefused { commit: "a", .. }]
    ));
}

#[test]
fn text_usage_and_failures_name_their_item() {
    let kind = |kind: &str| format!("conversation.item.input_audio_transcription.{kind}");
    let mut bench = Bench::open();
    bench.hear(json!({"type": "session.updated", "session": {"id": "s"}}));
    bench.hear(json!({"type": "session.updated", "session": {"id": "s"}}));
    bench.hear(json!({"type": kind("delta"), "item_id": "i", "content_index": 0, "delta": "He"}));
    bench.hear(json!({"type": kind("delta"), "item_id": "i", "delta": ""}));
    let tokens = json!({"type": "tokens", "input_tokens": 4, "output_tokens": 0});
    let long = json!({"type": "duration", "seconds": 1.5});
    for usage in [tokens, long, json!({"type": "new"}), Value::Null] {
        let text = "Hello";
        bench.hear(
            json!({"type": kind("completed"), "item_id": "i", "transcript": text, "usage": usage}),
        );
    }
    bench.hear(
        json!({"type": kind("failed"), "item_id": "j", "error": {"code": "c", "message": "m"}}),
    );
    let mut told = bench.told().into_iter();
    let session = Some("s".to_owned());
    assert_eq!(told.next(), Some(Ready { session }));
    let (item, text) = ("i".to_owned(), "He".to_owned());
    let content_index = Some(0);
    assert_eq!(
        told.next(),
        Some(Delta {
            item,
            content_index,
            text
        })
    );
    let billed = told.by_ref().take(4).map(|event| match event {
        Completed { usage, text, .. } if text == "Hello" => usage,
        other => panic!("{other:?}"),
    });
    let tokens = TranscriptionUsage::Tokens {
        input: Some(4),
        output: Some(0),
        total: None,
    };
    let seconds = TranscriptionUsage::Seconds(1.5);
    assert_eq!(
        billed.collect::<Vec<_>>(),
        [Some(tokens), Some(seconds), None, None]
    );
    assert!(matches!(told.next(), Some(Failed { item, .. }) if item == "j"));
    assert_eq!(told.next(), None);
}

#[test]
fn one_unreadable_frame_is_told_and_skipped() {
    let mut bench = Bench::open();
    bench.raw(r#"{"type":"input_audio_buffer.committed","item_id":"#.to_owned());
    bench.raw("[]".to_owned());
    bench.hear(committed("i1"));
    assert!(matches!(
        bench.told().as_slice(),
        [Unreadable { .. }, Committed { .. }]
    ));
}

#[test]
fn a_stalled_link_drops_no_audio() {
    let mut bench = Bench::open();
    bench.link.script().blocked.push(LiveLane::Control);
    for _ in 0..600 {
        bench.ask(Audio(Bytes::from_static(&[0; 480])));
    }
    // Past the age at which a conversation drops its microphone.
    bench.clock.advance(Duration::from_secs(3));
    bench.link.script().blocked.clear();
    while bench.session.stats().pending_reliable > 0 {
        let _pending = bench.turn();
    }
    assert_eq!(bench.kinds().len(), 601);
    let stats = bench.session.stats();
    assert_eq!((stats.expired, stats.evicted), (0, 0));
}

#[test]
fn a_setup_the_provider_would_refuse_is_not_sent() {
    let machine = || RealtimeTranscription::<()>::new("m");
    assert!(machine().validate_setup().is_ok());
    assert!(
        RealtimeTranscription::<()>::new(" ")
            .validate_setup()
            .is_err()
    );
    assert!(
        machine()
            .with_turn_detection(json!("vad"))
            .validate_setup()
            .is_err()
    );
    let format = machine().with_audio_format(AudioFormat::PCM_16K);
    assert!(format.validate_setup().is_err());
    let config = OpenAIConfig::new("k").with_base_url("https://unit.invalid/v1");
    let dial = config.transcription_socket().expect("dial");
    let uri = dial.uri().to_string();
    assert_eq!(uri, "wss://unit.invalid/v1/realtime?intent=transcription");
}

/// The provider has nothing to say while speech goes out, so no turn ends.
#[test]
fn an_owner_learns_that_the_link_caught_up_without_a_word_from_the_peer() {
    use std::future::Future as _;
    let mut bench = Bench::open();
    bench.link.script().blocked.push(LiveLane::Control);
    for _ in 0..3 {
        bench.ask(Audio(Bytes::from_static(&[0; 480])));
    }
    let mut cx = Context::from_waker(Waker::noop());
    let Bench {
        session,
        link,
        clock,
    } = &mut bench;
    let caught_up = |s: &LinkSession<_>| s.pending(LiveLane::Audio) < 2;
    let mut waiting = Box::pin(session.turn_until(&*clock, caught_up));
    assert!(waiting.as_mut().poll(&mut cx).is_pending());
    link.script().blocked.clear();
    let polled = std::iter::repeat_with(|| waiting.as_mut().poll(&mut cx));
    let mut polled = polled.take(8).filter(Poll::is_ready);
    assert!(matches!(polled.next(), Some(Poll::Ready(None))));
    drop(polled);
    drop(waiting);
    // What the peer says still ends a turn first.
    bench
        .link
        .script()
        .inbound
        .push_back(Recv::Frame(LiveLane::Control, committed("i").to_string()));
    let turn = bench.session.turn_until(&bench.clock, |_| true);
    let turn = std::pin::pin!(turn).poll(&mut cx);
    assert!(matches!(
        turn,
        Poll::Ready(Some(Ok(ControlFlow::Continue(()))))
    ));
    assert_eq!(bench.told(), [taken("i", None)]);
}

/// Whatever ends the session, every commit is settled, and once.
#[test]
fn a_commit_is_settled_when_a_step_fails_and_when_the_app_closes() {
    let lost = |told: Vec<TranscriptionEvent<&'static str>>| {
        let lost = told.into_iter().filter_map(|event| match event {
            CommitRefused { commit, .. } => Some(commit),
            _ => None,
        });
        lost.collect::<Vec<_>>()
    };
    let full = |frames| {
        let mut bench = Bench::unopened(RealtimeTranscription::new("m"));
        let limits = crate::session::Limits {
            reliable_frames: frames,
            ..Default::default()
        };
        bench.session = bench.session.with_limits(limits);
        bench
    };
    // The commit whose own frame found no room is refused with the rest.
    let mut bench = full(1);
    let first = bench.session.command(Duration::ZERO, Commit("a"));
    assert!(first.is_ok());
    let second = bench.session.command(Duration::ZERO, Commit("b"));
    assert!(second.is_err());
    assert_eq!(lost(bench.told()), ["a", "b"]);
    // So is one that waits when audio finds no room.
    let mut bench = full(1);
    let first = bench.session.command(Duration::ZERO, Commit("a"));
    assert!(first.is_ok());
    let audio = Audio(vec![0; 8].into());
    assert!(bench.session.command(Duration::ZERO, audio).is_err());
    assert_eq!(lost(bench.told()), ["a"]);
    // And one made before a setup that is refused.
    let mut bench = Bench::unopened(RealtimeTranscription::new(" "));
    let first = bench.session.command(Duration::ZERO, Commit("a"));
    assert!(first.is_ok());
    assert!(matches!(bench.turn(), Poll::Ready(Err(_))));
    assert_eq!(lost(bench.told()), ["a"]);
    // The link is not read once the app closed it.
    let mut bench = Bench::open();
    bench.ask(Commit("a"));
    bench.ask(TranscriptionCommand::Close);
    assert_eq!(lost(bench.told()), ["a"]);
    let _late = bench.session.command(Duration::ZERO, Commit("b"));
    let _end = bench.turn();
    assert_eq!(lost(bench.told()), ["b"]);
    // Nor when the commit follows before the close went out.
    let mut bench = Bench::open();
    let closed = bench
        .session
        .command(Duration::ZERO, TranscriptionCommand::Close);
    assert!(closed.is_ok());
    let late = bench.session.command(Duration::ZERO, Commit("late"));
    assert!(late.is_ok());
    bench.link.script().inbound.push_back(Recv::Closed(None));
    let _end = bench.turn();
    assert_eq!(lost(bench.told()), ["late"]);
}

#[test]
fn one_commit_too_many_is_refused_and_takes_no_other_with_it() {
    let mut bench = Bench::open();
    for _ in 0..MAX_PENDING_RECEIPTS {
        bench.ask(Commit("kept"));
    }
    bench.ask(Commit("extra"));
    let told = bench.told();
    let limit = MAX_PENDING_RECEIPTS;
    let error = LiveError::TooManyPendingCommands { limit };
    assert_eq!(
        told,
        [CommitRefused {
            commit: "extra",
            error
        }]
    );
    for _ in 0..MAX_PENDING_RECEIPTS {
        bench.hear(committed("item"));
    }
    assert_eq!(
        bench.told(),
        vec![taken("item", Some("kept")); MAX_PENDING_RECEIPTS]
    );
}

/// Only what this session reads of a nested object can make its frame
/// unreadable.
#[test]
fn a_repeated_member_nobody_reads_does_not_hide_the_session() {
    let mut bench = Bench::open();
    let session = r#"{"id":"s","model":1,"model":2}"#;
    bench.raw(format!(
        r#"{{"type":"session.updated","session":{session}}}"#
    ));
    let session = Some("s".to_owned());
    assert_eq!(bench.told(), [Ready { session }]);
}
