use super::*;
use crate::completion::ToolDefinition;
use crate::kit::{interleave, permute};
use crate::live::LiveError;
use crate::live::tests::{Bench, audio};
use std::task::Poll;

fn setup() -> LiveSetup {
    let name = "get_weather".try_into().expect("a name");
    let weather = ToolDefinition::new(name, "The weather.", json!({"type": "object"}));
    LiveSetup {
        model: "gpt-realtime-mini".into(),
        instructions: "Be brief.".into(),
        voice: Some("marin".into()),
        tools: vec![weather],
        extra: Some(json!({"audio": {"output": {"speed": 1.1}}})),
    }
}

/// A session that is set up, and whether the app ends the turns.
fn ready(manual: bool) -> Bench<Realtime> {
    let machine = Realtime::new(setup());
    let mut bench = Bench::open(if manual {
        machine.manual_turns()
    } else {
        machine
    });
    assert!(
        bench.sent().is_empty(),
        "nothing is sent before the session is created"
    );
    bench.read([
        json!({"type": "session.created", "session": {"id": "sess_1"}}),
        json!({"type": "session.updated", "session": {"id": "sess_1", "model": "gpt-realtime-mini"}}),
    ]);
    let ready = LiveEvent::Ready {
        session: Some("sess_1".into()),
        model: "gpt-realtime-mini".into(),
    };
    assert_eq!(bench.told(), [ready]);
    bench
}

fn created(id: &str) -> Value {
    json!({"type": "response.created", "response": {"id": id}})
}

fn delta(id: &str, bytes: usize) -> Value {
    let (item, delta) = (format!("item_{id}"), encode(&vec![1; bytes]));
    json!({"type": "response.output_audio.delta", "response_id": id, "item_id": item, "delta": delta})
}

fn done(id: &str, status: &str) -> Value {
    json!({"type": "response.done", "response": {"id": id, "status": status}})
}

fn kinds(sent: &[Value]) -> Vec<&str> {
    sent.iter().map(|event| text(event, "/type")).collect()
}

#[test]
fn the_setup_puts_each_field_where_the_provider_reads_it() {
    for manual in [false, true] {
        let bench = ready(manual);
        let sent = bench.sent();
        let update = sent.first().expect("the setup");
        let at = |pointer: &str| update.pointer(pointer).cloned().unwrap_or_default();
        assert_eq!((sent.len(), at("/type")), (1, json!("session.update")));
        assert_eq!(at("/session/type"), json!("realtime"));
        assert_eq!(at("/session/instructions"), json!("Be brief."));
        assert_eq!(at("/session/audio/input/format/rate"), json!(24_000));
        assert_eq!(at("/session/audio/output/format/type"), json!("audio/pcm"));
        assert_eq!(at("/session/audio/output/voice"), json!("marin"));
        assert_eq!(at("/session/tools/0/name"), json!("get_weather"));
        assert_eq!(
            at("/session/audio/output/speed"),
            json!(1.1),
            "the extra is merged over"
        );
        let detection = at("/session/audio/input/turn_detection");
        assert_eq!(
            detection,
            if manual {
                Value::Null
            } else {
                json!({"type": "server_vad"})
            }
        );
        // The model is the dial's, and nothing of the setup sits at the session's top level.
        assert!(
            update.pointer("/session/model").is_none()
                && update.pointer("/session/voice").is_none()
        );
        assert!(update.pointer("/session/turn_detection").is_none());
    }
    // A request before the session is ready is refused: the setup is the first frame.
    let mut early = Bench::unopened(Realtime::new(setup()));
    early.ask(LiveRequest::Text("too soon".into()));
    early.read([json!({"type": "session.created", "session": {}})]);
    early.ask(LiveRequest::Audio(vec![2; 480].into()));
    assert_eq!(kinds(&early.sent()), ["session.update"]);
    assert_eq!(early.told(), vec![LiveEvent::Error(LiveError::NotReady); 2]);
    let request = OpenAIConfig::new("key")
        .realtime_socket("m 1")
        .expect("a request");
    assert_eq!(
        request.uri().to_string(),
        "wss://api.openai.com/v1/realtime?model=m+1"
    );
}

#[test]
fn a_replys_audio_stays_in_its_reply_in_every_order_its_events_can_come() {
    let run = |seed| {
        let mut bench = ready(false);
        let first = vec![
            delta("a", 4_800),
            delta("a", 2_400),
            delta("a", 4_800),
            done("a", "completed"),
        ];
        let second = vec![delta("b", 9_600), delta("b", 4_800), done("b", "completed")];
        // Both replies are named, then what each sends comes in any order that keeps its own.
        bench.read([created("a"), created("b")]);
        bench.read(interleave(seed, vec![first, second]));
        let mut placed = audio(&bench.told());
        placed.sort();
        placed
    };
    assert_eq!(permute(0..24, run), Ok(()));
    let expected = [
        (1, 0, 4_800),
        (1, 100, 2_400),
        (1, 150, 4_800),
        (2, 0, 9_600),
        (2, 200, 4_800),
    ];
    assert_eq!(run(0), expected);
}

#[test]
fn a_cut_stops_the_replys_audio_and_is_not_held_behind_queued_microphone_audio() {
    let mut bench = ready(true);
    bench.read([created("a"), delta("a", 48_000)]);
    assert_eq!(audio(&bench.told()), [(1, 0, 48_000)]);
    let before = bench.sent().len();
    // The socket takes nothing while five microphone frames and then the cut are queued.
    bench.link.script().blocked.push(LiveLane::Control);
    (0..5).for_each(|_| bench.ask(LiveRequest::Audio(vec![2; 480].into())));
    bench.ask(LiveRequest::Cut {
        reply: 1,
        played: Duration::from_millis(1_600),
    });
    assert_eq!(bench.sent().len(), before, "the link is blocked");
    bench.link.script().blocked.clear();
    bench.drain();
    let sent = bench.sent();
    let order = kinds(sent.get(before..).unwrap_or_default());
    let appends = ["input_audio_buffer.append"; 5];
    assert_eq!(
        order,
        [
            &["response.cancel", "conversation.item.truncate"][..],
            &appends[..]
        ]
        .concat()
    );
    let truncate = sent
        .iter()
        .find(|event| text(event, "/type") == "conversation.item.truncate");
    let truncate = truncate.expect("the truncate");
    // Cut where the person heard it, never past the audio that came.
    assert_eq!(truncate.get("audio_end_ms"), Some(&json!(1_000)));
    assert_eq!(truncate.get("item_id"), Some(&json!("item_a")));

    // What still comes of the cut reply is held back; another reply's audio is not.
    bench.read([
        delta("a", 4_800),
        created("b"),
        delta("b", 4_800),
        delta("a", 4_800),
    ]);
    bench.read([
        json!({"type": "conversation.item.truncated", "item_id": "item_a", "audio_end_ms": 1_000}),
    ]);
    let told = bench.told();
    assert_eq!(audio(&told), [(2, 0, 4_800)]);
    assert_eq!(bench.session.machine().held(), 2);
    assert!(told.contains(&LiveEvent::Truncated {
        reply: 1,
        played: Duration::from_secs(1)
    }));
    // A second cut of the same reply sends nothing.
    let sends = bench.sent().len();
    bench.ask(LiveRequest::Cut {
        reply: 1,
        played: Duration::ZERO,
    });
    assert_eq!(bench.sent().len(), sends);
}

#[test]
fn a_reply_the_provider_is_cancelling_takes_no_cancel_and_one_with_no_audio_no_truncate() {
    let mut bench = ready(false);
    bench.read([
        created("a"),
        delta("a", 9_600),
        json!({"type": "input_audio_buffer.speech_started"}),
    ]);
    bench.ask(LiveRequest::Cut {
        reply: 1,
        played: Duration::from_millis(50),
    });
    bench.read([done("a", "cancelled"), created("b")]);
    bench.ask(LiveRequest::Cut {
        reply: 2,
        played: Duration::from_millis(50),
    });
    let sent = bench.sent();
    assert_eq!(
        kinds(sent.get(1..).unwrap_or_default()),
        ["conversation.item.truncate", "response.cancel"]
    );
    let told = bench.told();
    assert!(told.contains(&LiveEvent::PersonStarted));
    assert!(told.contains(&LiveEvent::ReplyEnded {
        reply: 1,
        status: ReplyStatus::Cut
    }));
    assert!(told.contains(&LiveEvent::NotTruncated { reply: 2 }));
    // The provider ends the turns here: the app's end of speech sends nothing.
    bench.ask(LiveRequest::EndOfSpeech);
    assert_eq!(bench.sent().len(), sent.len());
}

#[test]
fn a_tool_result_is_sent_only_after_the_reply_that_made_the_call_ended() {
    let call = |id: &str| json!({"type": "response.function_call_arguments.done", "response_id": "a", "call_id": id, "name": "get_weather", "arguments": "{}"});
    let result = |id: &str| LiveRequest::ToolResult {
        call: id.into(),
        output: "sunny".into(),
    };
    // The results come before or after the reply ends: the frames are the same.
    let run = |early: u64| {
        let mut bench = ready(false);
        bench.read([created("a"), created("b"), call("c1"), call("c2")]);
        let asked = bench.told();
        let called = |event: &&LiveEvent| matches!(event, LiveEvent::ToolCall { reply: 1, name, .. } if name == "get_weather");
        assert_eq!(asked.iter().filter(called).count(), 2);
        if early == 1 {
            bench.ask(result("c1"));
            bench.ask(result("c2"));
            // Another reply's end is not this one's.
            bench.read([done("b", "completed")]);
            assert_eq!(
                bench.sent().len(),
                1,
                "no result leaves while the reply is in progress"
            );
        }
        bench.read([done("a", "completed")]);
        if early == 0 {
            bench.ask(result("c1"));
            assert_eq!(
                bench.sent().len(),
                2,
                "the reply is asked for once every call is answered"
            );
            bench.ask(result("c2"));
        }
        // A call is answered once.
        bench.ask(result("c1"));
        assert!(
            bench
                .told()
                .contains(&LiveEvent::Error(LiveError::UnknownCall("c1".into())))
        );
        bench.sent().get(1..).unwrap_or_default().to_vec()
    };
    assert_eq!(permute(0..2, run), Ok(()));
    let sent = run(0);
    assert_eq!(
        kinds(&sent),
        [
            "conversation.item.create",
            "conversation.item.create",
            "response.create"
        ]
    );
    assert_eq!(
        sent.first().and_then(|item| item.pointer("/item/call_id")),
        Some(&json!("c1"))
    );
    assert_eq!(
        sent.first().and_then(|item| item.pointer("/item/type")),
        Some(&json!("function_call_output"))
    );
}

#[test]
fn what_comes_for_a_reply_that_was_cut_or_ended_is_not_a_new_replys() {
    let call = |reply: &str, id: &str| json!({"type": "response.function_call_arguments.done", "response_id": reply, "call_id": id, "name": "get_weather", "arguments": "{}"});
    let said = json!({"type": "response.output_audio_transcript.delta", "response_id": "a", "delta": "late"});
    let cut = |reply| LiveRequest::Cut {
        reply,
        played: Duration::ZERO,
    };
    let mut bench = ready(false);
    bench.read([created("a"), delta("a", 4_800), call("a", "c1")]);
    bench.ask(cut(1));
    // The provider names the reply again, and completes it as the cut crosses.
    bench.read([created("a"), delta("a", 4_800), call("a", "c2")]);
    bench.read([done("a", "completed"), delta("a", 4_800), said]);
    bench.read([
        call("a", "c3"),
        call("b", "c4"),
        created("b"),
        call("b", "c1"),
    ]);
    let told = bench.told();
    assert_eq!(audio(&told), [(1, 0, 4_800)]);
    let begun = |event: &&LiveEvent| matches!(event, LiveEvent::ReplyStarted { .. });
    assert_eq!(told.iter().filter(begun).count(), 2, "{told:?}");
    let called = |event: &&LiveEvent| matches!(event, LiveEvent::ToolCall { .. });
    assert_eq!(told.iter().filter(called).count(), 1, "{told:?}");
    assert!(told.contains(&LiveEvent::ReplyEnded {
        reply: 1,
        status: ReplyStatus::Cut
    }));
    assert!(
        !told
            .iter()
            .any(|event| matches!(event, LiveEvent::Said { .. }))
    );
    // The cut reply's call takes no result, and a cut names a reply that is kept.
    bench.ask(LiveRequest::ToolResult {
        call: "c1".into(),
        output: "sunny".into(),
    });
    bench.ask(cut(7));
    let refused = [
        LiveError::UnknownCall("c1".into()),
        LiveError::UnknownReply(7),
    ];
    assert_eq!(bench.told(), refused.map(LiveEvent::Error));
    let sent = bench.sent();
    let order = kinds(sent.get(1..).unwrap_or_default());
    assert_eq!(order, ["response.cancel", "conversation.item.truncate"]);
}

#[test]
fn a_cut_names_the_item_the_person_was_hearing_and_the_setup_as_sent_decides_who_cancels() {
    let part = |item: &str, index: u64| json!({"type": "response.output_audio.delta", "response_id": "a", "item_id": item, "content_index": index, "delta": encode(&[1; 4_800])});
    let mut setup = setup();
    setup.extra =
        Some(json!({"audio": {"input": {"turn_detection": {"interrupt_response": false}}}}));
    let mut bench = Bench::open(Realtime::new(setup));
    bench.read([
        json!({"type": "session.created", "session": {}}),
        json!({"type": "session.updated", "session": {}}),
    ]);
    bench.read([created("a"), part("i", 0), part("j", 1), part("k", 0)]);
    bench.read([json!({"type": "input_audio_buffer.speech_started"})]);
    bench.ask(LiveRequest::Cut {
        reply: 1,
        played: Duration::from_millis(150),
    });
    let sent = bench.sent();
    let cut: Vec<_> = sent.get(1..).unwrap_or_default().to_vec();
    // The provider was told not to interrupt, so the cut cancels; the first item was heard whole.
    let truncate = |item: &str, index: u64, end: u64| json!({"type": "conversation.item.truncate", "item_id": item, "content_index": index, "audio_end_ms": end});
    assert_eq!(
        cut,
        [
            json!({"type": "response.cancel"}),
            truncate("j", 1, 50),
            truncate("k", 0, 0)
        ]
    );
    let confirmed = |item: &str, index: u64, end: u64| json!({"type": "conversation.item.truncated", "item_id": item, "content_index": index, "audio_end_ms": end});
    bench.told();
    bench.read([confirmed("j", 1, 50), confirmed("k", 0, 0)]);
    let truncated = LiveEvent::Truncated {
        reply: 1,
        played: Duration::from_millis(150),
    };
    assert_eq!(bench.told(), [truncated]);

    // Turn detection that the extra fields switch off makes the turns manual.
    let mut manual = self::setup();
    manual.extra = Some(json!({"audio": {"input": {"turn_detection": null}}}));
    let mut bench = Bench::open(Realtime::new(manual));
    bench.read([
        json!({"type": "session.created", "session": {}}),
        json!({"type": "session.updated", "session": {}}),
    ]);
    bench.ask(LiveRequest::EndOfSpeech);
    let sent = bench.sent();
    let order = kinds(sent.get(1..).unwrap_or_default());
    assert_eq!(order, ["input_audio_buffer.commit", "response.create"]);
}

#[test]
fn manual_turns_commit_after_the_audio_and_text_asks_for_a_reply() {
    let mut bench = ready(true);
    bench.ask(LiveRequest::Audio(vec![2; 480].into()));
    bench.ask(LiveRequest::EndOfSpeech);
    bench.ask(LiveRequest::Text("hello".into()));
    let sent = bench.sent();
    let order = kinds(sent.get(1..).unwrap_or_default());
    let spoken = [
        "input_audio_buffer.append",
        "input_audio_buffer.commit",
        "response.create",
    ];
    assert_eq!(
        order,
        [
            &spoken[..],
            &["conversation.item.create", "response.create"][..]
        ]
        .concat()
    );
    assert_eq!(
        sent.get(4)
            .and_then(|item| item.pointer("/item/content/0/text")),
        Some(&json!("hello"))
    );
}

#[test]
fn what_the_provider_says_is_a_typed_error_and_a_frame_that_is_not_json_fails_the_session() {
    let mut bench = ready(false);
    let error = json!({"type": "error", "error": {"code": "response_cancel_not_active", "message": "no active response"}});
    bench.read([error, json!({"type": "an event the machine does not know"})]);
    let refusal = LiveError::Provider {
        code: Some("response_cancel_not_active".into()),
        message: "no active response".into(),
    };
    assert_eq!(bench.told(), [LiveEvent::Error(refusal)]);
    // A close with a status other than a normal end is told, then the session is over.
    bench
        .link
        .script()
        .inbound
        .push_back(crate::link::Recv::Closed(Some(crate::link::Close::new(
            1011, "expired",
        ))));
    assert!(matches!(
        bench.turn(),
        Poll::Ready(Ok(ControlFlow::Break(())))
    ));
    let closed = LiveError::Closed {
        code: 1011,
        reason: "expired".into(),
    };
    assert_eq!(bench.told(), [LiveEvent::Error(closed)]);

    let mut broken = ready(false);
    broken
        .link
        .script()
        .inbound
        .push_back(crate::link::Recv::Frame(
            LiveLane::Control,
            "not json".into(),
        ));
    assert!(matches!(broken.turn(), Poll::Ready(Err(_))));
}

/// A wire with a media track beside its events, as a data channel is.
struct Track;

impl crate::link::Protocol for Track {
    type Dial = ();
    type Up = String;
    type Down = String;
    type Lane = LiveLane;
    type Mode = crate::link::Ordered;
}

impl LiveWire for Track {
    const IN_BAND: bool = false;
}

#[test]
fn on_a_wire_with_a_track_the_machine_carries_no_audio_and_clears_the_providers_buffer() {
    let mut bench = Bench::open(Realtime::<Track>::on_wire(setup()).manual_turns());
    bench.read([
        json!({"type": "session.created", "session": {}}),
        json!({"type": "session.updated", "session": {}}),
        created("a"),
    ]);
    bench.ask(LiveRequest::Audio(vec![2; 480].into()));
    bench.ask(LiveRequest::Cut {
        reply: 1,
        played: Duration::ZERO,
    });
    let sent = bench.sent();
    assert_eq!(
        kinds(&sent),
        [
            "session.update",
            "response.cancel",
            "output_audio_buffer.clear"
        ]
    );
    let update = sent.first().expect("the setup");
    assert!(
        update.pointer("/session/audio/input/format").is_none(),
        "the track's codec is the offer's"
    );
    assert!(
        bench
            .told()
            .iter()
            .any(|event| matches!(event, LiveEvent::Error(LiveError::Unsupported(_))))
    );
}
