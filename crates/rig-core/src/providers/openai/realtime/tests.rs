use super::*;
use crate::completion::ToolDefinition;
use crate::kit::{interleave, permute};
use crate::live::tests::{Bench, audio};
use crate::live::{CallEnd, LiveError};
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
        ..LiveSetup::default()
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
        input: None,
        output: None,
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
    let cmd = early.control(LiveControl::Text("too soon".into()));
    early.read([json!({"type": "session.created", "session": {}})]);
    early.media(LiveMedia::Audio(vec![2; 480].into()));
    assert_eq!(kinds(&early.sent()), ["session.update"]);
    assert_eq!(
        early.told(),
        vec![
            LiveEvent::Refused {
                command: cmd,
                error: LiveError::NotReady,
            },
            LiveEvent::Error(LiveError::NotReady),
        ]
    );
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
    (0..5).for_each(|_| bench.media(LiveMedia::Audio(vec![2; 480].into())));
    bench.control(LiveControl::Cut {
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
    bench.control(LiveControl::Cut {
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
    bench.control(LiveControl::Cut {
        reply: 1,
        played: Duration::from_millis(50),
    });
    bench.read([done("a", "cancelled"), created("b")]);
    bench.control(LiveControl::Cut {
        reply: 2,
        played: Duration::from_millis(50),
    });
    let sent = bench.sent();
    assert_eq!(
        kinds(sent.get(1..).unwrap_or_default()),
        ["conversation.item.truncate", "response.cancel"]
    );
    let told = bench.told();
    assert!(told.contains(&LiveEvent::PersonStarted { item: None }));
    assert!(told.contains(&LiveEvent::ReplyEnded {
        reply: 1,
        status: ReplyStatus::Cut,
        why: ReplyEndReason::Cut,
    }));
    assert!(told.contains(&LiveEvent::NotTruncated { reply: 2 }));
    // The provider ends the turns here: the app's end of speech sends nothing.
    bench.media(LiveMedia::EndOfSpeech);
    assert_eq!(bench.sent().len(), sent.len());
}

#[test]
fn a_tool_result_is_sent_only_after_the_reply_that_made_the_call_ended() {
    let call = |id: &str| json!({"type": "response.function_call_arguments.done", "response_id": "a", "call_id": id, "name": "get_weather", "arguments": "{}"});
    let result = |id: &str| LiveControl::ToolResult {
        reply: 1,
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
            bench.control(result("c1"));
            bench.control(result("c2"));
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
            bench.control(result("c1"));
            assert_eq!(
                bench.sent().len(),
                2,
                "the reply is asked for once every call is answered"
            );
            bench.control(result("c2"));
        }
        // A call is answered once.
        let dup = bench.control(result("c1"));
        assert!(bench.told().contains(&LiveEvent::Refused {
            command: dup,
            error: LiveError::UnknownCall("c1".into()),
        }));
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
    let cut = |reply| LiveControl::Cut {
        reply,
        played: Duration::ZERO,
    };
    let mut bench = ready(false);
    bench.read([created("a"), delta("a", 4_800), call("a", "c1")]);
    bench.control(cut(1));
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
        status: ReplyStatus::Cut,
        why: ReplyEndReason::Cut,
    }));
    assert!(
        !told
            .iter()
            .any(|event| matches!(event, LiveEvent::Said { .. }))
    );
    // The cut reply's call takes no result, and a cut names a reply that is kept.
    let c1 = bench.control(LiveControl::ToolResult {
        reply: 1,
        call: "c1".into(),
        output: "sunny".into(),
    });
    let c2 = bench.control(cut(7));
    let refused = [
        LiveEvent::Refused {
            command: c1,
            error: LiveError::UnknownCall("c1".into()),
        },
        LiveEvent::Refused {
            command: c2,
            error: LiveError::UnknownReply(7),
        },
    ];
    assert_eq!(bench.told(), refused);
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
    bench.control(LiveControl::Cut {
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
    bench.media(LiveMedia::EndOfSpeech);
    let sent = bench.sent();
    let order = kinds(sent.get(1..).unwrap_or_default());
    assert_eq!(order, ["input_audio_buffer.commit", "response.create"]);
}

#[test]
fn manual_turns_commit_after_the_audio_and_text_asks_for_a_reply() {
    let mut bench = ready(true);
    bench.media(LiveMedia::Audio(vec![2; 480].into()));
    bench.media(LiveMedia::EndOfSpeech);
    bench.control(LiveControl::Text("hello".into()));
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
        param: None,
        class: ErrorClass::Survivable,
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

/// 20 ms of a call's track, decoded.
fn frame() -> LiveMedia {
    LiveMedia::Track(vec![1; 320].into())
}

fn buffer(kind: &str, id: &str) -> Value {
    json!({"type": format!("output_audio_buffer.{kind}"), "response_id": id})
}

/// A call whose channel opened and whose session the provider described.
fn call() -> Bench<Realtime<LiveChannel>> {
    let (machine, _) = Realtime::for_call(setup(), AudioFormat::PCM_8K)
        .unwrap_or_else(|e| panic!("valid setup: {e}"));
    let mut bench = Bench::open(machine);
    bench.read([
        json!({"type": "session.created", "session": {"id": "sess_1"}}),
        json!({"type": "session.updated", "session": {"id": "sess_1", "model": "gpt-realtime-mini"}}),
    ]);
    assert!(matches!(bench.told().as_slice(), [LiveEvent::Ready { .. }]));
    bench
}

fn unsupported(told: &[LiveEvent]) -> usize {
    let refused = |event: &&LiveEvent| {
        matches!(
            event,
            LiveEvent::Error(LiveError::Unsupported(_))
                | LiveEvent::Refused {
                    error: LiveError::Unsupported(_),
                    ..
                }
        )
    };
    told.iter().filter(refused).count()
}

#[test]
fn a_calls_offer_carries_the_setup_and_its_channel_sends_none() {
    let (machine, session) = Realtime::for_call(setup(), AudioFormat::PCM_8K)
        .unwrap_or_else(|e| panic!("valid setup: {e}"));
    // The whole of it: the track's codec is the offer's, so no format is named.
    let input = json!({"turn_detection": {"type": "server_vad"}, "transcription": {"model": "gpt-4o-mini-transcribe"}});
    let tool = json!({"type": "function", "name": "get_weather", "description": "The weather.", "parameters": {"type": "object"}});
    let offered = json!({
        "type": "realtime", "model": "gpt-realtime-mini", "output_modalities": ["audio"],
        "instructions": "Be brief.", "tools": [tool],
        "audio": {"input": input, "output": {"voice": "marin", "speed": 1.1}},
    });
    assert_eq!(session, offered);
    // What the extra fields name is theirs, the model too.
    let mut other = setup();
    other.extra = Some(json!({"model": "another"}));
    let (_, session) = Realtime::for_call(other, AudioFormat::PCM_8K)
        .unwrap_or_else(|e| panic!("valid setup: {e}"));
    assert_eq!(session.get("model"), Some(&json!("another")));
    // Until the provider describes the session a frame is nobody's and a request is refused.
    let mut bench = Bench::open(machine);
    bench.media(frame());
    let early_text = bench.control(LiveControl::Text("hello".into()));
    assert_eq!(
        bench.told(),
        [LiveEvent::Refused {
            command: early_text,
            error: LiveError::NotReady,
        }]
    );
    bench.read([
        json!({"type": "session.created", "session": {}}),
        json!({"type": "session.updated", "session": {"model": "gpt-realtime-mini"}}),
    ]);
    assert!(matches!(bench.told().as_slice(), [LiveEvent::Ready { .. }]));
    // Before the session is ready a frame is nobody's, whatever the provider says it plays.
    let (early, _) = Realtime::for_call(setup(), AudioFormat::PCM_8K)
        .unwrap_or_else(|e| panic!("valid setup: {e}"));
    let mut early = Bench::open(early);
    early.read([created("a"), buffer("started", "a")]);
    early.media(frame());
    assert_eq!(
        (audio(&early.told()), early.session.machine().held()),
        (vec![], 1)
    );
    // On a channel that never opens a frame is nobody's and a request is refused too, and nothing waits.
    let (unopened, _) = Realtime::for_call(setup(), AudioFormat::PCM_8K)
        .unwrap_or_else(|e| panic!("valid setup: {e}"));
    let never = crate::driver::Opening::new(std::future::pending());
    let mut never = crate::session::LinkSession::new(unopened, never);
    assert!(never.media(Duration::ZERO, frame()).is_ok());
    let never_cmd = match never.control(Duration::ZERO, LiveControl::Text("hello".into())) {
        Ok(ControlFlow::Continue(id)) => id,
        other => panic!("expected continue: {other:?}"),
    };
    let waiting = never.stats().pending_reliable + never.stats().pending_expirable;
    assert_eq!((never.machine().held(), waiting), (1, 0));
    assert_eq!(
        never.event(),
        Some(LiveEvent::Refused {
            command: never_cmd,
            error: LiveError::NotReady,
        })
    );
    // The microphone is the track's, and a socket has no track.
    bench.media(LiveMedia::Audio(vec![2; 480].into()));
    let mut socket = ready(false);
    socket.media(frame());
    assert_eq!(
        (unsupported(&bench.told()), unsupported(&socket.told())),
        (1, 1)
    );
    assert_eq!(
        bench.sent(),
        [] as [Value; 0],
        "the offer carried the setup"
    );
    assert_eq!(
        (bench.session.machine().held(), socket.sent().len()),
        (1, 1)
    );
}

#[test]
fn the_offer_is_posted_to_the_calls_endpoint_and_a_refusal_is_the_providers_error() {
    use crate::live::tests::Replying;
    let config = OpenAIConfig::new("key");
    let offer = config.realtime_calls().expect("a request");
    assert_eq!(
        (offer.method().as_str(), offer.uri().to_string().as_str()),
        ("POST", "https://api.openai.com/v1/realtime/calls")
    );
    let attached = config.realtime_sideband("rtc_1").expect("a request");
    assert_eq!(
        attached.uri().to_string(),
        "wss://api.openai.com/v1/realtime?call_id=rtc_1"
    );
    let post = |http: Replying| {
        let offer = config.realtime_offer(&json!({"model": "m"}), "v=0".into());
        futures::executor::block_on(offer.expect("an offer").post(&http))
    };
    let answer = post(Replying(201, "/v1/realtime/calls/rtc_1", "v=0 answer")).expect("an answer");
    // The offer and the session are the two parts of a form posted to the calls endpoint.
    let form = json!({"sdp": "v=0", "session": r#"{"model":"m"}"#});
    let line = "POST https://api.openai.com/v1/realtime/calls".to_owned();
    assert_eq!(
        crate::live::tests::ASKED.take(),
        (line, String::new(), form)
    );
    assert_eq!(
        (answer.sdp.as_str(), answer.id.as_deref()),
        ("v=0 answer", Some("rtc_1"))
    );
    let unnamed = post(Replying(201, "", "v=0 answer")).expect("an answer");
    assert_eq!(unnamed.id, None);
    // An id is a path's last step: what follows the path is not the call's.
    let queried = post(Replying(201, "/calls/rtc_1?token=t#part", "v=0")).expect("an answer");
    assert_eq!(queried.id.as_deref(), Some("rtc_1"));
    // An answer never shows its description, and a reply with none is no answer.
    let shown = format!("{answer:?}");
    assert!(shown.contains("rtc_1") && !shown.contains("v=0"), "{shown}");
    let empty = post(Replying(201, "/v1/realtime/calls/rtc_1", " \r\n"));
    assert!(matches!(empty, Err(ProviderError::Response(_))));
    let refused = post(Replying(401, "", "{\"error\":{\"message\":\"no\"}}"));
    assert!(
        matches!(&refused, Err(error) if error.provider_response_status() == Some(http::StatusCode::UNAUTHORIZED)),
        "{refused:?}"
    );
}

/// What a call's channel and its track give, in one order of the two.
#[derive(Clone)]
enum Came {
    Event(Value),
    Frame,
}

#[test]
fn a_track_frame_is_of_the_reply_the_provider_plays_when_it_is_handed_over_in_every_order() {
    let said = json!({"type": "response.output_audio_transcript.delta", "response_id": "a", "delta": "late"});
    let events = [
        created("a"),
        buffer("started", "a"),
        done("a", "completed"),
        buffer("stopped", "a"),
        created("b"),
        // The first reply is over: what names it now changes nothing.
        said,
        buffer("started", "b"),
        buffer("stopped", "a"),
        done("b", "completed"),
        buffer("stopped", "b"),
    ];
    for seed in 0..64 {
        let lanes = vec![
            events.iter().cloned().map(Came::Event).collect(),
            vec![Came::Frame; 16],
        ];
        let mut bench = call();
        // The reply the provider said it plays, and the frames placed in each reply.
        let (mut playing, mut placed, mut held) = (None::<u64>, [0_u128; 3], 0);
        let mut told = Vec::new();
        for came in interleave(seed, lanes) {
            let event = match came {
                Came::Event(event) => event,
                Came::Frame => {
                    bench.media(frame());
                    let reply = playing.unwrap_or_default();
                    let at = placed.get_mut(reply as usize).expect("a reply");
                    let expected: &[_] = if playing.is_some() {
                        &[(reply, *at * 20, 320)]
                    } else {
                        &[]
                    };
                    let from = told.len();
                    told.extend(bench.told());
                    let placed = audio(told.get(from..).unwrap_or_default());
                    assert_eq!(placed, expected, "seed {seed}");
                    (*at, held) = (*at + 1, held + u64::from(playing.is_none()));
                    continue;
                }
            };
            playing = match (text(&event, "/type"), text(&event, "/response_id")) {
                ("output_audio_buffer.started", "a") => Some(1),
                ("output_audio_buffer.started", _) => Some(2),
                ("output_audio_buffer.stopped", "a") => playing.filter(|reply| *reply != 1),
                ("output_audio_buffer.stopped", _) => None,
                _ => playing,
            };
            bench.read([event]);
        }
        told.extend(bench.told());
        let ended = |reply| LiveEvent::ReplyEnded {
            reply,
            status: ReplyStatus::Completed,
            why: ReplyEndReason::Provider,
        };
        let ends = |event: &&LiveEvent| matches!(event, LiveEvent::ReplyEnded { .. });
        assert_eq!(
            told.iter().filter(ends).collect::<Vec<_>>(),
            [&ended(1), &ended(2)]
        );
        assert_eq!(bench.session.machine().held(), held, "seed {seed}");
    }
}

#[test]
fn a_cut_on_a_call_clears_what_the_provider_plays_and_what_is_in_flight_is_held_back() {
    let cut = |reply| LiveControl::Cut {
        reply,
        played: Duration::from_millis(40),
    };
    let part = json!({"type": "response.content_part.added", "response_id": "a", "item_id": "item_a", "content_index": 0, "part": {"type": "audio"}});
    let mut bench = call();
    // Audio in an event is not this wire's: the track's frames are the reply's audio.
    bench.read([created("a"), part, buffer("started", "a"), delta("a", 320)]);
    (0..4).for_each(|_| bench.media(frame()));
    bench.control(cut(1));
    // Frames the provider sent before it read the cut are still on their way.
    (0..3).for_each(|_| bench.media(frame()));
    let truncated = json!({"type": "conversation.item.truncated", "item_id": "item_a", "content_index": 0, "audio_end_ms": 60});
    bench.read([buffer("cleared", "a"), done("a", "cancelled"), truncated]);
    bench.media(frame());
    let told = bench.told();
    assert_eq!(
        audio(&told).len(),
        4,
        "nothing of the reply is emitted after its cut"
    );
    assert!(told.contains(&LiveEvent::ReplyEnded {
        reply: 1,
        status: ReplyStatus::Cut,
        why: ReplyEndReason::Cut,
    }));
    // The provider knows what it played: it says where it cut, and the app's guess is not sent.
    let played = Duration::from_millis(60);
    assert!(
        told.contains(&LiveEvent::Truncated { reply: 1, played }),
        "{told:?}"
    );
    assert_eq!(
        kinds(&bench.sent()),
        ["response.cancel", "output_audio_buffer.clear"]
    );
    assert_eq!(bench.session.machine().held(), 4);

    // A reply the provider finished generating and still plays takes no cancel, and one
    // it cancels itself none either. One it no longer plays has nothing to clear.
    bench.read([created("b"), buffer("started", "b"), done("b", "completed")]);
    bench.control(cut(2));
    bench.read([buffer("cleared", "b"), created("c"), buffer("started", "c")]);
    bench.read([json!({"type": "input_audio_buffer.speech_started"})]);
    bench.control(cut(3));
    bench.read([
        buffer("cleared", "c"),
        done("c", "cancelled"),
        created("d"),
        done("d", "completed"),
    ]);
    bench.control(cut(4));
    let told = bench.told();
    assert!(told.contains(&LiveEvent::ReplyEnded {
        reply: 2,
        status: ReplyStatus::Cut,
        why: ReplyEndReason::Cut,
    }));
    assert!(
        told.contains(&LiveEvent::NotTruncated { reply: 4 }),
        "{told:?}"
    );
    let sent = bench.sent();
    assert_eq!(
        kinds(sent.get(2..).unwrap_or_default()),
        ["output_audio_buffer.clear"; 2]
    );

    // An attached socket told the provider to leave interruption to the app: now a cut cancels.
    let kept = json!({"audio": {"input": {"turn_detection": {"type": "server_vad", "interrupt_response": false}}}});
    bench.read([
        json!({"type": "session.updated", "session": kept.clone()}),
        created("e"),
        buffer("started", "e"),
        json!({"type": "input_audio_buffer.speech_started"}),
    ]);
    bench.control(cut(5));
    let sent = bench.sent();
    assert_eq!(
        kinds(sent.get(4..).unwrap_or_default()),
        ["response.cancel", "output_audio_buffer.clear"]
    );

    // The provider heard the person over a reply it would cancel, and then is told to
    // leave that to the app: the cut cancels.
    let mut bench = call();
    bench.read([
        created("a"),
        json!({"type": "input_audio_buffer.speech_started"}),
        json!({"type": "session.updated", "session": kept}),
    ]);
    bench.control(cut(1));
    assert_eq!(kinds(&bench.sent()), ["response.cancel"]);
}

#[test]
fn a_reply_the_provider_cleared_is_cut_whichever_of_its_two_ends_comes_first() {
    let cut = |reply| LiveEvent::ReplyEnded {
        reply,
        status: ReplyStatus::Cut,
        why: ReplyEndReason::Cut,
    };
    let mut bench = call();
    // No cut was asked: the provider cleared its buffer before the reply's generation ended.
    bench.read([created("a"), buffer("started", "a"), buffer("cleared", "a")]);
    bench.media(frame());
    // Another reply cleared before the first one's end keeps its own fact, and takes none.
    bench.read([created("b"), buffer("started", "b"), buffer("cleared", "b")]);
    bench.read([done("a", "completed"), done("b", "completed")]);
    bench.read([created("c"), buffer("started", "c"), done("c", "completed")]);
    bench.read([buffer("cleared", "c")]);
    let told = bench.told();
    let ends = |event: &&LiveEvent| matches!(event, LiveEvent::ReplyEnded { .. });
    assert_eq!(
        told.iter().filter(ends).collect::<Vec<_>>(),
        [&cut(1), &cut(2), &cut(3)]
    );
    assert_eq!((audio(&told), bench.session.machine().held()), (vec![], 1));
}

/// What can happen to one reply of a call after its `response.created`, a
/// letter each: `S` the provider says it plays it, `P` it stopped, `X` it
/// cleared it, `D` its generation completed, `K` it was cancelled, `F` it
/// failed, `I` it was incomplete, `U` it ended in a word unknown here, `c`
/// this side cuts it. With each order, the step that ends the reply and
/// whether it ends as cut: one that was not ends in the provider's word.
const ORDERS: &[(&str, usize, bool)] = &[
    ("D", 0, false),
    ("K", 0, true),
    ("F", 0, false),
    ("DS", 0, false),
    ("XD", 1, true),
    ("cD", 1, true),
    ("cK", 1, true),
    ("XF", 1, true),
    ("XI", 1, true),
    ("XU", 1, true),
    ("cF", 1, true),
    ("cI", 1, true),
    ("cU", 1, true),
    ("SK", 1, true),
    ("SKc", 1, true),
    ("SDP", 2, false),
    ("SPD", 2, false),
    ("SDX", 2, true),
    ("SXD", 2, true),
    ("SXK", 2, true),
    ("SXF", 2, true),
    ("SFP", 2, false),
    ("SDPX", 2, false),
    ("SDPc", 2, false),
    ("ScKX", 2, true),
    ("SPXD", 3, true),
    ("ScXK", 3, true),
    ("SXcK", 3, true),
    ("ScDX", 3, true),
    ("SDcX", 3, true),
    ("SDcP", 3, true),
    ("ScFX", 3, true),
    ("ScUX", 3, true),
    ("ScXSD", 4, true),
];

/// The provider's word for each of the letters `DKFIU`.
const STATUSES: [&str; 5] = ["completed", "cancelled", "failed", "incomplete", "odd"];

fn weather_call() -> Value {
    json!({"type": "response.function_call_arguments.done", "response_id": "a", "call_id": "c", "name": "get_weather", "arguments": "{}"})
}

fn ended_call(why: CallClosed, unsent: bool) -> LiveEvent {
    LiveEvent::ToolCallEnded {
        reply: 1,
        call: "c".into(),
        end: CallEnd::Closed { why, unsent },
    }
}

#[test]
fn a_transport_failure_ends_a_call_with_a_held_result_once() {
    use crate::error::LinkError;
    use crate::session::Limits;

    enum Failure {
        Send,
        Flush,
        Stuck,
        Read,
    }
    use Failure::*;
    let bound = Limits::default().stuck.expect("stuck bound");
    for failure in [Send, Flush, Stuck, Read] {
        let mut bench = ready(false);
        bench.read([created("a"), weather_call()]);
        let _ = bench.told();
        bench.control(LiveControl::ToolResult {
            reply: 1,
            call: "c".into(),
            output: "sunny".into(),
        });
        if matches!(failure, Send | Stuck) {
            bench.link.script().blocked.push(LiveLane::Control);
            bench.control(LiveControl::Text("next".into()));
            assert!(bench.session.pending(LiveLane::Control) > 0);
        }
        assert!(bench.told().is_empty());
        match failure {
            Send | Flush => bench.link.script().broken = true,
            Stuck => bench.clock.advance(bound),
            Read => bench.link.script().cut = true,
        }
        let turn = bench.turn();
        if matches!(failure, Stuck) {
            assert!(matches!(
                turn,
                Poll::Ready(Err(ProviderError::Link(LinkError::Stuck { .. })))
            ));
        } else {
            assert!(matches!(turn, Poll::Ready(Err(ProviderError::Truncated))));
        }
        let why = match failure {
            Read => CallClosed::Session(LiveError::Closed {
                code: 1006,
                reason: "link failed".into(),
            }),
            _ => CallClosed::MachineFailed,
        };
        assert_eq!(bench.told(), [ended_call(why, true)]);
        assert!(matches!(
            bench.turn(),
            Poll::Ready(Ok(ControlFlow::Break(())))
        ));
        assert!(bench.told().is_empty());
    }
}

#[test]
fn a_failed_heartbeat_ends_the_call_announced_in_the_same_turn() {
    use crate::driver::Opened;
    use crate::link::{Outgoing, Recv};
    use crate::session::LinkSession;

    let up = futures::sink::unfold((), |(), item| async move {
        match item {
            Outgoing::Ping(_) => Err(ProviderError::Truncated),
            _ => Ok(()),
        }
    });
    let frames = [
        json!({"type": "session.created"}),
        json!({"type": "session.updated"}),
        created("a"),
        weather_call(),
    ];
    let down = frames.map(|v| Ok(Recv::Frame(LiveLane::Control, v.to_string())));
    let opened = Opened::duplex(up, futures::stream::iter(down));
    let mut session = LinkSession::from_opened(Realtime::new(setup()), opened);
    let clock = crate::kit::Manual::default();
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    for _ in 0..4 {
        assert!(matches!(
            session.poll_turn(&mut cx, &clock),
            Poll::Ready(Ok(ControlFlow::Continue(())))
        ));
    }
    session = session.with_heartbeat(Some(Duration::from_secs(1)));
    assert!(matches!(
        session.poll_turn(&mut cx, &clock),
        Poll::Ready(Err(ProviderError::Truncated))
    ));
    let mut events = std::iter::from_fn(|| session.event());
    assert!(events.any(|e| matches!(e, LiveEvent::ToolCall { call, .. } if call == "c")));
    let end = ended_call(CallClosed::MachineFailed, false);
    assert_eq!(events.collect::<Vec<_>>(), [end]);
}

#[test]
fn a_full_queue_distinguishes_the_result_from_the_follow_up_request() {
    for room in [0, 1] {
        let mut machine = Realtime::new(setup());
        let mut out = Tx::<LiveSocket, LiveEvent>::default();
        let reply = machine
            .replies
            .named("a")
            .expect("room")
            .expect("new reply");
        let call = machine
            .replies
            .call(reply, ("c", "lookup"), "{}".into())
            .expect("room");
        out.emit(call.expect("announcement")).expect("emit");
        machine
            .replies
            .answer(reply, "c", "ok".into())
            .expect("pending");
        for _ in room..crate::session::Limits::default().reliable_frames {
            out.send(LiveLane::Control, String::new()).expect("space");
        }
        let frame = Input::Frame(LiveLane::Control, done("a", "completed").to_string());
        assert!(matches!(
            machine.step(Duration::ZERO, frame, &mut out),
            Err(ProviderError::Link(crate::error::LinkError::Full { .. }))
        ));
        let _ = machine.step(Duration::ZERO, Input::Closed(None), &mut out);
        let ends: Vec<_> = std::iter::from_fn(|| out.take())
            .filter_map(|event| match event {
                LiveEvent::ToolCallEnded { reply, call, end } => Some((reply, call, end)),
                _ => None,
            })
            .collect();
        let expected = if room == 0 {
            CallEnd::Closed {
                why: CallClosed::MachineFailed,
                unsent: true,
            }
        } else {
            CallEnd::Queued
        };
        assert_eq!(ends, [(reply, "c".to_owned(), expected)]);
    }
}

#[test]
fn every_order_of_a_calls_events_ends_the_reply_at_one_step_and_a_cut_one_takes_no_result() {
    let called = json!({"type": "response.function_call_arguments.done", "response_id": "a", "call_id": "c1", "name": "get_weather", "arguments": "{}"});
    let result = || LiveControl::ToolResult {
        reply: 1,
        call: "c1".into(),
        output: "sunny".into(),
    };
    let results = |sent: &[Value]| {
        let kinds = kinds(sent).into_iter();
        let kinds =
            kinds.filter(|kind| matches!(*kind, "conversation.item.create" | "response.create"));
        kinds.count()
    };
    // The call: none, made first and answered at once, made first and
    // answered after everything, made as the last thing the reply generates.
    for (&(order, end, cut), calls) in ORDERS.iter().flat_map(|row| (0..4).map(move |n| (row, n))) {
        let row = format!("{order}, calls {calls}");
        let mut bench = call();
        bench.read([created("a")]);
        if matches!(calls, 1 | 2) {
            bench.read([called.clone()]);
        }
        if calls == 1 {
            bench.control(result());
        }
        let _started = bench.told();
        // Whether the reply is over for this side, and whether a frame is the reply's.
        let (mut over, mut plays) = (false, false);
        // Whether the provider plays the reply, and how often it was told to clear it.
        let (mut sounding, mut clears) = (false, 0);
        for (at, step) in order.chars().enumerate() {
            let status = "DKFIU".find(step).and_then(|at| STATUSES.get(at));
            if calls == 3 && status.is_some() {
                bench.read([called.clone()]);
                let announced = |event: &LiveEvent| matches!(event, LiveEvent::ToolCall { .. });
                assert_eq!(bench.told().iter().any(announced), !over, "{row}");
                bench.control(result());
            }
            match (step, status) {
                (_, Some(status)) => bench.read([done("a", status)]),
                ('S', _) => bench.read([buffer("started", "a")]),
                ('P', _) => bench.read([buffer("stopped", "a")]),
                ('X', _) => bench.read([buffer("cleared", "a")]),
                _ => {
                    bench.control(LiveControl::Cut {
                        reply: 1,
                        played: Duration::ZERO,
                    });
                }
            }
            // A cut clears the buffer of a reply the provider plays, and of no other.
            clears += usize::from(step == 'c' && sounding && !over);
            sounding =
                !matches!(step, 'P' | 'X') && at != end && (sounding || step == 'S' && !over);
            let sent = bench.sent();
            let kinds = kinds(&sent).into_iter();
            let told = kinds
                .filter(|kind| *kind == "output_audio_buffer.clear")
                .count();
            assert_eq!(told, clears, "{row}, step {at}");
            over |= matches!(step, 'c' | 'X' | 'K') || at == end;
            plays = !over && (step == 'S' || (status.is_some() && plays));
            bench.media(frame());
            let told = bench.told();
            assert_eq!(audio(&told).len(), usize::from(plays), "{row}, step {at}");
            let ended = told.iter().find_map(|event| match event {
                LiveEvent::ReplyEnded { status, .. } => Some(status.clone()),
                _ => None,
            });
            let word = order
                .chars()
                .find_map(|step| STATUSES.get("DKFIU".find(step)?));
            let how = match word {
                _ if cut => ReplyStatus::Cut,
                Some(&"completed") => ReplyStatus::Completed,
                word => ReplyStatus::Other(word.copied().unwrap_or_default().to_owned()),
            };
            assert_eq!(ended, (at == end).then_some(how), "{row}, step {at}");
            // A result goes when its reply ended, and never for a reply that was cut.
            let goes = matches!(calls, 1 | 3) && !cut && at >= end;
            assert_eq!(
                results(&bench.sent()),
                2 * usize::from(goes),
                "{row}, step {at}"
            );
        }
        if calls == 2 {
            let cmd = bench.control(result());
            let unknown = LiveEvent::Refused {
                command: cmd,
                error: LiveError::UnknownCall("c1".into()),
            };
            assert_eq!(bench.told().contains(&unknown), cut, "{row}");
            assert_eq!(results(&bench.sent()), 2 * usize::from(!cut), "{row}");
        }
    }
}

#[test]
fn on_a_call_the_provider_says_where_a_cut_is_whatever_this_side_guessed() {
    let part = |item: &str| json!({"type": "response.content_part.added", "response_id": "a", "item_id": item, "content_index": 0, "part": {"type": "audio"}});
    let truncated = |item: &str, end: u64| json!({"type": "conversation.item.truncated", "item_id": item, "content_index": 0, "audio_end_ms": end});
    let cut = LiveControl::Cut {
        reply: 1,
        played: Duration::ZERO,
    };
    let at = |played| LiveEvent::Truncated {
        reply: 1,
        played: Duration::from_millis(played),
    };
    // A frame read before the channel named its part is that part's.
    let mut bench = call();
    bench.read([created("a"), buffer("started", "a")]);
    bench.media(frame());
    bench.read([part("one")]);
    bench.control(cut.clone());
    bench.read([truncated("one", 500)]);
    let told = bench.told();
    assert!(told.contains(&at(500)), "{told:?}");
    // A later part is cut where the provider says, after the 20 ms before it.
    let mut bench = call();
    bench.read([created("a"), part("one"), buffer("started", "a")]);
    bench.media(frame());
    bench.read([part("two")]);
    bench.control(cut);
    bench.read([truncated("two", 200)]);
    let told = bench.told();
    assert!(told.contains(&at(220)), "{told:?}");
}

#[test]
fn a_cut_before_the_first_frame_is_confirmed_by_the_part_the_channel_named() {
    let named = |kind: &str, reply: &str| json!({"type": kind, "response_id": reply, "item_id": format!("item_{reply}"), "content_index": 0, "part": {"type": "audio"}, "audio_end_ms": 40});
    let part = |reply: &str| named("response.content_part.added", reply);
    let mut bench = call();
    // The part of another reply, named while this one plays, is not this one's.
    bench.read([created("a"), part("a"), buffer("started", "a")]);
    bench.read([created("b"), part("b")]);
    bench.control(LiveControl::Cut {
        reply: 1,
        played: Duration::ZERO,
    });
    bench.read([buffer("cleared", "a"), done("a", "cancelled")]);
    bench.read([named("conversation.item.truncated", "a")]);
    let played = Duration::from_millis(40);
    let told = bench.told();
    assert!(
        told.contains(&LiveEvent::Truncated { reply: 1, played }),
        "{told:?}"
    );
}

#[test]
fn a_late_start_that_names_no_reply_in_progress_leaves_the_one_playing() {
    let mut bench = call();
    bench.read([created("a"), buffer("started", "a"), done("a", "completed")]);
    bench.read([buffer("stopped", "a"), created("b"), buffer("started", "b")]);
    bench.read([done("b", "completed")]);
    for late in ["a", "never"] {
        bench.read([buffer("started", late)]);
        bench.media(frame());
    }
    let ended = LiveEvent::ReplyEnded {
        reply: 2,
        status: ReplyStatus::Completed,
        why: ReplyEndReason::Provider,
    };
    let told = bench.told();
    assert_eq!(audio(&told), [(2, 0, 320), (2, 20, 320)]);
    assert!(!told.contains(&ended), "it is still played");
    bench.read([buffer("stopped", "b")]);
    assert_eq!(bench.told(), [ended]);
}

#[test]
fn on_a_call_a_reply_ends_when_the_provider_stopped_playing_it_and_its_tool_result_goes_then() {
    let called = json!({"type": "response.function_call_arguments.done", "response_id": "a", "call_id": "c1", "name": "get_weather", "arguments": "{}"});
    let result = || LiveControl::ToolResult {
        reply: 1,
        call: "c1".into(),
        output: "sunny".into(),
    };
    let mut bench = call();
    bench.read([
        created("a"),
        buffer("started", "a"),
        called.clone(),
        done("a", "completed"),
    ]);
    bench.control(result());
    bench.media(frame());
    let told = bench.told();
    assert_eq!(audio(&told), [(1, 0, 320)], "the reply is still played");
    assert!(
        !told
            .iter()
            .any(|event| matches!(event, LiveEvent::ReplyEnded { .. }))
    );
    assert_eq!(bench.sent(), [] as [Value; 0]);
    bench.read([buffer("stopped", "a")]);
    assert_eq!(
        kinds(&bench.sent()),
        ["conversation.item.create", "response.create"]
    );
    // A reply the provider plays nothing of ends at its own end.
    bench.read([created("b"), done("b", "completed")]);
    let ended = |reply| LiveEvent::ReplyEnded {
        reply,
        status: ReplyStatus::Completed,
        why: ReplyEndReason::Provider,
    };
    assert_eq!(
        bench.told(),
        [
            ended(1),
            LiveEvent::ToolCallEnded {
                reply: 1,
                call: "c1".into(),
                end: CallEnd::Queued
            },
            LiveEvent::ReplyStarted { reply: 2 },
            ended(2)
        ]
    );

    // A result another connection gave settles the call here.
    let given = json!({"type": "conversation.item.added", "item": {"type": "function_call_output", "call_id": "c1"}});
    let mut bench = call();
    bench.read([created("a"), called, done("a", "completed"), given]);
    let res_cmd = bench.control(result());
    let events = bench.told();
    assert!(events.contains(&LiveEvent::ToolCallEnded {
        reply: 1,
        call: "c1".into(),
        end: CallEnd::Closed {
            why: CallClosed::Withdrawn,
            unsent: false
        }
    }));
    assert!(events.contains(&LiveEvent::Refused {
        command: res_cmd,
        error: LiveError::UnknownCall("c1".into()),
    }));
    assert_eq!(bench.sent(), [] as [Value; 0]);
}

/// A cut reply's transcript is told until the reply ends. After a reply's
/// end its call takes a result unless the provider cancelled the reply or it
/// was cut before that end, and a cut after the end changes neither: the
/// same on a socket and on a call.
fn after_a_cut<W: LiveWire>(bench: impl Fn() -> Bench<Realtime<W>>) {
    let said = json!({"type": "response.output_audio_transcript.delta", "response_id": "a", "delta": "late"});
    let called = json!({"type": "response.function_call_arguments.done", "response_id": "a", "call_id": "c1", "name": "get_weather", "arguments": "{}"});
    let cut = LiveControl::Cut {
        reply: 1,
        played: Duration::ZERO,
    };
    let mut words = bench();
    words.read([created("a")]);
    words.control(cut.clone());
    words.read([said.clone(), done("a", "cancelled"), said]);
    let told = words.told();
    let words = |event: &&LiveEvent| matches!(event, LiveEvent::Said { reply: 1, .. });
    assert_eq!(told.iter().filter(words).count(), 1, "{told:?}");
    // The reply's end, whether it was cut before it, and whether its call then takes a result.
    let rows = [
        ("completed", false, true),
        ("incomplete", false, true),
        ("failed", false, true),
        ("cancelled", false, false),
        ("completed", true, false),
        ("cancelled", true, false),
    ];
    for ((status, before, takes), after) in rows.iter().flat_map(|row| [(*row, 0), (*row, 2)]) {
        let mut bench = bench();
        bench.read([created("a"), called.clone()]);
        let cuts = u8::from(before) | after;
        let taken = bench.owed("c1", vec![done("a", status)], cuts);
        assert_eq!(taken, takes, "{status} {cuts}");
    }
}

#[test]
fn a_cut_replys_words_are_told_until_its_end_and_a_cut_after_an_end_changes_no_call() {
    after_a_cut(|| ready(false));
    after_a_cut(call);
}

#[test]
fn a_sideband_sets_what_its_setup_holds_steers_the_call_and_refuses_what_is_the_calls() {
    let bare = LiveSetup {
        model: "gpt-realtime-mini".into(),
        ..LiveSetup::default()
    };
    let bench = Bench::open(Realtime::sideband(bare));
    assert_eq!(
        bench.sent(),
        [json!({"type": "session.update", "session": {"type": "realtime"}})]
    );

    let mut bench = Bench::open(Realtime::sideband(setup()));
    let sent = bench.sent();
    let update = sent.first().expect("the setup");
    let at = |pointer: &str| update.pointer(pointer).cloned().unwrap_or_default();
    assert_eq!(at("/session/instructions"), json!("Be brief."));
    assert_eq!(at("/session/tools/0/name"), json!("get_weather"));
    assert_eq!(at("/session/audio/output/voice"), json!("marin"));
    assert!(
        at("/session/audio/input").is_null() && at("/session/output_modalities").is_null(),
        "what the setup leaves empty stays the call's: {update}"
    );
    // Before the provider described the session every request is refused as early, the call's too.
    let early_cmd = bench.control(LiveControl::Text("early".into()));
    bench.media(LiveMedia::EndOfSpeech);
    assert_eq!(
        bench.told(),
        vec![
            LiveEvent::Refused {
                command: early_cmd,
                error: LiveError::NotReady,
            },
            LiveEvent::Error(LiveError::NotReady),
        ]
    );
    bench.read([json!({"type": "session.updated", "session": {"id": "sess_1", "model": "gpt-realtime-mini"}})]);
    assert!(matches!(bench.told().as_slice(), [LiveEvent::Ready { .. }]));

    // It hears and plays nothing: the call's audio, turns and cuts are not its to send.
    bench.read([created("a"), buffer("started", "a"), delta("a", 4_800)]);
    let cut = LiveControl::Cut {
        reply: 1,
        played: Duration::ZERO,
    };
    let microphone = LiveMedia::Audio(vec![2; 480].into());
    bench.media(microphone);
    bench.media(LiveMedia::EndOfSpeech);
    bench.control(cut);
    bench.media(frame());
    let told = bench.told();
    assert_eq!((unsupported(&told), audio(&told)), (4, vec![]));
    assert_eq!(bench.sent().len(), 1, "none of them was sent");

    // It sees the call's tool call and answers it, and it says what the model is to do.
    let called = json!({"type": "response.function_call_arguments.done", "response_id": "a", "call_id": "c1", "name": "get_weather", "arguments": "{}"});
    bench.read([called, done("a", "completed")]);
    let reply = bench.told().into_iter().find_map(|event| match event {
        LiveEvent::ToolCall { reply, call, .. } if call == "c1" => Some(reply),
        _ => None,
    });
    bench.control(LiveControl::ToolResult {
        reply: reply.expect("sideband tool call"),
        call: "c1".into(),
        output: "sunny".into(),
    });
    bench.control(LiveControl::Text("Say goodbye.".into()));
    let sent = bench.sent();
    let steered = ["conversation.item.create", "response.create"].repeat(2);
    assert_eq!(kinds(sent.get(1..).unwrap_or_default()), steered);
    assert_eq!(
        sent.get(1).and_then(|item| item.pointer("/item/call_id")),
        Some(&json!("c1"))
    );
}

#[test]
fn a_reply_the_provider_does_not_name_is_not_begun_and_no_unnamed_event_is_its() {
    let mut bench = ready(false);
    let said = json!({"type": "response.output_audio_transcript.delta", "delta": "whose"});
    let sound = json!({"type": "response.output_audio.delta", "delta": encode(&[1; 480])});
    bench.read([
        json!({"type": "response.created", "response": {}}),
        said,
        sound,
    ]);
    assert_eq!(bench.told(), []);
    assert_eq!(bench.session.machine().held(), 1);
}

#[test]
fn a_startup_language_joins_the_transcription_settings_and_raw_ones_may_not_race_it() {
    let tag = |tag: &str| LanguageTag::new(tag).expect("a tag");
    let mut typed = setup();
    typed.input_language = Some(tag("fr"));
    let model =
        json!({"audio": {"input": {"transcription": {"model": "whisper-1", "prompt": "names"}}}});
    typed.extra = Some(model);
    let at = |bench: &Bench<Realtime>, frame: usize| {
        let sent = bench.sent().get(frame).cloned().unwrap_or_default();
        sent.pointer("/session/audio/input/transcription").cloned()
    };
    // The caller's transcription model and its siblings stay; the native update writes the same object.
    let mut bench = Bench::open(Realtime::new(typed.clone()));
    bench.read([
        json!({"type": "session.created"}),
        json!({"type": "session.updated"}),
    ]);
    let fr = json!({"model": "whisper-1", "prompt": "names", "language": "fr"});
    assert_eq!(at(&bench, 0), Some(fr));
    bench.native(RealtimeControl::SetLanguage(tag("es")));
    assert_eq!(
        at(&bench, 1),
        Some(json!({"model": "whisper-1", "language": "es"}))
    );
    // With no typed language the setup is as it was; xAI names its own field.
    let untyped = ready(false);
    assert_eq!(
        at(&untyped, 0),
        Some(json!({"model": "gpt-4o-mini-transcribe"}))
    );
    let mut hint = setup();
    hint.input_language = Some(tag("fr"));
    let mut xai = Bench::open(crate::providers::xai::live::new(hint));
    xai.read([json!({"type": "conversation.created"})]);
    assert_eq!(at(&xai, 0), Some(json!({"language_hint": "fr"})));
    // A call's offer carries it; a sideband, GPT Live and Gemini (recovery too) refuse it.
    let (_, offer) = Realtime::for_call(typed.clone(), AudioFormat::PCM_8K).expect("a call");
    assert_eq!(
        offer.pointer("/audio/input/transcription/language"),
        Some(&json!("fr"))
    );
    let field = |result: Result<(), SetupError>| result.map_err(|error| error.field);
    let sideband = Realtime::sideband(typed.clone());
    assert_eq!(field(sideband.validate_setup()), Err("input_language"));
    let gpt = crate::providers::openai::gpt_live::GptLive::validate(&typed);
    assert_eq!(field(gpt), Err("input_language"));
    let plain = LiveSetup {
        model: "models/gemini-live".into(),
        ..LiveSetup::default()
    };
    let mut french = plain.clone();
    french.input_language = Some(tag("fr"));
    use crate::providers::gemini::live::GeminiLive;
    let gemini = GeminiLive::new(plain).with_setup_recovery(french);
    assert_eq!(field(gemini.validate_setup()), Err("input_language"));
    // Extra fields that set either leaf or replace an object above it are refused, whichever way it is checked.
    let raced = [
        json!({"audio": {"input": {"transcription": {"language": "de"}}}}),
        json!({"audio": {"input": {"transcription": {"language_hint": "de"}}}}),
        json!({"audio": {"input": {"transcription": null}}}),
        json!({"audio": {"input": false}}),
        json!({"audio": null}),
    ];
    for extra in raced {
        let mut raw = setup();
        raw.extra = Some(extra.clone());
        assert!(Realtime::validate(&raw).is_ok());
        if extra.pointer("/audio/input/transcription").is_some() {
            assert!(Realtime::new(raw.clone()).validate_setup().is_ok());
        }
        raw.input_language = Some(tag("fr"));
        assert_eq!(
            field(Realtime::new(raw.clone()).validate_setup()),
            Err("extra")
        );
        assert_eq!(field(Realtime::validate(&raw)), Err("extra"), "{extra}");
    }
}

fn french() -> RealtimeControl {
    RealtimeControl::SetLanguage(LanguageTag::new("fr").expect("a tag"))
}

fn french_echo(id: &str, model: &str) -> Value {
    let transcription = json!({"language": "fr", "model": model});
    json!({"type": "session.updated", "event_id": id,
        "session": {"audio": {"input": {"transcription": transcription}}}})
}

fn accepted(command: CommandId, id: &str) -> LiveEvent {
    LiveEvent::Accepted {
        command,
        receipt: Receipt {
            event_id: Some(id.to_owned()),
            ..Receipt::default()
        },
    }
}

#[test]
fn a_replayed_session_update_cannot_accept_another_language_command() {
    let mut setup = setup();
    setup.input_language = Some(LanguageTag::new("fr").expect("a tag"));
    let mut bench = Bench::open(Realtime::new(setup));
    let startup = french_echo("startup", "gpt-4o-mini-transcribe");
    bench.read([json!({"type": "session.created"}), startup.clone()]);
    assert!(matches!(bench.told().as_slice(), [LiveEvent::Ready { .. }]));
    let first = bench.native(french());
    let second = bench.native(french());
    let echo = |id| french_echo(id, "whisper-1");
    bench.read([echo("e1"), echo("e1"), startup]);
    assert_eq!(bench.told(), [accepted(first, "e1")]);
    assert_eq!(
        bench.session.machine().transcription_model.as_deref(),
        Some("whisper-1")
    );
    bench.read([echo("e2")]);
    assert_eq!(bench.told(), [accepted(second, "e2")]);
}

#[test]
fn a_language_receipt_needs_its_own_control_frame_handed_over() {
    use crate::kit::Memory;
    use crate::session::LinkSession;

    let link = Memory::<LiveSocket>::default();
    let mut bench = Bench {
        session: LinkSession::from_opened(Realtime::new(setup()).manual_turns(), link.ordered()),
        link,
        clock: Default::default(),
    };
    let _ = bench.turn();
    bench.read([
        json!({"type": "session.created"}),
        json!({"type": "session.updated"}),
    ]);
    assert!(matches!(bench.told().as_slice(), [LiveEvent::Ready { .. }]));
    let first = bench.native(french());
    bench.link.script().blocked.push(LiveLane::Control);
    let second = bench.native(french());
    // Two reliable Audio frames pass the blocked Control head.
    bench.media(LiveMedia::EndOfSpeech);
    assert!(matches!(
        bench.link.script().sent.as_slice(),
        [.., (LiveLane::Audio, _), (LiveLane::Audio, _)]
    ));
    assert_eq!(bench.session.pending(LiveLane::Control), 1);
    let echo = |id| french_echo(id, "whisper-1");
    bench.read([echo("first"), echo("early")]);
    assert_eq!(bench.told(), [accepted(first, "first")]);
    bench.link.script().blocked.clear();
    bench.read([echo("early"), echo("second")]);
    assert_eq!(bench.told(), [accepted(second, "second")]);
}

#[test]
fn a_queued_language_command_can_time_out_but_not_take_a_provider_error() {
    let deadline = Duration::from_millis(100);
    let mut bench = Bench::open(Realtime::new(setup()).with_options(LiveOptions {
        receipt_deadline: Some(deadline),
        ..LiveOptions::default()
    }));
    bench.read([
        json!({"type": "session.created"}),
        json!({"type": "session.updated"}),
    ]);
    let _ = bench.told();
    let sent = bench.native(french());
    bench.link.script().blocked.push(LiveLane::Control);
    let queued = bench.native(french());
    let error = |id| {
        let error = json!({"client_event_id": format!("rt-{id}"), "message": "no"});
        json!({"type": "error", "error": error})
    };
    bench.read([error(sent), error(queued)]);
    assert!(matches!(bench.told().as_slice(), [
        LiveEvent::Refused { command, error: LiveError::Provider { .. } },
        LiveEvent::Error(LiveError::Provider { .. })
    ] if *command == sent));
    bench.clock.advance(deadline);
    let _ = bench.turn();
    assert_eq!(
        bench.told(),
        [LiveEvent::Refused {
            command: queued,
            error: LiveError::ReceiptTimedOut
        }]
    );
    bench.link.script().blocked.clear();
    bench.read([french_echo("late", "whisper-1")]);
    assert!(bench.told().is_empty());
}

#[test]
fn extra_cannot_erase_socket_formats_even_without_a_language() {
    for extra in [
        json!({"audio": null}),
        json!({"audio": {"input": false}}),
        json!({"audio": {"output": []}}),
    ] {
        let raw = LiveSetup {
            extra: Some(extra.clone()),
            ..LiveSetup::default()
        };
        let result = Realtime::new(raw).validate_setup();
        assert_eq!(result.map_err(|e| e.field), Err("extra"), "{extra}");
    }
}

#[test]
fn ready_reports_each_echoed_format_and_the_machine_takes_it_as_its_own() {
    let pcm = |rate: u64| json!({"type": "audio/pcm", "rate": rate});
    let (sixteen, pcmu) = (Some(AudioFormat::PCM_16K), json!({"type": "audio/pcmu"}));
    let cases = [
        (
            json!({"input": {"format": pcm(16_000)}, "output": {"format": pcm(16_000)}}),
            sixteen,
            sixteen,
        ),
        (
            json!({"input": {"format": pcmu}, "output": {"format": pcm(48_000)}}),
            Some(AudioFormat::G711Mu),
            Some(AudioFormat::PCM_48K),
        ),
        (
            json!({"output": {"format": {"type": "audio/pcma", "rate": 8_000}}}),
            None,
            Some(AudioFormat::G711A),
        ),
        (
            json!({"input": {"format": pcm(0)}, "output": {"format": {"type": "audio/pcm"}}}),
            None,
            None,
        ),
        (
            json!({"input": {"format": {"type": "audio/pcmu", "rate": 16_000}}, "output": {"format": "pcm16"}}),
            None,
            None,
        ),
    ];
    for (audio, input, output) in cases {
        let machine = crate::providers::xai::live::new(setup());
        let mut bench = Bench::open(machine.with_audio_format(AudioFormat::PCM_16K));
        bench.read([json!({"type": "conversation.created"}), delta("early", 960)]);
        bench.read([json!({"type": "session.updated", "session": {"audio": audio}})]);
        let told = bench.told();
        let ready = LiveEvent::Ready {
            session: None,
            model: String::new(),
            input,
            output,
        };
        // Audio before Ready is neither told nor counted: its format was not yet known.
        assert_eq!(told, [ready], "{audio}");
        let (input, output) = (input.or(sixteen), output.or(sixteen));
        let machine = bench.session.machine();
        assert_eq!((Some(machine.input_format()), machine.held()), (input, 0));
        bench.read([created("a"), delta("a", 960)]);
        let later = json!({"audio": {"output": {"format": pcm(8_000)}}});
        bench.read([json!({"type": "session.updated", "session": later})]);
        let chunk = bench.told().into_iter().find_map(|event| match event {
            LiveEvent::Audio(chunk) => Some(chunk.format),
            _ => None,
        });
        // A later description changes no format.
        assert_eq!(
            (chunk, Some(bench.session.machine().output_format())),
            (output, output)
        );
    }
}

#[test]
fn transcripts_carry_their_item_part_and_whether_they_are_whole() {
    let mut bench = Bench::open(Realtime::new(setup()).with_raw_events(true));
    bench.read([
        json!({"type": "session.created"}),
        json!({"type": "session.updated"}),
    ]);
    let _ready = bench.told();
    let heard = |kind: &str, item: &str, text: Value| {
        let kind = format!("conversation.item.input_audio_transcription.{kind}");
        let field = if kind.ends_with("delta") {
            "delta"
        } else {
            "transcript"
        };
        let mut frame = json!({"type": kind, "item_id": item, "content_index": 0});
        if let Some(frame) = frame.as_object_mut() {
            frame.insert(field.to_owned(), text);
        }
        frame
    };
    let said = |kind: &str, response: &str, field: &str, text: &str| json!({"type": kind, "response_id": response, "item_id": "out", field: text});
    bench.read([
        heard("delta", "one", json!("Same ")),
        heard("delta", "two", json!("Same")),
        heard("delta", "one", json!("words")),
        heard("completed", "one", json!("Same words.")),
        heard("completed", "one", json!("Same words.")),
        heard("completed", "two", json!("")),
        heard("completed", "three", Value::Null),
        heard("delta", "", json!("?")),
    ]);
    bench.read([
        created("r1"),
        said(
            "response.output_audio_transcript.delta",
            "r1",
            "delta",
            "Hi",
        ),
        said("response.audio_transcript.delta", "r1", "delta", "!"),
        done("r1", "completed"),
        said(
            "response.output_audio_transcript.delta",
            "r1",
            "delta",
            "late",
        ),
        created("r2"),
        said(
            "response.output_audio_transcript.done",
            "r1",
            "transcript",
            "Hi there!",
        ),
        said(
            "response.audio_transcript.done",
            "gone",
            "transcript",
            "Lost.",
        ),
    ]);
    let compact = |event: &LiveEvent| match event {
        LiveEvent::Heard {
            item,
            content_index,
            text,
            done,
        } => Some(format!("heard {item:?} {content_index:?} {text:?} {done}")),
        LiveEvent::Said {
            reply,
            item,
            content_index,
            text,
            done,
        } => Some(format!(
            "said {reply} {item:?} {content_index:?} {text:?} {done}"
        )),
        LiveEvent::Raw(raw) => Some(format!("raw {}", raw.kind)),
        _ => None,
    };
    let told: Vec<_> = bench.told().iter().filter_map(compact).collect();
    let mirror = "raw conversation.item.input_audio_transcription.delta";
    assert_eq!(
        told,
        [
            r#"heard Some("one") Some(0) "Same " false"#,
            mirror,
            r#"heard Some("two") Some(0) "Same" false"#,
            mirror,
            r#"heard Some("one") Some(0) "words" false"#,
            mirror,
            r#"heard Some("one") Some(0) "Same words." true"#,
            r#"heard Some("one") Some(0) "Same words." true"#,
            r#"heard Some("two") Some(0) "" true"#,
            r#"heard None Some(0) "?" false"#,
            mirror,
            r#"said 1 Some("out") None "Hi" false"#,
            r#"said 1 Some("out") None "!" false"#,
            r#"said 1 Some("out") None "Hi there!" true"#,
            "raw response.output_audio_transcript.done",
            "raw response.audio_transcript.done",
        ]
    );
}

#[test]
fn a_repeated_speech_start_touches_no_newer_reply() {
    let start = |item: &str| json!({"type": "input_audio_buffer.speech_started", "item_id": item});
    let cut = |bench: &mut Bench<Realtime>, reply| {
        let played = Duration::from_millis(50);
        bench.control(LiveControl::Cut { reply, played });
        let sent = bench.sent();
        kinds(&sent)
            .iter()
            .filter(|kind| **kind == "response.cancel")
            .count()
    };
    let starts = |bench: &mut Bench<Realtime>| -> Vec<Option<String>> {
        let told = bench.told().into_iter();
        let item = |event| match event {
            LiveEvent::PersonStarted { item } => Some(item),
            _ => None,
        };
        told.filter_map(item).collect()
    };
    let mut bench = ready(false);
    bench.read([
        created("a"),
        delta("a", 9_600),
        start("A"),
        done("a", "cancelled"),
    ]);
    // A on the wire again, during a newer reply: not told, and that reply's cut still cancels it.
    bench.read([created("b"), delta("b", 9_600), start("A")]);
    assert_eq!(starts(&mut bench), [Some("A".to_owned())]);
    assert_eq!(cut(&mut bench, 2), 1);
    // A fresh start interrupts the reply in progress: the provider cancels it itself.
    bench.read([created("c"), delta("c", 9_600), start("B")]);
    assert_eq!(cut(&mut bench, 3), 1);
    bench.read([
        json!({"type": "input_audio_buffer.speech_started"}),
        start(""),
    ]);
    assert_eq!(starts(&mut bench), [Some("B".to_owned()), None, None]);
    // Only the latest 64 are remembered.
    bench.read((0..64).map(|n| start(&format!("n{n}"))));
    bench.read([start("A")]);
    assert_eq!(starts(&mut bench).last(), Some(&Some("A".to_owned())));
}
