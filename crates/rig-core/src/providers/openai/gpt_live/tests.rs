use super::*;
use crate::completion::ToolDefinition;
use crate::live::tests::{Bench, audio};
use crate::live::{LiveError, LiveLane};

fn setup(tools: bool) -> LiveSetup {
    let name = "lookup".try_into().expect("a name");
    let tool = ToolDefinition::new(name, "Look something up.", json!({"type": "object"}));
    LiveSetup {
        model: "gpt-live-1".into(),
        instructions: "Be brief.".into(),
        voice: Some("marin".into()),
        tools: if tools { vec![tool] } else { Vec::new() },
        extra: None,
    }
}

fn ready() -> Bench<GptLive> {
    let mut bench = Bench::open(GptLive::new(setup(true)));
    bench.read([
        json!({"type": "session.started", "session": {"id": "live_1", "model": "gpt-live-1"}}),
    ]);
    let ready = LiveEvent::Ready {
        session: Some("live_1".into()),
        model: "gpt-live-1".into(),
    };
    assert_eq!(bench.told(), [ready]);
    bench
}

/// `frames` frames of 100 ms, of sound or of silence.
fn stream(frames: usize, sound: bool) -> Vec<Value> {
    let delta = encode(&vec![u8::from(sound); 4_800]);
    vec![json!({"type": "session.output_audio.delta", "delta": delta}); frames]
}

#[test]
fn the_setup_is_the_first_frame_with_each_field_where_the_provider_reads_it() {
    for tools in [true, false] {
        let bench = Bench::open(GptLive::new(setup(tools)));
        let sent = bench.sent();
        let start = sent.first().expect("the setup");
        let at = |pointer: &str| start.pointer(pointer).cloned().unwrap_or_default();
        assert_eq!((sent.len(), at("/type")), (1, json!("session.start")));
        assert_eq!(at("/session/model"), json!("gpt-live-1"));
        assert_eq!(
            at("/session/audio/format"),
            json!({"type": "audio/pcm", "rate": 24_000})
        );
        assert_eq!(at("/session/audio/output/voice"), json!("marin"));
        let delegation = if tools {
            json!({"type": "client"})
        } else {
            Value::Null
        };
        assert_eq!(at("/session/delegation"), delegation);
        // The format is the session's, not one direction's, and no tool list is sent.
        assert!(
            start.pointer("/session/audio/input").is_none()
                && start.pointer("/session/tools").is_none()
        );
    }
    // A request before the link opened is refused, and a close then is the link's.
    let mut early = Bench::unopened(GptLive::new(setup(true)));
    let early_cmd = early.control(LiveControl::Text("too soon".into()));
    assert_eq!(
        early.told(),
        [LiveEvent::Refused {
            command: early_cmd,
            error: LiveError::NotReady,
        }]
    );
    let sent = early.sent();
    assert_eq!(sent.len(), 1, "{sent:?}");
    assert_eq!(
        sent.first().map(|first| text(first, "/type")),
        Some("session.start")
    );
    early.control(LiveControl::Close);
    assert_eq!(
        (early.sent().len(), early.link.script().closed.clone()),
        (1, Some(None))
    );
    let request = OpenAIConfig::new("key").live_socket().expect("a request");
    assert_eq!(
        request.uri().to_string(),
        "wss://api.openai.com/v1/live/sessions"
    );
}

#[test]
fn a_reply_is_the_sound_between_silences_and_its_audio_is_never_the_next_replys() {
    let mut bench = ready();
    bench.read(stream(3, false));
    assert_eq!(
        bench.told(),
        [],
        "silence before the first sound is nobody's"
    );
    // A pause shorter than a second is inside the reply.
    bench.read([stream(2, true), stream(9, false), stream(1, true)].concat());
    let told = bench.told();
    assert_eq!(told.first(), Some(&LiveEvent::ReplyStarted { reply: 1 }));
    assert_eq!(audio(&told).len(), 12);
    assert_eq!(audio(&told).last(), Some(&(1, 1_100, 4_800)));
    assert!(
        !told
            .iter()
            .any(|event| matches!(event, LiveEvent::ReplyEnded { .. }))
    );
    // A second of silence ends it, and the next sound is the next reply from its start.
    bench.read([stream(10, false), stream(4, false), stream(1, true)].concat());
    let told = bench.told();
    let ended = LiveEvent::ReplyEnded {
        reply: 1,
        status: ReplyStatus::Completed,
        why: ReplyEndReason::Silence,
    };
    assert_eq!(
        told.get(10..12),
        Some(&[ended, LiveEvent::ReplyStarted { reply: 2 }][..])
    );
    assert_eq!(audio(&told).last(), Some(&(2, 0, 4_800)));
    assert_eq!(
        audio(&told).len(),
        11,
        "the silence between replies is not played"
    );
}

#[test]
fn a_second_of_silence_ends_a_reply_that_never_sounded() {
    let said = |text: &str| json!({"type": "session.output_transcript.delta", "delta": text});
    let mut bench = ready();
    // Words begin a reply, and silence that is short of a second is inside it, unplayed.
    bench.read([vec![said("one")], stream(9, false), vec![said(" more")]].concat());
    let told = bench.told();
    assert_eq!(told.first(), Some(&LiveEvent::ReplyStarted { reply: 1 }));
    assert_eq!((told.len(), audio(&told).len()), (3, 0));
    // A second of it ends the reply: the words after it are the next reply's.
    bench.read([stream(10, false), vec![said("two")]].concat());
    let ended = LiveEvent::ReplyEnded {
        reply: 1,
        status: ReplyStatus::Completed,
        why: ReplyEndReason::Silence,
    };
    let said = LiveEvent::Said {
        reply: 2,
        text: "two".into(),
    };
    let next = LiveEvent::ReplyStarted { reply: 2 };
    assert_eq!(bench.told(), [ended, next, said]);
}

#[test]
fn a_cut_holds_back_the_rest_of_the_reply_until_the_provider_falls_silent() {
    let mut bench = ready();
    bench.read(stream(2, true));
    let sent = bench.sent().len();
    bench.control(LiveControl::Cut {
        reply: 1,
        played: Duration::from_millis(100),
    });
    bench.media(LiveMedia::EndOfSpeech);
    assert_eq!(
        bench.sent().len(),
        sent,
        "the provider takes no cut and no end of speech"
    );
    // The provider talks on for a while after the person spoke over it.
    bench.read([stream(15, true), stream(1, false), stream(2, true)].concat());
    let told = bench.told();
    assert_eq!(
        audio(&told),
        [
            (1, 0, 4_800),
            (1, 100, 4_800),
            (2, 0, 4_800),
            (2, 100, 4_800)
        ]
    );
    assert!(told.contains(&LiveEvent::NotTruncated { reply: 1 }));
    assert!(told.contains(&LiveEvent::ReplyEnded {
        reply: 1,
        status: ReplyStatus::Cut,
        why: ReplyEndReason::Cut,
    }));
    assert_eq!(bench.session.machine().held(), 16);
}

#[test]
fn a_cut_reply_also_ends_when_the_provider_speaks_after_it_heard_the_person() {
    let said = |words: &str| json!({"type": "session.output_transcript.delta", "delta": words});
    let heard = json!({"type": "session.input_transcript.delta", "delta": " What"});
    // The answer's words come before its sound, or its sound first.
    for words_first in [true, false] {
        let mut bench = ready();
        bench.read([stream(2, true), vec![said(" Once")]].concat());
        bench.control(LiveControl::Cut {
            reply: 1,
            played: Duration::ZERO,
        });
        // The provider talks on with no silence: its words before it heard the person are the cut reply's.
        bench.read([stream(3, true), vec![said(" upon"), heard.clone()]].concat());
        let answer = [vec![said(" In Paris")], stream(2, true)];
        bench.read(if words_first {
            answer.concat()
        } else {
            answer.into_iter().rev().flatten().collect()
        });
        let told = bench.told();
        assert_eq!(
            audio(&told),
            [
                (1, 0, 4_800),
                (1, 100, 4_800),
                (2, 0, 4_800),
                (2, 100, 4_800)
            ],
            "{words_first}"
        );
        let words = |event: &LiveEvent| match event {
            LiveEvent::Said { reply, text } => Some((*reply, text.clone())),
            _ => None,
        };
        let words: Vec<_> = told.iter().filter_map(words).collect();
        assert_eq!(
            words,
            [
                (1, " Once".to_owned()),
                (1, " upon".to_owned()),
                (2, " In Paris".to_owned())
            ]
        );
        assert!(told.contains(&LiveEvent::ReplyEnded {
            reply: 1,
            status: ReplyStatus::Cut,
            why: ReplyEndReason::Cut,
        }));
        assert_eq!(bench.session.machine().held(), 3);
    }
}

#[test]
fn a_delegation_belongs_to_a_reply_that_began_and_never_to_one_that_was_cut() {
    let created = |made: &str| json!({"type": "session.delegation.created", "delegation": {"id": made, "target": "client"}});
    let call = |reply, id: &str| LiveEvent::ToolCall {
        reply,
        call: id.into(),
        name: String::new(),
        arguments: String::new(),
    };
    let result = |call: &str| LiveControl::ToolResult {
        call: call.into(),
        output: "18 degrees".into(),
    };
    let mut bench = ready();
    // The reply in progress delegates, and its end does not end the wait.
    bench.read(
        [
            stream(1, true),
            vec![created("d1"), created("d1")],
            stream(10, false),
        ]
        .concat(),
    );
    let told = bench.told();
    let ended = LiveEvent::ReplyEnded {
        reply: 1,
        status: ReplyStatus::Completed,
        why: ReplyEndReason::Silence,
    };
    assert_eq!(told.get(2), Some(&call(1, "d1")));
    assert_eq!(
        (told.len(), told.last()),
        (14, Some(&ended)),
        "announced once"
    );
    // With no reply in progress the delegation begins the reply that says its answer.
    bench.read([vec![created("d2")], stream(3, false), stream(2, true)].concat());
    let told = bench.told();
    assert_eq!(
        told.get(..2),
        Some(&[LiveEvent::ReplyStarted { reply: 2 }, call(2, "d2")][..])
    );
    assert_eq!(audio(&told), [(2, 0, 4_800), (2, 100, 4_800)]);
    // A cut reply delegates nothing: it ends, and the next reply made the call.
    bench.control(LiveControl::Cut {
        reply: 2,
        played: Duration::ZERO,
    });
    // A delegation named again is no new one: the cut reply goes on, and so does its hold.
    bench.read([vec![created("d2")], stream(1, true), vec![created("d3")]].concat());
    let cut = LiveEvent::ReplyEnded {
        reply: 2,
        status: ReplyStatus::Cut,
        why: ReplyEndReason::Cut,
    };
    let told = bench.told();
    assert_eq!(
        told.get(1..),
        Some(&[cut, LiveEvent::ReplyStarted { reply: 3 }, call(3, "d3")][..])
    );
    let before = bench.sent().len();
    let mut d2_cmd = None;
    for id in ["d1", "d2", "d3"] {
        let cmd = bench.control(result(id));
        if id == "d2" {
            d2_cmd = Some(cmd);
        }
    }
    assert_eq!(
        bench.told(),
        [LiveEvent::Refused {
            command: d2_cmd.expect("d2 command"),
            error: LiveError::UnknownCall("d2".into()),
        }]
    );
    assert_eq!(
        bench.sent().len(),
        before + 2,
        "the cut reply's call takes no result"
    );
    // No end retires a delegation: a cut before the end does, and one after it changes neither.
    for cuts in 0..4 {
        let mut bench = ready();
        bench.read([stream(1, true), vec![created("d1")]].concat());
        let takes = bench.owed("d1", stream(10, false), cuts);
        assert_eq!(takes, cuts & 1 == 0, "{cuts}");
    }
}

#[test]
fn a_delegation_is_a_tool_call_answered_once_as_commentary() {
    let mut bench = ready();
    let result = |call: &str| LiveControl::ToolResult {
        call: call.into(),
        output: "18 degrees".into(),
    };
    let sent = bench.sent().len();
    // A result for a delegation the provider has not made is not sent.
    let first_cmd = bench.control(result("d1"));
    assert_eq!(
        bench.told(),
        [LiveEvent::Refused {
            command: first_cmd,
            error: LiveError::UnknownCall("d1".into()),
        }]
    );
    let created = json!({"type": "session.delegation.created", "delegation": {"id": "d1", "target": "client"}});
    bench.read([created]);
    let call = LiveEvent::ToolCall {
        reply: 1,
        call: "d1".into(),
        name: String::new(),
        arguments: String::new(),
    };
    assert_eq!(bench.told(), [LiveEvent::ReplyStarted { reply: 1 }, call]);
    let sent_cmd = bench.control(result("d1"));
    let dup_cmd = bench.control(result("d1"));
    let frames = bench.sent();
    // One frame went: the commentary, with its client_event_id, delegation, and result.
    let answer = match frames.get(sent..) {
        Some([one]) => one.as_object().expect("an object"),
        other => panic!("{other:?}"),
    };
    let values: Vec<_> = answer.values().cloned().collect();
    let expected = [
        json!("session.commentary.append"),
        json!(format!("c-{}", sent_cmd.get())),
        json!("d1"),
        json!("18 degrees"),
    ];
    assert!(
        answer.len() == 4 && expected.iter().all(|value| values.contains(value)),
        "{answer:?}"
    );
    assert_eq!(
        bench.told(),
        [LiveEvent::Refused {
            command: dup_cmd,
            error: LiveError::UnknownCall("d1".into()),
        }]
    );
}

#[test]
fn the_session_ends_by_its_own_event_and_then_this_side_closes_the_link() {
    let mut bench = ready();
    bench.control(LiveControl::Close);
    assert_eq!(bench.sent().last(), Some(&json!({"type": "session.close"})));
    assert!(
        bench.link.script().closed.is_none(),
        "the link stays open for the final event"
    );
    let error = json!({"type": "error", "error": {"code": "input_audio_rate_limit_exceeded", "message": "too fast"}});
    bench.read([error]);
    let refused = LiveError::Provider {
        code: Some("input_audio_rate_limit_exceeded".into()),
        message: "too fast".into(),
        param: None,
        command: None,
        class: ErrorClass::Survivable,
    };
    assert_eq!(bench.told(), [LiveEvent::Error(refused)]);
    let closed = json!({"type": "session.closed", "reason": "asked"});
    bench.clock.advance(CLOSE_WAIT - Duration::from_secs(1));
    bench
        .link
        .script()
        .inbound
        .push_back(crate::link::Recv::Frame(
            LiveLane::Control,
            closed.to_string(),
        ));
    // The step that read the event asked for the close, which waits for the stream to end.
    let waits = format!("{:?}", [bench.turn(), bench.turn()]);
    assert_eq!(waits, "[Ready(Ok(Continue(()))), Pending]");
    // The event came inside its bound: from here the link's close has its own.
    bench.clock.advance(Duration::from_secs(2));
    assert!(bench.turn().is_pending());
    let ends = crate::link::Recv::Closed(None);
    bench.link.script().inbound.push_back(ends);
    assert_eq!(format!("{:?}", bench.turn()), "Ready(Ok(Break(())))");
    assert_eq!(bench.told(), [LiveEvent::Ended("asked".into())]);
    assert_eq!(
        bench.link.script().closed,
        Some(None),
        "one close, with no status"
    );
}

#[test]
fn a_close_the_provider_does_not_confirm_ends_the_session_as_timed_out() {
    let mut bench = ready();
    bench.control(LiveControl::Close);
    assert_eq!(bench.sent().last(), Some(&json!({"type": "session.close"})));
    // The peer took the frame, keeps the link open and says nothing.
    bench.clock.advance(CLOSE_WAIT - Duration::from_millis(1));
    assert!(bench.turn().is_pending());
    bench.clock.advance(Duration::from_millis(1));
    let ended = format!("{:?}", bench.turn());
    assert_eq!(ended, "Ready(Err(Link(CloseTimedOut(10s))))");
    assert_eq!(format!("{:?}", bench.turn()), "Ready(Ok(Break(())))");
    assert!(bench.link.script().closed.is_none(), "dropped, not closed");
}

/// `frames` frames of a session's track, 20 ms each, every sample at `level`.
fn track(frames: usize, level: i16) -> Vec<LiveMedia> {
    let frame: Vec<u8> = [level; 160]
        .into_iter()
        .flat_map(i16::to_le_bytes)
        .collect();
    vec![LiveMedia::Track(frame.into()); frames]
}

#[test]
fn a_session_begun_with_an_offer_sends_no_start_and_its_replies_are_the_tracks_sound() {
    let (machine, session) = GptLive::for_call(setup(true), AudioFormat::PCM_8K);
    let expected = json!({
        "model": "gpt-live-1",
        "instructions": "Be brief.",
        "audio": {"output": {"voice": "marin"}},
        "delegation": {"type": "client"},
    });
    assert_eq!(session, expected, "the track's codec is the offer's");
    // Until the provider started the session a frame is nobody's and a request is refused.
    let mut bench = Bench::open(machine);
    let hear = |bench: &mut Bench<_>, frames: Vec<LiveMedia>| {
        frames.into_iter().for_each(|frame| bench.media(frame));
    };
    hear(&mut bench, [track(1, 900), track(1, 0)].concat());
    let early_cmd = bench.control(LiveControl::Text("hello".into()));
    assert_eq!(
        bench.told(),
        [LiveEvent::Refused {
            command: early_cmd,
            error: LiveError::NotReady,
        }]
    );
    bench.read([json!({"type": "session.started", "session": {"id": "live_1"}})]);
    assert!(matches!(bench.told().as_slice(), [LiveEvent::Ready { .. }]));

    // The microphone is the track's, and audio in an event is not this wire's.
    bench.media(LiveMedia::Audio(vec![2; 480].into()));
    bench.read(stream(1, true));
    let refused = LiveEvent::Error(LiveError::Unsupported(
        "this wire carries the microphone on its media track",
    ));
    assert_eq!(bench.told(), [refused]);
    assert_eq!(
        bench.sent(),
        [] as [Value; 0],
        "the offer started the session"
    );

    // A codec gives back near silence for silence: a second of it ends the reply.
    hear(
        &mut bench,
        [track(3, 40), track(2, 900), track(49, -40)].concat(),
    );
    let told = bench.told();
    assert_eq!(told.first(), Some(&LiveEvent::ReplyStarted { reply: 1 }));
    assert_eq!(audio(&told).get(1), Some(&(1, 20, 320)));
    assert_eq!((told.len(), audio(&told).len()), (52, 51));
    hear(&mut bench, [track(1, 40), track(2, 900)].concat());
    bench.control(LiveControl::Cut {
        reply: 2,
        played: Duration::from_millis(20),
    });
    // What the track still carries of the cut reply is held back until it falls silent.
    hear(
        &mut bench,
        [track(5, 900), track(1, 0), track(1, 900)].concat(),
    );
    let told = bench.told();
    let ended = |reply, status| LiveEvent::ReplyEnded {
        reply,
        why: if status == ReplyStatus::Cut {
            ReplyEndReason::Cut
        } else {
            ReplyEndReason::Silence
        },
        status,
    };
    assert_eq!(told.get(1), Some(&ended(1, ReplyStatus::Completed)));
    assert!(told.contains(&ended(2, ReplyStatus::Cut)));
    let placed = audio(&told);
    assert_eq!(
        placed.get(1..),
        Some(&[(2, 0, 320), (2, 20, 320), (3, 0, 320)][..])
    );
    // The cut reply's from its cut to the silence that ends it: a frame before the session is none.
    assert_eq!(bench.session.machine().held(), 6);
}

#[test]
fn the_offer_is_posted_as_the_sessions_transport_and_a_reply_without_an_answer_is_an_error() {
    use crate::live::tests::Replying;
    let config = OpenAIConfig::new("key");
    let offer = config.live_sessions().expect("a request");
    assert_eq!(
        (offer.method().as_str(), offer.uri().to_string().as_str()),
        ("POST", "https://api.openai.com/v1/live/sessions")
    );
    let post = |status, body| {
        let http = Replying(status, "", body);
        let offer = config.live_offer(&json!({}), "v=0".into());
        futures::executor::block_on(offer.expect("an offer").post(&http))
    };
    let answered =
        r#"{"session": {"id": "live_1"}, "transport": {"type": "webrtc", "sdp": "v=0 answer"}}"#;
    let answer = post(200, answered).expect("an answer");
    let body = json!({"session": {}, "transport": {"type": "webrtc", "sdp": "v=0"}});
    let line = "POST https://api.openai.com/v1/live/sessions".to_owned();
    let asked = (line, "application/json".to_owned(), body);
    assert_eq!(crate::live::tests::ASKED.take(), asked);
    assert_eq!(
        (answer.sdp.as_str(), answer.id.as_deref()),
        ("v=0 answer", Some("live_1"))
    );
    let blank = r#"{"session": {"id": "live_1"}, "transport": {"sdp": " \r\n"}}"#;
    for empty in [r#"{"session": {"id": "live_1"}}"#, blank] {
        let empty = post(200, empty);
        assert!(
            matches!(empty, Err(ProviderError::Response(_))),
            "{empty:?}"
        );
    }
    let refused = post(400, r#"{"error": {"message": "no"}}"#);
    let status = refused
        .as_ref()
        .err()
        .and_then(ProviderError::provider_response_status);
    assert_eq!(status, Some(http::StatusCode::BAD_REQUEST), "{refused:?}");
}

#[test]
fn silence_after_a_cut_of_a_reply_that_never_sounded_is_not_counted_as_held_back() {
    let mut bench = ready();
    bench.read([json!({"type": "session.output_transcript.delta", "delta": "hi"})]);
    bench.control(LiveControl::Cut {
        reply: 1,
        played: Duration::ZERO,
    });
    bench.read(stream(1, false));
    let ended = LiveEvent::ReplyEnded {
        reply: 1,
        status: ReplyStatus::Cut,
        why: ReplyEndReason::Cut,
    };
    assert!(bench.told().ends_with(&[ended]));
    assert_eq!(bench.session.machine().held(), 0);
}

#[test]
fn a_second_start_a_format_of_no_rate_and_a_frame_of_no_bytes_change_nothing() {
    let started = json!({"type": "session.started", "session": {"id": "live_1"}});
    // The session is ready once, however often the provider says it started.
    let mut bench = ready();
    bench.read([started.clone()]);
    assert_eq!(bench.told(), []);
    // A frame of no bytes is no silence: it does not end a reply that was cut.
    bench.read(stream(1, true));
    bench.control(LiveControl::Cut {
        reply: 1,
        played: Duration::ZERO,
    });
    bench.read([json!({"type": "session.output_audio.delta", "delta": ""})]);
    let told = bench.told();
    let ends = |event: &LiveEvent| matches!(event, LiveEvent::ReplyEnded { .. });
    assert!(!told.iter().any(ends), "{told:?}");
    // A zero sample rate cannot construct a valid AudioFormat.
    assert_eq!(AudioFormat::try_pcm16(0), None);
}
