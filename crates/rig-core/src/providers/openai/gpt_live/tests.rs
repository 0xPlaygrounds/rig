use super::*;
use crate::completion::ToolDefinition;
use crate::decision::DecisionPart;
use crate::live::CallEnd;
use crate::live::tests::{Bench, audio};
use crate::live::{Activity, CaptionAdmission, CommandId, LiveError, LiveLane, VoiceId};
use crate::providers::openai::realtime::MessageRole;

fn setup(tools: bool) -> LiveSetup {
    let name = "lookup".try_into().expect("a name");
    let tool = ToolDefinition::new(name, "Look something up.", json!({"type": "object"}));
    LiveSetup {
        model: "gpt-live-1".into(),
        instructions: "Be brief.".into(),
        voice: Some("marin".into()),
        tools: if tools { vec![tool] } else { Vec::new() },
        extra: None,
        ..LiveSetup::default()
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
        input: None,
        output: None,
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
fn a_prestarted_socket_takes_audio_without_sending_another_start() {
    let mut bench = Bench::open(GptLive::from_started_socket(
        "forked".into(),
        "gpt-live-1".into(),
    ));
    assert!(
        bench.sent().is_empty(),
        "the peer has already accepted setup"
    );
    assert!(
        matches!(bench.told().as_slice(), [LiveEvent::Ready { session: Some(id), .. }] if id == "forked")
    );
    bench.media(LiveMedia::Audio(vec![1; 4800].into()));
    bench.drain();
    let sent = bench.sent();
    assert_eq!(sent.len(), 1);
    assert_eq!(
        sent.first().and_then(|f| f.get("type")),
        Some(&json!("session.input_audio.append"))
    );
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
        item: None,
        content_index: None,
        text: "two".into(),
        done: false,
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
    bench.read([stream(15, true), stream(5, false), stream(2, true)].concat());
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
    assert_eq!(bench.session.machine().held(), 20);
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
        let words = |event: &LiveEvent<GptLiveEvent>| match event {
            LiveEvent::Said { reply, text, .. } => Some((*reply, text.clone())),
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
    let delegated = |reply, id: &str| {
        LiveEvent::Native(GptLiveEvent::Delegated {
            delegation: id.into(),
            target: DelegationTarget::Client,
            reply: Some(reply),
            response: None,
        })
    };
    let call = |reply, id: &str| LiveEvent::ToolCall {
        reply,
        call: id.into(),
        name: String::new(),
        arguments: String::new(),
    };
    let result = |reply, call: &str| LiveControl::ToolResult {
        reply,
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
    assert_eq!(told.get(2), Some(&delegated(1, "d1")));
    assert_eq!(told.get(3), Some(&call(1, "d1")));
    assert_eq!(
        (told.len(), told.last()),
        (15, Some(&ended)),
        "announced once"
    );
    // With no reply in progress the delegation begins the reply that says its answer.
    bench.read([vec![created("d2")], stream(3, false), stream(2, true)].concat());
    let told = bench.told();
    assert_eq!(
        told.get(..3),
        Some(
            &[
                LiveEvent::ReplyStarted { reply: 2 },
                delegated(2, "d2"),
                call(2, "d2"),
            ][..]
        )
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
        told.as_slice(),
        &[
            LiveEvent::ToolCallEnded {
                reply: 2,
                call: "d2".into(),
                end: CallEnd::Closed {
                    why: CallClosed::Cut,
                    unsent: false
                }
            },
            LiveEvent::NotTruncated { reply: 2 },
            cut,
            LiveEvent::ReplyStarted { reply: 3 },
            delegated(3, "d3"),
            call(3, "d3"),
        ][..]
    );
    let before = bench.sent().len();
    let mut d2_cmd = None;
    for (reply, id) in [(1, "d1"), (2, "d2"), (3, "d3")] {
        let cmd = bench.control(result(reply, id));
        if id == "d2" {
            d2_cmd = Some(cmd);
        }
    }
    assert_eq!(
        bench.told(),
        [
            LiveEvent::ToolCallEnded {
                reply: 1,
                call: "d1".into(),
                end: CallEnd::Queued
            },
            LiveEvent::Refused {
                command: d2_cmd.expect("d2 command"),
                error: LiveError::UnknownCall("d2".into()),
            },
            LiveEvent::ToolCallEnded {
                reply: 3,
                call: "d3".into(),
                end: CallEnd::Queued
            }
        ]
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
        reply: 1,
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
    let delegated = LiveEvent::Native(GptLiveEvent::Delegated {
        delegation: "d1".into(),
        target: DelegationTarget::Client,
        reply: Some(1),
        response: None,
    });
    let call = LiveEvent::ToolCall {
        reply: 1,
        call: "d1".into(),
        name: String::new(),
        arguments: String::new(),
    };
    assert_eq!(
        bench.told(),
        [LiveEvent::ReplyStarted { reply: 1 }, delegated, call]
    );
    let sent_cmd = bench.control(result("d1"));
    let dup_cmd = bench.control(result("d1"));
    let frames = bench.sent();
    // One frame went: the commentary, with its event_id, delegation, and result.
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
        [
            LiveEvent::ToolCallEnded {
                reply: 1,
                call: "d1".into(),
                end: CallEnd::Queued
            },
            LiveEvent::Refused {
                command: dup_cmd,
                error: LiveError::UnknownCall("d1".into()),
            }
        ]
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
        class: ErrorClass::Survivable,
    };
    assert_eq!(bench.told(), [LiveEvent::Error(refused)]);
    let closed = json!({"type": "session.closed", "reason": "asked"});
    bench
        .clock
        .advance(crate::live::DEFAULT_CLOSE_WAIT - Duration::from_secs(1));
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
fn receipt_deadlines_stop_at_session_end_even_if_the_link_is_still_closing() {
    let wait = Duration::from_millis(50);
    let mut bench = Bench::open(GptLive::new(setup(true)).with_receipt_deadline(Some(wait)));
    bench.read([json!({"type":"session.started"})]);
    let _ = bench.told();
    bench.native(GptLiveControl::Describe);
    bench.read([json!({"type":"session.closed","reason":"done"})]);
    assert_eq!(bench.told(), [LiveEvent::Ended("done".into())]);
    bench.clock.advance(wait);
    assert!(bench.turn().is_pending());
    assert!(bench.told().is_empty());
}

#[test]
fn a_close_the_provider_does_not_confirm_ends_the_session_as_timed_out() {
    let mut bench = ready();
    bench.control(LiveControl::Close);
    assert_eq!(bench.sent().last(), Some(&json!({"type": "session.close"})));
    // The peer took the frame, keeps the link open and says nothing.
    bench
        .clock
        .advance(crate::live::DEFAULT_CLOSE_WAIT - Duration::from_millis(1));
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
    let (machine, session) = GptLive::for_call(setup(true), AudioFormat::PCM_8K)
        .unwrap_or_else(|e| panic!("valid setup: {e}"));
    let expected = json!({
        "model": "gpt-live-1",
        "instructions": "Be brief.",
        "audio": {"output": {"voice": "marin"}},
        "delegation": {"type": "client"},
        "store": false,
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
        [track(5, 900), track(25, 0), track(1, 900)].concat(),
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
    assert_eq!(bench.session.machine().held(), 30);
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
    bench.read(stream(5, false));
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
    let ends = |event: &LiveEvent<GptLiveEvent>| matches!(event, LiveEvent::ReplyEnded { .. });
    assert!(!told.iter().any(ends), "{told:?}");
    // A zero sample rate cannot construct a valid AudioFormat.
    assert_eq!(AudioFormat::try_pcm16(0), None);
}

fn assert_setup_err<T>(result: Result<T, SetupError>, field: &str, value: Option<&str>) {
    let err = result
        .err()
        .unwrap_or_else(|| panic!("expected SetupError for {field}"));
    assert_eq!(err.field, field);
    if let Some(expected) = value {
        assert_eq!(err.value, expected);
    }
}

fn live_setup(instructions: &str) -> LiveSetup {
    LiveSetup {
        model: crate::providers::openai::GPT_LIVE_1_1.into(),
        instructions: instructions.into(),
        ..LiveSetup::default()
    }
}

fn ready_with(machine: GptLive) -> Bench<GptLive> {
    let mut bench = Bench::open(machine);
    bench.read([
        json!({"type": "session.started", "session": {"id": "s_1", "model": "gpt-live-1"}}),
    ]);
    let _ = bench.told();
    bench
}

fn tool_def(name: &str, description: &str, schema: Value) -> ToolDefinition {
    ToolDefinition::new(
        name.try_into().unwrap_or_else(|e| panic!("{e}")),
        description,
        schema,
    )
}

/// Compare the two startup encoders directly. The recorded voice sessions
/// use client delegation and do not cover Responses settings.
#[test]
fn startup_payload_and_delegation_modes_agree_across_wires() {
    use crate::completion::{Effort, Reasoning, ServiceTier, Verbosity};
    use crate::decision::{ChoiceOption, Question};
    use crate::message::ToolChoice;

    let save_tool = tool_def(
        "save_answer",
        "Save a verified field.",
        json!({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}),
    );
    let decisions_delegation = Delegation::Decisions {
        model: "gpt-6-luna".into(),
        questions: vec![Question::choice(
            Some("helper".into()),
            "Route the request.",
            vec![ChoiceOption::new("LIGHT"), ChoiceOption::new("HEAVY")],
        )],
    };
    let mut decisions_setup = live_setup("Be concise.");
    decisions_setup.voice = Some("marin".into());

    let mut backend = ResponsesBackend::new("gpt-6.2-sol");
    backend.instructions = Some("Handle complex questions.".into());
    backend.tools = vec![save_tool.clone()];
    backend.tool_choice = Some(ToolChoice::Auto);
    backend.parallel_tool_calls = Some(false);
    backend.max_output_tokens = Some(OutputTokens::new(512).unwrap_or_else(|e| panic!("{e}")));
    backend.service_tier = Some(ServiceTier::Priority);
    backend.reasoning = Some(Reasoning::Effort(Effort::Low));
    backend.reasoning_summary = Some("auto".into());
    backend.verbosity = Some(Verbosity::Low);
    backend.extra = Some(json!({"metadata":{"purpose":"lookup"}}));
    let responses_delegation = Delegation::responses(backend);
    let responses_setup = live_setup("Speak naturally.");

    for (label, case, delegation, expected_type) in [
        (
            "auto_with_tools",
            setup(true),
            Delegation::Auto,
            Some("client"),
        ),
        ("auto_without_tools", setup(false), Delegation::Auto, None),
        (
            "none",
            live_setup("Answer directly."),
            Delegation::None,
            None,
        ),
        (
            "client",
            live_setup("Delegate tool calls."),
            Delegation::Client,
            Some("client"),
        ),
        (
            "decisions",
            decisions_setup.clone(),
            decisions_delegation.clone(),
            Some("decisions"),
        ),
        (
            "responses",
            responses_setup.clone(),
            responses_delegation.clone(),
            Some("responses"),
        ),
    ] {
        let machine = GptLive::new(case.clone()).with_delegation(delegation.clone());
        let ws_startup = machine.startup().unwrap_or_else(|e| panic!("{label}: {e}"));
        let ws_session =
            Bench::open(GptLive::new(case.clone()).with_delegation(delegation.clone()))
                .sent()
                .first()
                .and_then(|f| f.get("session"))
                .cloned()
                .unwrap_or_default();
        assert_eq!(ws_startup, ws_session, "{label}");
        assert_eq!(
            ws_session
                .pointer("/delegation/type")
                .and_then(Value::as_str),
            expected_type,
            "{label}"
        );

        let call_startup = machine
            .startup_for::<LiveChannel>()
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        let (_, call_session) = GptLive::new(case)
            .with_delegation(delegation)
            .into_call(AudioFormat::PCM_8K)
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        assert_eq!(call_startup, call_session, "{label}");
    }

    let decisions_wire = GptLive::new(decisions_setup)
        .with_delegation(decisions_delegation)
        .startup()
        .expect("decisions");
    assert_eq!(
        decisions_wire.get("delegation"),
        Some(&json!({
            "type": "decisions", "decisions": {"model": "gpt-6-luna",
            "questions": [{"type": "choice", "name": "helper", "instructions": "Route the request.", "choices": [{"value": "LIGHT"}, {"value": "HEAVY"}]}]},
        }))
    );

    let responses_wire = GptLive::new(responses_setup)
        .with_delegation(responses_delegation)
        .startup()
        .expect("responses");
    assert_eq!(
        responses_wire
            .get("delegation")
            .and_then(Value::as_object)
            .map(|d| d.len()),
        Some(2)
    );
    for (ptr, expected) in [
        ("/delegation/responses/metadata/purpose", json!("lookup")),
        ("/delegation/responses/model", json!("gpt-6.2-sol")),
        (
            "/delegation/responses/instructions",
            json!("Handle complex questions."),
        ),
        ("/delegation/responses/tools/0/name", json!("save_answer")),
        ("/delegation/responses/tool_choice", json!("auto")),
        ("/delegation/responses/parallel_tool_calls", json!(false)),
        ("/delegation/responses/max_output_tokens", json!(512)),
        ("/delegation/responses/service_tier", json!("priority")),
        (
            "/delegation/responses/reasoning",
            json!({"effort": "low", "summary": "auto"}),
        ),
        ("/delegation/responses/text", json!({"verbosity": "low"})),
    ] {
        assert_eq!(responses_wire.pointer(ptr), Some(&expected), "{ptr}");
    }

    let mut conflicting_none = live_setup("Answer directly.");
    conflicting_none.tools = vec![save_tool];
    assert_setup_err(
        GptLive::new(conflicting_none)
            .with_delegation(Delegation::None)
            .validate_setup(),
        "tools",
        None,
    );
}

/// The voice cassettes exercise client delegation, not a Responses backend.
#[test]
fn responses_patch_is_sparse_and_protects_typed_fields() {
    let mut bench = ready_with(
        GptLive::new(setup(false))
            .with_delegation(Delegation::responses(ResponsesBackend::new("gpt-5"))),
    );
    let patch = SessionPatch {
        instructions: Patch::Clear,
        parallel_tool_calls: Patch::Set(false),
        extra: Some(
            json!({"delegation":{"type":"responses", "responses":{"model":"gpt-5.4-mini"}}}),
        ),
        ..SessionPatch::default()
    };
    let id = bench.native(GptLiveControl::Update(patch.clone()));
    assert_eq!(
        bench.sent().last(),
        Some(&json!({
            "type":"session.update", "event_id":format!("c-{id}"),
            "session":{"delegation":{"type":"responses", "responses":{
                "instructions":null,"parallel_tool_calls":false,"model":"gpt-5.4-mini"
            }}}
        }))
    );
    let sent = bench.sent().len();
    for extra in [
        json!({"delegation":{"responses":null}}),
        json!({"delegation":{"responses":{"instructions":"override"}}}),
        json!({"delegation":{"type":"client"}}),
        json!({"instructions":"immutable"}),
    ] {
        let command = bench.native(GptLiveControl::Update(SessionPatch {
            extra: Some(extra),
            ..patch.clone()
        }));
        assert!(
            matches!(bench.told().as_slice(), [LiveEvent::Refused {command:id,..}] if *id==command)
        );
    }
    for unsupported in [
        SessionPatch {
            session_instructions: Some("immutable".into()),
            ..patch.clone()
        },
        SessionPatch {
            voice: Some(VoiceId::named("cedar")),
            ..patch.clone()
        },
        SessionPatch {
            tools: Patch::Clear,
            ..patch.clone()
        },
        SessionPatch {
            tool_choice: Patch::Clear,
            ..patch
        },
    ] {
        let command = bench.native(GptLiveControl::Update(unsupported));
        assert!(
            matches!(bench.told().as_slice(), [LiveEvent::Refused {command:id,error:LiveError::Unsupported(_)}] if *id==command)
        );
    }
    assert_eq!(bench.sent().len(), sent);
    bench.read([
        json!({"type":"session.updated", "client_event_id":format!("c-{id}")}),
        json!({"type":"error","error":{"code":"responses_validation_failed","client_event_id":format!("c-{id}")}}),
    ]);
    assert!(
        matches!(bench.told().as_slice(), [LiveEvent::Accepted {command,..},LiveEvent::Native(GptLiveEvent::Described {..}),LiveEvent::Error(LiveError::Provider {class: ErrorClass::Survivable,..})] if *command==id)
    );
}

/// The live endpoint answers a backend run it cannot start with `invalid_request_error` and keeps
/// the session: the voice still takes text and answers.
#[test]
fn an_invalid_request_refuses_one_command_and_the_session_goes_on() {
    let mut bench = ready_with(
        GptLive::new(setup(false))
            .with_delegation(Delegation::responses(ResponsesBackend::new("gpt-5"))),
    );
    let run = bench.native(GptLiveControl::RunBackend);
    bench.read([json!({"type":"error","error":{
        "type":"invalid_request_error","code":"invalid_request_error",
        "message":"Responses websocket connection error: Open a new WebSocket connection and retry.",
        "param":null,"client_event_id":format!("c-{run}")
    }})]);
    let told = bench.told();
    assert!(
        matches!(told.as_slice(), [LiveEvent::Refused {
            command, error: LiveError::Provider { class: ErrorClass::Survivable, .. }
        }] if *command == run),
        "{told:?}"
    );
    let sent = bench.sent().len();
    let context = bench.native(GptLiveControl::Context {
        channel: ContextChannel::Commentary,
        text: "Say hello".into(),
        about: None,
    });
    assert_eq!(bench.sent().len(), sent + 1, "the voice still takes text");
    bench.read([json!({"type":"session.commentary.appended",
        "client_event_id":format!("c-{context}"),"start_ms":1,"end_ms":2})]);
    let told = bench.told();
    assert!(
        matches!(told.as_slice(), [LiveEvent::Accepted { command, .. }] if *command == context),
        "{told:?}"
    );
}

/// The endpoint may complain of a session it then starts, as it does of a backend
/// model that does not exist: the voice works all the same.
#[test]
fn an_error_before_the_start_leaves_a_session_that_starts() {
    let mut bench = Bench::open(GptLive::new(setup(false)));
    let _ = bench.told();
    bench.read([
        json!({"type":"error","error":{"code":"responses_validation_failed",
            "message":"The model does not exist","param":"session.delegation.responses"}}),
        json!({"type":"session.started","session":{"id":"s","model":"gpt-live-1"}}),
    ]);
    let told = bench.told();
    assert!(
        matches!(
            told.as_slice(),
            [
                LiveEvent::Error(LiveError::Provider {
                    class: ErrorClass::Survivable,
                    ..
                }),
                LiveEvent::Ready { .. },
                ..
            ]
        ),
        "{told:?}"
    );
}

/// A refused command is told to its caller and ends nothing, whatever the code
/// and the policy. The same error without a command is the policy's to judge.
#[test]
fn no_code_makes_a_refused_command_end_the_session() {
    for code in [json!("invalid_value"), json!("unheard_of"), json!(null)] {
        for policy in [GptLive::default_error_policy(), ErrorPolicy::strict()] {
            let error = |id: Option<String>| {
                json!({"type":"error","client_event_id":id,
                    "error":{"code":code,"message":"no","param":"item_id"}})
            };
            let mut bench = ready_with(GptLive::new(setup(false)).with_error_policy(policy));
            let command = bench.native(GptLiveControl::Mute(true));
            bench.read([error(Some(format!("c-{command}")))]);
            let told = bench.told();
            assert!(
                matches!(told.as_slice(), [LiveEvent::Refused {
                    command: refused,
                    error: LiveError::Provider { class: ErrorClass::Survivable, .. },
                }] if *refused == command),
                "{code}: {told:?}"
            );
            bench.read([error(None)]);
            let told = bench.told();
            assert!(
                matches!(
                    told.as_slice(),
                    [LiveEvent::Error(LiveError::Provider {
                        class: ErrorClass::EndsSession,
                        ..
                    })]
                ),
                "{code}: {told:?}"
            );
        }
    }
}

/// Local refusals must not send a partial update or register a receipt.
#[test]
fn updates_cannot_switch_known_delegation_modes() {
    let decisions = Delegation::Decisions {
        model: "gpt-6-luna".into(),
        questions: vec![crate::decision::Question::predicate(
            Some("q".into()),
            "ready?",
        )],
    };
    let backend = SessionPatch {
        instructions: Patch::Set("backend".into()),
        ..SessionPatch::default()
    };
    let raw = |settings| SessionPatch {
        extra: Some(json!({"delegation":settings})),
        ..SessionPatch::default()
    };
    for (mode, patch) in [
        (Delegation::Client, backend.clone()),
        (decisions.clone(), backend),
        (decisions, raw(json!({"responses":{"model":"gpt-5"}}))),
        (
            Delegation::responses(ResponsesBackend::new("gpt-5")),
            raw(json!({"type":"client"})),
        ),
        (
            Delegation::Auto,
            raw(json!({"type":"client", "decisions":{}})),
        ),
    ] {
        let mut bench = ready_with(GptLive::new(setup(false)).with_delegation(mode.clone()));
        let before = bench.sent().len();
        let id = bench.native(GptLiveControl::Update(patch));
        assert!(
            matches!(bench.told().as_slice(),[LiveEvent::Refused {command,..}] if *command==id),
            "{mode:?}"
        );
        assert_eq!(bench.sent().len(), before);
        assert!(bench.session.machine().receipts.pending().next().is_none());
    }
}

/// A sideband or automatically configured machine need not know the server mode.
#[test]
fn immutable_update_refuses_one_command_but_the_session_survives() {
    let mut bench = Bench::open(GptLive::sideband(GptLive::default_options()));
    let _ = bench.told();
    let id = bench.native(GptLiveControl::Update(SessionPatch {
        instructions: Patch::Clear,
        ..SessionPatch::default()
    }));
    bench.read([json!({"type":"error", "error":{
        "code":"immutable_field_update", "client_event_id":format!("sb-{id}")
    }})]);
    assert!(matches!(bench.told().as_slice(), [LiveEvent::Refused {
        command, error:LiveError::Provider {class:ErrorClass::Survivable,..}
    }] if *command==id));
}

/// An unsolicited frame cannot settle the item. Session shutdown retires it.
#[test]
fn unsolicited_item_creation_is_visible_only_as_raw() {
    let mut bench = ready_with(GptLive::new(setup(false)).with_raw_events(true));
    let id = bench.control(LiveControl::Text("hi".into()));
    bench.read([json!({"type":"response.item.created","client_event_id":format!("c-{id}")})]);
    assert!(matches!(bench.told().as_slice(), [LiveEvent::Raw(_)]));
    let pending = |bench: &Bench<GptLive>| bench.session.machine().item_errors.pending().count();
    assert_eq!(pending(&bench), 1);
    bench.read([json!({"type":"error","error":{"code":"fatal"}})]);
    assert_eq!(pending(&bench), 0);
}

/// Simulate conflicting and missing correlation keys without a provider call.
#[test]
fn item_refusals_need_the_echo_not_a_server_id() {
    let mut bench = ready();
    let id = bench.control(LiveControl::Text("hello".into()));
    let wire = format!("c-{id}");
    assert_eq!(
        bench.sent().last().and_then(|v| v.get("event_id")),
        Some(&json!(wire))
    );
    raw_frame(
        &mut bench,
        format!(
            r#"{{"type":"error","error":{{"code":"content_filter","client_event_id":"sb-1","client_event_id":"{wire}"}}}}"#
        ),
    );
    assert!(matches!(bench.told().as_slice(), [LiveEvent::Error(_)]));
    for (outer, inner) in [(json!(wire), json!(3)), (json!(false), json!(wire))] {
        bench.read([json!({"type":"error","client_event_id":outer,"error":{"client_event_id":inner, "code":"content_filter"}})]);
        assert!(matches!(bench.told().as_slice(), [LiveEvent::Error(_)]));
    }
    bench.read([
        json!({"type":"error","event_id":wire,"error":{"code":"content_filter","event_id":wire}}),
        json!({"type":"error","client_event_id":wire,"error":{"code":"content_filter","client_event_id":"sb-1"}}),
        json!({"type":"error","event_id":"server","error":{"code":"content_filter","client_event_id":wire}}),
    ]);
    assert!(
        matches!(bench.told().as_slice(), [LiveEvent::Error(_),LiveEvent::Error(_),LiveEvent::Refused {command,..}] if *command==id)
    );
}

/// Inject a delayed history acknowledgment and an uncorrelated refusal
/// between controls. The order is not controllable on a provider session.
#[test]
fn seeded_history_at_start_and_backend_items() {
    use crate::live::HistoryItem;
    let mut seeded = live_setup("Be helpful.");
    seeded.history = vec![
        HistoryItem::Person("My name is Sam Rivera.".into()),
        HistoryItem::Assistant("Thank you, Sam. What is your address?".into()),
        HistoryItem::Person("12 Harbor Road.".into()),
        HistoryItem::Backend(
            json!({"type": "function_call_output", "call_id": "call_prev", "output": "{\"saved\":true}"}),
        ),
    ];
    let make = || {
        GptLive::new(seeded.clone())
            .with_delegation(Delegation::responses(ResponsesBackend::new("gpt-6.2-sol")))
    };
    let mut legacy = ready_with(make().with_legacy_wire());
    legacy.control(LiveControl::Text("hi".into()));
    let frames = legacy.sent();
    let [start, history, item] = frames.as_slice() else {
        panic!("expected startup, history and text")
    };
    assert_eq!(
        start.pointer("/session/delegation"),
        Some(&json!({"type":"responses", "model":"gpt-6.2-sol"}))
    );
    assert_eq!(text(history, "/item/call_id"), "call_prev");
    assert!(history.get("client_event_id").is_none());
    assert!(item.get("client_event_id").is_some() && item.get("event_id").is_none());
    let machine = make();
    assert!(machine.capabilities().text_input);
    assert!(machine.startup().expect("startup").get("input").is_none());

    let mut bench = Bench::open(machine);
    assert_eq!(
        bench
            .sent()
            .first()
            .and_then(|s| s.pointer("/session/input")),
        Some(&json!([
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "My name is Sam Rivera."}]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Thank you, Sam. What is your address?"}]},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "12 Harbor Road."}]},
        ]))
    );
    assert!(bench.told().is_empty());
    bench.read([json!({"type": "session.started", "session": {"id": "live_seeded", "model": "gpt-live-1.1"}})]);
    let sent_after = bench.sent();
    assert_eq!(sent_after.len(), 2);
    assert_eq!(
        sent_after.get(1),
        Some(&json!({
            "type": "response.item.create",
            "item": {"type": "function_call_output", "call_id": "call_prev", "output": "{\"saved\":true}"}
        }))
    );
    let _ = bench.told();
    let text = bench.control(LiveControl::Text("hi".into()));
    bench.read([json!({"type":"response.item.created", "event_id":"history"})]);
    let raw = json!({"type":"message", "metadata":{"ref":1}});
    let other = bench.native(GptLiveControl::BackendItem(raw.clone()));
    let frames = bench.sent();
    assert_eq!(
        frames.get(2),
        Some(
            &json!({"type":"response.item.create", "event_id":format!("c-{text}"), "item":{
                "type":"message", "role":"user", "content":[{"type":"input_text", "text":"hi"}]
            }})
        )
    );
    assert_eq!(
        frames.get(3),
        Some(&json!({"type":"response.item.create","event_id":format!("c-{other}"),"item":raw}))
    );
    bench.read([
        json!({"type":"error","error":{"code":"content_filter"}}),
        json!({"type":"response.item.created"}),
        json!({"type":"response.item.created","client_event_id":format!("c-{text}")}),
    ]);
    assert!(matches!(
        bench.told().as_slice(),
        [LiveEvent::Error(LiveError::Provider {
            class: ErrorClass::Survivable,
            ..
        })]
    ));
    assert!(bench.session.machine().receipts.pending().next().is_none());
}

/// Exercise the local error window beyond its bound, including a late error.
#[test]
fn item_errors_roll_without_blocking_or_timing_out() {
    let wait = Duration::from_secs(1);
    let mut bench = ready_with(GptLive::new(setup(false)).with_receipt_deadline(Some(wait)));
    assert!(bench.session.machine().capabilities().text_input);
    let first = bench.control(LiveControl::Text("one".into()));
    let mut last = first;
    for _ in 0..crate::live::MAX_PENDING_RECEIPTS {
        last = bench.control(LiveControl::Text("more".into()));
    }
    bench.clock.advance(wait);
    let _ = bench.turn();
    assert!(bench.told().is_empty());
    let error = |id| json!({"type":"error", "error":{"client_event_id":format!("c-{id}"),"code":"content_filter"}});
    bench.read([error(first), error(last), error(last)]);
    assert!(
        matches!(bench.told().as_slice(), [LiveEvent::Error(_),LiveEvent::Refused{command,..},LiveEvent::Error(_)] if *command==last)
    );
}

#[test]
fn client_permissions_store_default_and_voice_identities() {
    use crate::live::VoiceId;
    use crate::providers::openai::{GPT_LIVE_1, GPT_LIVE_1_1};
    assert_eq!((GPT_LIVE_1, GPT_LIVE_1_1), ("gpt-live-1", "gpt-live-1.1"));

    for (store, expected) in [(None, false), (Some(true), true), (Some(false), false)] {
        let mut m = GptLive::new(setup(false));
        if let Some(v) = store {
            m = m.with_store(v);
        }
        assert_eq!(
            m.startup().expect("startup").get("store"),
            Some(&json!(expected))
        );
    }

    let restricted = ClientPermissions {
        send: Permissions::Only(vec!["session.input_audio.append".into()]),
        receive: Permissions::Only(vec!["session.output_transcript.delta".into()]),
    };
    assert_setup_err(
        GptLive::new(setup(false))
            .with_client_permissions(restricted.clone())
            .startup(),
        "client",
        None,
    );
    for (perms, expected) in [
        (
            restricted,
            json!({"allowed_client_events": ["session.input_audio.append"], "allowed_server_events": ["session.output_transcript.delta"]}),
        ),
        (
            ClientPermissions::default(),
            json!({"allowed_client_events": "all", "allowed_server_events": "all"}),
        ),
    ] {
        let (_, session) = GptLive::new(setup(false))
            .with_client_permissions(perms)
            .into_call(AudioFormat::PCM_8K)
            .expect("offer");
        assert_eq!(session.pointer("/client/data_channel"), Some(&expected));
    }

    let mut custom_voice = setup(false);
    custom_voice.model = GPT_LIVE_1_1.into();
    custom_voice.voice = Some(VoiceId::custom("voice_custom_42"));
    assert_eq!(
        GptLive::new(custom_voice.clone())
            .startup()
            .expect("custom")
            .pointer("/audio/output/voice"),
        Some(&json!({"id": "voice_custom_42"}))
    );
    let mut bench = Bench::open(GptLive::new(custom_voice));
    bench.read([json!({"type": "session.started", "session": {"id": "live_9"}})]);
    assert_eq!(
        bench.told(),
        [LiveEvent::Ready {
            session: Some("live_9".into()),
            model: GPT_LIVE_1_1.into(),
            input: None,
            output: None
        }]
    );
}

#[test]
fn pre_connect_validation_refuses_bad_setups_without_dialing() {
    use crate::driver::{Exchange, Opening, Transport};
    use crate::error::ProviderError;
    use crate::http_client::{NoBody, Request};
    use crate::live::{HistoryItem, LiveLane, LiveSocket, VoiceId};
    use crate::session::LinkSession;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    assert_setup_err(OutputTokens::new(15), "max_output_tokens", Some("15"));
    assert_eq!(OutputTokens::new(16).expect("min").get(), 16);

    let mut too_much_history = setup(false);
    too_much_history.history = (0..=128)
        .map(|i| HistoryItem::Person(format!("turn {i}")))
        .collect();
    let mut bad_voice = setup(false);
    bad_voice.voice = Some(VoiceId::custom("marin"));
    let mut bad_tool = setup(false);
    bad_tool.tools = vec![tool_def("bad", "bad schema", json!({"type": "array"}))];
    for (case, field, val) in [
        (too_much_history, "history", "129"),
        (bad_voice.clone(), "voice", "marin"),
        (bad_tool, "tools", "bad"),
    ] {
        assert_setup_err(GptLive::new(case).validate_setup(), field, Some(val));
    }
    assert_eq!(
        GptLive::new(setup(false))
            .capabilities()
            .limits
            .max_instruction_tokens,
        Some(16_384)
    );

    #[derive(Clone)]
    struct CountingTransport(Arc<AtomicUsize>);
    impl Transport<LiveSocket> for CountingTransport {
        fn send(&self, _: Request<NoBody>, _: Exchange) -> Opening<String, String, LiveLane> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Opening::failed(ProviderError::Response("should not dial".into()))
        }
    }
    let dials = Arc::new(AtomicUsize::new(0));
    let dial = OpenAIConfig::new("sk-test").live_socket().expect("dial");
    assert_setup_err(
        LinkSession::open_validated(
            GptLive::new(bad_voice),
            &CountingTransport(Arc::clone(&dials)),
            dial,
        ),
        "voice",
        None,
    );
    assert_eq!(dials.load(Ordering::SeqCst), 0);
}

#[test]
fn setup_validation_blocks_fail_open_extra_bypass_and_secret_leaks() {
    use crate::completion::Reasoning;
    use crate::decision::{ChoiceOption, Question};
    use crate::live::{HistoryItem, VoiceId};
    use crate::message::ToolChoice;

    let mut budget_backend = ResponsesBackend::new("gpt-5");
    budget_backend.reasoning = Some(Reasoning::Budget { tokens: 1024 });
    assert_setup_err(
        GptLive::new(setup(false))
            .with_delegation(Delegation::responses(budget_backend))
            .into_call(AudioFormat::PCM_8K),
        "delegation.reasoning",
        None,
    );

    for (field, payload) in [
        ("store", json!({"store": true})),
        ("input", json!({"input": [{"role": "user"}]})),
        (
            "client",
            json!({"client": {"data_channel": {"allowed_client_events": "all"}}}),
        ),
        ("model", json!({"model": "other"})),
    ] {
        let mut s = setup(false);
        s.extra = Some(payload);
        assert_setup_err(
            GptLive::new(s)
                .with_store(false)
                .into_call(AudioFormat::PCM_8K),
            "extra",
            Some(field),
        );
    }

    let mut bad_backend_extra = ResponsesBackend::new("gpt-5");
    bad_backend_extra.extra = Some(json!({"max_output_tokens": 1}));
    let mut missing_choice = ResponsesBackend::new("gpt-5");
    missing_choice.tool_choice = Some(ToolChoice::Specific {
        function_names: vec!["ghost".try_into().unwrap_or_else(|e| panic!("{e}"))],
    });
    let dup_delegation = Delegation::Decisions {
        model: "gpt-6-luna".into(),
        questions: vec![
            Question::choice(
                Some("route".into()),
                "First",
                vec![ChoiceOption::new("A"), ChoiceOption::new("B")],
            ),
            Question::choice(
                Some("route".into()),
                "Second",
                vec![ChoiceOption::new("C"), ChoiceOption::new("D")],
            ),
        ],
    };
    for (delegation, field) in [
        (Delegation::responses(bad_backend_extra), "delegation.extra"),
        (dup_delegation, "delegation.questions"),
        (
            Delegation::responses(missing_choice),
            "delegation.tool_choice",
        ),
    ] {
        assert_setup_err(
            GptLive::new(setup(false))
                .with_delegation(delegation)
                .validate_setup(),
            field,
            None,
        );
    }

    let mut untyped_tool = setup(false);
    untyped_tool.tools = vec![tool_def("enum_only", "missing type", json!({"enum": [1]}))];
    assert_setup_err(GptLive::new(untyped_tool).validate_setup(), "tools", None);

    for hist in [
        vec![HistoryItem::Backend(Value::Null)],
        (0..=128)
            .map(|i| {
                HistoryItem::Backend(
                    json!({"type": "function_call_output", "call_id": format!("c{i}")}),
                )
            })
            .collect(),
    ] {
        let mut s = setup(false);
        s.history = hist;
        assert_setup_err(
            GptLive::new(s)
                .with_delegation(Delegation::responses(ResponsesBackend::new("gpt-5")))
                .validate_setup(),
            "history",
            None,
        );
    }
    assert_setup_err(
        wire::startup_session::<LiveSocket>(
            &setup(false),
            &wire::GptConfig::default(),
            AudioFormat::PCM_8K,
        ),
        "audio.format",
        None,
    );

    let secret = "sk-proj-1234567890abcdefghijklmnopqrstuvwxyz123456";
    let mut leaked_voice = setup(false);
    leaked_voice.voice = Some(VoiceId::custom(secret));
    let rendered = GptLive::new(leaked_voice)
        .validate_setup()
        .expect_err("voice error")
        .to_string();
    assert!(
        !rendered.contains(secret),
        "SetupError must scrub secrets: {rendered}"
    );
}

#[test]
fn live_controls_monster_barring_regressions() {
    use crate::message::ToolChoice;

    for (msg, expected) in [
        ("got 620 tokens, limit is 500", Some(500)),
        ("Content has 620 tokens; maximum is 500 tokens", Some(500)),
        ("Input exceeds maximum of 500 tokens", Some(500)),
        ("got 620 tokens", None),
        ("limit is 500 or maximum is 400", None),
    ] {
        assert_eq!(wire::parse_size_limit(msg), expected, "{msg}");
    }

    let mut bench = ready();
    bench.read([
        json!({"type": "session.delegation.created", "delegation": {"id": "d_bad", "target": "decisions"}}),
        json!({"type": "decision.event", "delegation_id": "d_bad", "event": {"type": "decision.created", "answers": []}}),
        json!({"type": "decision.event", "delegation_id": "d_bad", "event": {"type": "decision.completed", "answers": {}}}),
        json!({"type": "decision.failed", "delegation_id": "d_top", "error": {"code": "decision_failed", "message": "failed"}}),
        json!({"type": "session.output_transcript.delta", "delta": "still open"}),
    ]);
    let told = bench.told();
    assert!(
        !told
            .iter()
            .any(|ev| matches!(ev, LiveEvent::Native(GptLiveEvent::Decided { .. })))
    );
    assert!(told.iter().any(|ev| matches!(ev, LiveEvent::Native(GptLiveEvent::DecisionFailed { delegation: Some(d), error: LiveError::Provider { code: Some(c), .. } }) if d == "d_bad" && c == "decode_error")));
    assert!(told.iter().any(|ev| matches!(ev, LiveEvent::Native(GptLiveEvent::DecisionFailed { delegation: Some(d), .. }) if d == "d_top")));
    assert!(
        told.iter()
            .any(|ev| matches!(ev, LiveEvent::Said { text, .. } if text == "still open"))
    );

    let mut bench = ready();
    bench.read([
        json!({"type": "session.delegation.created", "delegation": {"id": "dec_1", "target": "decisions"}}),
        json!({"type": "session.delegation.created", "delegation": {"id": "cli_1", "target": "client"}}),
        json!({"type": "error", "error": {"code": "decision_failed", "message": "dec_1 and cli_1 collided"}}),
    ]);
    assert!(bench.told().iter().any(|ev| matches!(
        ev,
        LiveEvent::Native(GptLiveEvent::DecisionFailed {
            delegation: None,
            ..
        })
    )));
    bench.read([json!({"type": "session.closed", "reason": "done", "session": {"id": "s_end", "status": "closed"}})]);
    let close_events = bench.told();
    let d_idx = close_events.iter().position(|ev| matches!(ev, LiveEvent::Native(GptLiveEvent::DecisionFailed { delegation: Some(d), .. }) if d == "dec_1")).expect("dec_1");
    let c_idx = close_events.iter().position(|ev| matches!(ev, LiveEvent::ToolCallEnded { call, end: CallEnd::Closed { why: CallClosed::Session(_), .. }, .. } if call == "cli_1")).expect("cli_1");
    let desc_idx = close_events.iter().position(|ev| matches!(ev, LiveEvent::Native(GptLiveEvent::Described { command: None, snapshot: Some(s) }) if s.id.as_deref() == Some("s_end"))).expect("Described");
    let end_idx = close_events
        .iter()
        .position(|ev| matches!(ev, LiveEvent::Ended(r) if r == "done"))
        .expect("Ended");
    assert!(d_idx < desc_idx && c_idx < desc_idx && desc_idx < end_idx);

    let mut bench = ready();
    bench.read((0..=MAX_PENDING_DECISIONS).map(|i| json!({"type": "session.delegation.created", "delegation": {"id": format!("d_{i}"), "target": "decisions"}})));
    assert!(bench.told().iter().any(|ev| matches!(ev, LiveEvent::Native(GptLiveEvent::DecisionFailed { delegation: Some(id), error: LiveError::TooManyPendingCommands { limit } }) if id == "d_0" && *limit == MAX_PENDING_DECISIONS)));

    let mut bench = ready_with(GptLive::new(setup(true)).with_legacy_wire());
    let text_cmd = bench.control(LiveControl::Text("hello".into()));
    let upd_cmd = bench.native(GptLiveControl::Update(SessionPatch::default()));
    bench.read([
        json!({"type": "error", "client_event_id": format!("c-{}", text_cmd.get()), "error": {"code": "invalid_value", "message": "exceeds maximum of 500 tokens"}}),
        json!({"type": "error", "client_event_id": format!("c-{}", upd_cmd.get()), "error": {"code": "invalid_value", "message": "max_output_tokens below limit of 16"}}),
    ]);
    let told = bench.told();
    assert!(!told.iter().any(|ev| matches!(
        ev,
        LiveEvent::Refused {
            error: LiveError::TooLong { .. },
            ..
        }
    )));
    for cmd in [text_cmd, upd_cmd] {
        assert!(told.iter().any(|ev| matches!(ev, LiveEvent::Refused { command, error: LiveError::Provider { .. } } if *command == cmd)));
    }

    let mut bench = ready_with(
        GptLive::new(setup(false))
            .with_legacy_wire()
            .with_raw_events(true),
    );
    for i in 0..260_u32 {
        bench.native(GptLiveControl::RemoveDecisionItem(format!("item_{i}")));
    }
    let text_cmd = bench.control(LiveControl::Text("not a removal".into()));
    bench.read([
        json!({"type": "decision.item.deleted", "client_event_id": format!("c-{}", text_cmd.get())}),
        json!({"type": "decision.item.created", "item_id": "server_side_item"}),
    ]);
    let told = bench.told();
    assert!(!told.iter().any(|ev| matches!(
        ev,
        LiveEvent::Native(GptLiveEvent::DecisionItemRemoved { .. })
    )));
    assert_eq!(
        told.iter()
            .filter(|ev| matches!(ev, LiveEvent::Raw(_)))
            .count(),
        2
    );

    let encoded = wire::encode_session_patch(
        &GptConfig::default(),
        &SessionPatch {
            reasoning: Patch::Clear,
            reasoning_summary: Patch::Keep,
            verbosity: Patch::Clear,
            ..SessionPatch::default()
        },
    )
    .expect("valid patch");
    assert_eq!(
        encoded.pointer("/delegation/responses/reasoning"),
        Some(&json!({"effort": null}))
    );
    assert_eq!(
        encoded.pointer("/delegation/responses/text"),
        Some(&json!({"verbosity": null}))
    );
    for bad_extra in [
        json!({"delegation": null}),
        json!({"delegation": {"tools": []}}),
    ] {
        assert!(matches!(
            wire::encode_session_patch(
                &GptConfig::default(),
                &SessionPatch {
                    extra: Some(bad_extra),
                    ..SessionPatch::default()
                }
            ),
            Err(LiveError::Invalid(_))
        ));
    }
    let specific = |tools| SessionPatch {
        tools,
        tool_choice: Patch::Set(ToolChoice::Specific {
            function_names: vec!["missing".try_into().unwrap_or_else(|e| panic!("{e}"))],
        }),
        ..SessionPatch::default()
    };
    for (tools, value) in [
        (Patch::Set(Vec::new()), "missing"),
        (Patch::Clear, "specific"),
    ] {
        assert!(
            matches!(wire::encode_session_patch(&GptConfig::default(), &specific(tools)), Err(LiveError::Invalid(err)) if err.field == "session_update.tool_choice" && err.value == value)
        );
    }
    assert_eq!(
        wire::encode_session_patch(&GptConfig::default(), &specific(Patch::Keep))
            .ok()
            .and_then(|v| v.pointer("/delegation/responses/tool_choice").cloned()),
        Some(json!({"type": "function", "name": "missing"}))
    );

    let mut bench = ready();
    let bad_cmds = [
        bench.native(GptLiveControl::Context {
            channel: ContextChannel::Commentary,
            text: "hi".into(),
            about: Some("   ".into()),
        }),
        bench.native(GptLiveControl::AddDecisionItem(DecisionItem {
            role: MessageRole::User,
            content: vec![DecisionPart::Image {
                url: " ".into(),
                detail: None,
            }],
        })),
        bench.native(GptLiveControl::AddDecisionItem(DecisionItem {
            role: MessageRole::Assistant,
            content: vec![DecisionPart::Image {
                url: "https://example.com/a.png".into(),
                detail: None,
            }],
        })),
    ];
    let told = bench.told();
    for expected in bad_cmds {
        assert!(told.iter().any(|ev| matches!(ev, LiveEvent::Refused { command, error: LiveError::Invalid(_) } if *command == expected)));
    }

    let mut bench = ready();
    bench.read([
        json!({"type": "session.usage.updated", "usage": {"input_tokens": 10}, "context_window": {"usage_ratio": -0.1}}),
        json!({"type": "session.usage.updated", "usage": {"input_tokens": 20}, "context_window": {"usage_ratio": 1.1}}),
        json!({"type": "session.usage.updated", "usage": null, "context_window": {"usage_ratio": 0.5}}),
    ]);
    let told = bench.told();
    assert_eq!(told.len(), 3);
    assert!(
        matches!(told.first(), Some(LiveEvent::Usage { usage, context: None }) if usage.input_tokens == Some(10))
    );
    assert!(
        matches!(told.get(1), Some(LiveEvent::Usage { usage, context: None }) if usage.input_tokens == Some(20))
    );
    assert!(
        matches!(told.get(2), Some(LiveEvent::Usage { usage, context: Some(ctx) }) if usage.input_tokens.is_none() && (ctx.ratio - 0.5).abs() < 1e-9)
    );

    let mut bench = ready();
    let before = bench.sent().len();
    bench.control(LiveControl::Close);
    bench.control(LiveControl::Close);
    let closes = bench
        .sent()
        .get(before..)
        .unwrap_or_default()
        .iter()
        .filter(|v| v.get("type").and_then(Value::as_str) == Some("session.close"))
        .count();
    assert_eq!(closes, 1);

    let mut bench = ready_with(GptLive::new(setup(false)).with_close_wait(Duration::ZERO));
    assert!(matches!(
        bench.session.control(Duration::ZERO, LiveControl::Close),
        Ok(ControlFlow::Continue(_))
    ));
    assert!(format!("{:?}", bench.turn()).contains("CloseTimedOut(0ns)"));
}

#[test]
fn pending_backend_delegations_eviction_emits_decision_failed() {
    let mut bench = ready();
    let frames: Vec<Value> = (0..=MAX_PENDING_DECISIONS)
        .map(|i| {
            json!({
                "type": "session.delegation.created",
                "delegation": {
                    "id": format!("resp_dlg_{i}"),
                    "target": "responses",
                }
            })
        })
        .collect();
    bench.read(frames);
    let told = bench.told();
    assert!(
        told.iter().any(|ev| matches!(
            ev,
            LiveEvent::Native(GptLiveEvent::DecisionFailed {
                delegation: Some(id),
                error: LiveError::TooManyPendingCommands { limit },
            }) if id == "resp_dlg_0" && *limit == MAX_PENDING_DECISIONS
        )),
        "evicting oldest pending backend delegation must emit DecisionFailed: {told:?}"
    );
}

#[test]
fn into_call_preserves_command_prefix_and_counter_and_inbound_audio_is_filtered() {
    // 1. Custom prefix + pre-allocated command ID survives `into_call`.
    let base = GptLive::new(setup(false)).with_command_prefix("primary");
    let first = base.next_command_id();
    assert_eq!(base.command_id_prefix(), "primary");
    let (machine, _session) = base
        .into_call(AudioFormat::PCM_8K)
        .expect("valid call setup");
    assert_eq!(machine.command_id_prefix(), "primary");
    let mut bench = Bench::open(machine);
    bench.read([json!({
        "type": "session.started",
        "session": {"id": "s_call", "model": "gpt-live-1"}
    })]);
    let second = bench.native(GptLiveControl::Describe);
    assert_ne!(second, first, "into_call must not reissue an allocated id");
    let sent = bench.sent();
    assert_eq!(
        sent.last().and_then(|v| v.pointer("/event_id")),
        Some(&json!("primary-2")),
        "expected preserved prefix and counter after into_call: {sent:?}"
    );

    // 2. Inbound `response.item.created` audio envelopes and nested
    // `response.event` audio frames are withheld by `is_audio_wire_frame`.
    let item_created_audio = json!({
        "type": "response.item.created",
        "item": {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_audio", "audio": "AAAA"}]
        }
    });
    let nested_audio_delta = json!({
        "type": "response.event",
        "event": {"type": "response.output_audio.delta", "delta": "AAAA"}
    });
    let nested_text_delta = json!({
        "type": "response.event",
        "event": {"type": "response.output_text.delta", "delta": "hello"}
    });
    assert!(GptLive::<LiveSocket>::is_audio_wire_frame(
        item_created_audio.as_object().expect("obj")
    ));
    assert!(GptLive::<LiveSocket>::is_audio_wire_frame(
        nested_audio_delta.as_object().expect("obj")
    ));
    assert!(!GptLive::<LiveSocket>::is_audio_wire_frame(
        nested_text_delta.as_object().expect("obj")
    ));
}

#[test]
fn only_equivalent_append_receipts_can_consume_a_command() {
    use ContextChannel::{Commentary, Instructions, Thinking};
    use LiveControl::{Native, Text};

    let item = "response.item.created";
    let thought = "session.thinking.appended";
    let comment = "session.commentary.appended";
    let instruction = "session.instructions.appended";
    let context = |channel| {
        Native(GptLiveControl::Context {
            channel,
            text: "hi".into(),
            about: None,
        })
    };
    let mut bench = ready_with(GptLive::new(setup(true)).with_legacy_wire());
    for (control, right) in [
        (Text("hi".into()), item),
        (Text("hi".into()), thought),
        (
            Native(GptLiveControl::BackendItem(json!({"type":"message"}))),
            item,
        ),
        (
            Native(GptLiveControl::BackendItem(json!({
                "type": "provider.annotation",
                "id": "a1",
                "metadata": {"labels": ["new", "reviewed"], "score": null}
            }))),
            item,
        ),
        (context(Thinking), thought),
        (context(Instructions), instruction),
        (context(Commentary), comment),
    ] {
        let id = bench.control(control.clone());
        if matches!(control, Text(_)) {
            assert_eq!(
                bench.sent().last(),
                Some(&json!({
                    "type": "response.item.create", "client_event_id": format!("c-{id}"),
                    "item": {"type":"message", "role":"user",
                             "content":[{"type":"input_text", "text":"hi"}]}
                }))
            );
        } else if let Native(GptLiveControl::BackendItem(raw)) = &control {
            assert_eq!(
                bench.sent().last().and_then(|frame| frame.get("item")),
                Some(raw)
            );
        }
        let ack = |kind: &str| json!({"type":kind,"client_event_id":format!("c-{id}")});
        for kind in [item, thought, comment, instruction] {
            if kind != right && !(matches!(control, Text(_)) && [item, thought].contains(&kind)) {
                bench.read([ack(kind)]);
                assert!(bench.told().is_empty(), "{control:?} accepted {kind}");
            }
        }
        bench.read([ack(right), ack(right)]);
        assert!(
            matches!(bench.told().as_slice(), [LiveEvent::Accepted { command, .. }] if *command == id)
        );
    }
}

/// This needs a compatible route with tagged receipts and a controlled clock.
#[test]
fn late_item_ack_cannot_settle_a_later_command() {
    let wait = Duration::from_secs(1);
    let mut bench = ready_with(
        GptLive::new(setup(false))
            .with_legacy_wire()
            .with_receipt_deadline(Some(wait)),
    );
    assert!(bench.session.machine().capabilities().text_input);
    let first = bench.control(LiveControl::Text("one".into()));
    bench.clock.advance(wait);
    let _ = bench.turn();
    assert_eq!(
        bench.told(),
        [LiveEvent::Refused {
            command: first,
            error: LiveError::ReceiptTimedOut
        }]
    );
    let second = bench.control(LiveControl::Text("two".into()));
    let ack = |id| json!({"type":"response.item.created", "client_event_id":format!("c-{id}")});
    bench.read([json!({"type":"response.item.created"}), ack(first)]);
    assert!(bench.told().is_empty());
    bench.read([ack(second)]);
    assert!(
        matches!(bench.told().as_slice(), [LiveEvent::Accepted{command,..}] if *command == second)
    );
}

#[test]
fn receipt_capacity_rolls_only_untimed_commands_and_expires_ties_in_order() {
    use crate::live::MAX_PENDING_RECEIPTS;

    let wait = Duration::from_secs(1);
    for deadline in [None, Some(wait)] {
        let mut bench = Bench::open(GptLive::new(setup(true)).with_receipt_deadline(deadline));
        bench.read([json!({"type":"session.started"})]);
        let _ = bench.told();
        let mut ids: Vec<_> = (0..MAX_PENDING_RECEIPTS)
            .map(|_| bench.native(GptLiveControl::Describe))
            .collect();
        assert!(bench.session.machine().capabilities().text_input);
        let item = bench.control(LiveControl::Text("hi".into()));
        assert!(bench.told().is_empty());
        let pending = bench.session.machine().receipts.pending();
        assert!(pending.map(|(id, _)| id).eq(ids.iter().copied()));
        let sent = bench.sent();
        assert!(
            sent.last()
                .is_some_and(|f| f.get("client_event_id").is_none())
        );
        let reuse = LiveInput::Control(item, LiveControl::Native(GptLiveControl::Describe));
        let _ = bench.session.command(Duration::ZERO, reuse);
        assert!(matches!(
            bench.told().as_slice(),
            [LiveEvent::Refused {
                error: LiveError::Invalid(_),
                ..
            }]
        ));
        ids.push(bench.native(GptLiveControl::Describe));
        if deadline.is_some() {
            assert!(matches!(bench.told().as_slice(), [LiveEvent::Refused {
                command, error: LiveError::TooManyPendingCommands { .. }
            }] if Some(command) == ids.last()));
            bench.clock.advance(wait);
            let _ = bench.turn();
            let expected: Vec<LiveEvent<GptLiveEvent>> = ids
                .into_iter()
                .take(MAX_PENDING_RECEIPTS)
                .map(|command| LiveEvent::Refused {
                    command,
                    error: LiveError::ReceiptTimedOut,
                })
                .collect();
            assert_eq!(bench.told(), expected);
        } else {
            assert!(bench.told().is_empty());
            for (index, id) in ids.into_iter().enumerate() {
                bench.read([json!({"type":"session.updated","client_event_id":format!("c-{id}")})]);
                let accepted = matches!(bench.told().first(), Some(LiveEvent::Accepted { command, .. }) if *command == id);
                assert_eq!(accepted, index != 0);
            }
        }
    }
}

fn strict_bench() -> Bench<GptLive> {
    Bench::open(GptLive::new(setup(true)).with_error_policy(ErrorPolicy::strict()))
}

fn decision_owner(id: &str) -> Value {
    json!({"type":"session.delegation.created","delegation":{"target":"decisions","id":id}})
}

fn client_call(id: &str) -> Value {
    json!({"type":"session.delegation.created","delegation":{"target":"client","id":id}})
}

fn decision_done(id: &str) -> Value {
    json!({"type":"decision.completed","delegation_id":id,"answers":[]})
}

fn raw_frame(bench: &mut Bench<GptLive>, raw: String) {
    let frame = crate::link::Recv::Frame(LiveLane::Control, raw);
    bench.link.script().inbound.push_back(frame);
    assert!(matches!(
        bench.turn(),
        std::task::Poll::Ready(Ok(ControlFlow::Continue(())))
    ));
}

#[test]
fn decision_precedence_survives_generic_response_collisions_only_on_decision_frames() {
    let mut bench = ready();
    for body in [
        r#""decision":{"answers":[],"model":"chosen"}"#,
        r#""decision":null,"event":"PRIVATE","answers":[],"model":"chosen""#,
    ] {
        raw_frame(
            &mut bench,
            format!(
                r#"{{"response":{{}},"type":"decision.completed",{body},"response":"PRIVATE"}}"#
            ),
        );
        assert!(matches!(bench.told().as_slice(), [LiveEvent::Native(
            GptLiveEvent::Decided { decision, .. }
        )] if decision.model.as_deref() == Some("chosen") && decision.extra.is_empty()));
    }
    for raw in [
        r#"{"type":"response.done","response":{},"response":{}}"#,
        r#"{"type":"decision.completed","type":"response.done","answers":[]}"#,
        r#"{"type":"decision.completed","response":{},"response":{},"answers":[]"#,
    ] {
        assert_response_failure(&mut ready(), raw);
    }
}

#[test]
fn duplicate_source_aliases_do_not_attribute_a_completion() {
    let mut bench = ready();
    for fields in [
        r#""source":"input","source":"output""#,
        r#""source_type":"input","source_type":"output""#,
        r#""source_type":"input","source_event_id":"x","source_event_id":"y""#,
    ] {
        raw_frame(
            &mut bench,
            format!(r#"{{"type":"decision.event","event":{{{fields},"answers":[]}}}}"#),
        );
        assert!(matches!(
            bench.told().as_slice(),
            [LiveEvent::Native(GptLiveEvent::Decided {
                source: None,
                ..
            })]
        ));
    }
}

#[test]
fn only_selected_failure_diagnostics_must_be_unique() {
    let mut bench = ready();
    for fields in [
        r#""error":{},"error":{"message":"PRIVATE"}"#,
        r#""code":"x","code":"PRIVATE""#,
        r#""message":"x","message":"PRIVATE","error":{"message":""}"#,
        r#""param":"x","param":"PRIVATE""#,
        r#""error":{"code":"x","code":"PRIVATE"}"#,
        r#""error":{"message":"x","message":"PRIVATE"},"message":"fallback""#,
        r#""error":{"param":"x","param":"PRIVATE"}"#,
    ] {
        raw_frame(
            &mut bench,
            format!(r#"{{"type":"decision.failed",{fields}}}"#),
        );
        assert!(matches!(bench.told().as_slice(), [LiveEvent::Native(
            GptLiveEvent::DecisionFailed { error: LiveError::Provider {
                code: Some(code), message, param: None, class: ErrorClass::Survivable,
            }, .. }
        )] if code == "decode_error" && !message.contains("PRIVATE")));
    }
    raw_frame(
        &mut bench,
        r#"{"type":"decision.failed",
        "code":"x","code":"y","message":"x","message":"y","param":"x","param":"y",
        "error":{"code":"decision_failed","message":"denied","param":"chosen"}}"#
            .to_owned(),
    );
    assert!(matches!(bench.told().as_slice(), [LiveEvent::Native(
        GptLiveEvent::DecisionFailed { error: LiveError::Provider {
            code: Some(code), message, param: Some(param), ..
        }, .. }
    )] if code == "decision_failed" && message == "denied" && param == "chosen"));
}

#[track_caller]
fn assert_decision_accepted(bench: &mut Bench<GptLive>, id: &str, event: &str) {
    bench.read([json!({
        "type":"decision.completed", "delegation_id":id, "event_id":event, "answers":[]
    })]);
    let events = bench.told();
    assert!(
        matches!(events.as_slice(), [LiveEvent::Native(
        GptLiveEvent::Decided { delegation: Some(name), .. }
    )] if name == id),
        "{id}, {event}: {events:?}"
    );
}

#[test]
fn explicit_outer_failure_ignores_both_repeated_inner_event_ids() {
    let mut bench = ready();
    bench.read([
        decision_owner("a"),
        decision_owner("b"),
        decision_owner("c"),
    ]);
    let _ = bench.told();
    raw_frame(
        &mut bench,
        r#"{"type":"decision.failed","delegation_id":"a",
        "error":{"code":"decision_failed","message":"denied"},
        "event":{"event_id":"x","event_id":"y"}}"#
            .to_owned(),
    );
    assert!(matches!(bench.told().as_slice(), [LiveEvent::Native(
        GptLiveEvent::DecisionFailed { delegation: Some(id),
            error: LiveError::Provider { code: Some(code), message, .. } }
    )] if id == "a" && code == "decision_failed" && message == "denied"));
    for (id, event) in [("b", "x"), ("c", "y")] {
        assert_decision_accepted(&mut bench, id, event);
    }
}

#[test]
fn duplicate_decision_routes_cannot_settle_or_suppress_pending_work() {
    for fields in [
        r#""delegation_id":"a","delegation_id":"b","type":"decision.completed""#,
        r#""event_id":"first","event_id":"second","delegation_id":"b""#,
        r#""type":"decision.created","type":"decision.failed","delegation_id":"b""#,
    ] {
        let mut bench = strict_bench();
        bench.read([
            json!({"type":"session.started"}),
            decision_owner("a"),
            decision_owner("b"),
        ]);
        let _ = bench.told();
        let raw = format!(
            r#"{{"type":"decision.event","event_id":"outer","event":{{{fields},"message":"PRIVATE","answers":[]}}}}"#
        );
        raw_frame(&mut bench, raw);
        assert!(matches!(bench.told().as_slice(), [
            LiveEvent::Native(GptLiveEvent::DecisionFailed {
                delegation: None,
                error: LiveError::Provider {
                    code: Some(code), class: ErrorClass::Survivable, message, ..
                },
            }),
        ] if code == "decode_error" && !message.contains("PRIVATE")));
        for (id, event) in [("a", "outer"), ("b", "second")] {
            assert_decision_accepted(&mut bench, id, event);
        }
    }
}

#[test]
fn duplicate_payloads_fail_only_the_identified_delegation() {
    for body in [
        r#""decision":{"answers":[]},"decision":{"answers":[]}"#,
        r#""event":{"type":"decision.completed","response":{},"response":{"answers":[]}}"#,
    ] {
        let mut bench = ready();
        bench.read([decision_owner("a"), decision_owner("b")]);
        let _ = bench.told();
        let raw = format!(r#"{{"type":"decision.completed","delegation_id":"a",{body}}}"#);
        raw_frame(&mut bench, raw);
        bench.read([decision_done("a"), decision_done("b")]);
        assert!(matches!(bench.told().as_slice(), [
            LiveEvent::Native(GptLiveEvent::DecisionFailed { delegation: Some(a), .. }),
            LiveEvent::Native(GptLiveEvent::Decided { delegation: Some(b), .. }),
        ] if a == "a" && b == "b"));
    }
}

#[test]
fn repeated_distribution_members_fail_once_without_ending_the_session() {
    let answers = r#""answers":[{"type":"choice","choice":"PRIVATE","distribution":{"PRIVATE":0.3,"PRIVATE":0.7}}]"#;
    for body in [
        answers.to_owned(),
        format!(r#""decision":{{{answers}}}"#),
        format!(r#""event":{{"type":"decision.completed",{answers}}}"#),
        format!(r#""event":{{"response":{{{answers}}}}}"#),
    ] {
        let mut bench = ready();
        let raw = format!(r#"{{"type":"decision.completed","delegation_id":"a",{body}}}"#);
        raw_frame(&mut bench, raw);
        bench.read([decision_done("a"), decision_done("b")]);
        assert!(matches!(bench.told().as_slice(), [
            LiveEvent::Native(GptLiveEvent::DecisionFailed {
                delegation: Some(a),
                error: LiveError::Provider {
                    code: Some(code), class: ErrorClass::Survivable, message, ..
                },
            }),
            LiveEvent::Native(GptLiveEvent::Decided { delegation: Some(b), .. }),
        ] if a == "a" && b == "b" && code == "decode_error"
            && message.contains("duplicate_key") && !message.contains("PRIVATE")));
    }
}

#[test]
fn decision_terminals_are_first_wins_without_claiming_another_delegation() {
    let failed = json!({"type":"decision.failed","delegation_id":"a"});
    for first in [decision_done("a"), failed.clone()] {
        let mut bench = ready();
        bench.read([decision_owner("a"), decision_owner("b")]);
        let _ = bench.told();
        bench.read([
            first.clone(),
            first,
            decision_owner("a"),
            decision_done("a"),
            failed.clone(),
        ]);
        assert!(matches!(
            bench.told().as_slice(),
            [LiveEvent::Native(
                GptLiveEvent::Decided { .. } | GptLiveEvent::DecisionFailed { .. }
            )]
        ));
        bench.read([
            json!({"type":"error","error":{"code":"decision_failed","param":"a","message":"b"}}),
        ]);
        assert!(matches!(bench.told().as_slice(), [LiveEvent::Error(_)]));
        bench.read([decision_done("b")]);
        assert!(matches!(bench.told().as_slice(), [LiveEvent::Native(
            GptLiveEvent::Decided { delegation: Some(id), .. }
        )] if id == "b"));
    }
}

#[test]
fn event_replay_window_is_fifo_and_never_keys_on_a_trigger() {
    let mut bench = ready();
    let done = |id: Option<usize>| {
        json!({
            "type":"decision.event", "trigger_id":"t", "source_event_type":"input",
            "event":{"type":"decision.completed","event_id":id.map(|n| n.to_string()),"answers":[]}
        })
    };
    for n in 0..MAX_PENDING_DECISIONS {
        bench.read([done(Some(n))]);
        assert!(matches!(
            bench.told().as_slice(),
            [LiveEvent::Native(GptLiveEvent::Decided { .. })]
        ));
    }
    bench.read([done(None), done(None)]);
    assert_eq!(bench.told().len(), 2);
    for (id, fresh) in [
        (0, false),
        (MAX_PENDING_DECISIONS, true),
        (1, false),
        (0, true),
    ] {
        bench.read([json!({"type":"decision.completed","event_id":id.to_string(),"answers":[]})]);
        assert_eq!(bench.told().len(), usize::from(fresh), "event {id}");
    }
}

#[test]
fn a_diagnostic_cannot_reserve_an_event_id_for_a_settled_decision() {
    let mut bench = strict_bench();
    bench.read([json!({"type":"session.started"}), decision_done("a")]);
    let _ = bench.told();
    bench.read([json!({"type":"decision.failed","event_id":"e","error":{"param":"a"}})]);
    assert!(bench.told().is_empty());
    bench.read([json!({"type":"decision.failed","event_id":"e","delegation_id":"b"})]);
    assert!(matches!(bench.told().as_slice(), [
        LiveEvent::Native(GptLiveEvent::DecisionFailed { delegation: Some(id), .. }),
        LiveEvent::Error(LiveError::Provider { class: ErrorClass::EndsSession, .. }),
    ] if id == "b"));
}

#[test]
fn a_survivable_decision_replay_can_still_refuse_a_command() {
    let mut bench = ready_with(GptLive::new(setup(true)).with_legacy_wire());
    bench.read([decision_done("a")]);
    let _ = bench.told();
    let command = bench.control(LiveControl::Text("hello".into()));
    let wire = format!("c-{command}");
    bench.read([
        json!({"type":"error","client_event_id":wire,"error":{"code":"decision_failed","param":"a"}}),
        json!({"type":"response.item.created","client_event_id":wire}),
    ]);
    assert!(matches!(bench.told().as_slice(), [LiveEvent::Refused {
        command: refused, error: LiveError::Provider { class: ErrorClass::Survivable, .. },
    }] if *refused == command));
}

#[test]
fn strict_replays_reconcile_partial_ids_without_claiming_other_work() {
    let by_event = json!({"type":"decision.completed","event_id":"e","answers":[]});
    let by_name = decision_done("a");
    let wrapped = json!({"type":"decision.event","event_id":"wrapper",
        "event":{"type":"decision.completed","event_id":"e","answers":[]}});
    for first in [by_name.clone(), by_event.clone(), wrapped] {
        let mut bench = Bench::open(
            GptLive::new(setup(true))
                .with_legacy_wire()
                .with_error_policy(ErrorPolicy::strict()),
        );
        bench.read([
            json!({"type":"session.started"}),
            decision_owner("a"),
            first,
            decision_owner("b"),
        ]);
        assert!(matches!(
            bench.told().as_slice(),
            [
                LiveEvent::Ready { .. },
                LiveEvent::Native(GptLiveEvent::Delegated { .. }),
                LiveEvent::Native(GptLiveEvent::Decided { .. }),
                LiveEvent::Native(GptLiveEvent::Delegated { .. }),
            ]
        ));
        let command = bench.control(LiveControl::Text("hello".into()));
        let wire = format!("c-{command}");
        bench.read([
            json!({"type":"decision.failed","event_id":"e","delegation_id":"a"}),
            by_name.clone(), by_event.clone(),
            json!({"type":"error","client_event_id":wire,"error":{"code":"decision_failed","param":"a"}}),
            json!({"type":"decision.failed","event_id":"e","delegation_id":"b"}),
            json!({"type":"decision.event","delegation_id":"b",
                "event":{"type":"decision.failed","delegation_id":"a"}}),
        ]);
        // The replay is told to nobody; the command it names was refused.
        assert!(matches!(bench.told().as_slice(), [LiveEvent::Refused {
            command: refused, error: LiveError::Provider { class: ErrorClass::Survivable, .. },
        }] if *refused == command));
        bench.read([
            json!({"type":"response.item.created","client_event_id":wire}),
            decision_done("b"),
            json!({"type":"session.closed","reason":"done"}),
        ]);
        assert!(matches!(bench.told().as_slice(), [
            LiveEvent::Native(GptLiveEvent::Decided { delegation: Some(id), .. }),
            LiveEvent::Ended(_),
        ] if id == "b"));
    }
}

fn strict_predicate(question: crate::decision::Question) -> Bench<GptLive> {
    let mut bench = Bench::open(
        GptLive::new(setup(false))
            .with_delegation(Delegation::Decisions {
                model: "gpt-6-luna".into(),
                questions: vec![question],
            })
            .with_error_policy(ErrorPolicy::strict()),
    );
    bench.read([json!({"type":"session.started"}), decision_owner("a")]);
    let _ = bench.told();
    bench
}

#[test]
fn raw_extras_cannot_replace_configured_decision_questions() {
    let question = crate::decision::Question::predicate(Some("q".into()), "ready?");
    let replacement = json!({"delegation": {"questions": [
        {"name": "q", "type": "predicate", "instructions": "done?"}
    ]}});
    let mut start = setup(false);
    start.extra = Some(replacement.clone());
    let machine = GptLive::new(start).with_delegation(Delegation::Decisions {
        model: "gpt-6-luna".into(),
        questions: vec![question.clone()],
    });
    assert_eq!(machine.startup().err().map(|e| e.field), Some("extra"));

    let mut bench = strict_predicate(question);
    let update = |extra| {
        GptLiveControl::Update(SessionPatch {
            extra: Some(extra),
            ..SessionPatch::default()
        })
    };
    let mut untyped = ready();
    let _ = untyped.native(update(replacement.clone()));
    assert_eq!(
        untyped.sent().last().and_then(|f| f.get("session")),
        Some(&replacement)
    );
    let sent = bench.sent().len();
    for extra in [
        replacement,
        json!({"delegation": {"questions": null}}),
        json!({"delegation":{"decisions":{"questions":[]}}}),
    ] {
        let command = bench.native(update(extra));
        assert!(matches!(bench.told().as_slice(), [LiveEvent::Refused {
            command: id, error: LiveError::Invalid(_),
        }] if *id == command));
    }
    assert_eq!(bench.sent().len(), sent);
    let extension = json!({"delegation": {"provider_option": true}});
    let _ = bench.native(update(extension.clone()));
    assert_eq!(
        bench.sent().last().and_then(|f| f.get("session")),
        Some(&extension)
    );
}

fn predicate_answer(event: &str, delegation: Option<&str>, name: &str) -> Value {
    json!({
        "type":"decision.completed","event_id":event,"delegation_id":delegation,
        "answers":[{"type":"predicate","name":name,"probability":0.5}]
    })
}

#[track_caller]
fn assert_event_only_decision(bench: &mut Bench<GptLive>, event: &str, name: &str) {
    bench.read([predicate_answer(event, None, name)]);
    assert!(matches!(
        bench.told().as_slice(),
        [LiveEvent::Native(GptLiveEvent::Decided {
            delegation: None,
            ..
        })]
    ));
}

#[test]
fn an_event_only_result_does_not_replace_a_checked_delegation_result() {
    let question = crate::decision::Question::predicate(Some("q".into()), "ready?");
    let mut bench = strict_predicate(question);
    assert_event_only_decision(&mut bench, "e", "other");
    bench.read([
        predicate_answer("e", Some("a"), "other"),
        json!({"type":"decision.failed","event_id":"e","delegation_id":"a"}),
    ]);
    assert!(bench.told().is_empty());
    bench.read([predicate_answer("e", Some("a"), "q")]);
    assert!(
        matches!(bench.told().as_slice(), [LiveEvent::Native(GptLiveEvent::Decided {
        delegation: Some(id), decision, ..
    })] if id == "a" && decision.answers.first().and_then(|a| a.name()) == Some("q"))
    );
    assert_eq!(bench.session.machine().settled_decisions.len(), 1);
    bench.read([
        predicate_answer("e", None, "q"),
        predicate_answer("e", Some("a"), "q"),
        json!({"type":"decision.failed","delegation_id":"a"}),
        json!({"type":"session.closed","reason":"done"}),
    ]);
    assert!(matches!(bench.told().as_slice(), [LiveEvent::Ended(_)]));
}

#[test]
fn a_question_mismatch_is_private_and_terminal_even_under_strict_policy() {
    let question = crate::decision::Question::predicate(Some("private-id".into()), "private text");
    let mut bench = strict_predicate(question);
    assert_event_only_decision(&mut bench, "e", "private-answer");
    // The event-only result was not checked against a's questions.
    bench.read([predicate_answer("e", Some("a"), "private-answer")]);
    assert!(bench.told().is_empty());
    bench.read([
        predicate_answer("fresh", Some("a"), "private-answer"),
        json!({"type":"decision.failed","delegation_id":"a"}),
    ]);
    assert!(
        matches!(bench.told().as_slice(), [LiveEvent::Native(GptLiveEvent::DecisionFailed {
        delegation: Some(id),
        error: LiveError::Provider { class: ErrorClass::Survivable, message, .. },
    })] if id == "a" && !message.contains("private"))
    );
}

#[test]
fn a_fatal_native_terminal_precedes_call_and_receipt_drain() {
    for (id, tracked) in [(None, false), (Some("a"), false), (Some("a"), true)] {
        let mut bench = Bench::open(
            GptLive::new(setup(true))
                .with_error_policy(ErrorPolicy::strict())
                .with_utterances(Utterances::default()),
        );
        bench.read([json!({"type":"session.started"})]);
        if tracked {
            bench.read([decision_owner("a")]);
        }
        bench.read([
            client_call("call"),
            json!({"type":"session.input_transcript.delta","delta":"hello"}),
        ]);
        let _ = bench.told();
        let first = bench.native(GptLiveControl::Describe);
        let second = bench.native(GptLiveControl::Mute(true));
        bench.read([json!({"type":"decision.failed","delegation_id":id})]);
        assert!(matches!(bench.told().as_slice(), [
            LiveEvent::PersonSaid { why: crate::live::UtteranceClose::Session, .. },
            LiveEvent::Native(GptLiveEvent::DecisionFailed { delegation, error }),
            LiveEvent::ToolCallEnded { call, end: CallEnd::Closed { why: CallClosed::Session(_), .. }, .. },
            LiveEvent::ReplyEnded { why: ReplyEndReason::Session, .. },
            LiveEvent::Refused { command: one, .. }, LiveEvent::Refused { command: two, .. },
            LiveEvent::Error(fatal),
        ] if delegation.as_deref() == id && error == fatal && call == "call" && (*one, *two) == (first, second)));
        assert!(bench.turn().is_pending());
        assert_eq!(bench.link.script().closed, Some(None));
    }
}

#[test]
fn strict_provider_failures_drain_once_but_local_decode_errors_stay_local() {
    for failure in [
        json!({"type":"decision.failed","error":{"code":"decision_failed"}}),
        json!({"type":"decision.event","event":{"type":"decision.failed","code":"decode_error"}}),
        json!({"type":"error","error":{"code":"decision_failed"}}),
    ] {
        let mut bench = strict_bench();
        bench.read([json!({"type":"session.started"}), decision_owner("answers")]);
        let _ = bench.told();
        let command = bench.native(GptLiveControl::Describe);
        bench.read([json!({"type":"decision.completed","answers":"private-value"})]);
        assert!(
            matches!(bench.told().as_slice(), [LiveEvent::Native(GptLiveEvent::DecisionFailed {
            delegation: None,
            error: LiveError::Provider { class: ErrorClass::Survivable, message, .. },
        })] if !message.contains("private-value"))
        );
        let native = failure.get("type").and_then(Value::as_str) != Some("error");
        bench.read([failure]);
        let events = bench.told();
        let mut events = events.iter();
        if native {
            assert!(matches!(
                events.next(),
                Some(LiveEvent::Native(GptLiveEvent::DecisionFailed {
                    delegation: None,
                    error: LiveError::Provider {
                        class: ErrorClass::EndsSession,
                        ..
                    },
                }))
            ));
        }
        assert!(matches!(events.as_slice(), [
            LiveEvent::Native(GptLiveEvent::DecisionFailed { delegation: Some(id), .. }),
            LiveEvent::Refused { command: refused, .. },
            LiveEvent::Error(LiveError::Provider { class: ErrorClass::EndsSession, .. }),
        ] if id == "answers" && *refused == command));
    }
}

#[test]
fn a_delayed_ack_cannot_settle_a_reused_command_id() {
    let mut bench = ready().lawless("it numbers its own commands, and one twice");
    let raw = |bench: &mut Bench<GptLive>, id| {
        let input = LiveInput::Control(id, LiveControl::Native(GptLiveControl::Describe));
        let turn = bench.session.command(Duration::ZERO, input);
        assert!(matches!(turn, Ok(ControlFlow::Continue(()))), "{turn:?}");
    };
    let old = CommandId::new(std::num::NonZeroU64::MIN.saturating_add(6));
    let ack = |id: CommandId| json!({"type":"session.updated","client_event_id":format!("c-{id}")});
    raw(&mut bench, old);
    bench.read([ack(old)]);
    assert!(matches!(
        bench.told().first(),
        Some(LiveEvent::Accepted { .. })
    ));
    let sent = bench.sent().len();
    for id in [old, CommandId::new(std::num::NonZeroU64::MIN)] {
        raw(&mut bench, id);
        bench.read([ack(old)]);
        assert!(matches!(bench.told().as_slice(), [
            LiveEvent::Refused { command, error: LiveError::Invalid(_) }
        ] if *command == id));
    }
    assert_eq!(bench.sent().len(), sent);
    let fresh = bench.native(GptLiveControl::Describe);
    assert!(fresh > old);
    bench.read([ack(old), ack(fresh)]);
    assert!(matches!(bench.told().as_slice(), [
        LiveEvent::Accepted { command, .. }, LiveEvent::Native(_)
    ] if *command == fresh));

    let last = CommandId::new(std::num::NonZeroU64::MAX);
    raw(&mut bench, last);
    bench.read([ack(last)]);
    assert!(
        matches!(bench.told().first(), Some(LiveEvent::Accepted { command, .. }) if *command == last)
    );
    assert_eq!(bench.native(GptLiveControl::Describe), last);
    bench.read([ack(last)]);
    assert!(
        matches!(bench.told().as_slice(), [LiveEvent::Refused { command, .. }] if *command == last)
    );
}

#[test]
fn refusals_preserve_pending_receipts_and_answerable_calls() {
    use crate::live::MAX_PENDING_RECEIPTS;
    use GptLiveControl::*;
    use LiveControl::Native;

    let invalid = |field, value: &str, reason: &str| {
        LiveError::Invalid(SetupError::new(field, value, reason))
    };
    let full = LiveError::TooManyPendingCommands {
        limit: MAX_PENDING_RECEIPTS,
    };
    let duplicate = invalid("client_event_id", "1", "duplicate pending command id");
    let timed = Some(Duration::from_secs(5));
    for (deadline, reuse, preflight) in [
        (timed, true, Some(duplicate)),
        (timed, false, Some(full.clone())),
        (None, false, None),
    ] {
        let mut bench = Bench::open(
            GptLive::new(setup(true))
                .with_legacy_wire()
                .with_receipt_deadline(deadline),
        )
        .lawless("it gives many commands one number");
        // The client delegation is itself a call. The backend delegation owns a distinct call.
        bench.read([
            json!({"type":"session.started","session":{"id":"s"}}),
            client_call("client"),
            backend_owner("owner", "r"),
            json!({"type":"response.event","delegation_id":"owner","event":{
                "type":"response.output_item.done","response_id":"r","item":{
                    "type":"function_call","call_id":"backend","name":"lookup","arguments":"{}"
                }
            }}),
        ]);
        let _ = bench.told();
        let first = bench.native(Describe);
        let mut pending = vec![first];
        if !reuse {
            pending.extend((1..MAX_PENDING_RECEIPTS).map(|_| bench.native(Describe)));
        }
        assert!(bench.told().is_empty());
        let sent = bench.sent().len();
        let checked_first = |error| preflight.clone().unwrap_or(error);
        for (control, error) in [
            (
                tool_result(1, "unknown", "ok"),
                checked_first(LiveError::UnknownCall("unknown".into())),
            ),
            // Local commentary is not a tool result for either call.
            (
                Native(Context {
                    channel: ContextChannel::Commentary,
                    text: "ok".into(),
                    about: Some(String::new()),
                }),
                invalid("delegation_id", "", "delegation id must not be empty"),
            ),
            (
                Native(AddDecisionItem(DecisionItem {
                    role: MessageRole::User,
                    content: vec![],
                })),
                checked_first(invalid(
                    "decision_item.content",
                    "[]",
                    "decision item must contain at least one content part",
                )),
            ),
            (
                Native(RemoveDecisionItem(String::new())),
                invalid("decision_item_id", "", "decision item id must not be empty"),
            ),
            (
                Native(Update(SessionPatch {
                    voice: Some(VoiceId::named("cedar")),
                    extra: Some(json!({"audio": null})),
                    ..SessionPatch::default()
                })),
                checked_first(invalid(
                    "session_update.extra",
                    "audio.output.voice",
                    "session update extra cannot set or replace a typed session patch field",
                )),
            ),
            (
                Native(Update(SessionPatch {
                    extra: Some(Value::Null),
                    ..SessionPatch::default()
                })),
                checked_first(invalid(
                    "session_update.extra",
                    "null",
                    "session update extra must be a JSON object",
                )),
            ),
            (
                Native(BackendItem(Value::Null)),
                invalid(
                    "backend_item",
                    "null",
                    "backend item must be a JSON object with a non-empty string `type`",
                ),
            ),
        ] {
            let command = if reuse {
                let turn = bench
                    .session
                    .command(Duration::ZERO, LiveInput::Control(first, control));
                assert!(matches!(turn, Ok(ControlFlow::Continue(()))), "{turn:?}");
                first
            } else {
                bench.control(control)
            };
            assert_eq!(bench.told(), [LiveEvent::Refused { command, error }]);
        }
        let at_capacity = !reuse && deadline.is_some();
        if at_capacity {
            for call in ["client", "backend"] {
                let command = bench.control(tool_result(1, call, "ok"));
                assert_eq!(
                    bench.told(),
                    [LiveEvent::Refused {
                        command,
                        error: full.clone()
                    }]
                );
            }
        }
        assert_eq!(bench.sent().len(), sent);
        for id in pending {
            bench.read([json!({"type":"session.updated","client_event_id":format!("c-{id}")})]);
            assert!(matches!(bench.told().as_slice(), [
                LiveEvent::Accepted { command, .. },
                LiveEvent::Native(GptLiveEvent::Described { command: Some(described), snapshot: None }),
            ] if *command == id && *described == id));
        }
        if at_capacity {
            let client = bench.control(tool_result(1, "client", "ok"));
            let backend = bench.control(tool_result(1, "backend", "ok"));
            assert!(matches!(bench.told().as_slice(), [
                LiveEvent::ToolCallEnded {call: a,end:CallEnd::Queued,..},
                LiveEvent::ToolCallEnded {call: b,end:CallEnd::Queued,..},
            ] if a == "client" && b == "backend"));
            let frames = bench.sent();
            let Some([commentary, item]) = frames.get(sent..) else {
                panic!("expected two answers")
            };
            assert_eq!(text(commentary, "/type"), "session.commentary.append");
            assert_eq!(text(commentary, "/delegation_id"), "client");
            assert_eq!(text(commentary, "/content"), "ok");
            assert_eq!(text(item, "/type"), "response.item.create");
            assert_eq!(text(item, "/item/type"), "function_call_output");
            assert_eq!(text(item, "/item/call_id"), "backend");
            assert_eq!(text(item, "/item/output"), "ok");
            assert!(item.get("delegation_id").is_none());
            for (id, kind) in [
                (client, "session.commentary.appended"),
                (backend, "response.item.created"),
            ] {
                bench.read([json!({"type":kind,"client_event_id":format!("c-{id}")})]);
                assert!(
                    matches!(bench.told().as_slice(), [LiveEvent::Accepted { command, .. }] if *command == id)
                );
            }
        }
    }
}

#[test]
fn only_emitted_sound_changes_the_last_substantive_reply() {
    for threshold in [150, 100] {
        let mut bench = Bench::open(
            GptLive::new(setup(false))
                .with_reply_boundary(ReplyBoundary {
                    substantive_after: Some(Duration::from_millis(threshold)),
                    ..ReplyBoundary::default()
                })
                .with_utterances(Utterances::default()),
        );
        let said = json!({"type":"session.output_transcript.delta","delta":"hello"});
        let heard = |words: &str| json!({"type":"session.input_transcript.delta","delta":words});
        bench.read([json!({"type":"session.started","session":{"id":"s"}})]);
        bench.read(stream(2, true));
        assert!(bench.session.machine().last_reply_substantive());
        bench.read(stream(10, false));
        assert!(bench.told().iter().any(|ev| matches!(
            ev,
            LiveEvent::ReplyEnded {
                reply: 1,
                why: ReplyEndReason::Silence,
                ..
            }
        )));
        assert!(bench.session.machine().last_reply_substantive());
        bench.read([said.clone()]);
        assert!(bench.told().contains(&LiveEvent::ReplyStarted { reply: 2 }));
        assert!(
            bench.session.machine().last_reply_substantive(),
            "no new sound"
        );
        bench.read(stream(1, false));
        assert!(bench.session.machine().last_reply_substantive());
        bench.read([heard("first")]);
        bench.read(stream(1, true));
        if threshold > 100 {
            assert!(!bench.session.machine().last_reply_substantive());
            bench.read(stream(1, true));
        }
        assert!(bench.session.machine().last_reply_substantive());
        bench.read([heard("next")]);
        bench.read(stream(2, true));
        let closed: Vec<_> = bench
            .told()
            .into_iter()
            .filter(|ev| matches!(ev, LiveEvent::PersonSaid { .. }))
            .collect();
        assert_eq!(
            closed,
            [LiveEvent::PersonSaid {
                text: "first".into(),
                why: crate::live::UtteranceClose::Reply
            }]
        );

        bench.read(stream(10, false));
        bench.read([said]);
        bench.control(cut(3));
        bench.read(stream(1, true));
        assert_eq!(bench.session.machine().held(), 1);
        assert!(
            bench.session.machine().last_reply_substantive(),
            "sound held back"
        );
    }
}

fn holding_backend() -> Bench<GptLive> {
    let mut bench = Bench::open(
        GptLive::new(setup(false))
            .with_delegation(Delegation::responses(ResponsesBackend::new("gpt-5")))
            .with_reply_boundary(ReplyBoundary {
                hold_for_backend: true,
                ..ReplyBoundary::default()
            }),
    );
    bench.read([json!({"type":"session.started","session":{"id":"s"}})]);
    bench
}

fn with_backend_call() -> Bench<GptLive> {
    let mut bench = holding_backend();
    bench.read([backend_owner("A", "a"), backend_call()]);
    bench
}

fn pending_delegations(bench: &Bench<GptLive>) -> usize {
    bench.session.machine().pending_backend_delegations.len()
}

fn roll_over_terminals(bench: &mut Bench<GptLive>) {
    for i in 0..MAX_PENDING_DECISIONS {
        bench.read([backend_failure(&format!("other{i}"))]);
        let _ = bench.told();
    }
}

fn is_backend_event(event: &LiveEvent<GptLiveEvent>) -> bool {
    matches!(event, LiveEvent::Native(GptLiveEvent::Backend { .. }))
}

fn backend_released_reply(event: &LiveEvent<GptLiveEvent>) -> bool {
    matches!(
        event,
        LiveEvent::ReplyEnded {
            reply: 1,
            why: ReplyEndReason::Backend,
            ..
        }
    )
}

fn backend_owner(id: &str, response: &str) -> Value {
    json!({"type":"session.delegation.created","delegation":{
        "id":id,"target":"responses","response_id":response
    }})
}

fn backend_call() -> Value {
    delegated_call("x", "a")
}

fn backend_completion(response: &str) -> Value {
    json!({"type":"response.event","event":{
        "type":"response.completed","response":{"id":response,"status":"completed"}
    }})
}

fn delegated_call(call: &str, response: &str) -> Value {
    json!({"type":"response.event","delegation_id":"A","event":{
        "type":"response.output_item.done","response_id":response,"item":{
            "type":"function_call","call_id":call,"name":"lookup","arguments":"{}"
        }
    }})
}

fn run_receipt(run: CommandId, response: &str, nested: bool) -> Value {
    let wire = format!("c-{run}");
    if nested {
        json!({"type":"response.event","client_event_id":wire,"event":{
            "type":"response.created","response":{"id":response}
        }})
    } else {
        json!({"type":"response.created","client_event_id":wire,"response":{"id":response}})
    }
}

#[track_caller]
fn assert_response_failure(bench: &mut Bench<GptLive>, event: impl std::fmt::Display) {
    let frame = crate::link::Recv::Frame(LiveLane::Control, event.to_string());
    bench.link.script().inbound.push_back(frame);
    let turn = bench.turn();
    assert!(
        matches!(
            turn,
            std::task::Poll::Ready(Err(ProviderError::Response(_)))
        ),
        "{event}: {turn:?}"
    );
}

fn withdrawn(id: &str) -> (u64, String, CallEnd) {
    let why = CallClosed::Withdrawn;
    (1, id.to_owned(), CallEnd::Closed { why, unsent: false })
}

#[test]
fn an_unknown_run_receipt_fails_closed_after_losing_a_possible_terminal() {
    let mut bench = with_backend_call();
    bench.control(tool_result(1, "x", "ok"));
    let run = bench.native(GptLiveControl::RunBackend);
    bench.read([backend_failure("s")]);
    roll_over_terminals(&mut bench);
    let fresh = bench.native(GptLiveControl::RunBackend);
    bench.read([run_receipt(fresh, "fresh", true)]);
    let _ = bench.told();
    assert_response_failure(&mut bench, run_receipt(run, "s", false));
}

#[test]
fn an_old_run_cannot_resume_a_replacement_delegation_of_the_same_name() {
    for nested in [false, true] {
        let mut bench = with_backend_call();
        bench.control(tool_result(1, "x", "ok"));
        let run = bench.native(GptLiveControl::RunBackend);
        bench.read([backend_failure("a"), backend_owner("A", "")]);
        let _ = bench.told();
        bench.read([run_receipt(run, "s", nested), backend_failure("s")]);
        assert!(
            bench
                .told()
                .iter()
                .any(|ev| matches!(ev, LiveEvent::Accepted { command, .. } if *command == run))
        );
        assert_eq!(pending_delegations(&bench), 1);
    }
}

#[test]
fn only_a_run_pending_at_the_terminal_can_resolve_its_owner() {
    for nested in [false, true] {
        for failed in [false, true] {
            let mut bench = with_backend_call();
            bench.read(stream(10, false));
            if !failed {
                // The outstanding standalone command prevents inference on completion.
                let _other = bench.native(GptLiveControl::RunBackend);
            }
            bench.control(tool_result(1, "x", "ok"));
            let end = if failed {
                backend_failure
            } else {
                backend_completion
            };
            bench.read([end("old")]);
            let run = bench.native(GptLiveControl::RunBackend);
            let later = bench.native(GptLiveControl::RunBackend);
            bench.read([end("s"), run_receipt(later, "old", nested)]);
            assert!(bench.session.machine().speech.held_for_backend);
            assert_eq!(pending_delegations(&bench), 1);
            let _ = bench.told();
            let receipt = run_receipt(run, "s", nested);
            bench.read([receipt.clone(), end("s"), receipt]);
            let events = bench.told();
            assert!(
                matches!(events.first(), Some(LiveEvent::Accepted { command, .. }) if *command == run)
            );
            let ends = events.iter().filter(|ev| backend_released_reply(ev));
            assert_eq!(ends.count(), 1);
            assert_eq!(pending_delegations(&bench), 0);
        }
    }
}

#[test]
fn a_completed_provisional_tool_round_can_still_acquire_its_owner() {
    for unbound in [false, true] {
        let mut bench = holding_backend();
        if unbound {
            bench.read([backend_owner("A", "")]);
            let _other = bench.native(GptLiveControl::RunBackend);
        }
        bench.read([
            standalone_call("x", "r"),
            backend_completion("r"),
            backend_owner("A", "r"),
        ]);
        bench.read(stream(10, false));
        assert!(bench.session.machine().speech.held_for_backend);
        let _ = bench.told();
        bench.read([
            standalone_call("late", "r"),
            backend_failure("r"),
            backend_failure("r"),
        ]);
        let events = bench.told();
        assert_eq!(call_ends(&events), [withdrawn("x")]);
        assert!(
            !events
                .iter()
                .any(|ev| matches!(ev, LiveEvent::ToolCall { .. }))
        );
        assert!(!bench.session.machine().speech.held_for_backend);
        assert_eq!(pending_delegations(&bench), 0);
    }
}

#[test]
fn an_unanswered_standalone_call_keeps_its_owner_across_terminal_rollover() {
    let mut bench = holding_backend();
    bench.read([backend_owner("A", "a")]);
    let run = bench.native(GptLiveControl::RunBackend);
    bench.read([run_receipt(run, "r", false), standalone_call("x", "r")]);
    let conflict = json!({"type":"response.event","delegation_id":"A","event":{
        "type":"response.failed","response":{"id":"r"}
    }});
    bench.read([conflict.clone(), backend_completion("r"), conflict.clone()]);
    assert!(call_ends(&bench.told()).is_empty());
    roll_over_terminals(&mut bench);
    bench.read([
        conflict,
        backend_owner("A", "r"),
        standalone_call("late", "r"),
    ]);
    assert!(bench.told().iter().all(is_backend_event));
    bench.read([backend_failure("r")]);
    assert_eq!(call_ends(&bench.told()), [withdrawn("x")]);
    assert_eq!(pending_delegations(&bench), 1);
}

#[test]
fn a_receipted_standalone_run_cannot_claim_the_sole_pending_delegation() {
    for (nested, complete_first) in [(true, false), (false, false), (true, true), (false, true)] {
        let mut bench = holding_backend();
        bench.read([backend_owner("A", "b"), delegated_call("y", "b")]);
        let _ = bench.told();
        let run = bench.native(GptLiveControl::RunBackend);
        let created = run_receipt(run, "a", nested);
        bench.read([created.clone()]);
        let accepted = |ev: &LiveEvent<_>| matches!(ev, LiveEvent::Accepted { command, .. } if *command == run);
        assert!(bench.told().iter().any(accepted));
        bench.read([standalone_call("x", "a")]);
        if complete_first {
            bench.read([backend_completion("a")]);
            assert!(call_ends(&bench.told()).is_empty());
            bench.read([standalone_call("replay", "a")]);
            assert!(bench.told().iter().all(is_backend_event));
        }
        bench.read([backend_failure("a")]);
        assert_eq!(
            call_ends(&bench.told()),
            [withdrawn("x")],
            "nested: {nested}, complete_first: {complete_first}"
        );
        assert_eq!(pending_delegations(&bench), 1);
        // A replay has no receipt left, and its response is retired.
        bench.read([
            created,
            backend_failure("a"),
            standalone_call("late", "a"),
            backend_completion("a"),
        ]);
        assert!(call_ends(&bench.told()).is_empty());
        assert_eq!(pending_delegations(&bench), 1);
        bench.read([backend_failure("b")]);
        assert_eq!(call_ends(&bench.told()), [withdrawn("y")]);
        assert_eq!(pending_delegations(&bench), 0);
    }
}

#[test]
fn a_late_run_receipt_cannot_reopen_a_completed_response_or_spend_a_delegation() {
    for nested in [false, true] {
        for delegated in [false, true] {
            let mut bench = holding_backend();
            if delegated {
                bench.read([backend_owner("A", "a")]);
                bench.read(stream(1, true));
                bench.read(stream(10, false));
            }
            for i in 0..=MAX_PENDING_DECISIONS {
                let run = bench.native(GptLiveControl::RunBackend);
                let id = format!("r{i}");
                bench.read([backend_completion(&id), run_receipt(run, &id, nested)]);
                assert!(bench.told().iter().any(
                    |ev| matches!(ev, LiveEvent::Accepted { command, .. } if *command == run)
                ));
            }
            let machine = bench.session.machine();
            assert!(machine.standalone_responses.is_empty());
            assert_eq!(machine.speech.held_for_backend, delegated);
            assert_eq!(
                machine.pending_backend_delegations.len(),
                usize::from(delegated)
            );
        }
    }
}

#[test]
fn backend_settlement_uses_the_responses_terminal_but_reports_the_stated_body() {
    for (kind, status) in [
        ("response.completed", "failed"),
        ("response.completed", "incomplete"),
        ("response.completed", "cancelled"),
        ("response.failed", "completed"),
    ] {
        let mut bench = with_backend_call();
        let _ = bench.told();
        bench.read([json!({"type":"response.event","event":{
            "type":kind,"response_id":"",
            "response":{"id":"a","status":status,"error":{"message":"stopped"}}
        }})]);
        let events = bench.told();
        assert!(
            matches!(events.first(), Some(LiveEvent::Native(GptLiveEvent::Backend {
            response: Some(id), event: BackendEvent::Lifecycle {
                kind: tag, status: Some(body), error: Some(message),
            }, ..
        })) if id == "a" && tag == kind && body == status && message == "stopped")
        );
        assert_eq!(call_ends(&events), [withdrawn("x")]);
    }
}

#[test]
fn unknown_backend_event_with_error_metadata_is_still_opaque() {
    let mut bench = with_backend_call();
    let _ = bench.told();
    for (tag, raw) in [
        (
            "future.event",
            json!({"type":"future.event","response_id":"b","error":{"message":"detail"}}),
        ),
        (
            "response",
            json!({"id":"b","response_id":"b","response":{"id":"c"}}),
        ),
    ] {
        bench.read([json!({"type":"response.event","response_id":"a","event":raw})]);
        assert!(
            matches!(bench.told().as_slice(), [LiveEvent::Native(GptLiveEvent::Backend {
            event: BackendEvent::Other { kind, payload }, response: Some(id), ..
        })] if kind == tag && payload == &raw && id == "a")
        );
    }
}

#[test]
fn a_conflicting_response_created_does_not_spend_a_run_receipt() {
    let mut bench = holding_backend();
    let run = bench.native(GptLiveControl::RunBackend);
    let _ = bench.told();
    bench.read([
        json!({"type":"response.created","client_event_id":format!("c-{run}"),
        "response_id":"a","response":{"id":"b"}}),
    ]);
    assert!(bench.told().is_empty());
    bench.read([run_receipt(run, "b", false)]);
    assert!(
        matches!(bench.told().as_slice(), [LiveEvent::Accepted { command, .. }] if *command == run)
    );
}

#[test]
fn contradictory_backend_ids_cannot_open_a_call_or_withdraw_one() {
    let mut bench = holding_backend();
    bench.read([backend_owner("A", "a")]);
    let _ = bench.told();
    bench.read([json!({"type":"response.event","response_id":"b","event":{
        "type":"response.output_item.done","response_id":"a",
        "item":{"type":"function_call","call_id":"x","name":"lookup","arguments":"{}"}
    }})]);
    assert!(bench.told().is_empty());
    bench.read([backend_call()]);
    assert!(
        bench
            .told()
            .iter()
            .any(|ev| { matches!(ev, LiveEvent::ToolCall { call, .. } if call == "x") })
    );
    bench.read([
        json!({"type":"response.event","response_id":"b","event":{
            "type":"response.failed","response":{"id":"a"}
        }}),
        json!({"type":"response.event","event":{
            "type":"response.failed","response_id":"a","response":{"id":"b"}
        }}),
        json!({"type":"response.event","response_id":"a","event":{
            "type":"error","response_id":"b"
        }}),
    ]);
    for ids in [
        r#""response_id":"b","response_id":"a""#,
        r#""response":{"id":"b"},"response":{"id":"a"}"#,
        r#""response":{"id":"b","id":"a"}"#,
    ] {
        raw_frame(
            &mut bench,
            format!(r#"{{"type":"response.event","event":{{"type":"response.failed",{ids}}}}}"#),
        );
    }
    assert!(bench.told().is_empty());
    bench.read([backend_failure("a")]);
    assert_eq!(call_ends(&bench.told()), [withdrawn("x")]);
}

#[test]
fn late_binding_changes_withdrawal_order_but_not_session_drain_order() {
    let bound = || {
        let mut bench = holding_backend();
        bench.read([
            standalone_call("early", "p"),
            backend_owner("A", "a"),
            delegated_call("direct", "a"),
            backend_owner("A", "p"),
        ]);
        assert!(call_ends(&bench.told()).is_empty());
        bench
    };
    let mut failed = bound();
    failed.read([backend_failure("a")]);
    assert_eq!(
        call_ends(&failed.told()),
        [withdrawn("direct"), withdrawn("early")]
    );

    let mut closed = bound();
    closed.read([json!({"type":"session.closed"})]);
    let session = |id: &str| {
        (
            1,
            id.to_owned(),
            CallEnd::Closed {
                why: CallClosed::Session(LiveError::Closed {
                    code: 1000,
                    reason: String::new(),
                }),
                unsent: false,
            },
        )
    };
    assert_eq!(
        call_ends(&closed.told()),
        [session("early"), session("direct")]
    );
}

#[test]
fn failure_withdraws_tools_in_either_order_of_ownership_and_call() {
    for early in [true, false] {
        let mut bench = holding_backend();
        let owner = backend_owner("A", "r");
        let call = standalone_call("x", "r");
        bench.read(if early { [call, owner] } else { [owner, call] });
        bench.read(stream(10, false));
        assert!(bench.session.machine().speech.held_for_backend);
        let _ = bench.told();
        bench.read([
            backend_failure("unknown"),
            backend_failure("r"),
            backend_failure("r"),
        ]);
        let events = bench.told();
        assert_eq!(call_ends(&events), [withdrawn("x")]);
        assert!(matches!(
            events.as_slice(),
            [
                LiveEvent::Native(_),
                LiveEvent::Native(_),
                LiveEvent::ToolCallEnded { .. },
                LiveEvent::ReplyEnded {
                    reply: 1,
                    why: ReplyEndReason::Backend,
                    ..
                },
                LiveEvent::Native(_)
            ]
        ));
        assert_eq!(pending_delegations(&bench), 0);
    }
}

#[test]
fn an_early_answer_still_requires_a_fresh_response_to_finish_the_delegation() {
    let mut bench = holding_backend();
    bench.read([standalone_call("x", "r")]);
    bench.control(tool_result(1, "x", "ok"));
    bench.read([backend_owner("A", "r"), backend_completion("r")]);
    assert_eq!(pending_delegations(&bench), 1);
    let run = bench.native(GptLiveControl::RunBackend);
    bench.read([backend_completion("s"), run_receipt(run, "s", true)]);
    let machine = bench.session.machine();
    assert!(machine.pending_backend_delegations.is_empty());
    assert!(machine.standalone_responses.is_empty());
}

#[test]
fn replayed_ownership_cannot_readmit_a_completed_or_evicted_response() {
    for evict in [true, false] {
        let mut bench = holding_backend();
        bench.read([backend_owner("A", "r")]);
        if evict {
            for i in 0..MAX_PENDING_DECISIONS {
                bench.read([backend_owner(&format!("d{i}"), &format!("r{i}"))]);
                let _ = bench.told();
            }
        } else {
            bench.read([backend_completion("r")]);
        }
        let _ = bench.told();
        bench.read([backend_owner("A", "r"), standalone_call("late", "r")]);
        assert!(matches!(
            bench.told().as_slice(),
            [LiveEvent::Native(GptLiveEvent::Backend { .. })]
        ));
        let pending = &bench.session.machine().pending_backend_delegations;
        assert!(!pending.iter().any(|d| &*d.id == "A"));
        assert_eq!(pending.front().map(|d| &*d.id), evict.then_some("d0"));
    }
}

#[test]
fn an_existing_delegation_can_claim_a_provisional_tool_round() {
    let streamed = json!({"type":"response.event","delegation_id":"A","event":{
        "type":"response.created","response":{"id":"r"}
    }});
    for binding in [backend_owner("A", "r"), streamed] {
        for answered in [false, true] {
            let mut bench = holding_backend();
            bench.read([backend_owner("A", "")]);
            let _run = bench.native(GptLiveControl::RunBackend);
            bench.read([standalone_call("x", "r")]);
            bench.read(stream(10, false));
            if answered {
                bench.control(tool_result(1, "x", "ok"));
            }
            bench.read([binding.clone(), backend_completion("r")]);
            assert!(bench.session.machine().speech.held_for_backend);
            let _ = bench.told();
            bench.read([backend_failure("r"), backend_failure("r")]);
            let ends = call_ends(&bench.told());
            if answered {
                assert!(ends.is_empty());
            } else {
                assert_eq!(ends, [withdrawn("x")]);
            }
            let machine = bench.session.machine();
            assert!(!machine.speech.held_for_backend);
            assert!(machine.pending_backend_delegations.is_empty());
        }
    }
}

#[test]
fn conflicting_names_cannot_rebind_a_response_or_settle_either_owner() {
    let mut bench = holding_backend();
    bench.read([backend_owner("A", "r"), backend_owner("B", "b")]);
    bench.read(
        [json!({"type":"response.event","delegation_id":"B","event":{
            "type":"response.failed","response":{"id":"r"}
        }})],
    );
    let pending = &bench.session.machine().pending_backend_delegations;
    assert_eq!(pending.len(), 2);
    assert!(pending.iter().all(|d| d.response_ids.len() == 1));
    bench.read([backend_failure("r")]);
    let pending = &bench.session.machine().pending_backend_delegations;
    assert_eq!(pending.front().map(|d| &*d.id), Some("B"));
}

#[test]
fn answering_a_tool_cannot_retroactively_assign_an_earlier_run() {
    for nested in [false, true] {
        for late in [false, true] {
            let mut bench = holding_backend();
            bench.read([backend_owner("A", "a")]);
            let run = bench.native(GptLiveControl::RunBackend);
            bench.read([backend_call()]);
            bench.control(tool_result(1, "x", "ok"));
            let mut frames = [run_receipt(run, "s", nested), backend_completion("s")];
            if late {
                frames.reverse();
            }
            bench.read(frames);
            let machine = bench.session.machine();
            assert!(machine.standalone_responses.is_empty());
            assert_eq!(machine.pending_backend_delegations.len(), 1);
        }
    }
}

#[test]
fn delegated_responses_accept_duplicates_but_not_new_ids_at_capacity() {
    let mut bench = holding_backend();
    bench.read([backend_owner("A", "r0")]);
    let created = |i: usize| {
        json!({"type":"response.event","delegation_id":"A","event":{
            "type":"response.created","response":{"id":format!("r{i}")}
        }})
    };
    for i in (1..MAX_PENDING_DECISIONS).chain([0]) {
        bench.read([created(i)]);
        let _ = bench.told();
    }
    let pending = &bench.session.machine().pending_backend_delegations;
    assert_eq!(
        pending.front().map(|owner| owner.response_ids.len()),
        Some(MAX_PENDING_DECISIONS)
    );
    let overflow = created(MAX_PENDING_DECISIONS);
    assert_response_failure(&mut bench, overflow);
}

#[test]
fn outstanding_standalone_responses_fail_closed_at_capacity() {
    let mut bench = holding_backend();
    bench.read([backend_owner("A", "b"), delegated_call("y", "b")]);
    let created = |bench: &mut Bench<GptLive>, i: usize| {
        let run = bench.native(GptLiveControl::RunBackend);
        run_receipt(run, &format!("a{i}"), false)
    };
    for i in (0..MAX_PENDING_DECISIONS).chain([0]) {
        let event = created(&mut bench, i);
        bench.read([event]);
        let _ = bench.told();
    }
    let active = &bench.session.machine().standalone_responses;
    assert_eq!(active.len(), MAX_PENDING_DECISIONS);
    assert_eq!(active.front().map(String::as_str), Some("a0"));
    bench.read([backend_completion("a1")]);
    let replacement = created(&mut bench, MAX_PENDING_DECISIONS);
    bench.read([replacement]);
    let _ = bench.told();
    let overflow = created(&mut bench, MAX_PENDING_DECISIONS + 1);
    assert_response_failure(&mut bench, overflow);
}

#[test]
fn a_receipted_run_resumes_the_sole_delegation_whose_tools_are_answered() {
    for (nested, failed) in [(true, false), (false, false), (true, true), (false, true)] {
        let mut bench = with_backend_call();
        bench.read(stream(1, true));
        bench.read(stream(10, false));
        bench.control(tool_result(1, "x", "ok"));
        let run = bench.native(GptLiveControl::RunBackend);
        bench.read([run_receipt(run, "resumed", nested)]);
        assert!(bench.session.machine().standalone_responses.is_empty());
        assert!(bench.session.machine().speech.held_for_backend);
        let _ = bench.told();
        bench.read([backend_failure("unrelated")]);
        assert!(bench.session.machine().speech.held_for_backend);
        assert_eq!(pending_delegations(&bench), 1);
        bench.read([if failed {
            backend_failure("resumed")
        } else {
            backend_completion("resumed")
        }]);
        assert!(
            bench.told().iter().any(backend_released_reply),
            "nested: {nested}, failed: {failed}"
        );
        assert_eq!(pending_delegations(&bench), 0);
        assert!(!bench.session.machine().speech.held_for_backend);
    }
}

#[test]
fn a_replayed_completion_cannot_release_another_delegations_reply() {
    for waiting in [false, true] {
        let mut bench = holding_backend();
        bench.read([backend_owner("A", "a"), backend_owner("B", "b")]);
        if waiting {
            bench.read([backend_call()]);
            assert!(
                bench
                    .told()
                    .iter()
                    .any(|ev| matches!(ev, LiveEvent::ToolCall { call, .. } if call == "x"))
            );
        }
        bench.read(stream(1, true));
        bench.read(stream(10, false));
        bench.read(
            [json!({"type":"response.event","delegation_id":"B","event":{
                "type":"response.completed","response":{"id":"b","status":"completed"}
            }})],
        );
        let held = |bench: &mut Bench<GptLive>| {
            assert!(
                !bench
                    .told()
                    .iter()
                    .any(|ev| matches!(ev, LiveEvent::ReplyEnded { .. })),
                "replay of b released A's reply"
            );
            assert!(bench.session.machine().speech.held_for_backend);
        };
        held(&mut bench);
        bench.read([backend_completion("b")]);
        held(&mut bench);
        if waiting {
            bench.control(LiveControl::ToolResult {
                reply: 1,
                call: "x".into(),
                output: "ok".into(),
            });
            assert!(
                matches!(bench.told().as_slice(), [LiveEvent::ToolCallEnded {reply:1, call, end:CallEnd::Queued}] if call == "x")
            );
            // If the first replay attached b to A, the second can now release it.
            bench.read([backend_completion("a"), backend_completion("b")]);
            held(&mut bench);
        }
        // The resumed turn has a fresh response id and no delegation id.
        bench.read([backend_completion(if waiting { "resumed" } else { "a" })]);
        assert!(matches!(
            bench.told().as_slice(),
            [
                LiveEvent::Native(GptLiveEvent::Backend { .. }),
                LiveEvent::ReplyEnded {
                    reply: 1,
                    why: ReplyEndReason::Backend,
                    ..
                }
            ]
        ));
    }
}

#[test]
fn retired_response_ids_are_forgotten_oldest_first() {
    let mut bench = holding_backend();
    // Evict owner 0, fail 1, then settle all but the last owner.
    for i in 0..=MAX_PENDING_DECISIONS {
        bench.read([backend_owner(&format!("d{i}"), &format!("r{i}"))]);
        let _ = bench.told();
    }
    bench.read([backend_failure("r1")]);
    for i in 2..MAX_PENDING_DECISIONS {
        bench.read([backend_completion(&format!("r{i}"))]);
        let _ = bench.told();
    }
    assert_eq!(pending_delegations(&bench), 1);
    bench.read([backend_completion("r0"), backend_completion("r1")]);
    assert_eq!(pending_delegations(&bench), 1);
    bench.read([backend_completion(&format!("r{MAX_PENDING_DECISIONS}"))]);
    assert_eq!(pending_delegations(&bench), 0);
    bench.read([backend_owner("new", "fresh"), backend_completion("r1")]);
    assert_eq!(pending_delegations(&bench), 1);
    bench.read([backend_completion("r0")]);
    assert_eq!(
        pending_delegations(&bench),
        0,
        "oldest id must fall back like an unseen id"
    );
}

fn cut(reply: u64) -> LiveControl<GptLiveControl> {
    LiveControl::Cut {
        reply,
        played: Duration::ZERO,
    }
}

fn cut_call(bench: &mut Bench<GptLive>, backend: bool) {
    assert!(bench.told().iter().any(|ev| matches!(ev,
        LiveEvent::ToolCall { reply: 1, call, .. } if call == "x"
    )));
    bench.control(cut(1));
    let mut expected = Vec::new();
    if !backend {
        expected.push(LiveEvent::ToolCallEnded {
            reply: 1,
            call: "x".into(),
            end: CallEnd::Closed {
                why: CallClosed::Cut,
                unsent: false,
            },
        });
    }
    expected.push(LiveEvent::NotTruncated { reply: 1 });
    assert_eq!(bench.told(), expected);
}

fn tool_result(reply: u64, call: &str, output: &str) -> LiveControl<GptLiveControl> {
    LiveControl::ToolResult {
        reply,
        call: call.into(),
        output: output.into(),
    }
}

#[track_caller]
fn assert_unknown_result(bench: &mut Bench<GptLive>, reply: u64, call: &str, output: &str) {
    let before = bench.sent().len();
    let command = bench.control(tool_result(reply, call, output));
    assert_eq!(
        bench.told(),
        [LiveEvent::Refused {
            command,
            error: LiveError::UnknownCall(call.into()),
        }]
    );
    assert_eq!(bench.sent().len(), before);
}

#[track_caller]
fn refused_result(bench: &mut Bench<GptLive>) {
    assert_unknown_result(bench, 1, "x", "ok");
}

#[test]
fn cutting_an_open_reply_retires_its_client_delegation() {
    let mut bench = ready();
    bench.read([client_call("x")]);
    cut_call(&mut bench, false);
    refused_result(&mut bench);
}

#[test]
fn a_backend_call_outlives_a_cut_and_takes_one_result() {
    let mut bench = with_backend_call();
    cut_call(&mut bench, true);
    // Silence ends the cut reply. The backend holds the next one.
    bench.read(stream(5, false));
    bench.read(stream(1, true));
    bench.read(stream(10, false));
    assert!(bench.told().contains(&LiveEvent::ReplyStarted { reply: 2 }));
    assert!(bench.session.machine().speech.held_for_backend);
    let before = bench.sent().len();
    let command = bench.control(tool_result(1, "x", "ok"));
    assert!(
        matches!(bench.told().as_slice(), [LiveEvent::ToolCallEnded {reply: 1, call, end: CallEnd::Queued}] if call == "x")
    );
    let frames = bench.sent();
    let Some([frame]) = frames.get(before..) else {
        panic!("expected one result")
    };
    assert_eq!(text(frame, "/type"), "response.item.create");
    assert!(frame.get("client_event_id").is_none());
    assert_eq!(text(frame, "/event_id"), format!("c-{command}"));
    assert_eq!(text(frame, "/item/type"), "function_call_output");
    assert_eq!(text(frame, "/item/call_id"), "x");
    assert_eq!(text(frame, "/item/output"), "ok");
    assert!(frame.get("delegation_id").is_none());
    refused_result(&mut bench);
    bench.read([
        json!({"type":"error","client_event_id":format!("c-{command}"),
        "error":{"code":"invalid_value","message":"too long"}}),
    ]);
    assert!(matches!(bench.told().as_slice(), [LiveEvent::Refused {
        command: id, error: LiveError::Provider { class: ErrorClass::Survivable, .. }
    }] if *id == command));
    bench.read([backend_completion("a")]);
    assert!(bench.session.machine().speech.held_for_backend);
    bench.read([backend_completion("resumed")]);
    assert!(matches!(
        bench.told().as_slice(),
        [
            LiveEvent::Native(GptLiveEvent::Backend { .. }),
            LiveEvent::Native(GptLiveEvent::Backend { .. }),
            LiveEvent::ReplyEnded {
                reply: 2,
                why: ReplyEndReason::Backend,
                ..
            }
        ]
    ));
}

/// A tool result the endpoint refused can be sent again as a backend item, and
/// the backend resumed.
#[test]
fn a_refused_backend_result_can_be_sent_again() {
    let mut bench = with_backend_call();
    let _ = bench.told();
    let command = bench.control(tool_result(1, "x", "too much"));
    bench.read([
        json!({"type":"error","client_event_id":format!("c-{command}"),
            "error":{"code":"unheard_of","message":"no"}}),
        backend_completion("a"),
    ]);
    let told = bench.told();
    let refused = |event: &LiveEvent<GptLiveEvent>| matches!(event, LiveEvent::Refused { command: id, .. } if *id == command);
    assert!(told.iter().any(refused), "{told:?}");
    let before = bench.sent().len();
    bench.native(GptLiveControl::BackendItem(
        json!({"type":"function_call_output","call_id":"x","output":"ok"}),
    ));
    bench.native(GptLiveControl::RunBackend);
    let sent = bench.sent();
    let sent: Vec<_> = sent.iter().skip(before).map(|f| text(f, "/type")).collect();
    assert_eq!(sent, ["response.item.create", "response.create"]);
}

#[test]
fn commentary_and_native_failure_do_not_settle_a_backend_tool_with_the_same_id() {
    let mut bench = with_backend_call();
    let _ = bench.told();
    bench.native(GptLiveControl::Context {
        channel: ContextChannel::Commentary,
        text: "checking".into(),
        about: Some("x".into()),
    });
    bench.read([json!({"type":"decision.failed", "delegation_id":"x",
        "error":{"code":"decision_failed","message":"refused"}})]);
    assert!(matches!(
        bench.told().as_slice(),
        [LiveEvent::Native(GptLiveEvent::DecisionFailed { .. })]
    ));
    bench.control(tool_result(1, "x", "ok"));
    assert!(
        matches!(bench.told().as_slice(), [LiveEvent::ToolCallEnded {reply:1,call,end:CallEnd::Queued}] if call == "x")
    );
    refused_result(&mut bench);
}

#[test]
fn a_retired_response_cannot_start_a_standalone_call() {
    let mut bench = holding_backend();
    bench.read([
        backend_owner("A", "a"),
        backend_owner("B", "b"),
        json!({"type":"response.event","event":{"type":"response.failed","response":{"id":"a"}}}),
    ]);
    assert!(matches!(
        bench.told().last(),
        Some(LiveEvent::Native(GptLiveEvent::Backend { .. }))
    ));
    bench.read([standalone_call("x", "a"), backend_call()]);
    let events = bench.told();
    assert!(
        matches!(
            events.as_slice(),
            [
                LiveEvent::Native(GptLiveEvent::Backend { .. }),
                LiveEvent::Native(GptLiveEvent::Backend { .. })
            ]
        ),
        "only the native events: {events:?}"
    );
    refused_result(&mut bench);
}

#[test]
fn session_failure_reports_each_unanswered_backend_call_once_even_after_a_cut() {
    for (delegated, collision) in [(false, false), (true, false), (false, true), (true, true)] {
        for cut in [false, true] {
            let mut bench = holding_backend();
            if delegated {
                bench.read([backend_owner("A", "a")]);
            }
            if collision {
                bench.read([json!({"type":"session.delegation.created","delegation":{"id":"x","target":"decisions"}})]);
            }
            bench.read([backend_call()]);
            if cut {
                cut_call(&mut bench, true);
            }
            bench.read([json!({"type":"error","error":{"code":"fatal","message":"over"}})]);
            let events = bench.told();
            let decision_failed = events.iter().any(|e| matches!(e,
                LiveEvent::Native(GptLiveEvent::DecisionFailed { delegation: Some(id), .. }) if id == "x"
            ));
            assert_eq!(decision_failed, collision);
            let failures = events.iter().filter(|e| {
                matches!(e,
                    LiveEvent::ToolCallEnded {call, end: CallEnd::Closed {why: CallClosed::Session(_), ..}, ..} if call == "x"
                )
            });
            assert_eq!(
                failures.count(),
                1,
                "delegated={delegated}, cut={cut}: {events:?}"
            );
        }
    }
}

/// The `(reply, call, end)` of each tool call that ended.
fn call_ends(events: &[LiveEvent<GptLiveEvent>]) -> Vec<(u64, String, CallEnd)> {
    let ended = |event: &LiveEvent<GptLiveEvent>| match event {
        LiveEvent::ToolCallEnded { reply, call, end } => Some((*reply, call.clone(), end.clone())),
        _ => None,
    };
    events.iter().filter_map(ended).collect()
}

#[test]
fn backend_calls_that_outlive_their_cuts_do_not_pin_the_kept_replies() {
    // One reply more than a session keeps, each cut with its backend call pending.
    const REPLIES: u64 = 9;
    for withdrawn in [false, true] {
        let mut bench = holding_backend();
        bench.read([backend_owner("A", "a")]);
        for reply in 1..=REPLIES {
            let call = format!("c{reply}");
            bench.read([delegated_call(&call, "a")]);
            let events = bench.told();
            assert!(
                events.iter().any(|ev| matches!(ev,
                    LiveEvent::ToolCall { reply: of, call: id, .. } if *of == reply && *id == call
                )),
                "reply {reply} announces its call: {events:?}"
            );
            assert!(call_ends(&events).is_empty(), "reply {reply}: {events:?}");
            bench.control(cut(reply));
            assert_eq!(bench.told(), [LiveEvent::NotTruncated { reply }]);
        }
        if !withdrawn {
            // The oldest reply is no longer kept: its call still takes one result.
            let before = bench.sent().len();
            assert_unknown_result(&mut bench, REPLIES, "c1", "wrong reply");
            bench.control(tool_result(1, "c1", "ok"));
            assert_eq!(
                call_ends(&bench.told()),
                [(1, "c1".to_owned(), CallEnd::Queued)]
            );
            assert_eq!(bench.sent().len(), before + 1);
            assert_unknown_result(&mut bench, 1, "c1", "ok");
            bench.read([json!({"type":"error","error":{"code":"fatal","message":"over"}})]);
        } else {
            bench.read([backend_failure("a")]);
        }
        let mut ends = call_ends(&bench.told());
        ends.sort_by_key(|(reply, ..)| *reply);
        let first = if withdrawn { 1 } else { 2 };
        let expected: Vec<_> = (first..=REPLIES)
            .map(|reply| (reply, format!("c{reply}")))
            .collect();
        let mut ended = Vec::new();
        for (reply, call, end) in ends {
            let CallEnd::Closed { why, unsent: false } = &end else {
                panic!("reply {reply}, {call}, withdrawn={withdrawn}: {end:?}");
            };
            assert!(
                matches!(
                    (withdrawn, why),
                    (true, CallClosed::Withdrawn) | (false, CallClosed::Session(_))
                ),
                "reply {reply}, {call}, withdrawn={withdrawn}: {end:?}"
            );
            ended.push((reply, call));
        }
        assert_eq!(ended, expected, "withdrawn={withdrawn}");
    }
}

fn standalone_call(call: &str, response: &str) -> Value {
    json!({"type":"response.event","event":{
        "type":"response.output_item.done","response_id":response,"item":{
            "type":"function_call","call_id":call,"name":"lookup","arguments":"{}"
        }
    }})
}

fn backend_failure(response: &str) -> Value {
    json!({"type":"response.event","event":{"type":"response.failed","response":{"id":response}}})
}

#[test]
fn a_detached_backend_id_cannot_be_reused_by_a_client_after_settlement() {
    for delegated in [false, true] {
        for why in [None, Some(CallClosed::Withdrawn), Some(CallClosed::Evicted)] {
            let mut bench = holding_backend();
            if delegated {
                bench.read([backend_owner("A", "a")]);
            }
            bench.read([standalone_call("x", "a")]);
            cut_call(&mut bench, true);
            let evict = why == Some(CallClosed::Evicted);
            let count = if evict && !delegated {
                MAX_PENDING_DECISIONS + 1
            } else {
                9
            };
            for reply in 2..=count {
                let _ = bench.told();
                bench.read([standalone_call(&format!("c{reply}"), "a")]);
                bench.control(cut(reply as u64));
            }
            match &why {
                None => {
                    bench.control(tool_result(1, "x", "ok"));
                }
                Some(CallClosed::Evicted) if delegated => {
                    for i in 0..MAX_PENDING_DECISIONS {
                        let _ = bench.told();
                        bench.read([backend_owner(&format!("d{i}"), &format!("r{i}"))]);
                    }
                }
                Some(CallClosed::Evicted) => {}
                _ => bench.read([backend_failure("a")]),
            }
            let end = why.map_or(CallEnd::Queued, |why| CallEnd::Closed {
                why,
                unsent: false,
            });
            assert!(call_ends(&bench.told()).contains(&(1, "x".into(), end)));
            bench.read([client_call("x")]);
            assert!(bench.told().is_empty());
            refused_result(&mut bench);
        }
    }
}

#[test]
fn a_late_backend_result_cannot_answer_a_new_client_call_after_rollover() {
    let mut bench = with_backend_call();
    cut_call(&mut bench, true);
    bench.control(tool_result(1, "x", "ok"));
    assert_eq!(call_ends(&bench.told()), [(1, "x".into(), CallEnd::Queued)]);

    // Retiring A remembers x first, then enough withdrawn calls to displace it.
    for i in 0..MAX_PENDING_DECISIONS {
        bench.read([delegated_call(&format!("c{i}"), "a")]);
        bench.control(cut(i as u64 + 2));
        let _ = bench.told();
    }
    bench.read([backend_failure("a")]);
    assert_eq!(call_ends(&bench.told()).len(), MAX_PENDING_DECISIONS);
    bench.read([client_call("x")]);
    let reply = bench.told().into_iter().find_map(|event| match event {
        LiveEvent::ToolCall { reply, call, .. } if call == "x" => Some(reply),
        _ => None,
    });
    let reply = reply.expect("new client call");
    assert_ne!(reply, 1);
    refused_result(&mut bench);
    let before = bench.sent().len();
    bench.control(tool_result(reply, "x", "new"));
    assert_eq!(
        call_ends(&bench.told()),
        [(reply, "x".into(), CallEnd::Queued)]
    );
    let frames = bench.sent();
    let Some([frame]) = frames.get(before..) else {
        panic!("expected one client result")
    };
    assert_eq!(text(frame, "/type"), "session.commentary.append");
}

#[test]
fn unreceipted_standalone_completion_blocks_new_calls_but_allows_withdrawal() {
    let mut bench = holding_backend();
    bench.read([standalone_call("x", "a")]);
    assert!(matches!(
        bench.told().last(),
        Some(LiveEvent::ToolCall { call, .. }) if call == "x"
    ));
    bench.read([backend_completion("a"), standalone_call("y", "a")]);
    assert!(matches!(
        bench.told().as_slice(),
        [
            LiveEvent::Native(GptLiveEvent::Backend { .. }),
            LiveEvent::Native(GptLiveEvent::Backend { .. })
        ]
    ));
    bench.read([backend_failure("a")]);
    assert_eq!(call_ends(&bench.told()), [withdrawn("x")]);
}

#[test]
fn standalone_failure_withdraws_only_its_calls_and_cannot_replay() {
    for concurrent in [false, true] {
        let mut bench = holding_backend();
        bench.read([
            standalone_call("x", "a"),
            standalone_call("x", "a"),
            standalone_call("y", "a"),
            standalone_call("z", "other"),
            backend_completion("other"),
        ]);
        if concurrent {
            bench.read([backend_owner("A", "b"), backend_completion("a")]);
        }
        bench.read(stream(10, false));
        assert!(bench.session.machine().speech.held_for_backend);
        let _ = bench.told();
        bench.read([backend_failure("a")]);
        let events = bench.told();
        assert!(matches!(
            events.first(),
            Some(LiveEvent::Native(GptLiveEvent::Backend { .. }))
        ));
        let expected = ["x", "y"].map(withdrawn);
        assert_eq!(call_ends(&events), expected);
        refused_result(&mut bench);
        bench.control(tool_result(1, "z", "ok"));
        let queued = (1, "z".to_owned(), CallEnd::Queued);
        assert_eq!(call_ends(&bench.told()), [queued]);
        assert_eq!(bench.session.machine().speech.held_for_backend, concurrent);
        if !concurrent {
            bench.read([backend_owner("A", "b")]);
            let _ = bench.told();
        }
        bench.read([
            backend_failure("a"),
            backend_failure("unrelated"),
            standalone_call("x", "a"),
            standalone_call("late", "a"),
            delegated_call("late_named", "a"),
            backend_completion("a"),
            backend_completion("other"),
        ]);
        assert!(bench.told().iter().all(is_backend_event));
        assert_eq!(pending_delegations(&bench), 1);
        refused_result(&mut bench);
        bench.read([backend_completion("b")]);
        assert!(!bench.session.machine().speech.held_for_backend);
    }
}

#[test]
fn a_backend_and_a_client_call_of_one_id_fail_the_session_in_either_order() {
    for backend_first in [true, false] {
        let mut bench = holding_backend();
        bench.read([backend_owner("A", "a")]);
        let (first, second) = if backend_first {
            (backend_call(), client_call("x"))
        } else {
            (client_call("x"), backend_call())
        };
        // The same call named again is no new one.
        bench.read([first.clone(), first]);
        let events = bench.told();
        let announced = |events: &[LiveEvent<GptLiveEvent>]| {
            let calls = events.iter();
            calls
                .filter(|ev| matches!(ev, LiveEvent::ToolCall { call, .. } if call == "x"))
                .count()
        };
        assert_eq!(announced(&events), 1, "backend_first={backend_first}");
        assert!(call_ends(&events).is_empty(), "{events:?}");
        assert_response_failure(&mut bench, second);
        let events = bench.told();
        assert_eq!(
            announced(&events),
            0,
            "backend_first={backend_first}: {events:?}"
        );
        let closed = CallEnd::Closed {
            why: CallClosed::MachineFailed,
            unsent: false,
        };
        assert_eq!(
            call_ends(&events),
            [(1, "x".to_owned(), closed)],
            "backend_first={backend_first}: {events:?}"
        );
    }
}

#[test]
fn a_settled_id_still_kept_admits_no_call_of_the_other_kind_and_takes_no_late_result() {
    let mut bench = holding_backend();
    bench.read([client_call("x")]);
    cut_call(&mut bench, false);
    bench.read([backend_owner("A", "a"), backend_call()]);
    let events = bench.told();
    assert!(!events.iter().any(|ev| matches!(
        ev,
        LiveEvent::ReplyStarted { .. } | LiveEvent::ToolCall { .. }
    )));
    assert!(call_ends(&events).is_empty(), "{events:?}");
    refused_result(&mut bench);
}

#[test]
fn legacy_update_sets_the_voice_and_its_instructions_and_each_report_names_its_command() {
    let mut bench = ready_with(GptLive::new(setup(true)).with_legacy_wire());
    let wire = |command: CommandId| format!("c-{}", command.get());
    let last = |bench: &Bench<GptLive>| bench.sent().last().cloned().unwrap_or_default();
    let update = bench.native(GptLiveControl::Update(SessionPatch {
        instructions: Patch::Set("Backend: be exact.".into()),
        session_instructions: Some("Speak as the specialist.".into()),
        voice: Some(VoiceId::custom("voice_specialist")),
        extra: Some(json!({"audio": {"output": {"speed": 1.2}}})),
        ..SessionPatch::default()
    }));
    let frame = last(&bench);
    let output = json!({"voice": {"id": "voice_specialist"}, "speed": 1.2});
    assert_eq!(frame.pointer("/session/audio/output"), Some(&output));
    let at = |pointer| frame.pointer(pointer).and_then(Value::as_str);
    assert_eq!(
        at("/session/instructions"),
        Some("Speak as the specialist.")
    );
    assert_eq!(
        at("/session/delegation/instructions"),
        Some("Backend: be exact.")
    );
    let named = bench.native(GptLiveControl::Update(SessionPatch {
        voice: Some(VoiceId::named("cedar")),
        ..SessionPatch::default()
    }));
    assert_eq!(
        last(&bench).pointer("/session/audio/output/voice"),
        Some(&json!("cedar"))
    );
    // A bad voice, or extra fields that would set or replace a typed one, are refused before any frame.
    let sends = bench.sent().len();
    let refused = [
        (Some(VoiceId::custom("specialist")), None, None),
        (
            Some(VoiceId::named("cedar")),
            None,
            Some(json!({"audio": {"output": null}})),
        ),
        (
            None,
            Some("Hi.".to_owned()),
            Some(json!({"instructions": "Bye."})),
        ),
    ];
    for (voice, session_instructions, extra) in refused {
        let patch = SessionPatch {
            voice,
            session_instructions,
            extra,
            ..SessionPatch::default()
        };
        let command = bench.native(GptLiveControl::Update(patch));
        let told = bench.told();
        assert!(
            matches!(told.as_slice(), [LiveEvent::Refused { command: c, error: LiveError::Invalid(_) }] if *c == command)
        );
    }
    assert_eq!(bench.sent().len(), sends);
    // Reports come out of order; one holds no session; another answers no command.
    let describe = bench.native(GptLiveControl::Describe);
    let mute = bench.native(GptLiveControl::Mute(true));
    let session = json!({"id": "s1", "audio": {"output": {"voice": {"id": "voice_specialist"}}}});
    bench.read([
        json!({"type": "session.updated", "client_event_id": wire(mute)}),
        json!({"type": "session.updated", "client_event_id": wire(describe), "session": session}),
        json!({"type": "session.updated", "client_event_id": wire(describe)}),
        json!({"type": "session.updated", "client_event_id": wire(update), "session": "partial"}),
        json!({"type": "session.updated", "session": {"audio": {"output": {"voice": "cedar"}}}}),
        json!({"type": "session.muted", "client_event_id": wire(mute)}),
        json!({"type": "session.updated", "client_event_id": wire(named)}),
        json!({"type": "session.updated"}),
    ]);
    let compact = |event: &LiveEvent<GptLiveEvent>| match event {
        LiveEvent::Accepted { command, .. } => Some(("accepted", Some(*command), None, false)),
        LiveEvent::Native(GptLiveEvent::Described { command, snapshot }) => {
            let voice = snapshot.as_ref().and_then(|s| s.voice.clone());
            let audio = snapshot
                .as_ref()
                .is_some_and(|s| s.extra.contains_key("audio"));
            Some(("described", *command, voice, audio))
        }
        _ => None,
    };
    let told: Vec<_> = bench.told().iter().filter_map(compact).collect();
    let custom = Some(VoiceId::custom("voice_specialist"));
    assert_eq!(
        told,
        [
            ("accepted", Some(describe), None, false),
            ("described", Some(describe), custom, true),
            ("accepted", Some(update), None, false),
            ("described", Some(update), None, false),
            ("described", None, Some(VoiceId::named("cedar")), true),
            ("accepted", Some(mute), None, false),
            ("accepted", Some(named), None, false),
            ("described", Some(named), None, false),
        ]
    );
}

#[test]
fn changing_prefix_cannot_relabel_pending_receipts_or_item_errors() {
    let mut first = ready_with(GptLive::new(setup(false)).with_command_prefix("a"));
    let old = first.native(GptLiveControl::Mute(true));
    let item = first.control(LiveControl::Text("hello".into()));
    let next = Bench::open(first.session.into_machine().with_command_prefix("b"));
    let mut next = next.lawless("another session asked for what it settles");
    let fresh = next.native(GptLiveControl::Mute(true));
    let ack =
        |prefix, id| json!({"type":"session.muted","client_event_id":format!("{prefix}-{id}")});
    let error = |prefix| json!({"type":"error","error":{"code":"content_filter","client_event_id":format!("{prefix}-{item}")}});
    next.read([
        ack("a", old),
        ack("b", old),
        error("b"),
        ack("b", fresh),
        ack("b", fresh),
    ]);
    use GptLiveEvent::Muted;
    use LiveEvent::{Accepted, Error, Native, Refused};
    assert!(
        matches!(next.told().as_slice(), [Native(Muted(true)), Native(Muted(true)), Error(_), Accepted { command, .. }, Native(Muted(true)), Native(Muted(true))] if *command == fresh)
    );

    let restored = Bench::open(next.session.into_machine().with_command_prefix("a"));
    let mut restored = restored.lawless("another session asked for what it settles");
    restored.read([ack("a", old), error("a")]);
    assert!(
        matches!(restored.told().as_slice(), [Accepted { command, .. }, Native(Muted(true)), Refused { command: rejected, .. }] if *command == old && *rejected == item)
    );
}

#[test]
fn restoring_a_prefix_never_recycles_a_wire_id() {
    let mut first = ready();
    let old = first.native(GptLiveControl::Describe);
    let echo = json!({"type":"session.updated","client_event_id":format!("c-{old}")});
    first.read([echo.clone()]);
    assert!(matches!(
        first.told().first(),
        Some(LiveEvent::Accepted { .. })
    ));
    let machine = first
        .session
        .into_machine()
        .with_command_prefix("other")
        .with_command_prefix("c");
    let mut resumed = Bench::open(machine);
    let new = resumed.native(GptLiveControl::Describe);
    resumed.read([echo]);
    assert!(
        resumed.told().is_empty(),
        "late echo accepted after reconfiguration"
    );
    assert!(new > old);
    let sent = resumed.sent();
    let wire = sent.last().and_then(|frame| frame.get("event_id"));
    resumed.read([json!({"type":"session.updated","client_event_id":wire})]);
    assert!(
        matches!(resumed.told().first(), Some(LiveEvent::Accepted { command, .. }) if *command == new)
    );
}

#[test]
fn decision_contract_survives_replacing_the_machine_configuration() {
    let named = |name: &str| crate::decision::Question::predicate(Some(name.into()), "Ready?");
    let first = strict_predicate(named("old"));
    let machine = first
        .session
        .into_machine()
        .with_delegation(Delegation::Decisions {
            model: "gpt-6-luna".into(),
            questions: vec![named("new")],
        });
    let mut bench = Bench::open(machine);
    assert!(bench.sent().is_empty());
    bench.read([decision_owner("b"), decision_owner("a")]);
    assert!(matches!(bench.told().as_slice(), [
        LiveEvent::Native(GptLiveEvent::Delegated { delegation, .. })
    ] if delegation == "b"));
    bench.read([
        predicate_answer("first", Some("a"), "old"),
        predicate_answer("second", Some("b"), "new"),
    ]);
    let events = bench.told();
    assert!(
        matches!(events.as_slice(), [
        LiveEvent::Native(GptLiveEvent::Decided { delegation: Some(a), decision: left, .. }),
        LiveEvent::Native(GptLiveEvent::Decided { delegation: Some(b), decision: right, .. }),
    ] if a == "a" && b == "b" && left.answers.is_matched() && right.answers.is_matched()),
        "pending delegation lost its original questions"
    );
}

#[test]
fn recovery_keeps_unread_decisions_even_when_the_machine_suppresses_replays() {
    let question = crate::decision::Question::predicate(Some("q".into()), "Ready?");
    let mut first = Bench::open(
        GptLive::new(setup(false))
            .with_decision_source_limit(512)
            .with_delegation(Delegation::Decisions {
                model: "gpt-6-luna".into(),
                questions: vec![question],
            }),
    )
    .lawless("it leaves events in the session it takes apart");
    let frame = predicate_answer("first", Some("a"), "q");
    first.read([
        json!({"type":"session.started"}),
        decision_owner("a"),
        frame.clone(),
    ]);
    assert!(matches!(
        first.session.event(),
        Some(LiveEvent::Ready { .. })
    ));
    let (machine, mut unread) = first.session.into_machine_and_events();
    let mut resumed = Bench::open(machine);
    resumed.read([frame.clone()]);
    assert!(resumed.told().is_empty());
    assert_eq!(unread.len(), 2);
    assert!(matches!(
        unread.next(),
        Some(LiveEvent::Native(GptLiveEvent::Delegated { .. }))
    ));
    let Some(LiveEvent::Native(GptLiveEvent::Decided { decision, .. })) = unread.next() else {
        panic!("missing unread decision");
    };
    assert!(decision.answers.is_matched());
    let source = decision
        .answers
        .sources()
        .expect("missing retained evidence");
    assert_eq!(
        source.read::<Value>(0).ok().as_ref(),
        frame.pointer("/answers/0")
    );
}

#[test]
fn decision_contract_survives_converting_to_a_call() {
    let (machine, _) = GptLive::new(setup(false))
        .with_decision_source_limit(512)
        .into_call(AudioFormat::PCM_8K)
        .expect("valid call setup");
    let mut bench = Bench::open(machine);
    bench.read([json!({"type":"session.started"})]);
    let _ = bench.told();
    let event = predicate_answer("first", None, "q");
    bench.read([event.clone()]);
    let events = bench.told();
    let [LiveEvent::Native(GptLiveEvent::Decided { decision, .. })] = events.as_slice() else {
        panic!("expected an unsolicited decision");
    };
    let source = decision
        .answers
        .sources()
        .expect("call lost decision source policy");
    assert!(source.document().is_none());
    assert_eq!(
        source.read::<Value>(0).ok().as_ref(),
        event.pointer("/answers/0")
    );
}

#[test]
fn closure_a_caption_cut_is_told_when_it_happens() {
    let machine = GptLive::new(setup(false)).with_reply_boundary(ReplyBoundary {
        cut_on_caption: true,
        ..ReplyBoundary::default()
    });
    let mut bench = ready_with(machine);
    bench.read(stream(3, true));
    let _ = bench.told();
    bench.read([json!({"type": "session.input_transcript.delta", "delta": "wait"})]);
    let told = bench.told();
    let cut = told
        .iter()
        .position(|event| matches!(event, LiveEvent::NotTruncated { reply: 1 }));
    let heard = told
        .iter()
        .position(|event| matches!(event, LiveEvent::Heard { .. }));
    assert!(cut.is_some() && cut < heard, "{told:?}");
}

#[test]
fn closure_backend_pressure_does_not_settle_mute() {
    let machine = GptLive::new(live_setup("Be brief."))
        .with_delegation(Delegation::responses(ResponsesBackend::new("gpt-5")));
    let mut bench = ready_with(machine);
    let mute = bench.native(GptLiveControl::Mute(true));
    let before = bench.sent().len();
    for _ in 0..300 {
        bench.native(GptLiveControl::BackendItem(
            json!({"type":"message","role":"user","content":"synthetic"}),
        ));
    }
    bench.drain();
    assert_eq!(bench.sent().len(), before + 300);
    let wire = format!("c-{}", mute.get());
    bench.read([
        json!({"type":"session.muted","client_event_id":"c-2"}),
        json!({"type":"response.created","response":{"id":"r"}}),
    ]);
    let events = bench.told();
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, LiveEvent::Accepted { .. } | LiveEvent::Refused { .. })),
        "{events:?}"
    );
    bench.read([json!({"type":"session.muted","client_event_id":wire})]);
    let ids: Vec<_> = bench
        .told()
        .into_iter()
        .filter_map(|e| match e {
            LiveEvent::Accepted { command, .. } => Some(command),
            _ => None,
        })
        .collect();
    assert_eq!(ids, [mute]);
}

#[test]
fn session_seconds_reach_the_usage_event() {
    let mut bench = ready();
    bench.read([
        json!({"type":"session.usage.updated","usage":{"seconds":4.2},
        "context_window":{"usage_ratio":0.12}}),
    ]);
    let told = bench.told();
    let Some(LiveEvent::Usage { usage, context }) = told.first() else {
        panic!("expected usage: {told:?}");
    };
    assert_eq!(usage.session_time, Some(Duration::from_secs_f64(4.2)));
    assert_eq!(context.map(|fill| fill.ratio), Some(0.12));
    bench.read([json!({"type":"session.closed","reason":"close_requested",
        "usage":{"active_seconds":17,"paused_seconds":0,"seconds":17}})]);
    let told = bench.told();
    assert!(
        told.iter().any(|event| matches!(
            event,
            LiveEvent::Usage { usage, .. } if usage.session_time == Some(Duration::from_secs(17))
        )),
        "the close receipt's seconds are told before the end: {told:?}"
    );
    assert!(matches!(told.last(), Some(LiveEvent::Ended(_))));
}

#[test]
fn only_a_correlated_close_acknowledges_the_request_before_end() {
    for matched in [true, false] {
        let mut bench = ready();
        let command = bench.native(GptLiveControl::CloseWithReceipt);
        let wire = format!("c-{command}");
        assert_eq!(
            bench.sent().last(),
            Some(&json!({"type":"session.close", "event_id":wire}))
        );
        bench.read([json!({"type":"session.closed", "reason":"asked",
            "client_event_id": if matched { wire.as_str() } else { "c-999" }})]);
        let events = bench.told();
        if matched {
            assert!(
                matches!(events.as_slice(), [LiveEvent::Accepted { command: id, .. }, LiveEvent::Ended(_)] if *id == command)
            );
        } else {
            assert!(matches!(events.as_slice(), [LiveEvent::Ended(_)]));
        }
    }
}

#[test]
fn startup_preserves_developer_history_between_spoken_turns() {
    use crate::live::HistoryItem;
    let mut setup = setup(false);
    setup.history = vec![
        HistoryItem::Person("Book it".into()),
        HistoryItem::Developer("Booking confirmed".into()),
        HistoryItem::Assistant("Done".into()),
    ];
    let (startup, backend) =
        startup_session::<LiveSocket>(&setup, &GptConfig::default(), DEFAULT_FORMAT)
            .expect("frontend history");
    let startup = Value::Object(startup);
    let told = GptLive::new(setup).startup().expect("a startup payload");
    assert!(
        told.get("input").is_none(),
        "startup leaves the history out"
    );
    assert_eq!(startup.pointer("/input/1/role"), Some(&json!("developer")));
    assert_eq!(
        startup.pointer("/input/1/content/0"),
        Some(&json!({"type":"input_text","text":"Booking confirmed"}))
    );
    assert_eq!(startup.pointer("/input/2/role"), Some(&json!("assistant")));
    assert!(backend.is_empty());
}

/// The first refusal in a fixed order wins, whichever wire asks and whatever
/// else is wrong with the setup.
#[test]
fn a_setup_with_several_mistakes_names_the_first_of_them() {
    let mut wrong = setup(false);
    wrong.voice = Some(VoiceId::Custom { id: "bad".into() });
    wrong.extra = Some(json!({"store": true}));
    let mut machine = GptLive::new(wrong).with_client_permissions(ClientPermissions {
        send: Permissions::Only(vec!["a b".into()]),
        receive: Permissions::Only(vec![" ".into()]),
    });
    for expected in ["voice", "client.send", "client.receive", "extra", "client"] {
        let told = [
            machine.validate_setup().err(),
            machine.startup().err(),
            machine.startup_for::<LiveSocket>().err(),
        ];
        for error in told {
            assert_eq!(error.map(|e| e.field), Some(expected));
        }
        let setup = machine.setup.as_mut().expect("not started");
        let client = machine.config.client.as_mut().expect("permissions");
        match expected {
            "voice" => setup.voice = None,
            "client.send" => client.send = Permissions::All,
            "client.receive" => client.receive = Permissions::All,
            _ => setup.extra = None,
        }
    }
}

#[test]
fn closure_caption_does_not_leak_trailing_audio_or_end_the_next_turn() {
    let machine = GptLive::new(setup(false)).with_reply_boundary(ReplyBoundary {
        cut_on_caption: true,
        ..ReplyBoundary::default()
    });
    let mut peer = ready_with(machine);
    peer.read(stream(3, true));
    let _ = peer.told();
    peer.read([json!({"type":"session.input_transcript.delta","delta":"stop"})]);
    let events = peer.told();
    assert!(matches!(
        events.as_slice(),
        [
            LiveEvent::NotTruncated { reply: 1 },
            LiveEvent::Heard { .. }
        ]
    ));
    peer.read([stream(15, true), stream(5, false), stream(2, true)].concat());
    let events = peer.told();
    assert_eq!(audio(&events), [(2, 0, 4800), (2, 100, 4800)]);
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, LiveEvent::NotTruncated { .. }))
    );
}

#[test]
fn closure_seconds_are_snapshots_not_deltas() {
    let mut peer = ready();
    for (usage, expected) in [
        (json!({"seconds":0}), Some(0)),
        (json!({"input_tokens":1}), None),
        (json!({"seconds":2.5}), Some(2500)),
        (json!({"seconds":2.5}), Some(2500)),
    ] {
        peer.read([json!({"type":"session.usage.updated","usage":usage})]);
        let events = peer.told();
        assert!(
            matches!(events.as_slice(),[LiveEvent::Usage{usage,..}] if usage.session_time==expected.map(Duration::from_millis)),
            "{events:?}"
        );
    }
}

#[test]
fn started_primary_arms_the_pacer_before_the_first_push_and_reports_only_queue_loss() {
    let tick = Duration::from_millis(100);
    let input =
        InputTrack::wall_time(AudioFormat::PCM_16K, tick, tick, true).with_capacity_bytes(3200);
    let machine = GptLive::from_started_socket("fork".into(), "gpt-live-1".into())
        .with_input_track(input)
        .expect("supported codec");
    let mut peer = Bench::open(machine);
    assert_eq!(peer.session.machine().deadline(), Some(tick));
    peer.clock.advance(tick);
    let _ = peer.turn();
    peer.drain();
    assert_eq!(peer.sent().len(), 1);
    peer.media(LiveMedia::Audio(vec![1; 4800].into()));
    assert_eq!(peer.session.machine().input_backlog(), tick);
    assert_eq!(peer.session.machine().input_dropped_bytes(), 1600);
    peer.clock.advance(tick);
    let _ = peer.turn();
    peer.drain();
    assert_eq!(peer.sent().len(), 2);
    assert_eq!(peer.session.machine().input_backlog(), Duration::ZERO);
    assert_eq!(peer.session.machine().input_dropped_bytes(), 1600);
}

#[test]
fn closure_started_primary_uses_negotiated_clock() {
    for (format, n) in [(AudioFormat::PCM_16K, 3200), (AudioFormat::G711Mu, 800)] {
        let machine = GptLive::from_started_socket("fork".into(), "gpt-live-1".into())
            .with_input_track(InputTrack::as_received(format))
            .expect("supported codec");
        let mut peer = Bench::open(machine);
        assert!(peer.sent().is_empty());
        peer.media(LiveMedia::Audio(vec![1; n].into()));
        peer.drain();
        assert_eq!(peer.sent().len(), 1);
        assert_eq!(
            peer.session.machine().input_track_position().as_duration(),
            Duration::from_millis(100)
        );
    }
}

#[test]
fn rubrics_go_by_position_and_name_every_level() {
    use crate::decision::{Question, ScoreLevel};
    let levels = |levels| {
        let questions = vec![Question::score(Some("s".into()), "Rate", levels)];
        let model = "m".into();
        let machine = GptLive::new(setup(false));
        let started = machine
            .with_delegation(Delegation::Decisions { model, questions })
            .startup();
        started.map(|s| {
            s.pointer("/delegation/decisions/questions/0/levels")
                .cloned()
        })
    };
    let low = |at| ScoreLevel::with_description(at, json!("first")).with_label("low");
    let high = |at| ScoreLevel::new(at).with_label("high");
    assert_eq!(
        levels(vec![ScoreLevel::new(0), ScoreLevel::new(1)]).expect("unnamed"),
        Some(json!([{"label":"0"},{"label":"1"}]))
    );
    assert_eq!(
        levels(vec![low(0), high(1)]).expect("labelled"),
        Some(json!([{"label":"low","description":"first"},{"label":"high"}]))
    );
    for refused in [
        vec![ScoreLevel::new(1), ScoreLevel::new(2)],
        vec![low(1), high(2)],
        vec![low(0), high(2)],
        vec![high(1), low(0)],
        vec![low(0), ScoreLevel::new(1)],
        vec![low(0), ScoreLevel::new(1).with_label(" ")],
    ] {
        assert!(levels(refused).is_err());
    }
}

#[test]
fn a_rejected_close_cannot_strand_the_session_or_restart_capture() {
    let mut policy = GptLive::default_error_policy();
    policy
        .survivable
        .push(crate::live::ErrorMatch::code("invalid_request"));
    let machine = GptLive::new(setup(false)).with_error_policy(policy);
    let mut peer = ready_with(machine);
    let mute = peer.native(GptLiveControl::Mute(true));
    let close = peer.native(GptLiveControl::CloseWithReceipt);
    let error = |id| json!({"type":"error","client_event_id":format!("c-{id}"),"error":{"code":"invalid_request"}});
    peer.read([error(mute)]);
    assert!(
        matches!(peer.told().as_slice(),[LiveEvent::Refused{command,error:LiveError::Provider{class:ErrorClass::Survivable,..}}] if *command==mute)
    );
    peer.read([error(close)]);
    assert!(
        matches!(peer.told().as_slice(),[LiveEvent::Refused{command,error:LiveError::Provider{class:ErrorClass::EndsSession,..}}] if *command==close)
    );
    assert!(peer.session.machine().closing.is_none());
}

#[test]
fn a_refused_close_keeps_the_microphone_shut() {
    let mut policy = GptLive::default_error_policy();
    let refusal = crate::live::ErrorMatch::code("invalid_request");
    policy.survivable.push(refusal);
    let machine = GptLive::new(setup(false)).with_error_policy(policy);
    let mut peer = ready_with(machine);
    let mics = |peer: &mut Bench<GptLive>| {
        peer.media(LiveMedia::Audio(vec![0; 960].into()));
        let sent = peer.sent();
        let mic = |f: &&Value| text(f, "/type") == "session.input_audio.append";
        sent.iter().filter(mic).count()
    };
    assert_eq!(mics(&mut peer), 1, "control: an open session sends it");
    let close = peer.native(GptLiveControl::CloseWithReceipt);
    assert_eq!(mics(&mut peer), 1, "a pending close holds it");
    peer.read([
        json!({"type":"error","client_event_id":format!("c-{close}"),
        "error":{"code":"invalid_request"}}),
    ]);
    assert_eq!(mics(&mut peer), 1, "a refused close must not reopen it");
}

const TICK: Duration = Duration::from_millis(100);

/// A session whose input track keeps wall time, filling it with silence.
fn on_a_steady_track(utterances: Utterances) -> Bench<GptLive> {
    let input = InputTrack::wall_time(AudioFormat::PCM_16K, TICK, TICK, true);
    let machine = GptLive::new(setup(false))
        .with_input_track(input)
        .expect("supported codec")
        .with_reply_boundary(ReplyBoundary {
            substantive_after: Some(Duration::ZERO),
            ..ReplyBoundary::default()
        });
    ready_with(machine.with_utterances(utterances))
}

fn pass(bench: &mut Bench<GptLive>, ticks: u32) {
    for _ in 0..ticks {
        bench.clock.advance(TICK);
        let _ = bench.turn();
        bench.drain();
    }
}

fn mark(bench: &mut Bench<GptLive>, activity: Activity) {
    bench.media(LiveMedia::Activity(activity));
}

fn caption(bench: &mut Bench<GptLive>, words: &str) -> Vec<String> {
    bench.read([json!({"type":"session.input_transcript.delta","delta":words})]);
    let heard = |event| match event {
        LiveEvent::Heard { text, .. } => Some(text),
        _ => None,
    };
    bench.told().into_iter().filter_map(heard).collect()
}

fn ended(bench: &mut Bench<GptLive>) -> bool {
    let told = bench.told();
    told.iter()
        .any(|event| matches!(event, LiveEvent::PersonSaid { .. }))
}

fn heard_within_a_second() -> Utterances {
    Utterances {
        admission: CaptionAdmission::Heard {
            after_end: Duration::from_secs(1),
        },
        ..Utterances::default()
    }
}

/// The person says nothing, so only the silence that fills the track moves it.
#[test]
fn silence_takes_a_caption_out_of_reach_of_the_last_speech() {
    let mut bench = on_a_steady_track(heard_within_a_second());
    mark(&mut bench, Activity::Started);
    mark(&mut bench, Activity::Ended);
    pass(&mut bench, 10);
    assert_eq!(
        bench.session.machine().input_track_position().as_duration(),
        TICK * 10
    );
    assert_eq!(caption(&mut bench, "late"), ["late"]);
    pass(&mut bench, 1);
    assert!(caption(&mut bench, "nobody").is_empty());
}

/// A detector that is behind cannot say that nobody spoke.
#[test]
fn a_detector_that_lags_drops_no_caption_until_it_has_caught_up() {
    let mut bench = on_a_steady_track(heard_within_a_second());
    mark(&mut bench, Activity::Ended);
    pass(&mut bench, 11);
    mark(&mut bench, Activity::Lagging { behind: TICK });
    assert_eq!(caption(&mut bench, "behind"), ["behind"]);
    let behind = Duration::ZERO;
    mark(&mut bench, Activity::Lagging { behind });
    assert!(caption(&mut bench, "nobody").is_empty());
}

/// The provider has not heard the end of what is still queued for it.
#[test]
fn a_mark_waits_for_the_audio_before_it_to_be_sent() {
    let mut bench = on_a_steady_track(Utterances::default());
    mark(&mut bench, Activity::Started);
    bench.media(LiveMedia::Audio(vec![1; 3_200 * 10].into()));
    mark(&mut bench, Activity::Ended);
    caption(&mut bench, "my phone");
    pass(&mut bench, 17);
    assert!(!ended(&mut bench), "sent 700 ms ago");
    pass(&mut bench, 1);
    assert!(ended(&mut bench));
    // Speech that begins again while audio is queued ends nothing yet either.
    bench.media(LiveMedia::Audio(vec![1; 3_200 * 5].into()));
    caption(&mut bench, "is lost");
    mark(&mut bench, Activity::Started);
    assert!(!ended(&mut bench));
    pass(&mut bench, 5);
    assert!(ended(&mut bench));
}

/// A mark that closes nothing does not hold back the one behind it, on a track
/// that sends nothing more.
#[test]
fn every_mark_the_track_passed_is_applied_at_once() {
    let input = InputTrack::wall_time(AudioFormat::PCM_16K, TICK, TICK, false);
    let machine = GptLive::new(setup(false))
        .with_input_track(input)
        .expect("supported codec");
    let mut bench = ready_with(machine.with_utterances(Utterances::default()));
    bench.media(LiveMedia::Audio(vec![1; 3_200].into()));
    mark(&mut bench, Activity::Started);
    mark(&mut bench, Activity::Ended);
    pass(&mut bench, 1);
    caption(&mut bench, "hello");
    pass(&mut bench, 7);
    assert!(!ended(&mut bench));
    pass(&mut bench, 1);
    assert!(ended(&mut bench));
}

/// Audio that found no room moves the track on, past a mark that waited.
#[test]
fn a_caption_is_judged_by_every_mark_the_track_passed() {
    let input = InputTrack::wall_time(AudioFormat::PCM_16K, TICK, TICK, true);
    let machine = GptLive::new(setup(false))
        .with_input_track(input.with_capacity_bytes(6_400))
        .expect("supported codec");
    let mut bench = ready_with(machine.with_utterances(Utterances {
        admission: CaptionAdmission::Heard { after_end: TICK },
        ..Utterances::default()
    }));
    mark(&mut bench, Activity::Started);
    mark(&mut bench, Activity::Ended);
    pass(&mut bench, 5);
    assert!(caption(&mut bench, "ghost").is_empty());
    bench.media(LiveMedia::Audio(vec![1; 6_400].into()));
    mark(&mut bench, Activity::Started);
    assert!(caption(&mut bench, "early").is_empty());
    bench.media(LiveMedia::Audio(vec![1; 6_400].into()));
    assert_eq!(caption(&mut bench, "hello"), ["hello"]);
}

/// The observer learns why a caption was taken. A detector that stops before it
/// marked anything has marked nothing.
#[test]
fn the_reason_a_caption_is_admitted_names_the_state_of_the_detector() {
    use crate::live::{LinkObservation, LinkObserver};
    #[derive(Default)]
    struct Reasons(std::sync::Mutex<Vec<String>>);
    impl LinkObserver for Reasons {
        fn observe(&self, observation: LinkObservation<'_>) {
            if let LinkObservation::Decision {
                kind: "caption_admission",
                detail,
            } = observation
            {
                let reason = crate::live::text(detail, "/reason").to_owned();
                self.0.lock().expect("unpoisoned").push(reason);
            }
        }
    }
    let mut bench = on_a_steady_track(Utterances {
        admission: CaptionAdmission::Heard { after_end: TICK },
        ..Utterances::default()
    });
    let reasons = std::sync::Arc::new(Reasons::default());
    bench.session = bench.session.with_observer(reasons.clone());
    for activity in [
        Activity::Stopped,
        Activity::Started,
        Activity::Ended,
        Activity::Stopped,
    ] {
        mark(&mut bench, activity);
        assert_eq!(caption(&mut bench, "word"), ["word"]);
    }
    assert_eq!(
        *reasons.0.lock().expect("unpoisoned"),
        ["unmarked", "speaking", "within_grace", "detector_stopped"]
    );
}

/// An app may still speak, mark, ask and close before it reads that the session
/// is over. Nothing of that is sent, and only a command that waits for a word is
/// answered.
#[test]
fn nothing_an_app_asks_after_the_end_is_sent_or_told() {
    let machine = GptLive::new(setup(false))
        .with_utterances(Utterances {
            unheard: true,
            ..Utterances::default()
        })
        .with_close_wait(Duration::ZERO);
    let mut bench = ready_with(machine);
    bench.read([json!({"type": "session.closed", "reason": "expired"})]);
    assert!(matches!(bench.told().last(), Some(LiveEvent::Ended(_))));
    let sent = bench.sent().len();
    mark(&mut bench, Activity::Started);
    mark(&mut bench, Activity::Ended);
    bench.media(LiveMedia::Audio(vec![1; 4_800].into()));
    bench.media(LiveMedia::Track(vec![1; 4_800].into()));
    bench.control(LiveControl::Close);
    let late = [GptLiveControl::CloseWithReceipt, GptLiveControl::Describe];
    let late = late.map(|command| bench.native(command));
    bench.clock.advance(Duration::from_secs(2));
    let end = bench.turn();
    assert!(
        !matches!(end, std::task::Poll::Ready(Err(_))),
        "a close that never went out cannot time out: {end:?}"
    );
    let told = bench.told();
    let refused = told.iter().map(|event| match event {
        LiveEvent::Refused { command, error } => Some((*command, error.clone())),
        _ => None,
    });
    let refused: Vec<_> = refused.collect();
    assert_eq!(refused, late.map(|id| Some((id, LiveError::NotReady))));
    assert_eq!(bench.sent().len(), sent);
}

/// An app that stores the turn before it plays the answer needs them in that order.
#[test]
fn what_the_person_said_comes_before_the_sound_that_answers_it() {
    let mut bench = on_a_steady_track(Utterances::default());
    caption(&mut bench, "hello");
    bench.read(stream(1, true));
    let told = bench.told();
    let said = told
        .iter()
        .position(|event| matches!(event, LiveEvent::PersonSaid { .. }));
    let sound = told
        .iter()
        .position(|event| matches!(event, LiveEvent::Audio(_)));
    assert!(
        said.is_some() && said < sound,
        "said at {said:?}, sound at {sound:?}"
    );
}

/// An app's own rule decides what a caption shows and what counts as speech,
/// and never sees what nobody said.
#[test]
fn an_apps_own_filter_reads_only_admitted_captions() {
    struct Notes(Vec<String>);
    impl FilterTranscript for Notes {
        fn filter(&mut self, fragment: &str) -> FilteredFragment {
            self.0.push(fragment.to_owned());
            FilteredFragment {
                text: self.0.join("|"),
                spoken: !fragment.starts_with('('),
                ..FilteredFragment::default()
            }
        }
    }
    let machine = GptLive::new(setup(false))
        .with_input_track(InputTrack::wall_time(
            AudioFormat::PCM_16K,
            TICK,
            TICK,
            true,
        ))
        .expect("supported codec")
        .with_reply_boundary(ReplyBoundary {
            cut_on_caption: true,
            ..ReplyBoundary::default()
        })
        .with_utterances(heard_within_a_second())
        .with_input_transcript_filter(Notes(Vec::new()));
    let mut bench = ready_with(machine);
    mark(&mut bench, Activity::Ended);
    bench.read(stream(1, true));
    assert_eq!(caption(&mut bench, "(coughs"), ["(coughs"]);
    assert_eq!(bench.session.machine().replies.open(), Some(1));
    // The cough came 300 ms after the end, and the quiet starts again from it.
    pass(&mut bench, 11);
    assert!(caption(&mut bench, "nobody").is_empty());
    mark(&mut bench, Activity::Started);
    assert_eq!(caption(&mut bench, "wait"), ["(coughs|wait"]);
    bench.read(stream(1, true));
    assert_eq!(bench.session.machine().held(), 1, "words cut the reply");
}

/// A cough after the end of speech may precede more words.
#[test]
fn a_caption_without_words_restarts_the_quiet_and_opens_no_utterance() {
    let mut bench = on_a_steady_track(Utterances {
        unheard: true,
        ..Utterances::default()
    });
    caption(&mut bench, "...");
    pass(&mut bench, 20);
    assert!(!ended(&mut bench), "nobody spoke");
    mark(&mut bench, Activity::Started);
    mark(&mut bench, Activity::Ended);
    pass(&mut bench, 6);
    caption(&mut bench, "...");
    pass(&mut bench, 7);
    assert!(!ended(&mut bench), "700 ms after it");
    pass(&mut bench, 1);
    assert!(ended(&mut bench));
}

/// The provider does not know of the cut, so one quiet frame inside what it
/// goes on saying, or more of the person's words, begins no reply.
#[test]
fn a_cut_reply_can_pause_without_becoming_the_next_one() {
    for (cut_ends_after, held) in [(TICK * 5, true), (Duration::ZERO, false)] {
        let machine = GptLive::new(setup(false)).with_reply_boundary(ReplyBoundary {
            cut_on_caption: true,
            cut_ends_after,
            ..ReplyBoundary::default()
        });
        let mut bench = ready_with(machine);
        bench.read(stream(1, true));
        caption(&mut bench, "wait");
        caption(&mut bench, "please");
        bench.read(stream(1, true));
        bench.read(stream(1, false));
        bench.read(stream(1, true));
        assert_eq!(bench.session.machine().held() > 0, held);
        bench.read(stream(5, false));
        let _ = bench.told();
        bench.read(stream(1, true));
        let told = bench.told();
        assert!(
            told.iter()
                .any(|event| matches!(event, LiveEvent::Audio(_)))
        );
    }
}

/// The provider begins to answer over the last word of a question and
/// transcribes that word later: it is neither a barge-in nor a next question.
/// The times are of a recorded call.
#[test]
fn a_late_word_of_the_question_ends_no_reply() {
    let heard = |from: u64, word: &str| json!({"type": "session.input_transcript.delta", "start_ms": from, "end_ms": from + 200, "delta": word});
    let said = |from: u64, word: &str| json!({"type": "session.output_transcript.delta", "start_ms": from, "end_ms": from + 200, "delta": word});
    for by_caption in [false, true] {
        let machine = GptLive::new(setup(false)).with_reply_boundary(ReplyBoundary {
            cut_on_caption: by_caption,
            ..ReplyBoundary::default()
        });
        let mut bench = ready_with(machine);
        // The reply can sound before its own first word is transcribed.
        bench.read([heard(3400, " the")]);
        bench.read(stream(1, true));
        if !by_caption {
            let played = Duration::ZERO;
            bench.control(LiveControl::Cut { reply: 1, played });
        }
        bench.read([heard(3800, " sea"), said(3800, " Long")]);
        // It pauses for a frame, as in the middle of a sentence.
        bench.read(stream(1, true));
        bench.read(stream(1, false));
        bench.read(stream(1, true));
        let machine = bench.session.machine();
        assert_eq!(machine.replies.open(), Some(1));
        assert_eq!(machine.replies.is_cut(1), !by_caption);
        // These words are the person's next ones, and the answer needs no silence.
        bench.read([heard(6800, " What's")]);
        bench.read(stream(1, true));
        if by_caption {
            assert!(bench.session.machine().replies.is_cut(1));
        } else {
            assert_eq!(bench.session.machine().replies.open(), Some(2));
        }
    }
}

/// Work that is held for the backend must end however its response does.
#[test]
fn each_way_a_backend_response_ends_is_an_end() {
    for end in ["completed", "failed", "incomplete", "cancelled"] {
        let mut bench = holding_backend();
        let _ = bench.told();
        let kind = format!("response.{end}");
        let event = json!({"type": kind, "response": {"id": "r", "output": []}});
        bench.read([
            json!({"type": "session.delegation.created",
                "delegation": {"id": "work", "target": "responses", "response_id": "r"}}),
            json!({"type": "response.event", "event": event}),
        ]);
        let told = bench.told();
        let ended = |event: &LiveEvent<GptLiveEvent>| {
            matches!(event, LiveEvent::Native(GptLiveEvent::Backend {
                response: Some(id), event: BackendEvent::Lifecycle { kind: told, .. }, ..
            }) if id == "r" && *told == kind)
        };
        assert!(told.iter().any(ended), "{told:?}");
        let machine = bench.session.machine();
        assert!(machine.pending_backend_delegations.is_empty(), "{end}");
    }
}

/// The provider ended the session, and the silence that fills the track must
/// not go out on the link that is closing: that would turn a clean end into a
/// failed one.
#[test]
fn a_track_that_fills_silence_stops_when_the_session_is_over() {
    for asked in [false, true] {
        let mut bench = on_a_steady_track(Utterances::default());
        pass(&mut bench, 3);
        if asked {
            bench.native(GptLiveControl::CloseWithReceipt);
        }
        let sent = bench.sent().len();
        bench.read([json!({"type": "session.closed", "reason": "close_requested"})]);
        bench.media(LiveMedia::Audio(vec![1; 3_200].into()));
        let ends = std::iter::repeat_with(|| {
            bench.clock.advance(TICK);
            bench.turn()
        });
        let end = ends.take(20).find(|turn| {
            !matches!(
                turn,
                std::task::Poll::Pending | std::task::Poll::Ready(Ok(ControlFlow::Continue(())))
            )
        });
        assert!(
            !matches!(end, Some(std::task::Poll::Ready(Err(_)))),
            "{asked}: {end:?}"
        );
        assert_eq!(bench.sent().len(), sent, "{asked}: nothing follows the end");
    }
}

/// The provider refuses text without a Responses backend and ends the call
/// with that error, so one message must not reach it.
#[test]
fn text_is_refused_here_when_no_backend_can_take_it() {
    let questions = vec![crate::decision::Question::predicate(None, "Angry?")];
    let model = "gpt-6-luna".to_owned();
    for delegation in [
        Delegation::None,
        Delegation::Client,
        Delegation::Decisions { model, questions },
    ] {
        let mut bench = ready_with(GptLive::new(setup(false)).with_delegation(delegation));
        let sent = bench.sent().len();
        let text = bench.control(LiveControl::Text("hello".into()));
        let run = bench.native(GptLiveControl::RunBackend);
        let told = bench.told();
        for command in [text, run] {
            assert!(told.iter().any(|event| matches!(event, LiveEvent::Refused {
                command: refused, error: LiveError::Unsupported(_)
            } if *refused == command)));
        }
        assert_eq!(bench.sent().len(), sent);
    }
}

/// It answers sound with sound, so what it owes is told by what it was sent.
#[test]
fn a_provider_that_answers_sound_with_nothing_ends_the_session() {
    let limit = Duration::from_secs(5);
    let short = limit - Duration::from_millis(1);
    let open = |machine: GptLive| {
        let mut bench = Bench::open(machine);
        bench.read([json!({"type":"session.started","session":{"id":"s","model":"gpt-live-1"}})]);
        bench
    };
    let sound = || LiveMedia::Audio(vec![0; 4_800].into());
    let lives = |bench: &mut Bench<GptLive>, wait: Duration| {
        bench.clock.advance(wait);
        let turn = bench.turn();
        assert!(!matches!(turn, std::task::Poll::Ready(Err(_))), "{turn:?}");
    };
    let mut bench = open(GptLive::new(setup(false)).with_silent_timeout(limit));
    lives(&mut bench, limit * 9);
    bench.media(sound());
    lives(&mut bench, short);
    bench.read([json!({"type":"session.output_audio.delta","delta":""})]);
    lives(&mut bench, limit * 9);
    bench.media(sound());
    lives(&mut bench, short);
    bench.media(sound());
    bench.clock.advance(Duration::from_millis(1));
    let turn = bench.turn();
    let stalled =
        matches!(&turn, std::task::Poll::Ready(Err(ProviderError::Stalled(at))) if *at == limit);
    assert!(stalled, "{turn:?}");

    let mut bench = open(GptLive::new(setup(false)));
    bench.media(sound());
    lives(&mut bench, limit * 99);
}

/// The provider drops a result that comes while the person speaks. The app that marks
/// their speech has it wait for the answer to them.
#[test]
fn a_result_waits_for_the_answer_where_the_app_marks_speech() {
    let delegated =
        || json!({"type":"session.delegation.created","delegation":{"id":"d1","target":"client"}});
    let frames = |byte: u8, count: usize| {
        (0..count).map(move |_| {
            let sound = encode(&[byte; 4_800]);
            json!({"type":"session.output_audio.delta","delta":sound})
        })
    };
    let given = |bench: &Bench<GptLive>| {
        let sent = bench.sent();
        let of = |frame: &&Value| text(frame, "/type") == "session.commentary.append";
        sent.iter().filter(of).count()
    };
    let pass = |bench: &mut Bench<GptLive>, time: u64| {
        bench.clock.advance(Duration::from_secs(time));
        let _turned = bench.turn();
    };
    let called = |marks: &[Activity]| {
        let mut bench = ready();
        bench.read([delegated()]);
        for activity in marks {
            mark(&mut bench, *activity);
        }
        bench.control(tool_result(1, "d1", "18"));
        bench
    };
    assert_eq!(given(&called(&[])), 1, "nobody marks anything");
    let mut bench = called(&[Activity::Started]);
    let told = bench.told();
    let ended = |event: &LiveEvent<GptLiveEvent>| matches!(event, LiveEvent::ToolCallEnded { .. });
    assert!(!told.iter().any(ended), "{told:?}");
    assert_unknown_result(&mut bench, 1, "d1", "19");
    // What it still says over them answers nothing.
    bench.read(frames(1, 2).chain(frames(0, 6)));
    assert_eq!(given(&bench), 0);
    mark(&mut bench, Activity::Ended);
    // It breathes, and then it answers.
    bench.read(frames(1, 1).chain(frames(0, 9)));
    assert_eq!(given(&bench), 0, "a breath is no answer");
    bench.read([json!({"type":"session.output_transcript.delta","delta":"Paris"})]);
    bench.read(
        frames(1, 2)
            .chain(frames(0, 3))
            .chain(frames(1, 2))
            .chain(frames(0, 4)),
    );
    assert_eq!(given(&bench), 0, "it has not paused for long");
    bench.read(frames(0, 1));
    assert_eq!(given(&bench), 1);
    let told = bench.told();
    assert_eq!(told.iter().filter(|event| ended(event)).count(), 1);
    pass(&mut bench, 60);
    let late = |event: &LiveEvent<GptLiveEvent>| matches!(event, LiveEvent::Refused { .. });
    assert!(!bench.told().iter().any(late), "its receipt is in no hurry");

    // Nobody spoke since the call: it goes at once, whatever the model goes on to say.
    let mut bench = ready();
    mark(&mut bench, Activity::Started);
    mark(&mut bench, Activity::Ended);
    bench.read([delegated()]);
    bench.read(frames(1, 9));
    bench.control(tool_result(1, "d1", "18"));
    assert_eq!(given(&bench), 1);

    // Nothing answers a cough, and a detector that died vouches for nothing.
    let mut bench = called(&[Activity::Started, Activity::Ended]);
    pass(&mut bench, 4);
    assert_eq!(given(&bench), 0);
    pass(&mut bench, 1);
    assert_eq!(given(&bench), 1);
    let mut bench = called(&[Activity::Started]);
    mark(&mut bench, Activity::Stopped);
    assert_eq!(given(&bench), 1);

    // Speech longer than 30 seconds still holds a result; a lost stop still releases it.
    let mut bench = called(&[Activity::Started]);
    pass(&mut bench, 45);
    assert_eq!(given(&bench), 0);
    pass(&mut bench, 75);
    assert_eq!(given(&bench), 1);
}
