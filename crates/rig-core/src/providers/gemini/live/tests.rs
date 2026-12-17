use super::*;
use crate::completion::ToolDefinition;
use crate::live::tests::{Bench, audio};
use crate::live::{CallEnd, LiveError};

fn setup() -> LiveSetup {
    let weather = ToolDefinition::new(
        "get_weather".try_into().expect("a name"),
        "The weather.",
        json!({"type": "OBJECT"}),
    );
    LiveSetup {
        model: "gemini-live".into(),
        instructions: "Be brief.".into(),
        voice: Some("Kore".into()),
        tools: vec![weather],
        extra: Some(json!({"generationConfig": {"thinkingConfig": {"thinkingBudget": 0}}})),
        ..LiveSetup::default()
    }
}

fn ready() -> Bench<GeminiLive> {
    let mut bench = Bench::open(GeminiLive::new(setup()));
    bench.read([json!({"setupComplete": {}})]);
    assert_eq!(
        bench.told(),
        [LiveEvent::Ready {
            session: None,
            model: "models/gemini-live".into(),
            input: None,
            output: None
        }]
    );
    bench
}

fn content(content: Value) -> Value {
    json!({"serverContent": content})
}

fn sound(bytes: usize) -> Value {
    let part = json!({"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": encode(&vec![1; bytes])}});
    content(json!({"modelTurn": {"parts": [part]}}))
}

fn tool_call_msg(id: &str) -> Value {
    json!({"toolCall": {"functionCalls": [{"id": id, "name": "get_weather", "args": {}}]}})
}

fn said(reply: u64, text: &str) -> LiveEvent<GeminiLiveEvent> {
    LiveEvent::Said {
        reply,
        item: None,
        content_index: None,
        text: text.into(),
        done: false,
    }
}

fn ended(reply: u64, status: ReplyStatus, why: ReplyEndReason) -> LiveEvent<GeminiLiveEvent> {
    LiveEvent::ReplyEnded { reply, status, why }
}

#[test]
fn the_setup_is_the_first_message_with_each_field_where_the_provider_reads_it() {
    let bench = Bench::open(GeminiLive::new(setup()));
    let sent = bench.sent();
    let message = sent.first().expect("the setup");
    let at = |pointer: &str| message.pointer(pointer).cloned().unwrap_or_default();
    assert_eq!(sent.len(), 1);
    for (ptr, expected) in [
        ("/setup/model", json!("models/gemini-live")),
        (
            "/setup/generationConfig/responseModalities",
            json!(["AUDIO"]),
        ),
        (
            "/setup/generationConfig/thinkingConfig/thinkingBudget",
            json!(0),
        ),
        (
            "/setup/generationConfig/speechConfig/voiceConfig/prebuiltVoiceConfig/voiceName",
            json!("Kore"),
        ),
        ("/setup/systemInstruction/parts/0/text", json!("Be brief.")),
        (
            "/setup/tools/0/functionDeclarations/0/name",
            json!("get_weather"),
        ),
        ("/setup/inputAudioTranscription", json!({})),
        ("/setup/outputAudioTranscription", json!({})),
    ] {
        assert_eq!(at(ptr), expected, "{ptr}");
    }
    assert!(
        message.pointer("/setup/generationConfig/tools").is_none()
            && message.get("model").is_none()
    );

    let mut early = Bench::unopened(GeminiLive::new(setup()));
    let cmd = early.control(LiveControl::Text("too soon".into()));
    assert_eq!(
        early.told(),
        [LiveEvent::Refused {
            command: cmd,
            error: LiveError::NotReady
        }]
    );
    let sent = early.sent();
    assert!(sent.len() == 1 && sent.iter().all(|s| s.get("setup").is_some()));

    let request = GeminiConfig::new("key").live_socket().expect("a request");
    let path = "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent";
    assert_eq!(
        request.uri().to_string(),
        format!("wss://generativelanguage.googleapis.com{path}")
    );
    assert!(request.headers().contains_key("x-goog-api-key"));
    let based = |base: &str| GeminiConfig::new("key").with_base_url(base).live_socket();
    assert_eq!(
        based("http://proxy.example/gemini/")
            .expect("req")
            .uri()
            .to_string(),
        format!("ws://proxy.example/gemini{path}")
    );
    assert!(based("ftp://proxy.example").is_err());
}

#[test]
fn a_model_turn_is_one_reply_and_audio_after_its_end_is_the_next_replys() {
    let mut bench = ready();
    bench.read([
        sound(4_800),
        content(json!({"outputTranscription": {"text": "Once"}})),
        sound(2_400),
    ]);
    bench.read([content(json!({"turnComplete": true})), sound(4_800)]);
    let told = bench.told();
    assert_eq!(
        audio(&told),
        [(1, 0, 4_800), (1, 100, 2_400), (2, 0, 4_800)]
    );
    let order: Vec<_> = told
        .iter()
        .filter(|e| !matches!(e, LiveEvent::Audio(_)))
        .cloned()
        .collect();
    assert_eq!(
        order,
        [
            LiveEvent::ReplyStarted { reply: 1 },
            said(1, "Once"),
            ended(1, ReplyStatus::Completed, ReplyEndReason::Provider),
            LiveEvent::ReplyStarted { reply: 2 },
        ]
    );
    bench.read([
        content(json!({"interrupted": true})),
        content(json!({"turnComplete": true})),
    ]);
    assert_eq!(
        bench.told(),
        [
            LiveEvent::PersonStarted { item: None },
            ended(2, ReplyStatus::Cut, ReplyEndReason::Cut)
        ]
    );
}

#[test]
fn a_cut_holds_back_the_rest_of_the_reply_and_sends_the_provider_nothing() {
    let mut bench = ready();
    bench.read([sound(4_800)]);
    let sent = bench.sent().len();
    bench.control(LiveControl::Cut {
        reply: 1,
        played: Duration::from_millis(40),
    });
    bench.read([
        sound(4_800),
        content(json!({"outputTranscription": {"text": "late"}})),
        sound(4_800),
        content(json!({"turnComplete": true})),
        sound(960),
    ]);
    let told = bench.told();
    assert_eq!(audio(&told), [(1, 0, 4_800), (2, 0, 960)]);
    assert!(told.contains(&said(1, "late")), "{told:?}");
    assert!(told.contains(&LiveEvent::NotTruncated { reply: 1 }));
    assert!(told.contains(&ended(1, ReplyStatus::Cut, ReplyEndReason::Cut)));
    assert_eq!(
        (bench.sent().len(), bench.session.machine().held()),
        (sent, 2)
    );
}

#[test]
fn a_tool_result_names_its_call_and_is_not_held_behind_queued_microphone_audio() {
    let mut bench = ready();
    let result = |call: &str, output: &str| LiveControl::ToolResult {
        reply: 1,
        call: call.into(),
        output: output.into(),
    };
    let calls = json!([{"id": "c1", "name": "get_weather", "args": {"city": "Paris"}}, {"id": "c2", "name": "get_weather", "args": {}}]);
    bench.read([
        json!({"toolCall": {"functionCalls": calls}}),
        json!({"toolCallCancellation": {"ids": ["c2"]}}),
    ]);
    assert_eq!(
        bench.told().get(..3),
        Some(
            &[
                LiveEvent::ReplyStarted { reply: 1 },
                LiveEvent::ToolCall {
                    reply: 1,
                    call: "c1".into(),
                    name: "get_weather".into(),
                    arguments: r#"{"city":"Paris"}"#.into()
                },
                LiveEvent::ToolCall {
                    reply: 1,
                    call: "c2".into(),
                    name: "get_weather".into(),
                    arguments: r#"{}"#.into()
                },
            ][..]
        )
    );

    let before = bench.sent().len();
    bench.link.script().blocked.push(LiveLane::Control);
    (0..4).for_each(|_| bench.media(LiveMedia::Audio(vec![2; 320].into())));
    bench.media(LiveMedia::EndOfSpeech);
    bench.control(result("c1", r#"{"celsius": 18}"#));
    let c2_cmd = bench.control(result("c2", "late"));
    bench.link.script().blocked.clear();
    bench.drain();
    let sent = bench.sent();
    let kind = |m: &Value| {
        if m.pointer("/realtimeInput/audioStreamEnd").is_some() {
            "end".to_owned()
        } else {
            m.as_object()
                .and_then(|o| o.keys().next())
                .cloned()
                .unwrap_or_default()
        }
    };
    let kinds: Vec<_> = sent
        .get(before..)
        .unwrap_or_default()
        .iter()
        .map(kind)
        .collect();
    assert_eq!(
        kinds,
        [
            "toolResponse",
            "realtimeInput",
            "realtimeInput",
            "realtimeInput",
            "realtimeInput",
            "end"
        ]
    );
    assert_eq!(
        sent.get(before)
            .and_then(|m| m.pointer("/toolResponse/functionResponses/0")),
        Some(&json!({"id": "c1", "name": "get_weather", "response": {"celsius": 18}}))
    );
    assert_eq!(
        sent.get(before + 1)
            .and_then(|m| m.pointer("/realtimeInput/audio/mimeType")),
        Some(&json!("audio/pcm;rate=16000"))
    );
    assert_eq!(
        bench.told(),
        [
            LiveEvent::ToolCallEnded {
                reply: 1,
                call: "c1".into(),
                end: CallEnd::Queued
            },
            LiveEvent::Refused {
                command: c2_cmd,
                error: LiveError::UnknownCall("c2".into())
            },
        ]
    );
    bench.control(LiveControl::Text("hi".into()));
    assert_eq!(
        bench
            .sent()
            .last()
            .and_then(|m| m.pointer("/clientContent/turns/0/parts/0/text")),
        Some(&json!("hi"))
    );

    bench.link.script().blocked.push(LiveLane::Control);
    bench.media(LiveMedia::Audio(vec![2; 320].into()));
    let expired = |bench: &mut Bench<GeminiLive>, after| {
        bench.clock.advance(after);
        let _waits = bench.turn();
        bench.session.stats().expired
    };
    let fresh = expired(
        &mut bench,
        crate::live::MIC_STALE - Duration::from_millis(1),
    );
    let stale = expired(&mut bench, Duration::from_millis(1));
    assert_eq!((fresh, stale), (0, 1));
}

#[test]
fn a_call_takes_no_result_once_its_turn_was_interrupted_or_complete() {
    let result = |reply, call: &str| LiveControl::ToolResult {
        reply,
        call: call.into(),
        output: "{}".into(),
    };
    let mut bench = ready();
    let before = bench.sent().len();
    bench.read([
        tool_call_msg("c1"),
        tool_call_msg("c1"),
        content(json!({"interrupted": true})),
    ]);
    bench.control(result(1, "c1"));
    bench.read([tool_call_msg("c2")]);
    bench.control(result(2, "c2"));
    bench.read([tool_call_msg("c2")]);
    bench.control(result(2, "c2"));
    bench.read([tool_call_msg("c3"), content(json!({"turnComplete": true}))]);
    bench.control(result(2, "c3"));
    bench.read([tool_call_msg("c3")]);

    let told = bench.told();
    assert_eq!(
        told.iter()
            .filter(|e| matches!(e, LiveEvent::ToolCall { .. }))
            .count(),
        3,
        "{told:?}"
    );
    assert_eq!(
        told.iter()
            .filter(|e| matches!(e, LiveEvent::ReplyStarted { .. }))
            .count(),
        2,
        "{told:?}"
    );
    let unknown: Vec<_> = told
        .iter()
        .filter_map(|e| match e {
            LiveEvent::Refused {
                error: LiveError::UnknownCall(c),
                ..
            } => Some(c.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(unknown, ["c1", "c2", "c3"]);
    let sent = bench.sent();
    let ids: Vec<_> = sent
        .get(before..)
        .unwrap_or_default()
        .iter()
        .map(|s| text(s, "/toolResponse/functionResponses/0/id"))
        .collect();
    assert_eq!(ids, ["c2"]);

    for end in ["turnComplete", "interrupted"] {
        for cuts in 0..4 {
            let mut bench = ready();
            bench.read([tool_call_msg("c1")]);
            assert!(
                !bench.owed("c1", vec![content(json!({(end): true}))], cuts),
                "{end} {cuts}"
            );
        }
    }
}

#[test]
fn setup_recovery_close_promotion_validation_and_fatal_call_draining() {
    let initial = LiveSetup {
        instructions: "initial".into(),
        ..setup()
    };
    let fallback = LiveSetup {
        instructions: "fallback".into(),
        ..setup()
    };
    let reconnected = GeminiLive::new(initial.clone())
        .with_setup_recovery(fallback.clone())
        .for_reconnect();
    assert_eq!(reconnected.active_setup().instructions, "initial");
    assert!(reconnected.phase.pending_recovery().is_some());

    let mut bench = Bench::open(GeminiLive::new(initial).with_setup_recovery(fallback));
    bench.read([
        json!({"sessionResumptionUpdate": {"newHandle": "pre-ready-poison", "resumable": true}}),
    ]);
    assert!(bench.session.machine().resumption_handle().is_none());
    bench
        .link
        .script()
        .inbound
        .push_back(crate::link::Recv::Closed(Some(crate::link::Close::new(
            1007,
            "invalid setup",
        ))));
    let _ = bench.turn();
    let after_1007 = bench.session.machine().for_reconnect();
    assert_eq!(after_1007.active_setup().instructions, "fallback");
    assert!(
        after_1007.configured_resume().is_none() && after_1007.phase.pending_recovery().is_none()
    );

    for key in [
        "sessionResumption",
        "historyConfig",
        "contextWindowCompression",
    ] {
        assert!(
            GeminiLive::validate(&LiveSetup {
                extra: Some(json!({ (key): {} })),
                ..setup()
            })
            .is_err(),
            "extra.{key}"
        );
    }
    assert!(
        GeminiLive::validate(&LiveSetup {
            history: vec![HistoryItem::ToolCall {
                id: "c1".into(),
                name: "fn".into(),
                arguments: json!("not-an-object")
            }],
            ..setup()
        })
        .is_err()
    );
    assert!(
        GeminiLive::validate(&LiveSetup {
            history: vec![HistoryItem::Backend(json!({"role": "user", "parts": []}))],
            ..setup()
        })
        .is_err()
    );
    assert_eq!(
        parse_proto_duration("315576000000s"),
        Some(Duration::from_secs(315_576_000_000))
    );
    assert_eq!(
        (
            parse_proto_duration("315576000001s"),
            parse_proto_duration("+5s")
        ),
        (None, None)
    );

    let mut bench = Bench::open(GeminiLive::new(setup()).with_options(LiveOptions {
        error_policy: crate::live::ErrorPolicy::strict(),
        ..LiveOptions::default()
    }));
    bench.read([json!({"setupComplete": {}}), tool_call_msg("c_pending")]);
    let _ = bench.told();
    bench.read([json!({"error": {"code": 500, "status": "INTERNAL", "message": "boom"}})]);
    let told = bench.told();
    assert!(
        told.iter().any(|ev| matches!(
            ev,
            LiveEvent::ToolCallEnded { call, end: CallEnd::Closed { why: CallClosed::Session(_), .. }, .. } if call == "c_pending"
        )),
        "fatal error must drain pending tool calls: {told:?}"
    );
}

#[test]
fn a_silent_timeout_ends_an_outstanding_call_with_the_session_verdict() {
    let limit = Duration::from_secs(2);
    let mut bench = Bench::open(GeminiLive::new(setup()).with_silent_timeout(limit));
    bench.read([json!({"setupComplete": {}}), tool_call_msg("a")]);
    assert!(
        bench
            .told()
            .iter()
            .any(|e| matches!(e, LiveEvent::ToolCall { .. }))
    );
    bench.clock.advance(limit);
    assert!(
        matches!(bench.turn(), std::task::Poll::Ready(Err(ProviderError::Stalled(w))) if w == limit)
    );
    assert!(matches!(
        bench.told().as_slice(),
        [LiveEvent::ToolCallEnded { call, end: CallEnd::Closed { why: CallClosed::Session(LiveError::Closed { code: 1006, reason }), unsent: false }, .. }]
            if call == "a" && reason == "silent timeout"
    ));
}
