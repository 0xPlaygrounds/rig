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

#[test]
fn manual_activity_brackets_audio_on_the_same_lane() {
    use crate::live::Activity;

    for manual in [false, true] {
        let mut config = setup();
        config.extra = Some(json!({"realtimeInputConfig": {
            "automaticActivityDetection": {"disabled": manual}
        }}));
        let mut bench = Bench::open(GeminiLive::new(config));
        bench.media(LiveMedia::Activity(Activity::Started));
        assert_eq!(bench.sent().len(), 1);
        if manual {
            assert_eq!(bench.told(), [LiveEvent::Error(LiveError::NotReady)]);
        } else {
            assert!(bench.told().is_empty());
        }
        bench.read([json!({"setupComplete": {}})]);
        let before = bench.sent().len();
        // The socket folds the audio lane onto the control lane.
        bench.link.script().blocked.push(LiveLane::Control);
        bench.media(LiveMedia::Activity(Activity::Started));
        bench.media(LiveMedia::Audio(vec![2; 320].into()));
        bench.media(LiveMedia::Activity(Activity::Ended));
        bench.media(LiveMedia::Activity(Activity::Stopped));
        bench.media(LiveMedia::EndOfSpeech);
        assert_eq!(bench.sent().len(), before);
        bench.link.script().blocked.clear();
        bench.drain();
        let sent = bench.sent();
        let inputs: Vec<_> = sent
            .iter()
            .skip(before)
            .filter_map(|frame| frame.get("realtimeInput"))
            .collect();
        if manual {
            assert_eq!(inputs.len(), 3);
            assert_eq!(inputs.first().copied(), Some(&json!({"activityStart": {}})));
            assert!(
                inputs
                    .get(1)
                    .is_some_and(|input| input.get("audio").is_some())
            );
            assert_eq!(inputs.last().copied(), Some(&json!({"activityEnd": {}})));
        } else {
            assert_eq!(inputs.len(), 2);
            assert!(
                inputs
                    .first()
                    .is_some_and(|input| input.get("audio").is_some())
            );
            assert_eq!(
                inputs.last().copied(),
                Some(&json!({"audioStreamEnd": true}))
            );
        }
    }
}

#[test]
fn usage_survives_both_standalone_and_content_frames() {
    let mut bench = ready();
    bench.read([
        json!({"usageMetadata": {"promptTokenCount": 72, "totalTokenCount": 94,
            "thoughtsTokenCount": 12, "responseTokenCount": 10, "cachedContentTokenCount": 8}}),
        json!({"usageMetadata": {"promptTokenCount": 19, "thoughtsTokenCount": 0},
            "serverContent": {"inputTranscription": {"text": "hello"}}}),
    ]);
    let events = bench.told();
    assert!(
        matches!(events.as_slice(), [
        LiveEvent::Native(GeminiLiveEvent::Usage {
            prompt_tokens: Some(72), cached_tokens: Some(8), response_tokens: Some(10),
            thought_tokens: Some(12), total_tokens: Some(94),
        }),
        LiveEvent::Native(GeminiLiveEvent::Usage {
            prompt_tokens: Some(19), cached_tokens: None, response_tokens: None,
            thought_tokens: Some(0), total_tokens: None,
        }),
        LiveEvent::Heard { text, .. }
    ] if text == "hello"),
        "{events:?}"
    );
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
            .and_then(|m| m.pointer("/realtimeInput/text")),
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
fn a_call_takes_one_result_and_also_after_its_turn() {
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
    assert_eq!(
        unknown,
        ["c2"],
        "only the second result of a call is refused"
    );
    let sent = bench.sent();
    let ids: Vec<_> = sent
        .get(before..)
        .unwrap_or_default()
        .iter()
        .map(|s| text(s, "/toolResponse/functionResponses/0/id"))
        .collect();
    assert_eq!(ids, ["c1", "c2", "c3"]);

    for end in ["turnComplete", "interrupted"] {
        for cuts in 0..4 {
            let mut bench = ready();
            bench.read([tool_call_msg("c1")]);
            // Only a cut of the reply in progress closes its calls.
            let owed = bench.owed("c1", vec![content(json!({(end): true}))], cuts);
            assert_eq!(owed, cuts & 1 == 0, "{end} {cuts}");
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
            GeminiLive::new(LiveSetup {
                extra: Some(json!({ (key): {} })),
                ..setup()
            })
            .validate_setup()
            .is_err(),
            "extra.{key}"
        );
    }
    assert!(
        GeminiLive::new(LiveSetup {
            history: vec![HistoryItem::ToolCall {
                id: "c1".into(),
                name: "fn".into(),
                arguments: json!("not-an-object")
            }],
            ..setup()
        })
        .validate_setup()
        .is_err()
    );
    assert!(
        GeminiLive::new(LiveSetup {
            history: vec![HistoryItem::Backend(json!({"role": "user", "parts": []}))],
            ..setup()
        })
        .validate_setup()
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
        [
            LiveEvent::ToolCallEnded { call, end: CallEnd::Closed { why: CallClosed::Session(LiveError::Closed { code: 1006, reason }), unsent: false }, .. },
            LiveEvent::ReplyEnded { reply: 1, status: ReplyStatus::Cut, why: ReplyEndReason::Session },
        ]
            if call == "a" && reason == "silent timeout"
    ));
}

#[test]
fn ready_manual_activity_brackets_audio_on_the_same_lane() {
    use crate::live::Activity;

    for manual in [false, true] {
        let mut config = setup();
        config.extra = Some(json!({"realtimeInputConfig": {
            "automaticActivityDetection": {"disabled": manual}
        }}));
        let mut bench = Bench::open(GeminiLive::new(config));
        bench.read([json!({"setupComplete": {}})]);
        let before = bench.sent().len();
        // The socket folds the audio lane onto the control lane.
        bench.link.script().blocked.push(LiveLane::Control);
        bench.media(LiveMedia::Activity(Activity::Started));
        bench.media(LiveMedia::Audio(vec![2; 320].into()));
        bench.media(LiveMedia::Activity(Activity::Ended));
        bench.media(LiveMedia::Activity(Activity::Stopped));
        bench.media(LiveMedia::EndOfSpeech);
        assert_eq!(bench.sent().len(), before);
        bench.link.script().blocked.clear();
        bench.drain();
        let sent = bench.sent();
        let inputs: Vec<_> = sent
            .iter()
            .skip(before)
            .filter_map(|frame| frame.get("realtimeInput"))
            .collect();
        if manual {
            assert_eq!(inputs.len(), 3);
            assert_eq!(inputs.first().copied(), Some(&json!({"activityStart": {}})));
            assert!(
                inputs
                    .get(1)
                    .is_some_and(|input| input.get("audio").is_some())
            );
            assert_eq!(inputs.last().copied(), Some(&json!({"activityEnd": {}})));
        } else {
            assert_eq!(inputs.len(), 2);
            assert!(
                inputs
                    .first()
                    .is_some_and(|input| input.get("audio").is_some())
            );
            assert_eq!(
                inputs.last().copied(),
                Some(&json!({"audioStreamEnd": true}))
            );
        }
    }
}

#[test]
fn closure_developer_context_is_not_person_speech() {
    let mut config = setup();
    assert!(GeminiLive::new(config.clone()).validate_setup().is_ok());
    config
        .history
        .push(HistoryItem::Developer("synthetic".into()));
    assert!(GeminiLive::new(config).validate_setup().is_err());
}

#[test]
fn developer_history_rejected_on_open_and_in_setup_recovery_fallback() {
    let mut dev = setup();
    dev.history
        .push(HistoryItem::Developer("system note".into()));
    assert!(GeminiLive::new(dev.clone()).validate_setup().is_err());
    assert!(
        GeminiLive::new(setup())
            .with_setup_recovery(dev)
            .validate_setup()
            .is_err()
    );
}

#[test]
fn manual_activity_pre_ready_ended_and_setup_recovery_mode_switch() {
    use crate::live::{Activity, TrackAt};

    let manual_cfg = || {
        let mut config = setup();
        config.extra = Some(json!({"realtimeInputConfig": {
            "automaticActivityDetection": {"disabled": true}
        }}));
        config
    };

    // Pre-ready: Ended and EndedAt return NotReady; Lagging and Stopped stay silent.
    let mut pre = Bench::open(GeminiLive::new(manual_cfg()));
    pre.media(LiveMedia::Activity(Activity::Lagging {
        behind: Duration::from_millis(50),
    }));
    pre.media(LiveMedia::Activity(Activity::Stopped));
    assert!(pre.told().is_empty());
    pre.media(LiveMedia::Activity(Activity::Ended));
    pre.media(LiveMedia::Activity(Activity::EndedAt(TrackAt(
        Duration::from_millis(100),
    ))));
    assert_eq!(
        pre.told(),
        [
            LiveEvent::Error(LiveError::NotReady),
            LiveEvent::Error(LiveError::NotReady)
        ]
    );
    assert_eq!(pre.sent().len(), 1);

    // Setup recovery from manual to automatic switches active activity mode.
    let mut recovered = Bench::open(GeminiLive::new(manual_cfg()).with_setup_recovery(setup()));
    recovered.read([
        json!({"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "unsupported"}}),
        json!({"setupComplete": {}}),
    ]);
    let before = recovered.sent().len();
    recovered.media(LiveMedia::Activity(Activity::Started));
    recovered.media(LiveMedia::Audio(vec![3; 320].into()));
    recovered.media(LiveMedia::EndOfSpeech);
    let inputs: Vec<_> = recovered
        .sent()
        .into_iter()
        .skip(before)
        .filter_map(|frame| frame.get("realtimeInput").cloned())
        .collect();
    assert_eq!(inputs.len(), 2);
    assert!(inputs.first().is_some_and(|i| i.get("audio").is_some()));
    assert_eq!(inputs.get(1), Some(&json!({"audioStreamEnd": true})));
}

#[test]
fn usage_ignores_non_u64_fields_null_metadata_and_unknown_siblings_without_fabricating() {
    let mut bench = ready();
    bench.read([
        json!({
            "usageMetadata": {
                "promptTokenCount": 40,
                "cachedContentTokenCount": 1.5,
                "thoughtsTokenCount": -1,
                "totalTokenCount": "94",
                "promptTokensDetails": [{"modality": "AUDIO", "tokenCount": 40}]
            }
        }),
        json!({"usageMetadata": null}),
    ]);
    assert_eq!(
        bench.told(),
        [LiveEvent::Native(GeminiLiveEvent::Usage {
            prompt_tokens: Some(40),
            cached_tokens: None,
            response_tokens: None,
            thought_tokens: None,
            total_tokens: None,
        })]
    );
}

#[test]
fn non_resumable_progress_blocks_both_old_handles_until_a_fresh_checkpoint() {
    let mut peer = Bench::open(
        GeminiLive::new(setup())
            .with_resume("initial")
            .invalidate_on_gap(),
    );
    peer.read([
        json!({"setupComplete":{}}),
        json!({"sessionResumptionUpdate":{"newHandle":"first","resumable":true}}),
    ]);
    assert_eq!(
        peer.session.machine().for_reconnect().configured_resume(),
        Some("first")
    );
    peer.read([json!({"sessionResumptionUpdate":{"newHandle":"stale","resumable":false}})]);
    let machine = peer.session.machine();
    assert_eq!(machine.resumption_handle(), None);
    assert_eq!(machine.for_reconnect().configured_resume(), None);
    peer.read([json!({"sessionResumptionUpdate":{"resumable":true}})]);
    assert_eq!(
        peer.session.machine().for_reconnect().configured_resume(),
        None
    );
    peer.read([json!({"sessionResumptionUpdate":{"newHandle":"next","resumable":true}})]);
    assert_eq!(
        peer.session.machine().for_reconnect().configured_resume(),
        Some("next")
    );
    // The real provider leaves the false field out.
    peer.read([json!({"sessionResumptionUpdate": {}})]);
    assert_eq!(peer.session.machine().resumption_handle(), None);
    let mut kept = ready();
    kept.read([
        json!({"sessionResumptionUpdate": {"newHandle": "good", "resumable": true}}),
        json!({"sessionResumptionUpdate": {}}),
    ]);
    assert_eq!(kept.session.machine().resumption_handle(), Some("good"));
}

#[test]
fn scheduling_and_absent_identity_survive_one_ordered_response_batch() {
    let responses = [
        None,
        Some(FunctionResponseScheduling::Silent),
        Some(FunctionResponseScheduling::WhenIdle),
        Some(FunctionResponseScheduling::Interrupt),
    ]
    .map(|scheduling| FunctionResponse {
        name: "search",
        id: scheduling.map(|_| "issued"),
        response: json!({"output":true}),
        scheduling,
    });
    let body = serde_json::to_value(ToolResponse {
        function_responses: responses,
    })
    .expect("batch");
    let rows = body
        .get("functionResponses")
        .and_then(Value::as_array)
        .expect("responses");
    let [default, silent, idle, interrupt] = rows.as_slice() else {
        panic!("four results")
    };
    assert!(default.get("id").is_none() && default.get("scheduling").is_none());
    for (row, mode) in [
        (silent, "SILENT"),
        (idle, "WHEN_IDLE"),
        (interrupt, "INTERRUPT"),
    ] {
        assert_eq!(row.get("scheduling"), Some(&json!(mode)));
        assert_eq!(row.get("id"), Some(&json!("issued")));
    }
}

fn result(reply: u64, call: &str) -> LiveControl<GeminiLiveControl> {
    LiveControl::ToolResult {
        reply,
        call: call.into(),
        output: "{}".into(),
    }
}

fn answers(bench: &Bench<GeminiLive>) -> Vec<Value> {
    let sent = bench.sent();
    let answers = sent.iter().filter_map(|frame| frame.get("toolResponse"));
    answers.cloned().collect()
}

/// The provider need not name its calls. Skipped, such a call leaves the model
/// waiting for an answer that nobody knows to give.
#[test]
fn a_call_without_an_id_can_be_announced_and_answered_without_one() {
    let mut bench = Bench::open(GeminiLive::new(setup()).with_unnamed_calls());
    bench.read([json!({"setupComplete": {}})]);
    let call = json!({"name": "get_weather", "args": {"city": "Oslo"}});
    // A provider id that looks like a key of this side keeps its own answer.
    let named = json!({"id": "unnamed-1", "name": "get_weather", "args": {}});
    bench.read([
        json!({"toolCall": {"functionCalls": [named]}}),
        json!({"toolCall": {"functionCalls": [call, call]}}),
    ]);
    let told = bench.told();
    let calls = told.iter().filter_map(|event| match event {
        LiveEvent::ToolCall { reply: 1, call, .. } => Some(call.clone()),
        _ => None,
    });
    let calls: Vec<_> = calls.collect();
    let [first, second, third] = calls.as_slice() else {
        panic!("three calls: {told:?}")
    };
    assert!(first == "unnamed-1" && second != first && third != second && third != first);
    for call in &calls {
        bench.control(result(1, call));
    }
    let sent = answers(&bench);
    let rows = sent
        .iter()
        .flat_map(|answer| answer.pointer("/functionResponses"));
    let rows = rows.filter_map(Value::as_array).flatten();
    let ids: Vec<_> = rows.map(|row| row.get("id").cloned()).collect();
    assert_eq!(ids, [Some(json!("unnamed-1")), None, None]);
}

/// The provider may name a call as this side would name one that has no id, in
/// either order, in one message or two.
#[test]
fn a_call_with_an_id_is_never_taken_for_one_without() {
    let named = json!({"id": "unnamed-1", "name": "named"});
    let bare = json!({"name": "bare"});
    let one = |calls: &[&Value]| json!({"toolCall": {"functionCalls": calls}});
    for frames in [
        vec![one(&[&named, &bare])],
        vec![one(&[&bare, &named])],
        vec![one(&[&bare]), one(&[&named])],
    ] {
        for withdrawn in [false, true] {
            let mut bench = Bench::open(GeminiLive::new(setup()).with_unnamed_calls());
            bench.read([json!({"setupComplete": {}})]);
            bench.read(frames.clone());
            // A repeat of the call that has an id is no third call.
            bench.read([one(&[&named])]);
            if withdrawn {
                bench.read([json!({"toolCallCancellation": {"ids": ["unnamed-1"]}})]);
            }
            let told = bench.told();
            let calls = told.iter().filter_map(|event| match event {
                LiveEvent::ToolCall { call, name, .. } => Some((name.as_str(), call.clone())),
                _ => None,
            });
            let calls: Vec<_> = calls.collect();
            assert_eq!(calls.len(), 2, "{frames:?}: {told:?}");
            for (_, call) in &calls {
                bench.control(result(1, call));
            }
            let sent = answers(&bench);
            let row = |name: &str| {
                let rows = sent
                    .iter()
                    .filter_map(|answer| answer.pointer("/functionResponses")?.as_array())
                    .flatten();
                let mut rows = rows.filter(|row| text(row, "/name") == name);
                rows.next().map(|row| row.get("id").cloned())
            };
            let kept = (!withdrawn).then_some(Some(json!("unnamed-1")));
            assert_eq!((row("named"), row("bare")), (kept, Some(None)));
        }
    }
}

#[test]
fn a_kept_call_is_answered_after_its_turn_unless_the_provider_withdraws_it() {
    for end in ["turnComplete", "interrupted"] {
        let mut bench = Bench::open(GeminiLive::new(setup()));
        bench.read([
            json!({"setupComplete": {}}),
            tool_call_msg("c1"),
            tool_call_msg("c2"),
            content(json!({(end): true})),
            json!({"toolCallCancellation": {"ids": ["c2"]}}),
        ]);
        bench.control(result(1, "c1"));
        bench.control(result(1, "c2"));
        bench.control(result(1, "c1"));
        let told = bench.told();
        let ends = told.iter().filter_map(|event| match event {
            LiveEvent::ToolCallEnded { call, end, .. } => Some((call.as_str(), end.clone())),
            _ => None,
        });
        let withdrawn = CallEnd::Closed {
            why: CallClosed::Withdrawn,
            unsent: false,
        };
        assert_eq!(
            ends.collect::<Vec<_>>(),
            [("c2", withdrawn), ("c1", CallEnd::Queued)],
            "{end}"
        );
        assert_eq!(answers(&bench).len(), 1);
    }
    // So it is on a reconnected machine.
    let kept = GeminiLive::new(setup());
    let mut bench = Bench::open(kept.for_reconnect());
    let turn = [tool_call_msg("c1"), content(json!({"turnComplete": true}))];
    bench.read([json!({"setupComplete": {}})].into_iter().chain(turn));
    bench.control(result(1, "c1"));
    assert_eq!(answers(&bench).len(), 1);
}

/// An app may answer no call at all: that costs it the oldest ones only.
#[test]
fn calls_nobody_answers_never_end_the_session() {
    let mut bench = ready();
    let calls: Vec<_> = (1..=20).map(|n| format!("c{n}")).collect();
    for call in &calls {
        bench.read([tool_call_msg(call), content(json!({"turnComplete": true}))]);
    }
    let evicted = CallEnd::Closed {
        why: CallClosed::Evicted,
        unsent: false,
    };
    let told = bench.told();
    let closed = told.iter().filter_map(|event| match event {
        LiveEvent::ToolCallEnded { call, end, .. } => Some((call, end)),
        _ => None,
    });
    let oldest = calls.iter().take(12).map(|call| (call, &evicted));
    assert_eq!(closed.collect::<Vec<_>>(), oldest.collect::<Vec<_>>());
    bench.control(result(13, "c13"));
    assert_eq!(answers(&bench).len(), 1);
}

#[test]
fn a_reconnected_machine_keeps_every_choice_and_no_call() {
    let machine = GeminiLive::new(setup())
        .with_unnamed_calls()
        .with_turn_events()
        .with_raw_events(true)
        .with_resumption(true)
        .with_pre_roll(Duration::from_secs(1))
        .with_silent_timeout(Duration::from_secs(9))
        .invalidate_on_gap();
    let bare = json!({"toolCall": {"functionCalls": [{"name": "bare"}]}});
    let done = content(json!({"generationComplete": true}));
    let mut bench = Bench::open(machine.for_reconnect().for_reconnect());
    let silent = Duration::from_secs(9);
    assert_eq!(Machine::deadline(bench.session.machine()), Some(silent));
    let sent = bench.sent();
    assert!(sent[0].pointer("/setup/sessionResumption").is_some());
    bench.media(LiveMedia::Audio(vec![1; 64].into()));
    bench.read([json!({"setupComplete": {}})]);
    assert_eq!(bench.sent().len(), 2, "the early audio went once it could");
    let update = json!({"newHandle": "h", "resumable": true});
    bench.read([json!({"sessionResumptionUpdate": update})]);
    assert_eq!(bench.session.machine().resumption_handle(), Some("h"));
    bench.read([
        json!({"sessionResumptionUpdate": {}}),
        json!({"mystery": 1}),
        bare,
        done,
    ]);
    assert_eq!(bench.session.machine().resumption_handle(), None);
    let told = bench.told();
    let has = |wanted: fn(&LiveEvent<_>) -> bool| told.iter().any(wanted);
    assert!(has(|event| matches!(event, LiveEvent::Raw(_))));
    assert!(has(|event| matches!(event, LiveEvent::ToolCall { .. })));
    assert!(has(|event| matches!(
        event,
        LiveEvent::Native(GeminiLiveEvent::GenerationComplete)
    )));
    let again = bench.session.machine().for_reconnect();
    let mut bench = Bench::open(again);
    bench.read([json!({"setupComplete": {}})]);
    bench.control(result(1, "unnamed-1"));
    assert!(answers(&bench).is_empty(), "the call was the old session's");
}

#[test]
fn one_batch_answers_every_call_or_none() {
    let mut bench = Bench::open(GeminiLive::new(setup()).with_resume("handle"));
    bench.read([json!({"setupComplete": {}})]);
    bench.read([tool_call_msg("c1"), tool_call_msg("c2")]);
    let batch = |calls: &[(&str, Option<FunctionResponseScheduling>)]| {
        let results = calls.iter().map(|(call, scheduling)| GeminiToolResult {
            call: match *call {
                "earlier" => GeminiCall::Resumed("lookup".into()),
                call => GeminiCall::Waiting {
                    reply: 1,
                    call: call.into(),
                },
            },
            output: r#"{"ok":true}"#.into(),
            scheduling: *scheduling,
        });
        GeminiLiveControl::ToolResults(results.collect())
    };
    let silent = Some(FunctionResponseScheduling::Silent);
    for refused in [
        batch(&[]),
        batch(&[("c1", None), ("alien", None)]),
        batch(&[("c1", None), ("c1", None)]),
    ] {
        bench.native(refused);
    }
    let refused = |event: &LiveEvent<_>| matches!(event, LiveEvent::Refused { .. });
    assert_eq!(bench.told().iter().filter(|e| refused(e)).count(), 3);
    assert!(answers(&bench).is_empty());
    bench.native(batch(&[("c2", silent), ("earlier", None), ("c1", None)]));
    let ok = json!({"ok": true});
    // In the order of the calls: the model takes them so, whatever their ids say.
    let rows = json!([
        {"id": "c1", "name": "get_weather", "response": ok},
        {"id": "c2", "name": "get_weather", "response": ok, "scheduling": "SILENT"},
        {"name": "lookup", "response": ok},
    ]);
    assert_eq!(answers(&bench), [json!({"functionResponses": rows})]);

    // A session that resumed nothing never made the call: the provider would say nothing.
    let mut fresh = ready();
    fresh.native(batch(&[("earlier", None)]));
    assert_eq!(fresh.told().iter().filter(|e| refused(e)).count(), 1);
    assert!(answers(&fresh).is_empty());
}

/// A normal end is final. A link that just stopped may be resumed.
#[test]
fn a_normal_close_is_told_apart_from_a_lost_link() {
    use crate::link::{Close, Recv};
    for (code, ended) in [(Some(1000), true), (Some(1011), false), (None, false)] {
        let mut bench = Bench::open(GeminiLive::new(setup()).with_turn_events());
        if code.is_none() {
            bench = bench.lawless("a link that ends with no close frame tells no reason");
        }
        bench.read([json!({"setupComplete": {}}), tool_call_msg("c1")]);
        let close = code.map(|code| Close {
            code,
            reason: "bye".into(),
        });
        bench.link.script().inbound.push_back(Recv::Closed(close));
        let _end = bench.turn();
        let told = bench.told();
        let count = |wanted: fn(&LiveEvent<_>) -> bool| told.iter().filter(|e| wanted(e)).count();
        let normal = |e: &LiveEvent<_>| matches!(e, LiveEvent::Ended(why) if why == "bye");
        assert_eq!(count(normal), usize::from(ended), "{code:?}: {told:?}");
        assert_eq!(count(|e| matches!(e, LiveEvent::ToolCallEnded { .. })), 1);
        let at = |wanted: fn(&LiveEvent<_>) -> bool| told.iter().position(wanted);
        let call = at(|e| matches!(e, LiveEvent::ToolCallEnded { .. }));
        let end = at(|e| matches!(e, LiveEvent::Ended(_) | LiveEvent::Error(_)));
        assert!(end.is_none_or(|end| call < Some(end)), "{told:?}");
    }
}

#[test]
fn appended_history_asks_for_no_reply() {
    let mut bench = Bench::open(GeminiLive::new(setup()));
    let sent = bench.sent();
    // Gemini 3 models that are told of history take the first text that asks for
    // a reply as its end, and say nothing.
    let declared = sent.first().and_then(|s| s.pointer("/setup/historyConfig"));
    assert_eq!(declared, None);
    bench.read([json!({"setupComplete": {"sessionId": "s1"}})]);
    let ready = bench.told();
    assert!(matches!(ready.as_slice(), [LiveEvent::Ready { session: Some(id), .. }] if id == "s1"));
    bench.native(GeminiLiveControl::Append(vec![
        HistoryItem::Person("hi".into()),
        HistoryItem::Assistant("hello".into()),
    ]));
    let sent = bench.sent();
    assert_eq!(
        sent.last(),
        Some(&json!({"clientContent": {"turnComplete": false, "turns": [
            {"role": "user", "parts": [{"text": "hi"}]},
            {"role": "model", "parts": [{"text": "hello"}]}
        ]}}))
    );
    for refused in [vec![], vec![HistoryItem::Developer("no".into())]] {
        bench.native(GeminiLiveControl::Append(refused));
    }
    assert_eq!(bench.sent().len(), sent.len());
    assert_eq!(bench.told().len(), 2);
}

/// The 2.5 models take turns they did not hear, and answer as if there were none.
#[test]
fn a_model_that_forgets_turns_is_told_of_them_in_its_instructions() {
    let history = vec![
        HistoryItem::Person("My lucky number is twelve.".into()),
        HistoryItem::ToolResult {
            id: "c".into(),
            name: "save".into(),
            output: json!({"saved": true}),
        },
    ];
    for (model, forgets) in [
        ("gemini-2.5-flash-native-audio-latest", true),
        ("models/gemini-2.5-flash", true),
        (
            "projects/p/locations/l/publishers/google/models/gemini-2.5-x",
            true,
        ),
        ("gemini-3.8-live", false),
    ] {
        for resumes in [false, true] {
            let setup = LiveSetup {
                model: model.into(),
                history: history.clone(),
                ..setup()
            };
            let mut machine = GeminiLive::new(setup);
            if resumes {
                machine = machine.with_resume("handle");
            }
            let mut bench = Bench::open(machine);
            bench.read([json!({"setupComplete": {}})]);
            let sent = bench.sent();
            let first = sent.first().expect("a setup");
            let told = text(first, "/setup/systemInstruction/parts/0/text");
            assert!(told.starts_with("Be brief."), "{told}");
            let knows = told.contains("lucky number is twelve") && told.contains("saved");
            assert_eq!(knows, forgets, "{model} {resumes}: {told}");
            let turns = sent
                .iter()
                .any(|frame| frame.get("clientContent").is_some());
            assert_eq!(turns, !forgets && !resumes, "{model} {resumes}");
            let more = vec![HistoryItem::Person("hi".into())];
            bench.told();
            bench.native(GeminiLiveControl::Append(more));
            let refused = matches!(bench.told().as_slice(), [LiveEvent::Refused { .. }]);
            assert_eq!(refused, forgets, "{model} {resumes}");
        }
    }
}

#[test]
fn turn_events_report_how_a_turn_ended_even_when_it_said_nothing() {
    let end = json!({"generationComplete": true, "turnComplete": true,
        "turnCompleteReason": "MALFORMED_FUNCTION_CALL", "interactionStatus": "IN_PROGRESS",
        "waitingForInput": true, "modelTurn": {"parts": [{"text": "hm", "thought": true}]},
        "inputTranscription": {"text": "x", "finished": true}});
    let mut quiet = ready();
    quiet.read([content(end.clone())]);
    assert!(
        quiet
            .told()
            .iter()
            .all(|e| !matches!(e, LiveEvent::Native(_)))
    );

    let mut bench = Bench::open(GeminiLive::new(setup()).with_turn_events());
    bench.read([
        json!({"setupComplete": {}}),
        content(json!({"turnComplete": true})),
        content(end),
    ]);
    let told = bench.told();
    let native = told.into_iter().filter_map(|event| match event {
        LiveEvent::Native(event) => Some(event),
        _ => None,
    });
    assert_eq!(
        native.collect::<Vec<_>>(),
        [
            GeminiLiveEvent::TurnComplete {
                reason: None,
                waiting_for_input: false,
                interaction_status: None
            },
            GeminiLiveEvent::HeardFinished,
            GeminiLiveEvent::Text {
                text: "hm".into(),
                thought: true
            },
            GeminiLiveEvent::GenerationComplete,
            GeminiLiveEvent::TurnComplete {
                reason: Some("MALFORMED_FUNCTION_CALL".into()),
                waiting_for_input: true,
                interaction_status: Some("IN_PROGRESS".into())
            },
        ]
    );
}

/// A result that comes between a question and its answer is taken for part of the
/// question, and never told.
#[test]
fn a_result_waits_for_the_answer_to_what_the_person_asked_meanwhile() {
    let voice = |kind: &str| json!({"voiceActivity": {"type": kind, "audioOffset": "1s"}});
    let (starts, stops) = (|| voice("ACTIVITY_START"), || voice("ACTIVITY_END"));
    let done = || content(json!({"turnComplete": true}));
    let says = || content(json!({"outputTranscription": {"text": "Paris."}}));
    let results = |bench: &Bench<GeminiLive>| {
        let sent = bench.sent();
        let of = |frame: &&Value| frame.get("toolResponse").is_some();
        sent.iter().filter(of).count()
    };
    let called = || {
        let mut bench = ready();
        bench.read([starts(), stops(), tool_call_msg("c1"), done()]);
        bench
    };
    let pass = |bench: &mut Bench<GeminiLive>, time: Duration| {
        bench.clock.advance(time);
        let _turned = bench.turn();
    };
    let second = Duration::from_secs(1);

    let mut bench = called();
    bench.control(result(1, "c1"));
    assert_eq!(results(&bench), 1, "nobody asked anything");

    // Given while they speak, before the answer, and during it.
    for given in 0..3 {
        let mut bench = called();
        for (at, event) in [starts(), stops(), says()].into_iter().enumerate() {
            bench.read([event]);
            if at == given {
                bench.control(result(1, "c1"));
                let again = bench.control(result(1, "c1"));
                let told = bench.told();
                let error = LiveError::UnknownCall("c1".into());
                let refused = LiveEvent::Refused {
                    command: again,
                    error,
                };
                assert!(told.contains(&refused), "it is taken once: {told:?}");
            }
            assert_eq!(results(&bench), 0, "{given} {at}");
        }
        bench.read([done()]);
        assert_eq!(results(&bench), 1, "{given}");
        let told = bench.told();
        let queued = |event: &LiveEvent<GeminiLiveEvent>| {
            let end = CallEnd::Queued;
            matches!(event, LiveEvent::ToolCallEnded { end: at, .. } if *at == end)
        };
        assert_eq!(told.iter().filter(|event| queued(event)).count(), 1);
    }

    // The end of the reply they speak over does not answer them.
    let mut bench = called();
    bench.read([
        says(),
        starts(),
        content(json!({"interrupted": true})),
        done(),
    ]);
    bench.control(result(1, "c1"));
    assert_eq!(results(&bench), 0);

    // A cough gets no answer.
    let mut bench = called();
    bench.read([starts(), stops()]);
    bench.control(result(1, "c1"));
    pass(&mut bench, second * 4);
    assert_eq!(results(&bench), 0);
    pass(&mut bench, second);
    assert_eq!(results(&bench), 1);

    // A model that calls a tool waits for this side.
    let mut bench = called();
    bench.read([starts(), stops()]);
    bench.control(result(1, "c1"));
    bench.read([tool_call_msg("c2")]);
    assert_eq!(results(&bench), 1);
    bench.control(result(2, "c2"));
    assert_eq!(results(&bench), 2);

    // One the provider withdraws meanwhile is not sent.
    let mut bench = called();
    bench.read([starts(), stops()]);
    bench.control(result(1, "c1"));
    bench.read([
        json!({"toolCallCancellation": {"ids": ["c1"]}}),
        says(),
        done(),
    ]);
    assert_eq!(results(&bench), 0);
}

/// A call can cross the start of speech, and frees only a person who has stopped. No
/// recording holds such a call, so the frames are written here.
#[test]
fn a_call_made_while_the_person_speaks_lets_no_result_go() {
    let voice = |kind: &str| json!({"voiceActivity": {"type": kind}});
    let (starts, stops) = (|| voice("ACTIVITY_START"), || voice("ACTIVITY_END"));
    let done = || content(json!({"turnComplete": true}));
    let says = || content(json!({"outputTranscription": {"text": "Paris."}}));
    let pass = |bench: &mut Bench<GeminiLive>, time: u64| {
        bench.clock.advance(Duration::from_secs(time));
        let _turned = bench.turn();
    };
    let called = || {
        let mut bench = ready();
        bench.read([starts(), tool_call_msg("c1"), done()]);
        bench.control(result(1, "c1"));
        assert_eq!(answers(&bench).len(), 0, "they still speak");
        bench
    };

    // It goes once they are answered, or once nothing answers them.
    let mut bench = called();
    bench.read([stops(), says()]);
    assert_eq!(answers(&bench).len(), 0);
    bench.read([done()]);
    assert_eq!(answers(&bench).len(), 1);
    let mut bench = called();
    bench.read([stops()]);
    pass(&mut bench, 5);
    assert_eq!(answers(&bench).len(), 1);

    // A stop that is never told holds it no longer than any other.
    let mut bench = called();
    pass(&mut bench, 119);
    assert_eq!(answers(&bench).len(), 0);
    pass(&mut bench, 1);
    assert_eq!(answers(&bench).len(), 1);

    // Nor does a later call let go the result of an earlier one.
    let mut bench = ready();
    bench.read([tool_call_msg("c1"), done(), starts()]);
    bench.control(result(1, "c1"));
    bench.read([tool_call_msg("c2")]);
    assert_eq!(answers(&bench).len(), 0);
}

/// A model that is told one of two results speaks of both.
#[test]
fn the_results_of_one_replys_calls_go_together_once_each_is_given() {
    let results = |bench: &Bench<GeminiLive>| {
        let sent = bench.sent().into_iter();
        let of = |frame: Value| {
            let of = frame
                .pointer("/toolResponse/functionResponses")?
                .as_array()?
                .clone();
            Some(
                of.iter()
                    .map(|result| text(result, "/id").to_owned())
                    .collect(),
            )
        };
        sent.filter_map(of).collect::<Vec<Vec<String>>>()
    };
    let called = || {
        let mut bench = ready();
        bench.read([tool_call_msg("c1"), tool_call_msg("c2")]);
        bench
    };
    let mut bench = called();
    bench.control(result(1, "c2"));
    assert!(results(&bench).is_empty());
    bench.control(result(1, "c1"));
    assert_eq!(results(&bench), [["c1", "c2"]], "in the order of the calls");

    // One that is withdrawn is not waited for, nor one of another reply.
    let mut bench = called();
    bench.control(result(1, "c2"));
    bench.read([json!({"toolCallCancellation": {"ids": ["c1"]}})]);
    assert_eq!(results(&bench), [["c2"]]);
    let mut bench = ready();
    bench.read([tool_call_msg("c1"), content(json!({"turnComplete": true}))]);
    bench.read([tool_call_msg("c2")]);
    bench.control(result(2, "c2"));
    assert_eq!(results(&bench), [["c2"]]);

    // An app that sends a batch itself says what goes together.
    let mut bench = called();
    let result = GeminiToolResult {
        call: GeminiCall::Waiting {
            reply: 1,
            call: "c2".into(),
        },
        output: "{}".into(),
        scheduling: None,
    };
    let batch = GeminiLiveControl::ToolResults(vec![result]);
    bench.control(LiveControl::Native(batch.clone()));
    assert_eq!(results(&bench), [["c2"]]);

    // Also where it has to wait for the person.
    let voice = |kind: &str| json!({"voiceActivity": {"type": kind}});
    let done = || content(json!({"turnComplete": true}));
    let mut bench = called();
    bench.read([done(), voice("ACTIVITY_START")]);
    bench.control(LiveControl::Native(batch));
    assert!(results(&bench).is_empty());
    let says = content(json!({"outputTranscription": {"text": "Paris."}}));
    bench.read([voice("ACTIVITY_END"), says, done()]);
    assert_eq!(results(&bench), [["c2"]]);

    // A reply whose calls all have their results does not wait for another reply's.
    let mut bench = called();
    bench.control(self::result(1, "c1"));
    bench.read([done(), tool_call_msg("c3")]);
    bench.control(self::result(2, "c3"));
    assert_eq!(results(&bench), [["c3"]]);
    bench.control(self::result(1, "c2"));
    assert_eq!(results(&bench), [vec!["c3"], vec!["c1", "c2"]]);
}

/// Speech longer than 30 seconds still holds a waiting tool result until the
/// person stops and is answered, while a never-ended turn still releases it.
#[test]
fn long_speech_holds_tool_result_past_thirty_seconds() {
    let voice = |kind: &str| json!({"voiceActivity": {"type": kind}});
    let done = || content(json!({"turnComplete": true}));
    let says = || content(json!({"outputTranscription": {"text": "Twelve."}}));
    let results = |bench: &Bench<GeminiLive>| {
        bench
            .sent()
            .iter()
            .filter(|frame| frame.get("toolResponse").is_some())
            .count()
    };
    let mut bench = ready();
    bench.read([tool_call_msg("c1"), done(), voice("ACTIVITY_START")]);
    bench.control(result(1, "c1"));
    bench.clock.advance(Duration::from_secs(45));
    let _turned = bench.turn();
    assert_eq!(results(&bench), 0, "still speaking at 45s");
    bench.read([voice("ACTIVITY_END"), says(), done()]);
    assert_eq!(results(&bench), 1);

    // If the end is never told, the result still goes after the bound.
    let mut bench = ready();
    bench.read([tool_call_msg("c1"), done(), voice("ACTIVITY_START")]);
    bench.control(result(1, "c1"));
    bench.clock.advance(Duration::from_secs(120));
    let _turned = bench.turn();
    assert_eq!(results(&bench), 1);
}

/// `voiceActivity` tells the application when the provider hears speech, even
/// when no reply is being interrupted, without duplicating `interrupted`.
#[test]
fn voice_activity_emits_person_started_and_stopped() {
    let voice = |kind: &str| json!({"voiceActivity": {"type": kind}});
    let done = || content(json!({"turnComplete": true}));
    let says = || content(json!({"outputTranscription": {"text": "Got it."}}));
    let mut bench = ready();
    bench.read([tool_call_msg("c1"), done()]);
    let _ = bench.told();
    bench.read([voice("ACTIVITY_START")]);
    assert!(
        bench
            .told()
            .contains(&LiveEvent::PersonStarted { item: None })
    );
    bench.read([voice("ACTIVITY_END")]);
    assert!(bench.told().contains(&LiveEvent::PersonStopped));

    // When `interrupted` arrives during an already-reported `ACTIVITY_START`,
    // `PersonStarted` is not emitted twice.
    bench.read([says(), voice("ACTIVITY_START")]);
    let started = bench
        .told()
        .into_iter()
        .filter(|event| matches!(event, LiveEvent::PersonStarted { .. }))
        .count();
    assert_eq!(started, 1);
    bench.read([content(json!({"interrupted": true})), done()]);
    let dup = bench
        .told()
        .into_iter()
        .filter(|event| matches!(event, LiveEvent::PersonStarted { .. }))
        .count();
    assert_eq!(dup, 0);
}
