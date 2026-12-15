use super::*;
use crate::completion::ToolDefinition;
use crate::live::CallEnd;
use crate::live::LiveError;
use crate::live::tests::{Bench, audio};

fn setup() -> LiveSetup {
    let name = "get_weather".try_into().expect("a name");
    let weather = ToolDefinition::new(name, "The weather.", json!({"type": "OBJECT"}));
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
            output: None,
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

#[test]
fn the_setup_is_the_first_message_with_each_field_where_the_provider_reads_it() {
    let bench = Bench::open(GeminiLive::new(setup()));
    let sent = bench.sent();
    let message = sent.first().expect("the setup");
    let at = |pointer: &str| message.pointer(pointer).cloned().unwrap_or_default();
    assert_eq!(sent.len(), 1);
    assert_eq!(at("/setup/model"), json!("models/gemini-live"));
    assert_eq!(
        at("/setup/generationConfig/responseModalities"),
        json!(["AUDIO"])
    );
    assert_eq!(
        at("/setup/generationConfig/thinkingConfig/thinkingBudget"),
        json!(0),
        "the extra is merged in"
    );
    let voice = "/setup/generationConfig/speechConfig/voiceConfig/prebuiltVoiceConfig/voiceName";
    assert_eq!(at(voice), json!("Kore"));
    assert_eq!(
        at("/setup/systemInstruction/parts/0/text"),
        json!("Be brief.")
    );
    assert_eq!(
        at("/setup/tools/0/functionDeclarations/0/name"),
        json!("get_weather")
    );
    // Transcripts are asked for beside the generation settings, not inside them.
    assert_eq!(
        (
            at("/setup/inputAudioTranscription"),
            at("/setup/outputAudioTranscription")
        ),
        (json!({}), json!({}))
    );
    assert!(
        message.pointer("/setup/generationConfig/tools").is_none()
            && message.get("model").is_none()
    );

    // A request before the link opened is refused: the setup is the first message.
    let mut early = Bench::unopened(GeminiLive::new(setup()));
    let cmd = early.control(LiveControl::Text("too soon".into()));
    assert_eq!(
        early.told(),
        [LiveEvent::Refused {
            command: cmd,
            error: LiveError::NotReady,
        }]
    );
    let sent = early.sent();
    assert!(sent.len() == 1 && sent.iter().all(|sent| sent.get("setup").is_some()));
    let request = GeminiConfig::new("key").live_socket().expect("a request");
    let path = "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent";
    assert_eq!(
        request.uri().to_string(),
        format!("wss://generativelanguage.googleapis.com{path}")
    );
    assert!(
        request.headers().contains_key("x-goog-api-key"),
        "the key is a header, not a query"
    );
    // The endpoint is under the base URL's own path, and only a web base has a socket form.
    let based = |base: &str| GeminiConfig::new("key").with_base_url(base).live_socket();
    let proxied = based("http://proxy.example/gemini/").expect("a request");
    assert_eq!(
        proxied.uri().to_string(),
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
        .filter(|event| !matches!(event, LiveEvent::Audio(_)))
        .cloned()
        .collect();
    let said = LiveEvent::Said {
        reply: 1,
        item: None,
        content_index: None,
        text: "Once".into(),
        done: false,
    };
    let ended = LiveEvent::ReplyEnded {
        reply: 1,
        status: ReplyStatus::Completed,
        why: ReplyEndReason::Provider,
    };
    assert_eq!(
        order,
        [
            LiveEvent::ReplyStarted { reply: 1 },
            said,
            ended,
            LiveEvent::ReplyStarted { reply: 2 }
        ]
    );

    // The provider's own interruption ends the reply as cut; the turn's end after it ends nothing twice.
    bench.read([
        content(json!({"interrupted": true})),
        content(json!({"turnComplete": true})),
    ]);
    let cut = LiveEvent::ReplyEnded {
        reply: 2,
        status: ReplyStatus::Cut,
        why: ReplyEndReason::Cut,
    };
    assert_eq!(bench.told(), [LiveEvent::PersonStarted { item: None }, cut]);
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
    // Its words are not held back: they are the cut reply's until the turn ends.
    let said = LiveEvent::Said {
        reply: 1,
        item: None,
        content_index: None,
        text: "late".into(),
        done: false,
    };
    assert!(told.contains(&said), "{told:?}");
    assert!(told.contains(&LiveEvent::NotTruncated { reply: 1 }));
    assert!(told.contains(&LiveEvent::ReplyEnded {
        reply: 1,
        status: ReplyStatus::Cut,
        why: ReplyEndReason::Cut,
    }));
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
    let told = bench.told();
    assert_eq!(
        told.get(..3),
        Some(
            &[
                LiveEvent::ReplyStarted { reply: 1 },
                LiveEvent::ToolCall {
                    reply: 1,
                    call: "c1".into(),
                    name: "get_weather".into(),
                    arguments: r#"{"city":"Paris"}"#.into(),
                },
                LiveEvent::ToolCall {
                    reply: 1,
                    call: "c2".into(),
                    name: "get_weather".into(),
                    arguments: r#"{}"#.into(),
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
    let kind = |message: &Value| {
        let stream_end = message.pointer("/realtimeInput/audioStreamEnd").is_some();
        let key = message.as_object().and_then(|object| object.keys().next());
        if stream_end {
            "end".to_owned()
        } else {
            key.cloned().unwrap_or_default()
        }
    };
    let kinds: Vec<_> = sent
        .get(before..)
        .unwrap_or_default()
        .iter()
        .map(kind)
        .collect();
    // The result first; the end of the stream after the audio it ends.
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
    let answered = sent
        .get(before)
        .and_then(|message| message.pointer("/toolResponse/functionResponses/0"));
    assert_eq!(
        answered,
        Some(&json!({"id": "c1", "name": "get_weather", "response": {"celsius": 18}}))
    );
    let audio = sent
        .get(before + 1)
        .and_then(|message| message.pointer("/realtimeInput/audio/mimeType"));
    assert_eq!(audio, Some(&json!("audio/pcm;rate=16000")));
    // A call the provider took back waits for no result.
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
                error: LiveError::UnknownCall("c2".into()),
            }
        ]
    );
    bench.control(LiveControl::Text("hi".into()));
    assert_eq!(
        bench
            .sent()
            .last()
            .and_then(|message| message.pointer("/clientContent/turns/0/parts/0/text")),
        Some(&json!("hi"))
    );
    // Microphone audio still queued when it is stale is dropped, and not before.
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
    let calls = |id: &str| json!({"toolCall": {"functionCalls": [{"id": id, "name": "get_weather", "args": {}}]}});
    let result = |reply, call: &str| LiveControl::ToolResult {
        reply,
        call: call.into(),
        output: "{}".into(),
    };
    let mut bench = ready();
    let before = bench.sent().len();
    // The provider announces a call twice, then interrupts the turn that made it.
    bench.read([
        calls("c1"),
        calls("c1"),
        content(json!({"interrupted": true})),
    ]);
    bench.control(result(1, "c1"));
    // The next turn's call is answered once, though the provider names it again after.
    bench.read([calls("c2")]);
    bench.control(result(2, "c2"));
    bench.read([calls("c2")]);
    bench.control(result(2, "c2"));
    // A turn that completed with its call unanswered takes no result either.
    bench.read([calls("c3"), content(json!({"turnComplete": true}))]);
    bench.control(result(2, "c3"));
    // A call named again after its turn begins no reply.
    bench.read([calls("c3")]);
    let told = bench.told();
    let called = |event: &&LiveEvent<GeminiLiveEvent>| matches!(event, LiveEvent::ToolCall { .. });
    assert_eq!(told.iter().filter(called).count(), 3, "{told:?}");
    let began =
        |event: &&LiveEvent<GeminiLiveEvent>| matches!(event, LiveEvent::ReplyStarted { .. });
    assert_eq!(told.iter().filter(began).count(), 2, "{told:?}");
    let unknown = |event: &LiveEvent<GeminiLiveEvent>| match event {
        LiveEvent::Refused {
            error: LiveError::UnknownCall(call),
            ..
        } => Some(call.clone()),
        _ => None,
    };
    let unknown: Vec<_> = told.iter().filter_map(unknown).collect();
    assert_eq!(unknown, ["c1", "c2", "c3"]);
    let sent = bench.sent();
    let answered = sent.get(before..).unwrap_or_default();
    let ids: Vec<_> = answered
        .iter()
        .map(|sent| text(sent, "/toolResponse/functionResponses/0/id"))
        .collect();
    assert_eq!(ids, ["c2"]);
    // Either end of a turn retires its call, and no cut before or after it brings the call back.
    for end in ["turnComplete", "interrupted"] {
        for cuts in 0..4 {
            let mut bench = ready();
            bench.read([calls("c1")]);
            let ended = vec![content(json!({(end): true}))];
            assert!(!bench.owed("c1", ended, cuts), "{end} {cuts}");
        }
    }
}

#[test]
fn setup_recovery_close_promotion_validation_and_fatal_call_draining() {
    // 1. `for_reconnect()` from `Initial` preserves unused recovery.
    let mut initial = setup();
    initial.instructions = "initial".into();
    let mut fallback = setup();
    fallback.instructions = "fallback".into();
    let machine = GeminiLive::new(initial.clone()).with_setup_recovery(fallback.clone());
    let reconnected = machine.for_reconnect();
    assert_eq!(reconnected.active_setup().instructions, "initial");
    assert!(reconnected.phase.pending_recovery().is_some());

    // 2. Close code 1007 before setupComplete promotes fallback; network drop (None) does not.
    let mut bench =
        Bench::open(GeminiLive::new(initial.clone()).with_setup_recovery(fallback.clone()));
    bench.read([json!({
        "sessionResumptionUpdate": {"newHandle": "pre-ready-poison", "resumable": true}
    })]);
    // Pre-ready resumption update must be ignored.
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
    assert!(after_1007.configured_resume().is_none());
    assert!(after_1007.phase.pending_recovery().is_none());

    // 3. Reserved `extra` fields, non-object tool args, empty backend parts, and proto duration bounds.
    for key in [
        "sessionResumption",
        "historyConfig",
        "contextWindowCompression",
    ] {
        let mut bad = setup();
        bad.extra = Some(json!({ (key): {} }));
        assert!(
            GeminiLive::validate(&bad).is_err(),
            "expected refusal for extra.{key}"
        );
    }
    let mut bad_args = setup();
    bad_args.history = vec![HistoryItem::ToolCall {
        id: "c1".into(),
        name: "fn".into(),
        arguments: json!("not-an-object"),
    }];
    assert!(GeminiLive::validate(&bad_args).is_err());

    let mut bad_backend = setup();
    bad_backend.history = vec![HistoryItem::Backend(json!({"role": "user", "parts": []}))];
    assert!(GeminiLive::validate(&bad_backend).is_err());

    assert_eq!(
        parse_proto_duration("315576000000s"),
        Some(Duration::from_secs(315_576_000_000))
    );
    assert_eq!(parse_proto_duration("315576000001s"), None);
    assert_eq!(parse_proto_duration("+5s"), None);

    // 4. Fatal post-ready error drains pending tool calls as ToolCallEnded.
    let mut bench = Bench::open(GeminiLive::new(setup()).with_options(LiveOptions {
        error_policy: crate::live::ErrorPolicy::strict(),
        ..LiveOptions::default()
    }));
    bench.read([json!({"setupComplete": {}})]);
    let _ = bench.told();
    bench.read([json!({
        "toolCall": {
            "functionCalls": [{"id": "c_pending", "name": "get_weather", "args": {}}]
        }
    })]);
    let _ = bench.told();
    bench.read([json!({
        "error": {"code": 500, "status": "INTERNAL", "message": "boom"}
    })]);
    let told = bench.told();
    assert!(
        told.iter().any(|ev| matches!(
            ev,
            LiveEvent::ToolCallEnded {call, end: CallEnd::Closed {why: CallClosed::Session(_), ..}, ..} if call == "c_pending"
        )),
        "fatal error must drain pending tool calls as ToolCallEnded: {told:?}"
    );
}

#[test]
fn a_silent_timeout_ends_an_outstanding_call_with_the_session_verdict() {
    let limit = Duration::from_secs(2);
    let mut bench = Bench::open(GeminiLive::new(setup()).with_silent_timeout(limit));
    bench.read([
        json!({"setupComplete": {}}),
        json!({"toolCall": {"functionCalls": [{"id": "a", "name": "get_weather", "args": {}}]}}),
    ]);
    assert!(
        bench
            .told()
            .iter()
            .any(|event| matches!(event, LiveEvent::ToolCall { .. }))
    );
    bench.clock.advance(limit);
    assert!(
        matches!(bench.turn(), std::task::Poll::Ready(Err(ProviderError::Stalled(wait))) if wait == limit)
    );
    assert!(
        matches!(bench.told().as_slice(), [LiveEvent::ToolCallEnded {
        call, end: CallEnd::Closed {
            why: CallClosed::Session(LiveError::Closed { code: 1006, reason }), unsent: false,
        }, ..
    }] if call == "a" && reason == "silent timeout")
    );
}
