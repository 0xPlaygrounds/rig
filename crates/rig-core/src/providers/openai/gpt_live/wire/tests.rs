use super::*;

#[test]
fn transport_failure_takes_usable_nested_fields_else_the_outer_ones() {
    for (error, code, message) in [
        (json!({"code": "in", "message": "in text"}), "in", "in text"),
        (json!({"code": "", "message": 5}), "out", "out text"),
        (json!({"code": 7, "message": ""}), "out", "out text"),
    ] {
        let text = json!({"type": "transport.failed", "code": "out", "message": "out text"});
        let text = merged(text, Some(json!({"error": error}))).to_string();
        let frame = serde_json::from_str::<GptLiveFrame<'_>>(&text);
        let failed = TransportEvent::Failed {
            code: Some(code.into()),
            message: message.into(),
        };
        let decoded = frame.ok().as_ref().and_then(decode_transport_event);
        assert_eq!(decoded, Some(failed));
    }
}

#[test]
fn tool_history_diagnostics_keep_their_order_and_tiers_their_names() {
    let call = |name: &str, arguments: Value| HistoryItem::ToolCall {
        id: "c".into(),
        name: name.into(),
        arguments,
    };
    let result = |id: &str, name: &str| HistoryItem::ToolResult {
        id: id.into(),
        name: name.into(),
        output: json!("ok"),
    };
    let (backend, blank, args) = ("Delegation::Responses", "non-empty", "JSON object");
    let responses = Delegation::responses(ResponsesBackend::new("gpt-5"));
    for (item, delegation, said) in [
        (result("", " "), Delegation::default(), Some(backend)),
        (call(" ", json!(1)), responses.clone(), Some(blank)),
        (result("c", " "), responses.clone(), Some(blank)),
        (call("t", json!(1)), responses.clone(), Some(args)),
        (result("c", "t"), responses.clone(), None),
    ] {
        let setup = LiveSetup {
            model: "m".into(),
            history: vec![item],
            ..LiveSetup::default()
        };
        let config = GptConfig {
            delegation: delegation.into(),
            ..GptConfig::default()
        };
        let reason =
            startup_session::<crate::live::LiveSocket>(&setup, &config, AudioFormat::PCM_24K);
        let reason = reason.err().map(|e| e.reason);
        let named = reason.map(|r| said.is_some_and(|s| r.contains(s)));
        assert_eq!(named, said.map(|_| true));
    }
    use crate::completion::ServiceTier as Tier;
    let tiers = [Tier::Auto, Tier::Default, Tier::Flex, Tier::Priority];
    let names = ["auto", "default", "flex", "priority"];
    for (tier, name) in tiers.into_iter().zip(names) {
        let patch = SessionPatch {
            service_tier: Patch::Set(tier),
            ..SessionPatch::default()
        };
        let patched = encode_session_patch(&GptConfig::default(), &patch).ok();
        let patched =
            patched.and_then(|v| v.pointer("/delegation/responses/service_tier").cloned());
        assert_eq!(patched, Some(json!(name)));
    }
}

#[test]
fn only_clearing_both_reasoning_fields_clears_the_whole_object() {
    use Patch::{Clear, Keep, Set};

    for (reasoning, reasoning_summary, expected) in [
        (Keep, Keep, None),
        (Clear, Clear, Some(Value::Null)),
        (Keep, Clear, Some(json!({"summary": null}))),
        (
            Set(Reasoning::Off),
            Clear,
            Some(json!({"effort": "none", "summary": null})),
        ),
        (
            Clear,
            Set("auto".to_owned()),
            Some(json!({"effort": null, "summary": "auto"})),
        ),
    ] {
        let patch = SessionPatch {
            reasoning,
            reasoning_summary,
            ..Default::default()
        };
        let encoded = encode_session_patch(&GptConfig::default(), &patch);
        assert!(
            matches!(encoded, Ok(ref body) if body.pointer("/delegation/responses/reasoning") == expected.as_ref()),
            "{patch:?}: {encoded:?}"
        );
    }
}

#[test]
fn decision_wins_over_response_and_other_inner_kinds_are_ignored() {
    let both = |kind: &str| {
        let decision = json!({"model": "d", "answers": []});
        json!({"type": kind, "decision": decision, "response": {"model": "r", "answers": []}})
    };
    let shadowed = json!({"decision": "x", "response": {"model": "r", "answers": []}});
    for (frame, expected) in [
        (json!({"event": both("decision.completed")}), "d"),
        (json!({"event": both("")}), "d"),
        (json!({"event": both("decision.created")}), "ignored"),
        (
            json!({"event":{"type":false,"decision":{"model":"d","answers":[]}}}),
            "ignored",
        ),
        (both("decision.event"), "d"),
        (shadowed, "ignored"),
        // An `event` that is no object leaves the outer frame as the payload.
        (json!({"event": "x", "model": "o", "answers": []}), "o"),
    ] {
        let model = match decode_decision_frame("decision.event", &frame.to_string(), 0, |_| None) {
            DecodedDecision::Completed { decision, .. } => decision.model,
            DecodedDecision::Failed { error, .. } => Some(format!("failed: {}", error.message)),
            DecodedDecision::Ignore => Some("ignored".into()),
        };
        assert_eq!(model.as_deref(), Some(expected), "{frame}");
    }
}

#[test]
fn duplicate_checks_follow_the_selected_decision_route() {
    let created = r#"{"event":{"type":"decision.created","answers":[],"answers":[]}}"#;
    assert!(matches!(
        decode_decision_frame("decision.event", created, 0, |_| None),
        DecodedDecision::Ignore
    ));
    let failed = r#"{"delegation_id":"a","error":{"code":"blocked","message":"denied"},
        "event":{"type":"unknown","type":"decision.completed","answers":[],"answers":[]}}"#;
    assert!(
        matches!(decode_decision_frame("decision.failed", failed, 0, |_| None),
        DecodedDecision::Failed { id, error }
        if id.delegation.as_deref() == Some("a") && error.code.as_deref() == Some("blocked") && error.message == "denied")
    );
    let done = r#"{"source":{"type":"input","type":"output"},"answers":[]}"#;
    assert!(matches!(
        decode_decision_frame("decision.completed", done, 0, |_| None),
        DecodedDecision::Completed { source: None, .. }
    ));
}

#[test]
fn flat_decisions_keep_metadata_but_neither_shadowed_wrapper() {
    let body = json!({
        "type":"decision.completed", "decision":null, "response":{"vendor":"PRIVATE"},
        "answers":[], "vendor":{"trace":42}
    });
    for (kind, frame) in [
        ("decision.completed", body.clone()),
        (
            "decision.event",
            json!({"type":"decision.event", "event":body}),
        ),
    ] {
        let DecodedDecision::Completed { decision, .. } =
            decode_decision_frame(kind, &frame.to_string(), 0, |_| None)
        else {
            panic!("expected a flat completion");
        };
        assert!(!format!("{decision:?}").contains("PRIVATE"));
        assert_eq!(
            decision.extra,
            BTreeMap::from([("vendor".into(), json!({"trace":42}))])
        );
    }
}

#[test]
fn usage_detail_spellings_and_cached_aliases_keep_their_precedence() {
    let usage = |usage: Value| {
        let raw = serde_json::value::to_raw_value(&usage).ok();
        decode_usage_event(raw.as_deref(), None).map(|(usage, _)| usage)
    };
    let mixed = usage(json!({
        "input_token_details": {"text_tokens": 1, "cached_tokens": 2},
        "input_tokens_details": {"text_tokens": 9, "audio_tokens": 9, "cached_tokens": 9},
        "output_tokens_details": {"audio_tokens": 3}, "output_text_tokens": 5, "output_audio_tokens": 8,
        "input_text_tokens": 8, "input_audio_tokens": 4, "cached_input_tokens": 8,
    }));
    let ins = mixed.map(|u| (u.input_text_tokens, u.input_audio_tokens));
    let outs = mixed.map(|u| (u.output_text_tokens, u.output_audio_tokens));
    assert_eq!(ins, Some((Some(1), Some(4))));
    assert_eq!(outs, Some((Some(5), Some(3))));
    let cached = |usage: Option<LiveUsage>| usage.and_then(|u| u.input_cached_tokens);
    assert_eq!(cached(mixed), Some(2));
    let aliases = json!({"cached_input_tokens": 6, "input_cached_tokens": 7});
    assert_eq!(cached(usage(aliases)), Some(6));
    assert_eq!(cached(usage(json!({"input_cached_tokens": 7}))), Some(7));
    assert_eq!(usage(json!({})), Some(LiveUsage::default()));
}

#[test]
fn extra_cannot_replace_an_ancestor_of_a_typed_field() {
    use super::super::GptLive;
    use crate::live::LiveMachine;

    let machine = |voice: bool, extra: Value| {
        GptLive::new(LiveSetup {
            model: "gpt-live-1".into(),
            voice: voice.then(|| "marin".into()),
            extra: Some(extra),
            ..LiveSetup::default()
        })
    };
    let refused = |error: Option<SetupError>| error.map(|e| (e.field, e.value));
    let named = |path: &str| Some(("extra", path.to_owned()));
    for extra in [
        json!({"audio": null}),
        json!({"audio": "x"}),
        json!({"audio": {"output": null}}),
        json!({"audio": {"output": {"voice": "cedar"}}}),
    ] {
        let voiced = || machine(true, extra.clone());
        let socket = refused(voiced().validate_setup().err());
        assert_eq!(socket, named("audio.output.voice"), "socket {extra}");
        let startup = refused(voiced().startup().err());
        assert_eq!(startup, named("audio.output.voice"), "startup {extra}");
        let call = refused(voiced().into_call(AudioFormat::PCM_8K).err());
        assert_eq!(call, named("audio.output.voice"), "into_call {extra}");
    }
    let unvoiced = || machine(false, json!({"audio": null}));
    let socket = refused(unvoiced().validate_setup().err());
    assert_eq!(socket, named("audio.format"));
    let leaf = machine(false, json!({"audio": {"format": {"type": "audio/pcmu"}}}));
    assert_eq!(refused(leaf.validate_setup().err()), named("audio.format"));
    // A track's format is its offer's, so nothing typed is lost there.
    let call = |m: GptLive| refused(m.into_call(AudioFormat::PCM_8K).err());
    assert_eq!(call(unvoiced()), None);
    let track_format = json!({"audio": {"format": {"type": "audio/pcmu"}}});
    assert_eq!(call(machine(false, track_format)), None);
    // What no typed field sets stays open to `extra`.
    let no_voice = machine(false, json!({"audio": {"output": null}}));
    assert_eq!(refused(no_voice.validate_setup().err()), None);
    let auto = json!({"delegation": {"type": "responses", "model": "gpt-5"}});
    assert_eq!(refused(machine(false, auto).validate_setup().err()), None);
    let sibling = machine(true, json!({"audio": {"output": {"speed": 1.2}}})).startup();
    let audio = json!({
        "format": {"type": "audio/pcm", "rate": 24000},
        "output": {"voice": "marin", "speed": 1.2},
    });
    assert_eq!(
        sibling.ok().and_then(|s| s.get("audio").cloned()),
        Some(audio)
    );
    let patch = |delegation: Value| SessionPatch {
        extra: Some(json!({"delegation": delegation})),
        ..SessionPatch::default()
    };
    assert!(encode_session_patch(&GptConfig::default(), &patch(json!({"untyped": 1}))).is_ok());
    assert!(encode_session_patch(&GptConfig::default(), &patch(Value::Null)).is_err());
}

#[test]
fn surviving_an_append_error_does_not_make_it_a_size_refusal() {
    use super::super::{GptLive, GptLiveControl};
    use crate::live::tests::Bench;
    use crate::live::{ErrorClass, ErrorMatch, ErrorPolicy, LiveEvent};

    let append_refused = |policy: Option<ErrorPolicy>, code: &str, message: &str| {
        let machine = GptLive::new(LiveSetup {
            model: "gpt-live-1".into(),
            ..LiveSetup::default()
        });
        let mut bench = Bench::open(match policy {
            Some(policy) => machine.with_error_policy(policy),
            None => machine,
        });
        bench.read([json!({"type": "session.started", "session": {"id": "s"}})]);
        let id = bench.native(GptLiveControl::Context {
            channel: ContextChannel::Commentary,
            text: "ok".into(),
            about: None,
        });
        let error = json!({"code": code, "message": message, "param": "content"});
        bench.read([
            json!({"type": "error", "client_event_id": format!("c-{}", id.get()), "error": error}),
        ]);
        let events = bench.told();
        let [.., LiveEvent::Refused { command, error }] = events.as_slice() else {
            panic!("missing refusal: {events:?}");
        };
        assert_eq!(*command, id);
        (bench.link.script().closed.is_some(), error.clone())
    };
    let provider = |message: &str, class| LiveError::Provider {
        code: Some("invalid_value".into()),
        message: message.into(),
        param: Some("content".into()),
        class,
    };
    let invalid = "invalid_value";
    for message in [
        "invalid token format",
        "bad length",
        "minimum length",
        "rate limit",
        "rate limit of 500 requests",
        "Rate limit exceeded: maximum of 500 tokens per minute",
        "Rate limit exceeded: token limit reached",
        "minimum length limit is 10 characters",
        "token limited",
        "not a max_length_field",
    ] {
        assert_eq!(
            append_refused(None, invalid, message),
            (false, provider(message, ErrorClass::Survivable)),
            "{message}"
        );
    }
    for message in [
        "value exceeds the enum",
        "maximum temperature is 2",
        "exceeds maximum of 500",
    ] {
        assert_eq!(
            append_refused(None, invalid, message),
            (true, provider(message, ErrorClass::EndsSession))
        );
        assert_eq!(
            append_refused(Some(ErrorPolicy::survive_all()), invalid, message),
            (false, provider(message, ErrorClass::Survivable))
        );
    }
    for (message, size) in [
        ("too long: got 620 tokens, limit is 500", true),
        ("token limit per minute", false),
        ("invalid token", false),
    ] {
        assert_eq!(
            append_refused(Some(ErrorPolicy::strict()), invalid, message),
            (true, provider(message, ErrorClass::EndsSession))
        );
        let custom = ErrorPolicy::strict().allow(ErrorMatch::code(invalid));
        for policy in [None, Some(custom)] {
            let expected = if size {
                LiveError::TooLong { limit: Some(500) }
            } else {
                provider(message, ErrorClass::Survivable)
            };
            assert_eq!(append_refused(policy, invalid, message), (false, expected));
        }
    }
    for code in ["context_length_exceeded", "string_above_max_length"] {
        assert_eq!(
            append_refused(None, code, "rejected"),
            (false, LiveError::TooLong { limit: None })
        );
    }
    for message in [
        "TOO LONG",
        "max length",
        "max_length",
        "token limit",
        "length limit",
        "character limit",
        "byte limit",
    ] {
        assert_eq!(
            append_refused(None, invalid, message),
            (false, LiveError::TooLong { limit: None }),
            "{message}"
        );
    }
    for message in ["exceeds maximum of 500 tokens", "limit of 500 tokens"] {
        let within = append_refused(Some(ErrorPolicy::survive_all()), invalid, message);
        assert_eq!(within, (false, LiveError::TooLong { limit: Some(500) }));
    }
}

#[test]
fn decision_retention_counts_only_selected_tokens_and_never_keeps_the_envelope() {
    let token = r#"{ "refusal":"no", "trace":"PRIVATE" }"#;
    let frame = format!(
        r#"{{"decision":null,"response":{{"secret":"SHADOW"}},"answers":[{token},{token}]}}"#
    );
    let exact = token.len() * 2;
    for limit in [0, exact - 1, exact] {
        let DecodedDecision::Completed { decision, .. } =
            decode_decision_frame("decision.completed", &frame, limit, |_| None)
        else {
            panic!("expected completion");
        };
        assert!(decision.extra.is_empty());
        assert!(!format!("{decision:?}").contains("PRIVATE"));
        let sources = decision.answers.sources();
        assert_eq!(sources.is_some(), limit == exact);
        if let Some(source) = sources {
            assert!(source.document().is_none());
            assert_eq!(source.answer(1), Some(token.as_bytes()));
        }
    }
}

#[test]
fn startup_and_updates_encode_the_same_reserved_responses_fields() {
    use super::super::OutputTokens;
    use crate::completion::{Effort, ServiceTier, Verbosity};

    let backend = ResponsesBackend {
        model: "gpt-5".into(),
        instructions: Some("Be brief".into()),
        tools: vec![ToolDefinition::new(
            "lookup".try_into().expect("valid tool name"),
            "Look up a record",
            json!({"type":"object"}),
        )],
        tool_choice: Some(ToolChoice::Auto),
        parallel_tool_calls: Some(false),
        max_output_tokens: Some(OutputTokens::new(512).expect("valid limit")),
        service_tier: Some(ServiceTier::Priority),
        reasoning: Some(Reasoning::Effort(Effort::Low)),
        reasoning_summary: Some("auto".into()),
        verbosity: Some(Verbosity::Low),
        extra: None,
    };
    let mut startup = encode_responses_backend(&backend).expect("valid startup");
    let fields = startup.as_object_mut().expect("backend settings");
    fields.retain(|key, _| key != "model");
    assert_eq!(fields.len(), RESPONSES_FIELDS.len());
    assert!(RESPONSES_FIELDS.iter().all(|key| fields.contains_key(*key)));

    let patch = SessionPatch {
        instructions: Patch::Set(backend.instructions.unwrap()),
        tools: Patch::Set(backend.tools),
        tool_choice: Patch::Set(backend.tool_choice.unwrap()),
        parallel_tool_calls: Patch::Set(backend.parallel_tool_calls.unwrap()),
        max_output_tokens: Patch::Set(backend.max_output_tokens.unwrap()),
        service_tier: Patch::Set(backend.service_tier.unwrap()),
        reasoning: Patch::Set(backend.reasoning.unwrap()),
        reasoning_summary: Patch::Set(backend.reasoning_summary.unwrap()),
        verbosity: Patch::Set(backend.verbosity.unwrap()),
        ..Default::default()
    };
    let update = encode_session_patch(&GptConfig::default(), &patch).expect("valid update");
    assert_eq!(update.pointer("/delegation/responses"), Some(&startup));
}
