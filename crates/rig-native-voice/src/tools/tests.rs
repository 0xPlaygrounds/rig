use super::*;
use crate::utterance::{UtteranceCloseReason, UtteranceRingLimits};

#[test]
fn rig_ui_action_names_each_operation_as_a_closed_enum() {
    let tools = default_voice_tools();
    let action = tools
        .iter()
        .find(|t| t.name == TOOL_RIG_UI_ACTION)
        .expect("rig_ui_action is a default tool");
    let operation = &action.parameters["properties"]["operation"];
    assert_eq!(operation["type"], "string");
    assert_eq!(operation["enum"], json!(RIG_UI_OPERATIONS));
    let mut unique = RIG_UI_OPERATIONS.to_vec();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique.len(), RIG_UI_OPERATIONS.len());
    // The instructions and the enum name the same operations.
    for op in RIG_UI_OPERATIONS {
        assert!(
            DEFAULT_VOICE_INSTRUCTIONS.contains(&format!("`{op}`")),
            "{op}"
        );
    }
}

#[test]
fn only_offered_tools_are_dispatched() {
    let offered = default_voice_tools();
    for tool in &offered {
        assert_eq!(unoffered_tool_result(tool.name.as_str(), &offered), None);
    }
    // A nameless delegation keeps its own, more specific answer.
    assert_eq!(unoffered_tool_result("", &offered), None);
    let Some(result) = unoffered_tool_result("session", &offered) else {
        panic!("an unoffered tool must be answered");
    };
    let val: Value = serde_json::from_str(&result).unwrap();
    assert_eq!(val["error_kind"], "unknown_tool");
    assert!(
        val["available_tools"]
            .as_array()
            .is_some_and(|names| names.contains(&json!(TOOL_RIG_UI_ACTION)))
    );
    let extra = make_tool("plugin_tool", "x", json!({"type":"object"})).unwrap();
    let merged = merge_voice_tools(&[extra]);
    assert_eq!(unoffered_tool_result("plugin_tool", &merged), None);
}

#[test]
fn an_unknown_operation_is_answered_to_the_model_and_never_reaches_the_ui() {
    let mut ring = UtteranceRing::default();
    let dispatch = |ring: &mut UtteranceRing, op: &str| {
        dispatch_model_tool_call(
            7,
            VoiceProviderKind::OpenAiRealtime,
            1,
            "call_op",
            TOOL_RIG_UI_ACTION,
            &json!({ "operation": op }).to_string(),
            None,
            ring,
            10,
        )
    };
    for op in ["session", "session inspect", "Session.Inspect"] {
        let ToolDispatchOutcome::HandledLocally {
            tool_result_json, ..
        } = dispatch(&mut ring, op)
        else {
            panic!("`{op}` must not reach the UI");
        };
        let val: Value = serde_json::from_str(&tool_result_json).unwrap();
        assert_eq!(val["error_kind"], "unknown_operation");
        assert_eq!(val["valid_operations"], json!(RIG_UI_OPERATIONS));
    }
    for op in RIG_UI_OPERATIONS {
        assert!(
            matches!(dispatch(&mut ring, op), ToolDispatchOutcome::ForwardToUi(ref env) if env.operation == *op),
            "{op} reaches the UI"
        );
    }
}

#[test]
fn rig_ui_action_resolves_verbatim_quotes_and_never_uses_model_paraphrase() {
    let mut ring = UtteranceRing::default();
    let u1 = ring
        .seal(
            "Changing the scale factor leaves stale textures in the cache.",
            VoiceProviderKind::GptLive,
            UtteranceCloseReason::Quiet,
            None,
            100,
        )
        .unwrap();
    let u2 = ring
        .seal(
            "Quote 'leave escape mode', 'send it' and /model verbatim.",
            VoiceProviderKind::GptLive,
            UtteranceCloseReason::Quiet,
            None,
            200,
        )
        .unwrap();

    let onset = OnsetContext {
        host: Some("vm-box2".to_owned()),
        session: Some("sess-renderer".to_owned()),
        agent: Some("renderer".to_owned()),
        picker_order: vec!["renderer".to_owned(), "reviewer".to_owned()],
        ephemeral: true,
        ..OnsetContext::default()
    };

    // Even if the model tries to put a paraphrase in `args.note`, the
    // controller attaches the authoritative verbatim text from UtteranceRing.
    let args_json = json!({
        "operation": "draft.create",
        "args": { "note": "model paraphrase should be ignored by UI" },
        "recipient": { "host": "vm-box2", "session": "sess-renderer", "agent": "renderer" },
        "quoted_span_ids": [u1.id.0, u2.id.0]
    })
    .to_string();

    let outcome = dispatch_model_tool_call(
        42,
        VoiceProviderKind::GptLive,
        1,
        "call_1",
        TOOL_RIG_UI_ACTION,
        &args_json,
        Some(onset.clone()),
        &mut ring,
        250,
    );

    let ToolDispatchOutcome::ForwardToUi(env) = outcome else {
        panic!("expected ForwardToUi");
    };
    assert_eq!(env.request_id, 42);
    assert_eq!(env.operation, "draft.create");
    assert_eq!(env.quoted_span_ids, vec![u1.id, u2.id]);
    assert_eq!(
        env.combined_verbatim_text.as_deref(),
        Some(
            "Changing the scale factor leaves stale textures in the cache. Quote 'leave escape mode', 'send it' and /model verbatim."
        )
    );
    assert_eq!(env.snapshot, Some(onset));
    assert!(env.contains_remote_or_mixed);
    assert_eq!(
        env.recipient.as_ref().and_then(|r| r.agent.as_deref()),
        Some("renderer")
    );
}

#[test]
fn expired_quote_handle_refuses_ui_dispatch_and_returns_error_to_model() {
    let mut ring = UtteranceRing::new(UtteranceRingLimits {
        max_utterances: 1,
        max_total_chars: 1_000,
        max_marks: 4,
        max_registers: 4,
    });
    let u1 = ring
        .seal(
            "expired sentence",
            VoiceProviderKind::GeminiLive,
            UtteranceCloseReason::Quiet,
            None,
            10,
        )
        .unwrap();
    let _u2 = ring
        .seal(
            "newer sentence",
            VoiceProviderKind::GeminiLive,
            UtteranceCloseReason::Quiet,
            None,
            20,
        )
        .unwrap();

    let args_json = json!({
        "operation": "draft.create",
        "quoted_span_ids": [u1.id.0]
    })
    .to_string();

    let outcome = dispatch_model_tool_call(
        7,
        VoiceProviderKind::GeminiLive,
        1,
        "call_expired",
        TOOL_RIG_UI_ACTION,
        &args_json,
        None,
        &mut ring,
        30,
    );

    match outcome {
        ToolDispatchOutcome::HandledLocally {
            tool_result_json, ..
        } => {
            let val: Value = serde_json::from_str(&tool_result_json).unwrap();
            assert_eq!(val.get("ok"), Some(&json!(false)));
            assert_eq!(val.pointer("/details/error_kind"), Some(&json!("expired")));
        }
        ToolDispatchOutcome::ForwardToUi(_) => {
            panic!("expired handle must NEVER be forwarded to UI");
        }
    }
}

#[test]
fn nameless_delegation_never_dispatches_and_reports_why() {
    let mut ring = UtteranceRing::default();
    for name in ["", "  "] {
        let outcome = dispatch_model_tool_call(
            7,
            VoiceProviderKind::GptLive,
            1,
            "delegation_1",
            name,
            "",
            None,
            &mut ring,
            10,
        );
        let ToolDispatchOutcome::HandledLocally {
            tool_result_json,
            side_effect: LocalToolSideEffect::None,
        } = outcome
        else {
            panic!("a nameless delegation must not reach the UI or act locally");
        };
        let val: Value = serde_json::from_str(&tool_result_json).unwrap();
        assert_eq!(val.get("ok"), Some(&json!(false)));
        assert_eq!(
            val.get("error_kind"),
            Some(&json!("unstructured_delegation"))
        );
    }
}
