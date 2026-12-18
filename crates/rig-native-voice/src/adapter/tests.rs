use super::*;

#[test]
fn gpt_live_backend_carries_voice_tools_and_validates() {
    use rig_core::live::LiveMachine as _;
    let voice_tools = crate::tools::default_voice_tools();
    assert!(!voice_tools.is_empty());
    let mut setup = LiveSetup {
        model: GPT_LIVE_1_1.to_owned(),
        tools: voice_tools.clone(),
        ..LiveSetup::default()
    };
    let mut backend = ResponsesBackend::new("caller-chosen-backend");
    let mut mine = voice_tools[0].clone();
    mine.description = "caller override".to_owned();
    backend.tools.push(mine);
    let moved = gpt_live_tools_on_backend(Delegation::responses(backend), &mut setup);
    assert!(
        setup.tools.is_empty(),
        "top-level tools never reach GPT Live"
    );
    let Delegation::Responses(backend) = &moved else {
        panic!("delegation kind must be preserved");
    };
    assert_eq!(backend.model, "caller-chosen-backend");
    assert_eq!(backend.tools.len(), voice_tools.len());
    assert_eq!(backend.tools[0].description, "caller override");
    for tool in &voice_tools {
        assert_eq!(
            backend.tools.iter().filter(|t| t.name == tool.name).count(),
            1
        );
    }
    GptLive::new(setup.clone())
        .with_delegation(moved)
        .validate_setup()
        .expect("voice tools are valid Responses backend tools");

    // Without the opt-in, tools and delegation pass through untouched.
    let mut plain = LiveSetup {
        tools: voice_tools.clone(),
        ..setup
    };
    let kept = gpt_live_tools_on_backend(Delegation::Client, &mut plain);
    assert_eq!(kept, Delegation::Client);
    assert_eq!(plain.tools.len(), voice_tools.len());
}

#[test]
fn gpt_live_defaults_to_a_backend_and_the_caller_can_replace_it() {
    assert!(matches!(
        ProviderProfile::new(VoiceProviderKind::GptLive).gpt_live_delegation,
        Some(Delegation::Responses(ref b)) if b.model == GPT_LIVE_DEFAULT_BACKEND_MODEL
    ));
    for kind in [
        VoiceProviderKind::OpenAiRealtime,
        VoiceProviderKind::GeminiLive,
        VoiceProviderKind::GrokVoice,
    ] {
        assert!(ProviderProfile::new(kind).gpt_live_delegation.is_none());
    }
    let profile = ProviderProfile::new(VoiceProviderKind::GptLive)
        .with_gpt_live_backend_model("caller-chosen-backend");
    assert!(matches!(
        profile.gpt_live_delegation,
        Some(Delegation::Responses(ref b)) if b.model == "caller-chosen-backend"
    ));
}

#[test]
fn provider_contracts_remain_distinct_and_honest() {
    assert_eq!(
        VoiceProviderKind::GptLive.cut_support(),
        CutSupport::LocalOnly
    );
    assert_eq!(
        VoiceProviderKind::OpenAiRealtime.cut_support(),
        CutSupport::Provider
    );
    assert_eq!(
        VoiceProviderKind::GeminiLive.cut_support(),
        CutSupport::LocalOnly
    );
    assert_eq!(
        VoiceProviderKind::GrokVoice.cut_support(),
        CutSupport::Provider
    );

    assert_eq!(
        VoiceProviderKind::GptLive.wire_input_rate(),
        PcmRate::Hz24000
    );
    assert_eq!(
        VoiceProviderKind::GeminiLive.wire_input_rate(),
        PcmRate::Hz16000
    );
    assert_eq!(
        VoiceProviderKind::GrokVoice.wire_input_rate(),
        PcmRate::Hz24000
    );

    assert!(VoiceProviderKind::GptLive.has_native_utterance_tracker());
    assert!(!VoiceProviderKind::OpenAiRealtime.has_native_utterance_tracker());
    assert!(!VoiceProviderKind::GeminiLive.has_native_utterance_tracker());
    assert!(!VoiceProviderKind::GrokVoice.has_native_utterance_tracker());
}

#[test]
fn credentials_and_resumption_handles_are_redacted_in_debug() {
    let creds = ProviderCredentials {
        openai_api_key: Some("sk-secret-openai-9999".into()),
        gemini_api_key: Some("AIza-secret-gemini-9999".into()),
        xai_api_key: Some("xai-secret-grok-9999".into()),
    };
    let dbg = format!("{creds:?}");
    assert!(!dbg.contains("sk-secret"));
    assert!(!dbg.contains("AIza-secret"));
    assert!(!dbg.contains("xai-secret"));

    let handle = ResumptionHandle::new("opaque-token-xyz").unwrap();
    let hdbg = format!("{handle:?}");
    assert!(!hdbg.contains("opaque-token"));
    assert_eq!(handle.expose(), "opaque-token-xyz");
}

#[test]
fn resumption_projects_properly_for_grok_and_realtime_without_history() {
    let mut res = ResumptionState::default();
    res.record_user("check cache invalidation");
    res.record_assistant("I will check the cache invalidation.");

    let base = LiveSetup {
        instructions: "Base prompt.".into(),
        ..LiveSetup::default()
    };

    let grok_setup = res.apply_to_setup(VoiceProviderKind::GrokVoice, &base, None);
    assert!(grok_setup.history.is_empty());
    assert!(grok_setup.instructions.contains("check cache invalidation"));

    let gpt_setup = res.apply_to_setup(VoiceProviderKind::GptLive, &base, None);
    assert_eq!(gpt_setup.history.len(), 2);
}
