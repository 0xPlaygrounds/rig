use super::*;

/// A prepared request produced by `prepare_request` survives a JSON round
/// trip — a host caching one in serializable state (a saved world) can
/// restore it losslessly.
#[test]
fn prepared_request_round_trips_through_serde() {
    let spec = RunSpec {
        preamble: Some("be brief".to_string()),
        temperature: Some(0.2),
        ..RunSpec::default()
    };
    let prepared = prepare_request(
        &spec,
        &ProviderCapabilities::default(),
        "hi",
        &[Message::user("hi").into()],
        vec![std::sync::Arc::new(ToolDefinition {
            name: rig_core::message::ToolName::new("add").expect("tool name"),
            description: "adds".to_string(),
            parameters: serde_json::json!({"type": "object"}),
            annotations: Default::default(),
            strict: None,
            provenance: None,
        })],
        None,
        None,
    )
    .expect("prepare");
    let json = serde_json::to_string(&prepared).expect("serialize");
    let restored: PreparedRequest = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(restored, prepared);
}

#[test]
fn resolve_output_mode_auto_keeps_native_when_provider_composes() {
    // On providers that compose native structured output with tools (OpenAI,
    // Anthropic), Auto keeps guaranteed native output even with tools present.
    assert_eq!(
        resolve_output_mode(true, true, true, true, &OutputMode::Auto),
        OutputMode::Native,
    );
}

#[test]
fn resolve_output_mode_degrades_to_native_when_output_tool_not_callable() {
    // Tool mode finalizes via the output-tool call; when the tool choice
    // forbids it (None / Specific), structured output must still be enforced
    // via Native rather than silently dropped.
    assert_eq!(
        resolve_output_mode(true, true, false, false, &OutputMode::Auto),
        OutputMode::Native,
    );
    assert_eq!(
        resolve_output_mode(true, true, false, false, &OutputMode::Tool),
        OutputMode::Native,
    );
    // Prompted does not rely on tools, so it is unaffected.
    assert_eq!(
        resolve_output_mode(true, true, false, false, &OutputMode::Prompted),
        OutputMode::Prompted,
    );
}

#[test]
fn only_the_agent_relaxes_a_forced_named_output_tool() {
    let pinned = ToolName::new("pinned").unwrap_or_else(|_| panic!("tool name"));
    let spec = RunSpec {
        preamble: Some("base".into()),
        output_schema: Some(rig_core::schemars::json_schema!({"type": "object"}).into()),
        output_tool_name: Some("submit".into()),
        tool_choice: Some(ToolChoice::Specific {
            function_names: vec![pinned],
        }),
        ..RunSpec::new()
    };
    let caps = ProviderCapabilities::new().with_forced_tool_choice_rejected(true);
    let native = caps.with_native_output_tool_composition(true);
    let pin = Some("pinned");
    let agent = |spec: &RunSpec, caps| {
        prepare_agent_request(spec, caps, "go", &[], vec![], pin, None)
            .unwrap_or_else(|error| panic!("agent request: {error}"))
    };
    let public = prepare_request(&spec, &native, "go", &[], vec![], pin, None)
        .unwrap_or_else(|error| panic!("stepper request: {error}"));
    assert_eq!(public.request.tool_choice, spec.tool_choice);
    assert_eq!(public.policy.output_tool(), pin);
    assert_eq!(agent(&spec, ProviderCapabilities::new()), public);

    let tool = agent(&spec, caps);
    assert_eq!(tool.policy.tool_choice(), None);
    assert_eq!(tool.policy.output_tool(), pin);
    let expected = format!(
        "base\n\nCall the `submit` tool with your answer instead of replying in text.\n\n{}",
        output_tool_augmentation("pinned")
    );
    assert_eq!(tool.request.system_instructions(), Some(expected.as_str()));

    let fallback = agent(&spec, native);
    assert_eq!(fallback.policy.output_tool(), None);
    assert_eq!(fallback.request.tool_choice, None);
    assert_eq!(fallback.request.output_schema, spec.output_schema);
    assert_eq!(
        fallback.request.system_instructions(),
        Some(
            "base\n\nThe `submit` tool is not available for this model. Reply with only the JSON \
              object you would have passed to it."
        )
    );

    let add = Arc::new(ToolDefinition::new(
        ToolName::new("add").unwrap_or_else(|_| panic!("tool name")),
        "adds",
        serde_json::json!({"type": "object"}),
    ));
    let patch = RequestPatch::new()
        .preamble("hook")
        .tool_choice(ToolChoice::Specific {
            function_names: vec![add.name.clone()],
        });
    let tools = vec![add.clone()];
    let patched = prepare_agent_request(&spec, native, "go", &[], tools, pin, Some(&patch))
        .unwrap_or_else(|error| panic!("patched request: {error}"));
    assert_eq!(patched.output_mode, OutputMode::Native);
    assert_eq!(patched.policy.output_tool(), None);
    assert_eq!(patched.request.tools, [add]);
    assert_eq!(patched.request.output_schema, spec.output_schema);
    assert_eq!(patched.policy.tool_choice(), patch.tool_choice.as_ref());
    assert_eq!(patched.request.tool_choice, patch.tool_choice);
    assert_eq!(patched.request.system_instructions(), Some("hook"));

    let custom = RunSpec {
        output_tool_name: None,
        ..spec
    };
    assert_eq!(agent(&custom, native), public);
}

#[test]
fn hook_replaces_fallback_guidance_and_choice_before_augmentation() {
    let spec = RunSpec {
        output_schema: Some(rig_core::schemars::json_schema!({"type": "object"}).into()),
        output_tool_name: Some("submit".into()),
        tool_choice: Some(ToolChoice::Required),
        ..RunSpec::new()
    };
    let caps = ProviderCapabilities::new().with_forced_tool_choice_rejected(true);
    let prepare = |patch: Option<&RequestPatch>| {
        prepare_agent_request(&spec, caps, "go", &[], vec![], Some("submit"), patch)
            .unwrap_or_else(|error| panic!("agent request: {error}"))
    };
    assert_eq!(prepare(None).request.tool_choice, None);
    let patch = RequestPatch::new()
        .preamble("hook")
        .tool_choice(ToolChoice::Required);
    let prepared = prepare(Some(&patch));
    assert_eq!(prepared.request.tool_choice, Some(ToolChoice::Required));
    let expected = format!("hook\n\n{}", output_tool_augmentation("submit"));
    assert_eq!(
        prepared.request.system_instructions(),
        Some(expected.as_str())
    );
}

/// Hosted tools count as advertised: they satisfy `Required` and steer Auto
/// output away from native on a provider that cannot compose the two. They
/// follow the patched `additional_params.tools` without becoming executable.
#[test]
fn hosted_tools_are_advertised_but_not_executable() {
    use rig_core::completion::ProviderToolDefinition;

    let spec = RunSpec {
        additional_params: Some(serde_json::json!({"tools": [{"type": "spec"}]})),
        provider_tools: vec![
            ProviderToolDefinition::new("web_search"),
            ProviderToolDefinition::new("code"),
        ],
        tool_choice: Some(ToolChoice::Required),
        output_schema: Some(
            serde_json::from_value(serde_json::json!({"type": "object"})).expect("schema"),
        ),
        ..RunSpec::default()
    };
    let patch =
        RequestPatch::new().additional_params(serde_json::json!({"tools": [{"type": "patch"}]}));
    let prepared = prepare_request(
        &spec,
        &ProviderCapabilities::default(),
        "hi",
        &[],
        vec![],
        None,
        Some(&patch),
    )
    .expect("hosted tools satisfy Required");

    assert_eq!(prepared.output_mode, OutputMode::Tool);
    assert!(prepared.policy.executable().is_empty());
    assert_eq!(
        prepared.request.additional_params,
        Some(serde_json::json!({
            "tools": [{"type": "patch"}, {"type": "web_search"}, {"type": "code"}],
        }))
    );

    // Raw `additional_params.tools` are hosted tools too.
    let raw = RunSpec {
        additional_params: Some(serde_json::json!({"tools": [{"type": "web_search"}]})),
        tool_choice: Some(ToolChoice::Required),
        ..RunSpec::default()
    };
    prepare_request(
        &raw,
        &ProviderCapabilities::default(),
        "hi",
        &[],
        vec![],
        None,
        None,
    )
    .expect("raw hosted tools satisfy Required");
}

/// With provider tools, `additional_params` that is a string, array or number
/// cannot carry them in `tools`: preparing the request fails instead of
/// dropping the caller's value.
#[test]
fn non_object_additional_params_with_provider_tools_fail() {
    for params in [
        serde_json::json!("oops"),
        serde_json::json!(["a", "b"]),
        serde_json::json!(7),
    ] {
        let spec = RunSpec {
            additional_params: Some(params.clone()),
            provider_tools: vec![rig_core::completion::ProviderToolDefinition::new(
                "web_search",
            )],
            ..RunSpec::default()
        };
        let prepared = prepare_request(
            &spec,
            &ProviderCapabilities::default(),
            "hi",
            &[],
            vec![],
            None,
            None,
        );
        assert!(
            matches!(prepared, Err(ProviderError::Request(_))),
            "{params}: {prepared:?}"
        );
    }
}

/// `RunSpec::output_tool_strict` applies only to the synthetic output tool,
/// leaving sibling executable tools untouched.
#[test]
fn output_tool_strict_applies_only_to_the_synthetic_output_tool() -> anyhow::Result<()> {
    let spec = RunSpec {
        output_schema: Some(rig_core::schemars::json_schema!({"type": "object"}).into()),
        output_mode: OutputMode::Tool,
        output_tool_strict: Some(rig_core::completion::Strictness::On),
        ..RunSpec::new()
    };
    let regular = Arc::new(ToolDefinition::new(
        ToolName::new("read_lines")?,
        "read lines",
        serde_json::json!({"type": "object"}),
    ));
    let prepared = prepare_request(
        &spec,
        &ProviderCapabilities::default(),
        "go",
        &[],
        vec![regular],
        None,
        None,
    )?;
    anyhow::ensure!(prepared.output_mode == OutputMode::Tool);
    anyhow::ensure!(prepared.request.tools.len() == 2);
    anyhow::ensure!(
        prepared
            .request
            .tools
            .first()
            .is_some_and(|tool| tool.strict.is_none()),
        "regular tool must keep strict = None"
    );
    anyhow::ensure!(
        prepared.request.tools.get(1).and_then(|tool| tool.strict)
            == Some(rig_core::completion::Strictness::On),
        "synthetic output tool must carry spec.output_tool_strict"
    );
    Ok(())
}
