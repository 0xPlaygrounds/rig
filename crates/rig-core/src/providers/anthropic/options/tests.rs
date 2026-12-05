use serde_json::{Value, json};

use super::*;
use crate::completion::{GenerationOptions, OnUnsupported, Verbosity};
use crate::error::ProviderError;
use crate::operation::Completion;
use crate::providers::anthropic::completion::{
    CLAUDE_FABLE_5, CLAUDE_FABLE_5_2, CLAUDE_HAIKU_4_5, CLAUDE_OPUS_4_6, CLAUDE_OPUS_4_8,
    CLAUDE_OPUS_5, CLAUDE_OPUS_5_5, CLAUDE_SONNET_4_6, CLAUDE_SONNET_5, CLAUDE_SONNET_5_5,
};
use crate::providers::anthropic::wire::{AnthropicConfig, XIAOMIMIMO};
use crate::wire::{Body, Mode, Operation, Wire};

fn wire(model: &str) -> Messages {
    AnthropicConfig::new("sk-test").completion(model)
}

#[test]
fn thinking_respects_the_callers_output_cap() {
    for mode in [Mode::Unary, Mode::Streaming] {
        for (model, reasoning) in [
            (CLAUDE_OPUS_4_6, Reasoning::Effort(Effort::High)),
            (CLAUDE_HAIKU_4_5, Reasoning::Budget { tokens: 1024 }),
        ] {
            let body = sent(
                &wire(model),
                request(GenerationOptions::default().reasoning(reasoning)),
                mode,
            )
            .unwrap_or_else(|error| panic!("{error}"));
            assert_eq!(body.get("max_tokens"), Some(&json!(2048)));
        }
        for cap in [512, 1024] {
            assert_eq!(
                refused(sent(
                    &wire(CLAUDE_HAIKU_4_5),
                    request(
                        GenerationOptions::default().reasoning(Reasoning::Budget { tokens: 1024 })
                    )
                    .max_tokens(cap),
                    mode,
                )),
                "reasoning"
            );
        }
    }
}

/// A request naming a model the dialect has no default for sends the wire's
/// default `max_tokens`, so a thinking budget is checked against that cap.
#[test]
fn a_budget_is_checked_against_the_cap_the_body_sends() {
    let mut wire = wire(CLAUDE_HAIKU_4_5);
    wire.default_max_tokens = Some(2048);
    let request = CompletionRequest::new("Answer the question")
        .model("custom-model")
        .options(GenerationOptions::default().reasoning(Reasoning::Budget { tokens: 4096 }));
    assert_eq!(refused(sent(&wire, request, Mode::Unary)), "reasoning");
}

#[test]
fn raw_fast_mode_and_context_management_are_opt_in() {
    for mode in [Mode::Unary, Mode::Streaming] {
        for model in [CLAUDE_HAIKU_4_5, "custom-model"] {
            let default = sent(&wire(model), request(GenerationOptions::default()), mode)
                .unwrap_or_else(|error| panic!("{error}"));
            assert_eq!(default.get("speed"), None);
            assert_eq!(default.get("context_management"), None);
            let context = json!({"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]});
            let body = sent(
                &wire(model),
                request(GenerationOptions::default()).additional_params(json!({
                    "speed": "fast", "context_management": context,
                    "thinking": {"type": "enabled", "budget_tokens": 1024}
                })),
                mode,
            )
            .unwrap_or_else(|error| panic!("{error}"));
            assert_eq!(body.get("speed"), Some(&json!("fast")));
            assert_eq!(body.get("context_management"), Some(&context));
            assert_eq!(body.pointer("/thinking/type"), Some(&json!("enabled")));
        }
    }
}

fn gateway(dialect: &crate::providers::anthropic::Dialect, model: &str) -> Messages {
    AnthropicConfig::with_key(dialect, "sk-test").completion(model)
}

/// The body `wire` sends for `request`, prepared as the driver prepares it.
fn sent(wire: &Messages, request: CompletionRequest, mode: Mode) -> Result<Value, ProviderError> {
    let request = Completion::prepare(request, &wire.describe())?;
    let encoded = wire.encode(request, mode)?;
    let Body::Bytes(bytes) = encoded.request.body() else {
        return Err(ProviderError::request("a Messages body is JSON"));
    };
    Ok(serde_json::from_slice(bytes)?)
}

fn request(options: GenerationOptions) -> CompletionRequest {
    CompletionRequest::new("Answer the question")
        .max_tokens(2048)
        .options(options)
}

fn schema() -> crate::schemars::Schema {
    serde_json::from_value(json!({"type": "object", "properties": {"answer": {"type": "string"}}}))
        .expect("a schema")
}

fn refused(result: Result<Value, ProviderError>) -> &'static str {
    match result {
        Err(ProviderError::UnsupportedOption(option)) => match option.option {
            std::borrow::Cow::Borrowed(name) => name,
            std::borrow::Cow::Owned(name) => panic!("a GenerationOptions field, got {name}"),
        },
        other => panic!("expected a refusal, got {other:?}"),
    }
}

/// The catalog holds what each model's encoding reads, found by its id or a
/// dated snapshot of it, never by a later model whose id merely starts with
/// one.
#[test]
fn the_catalog_holds_each_models_thinking_facts() {
    let spec =
        |model: &str| super::super::completion::spec(crate::catalog::ModelFacts::builtin(), model);
    let haiku = spec("claude-haiku-4-5-20251001").expect("listed");
    assert!(haiku.reasoning.levels() == Some(&[]) && haiku.reasoning.budget().is_some());
    assert!(haiku.reasoning.can_disable() == Some(true) && !haiku.compat.adaptive_thinking);
    let opus_4_5 = spec("claude-opus-4-5").expect("listed");
    assert_eq!(opus_4_5.reasoning.levels().map(<[_]>::len), Some(3));
    assert!(!opus_4_5.compat.adaptive_thinking);
    let sonnet_4_6 = spec("claude-sonnet-4-6").expect("listed");
    assert!(sonnet_4_6.compat.adaptive_thinking && sonnet_4_6.reasoning.budget().is_some());
    assert!(
        !sonnet_4_6
            .reasoning
            .levels()
            .unwrap_or_default()
            .contains(&Effort::XHigh)
    );
    let opus_4_8 = spec(CLAUDE_OPUS_4_8).expect("listed");
    assert!(opus_4_8.reasoning.budget().is_none());
    assert_eq!(opus_4_8.sampling, Some(crate::catalog::Sampling::Never));
    let sonnet_5_5 = spec(CLAUDE_SONNET_5_5).expect("listed");
    assert_eq!(
        sonnet_5_5.compat.thinking_off.as_deref(),
        Some("between_tools")
    );
    assert_eq!(
        spec("claude-opus-5-5-20260101")
            .expect("a snapshot")
            .reasoning
            .can_disable(),
        Some(false)
    );
    assert_eq!(
        spec(CLAUDE_FABLE_5)
            .expect("listed")
            .reasoning
            .can_disable(),
        Some(false)
    );
    assert_eq!(
        spec(CLAUDE_OPUS_5).expect("listed").reasoning.can_disable(),
        Some(true)
    );
    assert!(spec("claude-opus-5-50").is_none());
    assert!(spec("custom-model").is_none());
}

/// Each class's thinking and effort, as the mapping table states them.
#[test]
fn reasoning_takes_each_classes_documented_shape() {
    let reasoning = |model: &str, reasoning: Reasoning| {
        sent(
            &wire(model),
            request(GenerationOptions::default().reasoning(reasoning)),
            Mode::Unary,
        )
    };
    for (model, effort) in [
        (CLAUDE_OPUS_4_6, Effort::Max),
        (CLAUDE_OPUS_4_8, Effort::XHigh),
        (CLAUDE_SONNET_5, Effort::Low),
        (CLAUDE_OPUS_5_5, Effort::Medium),
        ("custom-model", Effort::High),
    ] {
        let body = reasoning(model, Reasoning::Effort(effort)).expect("the level is taken");
        assert_eq!(body["thinking"]["type"], "adaptive", "{model}");
        assert_eq!(body["output_config"]["effort"], effort.as_str(), "{model}");
    }
    let body = reasoning("claude-opus-4-5", Reasoning::Effort(Effort::High))
        .expect("Opus 4.5 takes an effort");
    assert_eq!(body["output_config"], json!({"effort": "high"}));
    assert!(body.get("thinking").is_none(), "{body}");

    for (model, off) in [
        (CLAUDE_HAIKU_4_5, json!({"type": "disabled"})),
        (CLAUDE_OPUS_5, json!({"type": "disabled"})),
        (CLAUDE_SONNET_5_5, json!({"type": "between_tools"})),
    ] {
        let body = reasoning(model, Reasoning::Off).expect("thinking can be turned off");
        assert_eq!(body["thinking"], off, "{model}");
    }
    let body = reasoning(CLAUDE_OPUS_4_6, Reasoning::Budget { tokens: 1024 })
        .expect("Opus 4.6 takes a budget");
    assert_eq!(
        body["thinking"],
        json!({"type": "enabled", "budget_tokens": 1024})
    );

    for (model, refused_reasoning) in [
        (CLAUDE_OPUS_5_5, Reasoning::Off),
        (CLAUDE_FABLE_5, Reasoning::Off),
        (CLAUDE_HAIKU_4_5, Reasoning::Effort(Effort::High)),
        (CLAUDE_OPUS_4_6, Reasoning::Effort(Effort::XHigh)),
        (CLAUDE_OPUS_4_8, Reasoning::Effort(Effort::Minimal)),
        (CLAUDE_OPUS_4_8, Reasoning::Budget { tokens: 2048 }),
        (CLAUDE_HAIKU_4_5, Reasoning::Budget { tokens: 512 }),
        (CLAUDE_HAIKU_4_5, Reasoning::Budget { tokens: 4096 }),
    ] {
        assert_eq!(
            refused(reasoning(model, refused_reasoning)),
            "reasoning",
            "{model}: {refused_reasoning:?}"
        );
    }
}

/// Claude Fable 5.2 thinks adaptively at every effort level, cannot turn
/// thinking off, and takes no sampling parameters.
#[test]
fn fable_5_2_thinks_adaptively_and_takes_no_sampling() {
    let body = sent(
        &wire(CLAUDE_FABLE_5_2),
        request(GenerationOptions::default().reasoning(Effort::Max)),
        Mode::Unary,
    )
    .expect("Fable 5.2 takes max");
    assert_eq!(body["thinking"]["type"], "adaptive");
    assert_eq!(body["output_config"]["effort"], "max");
    for (options, option) in [
        (
            GenerationOptions::default().reasoning(Reasoning::Off),
            "reasoning",
        ),
        (GenerationOptions::default().top_p(0.5), "top_p"),
    ] {
        let result = sent(&wire(CLAUDE_FABLE_5_2), request(options), Mode::Unary);
        assert_eq!(refused(result), option);
    }
}

/// A model without adaptive thinking refuses an effort level, and the newer
/// models, or one the table does not name, take every level they list.
#[test]
fn legacy_models_refuse_an_effort_newer_ones_take_it() {
    for model in ["claude-sonnet-4-5", CLAUDE_HAIKU_4_5] {
        let result = sent(
            &wire(model),
            request(GenerationOptions::default().reasoning(Effort::Max)),
            Mode::Unary,
        );
        assert_eq!(refused(result), "reasoning", "{model}");
    }
    for model in [
        CLAUDE_OPUS_4_6,
        CLAUDE_SONNET_4_6,
        CLAUDE_OPUS_4_8,
        "custom-model",
    ] {
        let body = sent(
            &wire(model),
            request(GenerationOptions::default().reasoning(Effort::Max)),
            Mode::Unary,
        )
        .unwrap_or_else(|error| panic!("{model}: {error}"));
        assert_eq!(body["output_config"]["effort"], "max", "{model}");
    }
}

/// Claude Opus 4, Opus 4.1 and Sonnet 4 take no effort level (the effort
/// page's supported models list none of them): every level is refused, as
/// for the other budget-only models, and a budget is still sent.
#[test]
fn claude_4_0_and_4_1_refuse_an_effort_and_take_a_budget() {
    for model in [
        "claude-opus-4-0",
        "claude-opus-4-1",
        "claude-sonnet-4-0",
        "claude-opus-4-1-20250805",
        "claude-sonnet-4-20250514",
    ] {
        for effort in [
            Effort::Low,
            Effort::Medium,
            Effort::High,
            Effort::XHigh,
            Effort::Max,
        ] {
            let result = sent(
                &wire(model),
                request(GenerationOptions::default().reasoning(effort)),
                Mode::Unary,
            );
            assert_eq!(refused(result), "reasoning", "{model}");
        }
        let body = sent(
            &wire(model),
            request(GenerationOptions::default().reasoning(Reasoning::Budget { tokens: 1024 })),
            Mode::Unary,
        )
        .unwrap_or_else(|error| panic!("{model}: {error}"));
        assert_eq!(body["thinking"]["budget_tokens"], 1024, "{model}");
    }
}

/// The refusal of an effort on Claude Opus 4, Opus 4.1 and Sonnet 4 rests
/// on catalog data alone, so it follows the policy: under `Ignore` the
/// request goes out without the effort, with one warning.
#[test]
fn claude_4_0_and_4_1_skip_an_effort_under_ignore() {
    for model in ["claude-opus-4-0", "claude-opus-4-1", "claude-sonnet-4-0"] {
        let capture = crate::test_utils::TraceCapture::default();
        let body = tracing::subscriber::with_default(capture.subscriber(), || {
            sent(
                &wire(model),
                request(
                    GenerationOptions::default()
                        .reasoning(Effort::High)
                        .on_unsupported(OnUnsupported::Ignore),
                ),
                Mode::Unary,
            )
        })
        .unwrap_or_else(|error| panic!("{model}: {error}"));
        assert_eq!(body.get("thinking"), None, "{model}: {body}");
        assert_eq!(body.get("output_config"), None, "{model}: {body}");
        let warnings = capture.warnings();
        assert_eq!(warnings.len(), 1, "{model}: {warnings:?}");
        assert!(warnings[0].contains("option=reasoning"), "{warnings:?}");
        assert!(warnings[0].contains(model), "{warnings:?}");
    }
}

#[test]
fn the_remaining_options_take_their_documented_cells() {
    let one =
        |options: GenerationOptions| sent(&wire(CLAUDE_OPUS_4_6), request(options), Mode::Unary);
    let body = one(GenerationOptions::default().top_p(0.5)).expect("Opus 4.6 takes top_p");
    assert_eq!(body["top_p"], 0.5);
    assert_eq!(
        refused(one(GenerationOptions::default().top_p(0.5)).and_then(|_| {
            sent(
                &wire(CLAUDE_OPUS_4_6),
                request(GenerationOptions::default().top_p(0.5)).temperature(0.2),
                Mode::Unary,
            )
        })),
        "top_p"
    );
    let body = one(GenerationOptions::default().stop(["END"])).expect("stop sequences");
    assert_eq!(body["stop_sequences"], json!(["END"]));
    let body =
        one(GenerationOptions::default().service_tier(ServiceTier::Auto)).expect("the auto tier");
    assert_eq!(body["service_tier"], "auto");
    for options in [
        GenerationOptions::default().service_tier(ServiceTier::Priority),
        GenerationOptions::default().service_tier(ServiceTier::Flex),
        GenerationOptions::default().verbosity(Verbosity::Low),
        GenerationOptions::default().seed(1),
    ] {
        assert!(matches!(
            one(options),
            Err(ProviderError::UnsupportedOption(_))
        ));
    }

    // `parallel_tool_calls: false` joins the request's tool choice.
    let tool = crate::completion::ToolDefinition::new(
        crate::message::ToolName::new("lookup").expect("a name"),
        "Look a word up.",
        json!({"type": "object", "properties": {}}),
    );
    let body = sent(
        &wire(CLAUDE_OPUS_4_6),
        request(GenerationOptions::default().parallel_tool_calls(false)).tool(tool.clone()),
        Mode::Unary,
    )
    .expect("parallel tool use can be turned off");
    assert_eq!(
        body["tool_choice"],
        json!({"type": "auto", "disable_parallel_tool_use": true})
    );
    let body = sent(
        &wire(CLAUDE_OPUS_4_6),
        request(GenerationOptions::default().parallel_tool_calls(false))
            .tool(tool)
            .tool_choice(ToolChoice::Required),
        Mode::Unary,
    )
    .expect("a required choice takes the flag");
    assert_eq!(
        body["tool_choice"],
        json!({"type": "any", "disable_parallel_tool_use": true})
    );
}

#[test]
fn output_config_merges_effort_additional_params_and_the_schema_format_into_one_key() {
    let wire = wire(CLAUDE_OPUS_5_5);
    let high = || GenerationOptions::default().reasoning(Effort::High);

    // The mapped effort and the schema's format share one object.
    let body = sent(&wire, request(high()).output_schema(schema()), Mode::Unary).expect("encodes");
    assert_eq!(body["output_config"]["effort"], "high");
    assert_eq!(body["output_config"]["format"]["type"], "json_schema");

    // A raw effort overrides the mapped one, and unknown keys pass through.
    let body = sent(
        &wire,
        request(high())
            .output_schema(schema())
            .additional_params(json!({
                "output_config": {"effort": "low", "task_budget": {"tokens": 1000}}
            })),
        Mode::Unary,
    )
    .expect("encodes");
    assert_eq!(body["output_config"]["effort"], "low");
    assert_eq!(body["output_config"]["task_budget"]["tokens"], 1000);
    assert_eq!(body["output_config"]["format"]["type"], "json_schema");

    // `additional_params` alone still lands once.
    let body = sent(
        &wire,
        request(GenerationOptions::default())
            .additional_params(json!({"output_config": {"effort": "max"}})),
        Mode::Unary,
    )
    .expect("encodes");
    assert_eq!(body["output_config"], json!({"effort": "max"}));

    // No setting sends no `output_config`.
    let body = sent(&wire, request(GenerationOptions::default()), Mode::Unary).expect("encodes");
    assert!(body.get("output_config").is_none(), "{body}");
}

/// `additional_params` is above the request's own fields, so a raw format
/// merges over the schema's key by key, beside the mapped effort.
#[test]
fn a_raw_output_format_is_above_the_schemas() {
    let raw = json!({"type": "json_schema", "schema": {"additionalProperties": true}});
    let body = sent(
        &wire(CLAUDE_OPUS_5_5),
        request(GenerationOptions::default().reasoning(Effort::High))
            .output_schema(schema())
            .additional_params(json!({"output_config": {"format": raw}})),
        Mode::Unary,
    )
    .expect("encodes");
    assert_eq!(
        body["output_config"]["format"]["schema"]["additionalProperties"],
        true
    );
    assert_eq!(
        body["output_config"]["format"]["schema"]["properties"]["answer"]["type"],
        "string"
    );
    assert_eq!(body["output_config"]["effort"], "high");
}

/// Raw thinking keys merge into the mapped thinking, and a raw `type`
/// replaces the mapped one.
#[test]
fn thinking_merges_the_mapped_thinking_with_additional_params() {
    let wire = wire(CLAUDE_OPUS_5_5);
    let high = || GenerationOptions::default().reasoning(Effort::High);
    let body = sent(
        &wire,
        request(high()).additional_params(json!({
            "thinking": {
                "display": "summarized",
                "block_binding": {"prefix_mismatch_behavior": "error"}
            }
        })),
        Mode::Unary,
    )
    .expect("encodes");
    assert_eq!(
        body["thinking"],
        json!({
            "type": "adaptive",
            "display": "summarized",
            "block_binding": {"prefix_mismatch_behavior": "error"}
        })
    );

    let body = sent(
        &wire,
        request(high()).additional_params(json!({"thinking": {"type": "disabled"}})),
        Mode::Unary,
    )
    .expect("encodes");
    assert_eq!(body["thinking"], json!({"type": "disabled"}));
}

#[test]
fn adaptive_parameters_merge_schema_effort_tools_and_passthrough() {
    let body = sent(
        &wire(CLAUDE_SONNET_4_6),
        request(GenerationOptions::default().reasoning(Effort::Max))
            .output_schema(schema())
            .additional_params(json!({
                "thinking": {"display": "omitted"},
                "output_config": {"custom_option": true},
                "tools": [{"type": "web_search_20250305", "name": "web_search"}],
                "metadata": {"user_id": "test-only"}
            })),
        Mode::Unary,
    )
    .expect("encodes");
    assert_eq!(
        body["thinking"],
        json!({"type": "adaptive", "display": "omitted"})
    );
    assert_eq!(body["output_config"]["effort"], "max");
    assert_eq!(body["output_config"]["custom_option"], true);
    assert_eq!(body["output_config"]["format"]["schema"]["type"], "object");
    assert_eq!(body["tools"].as_array().map(Vec::len), Some(1));
    assert_eq!(body["metadata"]["user_id"], "test-only");
}

#[test]
fn a_streamed_body_is_the_unary_one_with_stream_set() {
    let wire = wire(CLAUDE_OPUS_4_8);
    let request = || {
        request(GenerationOptions::default().reasoning(Effort::High))
            .output_schema(schema())
            .additional_params(json!({"metadata": {"user_id": "test-only"}}))
    };
    let streamed = sent(&wire, request(), Mode::Streaming).expect("encodes");
    let mut unary = sent(&wire, request(), Mode::Unary).expect("encodes");
    unary["stream"] = json!(true);
    assert_eq!(streamed, unary);
    assert_eq!(
        streamed["output_config"]["format"]["schema"]["type"],
        "object"
    );
}

/// A gateway refuses a reasoning option no vendor page or recording
/// confirms, and passes raw thinking and effort through unchecked.
#[test]
fn gateways_refuse_unverified_reasoning_and_pass_raw_keys_through() {
    use crate::providers::anthropic::wire::ZAI;
    let zai = gateway(&ZAI, "glm-5");
    assert_eq!(
        refused(sent(
            &zai,
            request(GenerationOptions::default().reasoning(Effort::High)),
            Mode::Unary
        )),
        "reasoning"
    );
    let body = sent(
        &zai,
        request(GenerationOptions::default()).additional_params(json!({
            "thinking": {"type": "enabled"},
            "output_config": {"effort": "turbo"}
        })),
        Mode::Unary,
    )
    .expect("a gateway passes raw keys through");
    assert_eq!(body["thinking"], json!({"type": "enabled"}));
    assert_eq!(body["output_config"]["effort"], "turbo");
}

#[test]
fn a_dialect_answers_options_by_its_policy_not_its_name() {
    use crate::providers::anthropic::wire::{ANTHROPIC, compatible};
    let top_p = || request(GenerationOptions::default().top_p(0.5));
    let proxy = compatible(ANTHROPIC.name, "https://proxy.example", "PROXY_KEY", None);
    assert_eq!(
        refused(sent(
            &gateway(&proxy, CLAUDE_OPUS_4_6),
            top_p(),
            Mode::Unary
        )),
        "top_p",
        "a gateway borrowing a shipped name keeps the gateway policy"
    );

    let stated = compatible("acme", "https://api.acme.test", "ACME_API_KEY", None)
        .with_option_policy(ANTHROPIC.quirks.option_policy);
    let body = sent(&gateway(&stated, CLAUDE_OPUS_4_6), top_p(), Mode::Unary)
        .expect("Anthropic's policy sends it");
    assert_eq!(body["top_p"], 0.5);

    let swapped = ANTHROPIC.with_option_policy(proxy.quirks.option_policy);
    assert!(serde_json::to_value(ANTHROPIC).is_ok());
    assert!(
        serde_json::to_value(swapped).is_err(),
        "another policy is another dialect"
    );
}

#[test]
fn minimax_m4_messages_efforts_and_implicit_cache() {
    let model = gateway(&crate::providers::anthropic::wire::MINIMAX, "MiniMax-M4");
    for effort in [
        Effort::Low,
        Effort::Medium,
        Effort::High,
        Effort::XHigh,
        Effort::Max,
    ] {
        let body = sent(
            &model,
            request(
                GenerationOptions::default()
                    .reasoning(effort)
                    .cache(CacheRetention::Short)
                    .service_tier(ServiceTier::Default),
            )
            .preamble("Be brief."),
            Mode::Unary,
        )
        .expect("M4 takes this effort");
        assert_eq!(body["output_config"], json!({"effort": effort.as_str()}));
        assert!(body.get("service_tier").is_none());
        assert!(body["system"][0].get("cache_control").is_none());
        assert!(
            body["messages"][0]["content"][0]
                .get("cache_control")
                .is_none()
        );
    }
    assert_eq!(
        refused(sent(
            &model,
            request(GenerationOptions::default().service_tier(ServiceTier::Priority)),
            Mode::Unary
        )),
        "service_tier"
    );
}

#[test]
fn minimax_places_block_markers_for_a_short_cache() {
    use crate::providers::anthropic::wire::MINIMAX;
    let minimax = gateway(&MINIMAX, "MiniMax-M2.7");
    let body = sent(
        &minimax,
        CompletionRequest::new("hi")
            .preamble("Be brief.")
            .max_tokens(64)
            .cache(CacheRetention::Short),
        Mode::Unary,
    )
    .expect("encodes");
    assert!(body.get("cache_control").is_none(), "{body}");
    assert_eq!(
        body["system"][0]["cache_control"],
        json!({"type": "ephemeral"})
    );
    assert_eq!(
        body["messages"][0]["content"][0]["cache_control"],
        json!({"type": "ephemeral"})
    );
    assert_eq!(
        refused(sent(
            &minimax,
            request(GenerationOptions::default().cache(CacheRetention::Long)),
            Mode::Unary
        )),
        "cache"
    );
}

#[test]
fn a_cache_none_is_refused_when_the_wire_places_markers() {
    let placing = wire(CLAUDE_OPUS_4_6).with_prompt_caching();
    assert_eq!(
        refused(sent(
            &placing,
            request(GenerationOptions::default().cache(CacheRetention::None)),
            Mode::Unary
        )),
        "cache"
    );
    let body = sent(
        &wire(CLAUDE_OPUS_4_6),
        request(GenerationOptions::default().cache(CacheRetention::None)),
        Mode::Unary,
    )
    .expect("no marker is the default");
    assert!(body.get("cache_control").is_none(), "{body}");

    // Under `Ignore` a refused option is skipped with a warning.
    let body = sent(
        &placing,
        request(
            GenerationOptions::default()
                .cache(CacheRetention::None)
                .on_unsupported(OnUnsupported::Ignore),
        ),
        Mode::Unary,
    )
    .expect("skipped");
    assert!(body.get("cache_control").is_none(), "{body}");
}

/// Tools that only arrive through `additional_params.tools` still count:
/// `parallel_tool_calls(false)` sets the flag rather than being dropped.
#[test]
fn raw_tools_count_for_parallel_tool_calls() {
    let raw =
        json!({"tools": [{"name": "t", "description": "d", "input_schema": {"type": "object"}}]});
    let body = sent(
        &wire(CLAUDE_OPUS_4_6),
        request(GenerationOptions::default().parallel_tool_calls(false))
            .additional_params(raw.clone()),
        Mode::Unary,
    )
    .expect("raw tools can be called in parallel");
    assert_eq!(
        body["tool_choice"],
        json!({"type": "auto", "disable_parallel_tool_use": true})
    );
    assert_eq!(body["tools"].as_array().map(Vec::len), Some(1));

    let body = sent(
        &gateway(&XIAOMIMIMO, "mimo-v2-flash"),
        request(GenerationOptions::default().parallel_tool_calls(false)).additional_params(raw),
        Mode::Unary,
    )
    .expect("MiMo takes the flag for raw tools too");
    assert_eq!(
        body["tool_choice"],
        json!({"type": "auto", "disable_parallel_tool_use": true})
    );
}

/// A Claude model the catalog says does not reason (an override can say
/// so) is answered by the shared rule: `Off` sends no thinking, and an
/// effort or budget is refused because the model does not reason.
#[test]
fn a_model_that_does_not_reason_is_answered_by_the_shared_rule() {
    use crate::catalog::{ModelFacts, ModelSpec, ReasoningSupport};
    use crate::providers::registry::ProviderId;

    let anthropic = ProviderId::catalog("anthropic").expect("a known vendor");
    let spec = ModelSpec::new(anthropic, CLAUDE_HAIKU_4_5).with_reasoning(ReasoningSupport::None);
    let wire = wire(CLAUDE_HAIKU_4_5).with_facts(ModelFacts::new(spec));

    let off = sent(
        &wire,
        request(GenerationOptions::default().reasoning(Reasoning::Off)),
        Mode::Unary,
    )
    .expect("off is taken");
    assert_eq!(off.get("thinking"), None, "{off}");

    for reasoning in [Reasoning::Budget { tokens: 1024 }, Effort::High.into()] {
        match sent(
            &wire,
            request(GenerationOptions::default().reasoning(reasoning)),
            Mode::Unary,
        ) {
            Err(ProviderError::UnsupportedOption(option)) => {
                assert_eq!(option.option, "reasoning");
                assert_eq!(option.reason, "the model does not reason", "{reasoning:?}");
            }
            other => panic!("expected a refusal of {reasoning:?}, got {other:?}"),
        }
    }
}

/// Ollama's Messages endpoint takes thinking off, an effort it knows,
/// `top_p` and `stop_sequences`, and refuses what it does not read.
#[test]
fn ollama_takes_the_options_its_messages_endpoint_reads() {
    use crate::providers::anthropic::wire::OLLAMA;
    let ollama = gateway(&OLLAMA, "qwen3");
    let body = |options| sent(&ollama, request(options), Mode::Unary);
    let sent_body = body(
        GenerationOptions::default()
            .reasoning(Reasoning::Effort(Effort::High))
            .top_p(0.9)
            .stop(["END"]),
    )
    .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(
        sent_body.get("output_config"),
        Some(&json!({"effort": "high"}))
    );
    assert_eq!(sent_body.get("top_p"), Some(&json!(0.9)));
    assert_eq!(sent_body.get("stop_sequences"), Some(&json!(["END"])));
    let off = body(GenerationOptions::default().reasoning(Reasoning::Off))
        .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(off.get("thinking"), Some(&json!({"type": "disabled"})));
    for options in [
        GenerationOptions::default().reasoning(Reasoning::Effort(Effort::Max)),
        GenerationOptions::default().reasoning(Reasoning::Budget { tokens: 1024 }),
    ] {
        assert_eq!(refused(body(options)), "reasoning");
    }
    assert_eq!(refused(body(GenerationOptions::default().seed(7))), "seed");
}

/// Ollama's Messages endpoint reads no `output_config.format`, so a schema is
/// not sent there and the wire does not claim native structured output.
#[test]
fn ollama_sends_no_output_format() {
    use crate::providers::anthropic::wire::OLLAMA;
    let ollama = gateway(&OLLAMA, "qwen3");
    let body = sent(
        &ollama,
        request(GenerationOptions::default()).output_schema(schema()),
        Mode::Unary,
    )
    .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(body.get("output_config"), None);
    let composes = |wire: &Messages| {
        wire.describe()
            .capabilities
            .completion
            .composes_native_output_with_tools
    };
    assert!(!composes(&ollama));
    assert!(composes(&wire(CLAUDE_SONNET_4_6)));
    let anthropic = sent(
        &wire(CLAUDE_SONNET_4_6),
        request(GenerationOptions::default()).output_schema(schema()),
        Mode::Unary,
    )
    .unwrap_or_else(|error| panic!("{error}"));
    assert!(anthropic.pointer("/output_config/format").is_some());
}
