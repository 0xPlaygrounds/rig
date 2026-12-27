use serde_json::{Value, json};

use super::*;
use crate::completion::{GenerationOptions, OnUnsupported, Verbosity};
use crate::error::ProviderError;
use crate::operation::Completion;
use crate::providers::anthropic::completion::{
    CLAUDE_FABLE_5, CLAUDE_FABLE_5_2, CLAUDE_HAIKU_4_5, CLAUDE_OPUS_4_6, CLAUDE_OPUS_4_8,
    CLAUDE_OPUS_5, CLAUDE_OPUS_5_5, CLAUDE_OPUS_5_6, CLAUDE_SONNET_4_6, CLAUDE_SONNET_5,
    CLAUDE_SONNET_5_5, CLAUDE_SONNET_5_6,
};
use crate::providers::anthropic::wire::{
    ANTHROPIC, AnthropicConfig, MINIMAX, OLLAMA, XIAOMIMIMO, ZAI, compatible,
};
use crate::wire::{Body, Mode, Operation, Wire};

fn wire(model: &str) -> Messages {
    AnthropicConfig::new("sk-test").completion(model)
}

fn gateway(dialect: &crate::providers::anthropic::Dialect, model: &str) -> Messages {
    AnthropicConfig::with_key(dialect, "sk-test").completion(model)
}

fn opts() -> GenerationOptions {
    GenerationOptions::default()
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

fn sent(wire: &Messages, request: CompletionRequest, mode: Mode) -> Result<Value, ProviderError> {
    let request = Completion::prepare(request, &wire.describe())?;
    let encoded = wire.encode(request, mode)?;
    let Body::Bytes(bytes) = encoded.request.body() else {
        return Err(ProviderError::request("a Messages body is JSON"));
    };
    Ok(serde_json::from_slice(bytes)?)
}

fn unary(wire: &Messages, req: CompletionRequest) -> Result<Value, ProviderError> {
    sent(wire, req, Mode::Unary)
}

fn unary_ok(wire: &Messages, req: CompletionRequest) -> Value {
    unary(wire, req).expect("encodes")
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

#[test]
fn thinking_caps_budgets_and_raw_passthrough() {
    let context = json!({"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]});
    for mode in [Mode::Unary, Mode::Streaming] {
        for (model, r) in [
            (CLAUDE_OPUS_4_6, Reasoning::Effort(Effort::High)),
            (CLAUDE_HAIKU_4_5, Reasoning::Budget { tokens: 1024 }),
        ] {
            let body = sent(&wire(model), request(opts().reasoning(r)), mode).expect("encodes");
            assert_eq!(body["max_tokens"], 2048);
        }
        for cap in [512, 1024] {
            let req = request(opts().reasoning(Reasoning::Budget { tokens: 1024 })).max_tokens(cap);
            assert_eq!(
                refused(sent(&wire(CLAUDE_HAIKU_4_5), req, mode)),
                "reasoning"
            );
        }
        for model in [CLAUDE_HAIKU_4_5, "custom-model"] {
            let default = sent(&wire(model), request(opts()), mode).expect("encodes");
            assert!(default.get("speed").is_none() && default.get("context_management").is_none());
            let raw = json!({"speed": "fast", "context_management": context, "thinking": {"type": "enabled", "budget_tokens": 1024}});
            let body =
                sent(&wire(model), request(opts()).additional_params(raw), mode).expect("encodes");
            assert_eq!(body["speed"], "fast");
            assert_eq!(body["context_management"], context);
            assert_eq!(body["thinking"]["type"], "enabled");
        }
    }

    let mut w = wire("custom-model");
    w.default_max_tokens = Some(2048);
    let req = CompletionRequest::new("Answer the question")
        .options(opts().reasoning(Reasoning::Budget { tokens: 4096 }));
    assert_eq!(refused(unary(&w, req)), "reasoning");
}

#[test]
fn catalog_and_reasoning_matrix() {
    let spec = |m: &str| super::super::completion::spec(crate::catalog::ModelFacts::builtin(), m);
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
    assert_eq!(
        spec(CLAUDE_SONNET_5_5)
            .expect("listed")
            .compat
            .thinking_off
            .as_deref(),
        Some("between_tools")
    );
    // Claude Sonnet 5.6 answers `between_tools` with an error, and thinks less
    // by default than Claude Sonnet 5.5.
    for m in [CLAUDE_OPUS_5_6, CLAUDE_SONNET_5_6] {
        let listed = spec(m).expect("listed");
        assert_eq!(listed.compat, spec(CLAUDE_OPUS_5_5).expect("listed").compat);
        assert_eq!(
            listed.reasoning.default_effort(),
            Some(Effort::Medium),
            "{m}"
        );
    }
    for (m, can_disable) in [
        ("claude-opus-5-5-20260101", Some(false)),
        (CLAUDE_SONNET_5_6, Some(false)),
        (CLAUDE_FABLE_5, Some(false)),
        (CLAUDE_OPUS_5, Some(true)),
    ] {
        assert_eq!(
            spec(m).expect("listed").reasoning.can_disable(),
            can_disable,
            "{m}"
        );
    }
    assert!(spec("claude-opus-5-50").is_none() && spec("custom-model").is_none());

    let reason = |m: &str, r: Reasoning| unary(&wire(m), request(opts().reasoning(r)));
    for (m, effort) in [
        (CLAUDE_OPUS_4_6, Effort::Max),
        (CLAUDE_SONNET_4_6, Effort::Max),
        (CLAUDE_OPUS_4_8, Effort::XHigh),
        (CLAUDE_OPUS_4_8, Effort::Max),
        (CLAUDE_SONNET_5, Effort::Low),
        (CLAUDE_OPUS_5_5, Effort::Medium),
        (CLAUDE_OPUS_5_6, Effort::Max),
        (CLAUDE_SONNET_5_6, Effort::Low),
        (CLAUDE_FABLE_5_2, Effort::Max),
        ("custom-model", Effort::High),
        ("custom-model", Effort::Max),
    ] {
        let body = reason(m, Reasoning::Effort(effort)).expect("level taken");
        assert_eq!(body["thinking"]["type"], "adaptive", "{m}");
        assert_eq!(body["output_config"]["effort"], effort.as_str(), "{m}");
    }
    let opus45 = reason("claude-opus-4-5", Reasoning::Effort(Effort::High)).expect("Opus 4.5");
    assert_eq!(opus45["output_config"], json!({"effort": "high"}));
    assert!(opus45.get("thinking").is_none());

    for (m, off) in [
        (CLAUDE_HAIKU_4_5, json!({"type": "disabled"})),
        (CLAUDE_OPUS_5, json!({"type": "disabled"})),
        (CLAUDE_SONNET_5_5, json!({"type": "between_tools"})),
    ] {
        assert_eq!(
            reason(m, Reasoning::Off).expect("off")["thinking"],
            off,
            "{m}"
        );
    }
    assert_eq!(
        reason(CLAUDE_OPUS_4_6, Reasoning::Budget { tokens: 1024 }).expect("budget")["thinking"],
        json!({"type": "enabled", "budget_tokens": 1024})
    );

    for (m, r) in [
        (CLAUDE_OPUS_5_5, Reasoning::Off),
        (CLAUDE_OPUS_5_6, Reasoning::Off),
        (CLAUDE_SONNET_5_6, Reasoning::Off),
        (CLAUDE_FABLE_5, Reasoning::Off),
        (CLAUDE_FABLE_5_2, Reasoning::Off),
        (CLAUDE_HAIKU_4_5, Reasoning::Effort(Effort::High)),
        (CLAUDE_HAIKU_4_5, Reasoning::Effort(Effort::Max)),
        (CLAUDE_OPUS_4_6, Reasoning::Effort(Effort::XHigh)),
        (CLAUDE_OPUS_4_8, Reasoning::Effort(Effort::Minimal)),
        (CLAUDE_OPUS_4_8, Reasoning::Budget { tokens: 2048 }),
        (CLAUDE_HAIKU_4_5, Reasoning::Budget { tokens: 512 }),
        (CLAUDE_HAIKU_4_5, Reasoning::Budget { tokens: 4096 }),
    ] {
        assert_eq!(refused(reason(m, r)), "reasoning", "{m}: {r:?}");
    }
    for m in [CLAUDE_FABLE_5_2, CLAUDE_OPUS_5_6, CLAUDE_SONNET_5_6] {
        let top_p = unary(&wire(m), request(opts().top_p(0.5)));
        assert_eq!(refused(top_p), "top_p", "{m}");
    }

    for m in [
        "claude-opus-4-0",
        "claude-opus-4-1",
        "claude-sonnet-4-0",
        "claude-opus-4-1-20250805",
        "claude-sonnet-4-20250514",
    ] {
        for e in [
            Effort::Low,
            Effort::Medium,
            Effort::High,
            Effort::XHigh,
            Effort::Max,
        ] {
            assert_eq!(refused(reason(m, e.into())), "reasoning", "{m}");
        }
        assert_eq!(
            reason(m, Reasoning::Budget { tokens: 1024 }).expect("budget")["thinking"]["budget_tokens"],
            1024,
            "{m}"
        );
    }
    for m in ["claude-opus-4-0", "claude-opus-4-1", "claude-sonnet-4-0"] {
        let capture = crate::test_utils::TraceCapture::default();
        let body = tracing::subscriber::with_default(capture.subscriber(), || {
            unary_ok(
                &wire(m),
                request(
                    opts()
                        .reasoning(Effort::High)
                        .on_unsupported(OnUnsupported::Ignore),
                ),
            )
        });
        assert!(
            body.get("thinking").is_none() && body.get("output_config").is_none(),
            "{m}: {body}"
        );
        let warnings = capture.warnings();
        assert_eq!(warnings.len(), 1, "{m}: {warnings:?}");
        assert!(
            warnings[0].contains("option=reasoning") && warnings[0].contains(m),
            "{warnings:?}"
        );
    }

    use crate::catalog::{ModelFacts, ModelSpec, ReasoningSupport};
    let anthropic = crate::providers::registry::ProviderId::catalog("anthropic").expect("known");
    let no_reason = wire(CLAUDE_HAIKU_4_5).with_facts(ModelFacts::new(
        ModelSpec::new(anthropic, CLAUDE_HAIKU_4_5).with_reasoning(ReasoningSupport::None),
    ));
    assert!(
        unary_ok(&no_reason, request(opts().reasoning(Reasoning::Off)))
            .get("thinking")
            .is_none()
    );
    for r in [Reasoning::Budget { tokens: 1024 }, Effort::High.into()] {
        match unary(&no_reason, request(opts().reasoning(r))) {
            Err(ProviderError::UnsupportedOption(o)) => {
                assert_eq!(o.option, "reasoning");
                assert_eq!(o.reason, "the model does not reason", "{r:?}");
            }
            other => panic!("expected refusal of {r:?}, got {other:?}"),
        }
    }
}

/// As on MiniMax's other wires, a model takes the efforts its catalog entry
/// lists, and `encode` alone refuses any other.
#[test]
fn a_minimax_model_takes_the_efforts_its_entry_lists() {
    let effort = |level: Effort| request(opts().reasoning(level));
    let refuses = |wire: &Messages, level| wire.encode(effort(level), Mode::Unary).is_err();
    for model in [
        "MiniMax-M4",
        "MiniMax-M4-Highspeed",
        "MiniMax-M3.1-unlisted",
    ] {
        let wire = gateway(&MINIMAX, model);
        let body = unary_ok(&wire, effort(Effort::XHigh));
        assert_eq!(body["output_config"]["effort"], "xhigh", "{model}");
        assert!(refuses(&wire, Effort::Minimal), "{model}");
        let tier = |tier| request(opts().service_tier(tier));
        assert!(
            unary_ok(&wire, tier(ServiceTier::Default))
                .get("service_tier")
                .is_none()
        );
        assert_eq!(
            refused(unary(&wire, tier(ServiceTier::Priority))),
            "service_tier"
        );
    }
    let m3 = gateway(&MINIMAX, "MiniMax-M3");
    let body = unary_ok(&m3, request(opts().service_tier(ServiceTier::Priority)));
    assert_eq!(body["service_tier"], "priority");
    assert!(!refuses(&gateway(&MINIMAX, "DeepSeek-Flash"), Effort::High));
    for model in ["MiniMax-M3", "MiniMax-M5-unlisted"] {
        assert!(refuses(&gateway(&MINIMAX, model), Effort::High), "{model}");
    }
    let only_high = {
        let vendor = crate::providers::registry::ProviderId::catalog("minimax");
        let mut spec =
            crate::catalog::ModelSpec::new(vendor.expect("a catalog provider"), "MiniMax-M4");
        spec.reasoning = crate::catalog::ReasoningSupport::Listed {
            levels: vec![Effort::High],
            budget: None,
            can_disable: false,
            default: None,
        };
        crate::catalog::ModelFacts::new(spec)
    };
    let narrow = gateway(&MINIMAX, "MiniMax-M4").with_facts(only_high);
    assert!(!refuses(&narrow, Effort::High));
    assert!(refuses(&narrow, Effort::Low));
}

#[test]
fn the_priority_tier_is_fast_mode_where_the_model_has_it() {
    let fast = || request(opts().service_tier(ServiceTier::Priority));
    let sent = wire("claude-opus-5-5").encode(fast(), Mode::Unary);
    let sent = sent.expect("a fast request").request;
    let betas = sent.headers().get("anthropic-beta");
    let betas = betas.and_then(|betas| betas.to_str().ok());
    assert!(betas.is_some_and(|betas| betas.contains("fast-mode-2026-02-01")));
    let body = unary_ok(&wire("claude-opus-5-5"), fast());
    assert_eq!(body["speed"], "fast");
    assert!(body.get("service_tier").is_none());
    assert_eq!(
        refused(unary(&wire("claude-sonnet-5-5"), fast())),
        "service_tier"
    );
}

#[test]
fn the_remaining_options_take_their_documented_cells() {
    let w = wire(CLAUDE_OPUS_4_6);
    let one = |o: GenerationOptions| unary(&w, request(o));
    assert_eq!(one(opts().top_p(0.5)).expect("top_p")["top_p"], 0.5);
    assert_eq!(
        refused(unary(&w, request(opts().top_p(0.5)).temperature(0.2))),
        "top_p"
    );
    assert_eq!(
        one(opts().stop(["END"])).expect("stop")["stop_sequences"],
        json!(["END"])
    );
    assert_eq!(
        one(opts().service_tier(ServiceTier::Auto)).expect("auto")["service_tier"],
        "auto"
    );
    for o in [
        opts().service_tier(ServiceTier::Priority),
        opts().service_tier(ServiceTier::Flex),
        opts().verbosity(Verbosity::Low),
        opts().seed(1),
    ] {
        assert!(matches!(one(o), Err(ProviderError::UnsupportedOption(_))));
    }
    let tool = crate::completion::ToolDefinition::new(
        crate::message::ToolName::new("lookup").expect("name"),
        "Look a word up.",
        json!({"type": "object", "properties": {}}),
    );
    assert_eq!(
        unary_ok(
            &w,
            request(opts().parallel_tool_calls(false)).tool(tool.clone())
        )["tool_choice"],
        json!({"type": "auto", "disable_parallel_tool_use": true})
    );
    assert_eq!(
        unary_ok(
            &w,
            request(opts().parallel_tool_calls(false))
                .tool(tool)
                .tool_choice(ToolChoice::Required)
        )["tool_choice"],
        json!({"type": "any", "disable_parallel_tool_use": true})
    );
}

#[test]
fn output_config_thinking_and_passthrough_merging() {
    let w = wire(CLAUDE_OPUS_5_5);
    let high = || opts().reasoning(Effort::High);

    let b = unary_ok(&w, request(high()).output_schema(schema()));
    assert_eq!(b["output_config"]["effort"], "high");
    assert_eq!(b["output_config"]["format"]["type"], "json_schema");

    let b = unary_ok(
        &w,
        request(high()).output_schema(schema()).additional_params(
            json!({"output_config": {"effort": "low", "task_budget": {"tokens": 1000}}}),
        ),
    );
    assert_eq!(b["output_config"]["effort"], "low");
    assert_eq!(b["output_config"]["task_budget"]["tokens"], 1000);
    assert_eq!(b["output_config"]["format"]["type"], "json_schema");

    assert_eq!(
        unary_ok(
            &w,
            request(opts()).additional_params(json!({"output_config": {"effort": "max"}}))
        )["output_config"],
        json!({"effort": "max"})
    );
    assert!(unary_ok(&w, request(opts())).get("output_config").is_none());

    let raw_fmt = json!({"type": "json_schema", "schema": {"additionalProperties": true}});
    let b = unary_ok(
        &w,
        request(high())
            .output_schema(schema())
            .additional_params(json!({"output_config": {"format": raw_fmt}})),
    );
    assert_eq!(
        b["output_config"]["format"]["schema"]["additionalProperties"],
        true
    );
    assert_eq!(
        b["output_config"]["format"]["schema"]["properties"]["answer"]["type"],
        "string"
    );
    assert_eq!(b["output_config"]["effort"], "high");

    let b = unary_ok(&w, request(high()).additional_params(json!({"thinking": {"display": "summarized", "block_binding": {"prefix_mismatch_behavior": "error"}}})));
    assert_eq!(
        b["thinking"],
        json!({"type": "adaptive", "display": "summarized", "block_binding": {"prefix_mismatch_behavior": "error"}})
    );
    assert_eq!(
        unary_ok(
            &w,
            request(high()).additional_params(json!({"thinking": {"type": "disabled"}}))
        )["thinking"],
        json!({"type": "disabled"})
    );

    let b = unary_ok(
        &wire(CLAUDE_SONNET_4_6),
        request(opts().reasoning(Effort::Max))
            .output_schema(schema())
            .additional_params(json!({
                "thinking": {"display": "omitted"},
                "output_config": {"custom_option": true},
                "tools": [{"type": "web_search_20250305", "name": "web_search"}],
                "metadata": {"user_id": "test-only"}
            })),
    );
    assert_eq!(
        b["thinking"],
        json!({"type": "adaptive", "display": "omitted"})
    );
    assert_eq!(b["output_config"]["effort"], "max");
    assert_eq!(b["output_config"]["custom_option"], true);
    assert_eq!(b["output_config"]["format"]["schema"]["type"], "object");
    assert_eq!(b["tools"].as_array().map(Vec::len), Some(1));
    assert_eq!(b["metadata"]["user_id"], "test-only");

    let w48 = wire(CLAUDE_OPUS_4_8);
    let req = || {
        request(high())
            .output_schema(schema())
            .additional_params(json!({"metadata": {"user_id": "test-only"}}))
    };
    let streamed = sent(&w48, req(), Mode::Streaming).expect("encodes");
    let mut u = unary_ok(&w48, req());
    u["stream"] = json!(true);
    assert_eq!(streamed, u);
    assert_eq!(
        streamed["output_config"]["format"]["schema"]["type"],
        "object"
    );
}

/// OpenCode's Messages models take the efforts the catalog lists for them
/// there, spelled as each model takes them.
#[test]
fn opencode_takes_the_efforts_its_own_entries_list() {
    use crate::providers::anthropic::wire::{Dialect, OPENCODE, OPENCODE_GO, compatible};
    let effort = |level: Effort| request(opts().reasoning(level));
    let refuses = |wire: &Messages, options| wire.encode(request(options), Mode::Unary).is_err();
    let opus = gateway(&OPENCODE, CLAUDE_OPUS_5_6);
    let body = unary_ok(&opus, effort(Effort::High));
    assert_eq!(body["thinking"]["type"], "adaptive");
    assert_eq!(body["output_config"]["effort"], "high");
    let qwen = gateway(&OPENCODE_GO, "qwen3.8-flash");
    let body = unary_ok(&qwen, effort(Effort::Low));
    assert_eq!(body["output_config"]["effort"], "low");
    assert!(body.get("thinking").is_none(), "{body}");

    assert!(refuses(&qwen, opts().reasoning(Effort::High)));
    assert!(refuses(&opus, opts().reasoning(Reasoning::Off)));
    assert!(refuses(
        &opus,
        opts().reasoning(Reasoning::Budget { tokens: 2048 })
    ));
    assert!(refuses(&opus, opts().reasoning(Effort::High).top_p(0.5)));
    const NAMESAKE: Dialect = compatible("opencode", "https://proxy.example", "KEY", None);
    let proxied = gateway(&NAMESAKE, CLAUDE_OPUS_5_6);
    assert!(refuses(&proxied, opts().reasoning(Effort::High)));
}

#[test]
fn dialect_and_gateway_option_policies() {
    let zai = gateway(&ZAI, "glm-5");
    assert_eq!(
        refused(unary(&zai, request(opts().reasoning(Effort::High)))),
        "reasoning"
    );
    let b = unary_ok(
        &zai,
        request(opts()).additional_params(
            json!({"thinking": {"type": "enabled"}, "output_config": {"effort": "turbo"}}),
        ),
    );
    assert_eq!(b["thinking"], json!({"type": "enabled"}));
    assert_eq!(b["output_config"]["effort"], "turbo");

    let top_p = || request(opts().top_p(0.5));
    let proxy = compatible(ANTHROPIC.name, "https://proxy.example", "PROXY_KEY", None);
    assert_eq!(
        refused(unary(&gateway(&proxy, CLAUDE_OPUS_4_6), top_p())),
        "top_p"
    );
    let stated = compatible("acme", "https://api.acme.test", "ACME_API_KEY", None)
        .with_option_policy(ANTHROPIC.quirks.option_policy);
    assert_eq!(
        unary_ok(&gateway(&stated, CLAUDE_OPUS_4_6), top_p())["top_p"],
        0.5
    );
    assert!(serde_json::to_value(ANTHROPIC).is_ok());
    assert!(
        serde_json::to_value(ANTHROPIC.with_option_policy(proxy.quirks.option_policy)).is_err()
    );

    let minimax = gateway(&MINIMAX, "MiniMax-M2.7");
    let b = unary_ok(
        &minimax,
        CompletionRequest::new("hi")
            .preamble("Be brief.")
            .max_tokens(64)
            .cache(CacheRetention::Short),
    );
    assert!(b.get("cache_control").is_none());
    assert_eq!(
        b["system"][0]["cache_control"],
        json!({"type": "ephemeral"})
    );
    assert_eq!(
        b["messages"][0]["content"][0]["cache_control"],
        json!({"type": "ephemeral"})
    );
    assert_eq!(
        refused(unary(&minimax, request(opts().cache(CacheRetention::Long)))),
        "cache"
    );

    let placing = wire(CLAUDE_OPUS_4_6).with_prompt_caching();
    assert_eq!(
        refused(unary(&placing, request(opts().cache(CacheRetention::None)))),
        "cache"
    );
    assert!(
        unary_ok(
            &wire(CLAUDE_OPUS_4_6),
            request(opts().cache(CacheRetention::None))
        )
        .get("cache_control")
        .is_none()
    );
    assert!(
        unary_ok(
            &placing,
            request(
                opts()
                    .cache(CacheRetention::None)
                    .on_unsupported(OnUnsupported::Ignore)
            )
        )
        .get("cache_control")
        .is_none()
    );

    let raw =
        json!({"tools": [{"name": "t", "description": "d", "input_schema": {"type": "object"}}]});
    let expected = json!({"type": "auto", "disable_parallel_tool_use": true});
    for w in [wire(CLAUDE_OPUS_4_6), gateway(&XIAOMIMIMO, "mimo-v2-flash")] {
        let b = unary_ok(
            &w,
            request(opts().parallel_tool_calls(false)).additional_params(raw.clone()),
        );
        assert_eq!(b["tool_choice"], expected);
        assert_eq!(b["tools"].as_array().map(Vec::len), Some(1));
    }

    let ollama = gateway(&OLLAMA, "qwen3");
    let b = unary_ok(
        &ollama,
        request(
            opts()
                .reasoning(Reasoning::Effort(Effort::High))
                .top_p(0.9)
                .stop(["END"]),
        ),
    );
    assert_eq!(b["output_config"], json!({"effort": "high"}));
    assert_eq!(b["top_p"], 0.9);
    assert_eq!(b["stop_sequences"], json!(["END"]));
    assert_eq!(
        unary_ok(&ollama, request(opts().reasoning(Reasoning::Off)))["thinking"],
        json!({"type": "disabled"})
    );
    for (o, name) in [
        (
            opts().reasoning(Reasoning::Effort(Effort::Max)),
            "reasoning",
        ),
        (
            opts().reasoning(Reasoning::Budget { tokens: 1024 }),
            "reasoning",
        ),
        (opts().seed(7), "seed"),
    ] {
        assert_eq!(refused(unary(&ollama, request(o))), name);
    }
    assert!(
        unary_ok(&ollama, request(opts()).output_schema(schema()))
            .get("output_config")
            .is_none()
    );
    let composes = |w: &Messages| {
        w.describe()
            .capabilities
            .completion
            .composes_native_output_with_tools
    };
    assert!(!composes(&ollama) && composes(&wire(CLAUDE_SONNET_4_6)));
    assert!(
        unary_ok(
            &wire(CLAUDE_SONNET_4_6),
            request(opts()).output_schema(schema())
        )
        .pointer("/output_config/format")
        .is_some()
    );
}

/// Fast mode follows the catalog, a caller's own entry included. Anthropic
/// no longer offers it on Claude Opus 4.8.
#[test]
fn fast_mode_is_offered_where_the_catalog_lists_it() {
    let fast = serde_json::Map::from_iter([("speed".to_owned(), json!("fast"))]);
    let refused =
        |wire: &Messages| !claude_refused_fields(wire, &request(opts()), &fast).is_empty();
    let listed: Vec<_> = crate::catalog::Catalog::builtin()
        .iter()
        .filter(|spec| spec.provider.vendor() == "anthropic")
        .collect();
    let offered = |spec: &crate::catalog::ModelSpec| spec.details.modes.contains_key("fast");
    assert!(listed.iter().any(|spec| offered(spec)));
    for spec in &listed {
        assert_eq!(refused(&wire(&spec.id)), !offered(spec), "{}", spec.id);
    }

    let mut spec = listed[0].clone();
    for modes in [vec![], vec![("fast".to_owned(), Default::default())]] {
        spec.details.modes = modes.into_iter().collect();
        let bound = wire(&spec.id).with_facts(crate::catalog::ModelFacts::new(spec.clone()));
        assert_eq!(refused(&bound), !offered(&spec));
    }
}

#[test]
fn cache_retention_accepts_exact_five_minute_and_one_hour_durations() {
    use std::time::Duration;

    let w = wire(CLAUDE_SONNET_5);
    let five_m = unary_ok(
        &w,
        request(opts().cache(CacheRetention::For(Duration::from_secs(300)))),
    );
    assert_eq!(
        five_m.get("cache_control"),
        Some(&json!({"type": "ephemeral"}))
    );

    let one_h = unary_ok(
        &w,
        request(opts().cache(CacheRetention::For(Duration::from_secs(3600)))),
    );
    assert_eq!(
        one_h.get("cache_control"),
        Some(&json!({"type": "ephemeral", "ttl": "1h"}))
    );

    assert_eq!(
        refused(unary(
            &w,
            request(opts().cache(CacheRetention::For(Duration::from_secs(600)))),
        )),
        "cache"
    );

    // OpenCode gateways map cache control for Claude models that list caching.
    let opencode = gateway(
        &crate::providers::anthropic::wire::OPENCODE,
        "claude-haiku-5-5",
    );
    let oc_1h = unary_ok(&opencode, request(opts().cache(CacheRetention::Long)));
    assert_eq!(
        oc_1h.get("cache_control"),
        Some(&json!({"type": "ephemeral", "ttl": "1h"}))
    );
}
