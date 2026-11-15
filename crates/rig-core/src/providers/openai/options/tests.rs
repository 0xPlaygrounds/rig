use std::time::Duration;

use serde_json::{Value, json};

use super::*;
use crate::catalog::{Catalog, ModelFacts, ReasoningSupport};
use crate::completion::{
    CacheMode, GenerationOptions, OnUnsupported, ToolDefinition, Verbosity,
    options::collect_refusals,
};
use crate::error::ProviderError;
use crate::json_utils::remove_preserving_order;
use crate::message::{Message, ToolName};
use crate::operation::Completion;
use crate::providers::openai::completion::{
    GPT_6_1_SOL, GPT_6_1_TERRA, GPT_6_2_ASTRA, GPT_6_2_SOL, GPT_6_3_ASTRA, GPT_6_ASTRA, GPT_6_LUNA,
    GPT_6_SOL,
};
use crate::providers::openai::responses_api::wire::Responses as ResponsesWire;
use crate::providers::openai::wire::{
    AZURE, Chat, DEEPSEEK, DOUBLEWORD, Dialect, GROQ, MINIMAX, MISTRAL, MOONSHOT, OLLAMA, OPENAI,
    OPENROUTER, OpenAIConfig, VENICE,
};
use crate::wire::{Body, Mode, Wire};

const ALL_REASONINGS: [Reasoning; 8] = [
    Reasoning::Off,
    Reasoning::Effort(Effort::Minimal),
    Reasoning::Effort(Effort::Low),
    Reasoning::Effort(Effort::Medium),
    Reasoning::Effort(Effort::High),
    Reasoning::Effort(Effort::XHigh),
    Reasoning::Effort(Effort::Max),
    Reasoning::Budget { tokens: 1024 },
];

fn chat(dialect: &Dialect, model: &str) -> Chat {
    Chat::new(OpenAIConfig::with_key(dialect, "sk-test"), model)
}

fn responses(dialect: &Dialect, model: &str) -> ResponsesWire {
    ResponsesWire::new(OpenAIConfig::with_key(dialect, "sk-test"), model)
}

fn opts() -> GenerationOptions {
    GenerationOptions::default()
}

fn req(options: GenerationOptions) -> CompletionRequest {
    CompletionRequest::new("hi").max_tokens(16).options(options)
}

fn encode_prepared<W>(wire: &W, request: CompletionRequest) -> Result<Value, ProviderError>
where
    W: Wire<Op = Completion, Payload = crate::wire::Encoded>,
{
    crate::test_utils::provider_extensions::encoded_body(wire, request, Mode::Unary)
}

fn encode_raw<W>(wire: &W, request: CompletionRequest) -> Result<Value, String>
where
    W: Wire<Op = Completion, Payload = crate::wire::Encoded>,
{
    let encoded = wire
        .encode(request, Mode::Unary)
        .map_err(|e| e.to_string())?;
    let Body::Bytes(bytes) = encoded.request.body() else {
        return Err("expected JSON body".to_owned());
    };
    serde_json::from_slice(bytes).map_err(|e| e.to_string())
}

fn sent<W>(wire: &W, options: GenerationOptions) -> Result<Value, ProviderError>
where
    W: Wire<Op = Completion, Payload = crate::wire::Encoded>,
{
    encode_prepared(wire, req(options))
}

fn refused(result: Result<Value, ProviderError>) -> Option<&'static str> {
    match result {
        Err(ProviderError::UnsupportedOption(option)) => match option.option {
            std::borrow::Cow::Borrowed(name) => Some(name),
            std::borrow::Cow::Owned(name) => panic!("a GenerationOptions field, got {name}"),
        },
        _ => None,
    }
}

fn refusal(result: Result<Value, ProviderError>) -> (String, String, String) {
    match result {
        Err(ProviderError::UnsupportedOption(r)) => (r.option.into_owned(), r.provider, r.model),
        other => panic!("expected an unsupported option, got {other:?}"),
    }
}

fn assert_refused(result: Result<Value, ProviderError>, expected: &str, ctx: &str) {
    assert_eq!(refused(result), Some(expected), "{ctx}");
}

fn assert_sent<W>(
    wire: &W,
    options: GenerationOptions,
    present: &[(&str, Value)],
    absent: &[&str],
    ctx: &str,
) where
    W: Wire<Op = Completion, Payload = crate::wire::Encoded>,
{
    let body = sent(wire, options).unwrap_or_else(|e| panic!("{ctx}: {e}"));
    for (k, v) in present {
        assert_eq!(body[*k], *v, "{ctx}: key `{k}` in {body}");
    }
    for k in absent {
        assert!(body.get(*k).is_none(), "{ctx}: unexpected `{k}` in {body}");
    }
}

fn sent_with_warnings<W>(wire: &W, request: CompletionRequest) -> (Value, Vec<String>)
where
    W: Wire<Op = Completion, Payload = crate::wire::Encoded>,
{
    let capture = crate::test_utils::TraceCapture::default();
    let body =
        tracing::subscriber::with_default(capture.subscriber(), || encode_prepared(wire, request))
            .unwrap_or_else(|error| panic!("{error}"));
    (body, capture.warnings())
}

fn base_req(additional_params: Option<Value>) -> CompletionRequest {
    CompletionRequest::new("hi").additional_params(additional_params)
}

fn with_tool(request: CompletionRequest) -> CompletionRequest {
    request.tool(ToolDefinition::new(
        ToolName::new("lookup").expect("valid tool name"),
        "Look up a record",
        json!({"type": "object", "properties": {}}),
    ))
}

fn strict(request: CompletionRequest) -> CompletionRequest {
    request.reasoning(Effort::Medium)
}

fn lenient(request: CompletionRequest) -> CompletionRequest {
    request.on_unsupported(OnUnsupported::Ignore)
}

#[test]
fn openai_model_facts_come_from_the_catalog() {
    let facts = ModelFacts::builtin();
    for (model, expected) in [
        ("o3-mini", Some(true)),
        ("openai/gpt-5.6-sol", Some(true)),
        ("gpt-5-2025-08-07", Some(true)),
        ("gpt-4.1", Some(false)),
        ("my-deployment", None),
    ] {
        assert_eq!(reasons(facts, model), expected, "{model}");
    }
    assert!(caches_by_options(facts, "gpt-6-sol") && !caches_by_options(facts, "gpt-5.5"));
}

#[test]
fn openrouter_mistral_large_4_takes_effort_none_and_high_only() {
    let mistral = chat(&OPENROUTER, "mistralai/mistral-large-4-0");
    for (reasoning, effort) in [
        (Reasoning::Off, "none"),
        (Reasoning::Effort(Effort::High), "high"),
    ] {
        assert_sent(
            &mistral,
            opts().reasoning(reasoning),
            &[("reasoning", json!({"effort": effort}))],
            &[],
            "mistral-large-4",
        );
    }
    for reasoning in [
        Reasoning::Effort(Effort::Low),
        Reasoning::Effort(Effort::XHigh),
        Reasoning::Budget { tokens: 1024 },
    ] {
        assert_refused(
            sent(&mistral, opts().reasoning(reasoning)),
            "reasoning",
            "mistral-large-4",
        );
    }
}

#[test]
fn an_unlisted_openai_reasoning_id_reasons_by_its_name() {
    let facts = ModelFacts::builtin();
    for model in [
        "gpt-5-codex",
        "gpt-5.1-codex",
        "gpt-5.1-codex-mini",
        "gpt-5.1-codex-max",
        "gpt-5.2-codex",
        "gpt-5-chat-latest",
        "gpt-5.1-chat-latest",
        "gpt-5-search-api-2025-10-14",
        "o3-deep-research-2025-06-26",
        "o4-mini-deep-research",
    ] {
        assert!(
            OpenAiModel::new(facts, model).spec.is_none(),
            "{model} is listed now"
        );
        assert_eq!(reasons(facts, model), Some(true), "{model}");
        assert_sent(
            &chat(&OPENAI, model),
            opts(),
            &[("max_completion_tokens", json!(16))],
            &["max_tokens"],
            model,
        );
    }
    for model in ["gpt-5-codex", "o3-deep-research-2025-06-26"] {
        assert_refused(
            sent(&chat(&OPENAI, model), opts().reasoning(Reasoning::Off)),
            "reasoning",
            model,
        );
    }
    assert_sent(
        &chat(&OPENAI, "gpt-5.1-codex"),
        opts().reasoning(Reasoning::Off),
        &[("reasoning_effort", json!("none"))],
        &[],
        "gpt-5.1-codex",
    );
}

#[test]
fn a_vendor_prefixed_id_keeps_max_tokens() {
    for model in ["openai/gpt-5", "openai/o3-mini", "litellm/gpt-5.4"] {
        assert_sent(
            &chat(&OPENAI, model),
            opts(),
            &[("max_tokens", json!(16))],
            &["max_completion_tokens"],
            model,
        );
    }
    assert_sent(
        &chat(&OPENAI, "gpt-5"),
        opts(),
        &[("max_completion_tokens", json!(16))],
        &[],
        "gpt-5",
    );
}

#[test]
fn xai_chat_reasoning_agrees_with_validate() {
    let mut checked = 0;
    for spec in Catalog::builtin()
        .iter()
        .filter(|spec| spec.provider.vendor() == "xai")
    {
        for reasoning in &ALL_REASONINGS {
            let options = opts().reasoning(*reasoning);
            let encoded = sent(
                &chat(&crate::providers::xai::DIALECT, &spec.id),
                options.clone(),
            );
            if let ReasoningSupport::Unknown { .. } = spec.reasoning {
                assert!(spec.validate(&options).is_ok(), "{}", spec.id);
                if let Reasoning::Effort(Effort::Low | Effort::High | Effort::XHigh) = reasoning {
                    assert!(encoded.is_ok(), "{}: {reasoning:?}", spec.id);
                }
                continue;
            }
            assert_eq!(
                refused(encoded).is_some(),
                spec.validate(&options).is_err(),
                "{}: {reasoning:?}",
                spec.id
            );
            checked += 1;
        }
    }
    assert!(checked > 100, "{checked}");
    assert_sent(
        &chat(&crate::providers::xai::DIALECT, "grok-4.3"),
        opts().reasoning(Reasoning::Off),
        &[("reasoning_effort", json!("none"))],
        &[],
        "grok-4.3 off",
    );
}

#[test]
fn mistral_groq_and_venice_reasoning_agrees_with_validate() {
    for dialect in [&MISTRAL, &GROQ, &VENICE] {
        let mut checked = 0;
        for spec in Catalog::builtin()
            .iter()
            .filter(|spec| spec.provider.vendor() == dialect.name)
        {
            for reasoning in &ALL_REASONINGS[..7] {
                let options = opts().reasoning(*reasoning);
                assert_eq!(
                    refused(sent(&chat(dialect, &spec.id), options.clone())).is_some(),
                    spec.validate(&options).is_err(),
                    "{}: {}: {reasoning:?}",
                    dialect.name,
                    spec.id
                );
                checked += 1;
            }
        }
        assert!(checked > 50, "{}: {checked}", dialect.name);
        assert_sent(
            &chat(dialect, "a-model-the-catalog-does-not-list"),
            opts().reasoning(Effort::XHigh),
            &[("reasoning_effort", json!("xhigh"))],
            &[],
            dialect.name,
        );
    }
    for (dialect, model, effort) in [
        (&MISTRAL, "mistral-small-latest", Effort::Low),
        (&GROQ, "openai/gpt-oss-20b", Effort::XHigh),
        (&VENICE, "qwen3-5-9b", Effort::XHigh),
    ] {
        assert_refused(
            sent(&chat(dialect, model), opts().reasoning(effort)),
            "reasoning",
            model,
        );
    }
    for reasoning in [Reasoning::Off, Reasoning::Effort(Effort::High)] {
        sent(
            &chat(&VENICE, "claude-opus-4-5"),
            opts().reasoning(reasoning),
        )
        .expect("a row that lists no reasoning option is sent");
    }
    assert_sent(
        &chat(&MISTRAL, "mistral-small-latest"),
        opts().reasoning(Effort::High),
        &[("reasoning_effort", json!("high"))],
        &[],
        "mistral-small high",
    );
    assert_refused(
        sent(
            &chat(&GROQ, "openai/gpt-oss-unlisted"),
            opts().reasoning(Reasoning::Off),
        ),
        "reasoning",
        "unlisted gpt-oss",
    );
}

#[test]
fn openrouter_off_follows_the_upstream_row() {
    let off = opts().reasoning(Reasoning::Off);
    assert_refused(
        sent(&chat(&OPENROUTER, "openai/gpt-5-nano"), off.clone()),
        "reasoning",
        "gpt-5-nano",
    );
    assert!(matches!(
        openrouter_reasoning(ModelFacts::builtin(), "openai/gpt-5-nano", &Reasoning::Off),
        Mapping::Unsupported(_)
    ));
    for model in [
        "anthropic/claude-haiku-4.5",
        "aion-labs/aion-2.0",
        "vendor/unlisted-model",
    ] {
        assert_sent(
            &chat(&OPENROUTER, model),
            off.clone(),
            &[("reasoning", json!({"effort": "none"}))],
            &[],
            model,
        );
    }
}

#[test]
fn grok_4_3_sends_xhigh_effort() {
    assert_sent(
        &chat(&crate::providers::xai::DIALECT, "grok-4.3"),
        opts().reasoning(Effort::XHigh),
        &[("reasoning_effort", json!("xhigh"))],
        &[],
        "grok-4.3 xhigh",
    );
}

#[test]
fn an_unlisted_grok_id_reasons_by_its_name() {
    for model in ["grok-4-fast-non-reasoning", "grok-4-1-fast-non-reasoning"] {
        assert_sent(
            &chat(&crate::providers::xai::DIALECT, model),
            opts().reasoning(Reasoning::Off),
            &[],
            &["reasoning_effort"],
            model,
        );
    }
    assert_refused(
        sent(
            &chat(&crate::providers::xai::DIALECT, "grok-4-fast-reasoning"),
            opts().reasoning(Reasoning::Off),
        ),
        "reasoning",
        "grok-4-fast-reasoning",
    );
}

#[test]
fn openai_chat_cells() {
    let sent_cases: [(&str, GenerationOptions, Vec<(&str, Value)>, &[&str]); 7] = [
        (
            "gpt-5.2",
            opts().reasoning(Reasoning::Off),
            vec![("reasoning_effort", json!("none"))],
            &[],
        ),
        (
            "gpt-4o",
            opts().reasoning(Reasoning::Off),
            vec![],
            &["reasoning_effort"],
        ),
        (
            "gpt-5.2",
            opts().cache(CacheRetention::Short),
            vec![("prompt_cache_retention", json!("in_memory"))],
            &[],
        ),
        (
            "gpt-5.2",
            opts().cache(CacheRetention::Long),
            vec![("prompt_cache_retention", json!("24h"))],
            &[],
        ),
        (
            "gpt-5.6",
            opts().cache(CacheRetention::None),
            vec![("prompt_cache_options", json!({"mode": "explicit"}))],
            &[],
        ),
        (
            "gpt-5.2",
            opts()
                .service_tier(ServiceTier::Flex)
                .verbosity(Verbosity::High)
                .parallel_tool_calls(true)
                .top_p(0.3)
                .seed(4),
            vec![
                ("service_tier", json!("flex")),
                ("verbosity", json!("high")),
                ("parallel_tool_calls", json!(true)),
                ("top_p", json!(0.3)),
                ("seed", json!(4)),
            ],
            &[],
        ),
        (
            "gpt-4.1",
            opts().stop(["a", "b"]),
            vec![("stop", json!(["a", "b"]))],
            &[],
        ),
    ];
    for (model, options, present, absent) in sent_cases {
        assert_sent(&chat(&OPENAI, model), options, &present, absent, model);
    }
    for (model, options, opt) in [
        ("gpt-5", opts().reasoning(Reasoning::Off), "reasoning"),
        ("gpt-4o", opts().reasoning(Effort::High), "reasoning"),
        ("gpt-5.6", opts().cache(CacheRetention::Long), "cache"),
        ("gpt-5.5", opts().cache(CacheRetention::Short), "cache"),
        ("gpt-4.1", opts().stop(["a", "b", "c", "d", "e"]), "stop"),
    ] {
        assert_refused(sent(&chat(&OPENAI, model), options), opt, model);
    }
}

#[test]
fn chat_top_p_follows_the_catalog_sampling_rule() {
    for (model, options) in [
        ("gpt-5-mini", opts()),
        ("o3", opts()),
        ("gpt-5.4-nano", opts().reasoning(Effort::Low)),
        (GPT_6_SOL, opts()),
    ] {
        assert_refused(
            sent(&chat(&OPENAI, model), options.top_p(0.9)),
            "top_p",
            model,
        );
    }
    for (model, options) in [
        ("gpt-5.4-nano", opts()),
        ("gpt-5.4-nano", opts().reasoning(Reasoning::Off)),
        ("gpt-4.1-mini", opts()),
    ] {
        assert_sent(
            &chat(&OPENAI, model),
            options.top_p(0.9),
            &[("top_p", json!(0.9))],
            &[],
            model,
        );
    }
}

#[test]
fn chat_stop_is_refused_on_reasoning_models() {
    for (model, options) in [
        ("gpt-5-mini", opts()),
        ("gpt-5.4-nano", opts()),
        ("gpt-5.4-nano", opts().reasoning(Reasoning::Off)),
        ("o4-mini", opts()),
        ("gpt-5.1-codex", opts()),
    ] {
        assert_refused(
            sent(&chat(&OPENAI, model), options.stop(["END"])),
            "stop",
            model,
        );
    }
    for model in ["gpt-4.1-mini", "prod-deployment"] {
        assert_sent(
            &chat(&OPENAI, model),
            opts().stop(["END"]),
            &[("stop", json!(["END"]))],
            &[],
            model,
        );
    }
}

#[test]
fn chat_reads_the_facts_it_was_given() {
    let openai = crate::providers::registry::ProviderId::catalog(OPENAI.name).expect("a vendor");
    let mut catalog = Catalog::builtin().clone();
    let spec = catalog
        .get_exact(openai, "gpt-5.4-mini")
        .expect("listed")
        .clone()
        .with_reasoning(ReasoningSupport::None);
    catalog.insert(spec);
    let stop = opts().stop(["END"]);
    assert_refused(
        sent(&chat(&OPENAI, "gpt-5.4-mini"), stop.clone()),
        "stop",
        "default facts",
    );

    let wire = chat(&OPENAI, "gpt-5.4-mini").with_facts(catalog.facts(openai, "gpt-5.4-mini"));
    assert_sent(
        &wire,
        stop.clone(),
        &[("stop", json!(["END"])), ("max_tokens", json!(16))],
        &[],
        "custom facts",
    );

    let other = chat(&OPENAI, "gpt-5.4-mini").with_facts(catalog.facts(openai, "gpt-4.1-mini"));
    let request = CompletionRequest::new("hi").options(stop);
    assert!(
        encode_prepared(&other, request).is_ok(),
        "the catalog answers for another model"
    );
}

#[test]
fn verbosity_other_than_medium_is_refused_where_the_model_does_not_reason() {
    assert_refused(
        sent(
            &chat(&OPENAI, "gpt-4.1-mini"),
            opts().verbosity(Verbosity::Low),
        ),
        "verbosity",
        "4.1 low",
    );
    assert_sent(
        &chat(&OPENAI, "gpt-4.1-mini"),
        opts().verbosity(Verbosity::Medium),
        &[],
        &["verbosity"],
        "4.1 med",
    );
    assert_sent(
        &chat(&OPENAI, "gpt-5-mini"),
        opts().verbosity(Verbosity::Low),
        &[("verbosity", json!("low"))],
        &[],
        "5-mini low",
    );
}

#[test]
fn azure_refuses_what_its_default_api_version_predates() {
    let azure = chat(&AZURE, "prod-deployment");
    assert_refused(
        sent(&azure, opts().reasoning(Effort::High)),
        "reasoning",
        "azure default",
    );
    assert_refused(
        sent(&azure, opts().service_tier(ServiceTier::Auto)),
        "service_tier",
        "azure default",
    );
    let mut later = azure;
    later.provider.api_version = Some("2025-04-01-preview".to_owned());
    assert_sent(
        &later,
        opts().reasoning(Effort::High),
        &[("reasoning_effort", json!("high"))],
        &[],
        "azure later",
    );
    assert_refused(
        sent(&later, opts().reasoning(Effort::Max)),
        "reasoning",
        "azure max",
    );
}

#[test]
fn dialect_cells() {
    let sent_cases: [(
        &Dialect,
        &str,
        GenerationOptions,
        Vec<(&str, Value)>,
        &[&str],
    ); 8] = [
        (
            &OPENROUTER,
            "openai/gpt-5.2",
            opts()
                .reasoning(Reasoning::Off)
                .cache(CacheRetention::Short)
                .service_tier(ServiceTier::Auto),
            vec![("reasoning", json!({"effort": "none"}))],
            &["cache_control", "service_tier"],
        ),
        (
            &OPENROUTER,
            "anthropic/claude-sonnet-4.5",
            opts()
                .reasoning(Reasoning::Budget { tokens: 2048 })
                .cache(CacheRetention::Long),
            vec![
                ("reasoning", json!({"max_tokens": 2048})),
                ("cache_control", json!({"type": "ephemeral", "ttl": "1h"})),
            ],
            &[],
        ),
        (
            &DEEPSEEK,
            "deepseek-v4-flash",
            opts().reasoning(Reasoning::Off),
            vec![("thinking", json!({"type": "disabled"}))],
            &[],
        ),
        (
            &MISTRAL,
            "mistral-large",
            opts().seed(3),
            vec![("random_seed", json!(3))],
            &["seed"],
        ),
        (
            &GROQ,
            "qwen/qwen3.8-27b",
            opts().service_tier(ServiceTier::Priority),
            vec![("service_tier", json!("performance"))],
            &[],
        ),
        (
            &VENICE,
            "venice-uncensored",
            opts().cache(CacheRetention::Long),
            vec![("prompt_cache_retention", json!("24h"))],
            &[],
        ),
        (
            &MOONSHOT,
            "kimi-k2.6",
            opts()
                .reasoning(Reasoning::Off)
                .cache(CacheRetention::Short),
            vec![
                ("thinking", json!({"type": "disabled"})),
                (
                    "prompt_cache_options",
                    json!({"mode": "implicit", "ttl": "5m"}),
                ),
            ],
            &[],
        ),
        (
            &OLLAMA,
            "qwen3:4b",
            opts().reasoning(Effort::Low),
            vec![("reasoning_effort", json!("low"))],
            &[],
        ),
    ];
    for (dialect, model, options, present, absent) in sent_cases {
        assert_sent(
            &chat(dialect, model),
            options,
            &present,
            absent,
            dialect.name,
        );
    }
    for (dialect, model, options) in [
        (
            &DEEPSEEK,
            "deepseek-v4-flash",
            opts().reasoning(Effort::Medium),
        ),
        (
            &GROQ,
            "openai/gpt-oss-120b",
            opts().reasoning(Reasoning::Off),
        ),
    ] {
        assert_refused(
            sent(&chat(dialect, model), options),
            "reasoning",
            dialect.name,
        );
    }
}

#[test]
fn a_gateway_rig_does_not_know_refuses_every_option() {
    const GATEWAY: Dialect = Dialect::gateway("mygw", "https://gateway.example/v1", "MYGW_KEY");
    let gateway = chat(&GATEWAY, "model");
    assert_refused(sent(&gateway, opts().top_p(0.5)), "top_p", "gateway");
    assert_sent(&gateway, opts(), &[], &["top_p"], "gateway empty");
}

#[test]
fn a_dialect_answers_options_by_its_policy_not_its_name() {
    let top_p = || opts().top_p(0.5);
    let proxy = Dialect::gateway(OPENROUTER.name, "https://proxy.example/v1", "PROXY_KEY");
    assert_refused(sent(&chat(&proxy, "model"), top_p()), "top_p", "proxy");

    let mut stated = Dialect::gateway("mygw", "https://gateway.example/v1", "MYGW_KEY");
    stated.quirks.option_policy = OPENROUTER.quirks.option_policy;
    assert_sent(
        &chat(&stated, "model"),
        top_p(),
        &[("top_p", json!(0.5))],
        &[],
        "stated",
    );

    let mut swapped = OPENROUTER;
    swapped.quirks.option_policy = proxy.quirks.option_policy;
    assert!(serde_json::to_value(OPENROUTER).is_ok());
    assert!(
        serde_json::to_value(swapped).is_err(),
        "another policy is another dialect"
    );
}

#[test]
fn every_shipped_dialect_states_its_option_policy() {
    use crate::providers::anthropic::wire as messages;
    use crate::providers::openai::wire as chat;
    let regional = [
        &chat::ZAI_CODING,
        &chat::MINIMAX_CHINA,
        &chat::MOONSHOT_CHINA,
    ];
    let gateways = ["chatgpt", "chatgpt-siwc"];
    for dialect in chat::all().chain(regional) {
        let refuses = dialect.quirks.option_policy == chat::Quirks::openai().option_policy;
        assert_eq!(
            refuses,
            gateways.contains(&dialect.name),
            "{}",
            dialect.name
        );
    }
    for dialect in messages::all() {
        let refuses = dialect.quirks.option_policy == messages::Quirks::gateway().option_policy;
        assert_eq!(
            refuses,
            gateways.contains(&dialect.name),
            "{}",
            dialect.name
        );
    }
}

/// OpenCode takes the efforts the catalog lists for a model on that gateway,
/// and refuses everything else, as a gateway does.
#[test]
fn opencode_takes_the_efforts_its_own_entries_list() {
    use crate::providers::openai::wire::{Dialect, OPENCODE, OPENCODE_GO};
    let effort = |level: Effort| opts().reasoning(level);
    for (dialect, model, level) in [
        (&OPENCODE, "glm-5.3", Effort::High),
        (&OPENCODE_GO, "glm-5.3", Effort::High),
        (&OPENCODE, "kimi-k3", Effort::Low),
        (&OPENCODE_GO, "kimi-k3", Effort::Max),
    ] {
        let body = [("reasoning_effort", json!(level.as_str()))];
        assert_sent(&chat(dialect, model), effort(level), &body, &[], model);
    }
    for (dialect, model) in [(&OPENCODE, "gpt-5.4"), (&OPENCODE_GO, "gpt-6-luna")] {
        let body = [("reasoning", json!({"effort": "high"}))];
        let wire = responses(dialect, model);
        assert_sent(&wire, effort(Effort::High), &body, &[], model);
        assert_refused(
            sent(&wire, opts().reasoning(Reasoning::Off)),
            "reasoning",
            model,
        );
        assert_refused(sent(&wire, opts().top_p(0.5)), "top_p", model);
    }
    let refused = |wire: &Chat, options: GenerationOptions, option: &str| {
        assert_refused(sent(wire, options), option, &wire.model);
    };
    let glm = chat(&OPENCODE, "glm-5.3");
    refused(&glm, opts().reasoning(Reasoning::Off), "reasoning");
    refused(
        &glm,
        opts().reasoning(Reasoning::Budget { tokens: 2048 }),
        "reasoning",
    );
    refused(&glm, effort(Effort::High).seed(7), "seed");
    // Go lists only `max` for Kimi K3, and Zen no level for Big Pickle.
    refused(
        &chat(&OPENCODE_GO, "kimi-k3"),
        effort(Effort::Low),
        "reasoning",
    );
    refused(
        &chat(&OPENCODE, "big-pickle"),
        effort(Effort::High),
        "reasoning",
    );
    // The wire checks the level itself: `encode` alone runs no catalog rule.
    let request = CompletionRequest::new("hi").options(effort(Effort::Medium));
    assert!(glm.encode(request.clone(), Mode::Unary).is_err());
    let gpt = responses(&OPENCODE, "gpt-5.4");
    let minimal = CompletionRequest::new("hi").options(effort(Effort::Minimal));
    assert!(gpt.encode(minimal, Mode::Unary).is_err());

    // A caller's own gateway of that name is still any gateway.
    const NAMESAKE: Dialect = Dialect::gateway("opencode", "https://proxy.example/v1", "KEY");
    refused(
        &chat(&NAMESAKE, "glm-5.3"),
        effort(Effort::High),
        "reasoning",
    );
    let wire = responses(&NAMESAKE, "gpt-5.4");
    assert_refused(sent(&wire, effort(Effort::High)), "reasoning", "namesake");
}

mod responses {
    use super::*;

    fn with(options: GenerationOptions) -> CompletionRequest {
        CompletionRequest::new("hi").options(options)
    }

    #[test]
    fn an_unlisted_reasoning_id_samples_only_with_reasoning_off() {
        for model in [
            "gpt-5-codex",
            "o3-deep-research-2025-06-26",
            "gpt-5.1-codex",
        ] {
            assert_refused(
                sent(&responses(&OPENAI, model), opts().top_p(0.5)),
                "top_p",
                model,
            );
        }
        for model in ["gpt-5-codex", "o3-deep-research-2025-06-26"] {
            assert_refused(
                sent(&responses(&OPENAI, model), opts().reasoning(Reasoning::Off)),
                "reasoning",
                model,
            );
        }
        assert_sent(
            &responses(&OPENAI, "gpt-5.1-codex"),
            opts().reasoning(Reasoning::Off).top_p(0.5),
            &[
                ("reasoning", json!({"effort": "none"})),
                ("top_p", json!(0.5)),
            ],
            &[],
            "gpt-5.1-codex",
        );
    }

    #[test]
    fn prompt_cache_options_serialize_at_request_top_level() {
        let body = encode_prepared(
            &responses(&OPENAI, "gpt-5.6"),
            with(opts().cache(CacheRetention::Long)).additional_params(json!({
                "prompt_cache_key": "tenant:acme:v1",
                "prompt_cache_options": {"mode": "explicit"},
            })),
        )
        .expect("encodes");
        assert_eq!(body["prompt_cache_key"], "tenant:acme:v1");
        assert_eq!(body["prompt_cache_options"]["mode"], "explicit");
        assert_eq!(body["prompt_cache_options"]["ttl"], "12h");
    }

    #[test]
    fn prompt_cache_options_reach_the_request_typed_and_through_additional_params() {
        let wire = responses(&OPENAI, GPT_6_SOL);
        let typed =
            encode_prepared(&wire, with(opts().cache(CacheRetention::Long))).expect("encodes");
        assert_eq!(typed["prompt_cache_options"], json!({"ttl": "12h"}));
        assert_eq!(typed.get("prompt_cache_retention"), None);
        let raw = encode_prepared(
            &wire,
            base_req(Some(json!({"prompt_cache_options": {"ttl": "12h"}}))),
        )
        .expect("encodes");
        assert_eq!(raw["prompt_cache_options"], typed["prompt_cache_options"]);
    }

    #[test]
    fn openai_responses_cells() {
        let sent_cases: [(&str, GenerationOptions, Vec<(&str, Value)>, &[&str]); 6] = [
            (
                "gpt-5.2",
                opts().reasoning(Effort::XHigh),
                vec![
                    ("reasoning", json!({"effort": "xhigh"})),
                    ("include", json!(["reasoning.encrypted_content"])),
                ],
                &[],
            ),
            (
                "gpt-5.2",
                opts().verbosity(Verbosity::High),
                vec![("text", json!({"verbosity": "high"}))],
                &[],
            ),
            (
                "gpt-4.1-mini",
                opts().verbosity(Verbosity::Medium),
                vec![],
                &["text"],
            ),
            (
                "gpt-5.2",
                opts().top_p(0.5),
                vec![("top_p", json!(0.5))],
                &[],
            ),
            (
                "gpt-5.2",
                opts().top_p(0.5).reasoning(Reasoning::Off),
                vec![("top_p", json!(0.5))],
                &[],
            ),
            (
                "gpt-4.1",
                opts().top_p(0.5),
                vec![("top_p", json!(0.5))],
                &[],
            ),
        ];
        for (model, options, present, absent) in sent_cases {
            assert_sent(&responses(&OPENAI, model), options, &present, absent, model);
        }
        for (model, options, opt) in [
            ("gpt-5.1", opts().reasoning(Effort::XHigh), "reasoning"),
            ("gpt-5.4", opts().reasoning(Effort::Max), "reasoning"),
            ("gpt-5.2", opts().reasoning(Effort::Minimal), "reasoning"),
            ("gpt-5", opts().reasoning(Reasoning::Off), "reasoning"),
            ("gpt-6-astra", opts().reasoning(Reasoning::Off), "reasoning"),
            ("gpt-5.2-pro", opts().reasoning(Reasoning::Off), "reasoning"),
            (
                "gpt-5.2",
                opts().reasoning(Reasoning::Budget { tokens: 1024 }),
                "reasoning",
            ),
            (
                "gpt-4.1-mini",
                opts().verbosity(Verbosity::Low),
                "verbosity",
            ),
            ("gpt-5.2", opts().top_p(0.5).reasoning(Effort::Low), "top_p"),
            (GPT_6_SOL, opts().top_p(0.5), "top_p"),
            ("gpt-5.2", opts().seed(1), "seed"),
            ("gpt-5.2", opts().stop(["x"]), "stop"),
        ] {
            assert_refused(sent(&responses(&OPENAI, model), options), opt, model);
        }
    }

    #[test]
    fn dialect_cells() {
        let xai = &crate::providers::xai::DIALECT;
        let copilot = &crate::providers::copilot::wire::DIALECT;
        for (dialect, model, options, present) in [
            (
                xai,
                "grok-4.7",
                opts().reasoning(Effort::XHigh),
                vec![("reasoning", json!({"effort": "xhigh"}))],
            ),
            (
                xai,
                "grok-4.3",
                opts().reasoning(Effort::XHigh),
                vec![("reasoning", json!({"effort": "xhigh"}))],
            ),
            (
                &OPENROUTER,
                "anthropic/claude-sonnet-4.5",
                opts()
                    .cache(CacheRetention::Short)
                    .service_tier(ServiceTier::Flex),
                vec![
                    ("cache_control", json!({"type": "ephemeral"})),
                    ("service_tier", json!("flex")),
                ],
            ),
            (
                copilot,
                "gpt-5.3-codex",
                opts().reasoning(Effort::High),
                vec![("reasoning", json!({"effort": "high"}))],
            ),
        ] {
            assert_sent(&responses(dialect, model), options, &present, &[], model);
        }
        for (dialect, model, options) in [
            (xai, "grok-4.7", opts().reasoning(Reasoning::Off)),
            (xai, "grok-3-mini", opts().reasoning(Effort::XHigh)),
            (copilot, "gpt-5.3-codex", opts().reasoning(Reasoning::Off)),
        ] {
            assert_refused(
                sent(&responses(dialect, model), options),
                "reasoning",
                model,
            );
        }
    }

    #[test]
    fn compatible_vendor_cells() {
        let sent_cases: [(
            &Dialect,
            &str,
            GenerationOptions,
            Vec<(&str, Value)>,
            &[&str],
        ); 6] = [
            (
                &GROQ,
                crate::providers::groq::GPT_OSS_120B,
                opts()
                    .reasoning(Effort::High)
                    .service_tier(ServiceTier::Flex),
                vec![
                    ("reasoning", json!({"effort": "high"})),
                    ("service_tier", json!("flex")),
                ],
                &["include"],
            ),
            (
                &GROQ,
                crate::providers::groq::GPT_OSS_120B,
                opts().service_tier(ServiceTier::Priority),
                vec![("service_tier", json!("performance"))],
                &[],
            ),
            (
                &MINIMAX,
                "MiniMax-M3.1-Flash",
                opts().reasoning(Effort::High),
                vec![("reasoning", json!({"effort": "high"}))],
                &[],
            ),
            (
                &MINIMAX,
                crate::providers::minimax::MINIMAX_M3,
                opts()
                    .reasoning(Reasoning::Off)
                    .service_tier(ServiceTier::Priority),
                vec![
                    ("reasoning", json!({"effort": "none"})),
                    ("service_tier", json!("priority")),
                ],
                &[],
            ),
            (
                &MOONSHOT,
                crate::providers::moonshot::KIMI_K3,
                opts().reasoning(Effort::Max).cache(CacheRetention::Long),
                vec![
                    ("reasoning", json!({"effort": "max"})),
                    (
                        "prompt_cache_options",
                        json!({"mode": "implicit", "ttl": "1h"}),
                    ),
                ],
                &["include"],
            ),
            (
                &DOUBLEWORD,
                crate::providers::doubleword::QWEN3_5_9B,
                opts().service_tier(ServiceTier::Flex).top_p(0.5),
                vec![("service_tier", json!("flex")), ("top_p", json!(0.5))],
                &["background"],
            ),
        ];
        for (dialect, model, options, present, absent) in sent_cases {
            assert_sent(&responses(dialect, model), options, &present, absent, model);
        }
        for (dialect, model, options, opt) in [
            (
                &GROQ,
                crate::providers::groq::GPT_OSS_120B,
                opts().seed(42),
                "seed",
            ),
            (
                &GROQ,
                crate::providers::groq::GPT_OSS_120B,
                opts().reasoning(Reasoning::Off),
                "reasoning",
            ),
            (
                &MINIMAX,
                "MiniMax-M3.1-Flash",
                opts().service_tier(ServiceTier::Priority),
                "service_tier",
            ),
            (
                &MINIMAX,
                crate::providers::minimax::MINIMAX_M3,
                opts().top_p(0.5),
                "top_p",
            ),
            (
                &MOONSHOT,
                crate::providers::moonshot::KIMI_K3,
                opts().reasoning(Reasoning::Off),
                "reasoning",
            ),
            (
                &DOUBLEWORD,
                crate::providers::doubleword::QWEN3_5_9B,
                opts().service_tier(ServiceTier::Default),
                "service_tier",
            ),
            (
                &DOUBLEWORD,
                crate::providers::doubleword::QWEN3_5_9B,
                opts().service_tier(ServiceTier::Flex).seed(42),
                "seed",
            ),
        ] {
            assert_refused(sent(&responses(dialect, model), options), opt, model);
        }
    }

    #[test]
    fn moonshot_sends_later_system_messages_as_developer_messages() {
        let wire = responses(&MOONSHOT, crate::providers::moonshot::KIMI_K3);
        let mut request = CompletionRequest::new("hi");
        request.chat_history = vec![
            Message::system("Be brief.").into(),
            Message::user("hi").into(),
            Message::system("Answer in French.").into(),
            Message::user("again").into(),
        ];
        let body = encode_prepared(&wire, request).expect("Moonshot Responses");
        assert_eq!(body["instructions"], "Be brief.");
        let roles: Vec<&str> = body["input"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|item| item["role"].as_str())
            .collect();
        assert_eq!(roles, ["user", "developer", "user"]);
    }

    #[test]
    fn the_websocket_body_is_the_http_body_without_its_stream_flags() {
        use crate::providers::openai::responses_api::Delivery;
        let wire = responses(&OPENAI, "gpt-5.2");
        let request = with(opts().reasoning(Effort::Low))
            .additional_params(json!({"background": true, "stream": true}));
        let http = serde_json::to_value(
            wire.responses_request(&request, Delivery::Http(Mode::Streaming))
                .expect("the HTTP body"),
        )
        .expect("serializes");
        let socket = serde_json::to_value(
            wire.responses_request(&request, Delivery::WebSocket)
                .expect("the session body"),
        )
        .expect("serializes");
        assert_eq!(http["stream"], true);
        assert_eq!(http["background"], true);
        let mut expected = http;
        if let Some(fields) = expected.as_object_mut() {
            remove_preserving_order(fields, "stream");
            remove_preserving_order(fields, "background");
        }
        assert_eq!(socket, expected);
    }
}

#[test]
fn gpt_6_sampling_parameters_fail_while_the_model_reasons_by_default() {
    for model in [GPT_6_ASTRA, GPT_6_SOL, GPT_6_LUNA] {
        let with_temp = strict(base_req(None).temperature(0.2));
        for result in [
            encode_prepared(&chat(&OPENAI, model), with_temp.clone()),
            encode_prepared(&responses(&OPENAI, model), with_temp),
        ] {
            assert_eq!(
                refusal(result),
                (
                    "temperature".to_owned(),
                    "openai".to_owned(),
                    model.to_owned()
                )
            );
        }
        assert_eq!(
            refusal(encode_prepared(
                &responses(&OPENAI, model),
                strict(base_req(Some(json!({"top_p": 0.9}))))
            ))
            .0,
            "top_p"
        );
        for (field, value) in [
            ("top_p", json!(0.9)),
            ("top_logprobs", json!(2)),
            ("logprobs", json!(true)),
        ] {
            let result = encode_prepared(
                &chat(&OPENAI, model),
                strict(base_req(Some(json!({field: value})))),
            );
            assert_eq!(refusal(result).0, field, "{model}");
        }
        let error = encode_raw(
            &chat(&OPENAI, model),
            strict(base_req(None).temperature(0.2)),
        )
        .expect_err("refused");
        assert!(
            error.contains(model) && error.contains("`temperature`"),
            "{error}"
        );
    }
}

#[test]
fn gpt_6_2_and_6_3_refuse_effort_none_sampling_and_chat_tools() {
    for model in [GPT_6_2_ASTRA, GPT_6_2_SOL, GPT_6_3_ASTRA] {
        for (req, opt) in [
            (base_req(None).reasoning(Reasoning::Off), "reasoning"),
            (strict(base_req(None).temperature(0.2)), "temperature"),
        ] {
            assert_eq!(
                refusal(encode_prepared(&chat(&OPENAI, model), req.clone())).0,
                opt,
                "{model}"
            );
            assert_eq!(
                refusal(encode_prepared(&responses(&OPENAI, model), req)).0,
                opt,
                "{model}"
            );
        }
        assert_eq!(
            refusal(encode_prepared(
                &chat(&OPENAI, model),
                strict(with_tool(base_req(None)))
            ))
            .0,
            "tools",
            "{model}"
        );
        let body = encode_prepared(
            &responses(&OPENAI, model),
            strict(with_tool(base_req(None))),
        )
        .unwrap_or_else(|e| panic!("{model}: {e}"));
        assert_eq!(body["tools"][0]["name"], "lookup", "{model}");
    }
    for variant in ["gpt-6.2-sol-codex", "gpt-6.3-astra-codex"] {
        let facts = ModelFacts::builtin();
        assert!(OpenAiModel::new(facts, variant).spec.is_none());
        let off = base_req(None).reasoning(Reasoning::Off);
        let refused = refusal(encode_prepared(&responses(&OPENAI, variant), off));
        assert_eq!(refused.0, "reasoning", "{variant}");
    }
}

#[test]
fn gpt_6_without_options_is_sent_and_left_to_the_provider() {
    for model in [GPT_6_ASTRA, GPT_6_SOL, GPT_6_LUNA] {
        let body = encode_raw(
            &chat(&OPENAI, model),
            with_tool(base_req(Some(json!({"top_p": 0.9})))).temperature(0.2),
        )
        .unwrap_or_else(|e| panic!("{model}: {e}"));
        assert_eq!(
            (
                &body["temperature"],
                &body["top_p"],
                &body["tools"][0]["function"]["name"]
            ),
            (&json!(0.2), &json!(0.9), &json!("lookup"))
        );
        let body = encode_raw(
            &responses(&OPENAI, model),
            base_req(Some(json!({"top_logprobs": 2}))).temperature(0.2),
        )
        .unwrap_or_else(|e| panic!("{model}: {e}"));
        assert_eq!(
            (&body["temperature"], &body["top_logprobs"]),
            (&json!(0.2), &json!(2))
        );
    }
}

#[test]
fn a_policy_set_alone_turns_the_catalog_checks_on() {
    let request = || base_req(None).temperature(0.2);
    assert_eq!(
        refusal(encode_prepared(
            &chat(&OPENAI, GPT_6_SOL),
            request().on_unsupported(OnUnsupported::Error)
        ))
        .0,
        "temperature"
    );
    let (body, warnings) = sent_with_warnings(&chat(&OPENAI, GPT_6_SOL), lenient(request()));
    assert_eq!(body.get("temperature"), None, "{body}");
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    let body = encode_raw(&chat(&OPENAI, GPT_6_SOL), request()).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(body["temperature"], json!(0.2));
}

#[test]
fn gpt_6_sampling_under_ignore_warns_and_sends() {
    let typed = base_req(None)
        .temperature(0.2)
        .top_p(0.9)
        .on_unsupported(OnUnsupported::Ignore);
    let (body, warnings) = sent_with_warnings(&chat(&OPENAI, GPT_6_SOL), typed.clone());
    assert_eq!(
        (body.get("temperature"), body.get("top_p"), warnings.len()),
        (None, None, 2)
    );
    for option in ["option=temperature", "option=top_p"] {
        assert!(warnings.iter().any(|w| w.contains(option)), "{warnings:?}");
    }
    let (body, warnings) = sent_with_warnings(&responses(&OPENAI, GPT_6_SOL), typed);
    assert_eq!(
        (body.get("temperature"), body.get("top_p"), warnings.len()),
        (None, None, 2)
    );

    let raw = lenient(base_req(Some(json!({"top_p": 0.9, "logprobs": true}))));
    let (body, warnings) = sent_with_warnings(&chat(&OPENAI, GPT_6_LUNA), raw);
    assert_eq!(
        (&body["top_p"], &body["logprobs"], warnings.len()),
        (&json!(0.9), &json!(true), 2)
    );
    assert!(
        warnings.iter().all(|w| w.contains("sent as written")),
        "{warnings:?}"
    );

    let both = base_req(Some(json!({"temperature": 0.7}))).temperature(0.2);
    let (body, _) = sent_with_warnings(&chat(&OPENAI, GPT_6_SOL), lenient(both));
    assert_eq!(body["temperature"], json!(0.7), "{body}");
}

#[test]
fn final_refusals_follow_wire_order_and_only_remove_typed_sampling() {
    let raw = json!({"logprobs": false, "top_logprobs": 0, "top_p": 0.8});
    let request = strict(with_tool(base_req(Some(raw.clone()))).temperature(0.2));
    let (result, refusals) = collect_refusals(|| encode_raw(&chat(&OPENAI, GPT_6_ASTRA), request));
    let body = result.unwrap_or_else(|e| panic!("{e}"));
    let fields: Vec<_> = refusals
        .into_iter()
        .map(|r| r.option.into_owned())
        .collect();
    assert_eq!(
        fields,
        ["temperature", "top_p", "top_logprobs", "logprobs", "tools"]
    );
    assert!(body.get("temperature").is_none());
    for key in ["top_p", "top_logprobs", "logprobs"] {
        assert_eq!(body.get(key), raw.get(key));
    }
    assert_eq!(
        body.pointer("/tools/0/function/name"),
        Some(&json!("lookup"))
    );
}

#[test]
fn gpt_6_explicit_effort_other_than_none_still_rejects_sampling() {
    let chat_req = base_req(Some(json!({"reasoning_effort": "high"}))).temperature(0.2);
    assert!(encode_raw(&chat(&OPENAI, GPT_6_SOL), strict(chat_req)).is_err());
    let resp_req = base_req(Some(json!({"reasoning": {"effort": "low"}}))).temperature(0.2);
    assert!(encode_raw(&responses(&OPENAI, GPT_6_LUNA), strict(resp_req)).is_err());
}

#[test]
fn gpt_6_effort_none_allows_sampling_on_sol_and_luna() {
    for model in [GPT_6_SOL, GPT_6_LUNA] {
        let req = base_req(None).temperature(0.2).reasoning(Reasoning::Off);
        let body = encode_raw(&chat(&OPENAI, model), req.clone()).expect("effort none samples");
        assert_eq!(
            (&body["temperature"], &body["reasoning_effort"]),
            (&json!(0.2), &json!("none"))
        );
        let body = encode_raw(&responses(&OPENAI, model), req).expect("effort none samples");
        assert_eq!(body["temperature"], json!(0.2));
    }
}

#[test]
fn gpt_6_astras_sampling_error_does_not_suggest_effort_none() {
    let error = encode_raw(
        &responses(&OPENAI, GPT_6_ASTRA),
        strict(base_req(None).temperature(0.2)),
    )
    .expect_err("rejected");
    assert!(!error.contains("to `none`"), "{error}");
}

#[test]
fn gpt_6_chat_completions_tools_fail_for_astra_and_reach_the_api_on_sol_and_luna() {
    for model in [GPT_6_ASTRA, GPT_6_1_SOL, GPT_6_1_TERRA] {
        let result = encode_prepared(&chat(&OPENAI, model), strict(with_tool(base_req(None))));
        assert_eq!(
            refusal(result),
            ("tools".to_owned(), "openai".to_owned(), model.to_owned())
        );
        let error = encode_raw(
            &chat(&OPENAI, model),
            strict(with_tool(base_req(Some(
                json!({"reasoning_effort": "none"}),
            )))),
        )
        .expect_err("never calls tools on chat");
        assert!(error.contains("Responses"), "{model}: {error}");
    }
    let (body, warnings) = sent_with_warnings(
        &chat(&OPENAI, GPT_6_ASTRA),
        lenient(with_tool(base_req(None))),
    );
    assert_eq!(body["tools"][0]["function"]["name"], "lookup");
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains("option=tools"), "{warnings:?}");
    for model in [GPT_6_SOL, GPT_6_LUNA] {
        for req in [
            strict(with_tool(base_req(None))),
            with_tool(base_req(Some(json!({"reasoning_effort": "none"})))),
        ] {
            let body = encode_raw(&chat(&OPENAI, model), req).expect("calls tools");
            assert_eq!(body["tools"][0]["function"]["name"], "lookup");
        }
    }
}

#[test]
fn gpt_6_responses_carries_tools_at_any_effort() {
    for model in [GPT_6_ASTRA, GPT_6_SOL, GPT_6_LUNA] {
        let body = encode_raw(
            &responses(&OPENAI, model),
            strict(with_tool(base_req(None))),
        )
        .expect("responses tools");
        assert_eq!(body["tools"][0]["name"], "lookup");
    }
}

#[test]
fn gpt_6_chat_requests_use_the_reasoning_output_cap() {
    for model in [GPT_6_ASTRA, GPT_6_SOL, GPT_6_LUNA] {
        let capped = base_req(Some(json!({"reasoning_effort": "none"}))).max_tokens(256);
        let body = encode_raw(&chat(&OPENAI, model), capped).expect("encodes");
        assert_eq!(
            (&body["max_completion_tokens"], body.get("max_tokens")),
            (&json!(256), None)
        );
    }
}

#[test]
fn gpt_6_rules_leave_other_models_unchecked() {
    for model in ["gpt-6", "gpt-6-sol-mini", "openai/gpt-6-sol"] {
        let sampled = strict(with_tool(base_req(None)).temperature(0.2));
        assert!(
            encode_raw(&chat(&OPENAI, model), sampled.clone()).is_ok(),
            "{model}"
        );
        assert!(
            encode_raw(&responses(&OPENAI, model), sampled).is_ok(),
            "{model}"
        );
    }
}

/// GPT-5.1 and later take `temperature`, `top_p` and `logprobs` only at
/// effort `none` (OpenAI's model guidance for GPT-5.2 and GPT-5.4): an effort
/// set to anything else, typed or raw, refuses them on both routes. With no
/// effort set GPT-5.1 and GPT-5.4 sample, since their default is `none`.
#[test]
fn gpt_5_1_and_later_refuse_sampling_while_they_reason() {
    for model in ["gpt-5.1", "gpt-5.4", "gpt-5.6-sol"] {
        let high = base_req(None).temperature(0.2).reasoning(Effort::High);
        assert_eq!(
            refusal(encode_prepared(&chat(&OPENAI, model), high.clone())).0,
            "temperature",
            "{model}"
        );
        assert_eq!(
            refusal(encode_prepared(&responses(&OPENAI, model), high.clone())).0,
            "temperature",
            "{model}"
        );
        assert_eq!(
            refusal(encode_prepared(
                &chat(&OPENAI, model),
                strict(base_req(Some(
                    json!({"reasoning_effort": "low", "top_p": 0.9})
                ))),
            ))
            .0,
            "top_p",
            "{model}"
        );

        let (body, warnings) = sent_with_warnings(
            &chat(&OPENAI, model),
            high.on_unsupported(OnUnsupported::Ignore),
        );
        assert_eq!(
            (
                body.get("temperature"),
                &body["reasoning_effort"],
                warnings.len()
            ),
            (None, &json!("high"), 1)
        );

        let body = encode_raw(
            &chat(&OPENAI, model),
            base_req(Some(json!({"reasoning_effort": "high"}))).temperature(0.2),
        )
        .expect("no option set: sent");
        assert_eq!(body["temperature"], json!(0.2), "{model}");
        let no_effort = encode_raw(
            &chat(&OPENAI, model),
            base_req(None).temperature(0.2).seed(1),
        );
        if model == "gpt-5.6-sol" {
            assert!(no_effort.is_err(), "{model}: {no_effort:?}");
        } else {
            assert_eq!(
                no_effort.expect("default none")["temperature"],
                json!(0.2),
                "{model}"
            );
        }
        let body = encode_raw(
            &chat(&OPENAI, model),
            strict(base_req(Some(json!({"reasoning_effort": "none"}))).temperature(0.2)),
        )
        .expect("effort none samples");
        assert_eq!(body["temperature"], json!(0.2), "{model}");
    }
}

#[test]
fn gpt_5_6_refuses_top_p_while_it_reasons_by_default() {
    let top_p = opts().top_p(0.9);
    let off = opts().reasoning(Reasoning::Off).top_p(0.9);
    for model in ["gpt-5.6", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"] {
        assert_refused(sent(&chat(&OPENAI, model), top_p.clone()), "top_p", model);
        assert_refused(
            sent(&responses(&OPENAI, model), top_p.clone()),
            "top_p",
            model,
        );
        let raw = base_req(Some(json!({"top_p": 0.9}))).on_unsupported(OnUnsupported::Error);
        assert_eq!(
            refusal(encode_prepared(&chat(&OPENAI, model), raw.clone())).0,
            "top_p"
        );
        assert_eq!(
            refusal(encode_prepared(&responses(&OPENAI, model), raw)).0,
            "top_p"
        );
        assert_sent(
            &chat(&OPENAI, model),
            off.clone(),
            &[("top_p", json!(0.9))],
            &[],
            model,
        );
        assert_sent(
            &responses(&OPENAI, model),
            off.clone(),
            &[("top_p", json!(0.9))],
            &[],
            model,
        );
    }
    assert_sent(
        &chat(&OPENAI, "gpt-5.4-nano"),
        top_p.clone(),
        &[("top_p", json!(0.9))],
        &[],
        "5.4 chat",
    );
    assert_sent(
        &responses(&OPENAI, "gpt-5.4-nano"),
        top_p,
        &[("top_p", json!(0.9))],
        &[],
        "5.4 resp",
    );
}

#[test]
fn unlisted_disable_rules_agree_across_chat_and_responses() {
    let off = opts().reasoning(Reasoning::Off);
    for always_on in ["gpt-6.2-sol-codex", "gpt-5.0"] {
        assert!(
            OpenAiModel::new(ModelFacts::builtin(), always_on)
                .spec
                .is_none()
        );
        assert_refused(
            sent(&chat(&OPENAI, always_on), off.clone()),
            "reasoning",
            always_on,
        );
        assert_refused(
            sent(&responses(&OPENAI, always_on), off.clone()),
            "reasoning",
            always_on,
        );
    }
    let custom = "my-deployment-pro";
    assert!(
        OpenAiModel::new(ModelFacts::builtin(), custom)
            .spec
            .is_none()
    );
    assert!(sent(&chat(&OPENAI, custom), off.clone()).is_ok());
    assert!(sent(&responses(&OPENAI, custom), off).is_ok());
}

/// T4: `CacheRetention::For(Duration)` and `CacheMode` encode
/// `prompt_cache_options` on GPT-5.6+ Responses and are refused cleanly on
/// pre-5.6 models.
#[test]
fn cache_retention_for_duration_and_cache_mode_on_responses() {
    for (options, expected) in [
        (
            opts()
                .cache(CacheRetention::For(Duration::from_secs(1800)))
                .cache_mode(CacheMode::Implicit),
            json!({"mode": "implicit", "ttl": "30m"}),
        ),
        (
            opts().cache(CacheRetention::For(Duration::from_secs(90))),
            json!({"ttl": "90s"}),
        ),
        (
            opts().cache(CacheRetention::For(Duration::from_secs(7200))),
            json!({"ttl": "2h"}),
        ),
        (
            opts().cache_mode(CacheMode::Explicit),
            json!({"mode": "explicit"}),
        ),
    ] {
        assert_sent(
            &responses(&OPENAI, "gpt-5.6-luna"),
            options,
            &[("prompt_cache_options", expected)],
            &[],
            "cache",
        );
    }
    for (model, options, opt) in [
        (
            "gpt-5.6-luna",
            opts()
                .cache(CacheRetention::None)
                .cache_mode(CacheMode::Implicit),
            "cache_mode",
        ),
        (
            "gpt-5.6-luna",
            opts().cache(CacheRetention::For(Duration::ZERO)),
            "cache",
        ),
        (
            "gpt-5.4",
            opts().cache(CacheRetention::For(Duration::from_secs(1800))),
            "cache",
        ),
        (
            "gpt-5.4",
            opts().cache_mode(CacheMode::Implicit),
            "cache_mode",
        ),
    ] {
        assert_refused(sent(&responses(&OPENAI, model), options), opt, model);
    }
}

/// MiniMax takes the efforts a model's catalog entry lists, so a new model
/// needs no code. The wire checks the level itself: `encode` alone must
/// refuse one the entry does not list.
#[test]
fn a_minimax_model_takes_the_efforts_its_entry_lists() {
    let effort = |level| opts().reasoning(level);
    for model in ["MiniMax-M4", "MiniMax-M4-Highspeed"] {
        for level in [
            Effort::Low,
            Effort::Medium,
            Effort::High,
            Effort::XHigh,
            Effort::Max,
        ] {
            let level_json = json!(level.as_str());
            let chat_body = [
                ("thinking", json!({"type": "adaptive"})),
                ("reasoning_effort", level_json.clone()),
            ];
            assert_sent(
                &chat(&MINIMAX, model),
                effort(level),
                &chat_body,
                &[],
                model,
            );
            let body = [("reasoning", json!({"effort": level_json}))];
            assert_sent(
                &responses(&MINIMAX, model),
                effort(level),
                &body,
                &[],
                model,
            );
        }
        // Only M3 has a second tier.
        let tier = |tier| sent(&responses(&MINIMAX, model), opts().service_tier(tier));
        assert_refused(tier(ServiceTier::Priority), "service_tier", model);
        let body = tier(ServiceTier::Default).expect("the only tier");
        assert!(body.get("service_tier").is_none(), "{body}");
        for refused in [Reasoning::Off, Effort::Minimal.into()] {
            let options = opts().reasoning(refused);
            assert_refused(sent(&chat(&MINIMAX, model), options), "reasoning", model);
        }
    }
    let only_high = || {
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
    let chat = |model| chat(&MINIMAX, model);
    let responses = |model| responses(&MINIMAX, model);
    let narrow = chat("MiniMax-M4").with_facts(only_high());
    assert!(sent(&narrow, effort(Effort::High)).is_ok());
    assert_refused(sent(&narrow, effort(Effort::Low)), "reasoning", "chat");
    let narrow = responses("MiniMax-M4").with_facts(only_high());
    assert_refused(sent(&narrow, effort(Effort::Low)), "reasoning", "responses");
    // MiniMax serves this one too, and documents the same fields for it.
    assert!(sent(&chat("DeepSeek-Flash"), effort(Effort::High)).is_ok());
    assert!(sent(&responses("DeepSeek-Flash"), effort(Effort::High)).is_ok());
    assert_refused(
        sent(&chat("DeepSeek-Flash"), effort(Effort::Medium)),
        "reasoning",
        "DeepSeek",
    );
    for model in ["MiniMax-M3", "MiniMax-M5-unlisted"] {
        assert_refused(sent(&chat(model), effort(Effort::High)), "reasoning", model);
        assert_refused(
            sent(&responses(model), effort(Effort::High)),
            "reasoning",
            model,
        );
    }
}

#[test]
fn exact_duration_cache_retention_maps_to_provider_tiers() {
    // Pre-5.6 OpenAI and Venice map 24h to `prompt_cache_retention: "24h"`.
    assert_sent(
        &responses(&OPENAI, "gpt-5.2"),
        opts().cache(CacheRetention::For(Duration::from_secs(86_400))),
        &[("prompt_cache_retention", json!("24h"))],
        &[],
        "openai 24h",
    );
    assert_refused(
        sent(
            &responses(&OPENAI, "gpt-5.2"),
            opts().cache(CacheRetention::For(Duration::from_secs(3600))),
        ),
        "cache",
        "openai 1h rejected on pre-5.6",
    );
    assert_sent(
        &chat(&VENICE, "gpt-5.2"),
        opts().cache(CacheRetention::For(Duration::from_secs(86_400))),
        &[("prompt_cache_retention", json!("24h"))],
        &[],
        "venice 24h",
    );

    // OpenRouter (Anthropic upstream) and Moonshot accept 5m and 1h durations.
    assert_sent(
        &chat(&OPENROUTER, "anthropic/claude-sonnet-4.6"),
        opts().cache(CacheRetention::For(Duration::from_secs(300))),
        &[("cache_control", json!({"type": "ephemeral"}))],
        &[],
        "openrouter 5m",
    );
    assert_sent(
        &chat(&OPENROUTER, "anthropic/claude-sonnet-4.6"),
        opts().cache(CacheRetention::For(Duration::from_secs(3600))),
        &[("cache_control", json!({"type": "ephemeral", "ttl": "1h"}))],
        &[],
        "openrouter 1h",
    );
    assert_refused(
        sent(
            &chat(&OPENROUTER, "anthropic/claude-sonnet-4.6"),
            opts().cache(CacheRetention::For(Duration::from_secs(600))),
        ),
        "cache",
        "openrouter 10m rejected",
    );
    let moonshot_1h = json!({"mode": "implicit", "ttl": "1h"});
    assert_sent(
        &chat(&MOONSHOT, "kimi-k2.5"),
        opts().cache(CacheRetention::For(Duration::from_secs(3600))),
        &[("prompt_cache_options", moonshot_1h)],
        &[],
        "moonshot 1h",
    );
}
