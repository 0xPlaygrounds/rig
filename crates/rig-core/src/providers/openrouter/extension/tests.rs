//! OpenRouter's typed options as the bodies they encode to, and its extras
//! read from recorded replies. The encoder tests are unit tests because no
//! recording sends typed provider options; the extras tests decode recorded
//! unary replies.

use serde_json::{Value, json};

use super::*;
use crate::completion::{CompletionRequest, Effort, ProviderOptions};
use crate::providers::openai::wire::{Chat, OPENROUTER, OpenAIConfig};
use crate::test_utils::provider_extensions::{
    assert_keys_reserve_no_leaf, body_of, encoded_body, extra_of, raw_reply, recorded_reply,
    reply_of, streamed_reply_of,
};
use crate::wire::Mode;

const MODEL: &str = "openai/gpt-4o-mini";

fn chat(model: &str) -> Chat {
    OpenAIConfig::with_key(&OPENROUTER, "key").chat(model)
}

fn body(options: ProviderOptions) -> Value {
    body_of(&chat(MODEL), options)
}

fn with(options: ProviderOptions) -> CompletionRequest {
    CompletionRequest::new("hi").provider_options(options)
}

fn fallbacks(models: &[&str]) -> ModelFallbacks {
    ModelFallbacks::new(models.iter().copied()).expect("fallbacks")
}

fn encode_ok(model: &str, request: CompletionRequest, mode: Mode) -> Value {
    encoded_body(&chat(model), request, mode).expect("encodes")
}

/// Every key, set.
fn every_key() -> ProviderOptions {
    ProviderOptions::new()
        .set(PROVIDER, ProviderPreferences::new().zdr(true))
        .set(MODELS, fallbacks(&["anthropic/claude-sonnet-4.6"]))
        .push(PLUGINS, json!({"id": "web", "max_results": 3}))
        .set(SESSION_ID, "session-1")
        .insert(METADATA, "tenant", "acme")
        .set(REASONING_EXCLUDE, true)
        .set(REASONING_SUMMARY, ReasoningSummary::Detailed)
        .set(TOP_K, 40)
        .set(MIN_P, 0.05)
        .set(TOP_A, 0.2)
        .set(REPETITION_PENALTY, 1.1)
        .set(USER, "user-1")
}

#[test]
fn provider_preferences_and_all_typed_options_encode() {
    let preferences = ProviderPreferences::new()
        .order(["anthropic", "openai"])
        .only(["anthropic"])
        .ignore(["deepinfra"])
        .allow_fallbacks(false)
        .require_parameters(true)
        .data_collection(DataCollection::Deny)
        .zdr(true)
        .sort(
            ProviderSortConfig::new(ProviderSortStrategy::Throughput)
                .partition(SortPartition::None),
        )
        .preferred_min_throughput(ThroughputThreshold::Percentile(
            PercentileThresholds::new()
                .p50(10.0)
                .p75(20.0)
                .p90(30.0)
                .p99(40.0),
        ))
        .preferred_max_latency(LatencyThreshold::Simple(2.5))
        .max_price(
            MaxPrice::new()
                .prompt(1.0)
                .completion(2.0)
                .request(0.5)
                .image(0.25),
        )
        .quantizations([Quantization::Int4, Quantization::Fp8]);
    assert_eq!(
        body(ProviderOptions::new().set(PROVIDER, preferences))["provider"],
        json!({
            "order": ["anthropic", "openai"],
            "only": ["anthropic"],
            "ignore": ["deepinfra"],
            "allow_fallbacks": false,
            "require_parameters": true,
            "data_collection": "deny",
            "zdr": true,
            "sort": {"by": "throughput", "partition": "none"},
            "preferred_min_throughput": {"p50": 10.0, "p75": 20.0, "p90": 30.0, "p99": 40.0},
            "preferred_max_latency": 2.5,
            "max_price": {"prompt": 1.0, "completion": 2.0, "request": 0.5, "image": 0.25},
            "quantizations": ["int4", "fp8"]
        })
    );
    assert_eq!(
        body(ProviderOptions::new().set(PROVIDER, ProviderPreferences::new().cheapest()))["provider"],
        json!({"sort": "price"})
    );

    let all = body(every_key());
    for (key, expected) in [
        ("provider", json!({"zdr": true})),
        ("models", json!(["anthropic/claude-sonnet-4.6"])),
        ("plugins", json!([{"id": "web", "max_results": 3}])),
        ("session_id", json!("session-1")),
        ("metadata", json!({"tenant": "acme"})),
        ("reasoning", json!({"exclude": true, "summary": "detailed"})),
        ("top_k", json!(40)),
        ("min_p", json!(0.05)),
        ("top_a", json!(0.2)),
        ("repetition_penalty", json!(1.1)),
        ("user", json!("user-1")),
    ] {
        assert_eq!(all[key], expected, "{key}");
    }

    let req = with(ProviderOptions::new().set(REASONING_EXCLUDE, true)).reasoning(Effort::High);
    assert_eq!(
        encode_ok("openai/gpt-5-mini", req, Mode::Unary)["reasoning"],
        json!({"effort": "high", "exclude": true})
    );

    let responses = OpenAIConfig::with_key(&OPENROUTER, "key").responses(MODEL);
    let resp_body = body_of(
        &responses,
        ProviderOptions::new()
            .set(PROVIDER, ProviderPreferences::new().only(["openai"]))
            .set(TOP_K, 5),
    );
    assert_eq!(resp_body["provider"], json!({"only": ["openai"]}));
    assert_eq!(resp_body["top_k"], 5);

    assert_keys_reserve_no_leaf(
        &[chat(MODEL), chat("anthropic/claude-sonnet-4.6")],
        OpenRouterExt::PROVIDER,
        &every_key(),
    );
}

#[test]
fn model_fallbacks_encoding_override_and_validation() {
    let sonnet = fallbacks(&["anthropic/claude-sonnet-4.6"]);
    let both = fallbacks(&["anthropic/claude-sonnet-4.6", "gryphe/mythomax-l2-13b"]);

    let b = body_of(
        &chat("openai/gpt-4o"),
        ProviderOptions::new().set(MODELS, both),
    );
    assert_eq!(b["model"], "openai/gpt-4o");
    assert_eq!(
        b["models"],
        json!(["anthropic/claude-sonnet-4.6", "gryphe/mythomax-l2-13b"])
    );

    let b = body_of(
        &chat("google/gemini-2.5-flash"),
        ProviderOptions::new().set(MODELS, sonnet.clone()),
    );
    assert_eq!(b["model"], "google/gemini-2.5-flash");
    assert_eq!(b["models"], json!(["anthropic/claude-sonnet-4.6"]));

    let b = body(
        ProviderOptions::new()
            .set(
                PROVIDER,
                ProviderPreferences::new().require_parameters(true),
            )
            .set(MODELS, sonnet.clone()),
    );
    assert_eq!(b["provider"]["require_parameters"], true);
    assert_eq!(b["models"], json!(["anthropic/claude-sonnet-4.6"]));

    assert_eq!(ModelFallbacks::new(Vec::<&str>::new()), Err(EmptyFallbacks));

    let req = with(ProviderOptions::new().set(MODELS, fallbacks(&["typed-fallback"])))
        .additional_params(json!({"models": ["from-additional-params"]}));
    assert_eq!(
        encode_ok("openai/gpt-4o", req, Mode::Unary)["models"],
        json!(["from-additional-params"])
    );

    let b = encode_ok(MODEL, with(ProviderOptions::new()), Mode::Unary);
    assert_eq!(b["model"], MODEL);
    assert!(b.get("models").is_none(), "{b}");

    let req = with(ProviderOptions::new().set(MODELS, sonnet));
    let b = encode_ok("openai/gpt-4o", req, Mode::Streaming);
    assert_eq!(b["model"], "openai/gpt-4o");
    assert_eq!(b["models"], json!(["anthropic/claude-sonnet-4.6"]));
    assert_eq!(b["stream"], true);
}

#[tokio::test]
async fn recorded_chat_and_responses_extras_and_stream_parity() {
    let chat_rec = recorded_reply(
        "openrouter",
        "raw_capture_matrix/raw_round_trips_openrouter_type",
        0,
    );
    let reply = reply_of(chat(MODEL), chat_rec.clone()).await;
    assert_eq!(extra_of(&reply, reply::PROVIDER).as_deref(), Some("Azure"));
    assert_eq!(extra_of(&reply, reply::COST), Some(2.7e-6));
    assert_eq!(
        extra_of(&reply, reply::NATIVE_FINISH_REASON).as_deref(),
        Some("stop")
    );
    assert_eq!(
        extra_of(&reply, reply::SYSTEM_FINGERPRINT).as_deref(),
        Some("fp_369e662417")
    );
    assert_eq!(extra_of(&reply, reply::SERVICE_TIER), None);
    assert_eq!(extra_of(&reply, reply::IS_BYOK), Some(false));
    assert_eq!(
        extra_of(&reply, reply::COST_DETAILS)
            .as_ref()
            .and_then(|d| d.get("upstream_inference_cost")),
        Some(&json!(2.7e-6))
    );
    assert_eq!(
        extra_of(&reply, reply::PROMPT_TOKENS_DETAILS)
            .as_ref()
            .and_then(|d| d.get("cached_tokens")),
        Some(&json!(0))
    );
    assert_eq!(extra_of(&reply, reply::ANNOTATIONS), None);

    let resp_reply = reply_of(
        OpenAIConfig::with_key(&OPENROUTER, "key").responses("google/gemini-3-flash-preview"),
        recorded_reply(
            "openrouter",
            "openai_responses_compat/openai_responses_raw_response_accepts_service_tier_metadata",
            0,
        ),
    )
    .await;
    assert_eq!(extra_of(&resp_reply, reply::COST), Some(2.85e-5));
    assert_eq!(
        extra_of(&resp_reply, reply::SERVICE_TIER).as_deref(),
        Some("default")
    );
    assert_eq!(extra_of(&resp_reply, reply::IS_BYOK), Some(false));
    assert_eq!(extra_of(&resp_reply, reply::PROVIDER), None);
    assert_eq!(extra_of(&resp_reply, reply::NATIVE_FINISH_REASON), None);
    assert_eq!(extra_of(&resp_reply, reply::PROMPT_TOKENS_DETAILS), None);
    assert_eq!(
        extra_of(&resp_reply, reply::INPUT_TOKENS_DETAILS)
            .as_ref()
            .and_then(|d| d.get("cache_write_tokens")),
        Some(&json!(0))
    );

    let fields = |r: &crate::completion::CompletionResponse| {
        let text = [
            extra_of(r, reply::PROVIDER),
            extra_of(r, reply::NATIVE_FINISH_REASON),
            extra_of(r, reply::SERVICE_TIER),
            extra_of(r, reply::SYSTEM_FINGERPRINT),
        ];
        let values = [
            reply::PROMPT_TOKENS_DETAILS,
            reply::SERVER_TOOL_USE_DETAILS,
            reply::OPENROUTER_METADATA,
        ]
        .map(|k| extra_of(r, k));
        (
            text,
            values,
            extra_of(r, reply::COST),
            extra_of(r, reply::COST_DETAILS),
            extra_of(r, reply::IS_BYOK),
            extra_of(r, reply::ANNOTATIONS),
        )
    };
    let stream_reply = streamed_reply_of(
        chat(MODEL),
        recorded_reply(
            "openrouter",
            "raw_stream_capture_matrix/stream_raw_exposes_terminal_cost_and_provider",
            0,
        ),
    )
    .await;
    let streamed = fields(&stream_reply);
    assert_eq!(streamed, fields(&reply));
    assert_eq!(streamed.0[0].as_deref(), Some("Azure"));
    assert_eq!(streamed.2, Some(2.7e-6));
    assert_eq!(streamed.0[1].as_deref(), Some("stop"));
}

/// One document read on each route: the shared keys read on both, and each
/// route-only key only on its own route.
#[test]
fn route_only_keys_read_on_their_route_alone() {
    let raw = json!({
        "provider": "Azure",
        "service_tier": "default",
        "system_fingerprint": "fp_1",
        "usage": {
            "cost": 0.5,
            "prompt_tokens_details": {"cached_tokens": 1},
            "input_tokens_details": {"cached_tokens": 2}
        }
    });
    let c = raw_reply("openai.chat", "openrouter", raw.clone());
    let r = raw_reply("openai.responses", "openrouter", raw);
    for reply in [&c, &r] {
        assert_eq!(extra_of(reply, reply::COST), Some(0.5));
        assert_eq!(extra_of(reply, reply::PROVIDER).as_deref(), Some("Azure"));
        assert_eq!(
            extra_of(reply, reply::SERVICE_TIER).as_deref(),
            Some("default")
        );
    }
    assert_eq!(
        extra_of(&c, reply::SYSTEM_FINGERPRINT).as_deref(),
        Some("fp_1")
    );
    assert_eq!(
        extra_of(&c, reply::PROMPT_TOKENS_DETAILS),
        Some(json!({"cached_tokens": 1}))
    );
    assert!(matches!(c.extra(reply::INPUT_TOKENS_DETAILS), Ok(None)));
    assert_eq!(
        extra_of(&r, reply::INPUT_TOKENS_DETAILS),
        Some(json!({"cached_tokens": 2}))
    );
    assert!(matches!(r.extra(reply::SYSTEM_FINGERPRINT), Ok(None)));
    assert!(matches!(r.extra(reply::PROMPT_TOKENS_DETAILS), Ok(None)));
}

/// A threshold refuses a short array and a repeated percentile, and reads
/// a full array, a partial object and a scalar.
#[test]
fn thresholds_refuse_a_short_array_and_a_repeated_percentile() {
    for input in ["[]", "[2.5]", "[null,1.5]", r#"{"p50":1.0,"p50":2.0}"#] {
        assert!(
            serde_json::from_str::<LatencyThreshold>(input).is_err(),
            "{input}"
        );
        assert!(
            serde_json::from_str::<ThroughputThreshold>(input).is_err(),
            "{input}"
        );
    }
    let full = PercentileThresholds {
        p50: Some(1.0),
        p75: None,
        p90: Some(3.0),
        p99: Some(4.0),
    };
    let partial = PercentileThresholds {
        p75: Some(2.5),
        ..PercentileThresholds::default()
    };
    for (input, tp, lat) in [
        (
            "[1.0,null,3.0,4.0]",
            ThroughputThreshold::Percentile(full.clone()),
            LatencyThreshold::Percentile(full),
        ),
        (
            r#"{"p75":2.5,"other":1}"#,
            ThroughputThreshold::Percentile(partial.clone()),
            LatencyThreshold::Percentile(partial),
        ),
        (
            "12.5",
            ThroughputThreshold::Simple(12.5),
            LatencyThreshold::Simple(12.5),
        ),
    ] {
        assert_eq!(
            serde_json::from_str::<ThroughputThreshold>(input).ok(),
            Some(tp),
            "{input}"
        );
        assert_eq!(
            serde_json::from_str::<LatencyThreshold>(input).ok(),
            Some(lat),
            "{input}"
        );
    }
}
