//! OpenRouter's typed options as the bodies they encode to, and its extras
//! read from recorded replies. The encoder tests are unit tests because no
//! recording sends typed provider options; the extras tests decode recorded
//! unary replies.

use serde_json::{Value, json};

use super::*;
use crate::completion::{CompletionRequest, Effort, ProviderOptions};
use crate::providers::openai::wire::{Chat, OPENROUTER, OpenAIConfig};
use crate::test_utils::provider_extensions::extra_of;
use crate::test_utils::provider_extensions::{
    assert_keys_reserve_no_leaf, body_of, encoded_body, recorded_reply, reply_of,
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
    ModelFallbacks::new(models.iter().copied()).unwrap_or_else(|error| panic!("{error}"))
}

#[test]
fn provider_preferences_land_under_provider() {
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
    let body = body(ProviderOptions::new().set(PROVIDER, preferences));
    assert_eq!(
        body["provider"],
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
}

#[test]
fn a_simple_sort_is_its_strategy() {
    let body = body(ProviderOptions::new().set(PROVIDER, ProviderPreferences::new().cheapest()));
    assert_eq!(body["provider"], json!({"sort": "price"}));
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
fn every_key_lands_at_its_pointer() {
    let body = body(every_key());
    assert_eq!(body["provider"], json!({"zdr": true}));
    assert_eq!(body["models"], json!(["anthropic/claude-sonnet-4.6"]));
    assert_eq!(body["plugins"], json!([{"id": "web", "max_results": 3}]));
    assert_eq!(body["session_id"], "session-1");
    assert_eq!(body["metadata"], json!({"tenant": "acme"}));
    assert_eq!(
        body["reasoning"],
        json!({"exclude": true, "summary": "detailed"})
    );
    assert_eq!(body["top_k"], 40);
    assert_eq!(body["min_p"], 0.05);
    assert_eq!(body["top_a"], 0.2);
    assert_eq!(body["repetition_penalty"], 1.1);
    assert_eq!(body["user"], "user-1");
}

#[test]
fn reasoning_exclude_joins_the_mapped_effort() {
    let request = with(ProviderOptions::new().set(REASONING_EXCLUDE, true)).reasoning(Effort::High);
    let body = encoded_body(&chat("openai/gpt-5-mini"), request, Mode::Unary)
        .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(
        body["reasoning"],
        json!({"effort": "high", "exclude": true})
    );
}

/// One entry serves both routes: the shared section reaches the Responses
/// body too.
#[test]
fn options_reach_the_responses_route() {
    let wire = OpenAIConfig::with_key(&OPENROUTER, "key").responses(MODEL);
    let options = ProviderOptions::new()
        .set(PROVIDER, ProviderPreferences::new().only(["openai"]))
        .set(TOP_K, 5);
    let body = body_of(&wire, options);
    assert_eq!(body["provider"], json!({"only": ["openai"]}));
    assert_eq!(body["top_k"], 5);
}

#[test]
fn no_option_writes_a_leaf_the_request_or_a_mapped_option_owns() {
    assert_keys_reserve_no_leaf(
        &[chat(MODEL), chat("anthropic/claude-sonnet-4.6")],
        OpenRouterExt::PROVIDER,
        &every_key(),
    );
}

// Model fallbacks: the typed `ModelFallbacks` list against the encoded
// body.

#[test]
fn model_fallbacks_serialize_model_and_models() {
    let body = body_of(
        &chat("openai/gpt-4o"),
        ProviderOptions::new().set(
            MODELS,
            fallbacks(&["anthropic/claude-sonnet-4.6", "gryphe/mythomax-l2-13b"]),
        ),
    );
    assert_eq!(body["model"], "openai/gpt-4o");
    assert_eq!(
        body["models"],
        json!(["anthropic/claude-sonnet-4.6", "gryphe/mythomax-l2-13b"])
    );
}

#[test]
fn model_fallbacks_keep_the_request_model_override_as_primary() {
    let mut request =
        with(ProviderOptions::new().set(MODELS, fallbacks(&["anthropic/claude-sonnet-4.6"])));
    request.model = Some("google/gemini-2.5-flash".to_owned());
    let body = encoded_body(&chat("openai/gpt-4o"), request, Mode::Unary)
        .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(body["model"], "google/gemini-2.5-flash");
    assert_eq!(body["models"], json!(["anthropic/claude-sonnet-4.6"]));
}

#[test]
fn model_fallbacks_merge_with_provider_preferences() {
    let body = body(
        ProviderOptions::new()
            .set(
                PROVIDER,
                ProviderPreferences::new().require_parameters(true),
            )
            .set(MODELS, fallbacks(&["anthropic/claude-sonnet-4.6"])),
    );
    assert_eq!(body["provider"]["require_parameters"], true);
    assert_eq!(body["models"], json!(["anthropic/claude-sonnet-4.6"]));
}

#[test]
fn model_fallbacks_reject_an_empty_list() {
    assert_eq!(ModelFallbacks::new(Vec::<&str>::new()), Err(EmptyFallbacks));
}

/// Raw `additional_params` rank above typed options, so the raw list wins.
#[test]
fn raw_models_beat_typed_fallbacks() {
    let request = with(ProviderOptions::new().set(MODELS, fallbacks(&["typed-fallback"])))
        .additional_params(json!({"models": ["from-additional-params"]}));
    let body = encoded_body(&chat("openai/gpt-4o"), request, Mode::Unary)
        .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(body["models"], json!(["from-additional-params"]));
}

#[test]
fn model_fallbacks_are_omitted_when_unset() {
    let request = CompletionRequest::new("hi").provider_options(ProviderOptions::new());
    let body =
        encoded_body(&chat(MODEL), request, Mode::Unary).unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(body["model"], MODEL);
    assert!(body.get("models").is_none(), "{body}");
}

#[test]
fn model_fallbacks_survive_a_streaming_encode() {
    let request =
        with(ProviderOptions::new().set(MODELS, fallbacks(&["anthropic/claude-sonnet-4.6"])));
    let body = encoded_body(&chat("openai/gpt-4o"), request, Mode::Streaming)
        .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(body["model"], "openai/gpt-4o");
    assert_eq!(body["models"], json!(["anthropic/claude-sonnet-4.6"]));
    assert_eq!(body["stream"], true);
}

#[tokio::test]
async fn chat_extras_from_a_unary_recording() {
    let reply = reply_of(
        chat(MODEL),
        recorded_reply(
            "openrouter",
            "raw_capture_matrix/raw_round_trips_openrouter_type",
            0,
        ),
    )
    .await;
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
            .and_then(|details| details.get("upstream_inference_cost")),
        Some(&json!(2.7e-6))
    );
    assert_eq!(
        extra_of(&reply, reply::PROMPT_TOKENS_DETAILS)
            .as_ref()
            .and_then(|details| details.get("cached_tokens")),
        Some(&json!(0))
    );
    assert_eq!(extra_of(&reply, reply::ANNOTATIONS), None);
}

#[tokio::test]
async fn responses_extras_from_a_unary_recording() {
    let reply = reply_of(
        OpenAIConfig::with_key(&OPENROUTER, "key").responses("google/gemini-3-flash-preview"),
        recorded_reply(
            "openrouter",
            "openai_responses_compat/openai_responses_raw_response_accepts_service_tier_metadata",
            0,
        ),
    )
    .await;
    assert_eq!(extra_of(&reply, reply::COST), Some(2.85e-5));
    assert_eq!(
        extra_of(&reply, reply::SERVICE_TIER).as_deref(),
        Some("default")
    );
    assert_eq!(extra_of(&reply, reply::IS_BYOK), Some(false));
    assert_eq!(extra_of(&reply, reply::PROVIDER), None);
    assert_eq!(extra_of(&reply, reply::NATIVE_FINISH_REASON), None);
    assert_eq!(extra_of(&reply, reply::PROMPT_TOKENS_DETAILS), None);
    assert_eq!(
        extra_of(&reply, reply::INPUT_TOKENS_DETAILS)
            .as_ref()
            .and_then(|details| details.get("cache_write_tokens")),
        Some(&json!(0))
    );
}

/// A stream's `raw` is the unary document, so the extras of the recorded
/// stream equal those of the recorded unary answer of the same prompt,
/// `native_finish_reason` included.
#[tokio::test]
async fn chat_extras_read_alike_from_a_recorded_stream() {
    use crate::test_utils::provider_extensions::{recorded_reply, streamed_reply_of};

    let fields = |reply: crate::completion::CompletionResponse| {
        let text = [
            extra_of(&reply, reply::PROVIDER),
            extra_of(&reply, reply::NATIVE_FINISH_REASON),
            extra_of(&reply, reply::SERVICE_TIER),
            extra_of(&reply, reply::SYSTEM_FINGERPRINT),
        ];
        let values = [
            reply::PROMPT_TOKENS_DETAILS,
            reply::SERVER_TOOL_USE_DETAILS,
            reply::OPENROUTER_METADATA,
        ]
        .map(|key| extra_of(&reply, key));
        (
            text,
            values,
            extra_of(&reply, reply::COST),
            extra_of(&reply, reply::COST_DETAILS),
            extra_of(&reply, reply::IS_BYOK),
            extra_of(&reply, reply::ANNOTATIONS),
        )
    };
    let streamed = fields(
        streamed_reply_of(
            chat(MODEL),
            recorded_reply(
                "openrouter",
                "raw_stream_capture_matrix/stream_raw_exposes_terminal_cost_and_provider",
                0,
            ),
        )
        .await,
    );
    let unary = fields(
        reply_of(
            chat(MODEL),
            recorded_reply(
                "openrouter",
                "raw_capture_matrix/raw_round_trips_openrouter_type",
                0,
            ),
        )
        .await,
    );
    assert_eq!(streamed, unary);
    let [provider, native_finish_reason, _, _] = &streamed.0;
    assert_eq!(provider.as_deref(), Some("Azure"));
    assert_eq!(streamed.2, Some(2.7e-6));
    assert_eq!(native_finish_reason.as_deref(), Some("stop"));
}

/// One document read on each route: the shared keys read on both, and each
/// route-only key only on its own route.
#[test]
fn route_only_keys_read_on_their_route_alone() {
    use crate::test_utils::provider_extensions::raw_reply;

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
    let chat = raw_reply("openai.chat", "openrouter", raw.clone());
    let responses = raw_reply("openai.responses", "openrouter", raw);
    for reply in [&chat, &responses] {
        assert_eq!(extra_of(reply, reply::COST), Some(0.5));
        assert_eq!(extra_of(reply, reply::PROVIDER).as_deref(), Some("Azure"));
        assert_eq!(
            extra_of(reply, reply::SERVICE_TIER).as_deref(),
            Some("default")
        );
    }
    assert_eq!(
        extra_of(&chat, reply::SYSTEM_FINGERPRINT).as_deref(),
        Some("fp_1")
    );
    assert_eq!(
        extra_of(&chat, reply::PROMPT_TOKENS_DETAILS),
        Some(json!({"cached_tokens": 1}))
    );
    assert!(matches!(chat.extra(reply::INPUT_TOKENS_DETAILS), Ok(None)));
    assert_eq!(
        extra_of(&responses, reply::INPUT_TOKENS_DETAILS),
        Some(json!({"cached_tokens": 2}))
    );
    assert!(matches!(
        responses.extra(reply::SYSTEM_FINGERPRINT),
        Ok(None)
    ));
    assert!(matches!(
        responses.extra(reply::PROMPT_TOKENS_DETAILS),
        Ok(None)
    ));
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
    for (input, read) in [
        (
            "[1.0,null,3.0,4.0]",
            ThroughputThreshold::Percentile(full.clone()),
        ),
        (
            r#"{"p75":2.5,"other":1}"#,
            ThroughputThreshold::Percentile(partial.clone()),
        ),
        ("12.5", ThroughputThreshold::Simple(12.5)),
    ] {
        assert_eq!(
            serde_json::from_str::<ThroughputThreshold>(input).ok(),
            Some(read),
            "{input}"
        );
    }
    for (input, read) in [
        ("[1.0,null,3.0,4.0]", LatencyThreshold::Percentile(full)),
        (
            r#"{"p75":2.5,"other":1}"#,
            LatencyThreshold::Percentile(partial),
        ),
        ("12.5", LatencyThreshold::Simple(12.5)),
    ] {
        assert_eq!(
            serde_json::from_str::<LatencyThreshold>(input).ok(),
            Some(read),
            "{input}"
        );
    }
}
