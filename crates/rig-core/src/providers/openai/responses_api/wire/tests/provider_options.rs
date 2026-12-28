//! Typed provider options on the Responses wire, and the typed extras of its
//! replies.

use super::*;
use crate::completion::options::{
    CacheRetention, Effort, GenerationOptions, OnUnsupported, Reasoning,
};
use crate::completion::{ProviderOptions, ReplayTarget};
use crate::providers::chatgpt::extension as backend;
use crate::providers::openai::extension::responses::TOP_LOGPROBS;
use crate::providers::openai::extension::{
    ACCESS_PROGRAMS, AccessPrograms, BACKGROUND, CONTEXT_MANAGEMENT, CONVERSATION,
    ContextManagement, CyberAccess, INCLUDE, Include, ItemPhase, MAX_TOOL_CALLS, METADATA,
    OpenAiExt, PROMPT_CACHE_COMPARISON, PROMPT_CACHE_KEY, REASONING_CONTEXT, REASONING_MODE,
    REASONING_SUMMARY, ReasoningContext, ReasoningMode, ReasoningSummary, SAFETY_IDENTIFIER, STORE,
    TRUNCATION, Truncation, reply,
};
use crate::providers::openai::responses_api::Delivery;
use crate::providers::openai::{GPT_5_6, GPT_5_6_SOL, GPT_6_SOL};
use crate::test_utils::provider_extensions::extra_of;
use serde_json::{Value, json};

fn gpt_6() -> Responses {
    OpenAIConfig::new("test-key").responses(GPT_6_SOL)
}

fn body(wire: &Responses, generation: GenerationOptions, provider: ProviderOptions) -> Value {
    prepared_body_of(
        wire,
        prompt().options(generation).provider_options(provider),
    )
}

fn merged(mut base: Value, patch: Value) -> Value {
    fn merge(base: &mut Value, patch: Value) {
        match (base, patch) {
            (Value::Object(base), Value::Object(patch)) => {
                for (k, v) in patch {
                    merge(base.entry(k).or_insert(Value::Null), v);
                }
            }
            (base, patch) => *base = patch,
        }
    }
    merge(&mut base, patch);
    base
}

#[track_caller]
fn assert_adds(
    wire: &Responses,
    generation: GenerationOptions,
    provider: ProviderOptions,
    patch: Value,
) {
    let baseline = body(wire, generation.clone(), ProviderOptions::new());
    assert_eq!(body(wire, generation, provider), merged(baseline, patch));
}

fn openai_reply_fields(response: &completion::CompletionResponse) -> [Option<String>; 7] {
    [
        reply::SERVICE_TIER.on::<OpenAiExt>(),
        reply::REASONING_EFFORT.on(),
        reply::REASONING_SUMMARY.on(),
        reply::REASONING_MODE.on(),
        reply::REASONING_CONTEXT.on(),
        reply::PROMPT_CACHE_RETENTION.on(),
        reply::INCOMPLETE_REASON.on(),
    ]
    .map(|key| extra_of(response, key))
}

#[test]
fn shared_store_reaches_the_body_and_shapes_history_stateless() {
    let wire = OpenAIConfig::new("test-key").responses("gpt-5.4");
    let reply = json!({
        "id": "resp_1", "object": "response", "status": "completed", "model": "gpt-5.4",
        "output": [
            {"type": "reasoning", "id": "rs_1", "summary": []},
            {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
             "content": [{"type": "output_text", "text": "answer", "annotations": []}]}
        ]
    });
    let reply = crate::test_utils::history::decode(
        &wire,
        Mode::Unary,
        [crate::wire::WireFrame::Text(reply.to_string())],
    )
    .expect("the reply decodes");
    let history = vec![
        Message::user("q"),
        reply.message().expect("turn"),
        Message::user("again"),
    ];
    let reasoning_ids = |body: &Value| -> Vec<Value> {
        body["input"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|i| i["type"] == "reasoning")
            .map(|i| i["id"].clone())
            .collect()
    };

    let stored = prepared_body_of(&wire, turn(history.clone()));
    let stateless = prepared_body_of(
        &wire,
        turn(history).provider_options(ProviderOptions::new().set(STORE, false)),
    );
    assert_eq!(reasoning_ids(&stored), vec![json!("rs_1")]);
    assert_eq!(stateless["store"], json!(false));
    assert_eq!(stateless["include"], json!(["reasoning.encrypted_content"]));
    assert!(reasoning_ids(&stateless).is_empty(), "{stateless}");
}

#[test]
fn openai_typed_provider_options_reach_the_body() {
    let wire = gpt_6();
    let none = GenerationOptions::default;
    let cases = [
        (
            none(),
            ProviderOptions::new().insert(METADATA, "tenant", "acme"),
            json!({"metadata": {"tenant": "acme"}}),
        ),
        (
            none(),
            ProviderOptions::new().set(PROMPT_CACHE_KEY, "k1"),
            json!({"prompt_cache_key": "k1"}),
        ),
        (
            none(),
            ProviderOptions::new().set(SAFETY_IDENTIFIER, "u-1"),
            json!({"safety_identifier": "u-1"}),
        ),
        (
            none().reasoning(Effort::High),
            ProviderOptions::new().set(REASONING_SUMMARY, ReasoningSummary::Auto),
            json!({"reasoning": {"effort": "high", "summary": "auto"}}),
        ),
        (
            none(),
            ProviderOptions::new().set(REASONING_CONTEXT, ReasoningContext::CurrentTurn),
            json!({"reasoning": {"context": "current_turn"}, "include": ["reasoning.encrypted_content"]}),
        ),
        (
            none().reasoning(Effort::Low),
            ProviderOptions::new().set(INCLUDE, [Include::FileSearchCallResults]),
            json!({"include": ["file_search_call.results", "reasoning.encrypted_content"]}),
        ),
        (
            none(),
            ProviderOptions::new().set(TRUNCATION, Truncation::Auto),
            json!({"truncation": "auto"}),
        ),
        (
            none(),
            ProviderOptions::new().set(
                CONTEXT_MANAGEMENT,
                [ContextManagement::compaction(Some(1000))],
            ),
            json!({"context_management": [{"type": "compaction", "compact_threshold": 1000}]}),
        ),
        (
            none().cache(CacheRetention::Long),
            ProviderOptions::new().set(PROMPT_CACHE_COMPARISON, "resp_0"),
            json!({"prompt_cache_options": {"ttl": "12h", "comparison_response_id": "resp_0"}}),
        ),
        (
            none(),
            ProviderOptions::new().set(BACKGROUND, true),
            json!({"background": true}),
        ),
        (
            none(),
            ProviderOptions::new().set(MAX_TOOL_CALLS, 3),
            json!({"max_tool_calls": 3}),
        ),
        (
            none(),
            ProviderOptions::new().set(
                ACCESS_PROGRAMS,
                AccessPrograms::cyber(CyberAccess::Standard),
            ),
            json!({"access_programs": {"cyber": "standard"}}),
        ),
    ];
    for (gen_opts, provider_opts, patch) in cases {
        assert_adds(&wire, gen_opts, provider_opts, patch);
    }
}

#[test]
fn reasoning_mode_matches_the_recorded_request() {
    let wire = OpenAIConfig::new("test-key").responses(GPT_5_6_SOL);
    let body = prepared_body_of(
        &wire,
        CompletionRequest::new("Reply with exactly: OK")
            .reasoning(Effort::High)
            .provider_options(ProviderOptions::new().set(REASONING_MODE, ReasoningMode::Pro)),
    );
    assert_eq!(
        body,
        json!({
            "include": ["reasoning.encrypted_content"],
            "input": [{"content": [{"text": "Reply with exactly: OK", "type": "input_text"}], "role": "user", "type": "message"}],
            "model": "gpt-5.6-sol",
            "reasoning": {"effort": "high", "mode": "pro"}
        })
    );
}

#[test]
fn conversation_reaches_the_body_and_continues_stored() {
    let options = ProviderOptions::new().set(CONVERSATION, "conv_1");
    let wire = gpt_6();
    assert!(wire.continues_stored(&prompt().provider_options(options.clone())));
    assert!(!wire.continues_stored(&prompt()));
    assert_adds(
        &wire,
        GenerationOptions::default(),
        options,
        json!({"conversation": "conv_1"}),
    );
}

#[test]
fn background_is_refused_on_a_websocket_session() {
    let wire = gpt_6();
    let typed = ProviderOptions::new().set(BACKGROUND, true);
    let error = wire
        .responses_request(
            &prompt().provider_options(typed.clone()),
            Delivery::WebSocket,
        )
        .expect_err("a typed background is refused");
    assert!(
        error
            .to_string()
            .contains("openai.openai.responses.background"),
        "{error}"
    );

    let ignored = wire
        .responses_request(
            &prompt()
                .on_unsupported(OnUnsupported::Ignore)
                .provider_options(typed),
            Delivery::WebSocket,
        )
        .expect("an ignored refusal encodes");
    assert!(ignored.get("background").is_none());

    let raw = wire
        .responses_request(
            &prompt().additional_params(json!({"background": true})),
            Delivery::WebSocket,
        )
        .expect("a raw background is dropped");
    assert!(raw.get("background").is_none());
}

#[test]
fn top_logprobs_is_checked_like_a_raw_key() {
    let wire = gpt_6();
    let typed = ProviderOptions::new().set(TOP_LOGPROBS, 2);
    let error = wire
        .encode(
            prompt()
                .provider_options(typed.clone())
                .reasoning(Effort::Medium),
            Mode::Unary,
        )
        .expect_err("gpt-6 reasons by default");
    assert_eq!(
        error.unsupported_option().map(|r| r.option.as_ref()),
        Some("top_logprobs")
    );
    assert_adds(
        &wire,
        GenerationOptions::default(),
        typed.clone(),
        json!({"top_logprobs": 2}),
    );
    assert_adds(
        &wire,
        GenerationOptions::default().reasoning(Reasoning::Off),
        typed,
        json!({"top_logprobs": 2}),
    );
}

#[test]
fn raw_additional_params_beat_typed_provider_options() {
    let body = prepared_body_of(
        &gpt_6(),
        prompt()
            .provider_options(ProviderOptions::new().set(STORE, true))
            .additional_params(json!({"store": false})),
    );
    assert_eq!(body["store"], json!(false));
}

#[test]
fn chatgpt_typed_provider_options_reach_the_body() {
    let wire = chatgpt();
    let none = GenerationOptions::default;
    for (provider_opts, patch) in [
        (ProviderOptions::new().set(PROMPT_CACHE_KEY, "k"), json!({})),
        (
            ProviderOptions::new().set(backend::PROMPT_CACHE_KEY, "k"),
            json!({"prompt_cache_key": "k"}),
        ),
        (
            ProviderOptions::new().insert(backend::CLIENT_METADATA, "x", "y"),
            json!({"client_metadata": {"x": "y"}}),
        ),
        (
            ProviderOptions::new().set(
                backend::ACCESS_PROGRAMS,
                AccessPrograms::cyber(CyberAccess::Standard),
            ),
            json!({"access_programs": {"cyber": "standard"}}),
        ),
    ] {
        assert_adds(&wire, none(), provider_opts, patch);
    }
    assert_eq!(
        body(
            &wire,
            none(),
            ProviderOptions::new().set(backend::PROMPT_CACHE_KEY, "k")
        )["store"],
        json!(false)
    );
}

#[test]
fn chatgpt_effort_asks_for_a_reasoning_summary() {
    let reasoning = |wire: &Responses, request: CompletionRequest| {
        prepared_body_of(wire, request).get("reasoning").cloned()
    };
    let high = || prompt().options(GenerationOptions::default().reasoning(Effort::High));
    assert_eq!(
        reasoning(&chatgpt(), high()),
        Some(json!({"effort": "high", "summary": "auto"}))
    );
    assert_eq!(
        reasoning(
            &chatgpt(),
            high().additional_params(json!({"reasoning": {"summary": "detailed"}}))
        ),
        Some(json!({"effort": "high", "summary": "detailed"}))
    );
    assert_eq!(
        reasoning(
            &chatgpt(),
            prompt().options(GenerationOptions::default().reasoning(Reasoning::Off))
        ),
        Some(json!({"effort": "none"}))
    );
    assert_eq!(reasoning(&chatgpt(), prompt()), None);
    assert_eq!(reasoning(&gpt_6(), high()), Some(json!({"effort": "high"})));
}

#[test]
fn prompt_cache_options_reach_the_request_typed_and_through_additional_params() {
    let wire = gpt_6();
    let typed = body(
        &wire,
        GenerationOptions::default().cache(CacheRetention::Long),
        ProviderOptions::new().set(PROMPT_CACHE_COMPARISON, "resp_0"),
    );
    let raw = prepared_body_of(
        &wire,
        prompt().additional_params(
            json!({"prompt_cache_options": {"ttl": "12h", "comparison_response_id": "resp_0"}}),
        ),
    );
    assert_eq!(typed, raw);
    assert_eq!(
        typed["prompt_cache_options"],
        json!({"ttl": "12h", "comparison_response_id": "resp_0"})
    );
    assert!(typed.get("prompt_cache_retention").is_none());

    let top = body(
        &OpenAIConfig::new("test-key").responses(GPT_5_6),
        GenerationOptions::default().cache(CacheRetention::Long),
        ProviderOptions::new().set(PROMPT_CACHE_KEY, "tenant:acme:v1"),
    );
    assert_eq!(
        (
            &top["prompt_cache_key"],
            &top["prompt_cache_options"]["ttl"]
        ),
        (&json!("tenant:acme:v1"), &json!("12h"))
    );
}

#[tokio::test]
async fn openai_extras_from_a_unary_recording() {
    let body = cassette_body("openai/gpt_5_6_reasoning/mode_pro_with_independent_effort.yaml");
    let response = folded_unary(OpenAIConfig::new("test-key").responses(GPT_5_6_SOL), &body).await;
    assert_eq!(
        openai_reply_fields(&response),
        [
            Some("default".into()),
            Some("high".into()),
            None,
            Some("pro".into()),
            Some("all_turns".into()),
            Some("24h".into()),
            None
        ]
    );
    assert_eq!(
        extra_of(&response, reply::PHASES),
        Some(vec![ItemPhase {
            id: "msg_01482f6e798b81cc006ab396ad536087d0bbd9124b114f5411".to_owned(),
            phase: Some("final_answer".to_owned()),
        }])
    );
    assert_eq!(
        extra_of(&response, reply::BILLING_PAYER).as_deref(),
        Some("developer")
    );
    assert_eq!(extra_of(&response, reply::SYSTEM_FINGERPRINT), None);
    assert_eq!(extra_of(&response, backend::reply::SERVICE_TIER), None);
}

#[tokio::test]
async fn openai_extras_of_an_incomplete_unary_recording() {
    let body = cassette_body("openai/reasoning_matrix_responses/capped.yaml");
    let response = folded_unary(gpt_6(), &body).await;
    assert_eq!(
        openai_reply_fields(&response)[1..],
        [
            Some("low".into()),
            Some("detailed".into()),
            Some("standard".into()),
            Some("current_turn".into()),
            Some("in_memory".into()),
            Some("max_output_tokens".into())
        ]
    );
    assert_eq!(extra_of(&response, reply::PHASES), None);
    assert_eq!(
        extra_of(&response, reply::BILLING_PAYER).as_deref(),
        Some("developer")
    );
}

#[tokio::test]
async fn chatgpt_extras_from_a_unary_recording() {
    let sse = cassette_body("chatgpt/codex_sessions/long_history_replay_nonstreaming.yaml");
    let response = folded_unary(chatgpt(), &sse).await;
    let vals = [
        backend::reply::SERVICE_TIER,
        backend::reply::REASONING_EFFORT,
        backend::reply::REASONING_SUMMARY,
        backend::reply::REASONING_MODE,
        backend::reply::REASONING_CONTEXT,
        backend::reply::PROMPT_CACHE_RETENTION,
        backend::reply::INCOMPLETE_REASON,
    ]
    .map(|key| extra_of(&response, key));
    assert_eq!(
        vals,
        [
            Some("default".into()),
            Some("none".into()),
            None,
            Some("standard".into()),
            Some("current_turn".into()),
            Some("24h".into()),
            None
        ]
    );
    assert_eq!(extra_of(&response, backend::reply::PHASES), None);
    assert_eq!(extra_of(&response, reply::SERVICE_TIER), None);
}

#[tokio::test]
async fn openai_extras_read_the_same_from_streamed_and_unary_recordings() {
    let wire = || OpenAIConfig::new("test-key").responses("gpt-4.1-nano");
    let unary = cassette_body(
        "openai/raw_capture_matrix/responses_raw_exposes_service_tier_and_store.yaml",
    );
    let streamed =
        cassette_body("openai/raw_stream_capture_matrix/responses_stream_raw_exposes_status.yaml");
    let (from_body, from_stream) = (
        folded_unary(wire(), &unary).await,
        folded_stream(wire(), &streamed).await,
    );
    assert_eq!(
        extra_of(&from_body, reply::BILLING_PAYER).as_deref(),
        Some("developer")
    );
    assert_eq!(extra_of(&from_stream, reply::BILLING_PAYER), None);
    assert_eq!(
        extra_of(&from_stream, reply::SERVICE_TIER).as_deref(),
        Some("default")
    );
    assert_eq!(
        extra_of(&from_stream, reply::PROMPT_CACHE_RETENTION).as_deref(),
        Some("in_memory")
    );
    assert_eq!(
        extra_of(&from_stream, reply::PHASES).as_ref().map(Vec::len),
        Some(1)
    );
    assert_eq!(
        extra_of(&from_body, reply::PHASES).as_ref().map(Vec::len),
        Some(1)
    );
    assert_eq!(
        openai_reply_fields(&from_body),
        openai_reply_fields(&from_stream)
    );
}

#[tokio::test]
async fn chatgpt_extras_read_the_same_phases_from_both_paths() {
    let sse = cassette_body("chatgpt/codex_sessions/streamed_phase_round_trips_on_follow_up.yaml");
    let fields = |r: completion::CompletionResponse| {
        (
            extra_of(&r, backend::reply::PHASES),
            extra_of(&r, backend::reply::SERVICE_TIER),
            extra_of(&r, backend::reply::REASONING_EFFORT),
        )
    };
    let (from_body, from_stream) = (
        fields(folded_unary(chatgpt(), &sse).await),
        fields(folded_stream(chatgpt(), &sse).await),
    );
    assert_eq!(
        from_stream.0,
        Some(vec![ItemPhase {
            id: "msg_0f892fbd3994996e016abc8bbc3e3c87d2913ed196f7d239c2".to_owned(),
            phase: Some("final_answer".to_owned()),
        }])
    );
    assert_eq!(from_stream, from_body);
}
