//! Encoder tests build the body the Messages wire sends: a typed option is
//! definitory (the body key it writes), so these are unit tests. Extras over
//! recorded replies live in rig-cassette's Anthropic target; the ones here
//! cover fields no unary recording holds.

use serde_json::{Value, json};

use super::*;
use crate::completion::{
    CompletionRequest, CompletionResponse, Effort, Message, OnUnsupported, ProviderOptions,
};
use crate::error::ProviderError;
use crate::operation::Completion;
use crate::providers::anthropic::completion::{
    CLAUDE_FABLE_5_2, CLAUDE_HAIKU_4_5, CLAUDE_OPUS_4_8, CLAUDE_OPUS_5_5, CLAUDE_SONNET_4_6,
    CLAUDE_SONNET_5_5,
};
use crate::providers::anthropic::wire::{
    AnthropicConfig, Dialect, MESSAGES_API, MINIMAX, Messages, ZAI, compatible,
};
use crate::test_utils::provider_extensions::extra_of;
use crate::wire::{Body, Mode, Operation, Wire, WireFrame};

fn wire(model: &str) -> Messages {
    AnthropicConfig::new("sk-test").completion(model)
}

/// The body `wire` sends for `request`, prepared as the driver prepares it.
fn sent_on(wire: &Messages, request: CompletionRequest) -> Result<Value, ProviderError> {
    let request = Completion::prepare(request, &wire.describe())?;
    let encoded = wire.encode(request, Mode::Unary)?;
    let Body::Bytes(bytes) = encoded.request.body() else {
        return Err(ProviderError::request("a Messages body is JSON"));
    };
    Ok(serde_json::from_slice(bytes)?)
}

/// `request` carrying `options`.
fn with(request: CompletionRequest, options: &ProviderOptions) -> CompletionRequest {
    request.provider_options(options.clone())
}

/// The body Anthropic's `model` gets for a short prompt with `options`.
fn sent(model: &str, options: ProviderOptions) -> Value {
    sent_on(&wire(model), with(CompletionRequest::new("hi"), &options)).expect("the body encodes")
}

/// The refused option's name.
fn refused(result: Result<Value, ProviderError>) -> String {
    match result {
        Err(ProviderError::UnsupportedOption(option)) => option.option.into_owned(),
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn top_k_is_sent_at_the_top_level() {
    let body = sent(CLAUDE_HAIKU_4_5, ProviderOptions::new().set(TOP_K, 40));
    assert_eq!(body["top_k"], 40);
}

/// A model that fixes its sampling takes no `top_k`: refused by name under
/// `Error`, left out under `Ignore`.
#[test]
fn top_k_is_refused_on_a_model_that_fixes_its_sampling() {
    let options = ProviderOptions::new().set(TOP_K, 40);
    let request = with(CompletionRequest::new("hi"), &options);
    assert_eq!(
        refused(sent_on(&wire(CLAUDE_OPUS_4_8), request.clone())),
        "anthropic.*.top_k"
    );
    let ignored = request.on_unsupported(OnUnsupported::Ignore);
    let body = sent_on(&wire(CLAUDE_OPUS_4_8), ignored).expect("ignored, not refused");
    assert!(body.get("top_k").is_none(), "{body}");
}

#[test]
fn metadata_user_id_is_sent_under_metadata() {
    let body = sent(
        CLAUDE_SONNET_4_6,
        ProviderOptions::new().set(METADATA_USER_ID, "u-1"),
    );
    assert_eq!(body["metadata"], json!({"user_id": "u-1"}));
}

#[test]
fn inference_geo_is_sent() {
    for (geo, word) in [(InferenceGeo::Us, "us"), (InferenceGeo::Global, "global")] {
        let body = sent(
            CLAUDE_SONNET_4_6,
            ProviderOptions::new().set(INFERENCE_GEO, geo),
        );
        assert_eq!(body["inference_geo"], word);
    }
}

/// Fast mode is sent on the models that offer it and refused on a listed
/// model that does not; the standard speed goes anywhere.
#[test]
fn speed_is_sent_where_the_model_offers_it() {
    for model in [CLAUDE_FABLE_5_2, CLAUDE_OPUS_5_5] {
        let body = sent(model, ProviderOptions::new().set(SPEED, Speed::Fast));
        assert_eq!(body["speed"], "fast", "{model}");
    }
    let fast = with(
        CompletionRequest::new("hi"),
        &ProviderOptions::new().set(SPEED, Speed::Fast),
    );
    assert_eq!(
        refused(sent_on(&wire(CLAUDE_SONNET_5_5), fast)),
        "anthropic.*.speed"
    );
    let body = sent(
        CLAUDE_SONNET_5_5,
        ProviderOptions::new().set(SPEED, Speed::Standard),
    );
    assert_eq!(body["speed"], "standard");
}

/// The budget joins the mapped effort and the base's output format in one
/// `output_config`.
#[test]
fn task_budget_merges_into_output_config() {
    let schema: crate::schemars::Schema = serde_json::from_value(
        json!({"type": "object", "properties": {"answer": {"type": "string"}}}),
    )
    .expect("a schema");
    let request = CompletionRequest::new("hi")
        .reasoning(Effort::High)
        .output_schema(schema);
    let options = ProviderOptions::new().set(TASK_BUDGET, TaskBudget::new(20_000).remaining(5_000));
    let body = sent_on(&wire(CLAUDE_OPUS_4_8), with(request, &options)).expect("the body encodes");
    let config = &body["output_config"];
    assert_eq!(config["effort"], "high");
    assert!(config["format"].is_object(), "{config}");
    assert_eq!(
        config["task_budget"],
        json!({"type": "tokens", "total": 20000, "remaining": 5000})
    );
    let body = sent(
        CLAUDE_OPUS_4_8,
        ProviderOptions::new().set(TASK_BUDGET, TaskBudget::new(64_000)),
    );
    assert_eq!(
        body["output_config"],
        json!({"task_budget": {"type": "tokens", "total": 64000}})
    );
}

#[test]
fn fallbacks_are_sent_in_both_documented_forms() {
    let body = sent(
        CLAUDE_OPUS_5_5,
        ProviderOptions::new().set(FALLBACKS, Fallbacks::Default),
    );
    assert_eq!(body["fallbacks"], "default");
    let body = sent(
        CLAUDE_OPUS_5_5,
        ProviderOptions::new().set(
            FALLBACKS,
            Fallbacks::Models(vec![CLAUDE_OPUS_4_8.to_owned()]),
        ),
    );
    assert_eq!(body["fallbacks"], json!([{"model": CLAUDE_OPUS_4_8}]));
}

/// The history after a turn that ran in container `c-hist`.
fn container_history() -> Vec<Message> {
    let reply = json!({
        "type": "message", "id": "msg_1", "model": CLAUDE_SONNET_4_6, "role": "assistant",
        "stop_reason": "end_turn", "stop_sequence": null,
        "usage": {"input_tokens": 1, "output_tokens": 1},
        "container": {"id": "c-hist", "expires_at": "2026-10-03T00:00:00Z"},
        "content": [{"type": "text", "text": "done"}]
    });
    let response = crate::test_utils::decode_reply(
        &wire(CLAUDE_SONNET_4_6),
        &CompletionRequest::new("run it"),
        Mode::Unary,
        [WireFrame::Text(reply.to_string())],
        reply.clone(),
    )
    .expect("the reply folds");
    let turn = response.message().expect("an assistant turn");
    vec![Message::user("run it"), turn, Message::user("again")]
}

/// A typed container replaces the one the history names; without it the
/// history's container is sent.
#[test]
fn a_typed_container_replaces_the_history_container() {
    let request = CompletionRequest::from(container_history());
    let body = sent_on(&wire(CLAUDE_SONNET_4_6), request.clone()).expect("the body encodes");
    assert_eq!(body["container"], "c-hist");

    let typed = with(
        request.clone(),
        &ProviderOptions::new().set(CONTAINER, "c-typed"),
    );
    let body = sent_on(&wire(CLAUDE_SONNET_4_6), typed).expect("the body encodes");
    assert_eq!(body["container"], "c-typed");

    let skills = ContainerParam::Skills {
        id: None,
        skills: vec![
            Skill::new(SkillKind::Anthropic, "xlsx"),
            Skill::new(SkillKind::Custom, "skill_abc123").version("latest"),
        ],
    };
    let typed = with(request, &ProviderOptions::new().set(CONTAINER, skills));
    let body = sent_on(&wire(CLAUDE_SONNET_4_6), typed).expect("the body encodes");
    assert_eq!(
        body["container"],
        json!({"skills": [
            {"type": "anthropic", "skill_id": "xlsx"},
            {"type": "custom", "skill_id": "skill_abc123", "version": "latest"}
        ]})
    );
}

#[test]
fn context_management_is_sent() {
    let edits = ContextManagement::new(vec![json!({"type": "clear_tool_uses_20250919"})]);
    let body = sent(
        CLAUDE_OPUS_5_5,
        ProviderOptions::new().set(CONTEXT_MANAGEMENT, edits),
    );
    assert_eq!(
        body["context_management"],
        json!({"edits": [{"type": "clear_tool_uses_20250919"}]})
    );
}

#[test]
fn mcp_servers_are_sent() {
    let body = sent(
        CLAUDE_OPUS_5_5,
        ProviderOptions::new()
            .push(
                MCP_SERVERS,
                McpServer::new("https://mcp.example.com/sse", "example"),
            )
            .push(
                MCP_SERVERS,
                McpServer::new("https://mcp.example.org/sse", "private").authorization_token("t"),
            ),
    );
    assert_eq!(
        body["mcp_servers"],
        json!([
            {"type": "url", "url": "https://mcp.example.com/sse", "name": "example"},
            {"type": "url", "url": "https://mcp.example.org/sse", "name": "private",
                "authorization_token": "t"}
        ])
    );
}

/// `None` sends `null`, which the API reads as a conversation's first
/// request.
#[test]
fn diagnostics_previous_message_id_sends_null_or_an_id() {
    let body = sent(
        CLAUDE_OPUS_5_5,
        ProviderOptions::new().set(DIAGNOSTICS_PREVIOUS_MESSAGE_ID, None),
    );
    assert_eq!(body["diagnostics"], json!({"previous_message_id": null}));
    let body = sent(
        CLAUDE_OPUS_5_5,
        ProviderOptions::new().set(DIAGNOSTICS_PREVIOUS_MESSAGE_ID, Some("msg_1".to_owned())),
    );
    assert_eq!(body["diagnostics"], json!({"previous_message_id": "msg_1"}));
}

/// `additional_params` sits above the typed layer, leaf by leaf.
#[test]
fn raw_additional_params_beat_typed_options() {
    let options = ProviderOptions::new()
        .set(TOP_K, 40)
        .set(METADATA_USER_ID, "typed");
    let request = with(CompletionRequest::new("hi"), &options)
        .additional_params(json!({"top_k": 5, "metadata": {"user_id": "raw"}}));
    let body = sent_on(&wire(CLAUDE_HAIKU_4_5), request).expect("the body encodes");
    assert_eq!(body["top_k"], 5);
    assert_eq!(body["metadata"], json!({"user_id": "raw"}));
}

/// Every option set at once writes no leaf a mapped option, the request or
/// the wire owns.
#[test]
fn no_field_writes_a_reserved_leaf() {
    let options = ProviderOptions::new()
        .set(TOP_K, 1)
        .set(METADATA_USER_ID, "u")
        .set(INFERENCE_GEO, InferenceGeo::Us)
        .set(SPEED, Speed::Fast)
        .set(TASK_BUDGET, TaskBudget::new(20_000).remaining(1))
        .set(FALLBACKS, Fallbacks::Default)
        .set(CONTAINER, "c")
        .set(
            CONTEXT_MANAGEMENT,
            ContextManagement::new(vec![json!({"type": "x"})]),
        )
        .push(MCP_SERVERS, McpServer::new("u", "n"))
        .set(DIAGNOSTICS_PREVIOUS_MESSAGE_ID, None);
    let value = Value::Object(options.get::<AnthropicExt>().unwrap_or_default());
    let shared = &value["*"];
    assert_eq!(
        value.as_object().map(|sections| sections.len()),
        Some(1),
        "{value}"
    );
    for pointer in [
        "/model",
        "/messages",
        "/max_tokens",
        "/system",
        "/temperature",
        "/top_p",
        "/stop_sequences",
        "/stream",
        "/tools",
        "/tool_choice",
        "/cache_control",
        "/service_tier",
        "/thinking",
        "/output_config/effort",
        "/output_config/format",
    ] {
        assert!(shared.pointer(pointer).is_none(), "{pointer} in {shared}");
    }
    assert_eq!(
        shared.as_object().map(|fields| fields.len()),
        Some(10),
        "every field is set: {shared}"
    );
}

/// A gateway speaking the Messages format reads its own entry, never
/// Anthropic's.
#[test]
fn an_anthropic_entry_is_not_read_by_a_dialect() {
    let options = ProviderOptions::new()
        .set(TOP_K, 40)
        .set(METADATA_USER_ID, "u-1");
    for (dialect, model) in [(&ZAI, "glm-4.6"), (&MINIMAX, "MiniMax-M2.7")] {
        let gateway =
            |dialect: &Dialect| AnthropicConfig::with_key(dialect, "sk-test").completion(model);
        let plain = sent_on(&gateway(dialect), CompletionRequest::new("hi")).expect("encodes");
        let typed = sent_on(
            &gateway(dialect),
            with(CompletionRequest::new("hi"), &options),
        )
        .expect("encodes");
        assert_eq!(plain, typed, "{}", dialect.name);
    }
}

/// The response `reply` folds into on `wire`, with `reply` as its raw
/// document.
fn folded(wire: &Messages, reply: &Value) -> CompletionResponse {
    crate::test_utils::decode_reply(
        wire,
        &CompletionRequest::new("hi"),
        Mode::Unary,
        [WireFrame::Text(reply.to_string())],
        reply.clone(),
    )
    .expect("the reply folds")
}

/// A Messages reply with `content` and `usage`, and `extra` merged in.
fn reply(content: Value, usage: Value, extra: Value) -> Value {
    let mut reply = json!({
        "type": "message", "id": "msg_1", "model": CLAUDE_OPUS_5_5, "role": "assistant",
        "content": content, "stop_reason": "end_turn", "stop_sequence": null,
        "usage": usage,
    });
    if let (Some(reply), Value::Object(extra)) = (reply.as_object_mut(), extra) {
        reply.extend(extra);
    }
    reply
}

/// Built here, not recorded: no unary recording holds `speed`, a refusal's
/// `stop_details` or a `fallback` block.
#[test]
fn extras_read_speed_stop_details_and_a_leading_fallback() {
    let refusal = reply(
        json!([
            {"type": "fallback", "from": {"model": CLAUDE_OPUS_5_5}, "to": {"model": CLAUDE_OPUS_4_8}},
            {"type": "text", "text": "ok"}
        ]),
        json!({"input_tokens": 1, "output_tokens": 1, "speed": "fast"}),
        json!({"stop_details": {"type": "refusal", "category": "cyber", "explanation": "no"}}),
    );
    let refused = folded(&wire(CLAUDE_OPUS_5_5), &refusal);
    assert_eq!(extra_of(&refused, reply::SPEED).as_deref(), Some("fast"));
    assert_eq!(
        extra_of(&refused, reply::STOP_DETAILS),
        Some(StopDetails {
            kind: "refusal".to_owned(),
            category: Some("cyber".to_owned()),
            explanation: Some("no".to_owned()),
        })
    );
    assert_eq!(
        extra_of(&refused, reply::FALLBACK_MODEL).as_deref(),
        Some(CLAUDE_OPUS_4_8)
    );
    assert_eq!(
        extra_of(&refused, reply::STOP_REASON).as_deref(),
        Some("end_turn")
    );

    let late = reply(
        json!([
            {"type": "text", "text": "ok"},
            {"type": "fallback", "from": {"model": CLAUDE_OPUS_5_5}, "to": {"model": CLAUDE_OPUS_4_8}}
        ]),
        json!({"input_tokens": 1, "output_tokens": 1}),
        json!({}),
    );
    let late = on(late);
    assert_eq!(
        extra_of(&late, reply::FALLBACK_MODEL),
        None,
        "only a leading block switches"
    );
    assert_eq!(extra_of(&late, reply::SPEED), None);
}

/// A Messages reply of Anthropic's with `raw` as its document, unfolded.
fn on(raw: Value) -> CompletionResponse {
    CompletionResponse::new(
        Vec::new(),
        crate::completion::Usage::new(),
        crate::message::Origin::new(MESSAGES_API, AnthropicExt::PROVIDER, CLAUDE_OPUS_5_5),
        raw,
    )
}

/// A leading fallback block whose model is not a string fails the read;
/// another leading block reads `None`.
#[test]
fn a_mistyped_fallback_model_fails_the_read() {
    let mistyped = on(json!({"content": [{"type": "fallback", "to": {"model": 17}}]}));
    assert!(mistyped.extra(reply::FALLBACK_MODEL).is_err());
    let text = on(json!({"content": [{"type": "text", "text": "hi"}]}));
    assert!(matches!(text.extra(reply::FALLBACK_MODEL), Ok(None)));
}

/// Extras belong to the provider and route that produced the reply.
#[test]
fn extras_are_none_for_another_provider_or_route() {
    let body = reply(
        json!([{"type": "text", "text": "ok"}]),
        json!({"input_tokens": 1, "output_tokens": 1}),
        json!({}),
    );
    let gateway = AnthropicConfig::with_key(&MINIMAX, "sk-test").completion("MiniMax-M2.7");
    assert_eq!(extra_of(&folded(&gateway, &body), reply::STOP_REASON), None);
    let other_route = CompletionResponse::new(
        Vec::new(),
        crate::completion::Usage::new(),
        crate::message::Origin::new("openai.chat", AnthropicExt::PROVIDER, CLAUDE_OPUS_5_5),
        body,
    );
    assert_eq!(extra_of(&other_route, reply::STOP_REASON), None);
}

/// A mistyped field is refused, never read as stating nothing. A parent
/// that is no object, and a `null` or empty value, state nothing.
#[test]
fn extras_refuse_a_mistyped_field() {
    assert!(
        on(json!({"usage": {"service_tier": 7}}))
            .extra(reply::SERVICE_TIER)
            .is_err()
    );
    assert!(
        on(json!({"stop_reason": {}}))
            .extra(reply::STOP_REASON)
            .is_err()
    );
    assert!(
        on(json!({"container": "c"}))
            .extra(reply::CONTAINER)
            .is_err()
    );
    for raw in [
        json!({"usage": "x"}),
        json!({"usage": null, "stop_reason": null, "content": []}),
        json!({"content": "not a list"}),
    ] {
        let raw = on(raw);
        assert_eq!(extra_of(&raw, reply::SERVICE_TIER), None);
        assert_eq!(extra_of(&raw, reply::STOP_REASON), None);
        assert_eq!(extra_of(&raw, reply::FALLBACK_MODEL), None);
    }
}

/// What `wire` answers for `request`: the option `Error` refuses, the body
/// `Ignore` sends, and the refusals `Model::check` lists.
fn answers(wire: &Messages, request: &CompletionRequest) -> (String, Value, Vec<String>) {
    use crate::completion::CheckError;
    let ignored = request.clone().on_unsupported(OnUnsupported::Ignore);
    let model = crate::driver::Model::new(
        wire.clone(),
        crate::test_utils::RecordingHttpClient::new("{}"),
    );
    let listed = match model.check(request) {
        Err(CheckError::Unsupported(refused)) => refused,
        other => panic!("expected refusals, got {other:?}"),
    };
    (
        refused(sent_on(wire, request.clone())),
        sent_on(wire, ignored).expect("ignored, not refused"),
        listed
            .iter()
            .map(|refusal| format!("{}: {}", refusal.option, refusal.reason))
            .collect(),
    )
}

/// The wire owns the `top_k` and fast-mode rules, so a request that went
/// through serde is refused, skipped and checked as the one built here.
#[test]
fn refusals_are_the_same_after_a_serde_round_trip() {
    for (model, options, field, reason) in [
        (
            CLAUDE_OPUS_4_8,
            ProviderOptions::new().set(TOP_K, 40),
            "top_k",
            "this model does not take `top_k`",
        ),
        (
            CLAUDE_SONNET_5_5,
            ProviderOptions::new().set(SPEED, Speed::Fast),
            "speed",
            "fast mode runs on Claude Fable 5.2, Opus 5.5, Opus 5 and Opus 4.8 only",
        ),
    ] {
        let request = with(CompletionRequest::new("hi"), &options);
        let value = serde_json::to_value(&request).expect("the request serializes");
        let back: CompletionRequest = serde_json::from_value(value).expect("it reads back");
        let (refused, body, listed) = answers(&wire(model), &request);
        assert_eq!(refused, format!("anthropic.*.{field}"));
        assert!(body.get(field).is_none(), "{body}");
        assert_eq!(listed, [format!("anthropic.*.{field}: {reason}")]);
        assert_eq!(answers(&wire(model), &back), (refused, body, listed));
    }
}

/// The rules are Anthropic's dialect's: another Messages-format provider
/// sends the same fields of its own entry, for a model id Anthropic's own
/// API refuses both on.
#[test]
fn another_messages_dialect_has_no_anthropic_refusal() {
    use crate::completion::CheckError;
    const CUSTOM: Dialect = compatible("custom", "https://custom.invalid", "CUSTOM_API_KEY", None);
    let fields = json!({"/top_k": 40, "/speed": "fast"});
    let request = |provider: &str| {
        let options =
            serde_json::from_value(json!({provider: {"*": fields}})).expect("pointers to values");
        CompletionRequest::new("hi").provider_options(options)
    };

    let anthropic = crate::driver::Model::new(
        wire(CLAUDE_SONNET_5_5),
        crate::test_utils::RecordingHttpClient::new("{}"),
    );
    let Err(CheckError::Unsupported(listed)) = anthropic.check(&request("anthropic")) else {
        panic!("Anthropic refuses both fields");
    };
    let listed: Vec<_> = listed.iter().map(|refusal| &*refusal.option).collect();
    assert_eq!(listed, ["anthropic.*.top_k", "anthropic.*.speed"]);

    for dialect in [&MINIMAX, &CUSTOM] {
        let gateway = AnthropicConfig::with_key(dialect, "sk-test").completion(CLAUDE_SONNET_5_5);
        let body = sent_on(&gateway, request(dialect.name)).expect("nothing is refused");
        assert_eq!(body["top_k"], 40, "{}", dialect.name);
        assert_eq!(body["speed"], "fast", "{}", dialect.name);
    }
}

/// A dated snapshot is ruled as the model it is a snapshot of, before and
/// after serde.
#[test]
fn fast_mode_is_ruled_by_the_model_a_snapshot_names() {
    let fast = with(
        CompletionRequest::new("hi"),
        &ProviderOptions::new().set(SPEED, Speed::Fast),
    );
    let value = serde_json::to_value(&fast).expect("the request serializes");
    let back: CompletionRequest = serde_json::from_value(value).expect("it reads back");
    for request in [fast, back] {
        let body = sent_on(&wire("claude-opus-5-5-20260101"), request.clone())
            .expect("Opus 5.5 offers fast mode");
        assert_eq!(body["speed"], "fast");
        assert_eq!(
            refused(sent_on(&wire("claude-sonnet-5-5-20260101"), request)),
            "anthropic.*.speed"
        );
    }
}

/// `container` is one value however it is spelled, so overlaying an id
/// between two container objects is associative and the last one wins.
#[test]
fn overlaying_a_container_that_changes_shape_is_associative() {
    let skills = |id: &str| ContainerParam::Skills {
        id: Some(id.to_owned()),
        skills: vec![Skill::new(SkillKind::Anthropic, "xlsx")],
    };
    let a = ProviderOptions::new()
        .set(CONTAINER, skills("c-a"))
        .set(TOP_K, 5);
    let b = ProviderOptions::new().set(CONTAINER, "c-b");
    let c = ProviderOptions::new()
        .set(CONTAINER, skills("c-c"))
        .set(METADATA_USER_ID, "u-1");
    let left = a.clone().overlay(&b).overlay(&c);
    assert_eq!(left, a.clone().overlay(&b.clone().overlay(&c)));
    let body = sent(CLAUDE_SONNET_4_6, left);
    assert_eq!(body["container"]["id"], "c-c");
    assert_eq!(body["top_k"], 5);
    assert_eq!(body["metadata"], json!({"user_id": "u-1"}));
    let body = sent(CLAUDE_SONNET_4_6, a.overlay(&b));
    assert_eq!(body["container"], "c-b");
}
