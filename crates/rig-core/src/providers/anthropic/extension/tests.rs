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

fn opts() -> ProviderOptions {
    ProviderOptions::new()
}

fn sent_on(wire: &Messages, request: CompletionRequest) -> Result<Value, ProviderError> {
    let request = Completion::prepare(request, &wire.describe())?;
    let encoded = wire.encode(request, Mode::Unary)?;
    let Body::Bytes(bytes) = encoded.request.body() else {
        return Err(ProviderError::request("a Messages body is JSON"));
    };
    Ok(serde_json::from_slice(bytes)?)
}

fn with(request: CompletionRequest, options: &ProviderOptions) -> CompletionRequest {
    request.provider_options(options.clone())
}

fn sent(model: &str, options: ProviderOptions) -> Value {
    sent_on(&wire(model), with(CompletionRequest::new("hi"), &options)).expect("encodes")
}

fn refused(result: Result<Value, ProviderError>) -> String {
    match result {
        Err(ProviderError::UnsupportedOption(option)) => option.option.into_owned(),
        other => panic!("expected a refusal, got {other:?}"),
    }
}

fn roundtrip(request: &CompletionRequest) -> CompletionRequest {
    serde_json::from_value(serde_json::to_value(request).expect("serializes")).expect("reloads")
}

fn folded(wire: &Messages, reply: &Value) -> CompletionResponse {
    crate::test_utils::decode_reply(
        wire,
        &CompletionRequest::new("hi"),
        Mode::Unary,
        [WireFrame::Text(reply.to_string())],
        reply.clone(),
    )
    .expect("folds")
}

fn reply(content: Value, usage: Value, extra: Value) -> Value {
    let mut r = json!({
        "type": "message", "id": "msg_1", "model": CLAUDE_OPUS_5_5, "role": "assistant",
        "content": content, "stop_reason": "end_turn", "stop_sequence": null, "usage": usage,
    });
    if let (Some(r), Value::Object(extra)) = (r.as_object_mut(), extra) {
        r.extend(extra);
    }
    r
}

fn on(raw: Value) -> CompletionResponse {
    CompletionResponse::new(
        Vec::new(),
        crate::completion::Usage::new(),
        crate::message::Origin::new(MESSAGES_API, AnthropicExt::PROVIDER, CLAUDE_OPUS_5_5),
        raw,
    )
}

#[test]
fn typed_options_encode_to_expected_fields() {
    for (model, options, key, expected) in [
        (CLAUDE_HAIKU_4_5, opts().set(TOP_K, 40), "top_k", json!(40)),
        (
            CLAUDE_SONNET_4_6,
            opts().set(METADATA_USER_ID, "u-1"),
            "metadata",
            json!({"user_id": "u-1"}),
        ),
        (
            CLAUDE_SONNET_4_6,
            opts().set(INFERENCE_GEO, InferenceGeo::Us),
            "inference_geo",
            json!("us"),
        ),
        (
            CLAUDE_SONNET_4_6,
            opts().set(INFERENCE_GEO, InferenceGeo::Global),
            "inference_geo",
            json!("global"),
        ),
        (
            CLAUDE_FABLE_5_2,
            opts().set(SPEED, Speed::Fast),
            "speed",
            json!("fast"),
        ),
        (
            CLAUDE_OPUS_5_5,
            opts().set(SPEED, Speed::Fast),
            "speed",
            json!("fast"),
        ),
        (
            CLAUDE_SONNET_5_5,
            opts().set(SPEED, Speed::Standard),
            "speed",
            json!("standard"),
        ),
        (
            CLAUDE_OPUS_4_8,
            opts().set(TASK_BUDGET, TaskBudget::new(64_000)),
            "output_config",
            json!({"task_budget": {"type": "tokens", "total": 64000}}),
        ),
        (
            CLAUDE_OPUS_5_5,
            opts().set(FALLBACKS, Fallbacks::Default),
            "fallbacks",
            json!("default"),
        ),
        (
            CLAUDE_OPUS_5_5,
            opts().set(
                FALLBACKS,
                Fallbacks::Models(vec![CLAUDE_OPUS_4_8.to_owned()]),
            ),
            "fallbacks",
            json!([{"model": CLAUDE_OPUS_4_8}]),
        ),
        (
            CLAUDE_OPUS_5_5,
            opts().set(
                CONTEXT_MANAGEMENT,
                ContextManagement::new(vec![json!({"type": "clear_tool_uses_20250919"})]),
            ),
            "context_management",
            json!({"edits": [{"type": "clear_tool_uses_20250919"}]}),
        ),
        (
            CLAUDE_OPUS_5_5,
            opts()
                .push(
                    MCP_SERVERS,
                    McpServer::new("https://mcp.example.com/sse", "example"),
                )
                .push(
                    MCP_SERVERS,
                    McpServer::new("https://mcp.example.org/sse", "private")
                        .authorization_token("t"),
                ),
            "mcp_servers",
            json!([
                {"type": "url", "url": "https://mcp.example.com/sse", "name": "example"},
                {"type": "url", "url": "https://mcp.example.org/sse", "name": "private", "authorization_token": "t"}
            ]),
        ),
        (
            CLAUDE_OPUS_5_5,
            opts().set(DIAGNOSTICS_PREVIOUS_MESSAGE_ID, None),
            "diagnostics",
            json!({"previous_message_id": null}),
        ),
        (
            CLAUDE_OPUS_5_5,
            opts().set(DIAGNOSTICS_PREVIOUS_MESSAGE_ID, Some("msg_1".to_owned())),
            "diagnostics",
            json!({"previous_message_id": "msg_1"}),
        ),
    ] {
        assert_eq!(sent(model, options)[key], expected, "{model} {key}");
    }

    // Task budget merges with effort + output_schema in output_config.
    let schema: crate::schemars::Schema = serde_json::from_value(
        json!({"type": "object", "properties": {"answer": {"type": "string"}}}),
    )
    .expect("schema");
    let req = CompletionRequest::new("hi")
        .reasoning(Effort::High)
        .output_schema(schema);
    let body = sent_on(
        &wire(CLAUDE_OPUS_4_8),
        with(
            req,
            &opts().set(TASK_BUDGET, TaskBudget::new(20_000).remaining(5_000)),
        ),
    )
    .expect("encodes");
    let config = &body["output_config"];
    assert_eq!(config["effort"], "high");
    assert!(config["format"].is_object());
    assert_eq!(
        config["task_budget"],
        json!({"type": "tokens", "total": 20000, "remaining": 5000})
    );

    // Raw additional_params beat typed options leaf by leaf.
    let req = with(
        CompletionRequest::new("hi"),
        &opts().set(TOP_K, 40).set(METADATA_USER_ID, "typed"),
    )
    .additional_params(json!({"top_k": 5, "metadata": {"user_id": "raw"}}));
    let body = sent_on(&wire(CLAUDE_HAIKU_4_5), req).expect("encodes");
    assert_eq!(body["top_k"], 5);
    assert_eq!(body["metadata"], json!({"user_id": "raw"}));
}

#[test]
fn container_history_replacement_and_associative_overlay() {
    let hist_reply = json!({
        "type": "message", "id": "msg_1", "model": CLAUDE_SONNET_4_6, "role": "assistant",
        "stop_reason": "end_turn", "stop_sequence": null,
        "usage": {"input_tokens": 1, "output_tokens": 1},
        "container": {"id": "c-hist", "expires_at": "2026-10-03T00:00:00Z"},
        "content": [{"type": "text", "text": "done"}]
    });
    let w = wire(CLAUDE_SONNET_4_6);
    let turn = folded(&w, &hist_reply).message().expect("turn");
    let req = CompletionRequest::from(vec![Message::user("run it"), turn, Message::user("again")]);
    assert_eq!(
        sent_on(&w, req.clone()).expect("encodes")["container"],
        "c-hist"
    );
    assert_eq!(
        sent_on(&w, with(req.clone(), &opts().set(CONTAINER, "c-typed"))).expect("encodes")["container"],
        "c-typed"
    );
    let skills = ContainerParam::Skills {
        id: None,
        skills: vec![
            Skill::new(SkillKind::Anthropic, "xlsx"),
            Skill::new(SkillKind::Custom, "skill_abc123").version("latest"),
        ],
    };
    assert_eq!(
        sent_on(&w, with(req, &opts().set(CONTAINER, skills))).expect("encodes")["container"],
        json!({"skills": [{"type": "anthropic", "skill_id": "xlsx"}, {"type": "custom", "skill_id": "skill_abc123", "version": "latest"}]})
    );

    let skill_id = |id: &str| ContainerParam::Skills {
        id: Some(id.to_owned()),
        skills: vec![Skill::new(SkillKind::Anthropic, "xlsx")],
    };
    let a = opts().set(CONTAINER, skill_id("c-a")).set(TOP_K, 5);
    let b = opts().set(CONTAINER, "c-b");
    let c = opts()
        .set(CONTAINER, skill_id("c-c"))
        .set(METADATA_USER_ID, "u-1");
    let left = a.clone().overlay(&b).overlay(&c);
    assert_eq!(left, a.clone().overlay(&b.clone().overlay(&c)));
    let body = sent(CLAUDE_SONNET_4_6, left);
    assert_eq!(body["container"]["id"], "c-c");
    assert_eq!(body["top_k"], 5);
    assert_eq!(body["metadata"], json!({"user_id": "u-1"}));
    assert_eq!(sent(CLAUDE_SONNET_4_6, a.overlay(&b))["container"], "c-b");
}

#[test]
fn no_field_writes_a_reserved_leaf_or_leaks_to_other_dialects() {
    let options = opts()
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
    assert_eq!(value.as_object().map(|s| s.len()), Some(1));
    for ptr in [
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
        assert!(shared.pointer(ptr).is_none(), "{ptr} in {shared}");
    }
    assert_eq!(shared.as_object().map(|f| f.len()), Some(10));

    let entry = opts().set(TOP_K, 40).set(METADATA_USER_ID, "u-1");
    for (dialect, model) in [(&ZAI, "glm-4.6"), (&MINIMAX, "MiniMax-M2.7")] {
        let gw = AnthropicConfig::with_key(dialect, "sk-test").completion(model);
        let plain = sent_on(&gw, CompletionRequest::new("hi")).expect("encodes");
        let typed = sent_on(&gw, with(CompletionRequest::new("hi"), &entry)).expect("encodes");
        assert_eq!(plain, typed, "{}", dialect.name);
    }
}

#[test]
fn extras_read_fields_reject_mistyped_and_scope_to_provider_and_route() {
    let refusal = reply(
        json!([{"type": "fallback", "from": {"model": CLAUDE_OPUS_5_5}, "to": {"model": CLAUDE_OPUS_4_8}}, {"type": "text", "text": "ok"}]),
        json!({"input_tokens": 1, "output_tokens": 1, "speed": "fast"}),
        json!({"stop_details": {"type": "refusal", "category": "cyber", "explanation": "no"}}),
    );
    let r = folded(&wire(CLAUDE_OPUS_5_5), &refusal);
    assert_eq!(extra_of(&r, reply::SPEED).as_deref(), Some("fast"));
    assert_eq!(
        extra_of(&r, reply::STOP_DETAILS),
        Some(StopDetails {
            kind: "refusal".into(),
            category: Some("cyber".into()),
            explanation: Some("no".into())
        })
    );
    assert_eq!(
        extra_of(&r, reply::FALLBACK_MODEL).as_deref(),
        Some(CLAUDE_OPUS_4_8)
    );
    assert_eq!(
        extra_of(&r, reply::STOP_REASON).as_deref(),
        Some("end_turn")
    );

    let late = on(reply(
        json!([{"type": "text", "text": "ok"}, {"type": "fallback", "from": {"model": CLAUDE_OPUS_5_5}, "to": {"model": CLAUDE_OPUS_4_8}}]),
        json!({"input_tokens": 1, "output_tokens": 1}),
        json!({}),
    ));
    assert_eq!(extra_of(&late, reply::FALLBACK_MODEL), None);
    assert_eq!(extra_of(&late, reply::SPEED), None);

    // Provider and route scoping.
    let body = reply(
        json!([{"type": "text", "text": "ok"}]),
        json!({"input_tokens": 1, "output_tokens": 1}),
        json!({}),
    );
    let gw = AnthropicConfig::with_key(&MINIMAX, "sk-test").completion("MiniMax-M2.7");
    assert_eq!(extra_of(&folded(&gw, &body), reply::STOP_REASON), None);
    let other_route = CompletionResponse::new(
        Vec::new(),
        crate::completion::Usage::new(),
        crate::message::Origin::new("openai.chat", AnthropicExt::PROVIDER, CLAUDE_OPUS_5_5),
        body,
    );
    assert_eq!(extra_of(&other_route, reply::STOP_REASON), None);

    // Mistyped fields fail; null/non-object parents read None.
    assert!(
        on(json!({"content": [{"type": "fallback", "to": {"model": 17}}]}))
            .extra(reply::FALLBACK_MODEL)
            .is_err()
    );
    assert!(matches!(
        on(json!({"content": [{"type": "text", "text": "hi"}]})).extra(reply::FALLBACK_MODEL),
        Ok(None)
    ));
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

#[test]
fn refusals_persist_across_serde_snapshots_and_skip_other_dialects() {
    use crate::completion::CheckError;
    let answers = |w: &Messages, req: &CompletionRequest| -> (String, Value, Vec<String>) {
        let model =
            crate::driver::Model::new(w.clone(), crate::test_utils::RecordingHttpClient::new("{}"));
        let Err(CheckError::Unsupported(listed)) = model.check(req) else {
            panic!("expected refusals");
        };
        (
            refused(sent_on(w, req.clone())),
            sent_on(w, req.clone().on_unsupported(OnUnsupported::Ignore)).expect("ignored"),
            listed
                .iter()
                .map(|r| format!("{}: {}", r.option, r.reason))
                .collect(),
        )
    };
    for (model, options, field, reason) in [
        (
            CLAUDE_OPUS_4_8,
            opts().set(TOP_K, 40),
            "top_k",
            "this model does not take `top_k`",
        ),
        (
            CLAUDE_SONNET_5_5,
            opts().set(SPEED, Speed::Fast),
            "speed",
            "fast mode runs on Claude Fable 5.2, Opus 5.5, Opus 5 and Opus 4.8 only",
        ),
    ] {
        let req = with(CompletionRequest::new("hi"), &options);
        let (r, body, listed) = answers(&wire(model), &req);
        assert_eq!(r, format!("anthropic.*.{field}"));
        assert!(body.get(field).is_none());
        assert_eq!(listed, [format!("anthropic.*.{field}: {reason}")]);
        assert_eq!(answers(&wire(model), &roundtrip(&req)), (r, body, listed));
    }

    // Dated snapshots follow their base model before and after serde.
    let fast = with(
        CompletionRequest::new("hi"),
        &opts().set(SPEED, Speed::Fast),
    );
    for req in [fast.clone(), roundtrip(&fast)] {
        assert_eq!(
            sent_on(&wire("claude-opus-5-5-20260101"), req.clone()).expect("fast")["speed"],
            "fast"
        );
        assert_eq!(
            refused(sent_on(&wire("claude-sonnet-5-5-20260101"), req)),
            "anthropic.*.speed"
        );
    }

    // Other Messages dialects carry no Anthropic refusals.
    const CUSTOM: Dialect = compatible("custom", "https://custom.invalid", "CUSTOM_API_KEY", None);
    let fields = json!({"/top_k": 40, "/speed": "fast"});
    let for_provider = |p: &str| {
        CompletionRequest::new("hi")
            .provider_options(serde_json::from_value(json!({p: {"*": fields}})).expect("opts"))
    };
    let anthropic = crate::driver::Model::new(
        wire(CLAUDE_SONNET_5_5),
        crate::test_utils::RecordingHttpClient::new("{}"),
    );
    let Err(CheckError::Unsupported(listed)) = anthropic.check(&for_provider("anthropic")) else {
        panic!("refuses both");
    };
    let names: Vec<_> = listed.iter().map(|r| &*r.option).collect();
    assert_eq!(names, ["anthropic.*.top_k", "anthropic.*.speed"]);
    for dialect in [&MINIMAX, &CUSTOM] {
        let gw = AnthropicConfig::with_key(dialect, "sk-test").completion(CLAUDE_SONNET_5_5);
        let body = sent_on(&gw, for_provider(dialect.name)).expect("encodes");
        assert_eq!(body["top_k"], 40, "{}", dialect.name);
        assert_eq!(body["speed"], "fast", "{}", dialect.name);
    }
}
