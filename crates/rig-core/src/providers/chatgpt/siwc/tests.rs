use super::*;
use crate::completion::CompletionRequest;
use crate::message::{
    AssistantContent, AssistantMessage, Message, Origin, ToolCall, ToolFunction, ToolName,
    ToolResultContent, UserContent,
};
use crate::operation::Completion;
use crate::providers::openai::OpenAIConfig;
use crate::providers::openai::responses_api::wire::Responses;
use crate::wire::{Framing, Mode, Operation, Wire};
use serde_json::json;

const MODEL: &str = "gpt-6.1-sol";

fn wire() -> Responses {
    OpenAIConfig::with_key(&DIALECT, "test-token").responses(MODEL)
}

#[test]
fn unary_requests_stream_to_the_public_responses_endpoint() {
    let config = OpenAIConfig::with_key(&DIALECT, "test-token");
    let saved = serde_json::to_value(&config)
        .unwrap_or_else(|error| panic!("SIWC config should serialize: {error}"));
    let restored: OpenAIConfig = serde_json::from_value(saved)
        .unwrap_or_else(|error| panic!("SIWC config should deserialize: {error}"));
    assert_eq!(restored.dialect, DIALECT);
    let encoded = config
        .responses(MODEL)
        .encode(CompletionRequest::new("Hello"), Mode::Unary)
        .unwrap_or_else(|error| panic!("SIWC request should encode: {error}"));
    assert_eq!(encoded.request.uri(), "https://api.openai.com/v1/responses");
    assert_eq!(
        encoded
            .request
            .headers()
            .get("authorization")
            .and_then(|header| header.to_str().ok()),
        Some("Bearer test-token")
    );
    assert_eq!(encoded.framing, Framing::Sse);
    assert!(encoded.relaxed_content_type);
}

#[test]
fn constraints_override_raw_options() {
    let wire = wire();
    let request = CompletionRequest {
        additional_params: Some(json!({
            "store": true, "stream": false, "previous_response_id": "old",
            "temperature": 0.5, "max_output_tokens": 100, "metadata": {"key": "value"},
            "background": true, "prompt_cache_retention": "24h"
        })),
        ..CompletionRequest::new("Hello")
    };
    for mode in [Mode::Unary, Mode::Streaming] {
        let encoded = wire
            .encode(request.clone(), mode)
            .unwrap_or_else(|error| panic!("SIWC request should encode: {error}"));
        let body = crate::test_utils::json_body(&encoded.request);
        assert_eq!(body.get("store"), Some(&json!(false)));
        assert_eq!(body.get("stream"), Some(&json!(true)));
        assert_eq!(
            body.get("include"),
            Some(&json!(["reasoning.encrypted_content"]))
        );
        for field in [
            "previous_response_id",
            "temperature",
            "max_output_tokens",
            "metadata",
            "background",
            "prompt_cache_retention",
        ] {
            assert!(body.get(field).is_none(), "unexpected SIWC field: {field}");
        }
    }
}

#[test]
fn system_messages_become_instructions_and_tools_share_a_namespace() {
    let request = CompletionRequest {
        chat_history: vec![
            Message::system("Be brief").into(),
            Message::user("Hello").into(),
        ],
        additional_params: Some(json!({
            "tools": [{
                "type": "function",
                "name": "read",
                "parameters": {"type": "object", "properties": {}}
            }]
        })),
        ..CompletionRequest::new("Hello")
    };
    let encoded = wire()
        .encode(request, Mode::Streaming)
        .unwrap_or_else(|error| panic!("SIWC tool request should encode: {error}"));
    let body = crate::test_utils::json_body(&encoded.request);
    assert_eq!(body.get("instructions"), Some(&json!("Be brief")));
    assert_eq!(body.pointer("/tools/0/type"), Some(&json!("namespace")));
    assert_eq!(body.pointer("/tools/0/name"), Some(&json!("rig")));
    assert!(
        body.pointer("/tools/0/description")
            .and_then(Value::as_str)
            .is_some_and(|description| !description.is_empty())
    );
    assert_eq!(body.pointer("/tools/0/tools/0/name"), Some(&json!("read")));
}

#[test]
fn replayed_calls_to_declared_tools_name_the_namespace() {
    let call = |id: &str, tool: &str| {
        let name = ToolName::new(tool).unwrap_or_else(|error| panic!("a tool name: {error}"));
        let function = ToolFunction::new(name, json!({"path": "a"}));
        AssistantContent::ToolCall(ToolCall::from_wire(id, function))
    };
    let mut edited = call("edited", "read").with_native(json!({
        "type": "function_call", "id": "fc_1", "call_id": "edited", "namespace": "rig",
        "name": "read", "arguments": "{\"path\":\"a\"}", "status": "completed"
    }));
    if let AssistantContent::ToolCall(call) = &mut edited {
        call.function.arguments.insert("path".into(), json!("b"));
    }
    let wire = wire();
    let same_model = Origin::new("openai.responses", DIALECT.name, MODEL);
    let other_model = Origin::new("anthropic.messages", "anthropic", "claude");
    let mut history = vec![Message::user("Hello")];
    for (block, origin) in [
        (edited, same_model),
        (call("foreign", "read"), other_model.clone()),
        (call("undeclared", "write"), other_model),
    ] {
        let AssistantContent::ToolCall(call) = &block else {
            continue;
        };
        let result = UserContent::ToolResult(call.result(vec![ToolResultContent::text("ok")]));
        history.push(Message::Assistant(
            AssistantMessage::new(vec![block]).with_origin(origin),
        ));
        history.push(Message::User {
            content: vec![result],
        });
    }
    let request = CompletionRequest {
        additional_params: Some(json!({
            "tools": [{"type": "function", "name": "read", "parameters": {"type": "object"}}]
        })),
        ..CompletionRequest::from(history)
    };
    let request = Completion::prepare(request, &wire.describe())
        .unwrap_or_else(|error| panic!("SIWC replay should prepare: {error}"));
    let encoded = wire
        .encode(request, Mode::Streaming)
        .unwrap_or_else(|error| panic!("SIWC replay should encode: {error}"));
    let body = crate::test_utils::json_body(&encoded.request);
    let calls: Vec<_> = body
        .arr("input")
        .iter()
        .filter(|item| item.str("type") == Some("function_call"))
        .map(|item| json!([item.get("call_id"), item.get("namespace")]))
        .collect();
    assert_eq!(
        calls,
        [
            json!(["edited", "rig"]),
            json!(["foreign", "rig"]),
            json!(["undeclared", null])
        ]
    );
}

#[test]
fn structured_output_uses_the_native_schema() {
    let schema = schemars::json_schema!({
        "type": "object",
        "properties": {"greeting": {"type": "string"}},
        "required": ["greeting"],
        "additionalProperties": false
    });
    let request = CompletionRequest {
        output_schema: Some(
            crate::completion::OutputSchema::new(schema.clone()).with_sanitize(false),
        ),
        ..CompletionRequest::new("Say hello")
    };
    let encoded = wire()
        .encode(request, Mode::Unary)
        .unwrap_or_else(|error| panic!("SIWC structured output request should encode: {error}"));
    let body = crate::test_utils::json_body(&encoded.request);
    assert_eq!(
        body.pointer("/text/format/type"),
        Some(&json!("json_schema"))
    );
    assert_eq!(
        body.pointer("/text/format/schema"),
        Some(&schema.to_value())
    );
}

#[test]
fn catalogue_preserves_visible_model_order_and_names() {
    let models = catalogue(json!({"models": [
        {"slug": "second", "display_name": "Second", "visibility": "list"},
        {"slug": "hidden", "visibility": "hide"},
        {"slug": "first", "display_name": "First", "visibility": "list"}
    ]}));
    assert_eq!(
        models.data,
        vec![
            ModelInfo::new("second", "Second"),
            ModelInfo::new("first", "First")
        ]
    );
}
