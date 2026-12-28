use serde_json::json;

use super::*;
use crate::catalog::{ModelFacts, ModelSpec};
use crate::completion::{CompletionRequest, CompletionResponse, Message, ToolDefinition};
use crate::json_utils::remove_preserving_order;
use crate::message::{
    self, AssistantContent, AssistantMessage, CallId, DocumentContent, DocumentMediaType,
    DocumentSourceKind, Image, ImageMediaType, Origin, StopReason, ToolCall, ToolChoice,
    ToolFunction, ToolName, ToolResult, ToolResultContent, UserContent,
};
use crate::providers::gemini::{GeminiConfig, completion::GenerateContent};
use crate::test_utils::RecordingHttpClient;
use crate::wire::{Body, Mode, Operation, Wire, WireFrame};

pub(super) const FLASH_25: &str = "gemini-2.5-flash";
pub(super) const FLASH_3: &str = "gemini-3-flash-preview";

/// `crates/rig-cassette/fixtures/cassettes/gemini/interactions_api/basic_interaction_returns_id.yaml`
const UNARY_INTERACTION: &str = r#"{"created":"1970-01-01T00:00:00Z","id":"v1_REDACTED_1","model":"gemini-3-flash-preview","object":"interaction","service_tier":"standard","status":"completed","steps":[{"signature":"signature_REDACTED_1","type":"thought"},{"content":[{"text":"1. Hummingbirds are the only birds capable of flying **backwards**.\n2. Their hearts can beat up to **1,260 times per minute**.","type":"text"}],"type":"model_output"}],"updated":"1970-01-01T00:00:00Z","usage":{"input_tokens_by_modality":[{"modality":"text","tokens":14}],"raw_prompt_token":39,"total_cached_tokens":0,"total_input_tokens":14,"total_output_tokens":34,"total_thought_tokens":222,"total_tokens":270,"total_tool_use_tokens":0}}"#;

pub(super) fn config() -> GeminiConfig {
    GeminiConfig::new("test-key")
}

pub(super) fn wire(model: &str) -> Interactions {
    Interactions::new(config(), model)
}

pub(super) fn frame(value: Value) -> WireFrame {
    WireFrame::Text(value.to_string())
}

pub(super) fn start_val(index: usize, step: Value) -> Value {
    json!({"event_type": "step.start", "index": index, "step": step})
}

pub(super) fn delta_val(index: usize, delta: Value) -> Value {
    json!({"event_type": "step.delta", "index": index, "delta": delta})
}

pub(super) fn stop_val(index: usize) -> Value {
    json!({"event_type": "step.stop", "index": index})
}

pub(super) fn start(index: usize, step: Value) -> WireFrame {
    frame(start_val(index, step))
}

pub(super) fn delta(index: usize, delta: Value) -> WireFrame {
    frame(delta_val(index, delta))
}

pub(super) fn stop(index: usize) -> WireFrame {
    frame(stop_val(index))
}

pub(super) fn completed_with(interaction: Value) -> WireFrame {
    frame(json!({"event_type": "interaction.completed", "interaction": interaction}))
}

pub(super) fn tool(name: &str) -> ToolDefinition {
    ToolDefinition {
        name: ToolName::new(name).expect("a tool name"),
        description: format!("The {name} tool."),
        parameters: json!({"type": "object", "properties": {}}),
        annotations: Default::default(),
        strict: None,
        provenance: None,
    }
}

pub(super) fn tool_result_msg(
    call_id: &str,
    name: &str,
    content: Vec<ToolResultContent>,
) -> Message {
    Message::User {
        content: vec![UserContent::ToolResult(ToolResult {
            call: CallId::from_wire(call_id),
            name: ToolName::new(name).expect("tool name"),
            content,
            is_error: false,
        })],
    }
}

pub(super) fn json_of(
    target: &Interactions,
    request: CompletionRequest,
    stream: Option<bool>,
) -> Result<Value, EncodeError> {
    Ok(serde_json::to_value(create_request_body(
        target, &request, stream,
    )?)?)
}

pub(super) fn input_of(target: &Interactions, request: CompletionRequest) -> Vec<Value> {
    let request = crate::operation::Completion::prepare(request, &target.describe())
        .expect("the request is valid");
    match json_of(target, request, None).expect("the request builds") {
        Value::Object(mut body) => match remove_preserving_order(&mut body, "input") {
            Some(Value::Array(steps)) => steps,
            other => panic!("the body sends its steps as `input`: {other:?}"),
        },
        other => panic!("the body is an object: {other}"),
    }
}

fn body_of(request: CompletionRequest) -> Value {
    json_of(&wire(FLASH_25), request, None).expect("request should build")
}

fn function_result(body: &Value) -> &Value {
    body["input"]
        .as_array()
        .and_then(|steps| steps.iter().find(|step| step["type"] == "function_result"))
        .expect("a function result step")
}

#[test]
fn test_create_request_body_simple() {
    let request = CompletionRequest::from(vec![
        Message::system("Be precise."),
        Message::User {
            content: vec![UserContent::text("Hello")],
        },
    ])
    .temperature(0.7)
    .max_tokens(128)
    .tool_choice(ToolChoice::Required);

    let result = json_of(&wire(FLASH_25), request, Some(false)).expect("request should build");
    assert_eq!(result["model"], FLASH_25);
    assert!(result.get("agent").is_none());
    assert_eq!(result["stream"], false);
    assert_eq!(result["system_instruction"], "Be precise.");
    assert_eq!(
        result["generation_config"],
        json!({"temperature": 0.7, "max_output_tokens": 128, "tool_choice": "any"})
    );
    assert_eq!(
        result["input"],
        json!([{"type": "user_input", "content": [{"type": "text", "text": "Hello"}]}])
    );
}

#[test]
fn tool_result_serializes_the_executed_name_not_an_identifier() {
    let call = |id: &str, name: &str| {
        Message::Assistant(AssistantMessage::new(vec![AssistantContent::ToolCall(
            ToolCall::from_wire(
                id,
                ToolFunction::new(ToolName::new(name).expect("name"), json!({})),
            ),
        )]))
    };
    let request = CompletionRequest::from(vec![
        call("call_1", "sum"),
        tool_result_msg("call_1", "sum", vec![ToolResultContent::text("out")]),
        call("call_abc", "get_weather"),
        tool_result_msg(
            "call_abc",
            "get_weather",
            vec![ToolResultContent::text("out")],
        ),
        call("call_9", "get_time"),
        tool_result_msg("call_9", "get_time", vec![ToolResultContent::text("out")]),
    ]);
    let body = body_of(request);
    let results: Vec<&Value> = body["input"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|s| s["type"] == "function_result")
        .collect();
    let names: Vec<_> = results.iter().filter_map(|s| s["name"].as_str()).collect();
    let ids: Vec<_> = results
        .iter()
        .filter_map(|s| s["call_id"].as_str())
        .collect();
    assert_eq!(names, ["sum", "get_weather", "get_time"]);
    assert_eq!(ids, ["call_1", "call_abc", "call_9"]);
}

#[test]
fn test_tool_result_without_provider_id_sends_minted_call_id() {
    let call = CallId::from_wire("");
    let history = vec![Message::from(UserContent::ToolResult(ToolResult {
        is_error: false,
        call: call.clone(),
        name: ToolName::new("get_weather").expect("tool name"),
        content: vec![ToolResultContent::text("ok")],
    }))];
    let w = wire(FLASH_25);
    let spelled = WireIds::for_target(&history, &w, FLASH_25).spell(&call);
    let body = body_of(CompletionRequest::from(history));
    let result = function_result(&body);
    let sent = result["call_id"].as_str().expect("a call id is sent");
    assert!(!sent.is_empty());
    assert_eq!(sent, spelled);
    assert_eq!(result["name"], "get_weather");
}

#[test]
fn test_tool_result_preserves_text_and_json_types() {
    let body = body_of(CompletionRequest::new(tool_result_msg(
        "call-123",
        "get_weather",
        vec![
            ToolResultContent::text(r#"{"status":"literal"}"#),
            ToolResultContent::json(json!({ "status": "structured" })),
        ],
    )));
    assert_eq!(
        function_result(&body),
        &json!({
            "type": "function_result",
            "name": "get_weather",
            "result": [
                {"type": "text", "text": "{\"status\":\"literal\"}"},
                {"type": "text", "text": "{\"status\":\"structured\"}"}
            ],
            "call_id": "call-123"
        })
    );
}

#[test]
fn test_tool_result_images_and_text_serialize_as_ordered_tagged_content() {
    let serialized = body_of(CompletionRequest::new(tool_result_msg(
        "call-image",
        "render",
        vec![
            ToolResultContent::image_base64("first-image", Some(ImageMediaType::PNG), None),
            ToolResultContent::text("between-images"),
            ToolResultContent::Image(Image {
                data: DocumentSourceKind::Url("https://example.com/second.jpg".to_string()),
                media_type: Some(ImageMediaType::JPEG),
                ..Image::default()
            }),
        ],
    )));
    assert_eq!(
        serialized.pointer("/input/0"),
        Some(&json!({
            "type": "function_result",
            "name": "render",
            "result": [
                {"type": "image", "data": "first-image", "mime_type": "image/png"},
                {"type": "text", "text": "between-images"},
                {"type": "image", "uri": "https://example.com/second.jpg", "mime_type": "image/jpeg"}
            ],
            "call_id": "call-image"
        }))
    );
}

#[test]
fn a_rebuilt_thought_tags_its_summary() {
    let w = wire(FLASH_3);
    let ids = WireIds::for_target(&[] as &[Message], &w, &w.model);
    assert_eq!(
        assistant_step(&AssistantContent::reasoning("add them"), &w, &ids).expect("converts"),
        Some(json!({"type": "thought", "summary": [{"type": "text", "text": "add them"}]}))
    );
}

#[test]
fn another_model_gets_the_canonical_turn() {
    let thought = json!({"signature": "c2ln", "type": "thought"});
    let call = json!({"arguments": {"x": 7, "y": 11}, "id": "call_217140", "name": "add", "type": "function_call"});
    let tool_call = ToolCall::from_wire(
        "call_217140",
        ToolFunction::new(
            ToolName::new("add").expect("name"),
            json!({"x": 7, "y": 11}),
        ),
    );
    let mut turn = AssistantMessage::new(vec![
        AssistantContent::Reasoning(message::Reasoning::new("")).with_native(thought),
        AssistantContent::ToolCall(tool_call).with_native(call),
    ]);
    turn.origin = Some(Origin::new(API, PROVIDER_NAME, FLASH_3));
    turn.stop = Some(StopReason::ToolUse);

    let history = vec![
        Message::user("Add 7 and 11."),
        Message::Assistant(turn),
        tool_result_msg(
            "call_217140",
            "add",
            vec![ToolResultContent::json(json!({"sum": 18}))],
        ),
    ];
    let steps = input_of(
        &wire("gemini-3-pro-preview"),
        CompletionRequest::from(history).tools(vec![tool("add")]),
    );
    assert_eq!(
        steps.get(1),
        Some(
            &json!({"type": "function_call", "name": "add", "arguments": {"x": 7, "y": 11}, "id": "call_217140"})
        )
    );
    assert_eq!(steps.len(), 3);
}

#[test]
fn a_tool_round_trip_is_top_level_steps() {
    let call = ToolCall::from_wire(
        "fc_1",
        ToolFunction::new(
            ToolName::new("add").expect("name"),
            json!({"x": 17, "y": 25}),
        ),
    );
    let assistant = Message::Assistant(AssistantMessage::new(vec![
        AssistantContent::text("Adding."),
        AssistantContent::ToolCall(call),
    ]));
    let history = vec![
        Message::user("Add 17 and 25."),
        assistant,
        tool_result_msg(
            "fc_1",
            "add",
            vec![ToolResultContent::json(json!({"sum": 42}))],
        ),
    ];
    let steps = input_of(
        &wire(FLASH_3),
        CompletionRequest::from(history).tools(vec![tool("add")]),
    );
    let kinds: Vec<_> = steps.iter().filter_map(|s| s["type"].as_str()).collect();
    assert_eq!(
        kinds,
        [
            "user_input",
            "model_output",
            "function_call",
            "function_result"
        ]
    );
}

fn shape(response: &CompletionResponse) -> (Vec<&'static str>, Option<String>) {
    let kinds = response
        .choice
        .iter()
        .map(|item| match item {
            AssistantContent::Text(_) => "text",
            AssistantContent::Reasoning(_) => "reasoning",
            AssistantContent::ToolCall(_) => "tool_call",
            AssistantContent::Image(_) => "image",
            AssistantContent::Opaque(_) => "opaque",
        })
        .collect();
    let signature = response.choice.iter().find_map(|item| match item {
        AssistantContent::Reasoning(r) => r
            .native
            .as_ref()
            .and_then(|n| n.item["signature"].as_str())
            .map(str::to_owned),
        _ => None,
    });
    (kinds, signature)
}

#[test]
fn one_interaction_is_polled_unary_and_resumed_streamed() {
    let probe = || CompletionRequest::new("probe");
    let poll = InteractionResume::new(config(), "v1_REDACTED_1")
        .encode(probe(), Mode::Unary)
        .expect("poll");
    assert_eq!(poll.request.method(), http::Method::GET);
    assert_eq!(
        poll.request.uri().path(),
        "/v1beta/interactions/v1_REDACTED_1"
    );
    assert_eq!(poll.request.uri().query(), None);
    assert_eq!(poll.framing, crate::http_client::framing::Framing::Whole);
    assert_eq!(
        poll.request
            .headers()
            .get("x-goog-api-key")
            .and_then(|v| v.to_str().ok()),
        Some("test-key")
    );

    let resumed = InteractionResume::new(config(), "v1_REDACTED_1")
        .after_event("42")
        .encode(probe(), Mode::Streaming)
        .expect("resume");
    assert_eq!(resumed.request.method(), http::Method::GET);
    assert_eq!(
        resumed.request.uri().path(),
        "/v1beta/interactions/v1_REDACTED_1"
    );
    assert_eq!(
        resumed.request.uri().query(),
        Some("stream=true&last_event_id=42&alt=sse")
    );
    assert_eq!(resumed.framing, crate::http_client::framing::Framing::Sse);

    let from_start = InteractionResume::new(config(), "v1_REDACTED_1")
        .encode(probe(), Mode::Streaming)
        .expect("resume");
    assert_eq!(
        from_start.request.uri().query(),
        Some("stream=true&alt=sse")
    );
}

#[tokio::test]
async fn a_polled_interaction_folds_its_steps_and_keeps_the_document() {
    let response = crate::driver::Model::new(
        InteractionResume::new(config(), "v1_REDACTED_1"),
        RecordingHttpClient::new(UNARY_INTERACTION),
    )
    .call(CompletionRequest::new("probe"))
    .await
    .expect("the recorded interaction resource decodes");

    assert_eq!(
        shape(&response),
        (
            vec!["reasoning", "text"],
            Some("signature_REDACTED_1".to_owned())
        )
    );
    assert_eq!(response.response_id(), Some("v1_REDACTED_1"));
    assert_eq!(response.raw["id"], "v1_REDACTED_1");
    assert_eq!(response.raw["status"], "completed");
}

#[tokio::test]
async fn an_interaction_reports_its_usage() {
    let usage = crate::driver::tests::reply_usage(
        wire(FLASH_3),
        RecordingHttpClient::new(UNARY_INTERACTION),
        Mode::Unary,
    )
    .await;
    assert!(usage.input_tokens.is_some(), "{usage:?}");
}

fn inline_data(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::Object(fields) => {
            for (k, v) in fields {
                if let ("data", Value::String(s)) = (k.as_str(), v) {
                    out.push(s.clone());
                } else {
                    inline_data(v, out);
                }
            }
        }
        Value::Array(items) => items.iter().for_each(|item| inline_data(item, out)),
        _ => {}
    }
}

fn sent_data<W>(target: &W, request: CompletionRequest) -> anyhow::Result<Vec<String>>
where
    W: Wire<Op = crate::operation::Completion, Payload = crate::wire::Encoded>,
{
    let request = crate::operation::Completion::prepare(request, &target.describe())?;
    let encoded = target.encode(request, Mode::Unary)?;
    let Body::Bytes(bytes) = encoded.request.body() else {
        anyhow::bail!("the request body is not JSON");
    };
    let mut data = Vec::new();
    inline_data(&serde_json::from_slice(bytes)?, &mut data);
    Ok(data)
}

#[test]
fn a_string_source_is_the_same_inline_data_on_both_gemini_wires() -> anyhow::Result<()> {
    let png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
    let pdf = "JVBERi0xLjQKJcfsj6IKMSAwIG9iago8PD4+CmVuZG9iagp0cmFpbGVyCjw8Pj4KJSVFT0YK";
    let image: DocumentSourceKind =
        serde_json::from_value(json!({"type": "string", "value": png}))?;
    let request = || {
        CompletionRequest::new(Message::User {
            content: vec![
                UserContent::text("Describe both."),
                UserContent::Image(Image {
                    data: image.clone(),
                    media_type: Some(ImageMediaType::PNG),
                    ..Image::default()
                }),
                UserContent::Document(DocumentContent {
                    data: DocumentSourceKind::base64(pdf).into(),
                    media_type: Some(DocumentMediaType::PDF),
                    additional_params: None,
                }),
            ],
        })
    };
    let generate = sent_data(&GenerateContent::new(config(), FLASH_25), request())?;
    let interactions = sent_data(&wire(FLASH_25), request())?;
    anyhow::ensure!(
        generate == [png.to_owned(), pdf.to_owned()],
        "GenerateContent: {generate:?}"
    );
    anyhow::ensure!(
        interactions == generate,
        "Interactions {interactions:?} != {generate:?}"
    );
    Ok(())
}

#[test]
fn wires_keep_and_answer_from_the_facts_they_are_given() {
    let vendor = crate::providers::registry::ProviderId::catalog("gcp.gemini").expect("a vendor");
    let spec = ModelSpec::new(vendor, FLASH_25).with_max_output_tokens(1_234);

    let w = wire(FLASH_25).with_facts(ModelFacts::new(spec.clone()));
    assert_eq!(
        w.facts()
            .and_then(ModelFacts::spec)
            .and_then(|s| s.max_output_tokens),
        Some(1_234)
    );
    assert_eq!(
        w.describe().spec().and_then(|s| s.max_output_tokens),
        Some(1_234)
    );

    let resume =
        InteractionResume::new(config(), "v1_REDACTED_1").with_facts(ModelFacts::new(spec));
    let facts = resume.facts().expect("a resume has facts");
    assert_eq!(
        facts
            .for_model("gcp.gemini", FLASH_25)
            .and_then(|s| s.max_output_tokens),
        Some(1_234)
    );
}

#[test]
fn resume_refuses_an_id_that_retargets_the_path() {
    for id in ["../cachedContents/abc", "abc?alt=json", "a/b", "abc#frag"] {
        let encoded = InteractionResume::new(config(), id)
            .encode(CompletionRequest::new("probe"), Mode::Unary);
        assert!(
            encoded.is_err(),
            "id `{id}` encoded to {:?}",
            encoded.as_ref().map(|e| e.request.uri().to_string())
        );
    }
}

/// The schema a caller asks for is sent, on both modes and beside tools, and
/// a format set in the raw parameters is left alone.
#[test]
fn an_output_schema_is_sent_as_the_response_format() {
    #[derive(schemars::JsonSchema)]
    #[allow(dead_code)]
    struct City {
        name: String,
        /// Every district, with its people.
        districts: Vec<District>,
    }
    #[derive(schemars::JsonSchema)]
    #[allow(dead_code)]
    struct District {
        name: String,
        people: Option<u32>,
    }
    let schema = schemars::schema_for!(City);
    let sent = |request: CompletionRequest, mode| {
        let encoded = wire(FLASH_3).encode(request, mode).expect("encodes");
        crate::test_utils::json_body(&encoded.request)
    };
    let request = || CompletionRequest::new("Describe Paris.").output_schema(schema.clone());
    let format = json!({
        "type": "text",
        "mime_type": "application/json",
        "schema": schema.clone().to_value(),
    });
    for mode in [Mode::Unary, Mode::Streaming] {
        assert_eq!(sent(request(), mode)["response_format"], format);
        let mut with_tool = request();
        with_tool.tools.push(tool("lookup").into());
        assert_eq!(sent(with_tool, mode)["response_format"], format);
        let plain = sent(CompletionRequest::new("hi"), mode);
        assert!(plain.get("response_format").is_none(), "{plain}");
    }
    let raw =
        json!({"response_format": {"type": "object"}, "response_mime_type": "application/json"});
    let own = sent(request().additional_params(raw.clone()), Mode::Unary);
    assert_eq!(own["response_format"], raw["response_format"]);
}
