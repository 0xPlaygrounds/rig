use std::collections::HashMap;

use serde_json::json;

use super::*;
use crate::completion::{
    CachePoint, CacheRetention, CompletionRequest, Document, FinishReason, GenerationOptions,
    OnUnsupported, OutputSchema, ProviderToolDefinition, ReplayTarget, Strictness, ToolDefinition,
};
use crate::error::{EncodeError, ProviderError};
use crate::message::{
    self, CallId, DocumentContent, DocumentData, DocumentMediaType, Image, Message, ToolCall,
    ToolChoice, ToolFunction, ToolName, ToolResult,
};
use crate::providers::openai::tests::support::{output_message, responses_wire, sample_response};
use crate::wire::{Body, Mode, Operation, Wire, WireFrame};

fn fold_body(response: Value) -> Result<completion::CompletionResponse, ProviderError> {
    let body = serde_json::to_string(&response)?;
    crate::test_utils::decode_reply(
        &responses_wire("gpt-5-mini"),
        &CompletionRequest::new("hello"),
        Mode::Unary,
        [WireFrame::Text(body)],
        Value::Null,
    )
}

fn json_of(wire: &wire::Responses, request: CompletionRequest) -> Result<Value, EncodeError> {
    Ok(serde_json::to_value(wire.responses_request(
        &request,
        Delivery::Http(Mode::Unary),
    )?)?)
}

fn wire_request(wire: &wire::Responses, request: CompletionRequest) -> Value {
    json_of(wire, request).expect("request should convert")
}

fn convert(model: &str, request: CompletionRequest) -> Result<Value, EncodeError> {
    json_of(&responses_wire(model), request)
}

fn prepared(model: &str, request: CompletionRequest) -> Value {
    let wire = responses_wire(model);
    let request = crate::operation::Completion::prepare(request, &wire.describe())
        .expect("the request prepares");
    wire_request(&wire, request)
}

fn input_items(message: Message) -> Result<Vec<Value>, EncodeError> {
    let wire = responses_wire("gpt-5");
    let mut custom = Custom {
        tools: Default::default(),
        calls: Default::default(),
    };
    super::input(
        &[message.into()],
        &wire,
        "gpt-5",
        &mut custom,
        false,
        (SystemInstructionsPlacement::Instructions, "system"),
        &[],
    )
}

fn tool_name(name: &str) -> ToolName {
    ToolName::new(name).expect("tool name")
}

fn weather_tool() -> ToolDefinition {
    ToolDefinition::new(
        tool_name("get_weather"),
        "Get the weather",
        json!({
            "type": "object",
            "properties": {
                "location": {"type": "string"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
            },
            "required": ["location"]
        }),
    )
}

fn lookup_tool() -> ToolDefinition {
    ToolDefinition::new(
        tool_name("lookup"),
        "Look something up",
        json!({"type": "object"}),
    )
}

fn weather_tool_request() -> CompletionRequest {
    CompletionRequest::new("what's the weather?").tools(vec![weather_tool()])
}

fn test_document(id: &str, text: &str) -> Document {
    Document {
        id: id.to_string(),
        text: text.to_string(),
        additional_props: HashMap::new(),
    }
}

fn doc_message(data: DocumentData, media_type: Option<DocumentMediaType>) -> Message {
    Message::User {
        content: vec![UserContent::Document(DocumentContent {
            data,
            media_type,
            additional_params: None,
        })],
    }
}

fn sole_input_file(value: &Value) -> Value {
    fn find(value: &Value, out: &mut Vec<Value>) {
        match value {
            Value::Object(map) => {
                if map.get("type").and_then(Value::as_str) == Some("input_file") {
                    out.push(value.clone());
                }
                map.values().for_each(|v| find(v, out));
            }
            Value::Array(items) => items.iter().for_each(|v| find(v, out)),
            _ => {}
        }
    }
    let mut found = Vec::new();
    find(value, &mut found);
    assert_eq!(found.len(), 1, "expected one input_file in {value:#}");
    found.pop().expect("checked length")
}

fn carries_text(value: &Value, text: &str) -> bool {
    match value {
        Value::Object(fields) => {
            fields.get("text").and_then(Value::as_str) == Some(text)
                || fields.values().any(|field| carries_text(field, text))
        }
        Value::Array(items) => items.iter().any(|item| carries_text(item, text)),
        _ => false,
    }
}

fn breakpoints(body: &Value) -> Vec<usize> {
    body["input"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
        .filter(|(_, item)| {
            ["content", "output"].iter().any(|field| {
                item.get(*field)
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .any(|part| part.get("prompt_cache_breakpoint").is_some())
            })
        })
        .map(|(at, _)| at)
        .collect()
}

fn cached_conversation() -> CompletionRequest {
    let call = ToolCall::new(
        CallId::from_wire("call_1"),
        ToolFunction::new(tool_name("lookup"), json!({})),
    );
    let mut request = CompletionRequest::new("And now?")
        .preamble("Be brief.")
        .tool(lookup_tool())
        .messages([
            Message::user("Look it up."),
            Message::Assistant(message::AssistantMessage::new(vec![
                AssistantContent::ToolCall(call.clone()),
            ])),
            Message::from(UserContent::ToolResult(call.result(vec![
                ToolResultContent::text("found"),
                ToolResultContent::text("twice"),
            ]))),
            Message::assistant("It is found."),
        ]);
    request.cache_points = vec![
        CachePoint::Tools,
        CachePoint::System,
        CachePoint::Messages(1),
        CachePoint::Messages(2),
        CachePoint::Messages(3),
        CachePoint::Messages(4),
    ];
    request
}

#[test]
fn tool_result_file_id_image_uses_the_native_wire_field() {
    let input = Message::User {
        content: vec![UserContent::ToolResult(ToolResult {
            is_error: false,
            call: CallId::from_wire("call-id"),
            name: tool_name("tool"),
            content: vec![ToolResultContent::Image(Image {
                data: DocumentSourceKind::FileId("file-image-123".to_string()),
                ..Default::default()
            })],
        })],
    };
    let items = input_items(input).expect("input item conversion");
    assert_eq!(
        items[0],
        json!({
            "type": "function_call_output",
            "call_id": "call-id",
            "output": [{"type": "input_image", "file_id": "file-image-123", "detail": "auto"}],
            "status": "completed"
        })
    );
}

#[test]
fn responses_http_serializes_input_and_output_cap_last() -> anyhow::Result<()> {
    use anyhow::Context;

    for mode in [Mode::Unary, Mode::Streaming] {
        for cap in [None, Some(73)] {
            let mut request = CompletionRequest::new("turn")
                .options(GenerationOptions::default().on_unsupported(OnUnsupported::Ignore));
            let mut raw = Map::from_iter([
                ("zzz_order_sentinel".to_owned(), json!("stable")),
                ("stream".to_owned(), json!(false)),
            ]);
            if let Some(cap) = cap {
                request.max_tokens = Some(50);
                raw.insert("max_output_tokens".to_owned(), json!(cap));
            }
            request.additional_params = Some(Value::Object(raw));
            let encoded = responses_wire("gpt-4o").encode(request, mode)?;
            let Body::Bytes(bytes) = encoded.request.into_body() else {
                anyhow::bail!("Responses must send JSON bytes");
            };
            let text = std::str::from_utf8(&bytes)?;
            let (stable, tail) = text.split_once("\"input\":").context("input field")?;
            anyhow::ensure!(
                stable.contains("\"zzz_order_sentinel\":\"stable\"")
                    && stable.contains("\"model\":\"gpt-4o\""),
                "{text}"
            );
            let parsed: Value = serde_json::from_slice(&bytes)?;
            let input = serde_json::to_string(parsed.get("input").context("input value")?)?;
            let expected = match cap {
                Some(cap) => format!("{input},\"max_output_tokens\":{cap}}}"),
                None => format!("{input}}}"),
            };
            anyhow::ensure!(tail == expected, "unexpected tail: {text}");
            anyhow::ensure!(
                stable.contains("\"stream\":true") == (mode == Mode::Streaming),
                "unexpected stream mode: {text}"
            );
        }
    }
    Ok(())
}

#[test]
fn responses_tool_choice_variants_and_errors() {
    for (choice, expected) in [
        (ToolChoice::Auto, json!("auto")),
        (ToolChoice::None, json!("none")),
        (ToolChoice::Required, json!("required")),
        (
            ToolChoice::Specific {
                function_names: vec![tool_name("get_weather")],
            },
            json!({"type": "function", "name": "get_weather"}),
        ),
        (
            ToolChoice::Specific {
                function_names: vec![tool_name("add"), tool_name("subtract")],
            },
            json!({
                "type": "allowed_tools",
                "mode": "required",
                "tools": [
                    {"type": "function", "name": "add"},
                    {"type": "function", "name": "subtract"}
                ]
            }),
        ),
    ] {
        assert_eq!(
            Route::Responses.tool_choice(&choice).expect("converts"),
            expected
        );
    }

    let empty = Route::Responses.tool_choice(&ToolChoice::Specific {
        function_names: vec![],
    });
    assert!(matches!(
        empty.map_err(ProviderError::from),
        Err(ProviderError::Request(err)) if err.to_string().contains("at least one function name")
    ));

    let mut request = weather_tool_request();
    request.tool_choice = Some(ToolChoice::Specific {
        function_names: vec![tool_name("get_weather")],
    });
    let body = convert("gpt-test", request).expect("convert");
    assert_eq!(
        body["tool_choice"],
        json!({"type": "function", "name": "get_weather"})
    );
}

#[test]
fn system_instruction_placement_and_document_ordering() {
    let sys_only = convert(
        "gpt-4o-mini",
        CompletionRequest::new(Message::system("System only")),
    )
    .expect("converts");
    assert!(sys_only.get("instructions").is_none());
    assert_eq!(sys_only["input"].as_array().map(Vec::len), Some(1));
    assert_eq!(sys_only["input"][0]["role"], "system");
    assert!(sys_only["input"][0].to_string().contains("System only"));

    let fallback = wire_request(
        &responses_wire("gpt-4o-mini").with_system_instructions_as_messages(),
        CompletionRequest::from(vec![
            Message::system("You are concise."),
            Message::user("Hello"),
        ]),
    );
    assert!(fallback.get("instructions").is_none());
    let roles: Vec<_> = fallback["input"]
        .as_array()
        .expect("array")
        .iter()
        .map(|m| m["role"].as_str())
        .collect();
    assert_eq!(roles, [Some("system"), Some("user")]);
    assert!(
        fallback["input"][0]
            .to_string()
            .contains("You are concise.")
    );

    let all_inst = responses_wire("gpt-4o-mini")
        .with_system_instructions_placement(SystemInstructionsPlacement::AllInstructions);
    for system in ["System only", "   "] {
        let err = json_of(&all_inst, CompletionRequest::new(Message::system(system)))
            .expect_err("must fail when lifting leaves input empty");
        assert!(err.to_string().contains("non-system item"), "{err}");
    }

    let leading = prepared(
        "gpt-4o-mini",
        CompletionRequest::new("Prompt")
            .message(Message::system("System prompt"))
            .message(Message::user("Earlier user turn"))
            .message(Message::assistant("Earlier assistant turn"))
            .document(test_document("doc1", "Document text.")),
    );
    assert_eq!(leading["instructions"], "System prompt");
    let items = leading["input"].as_array().expect("array");
    assert_eq!(items.len(), 4);
    for (idx, (role, needle)) in [
        ("user", "<file id: doc1>"),
        ("user", "Earlier user turn"),
        ("assistant", "Earlier assistant turn"),
        ("user", "Prompt"),
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(items[idx]["role"], role);
        assert!(items[idx].to_string().contains(needle), "{items:?}");
    }

    let mid = prepared(
        "gpt-4o-mini",
        CompletionRequest::from(vec![
            Message::system("System prompt"),
            Message::assistant("Earlier assistant turn"),
            Message::system("Mid-conversation instruction"),
            Message::user("Prompt"),
        ])
        .documents(vec![test_document("doc1", "Document text.")]),
    );
    assert_eq!(mid["instructions"], "System prompt");
    let items = mid["input"].as_array().expect("array");
    assert_eq!(items.len(), 4);
    assert_eq!(
        items
            .iter()
            .filter(|m| m.to_string().contains("<file id: doc1>"))
            .count(),
        1
    );
    assert_eq!(
        (
            items[0]["role"].as_str(),
            items[1]["role"].as_str(),
            items[2]["role"].as_str(),
            items[3]["role"].as_str()
        ),
        (
            Some("user"),
            Some("assistant"),
            Some("system"),
            Some("user")
        )
    );
    assert!(
        items[2]
            .to_string()
            .contains("Mid-conversation instruction")
    );
}

#[test]
fn tool_strictness_states_sanitization_and_hosted_tools() {
    let strict_fn = ResponsesToolDefinition::function(
        "get_weather",
        "Get the weather",
        weather_tool().parameters,
    )
    .with_strict();
    assert_eq!(strict_fn.strict, Some(true));
    assert_eq!(strict_fn.parameters["additionalProperties"], json!(false));
    assert_eq!(
        strict_fn.parameters["required"],
        json!(["location", "unit"])
    );

    let default_body = convert("gpt-4o-mini", weather_tool_request()).expect("convert");
    let t0 = &default_body["tools"][0];
    assert_eq!(t0["strict"], json!(false));
    assert_eq!(t0["parameters"]["required"], json!(["location"]));
    assert!(t0["parameters"].get("additionalProperties").is_none());

    let strict_wire =
        responses_wire("gpt-4o-mini")
            .with_strict_tools()
            .with_tool(ToolDefinition::new(
                tool_name("lookup"),
                "Look something up",
                json!({"type": "object", "properties": {"q": {"type": "string"}}}),
            ));
    let mut req = weather_tool_request();
    req.additional_params = Some(json!({
        "tools": [{
            "type": "function",
            "name": "extra",
            "description": "An additional_params tool",
            "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}
        }]
    }));
    let strict_body = wire_request(&strict_wire, req);
    let tools = strict_body["tools"].as_array().expect("tools");
    assert_eq!(tools.len(), 3);
    for tool in tools {
        assert_eq!(tool["strict"], json!(true), "{tool}");
        assert_eq!(tool["parameters"]["additionalProperties"], json!(false));
    }

    let raw_params = json!({
        "type": "object",
        "properties": {"location": {"type": "string"}, "unit": {"type": "string"}},
        "required": ["location"]
    });
    let base =
        |name: &str| ToolDefinition::new(tool_name(name), "Weather lookup", raw_params.clone());
    let mut three = CompletionRequest::new("hi");
    three.tools = vec![
        base("default_tool").into(),
        base("off_tool").with_strict(Strictness::Off).into(),
        base("on_tool").with_strict(Strictness::On).into(),
    ];
    three.additional_params = Some(json!({
        "tools": [serde_json::to_value(ProviderToolDefinition::new("web_search")).expect("hosted")]
    }));
    let body = wire_request(
        &responses_wire("gpt-5.4").with_tool_strictness(Strictness::ProviderDefault),
        three,
    );
    let tools = body["tools"].as_array().expect("tools");
    assert_eq!(tools.len(), 4);
    assert_eq!(
        (
            tools[0].get("name"),
            tools[0].get("strict"),
            tools[0].pointer("/parameters/required")
        ),
        (
            Some(&json!("default_tool")),
            None,
            Some(&json!(["location"]))
        )
    );
    assert_eq!(
        (
            tools[1].get("name"),
            tools[1].get("strict"),
            tools[1].pointer("/parameters/required")
        ),
        (
            Some(&json!("off_tool")),
            Some(&json!(false)),
            Some(&json!(["location"]))
        )
    );
    assert_eq!(
        (
            tools[2].get("name"),
            tools[2].get("strict"),
            tools[2].pointer("/parameters/additionalProperties"),
            tools[2].pointer("/parameters/required")
        ),
        (
            Some(&json!("on_tool")),
            Some(&json!(true)),
            Some(&json!(false)),
            Some(&json!(["location", "unit"]))
        )
    );
    assert_eq!(
        (tools[3].get("type"), tools[3].get("strict")),
        (Some(&json!("web_search")), None)
    );

    let mut off_req = CompletionRequest::new("hi");
    off_req.tools = vec![
        base("inherits_off").into(),
        base("overrides_default")
            .with_strict(Strictness::ProviderDefault)
            .into(),
    ];
    let body2 = wire_request(
        &responses_wire("gpt-5.4").with_tool_strictness(Strictness::Off),
        off_req,
    );
    let tools2 = body2["tools"].as_array().expect("tools2");
    assert_eq!(
        (tools2[0].get("strict"), tools2[1].get("strict")),
        (Some(&json!(false)), None)
    );

    for tool in [
        ResponsesToolDefinition::hosted("web_search").with_config("strict", json!(true)),
        ResponsesToolDefinition::hosted("custom").with_config("strict", json!(false)),
    ] {
        let json = serde_json::to_value(&tool).expect("serialize");
        assert!(json.get("strict").is_none(), "{json}");
    }
}

#[test]
fn unary_fold_handles_incomplete_reason_and_unknown_output_items() {
    let mut incomplete = sample_response("incomplete");
    incomplete["incomplete_details"] = json!({"reason": "max_output_tokens"});
    incomplete["output"] = json!([{
        "type": "message",
        "id": "msg_456",
        "status": "incomplete",
        "role": "assistant",
        "content": [{"type": "output_text", "annotations": [], "text": "half an ans"}]
    }]);
    let folded = fold_body(incomplete).expect("converts");
    assert_eq!(folded.finish_reason(), Some(FinishReason::Length));

    let mut unknown = sample_response("completed");
    unknown["output"] = json!([
        {"type": "web_search_call", "id": "ws_001", "status": "completed"},
        output_message("msg_1", "hi")
    ]);
    unknown["usage"] = json!({
        "input_tokens": 100,
        "input_tokens_details": {"cached_tokens": 25},
        "output_tokens": 50,
        "output_tokens_details": {"reasoning_tokens": 15},
        "total_tokens": 150
    });
    let completion = fold_body(unknown).expect("decodes");
    assert!(matches!(
        completion.choice.first(),
        Some(AssistantContent::Opaque(_))
    ));
    assert_eq!(
        (
            completion.usage.total_tokens,
            completion.usage.cached_input_tokens,
            completion.usage.reasoning_tokens
        ),
        (Some(150), Some(25), Some(15))
    );
}

#[test]
fn document_input_variants_and_unprepared_part_refusals() {
    const PDF_URL: &str = "https://example.com/resume.pdf";
    let file_id = input_items(doc_message(
        DocumentSourceKind::FileId("file_abc".to_string()).into(),
        None,
    ))
    .expect("converts");
    let item = &file_id[0];
    assert_eq!(
        (
            &item["type"],
            &item["role"],
            &item["content"][0]["type"],
            &item["content"][0]["file_id"],
            item["content"][0].get("file_data"),
            item["content"][0].get("file_url")
        ),
        (
            &json!("message"),
            &json!("user"),
            &json!("input_file"),
            &json!("file_abc"),
            None,
            None
        )
    );

    let url_items = input_items(Message::User {
        content: vec![UserContent::document_url(
            PDF_URL,
            Some(DocumentMediaType::PDF),
        )],
    })
    .expect("URL PDF converts");
    let url_file = sole_input_file(&Value::Array(url_items));
    assert_eq!(
        (
            url_file.get("file_url").and_then(Value::as_str),
            url_file.get("filename"),
            url_file.get("file_data")
        ),
        (Some(PDF_URL), None, None)
    );

    let b64_items = input_items(doc_message(
        DocumentSourceKind::base64("dGVzdA==").into(),
        Some(DocumentMediaType::PDF),
    ))
    .expect("base64 PDF converts");
    let b64_file = sole_input_file(&Value::Array(b64_items));
    assert_eq!(
        (
            b64_file.get("file_data").and_then(Value::as_str),
            b64_file.get("filename").and_then(Value::as_str),
            b64_file.get("file_url")
        ),
        (
            Some("data:application/pdf;base64,dGVzdA=="),
            Some("document.pdf"),
            None
        )
    );

    let pdf = "JVBERi0xLjQKJcfsj6IKMSAwIG9iago8PD4+CmVuZG9iagp0cmFpbGVyCjw8Pj4KJSVFT0YK";
    let sent_doc = |data: DocumentData| {
        prepared(
            "gpt-5",
            CompletionRequest::new(Message::User {
                content: vec![
                    UserContent::text("Summarize the file."),
                    UserContent::Document(DocumentContent {
                        data,
                        media_type: Some(DocumentMediaType::PDF),
                        additional_params: None,
                    }),
                ],
            }),
        )
    };
    assert!(!carries_text(
        &sent_doc(DocumentSourceKind::base64(pdf).into()),
        pdf
    ));
    let legacy: DocumentData =
        serde_json::from_value(json!({"type": "string", "value": pdf})).expect("legacy doc");
    assert!(carries_text(&sent_doc(legacy), pdf));

    for (content, needle) in [
        (
            UserContent::Document(DocumentContent {
                data: DocumentSourceKind::base64("aGVsbG8=").into(),
                media_type: Some(DocumentMediaType::TXT),
                additional_params: None,
            }),
            "cannot carry this document",
        ),
        (
            UserContent::Image(Image {
                data: DocumentSourceKind::Unknown,
                ..Default::default()
            }),
            "cannot carry this image",
        ),
    ] {
        let err = convert(
            "gpt-5",
            CompletionRequest::new(Message::User {
                content: vec![content],
            }),
        )
        .expect_err("must refuse");
        assert!(err.to_string().contains(needle), "{err}");
    }
}

#[tokio::test]
async fn completion_captures_the_provider_body_as_raw() {
    use crate::test_utils::RecordingHttpClient;
    const REQUEST_ID: &str = "req_unit_responses_0001";
    let mut body = sample_response("completed");
    body["id"] = json!("resp_raw_1");
    body["created_at"] = json!(1700000000);
    body["model"] = json!("gpt-4o-mini-2024-07-18");
    body["service_tier"] = json!("default");
    body["usage"] = json!({
        "input_tokens": 4,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": 3,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 7
    });
    body["output"] = json!([output_message("msg_raw_1", "hello")]);
    let raw_str = serde_json::to_string(&body).expect("body JSON");

    let mut headers = http::HeaderMap::new();
    headers.insert("x-request-id", http::HeaderValue::from_static(REQUEST_ID));
    let model = crate::driver::Model::new(
        responses_wire("gpt-4o-mini"),
        RecordingHttpClient::with_error_headers(http::StatusCode::OK, raw_str, headers),
    );
    let response = model
        .call(CompletionRequest::new("hello"))
        .await
        .expect("completion");

    assert_eq!(response.raw, body);
    assert_eq!(response.raw["service_tier"], "default");
    assert!(response.raw.get("provider_request_id").is_none());

    let mut refolded = fold_body(response.raw.clone()).expect("re-fold");
    refolded.provider_request_id = Some(REQUEST_ID.to_string());
    assert_eq!(response.identity(), refolded.identity());
    assert_eq!(response.finish_reason(), refolded.finish_reason());
    assert_eq!(response.model(), refolded.model());
    assert_eq!(response.usage.cost(None), refolded.usage.cost(None));
    assert!(response.usage.cost.is_some());
    assert_eq!(response.choice, refolded.choice);
    assert_eq!(response.provider_request_id.as_deref(), Some(REQUEST_ID));
}

#[test]
fn foreign_call_ids_and_stored_continuation_and_accepts() {
    let wire = responses_wire("gpt-5.4");
    let long = format!("call_{}", "a".repeat(80));
    for (id, expected) in [
        ("call_1", "call_1".to_owned()),
        ("toolu_01|fc_abc", "toolu_01_fc_abc".to_owned()),
        ("call.with spaces..", "call_with_spaces".to_owned()),
        (long.as_str(), long[..64].to_owned()),
    ] {
        assert_eq!(
            wire.normalize_tool_call_id(id, wire.model(), None),
            expected,
            "{id}"
        );
    }

    let result = Message::tool_result(CallId::from_wire("call_1"), tool_name("lookup"), "sunny");
    let mut request = CompletionRequest::from(vec![result]).tools(vec![lookup_tool()]);
    request.additional_params = Some(json!({"previous_response_id": "resp_1", "store": true}));
    let body = prepared("gpt-5.4", request.clone());
    assert_eq!(
        (
            &body["input"][0]["type"],
            &body["input"][0]["call_id"],
            &body["previous_response_id"]
        ),
        (
            &json!("function_call_output"),
            &json!("call_1"),
            &json!("resp_1")
        )
    );

    request.additional_params = None;
    let err = crate::operation::Completion::prepare(request, &wire.describe())
        .and_then(|p| json_of(&wire, p).map_err(Into::into));
    assert!(err.is_err(), "{err:?}");

    let blank_err = convert("gpt-5.4", CompletionRequest::new(" ")).expect_err("blank refused");
    assert!(blank_err.to_string().contains("at least one item"));

    let o1 = responses_wire("o1-mini");
    for model in ["o1-mini", "o1-preview", "openai/o1-mini"] {
        assert!(!o1.accepts(model).tools, "{model}");
    }
}

#[test]
fn cache_points_and_system_prefix_rules() {
    let body = prepared("gpt-5.6-luna", cached_conversation());
    let input = body["input"].as_array().cloned().unwrap_or_default();
    let kinds: Vec<_> = input
        .iter()
        .map(|item| item["type"].as_str().unwrap_or_default())
        .collect();
    assert_eq!(
        kinds,
        [
            "message",
            "function_call",
            "function_call_output",
            "message",
            "message"
        ]
    );
    assert_eq!(breakpoints(&body), [0, 2]);
    assert_eq!(
        input.get(2).map(|item| &item["output"]),
        Some(&json!([
            {"type": "input_text", "text": "found"},
            {"type": "input_text", "text": "twice", "prompt_cache_breakpoint": {"mode": "explicit"}},
        ]))
    );

    let turns = (0..3).flat_map(|t| {
        [
            Message::user(format!("Question {t}.")),
            Message::assistant(format!("Answer {t}.")),
        ]
    });
    let mut many = CompletionRequest::new("Last question.").messages(turns);
    many.cache_points = [1, 3, 5, 7].map(CachePoint::Messages).to_vec();
    assert_eq!(breakpoints(&prepared("gpt-5.6-luna", many)), [0, 2, 4, 6]);

    assert_eq!(
        breakpoints(&prepared("gpt-5.4", cached_conversation())),
        [0usize; 0]
    );
    let off = cached_conversation().cache(CacheRetention::None);
    assert_eq!(breakpoints(&prepared("gpt-5.6-luna", off)), [0usize; 0]);

    let mut sys_prefix = CompletionRequest::from(vec![
        Message::system("Stable instructions."),
        Message::system("Per-turn dynamic context."),
        Message::user("Hello"),
    ]);
    sys_prefix.cache_points = vec![CachePoint::SystemPrefix(1)];
    let body = prepared("gpt-5.6-luna", sys_prefix);
    assert!(body.get("instructions").is_none());
    assert_eq!(breakpoints(&body), [0]);

    for bad in [CachePoint::SystemPrefix(0), CachePoint::SystemPrefix(5)] {
        let mut req =
            CompletionRequest::from(vec![Message::system("Stable."), Message::user("Hi")]);
        req.cache_points = vec![bad];
        assert_eq!(
            prepared("gpt-5.6-luna", req).get("instructions"),
            Some(&json!("Stable."))
        );
    }

    let mut all_req = CompletionRequest::from(vec![
        Message::system("Stable."),
        Message::system("Changing."),
        Message::user("Hi"),
    ]);
    all_req.cache_points = vec![CachePoint::SystemPrefix(1)];
    let err = responses_wire("gpt-5.6-luna")
        .with_system_instructions_placement(SystemInstructionsPlacement::AllInstructions)
        .responses_request(&all_req, Delivery::Http(Mode::Unary))
        .expect_err("AllInstructions must refuse valid SystemPrefix");
    assert!(err.to_string().contains("SystemPrefix"), "{err}");
}

#[test]
fn caller_input_items_and_preamble() {
    use crate::providers::openai::extension::INPUT;
    let marked = |text: &str| {
        json!({"role": "user", "content": [
            {"type": "input_text", "text": text, "prompt_cache_breakpoint": {"mode": "explicit"}}
        ]})
    };
    let held = vec![
        marked("Look it up."),
        json!({"type": "compaction", "id": "cmp_1", "encrypted_content": "opaque"}),
        marked("Use both tools."),
        json!({"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{}"}),
        json!({"type": "custom_tool_call", "call_id": "call_2", "name": "lookup", "input": "x"}),
    ];
    let result = |id: &str| {
        UserContent::ToolResult(
            ToolCall::new(
                CallId::from_wire(id),
                ToolFunction::new(tool_name("lookup"), json!({})),
            )
            .result(vec![ToolResultContent::text("found")]),
        )
    };
    let request = |points: &[CachePoint]| {
        let mut req = CompletionRequest::new("And now?")
            .tool(lookup_tool())
            .messages([Message::User {
                content: vec![result("call_1"), result("call_2")],
            }])
            .opt(INPUT, held.clone());
        req.cache_points = points.to_vec();
        prepared("gpt-5.6-luna", req)
    };
    let body = request(&[
        CachePoint::System,
        CachePoint::Messages(1),
        CachePoint::Messages(2),
    ]);
    let input = body["input"].as_array().cloned().unwrap_or_default();
    assert_eq!(input.get(..5), Some(held.as_slice()));
    let answers: Vec<_> = input
        .iter()
        .skip(5)
        .map(|item| (item["type"].clone(), item["call_id"].clone()))
        .collect();
    assert_eq!(
        answers,
        [
            (json!("function_call_output"), json!("call_1")),
            (json!("custom_tool_call_output"), json!("call_2")),
            (json!("message"), Value::Null),
        ]
    );
    assert_eq!(breakpoints(&body), [0, 2, 6, 7]);

    let body = request(&[CachePoint::Messages(1)]);
    assert_eq!(breakpoints(&body), [0, 2, 6]);
    assert_eq!(
        body["input"][6]["output"],
        json!([{"type": "input_text", "text": "found", "prompt_cache_breakpoint": {"mode": "explicit"}}])
    );

    let preamble_held = vec![json!({"type": "message", "role": "user", "content": [
        {"type": "input_text", "text": "Where were we?"}
    ]})];
    let mut preamble_req = CompletionRequest::new("unused").opt(INPUT, preamble_held.clone());
    preamble_req.chat_history = vec![Message::system("Be brief.").into()];
    let preamble_body = prepared("gpt-5.6-luna", preamble_req);
    assert_eq!(preamble_body["instructions"], "Be brief.");
    assert_eq!(preamble_body["input"], Value::Array(preamble_held));
}

#[test]
fn output_schema_explicit_name_and_verbatim_sanitize_false_beside_tools() {
    let raw_schema: schemars::Schema = serde_json::from_value(json!({
        "type": "object",
        "properties": {"answer": {"type": "string"}, "confidence": {"type": "number"}},
        "required": ["answer"]
    }))
    .expect("schema");
    let output = OutputSchema::named("helper_answer", raw_schema.clone()).with_sanitize(false);
    let mut request = CompletionRequest::new("extract").output_schema(output);
    request.tools = vec![weather_tool().into()];
    let body = prepared("gpt-5.4", request);
    assert_eq!(
        (
            body.pointer("/text/format/type"),
            body.pointer("/text/format/name"),
            body.pointer("/text/format/schema"),
            body.get("tools").and_then(Value::as_array).map(Vec::len)
        ),
        (
            Some(&json!("json_schema")),
            Some(&json!("helper_answer")),
            Some(raw_schema.as_value()),
            Some(1)
        )
    );
}
