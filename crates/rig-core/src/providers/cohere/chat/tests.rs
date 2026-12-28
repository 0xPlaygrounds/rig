use std::collections::HashMap;

use super::*;
use crate::completion::{CompletionResponse, ReplayTarget, ToolDefinition};
use crate::message::{
    CallId, DocumentMediaType, Image, ImageMediaType, Reasoning, Text, ToolCall, ToolFunction,
    ToolName,
};
use crate::providers::cohere::CohereConfig;
use crate::providers::openai::wire::Chat;
use crate::test_utils::json_body;
use crate::wire::{Operation, WireFrame};

const MODEL: &str = "command-a-03-2025";

fn compatibility() -> Chat {
    CohereConfig::new("key").completion(MODEL)
}

fn native() -> NativeChat {
    NativeChat::new(CohereConfig::new("key"), MODEL)
}

fn sent<W: Wire<Op = Completion, Payload = Encoded>>(
    wire: &W,
    request: CompletionRequest,
    mode: Mode,
) -> (String, Value) {
    let request = Completion::prepare(request, &wire.describe()).expect("the request prepares");
    let encoded = wire.encode(request, mode).expect("the request encodes");
    (
        encoded.request.uri().path().to_owned(),
        json_body(&encoded.request),
    )
}

fn documents() -> Vec<Document> {
    vec![
        Document {
            id: "harbor-1".to_owned(),
            text: "Beacon amber-73 is at Dock Seven.".to_owned(),
            additional_props: HashMap::from([
                ("source".to_owned(), "registry".to_owned()),
                ("region".to_owned(), "north".to_owned()),
            ]),
        },
        Document {
            id: String::new(),
            text: "Beacon violet-19 is at Dock Three.".to_owned(),
            additional_props: HashMap::new(),
        },
    ]
}

fn tool(name: &str) -> ToolDefinition {
    ToolDefinition::new(
        ToolName::new(name).expect("a tool name"),
        "looks things up",
        json!({"type": "object", "properties": {"q": {"type": "string"}}}),
    )
}

fn decoded<W: Wire<Op = Completion, Frame = WireFrame>>(
    wire: &W,
    request: &CompletionRequest,
    reply: &Value,
) -> CompletionResponse {
    let request = Completion::prepare(request.clone(), &wire.describe()).expect("prepares");
    crate::test_utils::decode_reply(
        wire,
        &request,
        Mode::Unary,
        [WireFrame::Text(reply.to_string())],
        reply.clone(),
    )
    .expect("the reply folds")
}

fn continued(turn: &CompletionResponse) -> CompletionRequest {
    let call = turn
        .choice
        .iter()
        .find_map(|block| match block {
            AssistantContent::ToolCall(call) => Some(call.clone()),
            _ => None,
        })
        .expect("the turn holds a call");
    let mut request = CompletionRequest::new("And then?").tool(tool("lookup"));
    request.chat_history.splice(
        0..0,
        [
            Message::user("Which dock?"),
            turn.message().expect("an assistant turn"),
            Message::User {
                content: vec![UserContent::ToolResult(
                    call.result(vec![ToolResultContent::text("Dock Seven")]),
                )],
            },
        ]
        .into_iter()
        .map(Into::into),
    );
    request
}

#[test]
fn documents_encoding_sorting_and_wire_routing() {
    let with_documents = || {
        let mut request = CompletionRequest::new("Which dock?");
        request.documents = documents();
        request
    };
    let (path, body) = sent(&native(), with_documents(), Mode::Unary);
    assert_eq!(path, "/v2/chat");
    assert_eq!(
        body,
        json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Which dock?"}]}],
            "documents": [
                {"id": "harbor-1", "data": {"region": "north", "source": "registry",
                    "text": "Beacon amber-73 is at Dock Seven."}},
                {"id": "doc_1", "data": {"text": "Beacon violet-19 is at Dock Three."}},
            ],
        })
    );
    assert_eq!(
        serde_json::to_string(&body["documents"][0]["data"]).expect("serializes"),
        r#"{"region":"north","source":"registry","text":"Beacon amber-73 is at Dock Seven."}"#
    );

    let shadow_doc = Document {
        id: String::new(),
        text: "body".to_owned(),
        additional_props: HashMap::from([
            ("z".to_owned(), "last".to_owned()),
            ("text".to_owned(), "shadow".to_owned()),
            ("a".to_owned(), "first".to_owned()),
        ]),
    };
    let (_, body) = sent(
        &native(),
        CompletionRequest::new("read this").documents([shadow_doc]),
        Mode::Unary,
    );
    let data = body.pointer("/documents/0/data").expect("document data");
    assert!(
        data.as_object()
            .expect("metadata")
            .keys()
            .map(String::as_str)
            .eq(["a", "text", "z"])
    );
    assert_eq!(data.str("text"), Some("body"));

    let (path, body) = sent(&native(), with_documents(), Mode::Streaming);
    assert_eq!(path, "/v2/chat");
    assert_eq!(body["stream"], true);
    assert_eq!(body["documents"][0]["id"], "harbor-1");

    let (path, body) = sent(&native(), CompletionRequest::new("hi"), Mode::Unary);
    assert_eq!(path, "/v2/chat");
    assert!(body.get("documents").is_none(), "{body}");

    let (path, body) = sent(&compatibility(), with_documents(), Mode::Unary);
    assert_eq!(path, "/compatibility/v1/chat/completions");
    assert!(body.get("documents").is_none(), "{body}");
    assert!(
        body["messages"].to_string().contains("Dock Seven"),
        "{body}"
    );
}

#[test]
fn request_settings_and_malformed_requests() {
    let mut request = CompletionRequest::new("hi")
        .tool(tool("lookup"))
        .tool(tool("other"))
        .temperature(0.2)
        .max_tokens(64);
    request.tool_choice = Some(ToolChoice::Specific {
        function_names: vec![ToolName::new("lookup").expect("a tool name")],
    });
    request.output_schema = Some(schemars::json_schema!({"type": "object"}).into());
    request.additional_params = Some(json!({"seed": 7, "temperature": 0.5,
        "tools": [{"type": "function", "function": {"name": "raw", "parameters": {}}}]}));
    let (_, body) = sent(&native().with_strict_tools(), request, Mode::Unary);
    assert_eq!(
        body["tools"],
        json!([
            {"type": "function", "function": {"name": "lookup", "description": "looks things up",
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}},
            {"type": "function", "function": {"name": "raw", "parameters": {}}},
        ])
    );
    assert_eq!(body["tool_choice"], "REQUIRED");
    assert_eq!(body["strict_tools"], true);
    assert_eq!(
        body["response_format"],
        json!({"type": "json_object", "schema": {"type": "object"}})
    );
    assert_eq!(body["temperature"], 0.5);
    assert_eq!(body["max_tokens"], 64);
    assert_eq!(body["seed"], 7);

    for (choice, sent_choice) in [
        (ToolChoice::Auto, None),
        (ToolChoice::None, Some("NONE")),
        (ToolChoice::Required, Some("REQUIRED")),
    ] {
        let mut req = CompletionRequest::new("hi").tool(tool("lookup"));
        req.tool_choice = Some(choice);
        let (_, b) = sent(&native(), req, Mode::Unary);
        assert_eq!(b.get("tool_choice").and_then(Value::as_str), sent_choice);
    }
    let mut toolless = CompletionRequest::new("hi");
    toolless.tool_choice = Some(ToolChoice::Required);
    assert!(
        sent(&native(), toolless, Mode::Unary)
            .1
            .get("tool_choice")
            .is_none()
    );

    for params in [json!([1]), json!({"tools": {"type": "function"}})] {
        let mut req = CompletionRequest::new("hi");
        req.additional_params = Some(params);
        assert!(native().encode(req, Mode::Unary).is_err());
    }
    let mut empty = CompletionRequest::new("hi");
    empty.chat_history.clear();
    assert!(native().encode(empty, Mode::Unary).is_err());
}

#[test]
fn user_content_results_and_unsendable_parts() {
    let call = ToolCall::new(
        CallId::from_wire("call_1"),
        ToolFunction::new(
            ToolName::new("lookup").expect("a tool name"),
            json!({"q": "rig"}),
        ),
    );
    let image = |data: Source| {
        UserContent::Image(Image {
            data,
            media_type: Some(ImageMediaType::PNG),
            ..Image::default()
        })
    };
    let history = vec![
        Message::system("be brief"),
        Message::User {
            content: vec![
                UserContent::text("look"),
                image(Source::base64("aGk=")),
                image(Source::Url("https://rig.rs/a.png".to_owned())),
                UserContent::document_text("notes", Some(DocumentMediaType::TXT)),
            ],
        },
        Message::Assistant(AssistantMessage::new(vec![AssistantContent::ToolCall(
            call.clone(),
        )])),
        Message::User {
            content: vec![
                UserContent::ToolResult(call.result(vec![
                    ToolResultContent::text("found"),
                    ToolResultContent::Json {
                        value: json!({"n": 1}),
                    },
                ])),
                UserContent::text("thanks"),
            ],
        },
    ];
    let wire = NativeChat::new(CohereConfig::new("key"), "command-a-vision-07-2025");
    let mut request = CompletionRequest::new("next").tool(tool("lookup"));
    request
        .chat_history
        .splice(0..0, history.into_iter().map(Into::into));
    let (_, body) = sent(&wire, request, Mode::Unary);
    assert_eq!(
        body["messages"],
        json!([
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": [
                {"type": "text", "text": "look"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGk="}},
                {"type": "image_url", "image_url": {"url": "https://rig.rs/a.png"}},
                {"type": "text", "text": "notes"},
            ]},
            {"role": "assistant", "tool_calls": [{"id": "call_1", "type": "function",
                "function": {"name": "lookup", "arguments": "{\"q\":\"rig\"}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": [
                {"type": "text", "text": "found\n{\"n\":1}"},
            ]},
            {"role": "user", "content": [
                {"type": "text", "text": "thanks"},
                {"type": "text", "text": "next"},
            ]},
        ])
    );

    for part in [
        UserContent::Image(Image {
            data: Source::base64("aGk="),
            ..Image::default()
        }),
        UserContent::document_base64("JVBERi0=", Some(DocumentMediaType::PDF)),
        UserContent::audio_base64("aGk=", None),
        UserContent::video_base64("aGk=", None),
    ] {
        let req = CompletionRequest::from(vec![Message::User {
            content: vec![part.clone()],
        }]);
        assert!(native().encode(req, Mode::Unary).is_err(), "{part:?}");
    }
}

#[test]
fn native_and_compatibility_turns_replay_according_to_origin() {
    let native_reply = json!({
        "id": "resp_1",
        "message": {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "plan it"},
                {"type": "text", "text": "Dock Seven."},
            ],
            "tool_plan": "I will look it up.",
            "tool_calls": [{"id": "lookup_1", "type": "function",
                "function": {"name": "lookup", "arguments": "{\"q\":\"dock\"}"}}],
            "citations": [
                {"start": 0, "end": 10, "text": "Dock Seven", "type": "TEXT_CONTENT",
                    "content_index": 1,
                    "sources": [{"type": "document", "id": "harbor-1",
                        "document": {"id": "harbor-1", "text": "Beacon amber-73 is at Dock Seven."}}]},
                {"start": 0, "end": 4, "text": "look", "type": "PLAN",
                    "sources": [{"type": "document", "id": "harbor-1"}]},
            ],
        },
        "finish_reason": "TOOL_CALL",
        "usage": {"tokens": {"input_tokens": 10, "output_tokens": 5}},
    });
    let mut first = CompletionRequest::new("Which dock?").tool(tool("lookup"));
    first.documents = documents();
    let turn = decoded(&native(), &first, &native_reply);
    assert_eq!(turn.origin.api.as_str(), API);

    let (_, body) = sent(&native(), continued(&turn), Mode::Unary);
    assert_eq!(
        body["messages"][1],
        json!({
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "plan it"},
                {"type": "text", "text": "Dock Seven."},
            ],
            "tool_plan": "I will look it up.",
            "tool_calls": [{"id": "lookup_1", "type": "function",
                "function": {"name": "lookup", "arguments": "{\"q\":\"dock\"}"}}],
            "citations": [
                {"start": 0, "end": 4, "text": "look", "type": "PLAN",
                    "sources": [{"type": "document", "id": "harbor-1"}]},
                {"start": 0, "end": 10, "text": "Dock Seven", "type": "TEXT_CONTENT",
                    "content_index": 1,
                    "sources": [{"type": "document", "id": "harbor-1",
                        "document": {"id": "harbor-1", "text": "Beacon amber-73 is at Dock Seven."}}]},
            ],
        })
    );
    assert_eq!(body["messages"][2]["tool_call_id"], "lookup_1");

    let (path, body) = sent(&compatibility(), continued(&turn), Mode::Unary);
    assert_eq!(path, "/compatibility/v1/chat/completions");
    let assistant = &body["messages"][1];
    let text = assistant.to_string();
    assert!(
        !text.contains("citations") && !text.contains("tool_plan"),
        "{assistant}"
    );
    assert!(text.contains("Dock Seven."), "{assistant}");
    assert_eq!(assistant["tool_calls"][0]["id"], "lookup_1");
    assert_eq!(body["messages"][2]["tool_call_id"], "lookup_1");

    let compat_reply = json!({
        "id": "chatcmpl_1", "object": "chat.completion", "model": MODEL,
        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": "Looking.", "reasoning_content": "think",
            "tool_calls": [{"id": "lookup_2", "type": "function",
                "function": {"name": "lookup", "arguments": "{\"q\":\"dock\"}"}}]}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    });
    let compat_first = CompletionRequest::new("Which dock?").tool(tool("lookup"));
    let turn = decoded(&compatibility(), &compat_first, &compat_reply);
    assert_eq!(turn.origin.api.as_str(), "openai.chat");

    let mut next = continued(&turn);
    next.documents = documents();
    let (path, body) = sent(&native(), next, Mode::Unary);
    assert_eq!(path, "/v2/chat");
    assert_eq!(
        body["messages"][1],
        json!({
            "role": "assistant",
            "content": [
                {"type": "text", "text": "think"},
                {"type": "text", "text": "Looking."},
            ],
            "tool_calls": [{"id": "lookup_2", "type": "function",
                "function": {"name": "lookup", "arguments": "{\"q\":\"dock\"}"}}],
        })
    );
}

#[test]
fn edited_reasoning_and_native_replay_target() {
    let edited = AssistantContent::Reasoning(Reasoning::new("new plan"))
        .with_native(json!({"type": PLAN, PLAN: "old plan"}));
    let AssistantContent::Reasoning(reasoning) = &edited else {
        panic!("a reasoning block");
    };
    let mut stale = reasoning.clone();
    stale.text = "newer plan".to_owned();
    let turn = AssistantMessage {
        content: vec![
            AssistantContent::Reasoning(stale),
            AssistantContent::Reasoning(Reasoning::new("musing")),
            AssistantContent::Text(Text::new("")),
            AssistantContent::Opaque(crate::message::Opaque {
                item: json!({"type": "x"}),
                replay: true,
            }),
            AssistantContent::ToolCall(ToolCall::new(
                CallId::from_wire("c1"),
                ToolFunction::new(ToolName::new("lookup").expect("a tool name"), json!({})),
            )),
        ],
        origin: Some(crate::message::Origin::new(API, "cohere", MODEL)),
        stop: None,
    };
    let wire = native();
    let message = wire.assistant(&turn, &WireIds::default()).expect("sends");
    assert_eq!(message["tool_plan"], "newer plan");
    assert_eq!(
        message["content"],
        json!([{"type": "thinking", "thinking": "musing"}, {"type": "x"}])
    );
    let empty = AssistantMessage {
        content: vec![AssistantContent::Text(Text::new(""))],
        origin: None,
        stop: None,
    };
    assert!(wire.assistant(&empty, &WireIds::default()).is_none());

    use crate::completion::{Media, Place};
    assert_eq!(wire.api().as_str(), API);
    assert_eq!(ReplayTarget::provider(&wire), "cohere");
    assert_eq!(ReplayTarget::model(&wire), MODEL);
    assert!(!wire.accepts(MODEL).user_images);
    assert!(wire.accepts("command-a-vision-07-2025").user_images);
    assert!(wire.takes_documents());
    assert_eq!(wire.call_id_slot(), Some("/id"));

    let url = Image {
        data: Source::Url("https://rig.rs/a.png".to_owned()),
        ..Image::default()
    };
    let untyped = Image {
        data: Source::base64("aGk="),
        ..Image::default()
    };
    let raw = Image {
        data: Source::Raw(vec![1]),
        ..Image::default()
    };
    assert!(wire.encodes(MODEL, Media::Image(&url, Place::User)));
    assert!(!wire.encodes(MODEL, Media::Image(&untyped, Place::User)));
    assert!(!wire.encodes(MODEL, Media::Image(&raw, Place::User)));
    assert!(!wire.encodes(MODEL, Media::Image(&url, Place::ToolResult)));

    let text = crate::message::DocumentContent {
        data: crate::message::DocumentData::Text("notes".to_owned()),
        media_type: Some(DocumentMediaType::TXT),
        additional_params: None,
    };
    let pdf = crate::message::DocumentContent {
        data: Source::base64("JVBERi0=").into(),
        media_type: Some(DocumentMediaType::PDF),
        additional_params: None,
    };
    assert!(wire.encodes(MODEL, Media::Document(&text)));
    assert!(!wire.encodes(MODEL, Media::Document(&pdf)));
    assert!(wire.identity(&json!({"type": "thinking"})).is_empty());
    assert_eq!(
        wire.identity(&json!({"type": PLAN})),
        Map::from_iter([("type".to_owned(), json!(PLAN))])
    );
    let plan = AssistantContent::Reasoning(Reasoning::new("plan"))
        .with_native(json!({"type": PLAN, PLAN: "plan"}));
    assert!(!wire.sends_alone(&plan));
    assert!(wire.sends_alone(&AssistantContent::Reasoning(Reasoning::new("think"))));
    assert!(!wire.sends_alone(&AssistantContent::text("")));
    assert!(wire.sends_alone(&AssistantContent::text("hi")));
    assert!(!wire.sends_alone(&AssistantContent::Image(url)));
    let opaque =
        |item: Value| AssistantContent::Opaque(crate::message::Opaque { item, replay: true });
    assert!(wire.sends_alone(&opaque(json!({"type": "x"}))));
    assert!(!wire.sends_alone(&opaque(json!({"x": 1}))));
}

#[test]
fn native_and_compatibility_thinking_follow_the_catalog() {
    use crate::completion::{Effort, Reasoning as T};
    let check_native = |model: &str, r: T| -> Result<Option<Value>, String> {
        let w = NativeChat::new(CohereConfig::new("key"), model);
        let req = Completion::prepare(CompletionRequest::new("hi").reasoning(r), &w.describe())
            .map_err(|e| e.to_string())?;
        let enc = w.encode(req, Mode::Unary).map_err(|e| e.to_string())?;
        Ok(json_body(&enc.request).get("thinking").cloned())
    };
    let disabled = Some(json!({"type": "disabled"}));
    let enabled = Some(json!({"type": "enabled"}));
    let budgeted = Some(json!({"type": "enabled", "token_budget": 256}));
    for (model, r, exp) in [
        ("command-a-plus-05-2026", T::Off, &disabled),
        ("command-a-reasoning-08-2025", T::Off, &disabled),
        (
            "command-a-reasoning-08-2025",
            T::Effort(Effort::High),
            &enabled,
        ),
        (
            "command-a-reasoning-08-2025",
            T::Budget { tokens: 256 },
            &budgeted,
        ),
        ("command-r7b-12-2024", T::Off, &None),
        ("command-z-reasoning-unlisted", T::Off, &disabled),
        ("command-z-unlisted", T::Effort(Effort::High), &enabled),
    ] {
        assert_eq!(check_native(model, r), Ok(exp.clone()), "{model} {r:?}");
    }
    for r in [T::Effort(Effort::High), T::Budget { tokens: 256 }] {
        let err = check_native("command-r7b-12-2024", r).expect_err("refused");
        assert!(err.contains("`reasoning` is not supported"), "{r:?}: {err}");
    }

    let check_compat = |model: &str| {
        let w = CohereConfig::new("key").completion(model);
        let req = Completion::prepare(
            CompletionRequest::new("hi").reasoning(Effort::High),
            &w.describe(),
        )
        .map_err(|e| e.to_string())?;
        w.encode(req, Mode::Unary)
            .map(|e| json_body(&e.request))
            .map_err(|e| e.to_string())
    };
    assert_eq!(
        check_compat("command-a-reasoning-08-2025").expect("thinks")["reasoning_effort"],
        "high"
    );
    let err = check_compat("command-r7b-12-2024").expect_err("refused");
    assert!(err.contains("`reasoning`"), "{err}");
}
