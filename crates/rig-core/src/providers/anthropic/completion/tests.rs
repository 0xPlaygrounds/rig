use super::*;
use crate::completion::CacheRetention;
use crate::error::ProviderError;
use crate::json_utils::remove_preserving_order;
use crate::message::{CallId, ToolName};
use crate::providers::anthropic::wire::AnthropicConfig;
use crate::test_utils::json_body;
use crate::wire::WireFrame;

fn anthropic_wire(model: &str) -> Messages {
    AnthropicConfig::new("test-key").completion(model)
}

fn tname(name: &str) -> ToolName {
    ToolName::new(name).expect("tool name")
}

mod final_cache_control;
mod response_only_thinking;
mod thinking;
mod tool_results;

/// The wire settings a request body is built with.
struct Params<'a> {
    model: &'a str,
    request: CompletionRequest,
    prompt_caching: bool,
    /// The request's cache retention.
    cache: Option<CacheRetention>,
    static_prefix_cache_ttl: Option<CacheTtl>,
}

impl<'a> Params<'a> {
    fn new(request: CompletionRequest) -> Self {
        Self {
            model: CLAUDE_SONNET_4_6,
            request,
            prompt_caching: false,
            cache: None,
            static_prefix_cache_ttl: None,
        }
    }
    fn model(mut self, model: &'a str) -> Self {
        self.model = model;
        self
    }
    fn cached(mut self) -> Self {
        self.prompt_caching = true;
        self
    }
    fn cache(mut self, cache: CacheRetention) -> Self {
        self.cache = Some(cache);
        self
    }
    fn prefix_ttl(mut self, ttl: CacheTtl) -> Self {
        self.static_prefix_cache_ttl = Some(ttl);
        self
    }
}

fn body_of(request: CompletionRequest) -> Value {
    request_body(Params::new(request)).unwrap()
}

fn cached_body(request: CompletionRequest) -> Value {
    request_body(Params::new(request).cached()).unwrap()
}

fn raw_tool(name: &str, cache_control: Option<Value>) -> Value {
    let mut tool = json!({"name": name, "description": name, "input_schema": {"type": "object"}});
    if let Some(cc) = cache_control {
        tool["cache_control"] = cc;
    }
    tool
}

fn cached_tools(n: usize) -> Vec<Value> {
    (1..=n)
        .map(|i| {
            raw_tool(
                &format!("cached_tool_{i}"),
                Some(json!({"type": "ephemeral"})),
            )
        })
        .collect()
}

fn system_cache_ttl(value: &Value) -> Option<&Value> {
    value["system"]
        .as_array()
        .and_then(|blocks| blocks.last())
        .and_then(|block| block["cache_control"].get("ttl"))
}

fn message_marks(value: &Value) -> Vec<Vec<bool>> {
    value["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| {
            m["content"]
                .as_array()
                .unwrap()
                .iter()
                .map(|b| b.get("cache_control").is_some())
                .collect()
        })
        .collect()
}

/// The body `params` builds, its documents placed as `prepare` places them.
fn request_body(params: Params<'_>) -> Result<Value, EncodeError> {
    request_body_with(params, false)
}

/// [`request_body`], with strict tools when `strict`.
fn request_body_with(params: Params<'_>, strict: bool) -> Result<Value, EncodeError> {
    let mut wire = AnthropicConfig::new("test-key").completion(params.model);
    wire.prompt_caching = params.prompt_caching;
    wire.static_prefix_cache_ttl = params.static_prefix_cache_ttl;
    wire.strict_tools = strict;
    use crate::wire::{Operation, Wire};
    // The request as production encodes it: prepared, so adapted.
    let mut request = params.request;
    if let Some(cache) = params.cache {
        request.options = request.options.cache(cache);
    }
    let request = crate::operation::Completion::prepare(request, &wire.describe())
        .map_err(|error| EncodeError::request(error.to_string()))?;
    Ok(serde_json::to_value(body(&wire, &request, Mode::Unary)?)?)
}

/// `message` alone on the wire.
fn convert(message: message::Message) -> Result<Option<Value>, EncodeError> {
    let wire = AnthropicConfig::new("test-key").completion(CLAUDE_SONNET_4_6);
    let history = [message];
    let ids = WireIds::for_target(&history, &wire, CLAUDE_SONNET_4_6);
    history
        .iter()
        .map(|message| message_json(message, &wire, &ids))
        .next()
        .unwrap_or(Ok(None))
}

/// The user message holding `part`, as the encoder converts it.
fn user_wire(part: message::UserContent) -> Result<Option<Value>, EncodeError> {
    convert(message::Message::User {
        content: vec![part],
    })
}

/// An assistant turn of `blocks` on the wire.
fn assistant_wire(blocks: Vec<message::AssistantContent>) -> Vec<Value> {
    convert(message::Message::Assistant(message::AssistantMessage::new(
        blocks,
    )))
    .expect("the turn converts")
    .and_then(|message| message["content"].as_array().cloned())
    .unwrap_or_default()
}

/// The one-turn request every reply below is folded against.
fn hello_request() -> CompletionRequest {
    completion_request_with_history(vec![message::Message::user("hello")], None)
}

/// Fold a Messages reply body through the wire's own decoder — the one
/// mapping there is, now that the duplicate `normalize` is gone.
///
/// `POST /v1/messages` answers with a whole `message` object, which the
/// decoder treats as a frame like any other, so a cell that used to call
/// `normalize` on a typed response states the same thing by folding the
/// body the provider would have sent. `type` is injected when the cell
/// built the typed response directly, since that type does not model the
/// tag. Whatever the decoder or the fold rejects surfaces here as the
/// error the driver would report.
fn fold_reply(body: &serde_json::Value) -> Result<completion::CompletionResponse, ProviderError> {
    let mut body = body.clone();
    if let Some(map) = body.as_object_mut() {
        map.entry("type").or_insert_with(|| json!("message"));
    }
    let wire = AnthropicConfig::new("test-key").completion(CLAUDE_SONNET_4_6);
    crate::test_utils::decode_reply(
        &wire,
        &hello_request(),
        crate::wire::Mode::Unary,
        [WireFrame::Text(body.to_string())],
        body,
    )
}

#[test]
fn current_model_default_max_tokens_match_anthropic_limits() {
    let facts = crate::catalog::ModelFacts::builtin();
    // Listed models, plus unlisted ids taking their family's default.
    for (model, expected) in [
        (CLAUDE_FABLE_5_1, Some(128_000)),
        (CLAUDE_FABLE_5_2, Some(128_000)),
        (CLAUDE_FABLE_5, Some(128_000)),
        (CLAUDE_OPUS_5, Some(128_000)),
        (CLAUDE_SONNET_5, Some(128_000)),
        (CLAUDE_OPUS_4_8, Some(128_000)),
        (CLAUDE_OPUS_4_7, Some(128_000)),
        (CLAUDE_OPUS_4_6, Some(128_000)),
        (CLAUDE_SONNET_4_6, Some(128_000)),
        (CLAUDE_HAIKU_4_5, Some(64_000)),
        ("claude-sonnet-4-20250514", Some(64_000)),
        ("claude-opus-4-1-20250805", Some(32_000)),
        ("claude-3-opus", None),
        ("claude-opus-4.6", Some(64_000)),
        ("claude-sonnet-4-6@20260101", Some(64_000)),
        ("anthropic/claude-opus-5", Some(128_000)),
        ("anthropic/gpt-5", None),
        ("openai/claude-opus-5", None),
    ] {
        assert_eq!(
            default_max_tokens_for_model(facts, model),
            expected,
            "{model}"
        );
    }
}

fn generic_tool(name: &str) -> completion::ToolDefinition {
    completion::ToolDefinition {
        name: crate::message::ToolName::new(name).expect("tool name"),
        description: format!("{name} description"),
        parameters: json!({
            "type": "object",
            "properties": {}
        }),
        annotations: Default::default(),
        strict: None,
        provenance: None,
    }
}

fn completion_request_with_tools(
    tools: Vec<completion::ToolDefinition>,
    additional_params: Option<serde_json::Value>,
) -> CompletionRequest {
    CompletionRequest::from(vec![
        message::Message::system("System prompt"),
        message::Message::from("Hello"),
    ])
    .max_tokens(64)
    .tools(tools)
    .additional_params(additional_params)
}

fn completion_request_with_history(
    chat_history: Vec<message::Message>,
    preamble: Option<String>,
) -> CompletionRequest {
    CompletionRequest::from(
        preamble
            .map(message::Message::system)
            .into_iter()
            .chain(chat_history)
            .collect::<Vec<_>>(),
    )
    .max_tokens(64)
}

/// Anthropic-compatible gateways do not necessarily implement Anthropic's
/// constrained tool schemas, so asking for strict tools on one leaves the
/// tool unchanged. The policy is the dialect's data, not a trait hook, so
/// this is asserted through the wire a gateway builds.
#[test]
fn strict_tool_hook_is_a_noop_for_anthropic_compatible_gateways() {
    use crate::wire::{Mode, Wire};

    let request = completion_request_with_tools(vec![generic_tool("lookup")], None);
    let encoded = crate::providers::anthropic::wire::AnthropicConfig::with_key(
        &crate::providers::anthropic::wire::ZAI,
        "k",
    )
    .completion("some-model")
    .with_strict_tools()
    .encode(request, Mode::Unary)
    .expect("the request encodes");
    let value = json_body(&encoded.request);

    assert!(value["tools"][0].get("strict").is_none());
    assert!(
        value["tools"][0]["input_schema"]
            .get("additionalProperties")
            .is_none()
    );
}

#[test]
fn strict_tools_opt_in_marks_and_sanitizes_rig_tools_only() {
    let mut tool = generic_tool("lookup");
    tool.parameters = json!({
        "type": "object", "additionalProperties": true, "required": ["query"],
        "properties": {
            "query": {"type": "string", "minLength": 2, "maxLength": 20, "pattern": "^[a-z]+$", "format": "uuid"},
            "kind": {"type": "string", "const": "lookup"},
            "legacy_filter": {"$ref": "#/definitions/LegacyFilter"},
            "options": {"type": "object", "additionalProperties": true,
                "properties": {"limit": {"type": ["integer", "null"], "minimum": 1, "maximum": 100, "format": "uint32"}}}
        },
        "definitions": {"LegacyFilter": {"type": "object", "properties": {"term": {"type": "string"}}}}
    });
    let request = completion_request_with_tools(
        vec![tool],
        Some(json!({"tools": [{"type": "mcp_toolset", "name": "remote_tools"}]})),
    );
    let value = request_body_with(Params::new(request), true).unwrap();
    let rig_tool = &value["tools"][0];
    let schema = &rig_tool["input_schema"];
    let props = &schema["properties"];
    assert_eq!(rig_tool["strict"], true);
    assert_eq!(schema["additionalProperties"], false);
    assert_eq!(schema["required"], json!(["query"]));
    assert_eq!(props["options"]["additionalProperties"], false);
    assert!(props["options"].get("required").is_none());
    assert_eq!(props["query"]["format"], "uuid");
    assert_eq!(props["kind"]["const"], "lookup");
    assert_eq!(props["legacy_filter"]["$ref"], "#/definitions/LegacyFilter");
    assert_eq!(
        schema["definitions"]["LegacyFilter"]["additionalProperties"],
        false
    );
    for (node, stripped, guidance) in [
        (
            &props["query"],
            &["minLength", "maxLength", "pattern"][..],
            &["minLength: 2", "maxLength: 20", "pattern: ^[a-z]+$"][..],
        ),
        (
            &props["options"]["properties"]["limit"],
            &["format", "minimum", "maximum"][..],
            &["minimum: 1", "maximum: 100", "format: uint32"][..],
        ),
    ] {
        for kw in stripped {
            assert!(node.get(kw).is_none(), "{kw}");
        }
        let desc = node["description"].as_str().expect("guidance");
        for g in guidance {
            assert!(desc.contains(g), "{g} in {desc}");
        }
    }
    let provider_tool = &value["tools"][1];
    assert_eq!(provider_tool["type"], "mcp_toolset");
    assert!(provider_tool.get("strict").is_none());
}

/// The `input_schema` the encoder sends for a non-strict tool taking
/// `parameters`.
fn sent_input_schema(parameters: Value) -> Value {
    let mut tool = generic_tool("act");
    tool.parameters = parameters;
    body_of(completion_request_with_tools(vec![tool], None))["tools"][0]["input_schema"].clone()
}

/// Anthropic answers 400 for a tool whose `input_schema` root has no
/// `type: "object"` or has an `anyOf`, `oneOf` or `allOf` ("input_schema
/// does not support oneOf, allOf, or anyOf at the top level"). The root's
/// combinators and `not` go under `not: {not: ...}`, which accepts the same
/// inputs, and the rest of the root stays as written. A unit test because
/// the rejection is the request shape, and every recorded body pins it.
#[test]
fn root_combinators_of_a_tool_schema_go_under_a_double_not() {
    #[derive(serde::Deserialize, schemars::JsonSchema)]
    #[allow(dead_code)]
    enum Shape {
        Circle { radius: f64 },
        Square { side: f64 },
    }
    #[derive(serde::Deserialize, schemars::JsonSchema)]
    #[allow(dead_code)]
    struct Edit {
        path: String,
        #[serde(flatten)]
        operation: Operation,
    }
    #[derive(serde::Deserialize, schemars::JsonSchema)]
    #[serde(tag = "op", rename_all = "snake_case")]
    #[allow(dead_code)]
    enum Operation {
        Read { limit: usize },
        Write { text: String },
    }

    let shape = crate::tool::args_schema::<Shape>();
    let one_of = shape["oneOf"].clone();
    assert!(one_of.is_array() && shape.get("type").is_none());
    assert_eq!(
        sent_input_schema(shape),
        json!({"type": "object", "not": {"not": {"oneOf": one_of}}})
    );

    let mut edit = crate::tool::args_schema::<Edit>();
    let one_of = remove_preserving_order(edit.as_object_mut().expect("an object schema"), "oneOf")
        .expect("a flattened enum gives a root oneOf");
    let mut expected = edit.clone();
    expected["not"] = json!({"not": {"oneOf": one_of}});
    edit["oneOf"] = expected["not"]["not"]["oneOf"].clone();
    assert_eq!(sent_input_schema(edit), expected);

    let base = json!({"properties": {"code": {"type": "string"}}, "required": ["code"]});
    let tenant = json!({"properties": {"tenant": {"type": "string"}}, "required": ["tenant"]});
    let forbidden = json!({"required": ["force"]});
    assert_eq!(
        sent_input_schema(json!({
            "type": "object",
            "allOf": [base, tenant],
            "anyOf": [base, tenant],
            "not": forbidden,
        })),
        json!({
            "type": "object",
            "not": {"not": {"anyOf": [base, tenant], "allOf": [base, tenant], "not": forbidden}},
        })
    );
}

/// A root `unevaluatedProperties` or `unevaluatedItems` reads what the
/// root's other validating keywords evaluate, and a subschema under `not`
/// reports nothing, so those keywords go under the double `not` with it.
/// The root keeps its `type`, its definitions and its annotations.
#[test]
fn root_unevaluated_keywords_go_under_the_double_not_with_what_they_read() {
    let a = json!({"properties": {"a": {"type": "string"}}, "required": ["a"]});
    let b = json!({"properties": {"b": {"type": "integer"}}, "required": ["b"]});
    let definitions = json!({"Id": {"type": "integer"}});
    let properties = json!({"id": {"$ref": "#/$defs/Id"}});
    for keyword in ["unevaluatedProperties", "unevaluatedItems"] {
        assert_eq!(
            sent_input_schema(json!({
                "type": "object",
                "description": "Act on a or b.",
                "$defs": definitions,
                "properties": properties,
                "oneOf": [a, b],
                keyword: false,
            })),
            json!({
                "type": "object",
                "description": "Act on a or b.",
                "$defs": definitions,
                "not": {"not": {"properties": properties, "oneOf": [a, b], keyword: false}},
            })
        );
    }
}

/// A local JSON Pointer reference into a keyword that moves under the
/// double `not` follows it there. One into a keyword that stays, or inside
/// a subschema with its own `$id`, which pointers resolve against, and a
/// `$ref` key in data such as a `const` are left as written; a property
/// named `const` is a schema.
#[test]
fn pointer_references_into_moved_keywords_follow_them() {
    let branch = json!({"properties": {"a": {"type": "string"}}, "required": ["a"]});
    let resource = json!({"$id": "item.json", "$ref": "#/anyOf/0"});
    let literal = json!({"const": {"$ref": "#/anyOf/0"}});
    assert_eq!(
        sent_input_schema(json!({
            "type": "object",
            "$defs": {"Id": {"type": "integer"}, "Item": resource},
            "properties": {
                "a": {"$ref": "#/anyOf/0/properties/a"},
                "id": {"$ref": "#/$defs/Id"},
                "literal": literal,
                "const": {"$ref": "#/anyOf/0/properties/a"},
            },
            "anyOf": [branch, {"required": ["b"]}],
        })),
        json!({
            "type": "object",
            "$defs": {"Id": {"type": "integer"}, "Item": resource},
            "properties": {
                "a": {"$ref": "#/not/not/anyOf/0/properties/a"},
                "id": {"$ref": "#/$defs/Id"},
                "literal": literal,
                "const": {"$ref": "#/not/not/anyOf/0/properties/a"},
            },
            "not": {"not": {"anyOf": [branch, {"required": ["b"]}]}},
        })
    );

    let properties = json!({"b": {"$ref": "#/properties/a"}, "a": {"type": "integer"}});
    let moved = json!({"b": {"$ref": "#/not/not/properties/a"}, "a": {"type": "integer"}});
    assert_eq!(
        sent_input_schema(json!({
            "type": "object",
            "properties": properties,
            "allOf": [{"$dynamicRef": "#/properties/b"}],
            "unevaluatedProperties": false,
        })),
        json!({
            "type": "object",
            "not": {"not": {
                "properties": moved,
                "allOf": [{"$dynamicRef": "#/not/not/properties/b"}],
                "unevaluatedProperties": false,
            }},
        })
    );

    assert_eq!(
        sent_input_schema(json!({"type": "object", "$ref": "#/oneOf/0", "oneOf": [branch]})),
        json!({"type": "object", "$ref": "#/not/not/oneOf/0", "not": {"not": {"oneOf": [branch]}}})
    );

    // Draft-07 `dependencies` maps a name to a subschema or to a list of names.
    assert_eq!(
        sent_input_schema(json!({
            "type": "object",
            "dependencies": {"x": {"$ref": "#/anyOf/0"}, "y": ["x"]},
            "anyOf": [branch],
        })),
        json!({
            "type": "object",
            "dependencies": {"x": {"$ref": "#/not/not/anyOf/0"}, "y": ["x"]},
            "not": {"not": {"anyOf": [branch]}},
        })
    );

    let payload = |reference: &str| {
        json!({
            "type": "string",
            "contentMediaType": "application/json",
            "contentSchema": {"$ref": reference},
        })
    };
    assert_eq!(
        sent_input_schema(json!({
            "type": "object",
            "properties": {"payload": payload("#/anyOf/0")},
            "anyOf": [branch],
        })),
        json!({
            "type": "object",
            "properties": {"payload": payload("#/not/not/anyOf/0")},
            "not": {"not": {"anyOf": [branch]}},
        })
    );
}

#[test]
fn references_follow_escaped_keys_from_both_sides_of_the_split() {
    let pointer = "#/a~1b~0c";
    let schema = sent_input_schema(json!({
        "$defs": {"kept": {"$ref": pointer}},
        "a/b~c": {"type": "integer"},
        "anyOf": [{"$ref": pointer}],
        "unevaluatedProperties": false,
    }));
    for path in ["/$defs/kept/$ref", "/not/not/anyOf/0/$ref"] {
        assert_eq!(
            schema.pointer(path).and_then(Value::as_str),
            Some("#/not/not/a~1b~0c")
        );
    }
}

/// A tool schema with no root combinator is sent as written, combinators
/// below the root included.
#[test]
fn tool_schema_without_a_root_combinator_is_sent_as_written() {
    for schema in [
        json!({"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}),
        json!({
            "type": "object",
            "properties": {"id": {"anyOf": [{"type": "string"}, {"type": "integer"}]}},
        }),
    ] {
        assert_eq!(sent_input_schema(schema.clone()), schema);
    }
}

fn system_has_cache_control(value: &serde_json::Value) -> bool {
    value["system"]
        .as_array()
        .and_then(|blocks| blocks.last())
        .and_then(|block| block.get("cache_control"))
        .is_some()
}

fn last_message_has_cache_control(value: &serde_json::Value) -> bool {
    value["messages"]
        .as_array()
        .and_then(|messages| messages.last())
        .and_then(|message| message["content"].as_array())
        .and_then(|content| content.last())
        .and_then(|content| content.get("cache_control"))
        .is_some()
}

#[test]
fn opus_4_8_preserves_mid_conversation_system_message() {
    let request = completion_request_with_history(
        vec![
            message::Message::System {
                content: "Global history instruction.".to_string(),
            },
            message::Message::from("Review this code."),
            message::Message::System {
                content: "From now on, require explicit type annotations.".to_string(),
            },
        ],
        Some("Top-level instruction.".to_string()),
    );

    let value = request_body(Params::new(request).model(CLAUDE_OPUS_4_8)).unwrap();
    assert_eq!(value["system"][0]["text"], "Top-level instruction.");
    assert_eq!(value["system"][1]["text"], "Global history instruction.");

    let messages = value["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0]["role"], "user");
    assert_eq!(messages[1]["role"], "system");
    assert_eq!(
        messages[1]["content"][0]["text"],
        "From now on, require explicit type annotations."
    );
}

#[test]
fn opus_4_8_hoists_leading_system_message_when_documents_are_present() {
    let mut request = completion_request_with_history(
        vec![
            message::Message::System {
                content: "Global history instruction.".to_string(),
            },
            message::Message::assistant("Acknowledged."),
            message::Message::System {
                content: "Mid-conversation instruction.".to_string(),
            },
            message::Message::user("Answer from the document."),
        ],
        None,
    );
    request.documents = vec![completion::Document {
        id: "doc".to_string(),
        text: "Document context.".to_string(),
        additional_props: Default::default(),
    }];

    let value = request_body(Params::new(request).model(CLAUDE_OPUS_4_8)).unwrap();
    assert_eq!(value["system"][0]["text"], "Global history instruction.");
    assert_eq!(value["system"].as_array().map(Vec::len), Some(1));

    // The misplaced mid-conversation instruction moves after the next user
    // turn instead of into `system`.
    let messages = value["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 4);
    assert_eq!(messages[0]["role"], "user");
    assert_eq!(messages[1]["role"], "assistant");
    assert_eq!(messages[2]["role"], "user");
    assert_eq!(messages[3]["role"], "system");
    assert!(
        messages[0].to_string().contains("<file id: doc>"),
        "document message should follow top-level system: {messages:?}"
    );
    assert_eq!(
        messages
            .iter()
            .filter(|message| message.to_string().contains("<file id: doc>"))
            .count(),
        1,
        "document message should appear exactly once: {messages:?}"
    );
    assert_eq!(
        messages
            .iter()
            .filter(|message| message["role"].as_str() == Some("system"))
            .count(),
        1
    );
}

/// A code-execution turn ends in its `container` block, which goes to the
/// request's top level: a system message after the turn's last result
/// stays in place rather than joining `system`.
#[test]
fn opus_4_8_preserves_system_message_after_a_code_execution_result_in_a_container() {
    let reply = json!({
        "model": CLAUDE_OPUS_4_8, "role": "assistant", "stop_reason": "end_turn", "stop_sequence": null,
        "container": {"id": "container_1", "expires_at": "2026-10-03T00:00:00Z"},
        "content": [
            {"type": "server_tool_use", "id": "srvtoolu_1", "name": "code_execution", "input": {"code": "print(1)"}},
            {"type": "code_execution_tool_result", "tool_use_id": "srvtoolu_1",
                "content": {"type": "code_execution_result", "stdout": "1\n", "stderr": "", "return_code": 0, "content": []}}
        ]
    });
    let turn = folded_turn(&anthropic_wire(CLAUDE_OPUS_4_8), &hello_request(), reply);
    let request = completion_request_with_history(
        vec![
            Message::user("run it"),
            Message::Assistant(turn),
            Message::system("Answer in Spanish."),
        ],
        None,
    );
    let value = request_body(Params::new(request).model(CLAUDE_OPUS_4_8)).unwrap();
    assert!(value.get("system").is_none(), "{value:#}");
    assert_eq!(value["messages"][2]["role"], "system", "{value:#}");
    assert_eq!(value["container"], json!("container_1"));
}

/// Encode a history for a model that keeps mid-conversation system messages
/// and return the wire's `system` and `messages` as JSON.
fn encode_mid_conversation_history(model: &str, history: Vec<message::Message>) -> Value {
    request_body(Params::new(completion_request_with_history(history, None)).model(model)).unwrap()
}

/// The agent-loop placement: a system message between an assistant's
/// `tool_use` and its `tool_result` moves after the tool results, where
/// Anthropic documents it, and a trailing one after an assistant turn (no user
/// turn follows) is still hoisted. Offline for the reason above.
#[test]
fn sonnet_5_5_defers_a_system_message_past_tool_results() {
    let lookup = || message::ToolName::new("lookup").expect("tool name");
    let tool_call = message::Message::Assistant(message::AssistantMessage::new(vec![
        message::AssistantContent::tool_call("toolu_1", lookup(), json!({})),
    ]));
    let tool_result =
        message::Message::tool_result(message::CallId::from_wire("toolu_1"), lookup(), "ok");
    let value = encode_mid_conversation_history(
        CLAUDE_SONNET_5_5,
        vec![
            message::Message::user("Look it up."),
            tool_call,
            message::Message::system("Answer in Spanish."),
            tool_result,
        ],
    );
    assert!(value.get("system").is_none(), "{value}");
    let roles: Vec<_> = value["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|message| message["role"].clone())
        .collect();
    assert_eq!(roles, ["user", "assistant", "user", "system"]);

    let value = encode_mid_conversation_history(
        CLAUDE_SONNET_5_5,
        vec![
            message::Message::user("Look it up."),
            message::Message::assistant("Done."),
            message::Message::system("Answer in Spanish."),
        ],
    );
    assert_eq!(value["system"][0]["text"], "Answer in Spanish.");
}

#[test]
fn prompt_caching_budget_ttl_and_override_matrix() {
    // Three tool markers use the manual budget (system marked, message skipped) or reduced automatic budget.
    for (auto, expect_sys, expect_top) in [
        (None, true, false),
        (Some(CacheRetention::Short), false, true),
    ] {
        let req =
            completion_request_with_tools(Vec::new(), Some(json!({"tools": cached_tools(3)})));
        let params = Params::new(req).cached();
        let params = if let Some(c) = auto {
            params.cache(c)
        } else {
            params
        };
        let value = request_body(params).unwrap();
        let tools = value["tools"].as_array().unwrap();
        assert!((0..3).all(|i| tools[i]["cache_control"]["type"] == "ephemeral"));
        assert_eq!(system_has_cache_control(&value), expect_sys);
        assert!(!last_message_has_cache_control(&value));
        assert_eq!(value.get("cache_control").is_some(), expect_top);
    }

    // Null final tool cache_control is replaced; empty tools are omitted.
    let null_cc = completion_request_with_tools(
        Vec::new(),
        Some(json!({"tools": [raw_tool("final_tool", Some(Value::Null))]})),
    );
    assert_eq!(
        cached_body(null_cc)["tools"][0]["cache_control"]["type"],
        "ephemeral"
    );
    assert!(
        cached_body(completion_request_with_tools(Vec::new(), None))
            .get("tools")
            .is_none()
    );

    // Raw top-level 1h marker propagates to generated markers while preserving metadata.
    let raw_1h = completion_request_with_tools(
        vec![generic_tool("cached_tool")],
        Some(
            json!({"cache_control": {"type": "ephemeral", "ttl": "1h"}, "metadata": {"source": "test"}}),
        ),
    );
    let value = request_body(Params::new(raw_1h).cached().cache(CacheRetention::Short)).unwrap();
    assert_eq!(
        value["tools"][0]["cache_control"],
        json!({"type": "ephemeral", "ttl": "1h"})
    );
    assert_eq!(system_cache_ttl(&value), Some(&json!("1h")));
    assert_eq!(value["cache_control"]["ttl"], "1h");
    assert_eq!(value["metadata"]["source"], "test");
    assert!(!last_message_has_cache_control(&value));

    // Manual caching + 1h static prefix splits prefix (1h) and tail (5m default, no ttl field).
    let req = completion_request_with_tools(vec![generic_tool("cached_tool")], None);
    let value = request_body(Params::new(req).cached().prefix_ttl(CacheTtl::OneHour)).unwrap();
    assert_eq!(value["tools"][0]["cache_control"]["ttl"], "1h");
    assert_eq!(system_cache_ttl(&value), Some(&json!("1h")));
    let tail = &value["messages"].as_array().unwrap().last().unwrap()["content"]
        .as_array()
        .unwrap()
        .last()
        .unwrap()["cache_control"];
    assert_eq!(tail["type"], "ephemeral");
    assert!(tail.get("ttl").is_none() && value.get("cache_control").is_none());

    // 5m prefix + automatic 5m default serializes explicit "5m"; raw top-level marker beats option.
    let req = completion_request_with_tools(vec![generic_tool("cached_tool")], None);
    let value = request_body(
        Params::new(req)
            .cache(CacheRetention::Short)
            .prefix_ttl(CacheTtl::FiveMinutes),
    )
    .unwrap();
    assert_eq!(
        value["tools"][0]["cache_control"],
        json!({"type": "ephemeral", "ttl": "5m"})
    );

    let req = completion_request_with_tools(
        Vec::new(),
        Some(json!({"cache_control": {"type": "ephemeral", "ttl": "5m"}})),
    );
    let value = request_body(Params::new(req).cache(CacheRetention::Long)).unwrap();
    assert_eq!(
        value["cache_control"],
        json!({"type": "ephemeral", "ttl": "5m"})
    );
}

#[test]
fn prompt_caching_invalid_configurations_error_client_side() {
    let mut three_plus_one = cached_tools(3);
    three_plus_one.push(raw_tool("final_uncached_tool", None));
    let cases = [
        (
            Params::new(completion_request_with_tools(
                Vec::new(),
                Some(json!({"tools": three_plus_one})),
            ))
            .cached()
            .cache(CacheRetention::Short),
            &["final non-deferred tool"][..],
        ),
        (
            Params::new(completion_request_with_tools(
                Vec::new(),
                Some(json!({"tools": cached_tools(4)})),
            ))
            .cache(CacheRetention::Short),
            &["Too many Anthropic tool"][..],
        ),
        (
            Params::new(completion_request_with_tools(
                Vec::new(),
                Some(json!({"tools": cached_tools(1)})),
            ))
            .cache(CacheRetention::Long),
            &["ttl `1h`"][..],
        ),
        (
            Params::new(completion_request_with_tools(
                vec![generic_tool("cached_tool")],
                None,
            ))
            .cache(CacheRetention::Long)
            .prefix_ttl(CacheTtl::FiveMinutes),
            &["with_static_prefix_cache_ttl", "CacheRetention::Long"][..],
        ),
        (
            Params::new(completion_request_with_tools(
                vec![generic_tool("cached_tool")],
                Some(json!({"cache_control": {"type": "persistent"}})),
            )),
            &["additional_params.cache_control"][..],
        ),
        (
            Params::new(completion_request_with_tools(
                vec![generic_tool("cached_tool")],
                Some(json!({"cache_control": {"type": "ephemeral", "ttl": "1d"}})),
            )),
            &["additional_params.cache_control"][..],
        ),
    ];
    for (params, needles) in cases {
        let msg = request_body(params).unwrap_err().to_string();
        for needle in needles {
            assert!(msg.contains(needle), "expected `{needle}` in: {msg}");
        }
    }
}

/// A block whose provider item is current replays the item verbatim:
/// signed thinking, redacted thinking, a call with its `caller`, cited text.
#[test]
fn current_provider_items_replay_verbatim() {
    let thinking = json!({"type": "thinking", "thinking": "step one", "signature": "sig-1"});
    let redacted = json!({"type": "redacted_thinking", "data": "redacted block"});
    let call = json!({"type": "tool_use", "id": "toolu_1", "name": "add",
        "input": {"x": 1}, "caller": {"type": "direct"}});
    let text = json!({"type": "text", "text": "Two.", "citations": [{"type": "char_location",
        "cited_text": "2", "document_index": 0, "start_char_index": 0, "end_char_index": 1}]});
    let add = message::ToolName::new("add").expect("tool name");
    let wire = assistant_wire(vec![
        message::AssistantContent::reasoning("step one").with_native(thinking.clone()),
        message::AssistantContent::Reasoning(message::Reasoning {
            redacted: true,
            ..message::Reasoning::default()
        })
        .with_native(redacted.clone()),
        message::AssistantContent::tool_call("toolu_1", add, json!({"x": 1}))
            .with_native(call.clone()),
        message::AssistantContent::text("Two.").with_native(text.clone()),
    ]);
    assert_eq!(wire, [thinking, redacted, call, text]);
}

/// pi's rules for blocks with no current item: thinking goes as text,
/// redacted thinking (whose payload lived in its item) is dropped, and an
/// edited block is rebuilt from its fields.
#[test]
fn blocks_without_a_current_item_rebuild_as_pi_does() {
    let unsigned = message::AssistantContent::reasoning("thought");
    let redacted = message::AssistantContent::Reasoning(message::Reasoning {
        redacted: true,
        ..message::Reasoning::default()
    });
    let mut edited = message::AssistantContent::text("before")
        .with_native(json!({"type": "text", "text": "before", "citations": []}));
    if let message::AssistantContent::Text(text) = &mut edited {
        text.text = "after".to_owned();
    }
    let wire = assistant_wire(vec![unsigned, redacted, edited]);
    assert_eq!(
        wire,
        [
            json!({"type": "text", "text": "thought"}),
            json!({"type": "text", "text": "after"})
        ]
    );
}

// -------------------------------------------------------------------
// Citations
// -------------------------------------------------------------------

#[test]
fn document_serializes_citations_and_metadata() {
    let value = user_wire(message::UserContent::Document(message::DocumentContent {
        data: message::DocumentData::Text("hello".into()),
        media_type: Some(DocumentMediaType::TXT),
        additional_params: Some(json!({"title": "My Doc", "citations": {"enabled": true}})),
    }))
    .unwrap()
    .unwrap();
    let document = &value["content"][0];
    assert_eq!(document["citations"]["enabled"], true);
    assert_eq!(document["title"], "My Doc");
    assert!(
        document.get("context").is_none(),
        "context should be skipped when None"
    );
}

/// A `tool_use` whose `input` is not an object keeps its call, with the
/// arguments normalized, and no provider item: the item could not be sent
/// back as it is.
#[test]
fn a_tool_use_whose_input_is_not_an_object_keeps_its_call() {
    let value = json!({
        "id": "msg_bad", "model": CLAUDE_SONNET_4_6, "role": "assistant",
        "stop_reason": "tool_use", "stop_sequence": null,
        "usage": {"input_tokens": 1, "output_tokens": 1},
        "content": [{"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": [1]}]
    });
    let response = fold_reply(&value).expect("the reply folds");
    let [message::AssistantContent::ToolCall(call)] = response.choice.as_slice() else {
        panic!("one call: {:?}", response.choice);
    };
    assert_eq!(call.function.arguments_value(), json!({}));
    assert_eq!(call.function.invalid_arguments.as_deref(), Some("[1]"));
    assert!(response.choice[0].native_item().is_none());
}

/// A hand-built assistant image, which `adapt` leaves on a same-model
/// turn, is sent as its placeholder: assistant turns take no images.
#[test]
fn an_assistant_image_is_sent_as_its_placeholder() {
    let image = message::AssistantContent::Image(message::Image {
        data: message::DocumentSourceKind::base64("aGk="),
        media_type: Some(message::ImageMediaType::PNG),
        ..message::Image::default()
    });
    assert_eq!(
        assistant_wire(vec![image]),
        [json!({"type": "text", "text": crate::completion::history::IMAGE_OMITTED})]
    );
}

/// `encodes` is true exactly for the media forms the encoder converts:
/// images by typed base64, URL or file id, in a user turn or a tool result,
/// and documents by file id, PDF data or URL, or text. Audio, video and
/// assistant images are never carried.
#[test]
fn encodes_states_exactly_the_media_the_encoder_carries() {
    use crate::completion::{Media, Place, ReplayTarget};
    use message::{
        Audio, AudioMediaType, DocumentContent, DocumentData, DocumentMediaType as Doc,
        DocumentSourceKind as Source, Image, ImageMediaType as Img, ToolResult, Video,
        VideoMediaType,
    };

    let wire = anthropic_wire(CLAUDE_SONNET_4_6);
    let img = |data, media_type| Image {
        data,
        media_type,
        ..Image::default()
    };
    let doc = |data: DocumentData, media_type| DocumentContent {
        data,
        media_type,
        additional_params: None,
    };
    for (image, carried) in [
        (img(Source::base64("aGk="), Some(Img::PNG)), true),
        (img(Source::base64("aGk="), None), false),
        (img(Source::base64("aGk="), Some(Img::HEIC)), false),
        (img(Source::url("https://example.com/a.png"), None), true),
        (img(Source::file_id("file_image"), None), true),
    ] {
        let in_result = UserContent::ToolResult(ToolResult {
            call: CallId::from_wire("toolu_1"),
            name: tname("shot"),
            content: vec![ToolResultContent::Image(image.clone())],
            is_error: false,
        });
        for (place, part) in [
            (Place::User, UserContent::Image(image.clone())),
            (Place::ToolResult, in_result),
        ] {
            assert_eq!(
                wire.encodes(CLAUDE_SONNET_4_6, Media::Image(&image, place)),
                carried,
                "{image:?} at {place:?}"
            );
            assert_eq!(user_wire(part).is_ok(), carried, "{image:?} at {place:?}");
        }
        assert!(!wire.encodes(CLAUDE_SONNET_4_6, Media::Image(&image, Place::Assistant)));
    }
    for (document, carried) in [
        (doc(Source::base64("JVBERi0=").into(), Some(Doc::PDF)), true),
        (
            doc(
                Source::url("https://example.com/a.pdf").into(),
                Some(Doc::PDF),
            ),
            true,
        ),
        (
            doc(Source::url("https://example.com/a.pdf").into(), None),
            true,
        ),
        (
            doc(
                Source::url("https://example.com/a.txt").into(),
                Some(Doc::TXT),
            ),
            false,
        ),
        (doc(Source::file_id("file_doc").into(), None), true),
        (
            doc(DocumentData::Text("plain".into()), Some(Doc::TXT)),
            true,
        ),
        (doc(DocumentData::Text("plain".into()), None), true),
        (doc(Source::base64("cGxhaW4=").into(), Some(Doc::TXT)), true),
        (
            doc(Source::base64("cmlnLG1hdHJpeAo=").into(), Some(Doc::CSV)),
            true,
        ),
        (
            doc(DocumentData::Text("<p>hi</p>".into()), Some(Doc::HTML)),
            true,
        ),
        (doc(Source::base64("//79").into(), Some(Doc::CSV)), false),
        (doc(Source::base64("cGxhaW4=").into(), None), false),
    ] {
        assert_eq!(
            wire.encodes(CLAUDE_SONNET_4_6, Media::Document(&document)),
            carried,
            "{document:?}"
        );
        assert_eq!(
            user_wire(UserContent::Document(document.clone())).is_ok(),
            carried,
            "{document:?}"
        );
    }
    let audio = Audio {
        data: Source::base64("SUQz"),
        media_type: Some(AudioMediaType::MP3),
    };
    let video = Video {
        data: Source::url("https://example.com/a.mp4"),
        media_type: Some(VideoMediaType::MP4),
        additional_params: None,
    };
    assert!(!wire.encodes(CLAUDE_SONNET_4_6, Media::Audio(&audio)));
    assert!(!wire.encodes(CLAUDE_SONNET_4_6, Media::Video(&video)));
    assert!(user_wire(UserContent::Audio(audio)).is_err());
    assert!(user_wire(UserContent::Video(video)).is_err());
}

/// A text-family document is sent as a text source, its base64 data
/// decoded, so a CSV or a base64 plain-text file reaches the model as the
/// text it holds.
#[test]
fn a_text_family_document_is_sent_as_its_text() {
    use message::{DocumentMediaType as Doc, DocumentSourceKind as Source};

    for (data, media_type, text) in [
        (
            Source::base64("cmlnLG1hdHJpeAoxLDIK").into(),
            Some(Doc::CSV),
            "rig,matrix\n1,2\n",
        ),
        (
            Source::base64("cGxhaW4gdGV4dA==").into(),
            Some(Doc::TXT),
            "plain text",
        ),
        (
            message::DocumentData::Text("# notes".into()),
            Some(Doc::MARKDOWN),
            "# notes",
        ),
        (
            message::DocumentData::Text("untyped".into()),
            None,
            "untyped",
        ),
    ] {
        let value = user_wire(UserContent::Document(message::DocumentContent {
            data,
            media_type,
            additional_params: None,
        }))
        .expect("the document converts")
        .expect("a block");
        assert_eq!(
            value["content"][0]["source"],
            json!({"type": "text", "media_type": "text/plain", "data": text})
        );
    }
}

/// The request body for `history` on Sonnet 4.6, prepared as a run sends it.
fn prepared_body(history: Vec<message::Message>) -> serde_json::Value {
    use crate::wire::{Operation, Wire};

    let wire = AnthropicConfig::new("test-key").completion(CLAUDE_SONNET_4_6);
    let mut request = completion_request_with_history(history, None);
    request.tools = vec![generic_tool("add").into()];
    let request = crate::operation::Completion::prepare(request, &wire.describe())
        .expect("the request prepares");
    json_body(
        &wire
            .encode(request, crate::wire::Mode::Unary)
            .expect("the request encodes")
            .request,
    )
}

/// A same-model turn that ran in a container and called a tool from it:
/// a leading `fallback` marker, which never replays, then the call.
fn container_turn() -> message::AssistantMessage {
    let reply = json!({
        "id": "msg_1", "model": CLAUDE_SONNET_4_6, "role": "assistant",
        "stop_reason": "tool_use", "stop_sequence": null,
        "usage": {"input_tokens": 1, "output_tokens": 1},
        "container": {"id": "container_1", "expires_at": "2026-10-03T00:00:00Z"},
        "content": [
            {"type": "fallback", "model": CLAUDE_SONNET_4_6},
            {"type": "tool_use", "id": "toolu_1", "name": "add", "input": {"x": 1},
                "caller": {"type": "code_execution_20250825", "tool_id": "srvtoolu_1"}}
        ]
    });
    let Some(message::Message::Assistant(turn)) =
        fold_reply(&reply).expect("the reply folds").message()
    else {
        panic!("an assistant turn");
    };
    turn
}

/// The history that answers `turn`'s call.
fn answered(turn: message::AssistantMessage) -> Vec<message::Message> {
    vec![
        message::Message::user("add"),
        message::Message::Assistant(turn),
        message::Message::tool_result(
            message::CallId::from_wire("toolu_1"),
            message::ToolName::new("add").expect("tool name"),
            "2",
        ),
    ]
}

/// The container is conversation state: a same-model turn names it after
/// `adapt` drops its `fallback` block, and after its call is edited.
#[test]
fn the_container_survives_a_dropped_block_and_an_edited_call() {
    let body = prepared_body(answered(container_turn()));
    assert_eq!(body["container"], json!("container_1"));

    let mut edited = container_turn();
    for block in &mut edited.content {
        if let message::AssistantContent::ToolCall(call) = block {
            call.function.arguments = json!({"x": 5}).as_object().cloned().unwrap_or_default();
        }
    }
    let body = prepared_body(answered(edited));
    assert_eq!(body["container"], json!("container_1"));
}

/// A same-model call rebuilt after an edit keeps the `caller` that ties it
/// to the code execution that made it.
#[test]
fn an_edited_call_keeps_its_caller() {
    let mut turn = container_turn();
    for block in &mut turn.content {
        if let message::AssistantContent::ToolCall(call) = block {
            call.function.arguments = json!({"x": 5}).as_object().cloned().unwrap_or_default();
        }
    }
    let body = prepared_body(answered(turn));
    assert_eq!(
        body["messages"][1]["content"][0],
        json!({"type": "tool_use", "id": "toolu_1", "name": "add", "input": {"x": 5},
            "caller": {"type": "code_execution_20250825", "tool_id": "srvtoolu_1"}})
    );
}

/// A paused turn goes back as it is to resume it, its running
/// `server_tool_use` included (Anthropic's `pause_turn` contract).
#[test]
fn a_paused_turn_resumes_with_its_running_server_tool_use() {
    let reply = json!({
        "id": "msg_1", "model": CLAUDE_SONNET_4_6, "role": "assistant",
        "stop_reason": "pause_turn", "stop_sequence": null,
        "usage": {"input_tokens": 1, "output_tokens": 1},
        "content": [
            {"type": "text", "text": "Searching."},
            {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search",
                "input": {"query": "rig"}}
        ]
    });
    let turn = fold_reply(&reply)
        .expect("the reply folds")
        .message()
        .expect("a turn");
    let body = prepared_body(vec![message::Message::user("search"), turn]);
    assert_eq!(
        body["messages"][1]["content"][1],
        json!({"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search",
            "input": {"query": "rig"}}),
        "{body:#}"
    );
}

/// Text the adapter merges into a user message ahead of its tool results
/// is sent after them: Anthropic requires results first.
#[test]
fn tool_results_lead_a_merged_user_message() {
    let call = message::AssistantContent::tool_call(
        "toolu_1",
        message::ToolName::new("add").expect("tool name"),
        json!({"x": 1}),
    );
    let body = prepared_body(vec![
        message::Message::user("add"),
        message::Message::Assistant(message::AssistantMessage::new(vec![call])),
        message::Message::user("also this"),
        message::Message::User {
            content: vec![
                message::UserContent::text("and this"),
                message::UserContent::tool_result(
                    message::CallId::from_wire("toolu_1"),
                    message::ToolName::new("add").expect("tool name"),
                    vec![message::ToolResultContent::text("2")],
                ),
            ],
        },
    ]);
    let content = &body["messages"][2]["content"];
    assert_eq!(content[0]["type"], json!("tool_result"), "{body:#}");
    assert_eq!(content[0]["tool_use_id"], json!("toolu_1"));
    assert_eq!(content[1]["text"], json!("also this"));
    assert_eq!(content[2]["text"], json!("and this"));
}

/// The turn `reply` folds into on `wire`, for `request`.
fn folded_turn(
    wire: &Messages,
    request: &CompletionRequest,
    reply: serde_json::Value,
) -> message::AssistantMessage {
    let mut reply = reply;
    if let Some(map) = reply.as_object_mut() {
        map.entry("type").or_insert_with(|| json!("message"));
        map.entry("id").or_insert_with(|| json!("msg_1"));
        map.entry("usage")
            .or_insert_with(|| json!({"input_tokens": 1, "output_tokens": 1}));
    }
    let response = crate::test_utils::decode_reply(
        wire,
        request,
        crate::wire::Mode::Unary,
        [WireFrame::Text(reply.to_string())],
        reply,
    )
    .expect("the reply folds");
    let Some(message::Message::Assistant(turn)) = response.message() else {
        panic!("an assistant turn: {:?}", response.choice);
    };
    turn
}

/// The body `history` sends on `wire` with `tools` declared, prepared as a
/// run sends it.
fn sent_with(
    wire: &Messages,
    history: Vec<message::Message>,
    tools: Vec<completion::ToolDefinition>,
) -> serde_json::Value {
    use crate::wire::{Operation, Wire};
    let mut request = completion_request_with_history(history, None);
    request.tools = tools.into_iter().map(Into::into).collect();
    let request = crate::operation::Completion::prepare(request, &wire.describe())
        .expect("the request prepares");
    json_body(
        &wire
            .encode(request, crate::wire::Mode::Unary)
            .expect("the request encodes")
            .request,
    )
}

/// A `tool_use` the provider sent without an id gets an id rig
/// issues, and the replayed item carries the spelling its result gets, so
/// the call and its result always agree, on every dialect.
#[test]
fn an_idless_call_replays_under_the_id_its_result_gets() {
    for dialect in [&super::super::wire::ANTHROPIC, &super::super::wire::MINIMAX] {
        let wire = AnthropicConfig::with_key(dialect, "k").completion(CLAUDE_SONNET_4_6);
        for call in [
            json!({"type": "tool_use", "id": "", "name": "add", "input": {"x": 1}}),
            json!({"type": "tool_use", "name": "add", "input": {"x": 1}}),
        ] {
            let turn = folded_turn(
                &wire,
                &hello_request(),
                json!({"model": CLAUDE_SONNET_4_6, "stop_reason": "tool_use", "content": [call]}),
            );
            let id = turn.tool_calls().next().expect("a call").id.clone();
            assert!(id.is_local(), "{id:?}");
            let body = sent_with(
                &wire,
                vec![
                    message::Message::user("add"),
                    message::Message::Assistant(turn),
                    message::Message::tool_result(
                        id,
                        message::ToolName::new("add").expect("name"),
                        "2",
                    ),
                ],
                vec![generic_tool("add")],
            );
            let use_id = &body["messages"][1]["content"][0]["id"];
            assert_eq!(
                use_id, &body["messages"][2]["content"][0]["tool_use_id"],
                "{body}"
            );
            assert_eq!(use_id, "tool-0", "{body}");
        }
    }
}

/// Claude Opus 5.5 binds its thinking to the tools and system prompt
/// it was made under. Its turns replay verbatim whatever the tools, and
/// every request asks Anthropic, under the binding beta, to drop a block
/// whose binding no longer matches (pi's `drop_block`). A model that does
/// not bind gets neither.
#[test]
fn a_binding_model_replays_its_thinking_and_asks_for_drop_block() {
    use crate::wire::{Operation, Wire};
    let thinking = json!({"type": "thinking", "thinking": "plan", "signature": "sig_opus"});
    let drop_block = json!({"prefix_mismatch_behavior": "drop_block"});
    for (model, binds) in [(CLAUDE_OPUS_5_5, true), (CLAUDE_SONNET_4_6, false)] {
        let wire = AnthropicConfig::new("test-key").completion(model);
        let made = hello_request().tools(vec![generic_tool("add")]);
        let turn = folded_turn(
            &wire,
            &made,
            json!({"model": model, "stop_reason": "end_turn", "content": [
                thinking.clone(), {"type": "text", "text": "done"}]}),
        );
        let history = vec![
            message::Message::user("go"),
            message::Message::Assistant(turn),
            message::Message::user("next"),
        ];
        let changed = sent_with(
            &wire,
            history.clone(),
            vec![generic_tool("add"), generic_tool("mul")],
        );
        assert_eq!(
            changed["messages"][1]["content"][0], thinking,
            "{model}: {changed}"
        );
        let expected = binds.then(|| json!({"type": "adaptive", "block_binding": drop_block}));
        assert_eq!(
            changed.get("thinking"),
            expected.as_ref(),
            "{model}: {changed}"
        );

        let mut request = completion_request_with_history(history, None);
        request.tools = vec![generic_tool("add").into()];
        let request = crate::operation::Completion::prepare(request, &wire.describe())
            .expect("the request prepares");
        let encoded = wire
            .encode(request, crate::wire::Mode::Unary)
            .expect("the request encodes");
        let beta = encoded
            .request
            .headers()
            .get("anthropic-beta")
            .and_then(|value| value.to_str().ok());
        assert_eq!(
            beta,
            binds.then_some("thinking-binding-controls-2026-08-01")
        );
    }
}

/// The caller's thinking settings stay, with `drop_block` added; thinking
/// the caller disabled stays disabled.
#[test]
fn drop_block_joins_the_callers_thinking() {
    let wire = AnthropicConfig::new("test-key").completion(CLAUDE_OPUS_5_5);
    for (thinking, sent) in [
        (
            json!({"type": "adaptive", "display": "summarized"}),
            json!({"type": "adaptive", "display": "summarized",
                "block_binding": {"prefix_mismatch_behavior": "drop_block"}}),
        ),
        (json!({"type": "disabled"}), json!({"type": "disabled"})),
    ] {
        let mut request = completion_request_with_history(vec![message::Message::user("q")], None);
        request.additional_params = Some(json!({ "thinking": thinking }));
        let body = super::body(&wire, &request, crate::wire::Mode::Unary).expect("encodes");
        assert_eq!(body.get("thinking"), Some(&sent));
    }
}

/// Anthropic A4: thinking that ended without a signature keeps no item, so
/// it replays as text, as pi sends it. Kimi, which sends thinking unsigned,
/// takes it back as thinking.
#[test]
fn unsigned_thinking_keeps_its_item_only_where_the_dialect_takes_it() {
    let unsigned = json!({"type": "thinking", "thinking": "plan", "signature": ""});
    for (dialect, model, kept) in [
        (&super::super::wire::ANTHROPIC, CLAUDE_SONNET_4_6, false),
        (&super::super::wire::MOONSHOT, "kimi-k2.6", true),
    ] {
        let wire = AnthropicConfig::with_key(dialect, "k").completion(model);
        let turn = folded_turn(
            &wire,
            &hello_request(),
            json!({"model": model, "stop_reason": "max_tokens", "content": [unsigned.clone()]}),
        );
        assert_eq!(turn.content[0].native_item().is_some(), kept, "{model}");
        let body = sent_with(
            &wire,
            vec![
                message::Message::user("go"),
                message::Message::Assistant(turn),
                message::Message::user("next"),
            ],
            Vec::new(),
        );
        let sent = &body["messages"][1]["content"][0];
        if kept {
            assert_eq!(sent, &unsigned);
        } else {
            assert_eq!(sent, &json!({"type": "text", "text": "plan"}));
        }
    }
}

/// Anthropic A5: a `tool_use` whose item states no `input` (a gateway's
/// zero-argument call) keeps an item that does: the canonical arguments.
/// Input that is not an object leaves the call without an item, rebuilt.
#[test]
fn a_kept_tool_use_item_always_states_an_object_input() {
    let wire = AnthropicConfig::with_key(&super::super::wire::ZAI, "k").completion("glm-4.6");
    for (call, item) in [
        (
            json!({"type": "tool_use", "id": "call_1", "name": "add"}),
            Some(json!({"type": "tool_use", "id": "call_1", "name": "add", "input": {}})),
        ),
        (
            json!({"type": "tool_use", "id": "call_1", "name": "add", "input": null}),
            Some(json!({"type": "tool_use", "id": "call_1", "name": "add", "input": {}})),
        ),
        (
            json!({"type": "tool_use", "id": "call_1", "name": "add", "input": "{\"x\":1}"}),
            None,
        ),
    ] {
        let turn = folded_turn(
            &wire,
            &hello_request(),
            json!({"model": "glm-4.6", "stop_reason": "tool_use", "content": [call]}),
        );
        assert_eq!(turn.content[0].native_item(), item.as_ref());
        let body = sent_with(
            &wire,
            vec![
                message::Message::user("add"),
                message::Message::Assistant(turn),
                message::Message::tool_result(
                    message::CallId::from_wire("call_1"),
                    message::ToolName::new("add").expect("name"),
                    "2",
                ),
            ],
            vec![generic_tool("add")],
        );
        assert!(
            body["messages"][1]["content"][0]["input"].is_object(),
            "{body}"
        );
    }
}

/// Anthropic rejects a blank text block, so a blank one keeps no item and
/// `adapt` drops it; the encoder drops nothing.
#[test]
fn a_blank_text_block_keeps_no_item_and_is_never_sent() {
    let wire = AnthropicConfig::new("test-key").completion(CLAUDE_SONNET_4_6);
    let turn = folded_turn(
        &wire,
        &hello_request(),
        json!({"model": CLAUDE_SONNET_4_6, "stop_reason": "end_turn", "content": [
            {"type": "text", "text": "  "}, {"type": "text", "text": "real answer"}]}),
    );
    assert!(turn.content[0].native_item().is_none());
    let body = sent_with(
        &wire,
        vec![
            message::Message::user("go"),
            message::Message::Assistant(turn),
            message::Message::user("next"),
        ],
        Vec::new(),
    );
    assert_eq!(
        body["messages"][1]["content"],
        json!([{"type": "text", "text": "real answer"}])
    );
}

/// Anthropic A3: a server tool's result replays only with its use. A use
/// whose input never completed replays neither, and neither does a
/// same-model result whose use is gone.
#[test]
fn a_server_tool_result_never_replays_without_its_use() {
    let wire = AnthropicConfig::new("test-key").completion(CLAUDE_SONNET_4_6);
    let result = json!({"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1",
        "content": [{"type": "web_search_result", "url": "https://x", "title": "x",
            "encrypted_content": "e"}]});
    let mut turn = folded_turn(
        &wire,
        &hello_request(),
        json!({"model": CLAUDE_SONNET_4_6, "stop_reason": "end_turn", "content": [
            {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search",
                "input": {"query": "rig"}},
            result.clone(),
            {"type": "text", "text": "done"}]}),
    );
    turn.content.remove(0);
    let body = sent_with(
        &wire,
        vec![
            message::Message::user("go"),
            message::Message::Assistant(turn),
            message::Message::user("next"),
        ],
        Vec::new(),
    );
    assert_eq!(
        body["messages"][1]["content"],
        json!([{"type": "text", "text": "done"}]),
        "{body}"
    );
}

/// Anthropic's wire reads its own ids, their dated snapshots and a
/// gateway's `anthropic/` spelling of them. Another vendor's spelling is that
/// vendor's catalog row, which carries the Anthropic facts itself.
#[test]
fn context_binding_reads_anthropics_ids_and_their_snapshots() {
    let facts = ModelFacts::builtin();
    for (model, binds) in [
        ("claude-opus-5-5", true),
        ("claude-opus-5-5-20260101", true),
        ("claude-opus-5", true),
        ("anthropic/claude-opus-5", true),
        ("claude-fable-5-1", true),
        ("claude-fable-5-2", true),
        ("claude-sonnet-5-5", true),
        ("claude-sonnet-5", false),
        ("claude-haiku-4-5-20251001", false),
        ("anthropic/claude-opus-5.5", false),
        ("claude-opus-5.5", false),
        ("us.anthropic.claude-opus-5", false),
        ("gpt-5", false),
    ] {
        assert_eq!(binds_context(facts, model), binds, "{model}");
    }
}

/// Thinking that takes no block binding (`between_tools`, `disabled`) asks
/// Anthropic for no `drop_block`, so a turn made under other tools replays
/// as another model's: its signed thinking goes as text, which Anthropic
/// takes where a mismatched signature is refused (checked live on Claude
/// Sonnet 5.5).
#[test]
fn thinking_without_a_binding_replays_another_contexts_turn_as_text() {
    let thinking = json!({"type": "thinking", "thinking": "plan", "signature": "sig"});
    let wire = AnthropicConfig::new("test-key").completion(CLAUDE_SONNET_5_5);
    let made = hello_request().tools(vec![generic_tool("add")]);
    let turn = folded_turn(
        &wire,
        &made,
        json!({"model": CLAUDE_SONNET_5_5, "stop_reason": "end_turn", "content": [
            thinking.clone(), {"type": "text", "text": "done"}]}),
    );
    let history = vec![
        message::Message::user("go"),
        message::Message::Assistant(turn),
        message::Message::user("next"),
    ];
    let mut request = completion_request_with_history(history, None);
    request.tools = vec![generic_tool("add").into(), generic_tool("mul").into()];
    request.additional_params = Some(json!({"thinking": {"type": "between_tools"}}));
    let value = request_body(Params::new(request).model(CLAUDE_SONNET_5_5)).expect("encodes");
    assert_eq!(
        value["thinking"],
        json!({"type": "between_tools"}),
        "{value}"
    );
    assert_eq!(
        value["messages"][1]["content"][0],
        json!({"type": "text", "text": "plan"}),
        "{value}"
    );
}

/// Thinking is bound to the config's instructions as to the request's own
/// system prompt: a turn made under others replays as text.
#[test]
fn changed_config_instructions_replay_bound_thinking_as_text() {
    use crate::wire::{Mode, Operation, Wire};

    let wire = |instructions: &str| {
        AnthropicConfig::new("test-key")
            .with_instructions(instructions)
            .completion(CLAUDE_SONNET_5_5)
    };
    let turn = folded_turn(
        &wire("Be brief."),
        &hello_request(),
        json!({"model": CLAUDE_SONNET_5_5, "stop_reason": "end_turn", "content": [
            {"type": "thinking", "thinking": "plan", "signature": "sig"},
            {"type": "text", "text": "done"}]}),
    );
    for (instructions, replayed) in [("Be brief.", "thinking"), ("Be thorough.", "text")] {
        let wire = wire(instructions);
        let history = vec![
            message::Message::user("go"),
            message::Message::Assistant(turn.clone()),
            message::Message::user("next"),
        ];
        let mut request = completion_request_with_history(history, None);
        request.additional_params = Some(json!({"thinking": {"type": "between_tools"}}));
        let request = crate::operation::Completion::prepare(request, &wire.describe())
            .expect("the request prepares");
        let encoded = wire.encode(request, Mode::Unary).expect("encodes");
        let body = json_body(&encoded.request);
        assert_eq!(
            body["messages"][1]["content"][0]["type"], replayed,
            "{body}"
        );
    }
}

/// A stopped reply goes back to the same model as the text it had sent: its
/// signed thinking, its call and the call's result stay out.
#[test]
fn a_stopped_reply_goes_back_as_its_text() {
    let wire = AnthropicConfig::new("test-key").completion(CLAUDE_SONNET_5_5);
    let made = hello_request().tools(vec![generic_tool("add")]);
    let mut turn = folded_turn(
        &wire,
        &made,
        json!({"model": CLAUDE_SONNET_5_5, "stop_reason": "tool_use", "content": [
            {"type": "thinking", "thinking": "plan", "signature": "sig"},
            {"type": "text", "text": "half an essay"},
            {"type": "tool_use", "id": "toolu_1", "name": "add", "input": {"x": 1}}]}),
    );
    turn.stop = Some(message::StopReason::Aborted("stopped".into()));
    let history = vec![
        message::Message::user("go"),
        message::Message::Assistant(turn),
        message::Message::tool_result(
            message::CallId::from_wire("toolu_1"),
            message::ToolName::new("add").expect("a name"),
            "not finished",
        ),
        message::Message::user("next"),
    ];
    let mut request = completion_request_with_history(history, None);
    request.tools = vec![generic_tool("add").into()];
    let value = request_body(Params::new(request).model(CLAUDE_SONNET_5_5)).expect("encodes");
    assert_eq!(
        value.get("messages"),
        Some(&json!([
            {"role": "user", "content": [{"type": "text", "text": "go"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "half an essay"}]},
            {"role": "user", "content": [{"type": "text", "text": "next"}]},
        ])),
        "{value}"
    );
}

/// What Anthropic would reject in `body`: an empty message or blank text,
/// a system message outside a slot (after a user turn, before an assistant
/// turn or the end), and a call its next message does not answer first.
fn messages_violations(body: &Value) -> Vec<String> {
    let mut out = Vec::new();
    let messages = body["messages"].as_array().cloned().unwrap_or_default();
    for (i, m) in messages.iter().enumerate() {
        let content = m["content"].as_array().cloned().unwrap_or_default();
        if content.is_empty() {
            out.push(format!("message {i} has empty content"));
        }
        for b in &content {
            if b["type"] == "text" && b["text"].as_str().is_some_and(|t| t.trim().is_empty()) {
                out.push(format!("message {i} has blank text"));
            }
        }
        // A run of system messages shares one slot, which Anthropic takes.
        if m["role"] == "system" {
            let prev = messages[..i]
                .iter()
                .rev()
                .find(|message| message["role"] != "system")
                .map(|message| message["role"].clone());
            let next = messages[i + 1..]
                .iter()
                .find(|message| message["role"] != "system")
                .map(|message| message["role"].clone());
            if prev != Some(json!("user")) || !(next.is_none() || next == Some(json!("assistant")))
            {
                out.push(format!("system at {i} between {prev:?} and {next:?}"));
            }
        }
        if m["role"] == "assistant" {
            let ids: Vec<String> = content
                .iter()
                .filter(|b| b["type"] == "tool_use")
                .filter_map(|b| b["id"].as_str().map(str::to_owned))
                .collect();
            if ids.is_empty() {
                continue;
            }
            let Some(next) = messages.get(i + 1) else {
                out.push(format!("tool_use at {i} ends the request"));
                continue;
            };
            let next_content = next["content"].as_array().cloned().unwrap_or_default();
            let leading: Vec<String> = next_content
                .iter()
                .take_while(|b| b["type"] == "tool_result")
                .filter_map(|b| b["tool_use_id"].as_str().map(str::to_owned))
                .collect();
            if next["role"] != "user" || ids.iter().any(|id| !leading.contains(id)) {
                out.push(format!(
                    "tool_use at {i} not answered first by next message"
                ));
            }
        }
    }
    out
}

/// Histories `adapt` and the Messages encoder must shape into a request
/// Anthropic takes, on a model that takes system messages in place and on
/// one that folds them into the prompt (round-5 F3).
#[test]
fn adversarial_histories_encode_to_requests_anthropic_takes() {
    use crate::message::{
        AssistantMessage, CallId, Origin, StopReason, ToolCall, ToolFunction, ToolName,
    };
    let other = Some(Origin::new("openai.chat", "openai", "gpt-4.1"));
    let asst = |content: Vec<AssistantContent>, stop: StopReason| {
        Message::Assistant(AssistantMessage {
            content,
            origin: other.clone(),
            stop: Some(stop),
        })
    };
    let call = |id: &str| {
        ToolCall::new(
            CallId::from_wire(id),
            ToolFunction::new(ToolName::new("lookup").expect("name"), json!({})),
        )
    };
    let result = |id: &str| Message::User {
        content: vec![UserContent::ToolResult(
            call(id).result(vec![ToolResultContent::text("r")]),
        )],
    };
    let text = |t: &str| AssistantContent::text(t);
    let tc = |id: &str| AssistantContent::ToolCall(call(id));
    let cases: Vec<(&str, Vec<Message>)> = vec![
        (
            "system between assistants",
            vec![
                Message::user("a"),
                asst(vec![text("one")], StopReason::Stop),
                Message::system("mid"),
                asst(vec![text("two")], StopReason::Stop),
                Message::user("q"),
            ],
        ),
        (
            "system while a call waits, then text",
            vec![
                Message::user("a"),
                asst(vec![tc("x")], StopReason::ToolUse),
                Message::system("mid"),
                Message::User {
                    content: vec![
                        UserContent::text("note"),
                        UserContent::ToolResult(
                            call("x").result(vec![ToolResultContent::text("r")]),
                        ),
                    ],
                },
                Message::user("q"),
            ],
        ),
        (
            "blank user after a call",
            vec![
                Message::user("a"),
                asst(vec![tc("x")], StopReason::ToolUse),
                Message::user("  "),
                result("x"),
            ],
        ),
        (
            "two systems around a user",
            vec![
                Message::system("s0"),
                Message::user("a"),
                Message::system("s1"),
                Message::user("b"),
                Message::system("s2"),
                asst(vec![text("ok")], StopReason::Stop),
                Message::user("end"),
            ],
        ),
        (
            "system before results of an aborted turn",
            vec![
                Message::user("a"),
                asst(vec![tc("x")], StopReason::Aborted("cut".into())),
                Message::system("mid"),
                result("x"),
                Message::user("q"),
            ],
        ),
    ];
    let mut failures = Vec::new();
    for model in [CLAUDE_OPUS_5_5, CLAUDE_SONNET_4_6] {
        for (label, history) in &cases {
            let mut request = CompletionRequest::from(history.clone()).max_tokens(64);
            request.tools = vec![generic_tool("lookup").into()];
            let body = match request_body(Params::new(request).model(model)) {
                Ok(body) => body,
                Err(error) => {
                    failures.push(format!("{model} {label}: {error}"));
                    continue;
                }
            };
            let v = messages_violations(&body);
            if !v.is_empty() {
                failures.push(format!("{model} {label}: {v:?}\n  {}", body["messages"]));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// What `wire` sends for a request with one Rig tool and one provider tool:
/// each tool's `eager_input_streaming`, and the `anthropic-beta` header.
fn tool_input_streaming_sent(
    wire: &crate::providers::anthropic::wire::Messages,
    mode: Mode,
    tools: Vec<completion::ToolDefinition>,
) -> (Vec<Option<Value>>, Option<String>) {
    use crate::wire::Wire;
    let request = completion_request_with_tools(
        tools,
        Some(json!({"tools": [{"type": "web_search_20250305", "name": "web_search"}]})),
    );
    let encoded = wire.encode(request, mode).expect("the request encodes");
    let body = json_body(&encoded.request);
    let eager = body["tools"]
        .as_array()
        .map(|tools| {
            tools
                .iter()
                .map(|tool| tool.get("eager_input_streaming").cloned())
                .collect()
        })
        .unwrap_or_default();
    let beta = encoded
        .request
        .headers()
        .get("anthropic-beta")
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    (eager, beta)
}

/// A request with Rig tools asks every dialect to stream their input as it
/// is written, as pi does, unary or streamed alike so the tool definitions
/// a prompt cache keys on never change; a provider tool is left as given,
/// and a request without Rig tools asks nothing.
#[test]
fn tool_input_streaming_modes_serde_and_dialects() {
    use crate::providers::anthropic::wire::{
        ANTHROPIC, MINIMAX, MOONSHOT, Messages, ToolInputStreaming, XIAOMIMIMO, ZAI,
    };
    for dialect in [ANTHROPIC, ZAI, MINIMAX, MOONSHOT, XIAOMIMIMO] {
        let wire = AnthropicConfig::with_key(&dialect, "k").completion("some-model");
        for mode in [Mode::Streaming, Mode::Unary] {
            assert_eq!(
                tool_input_streaming_sent(&wire, mode, vec![generic_tool("lookup")]),
                (vec![Some(json!(true)), None], None),
                "{} {mode:?}",
                dialect.name
            );
        }
        assert_eq!(
            tool_input_streaming_sent(&wire, Mode::Streaming, Vec::new()),
            (vec![None], None),
            "{}",
            dialect.name
        );
    }

    let provider = AnthropicConfig::new("k").with_beta("files-api-2025-04-14");
    let beta_only = Some("files-api-2025-04-14".to_owned());
    let both = Some("files-api-2025-04-14,fine-grained-tool-streaming-2025-05-14".to_owned());
    for (setting, mode, with_tool, eager, beta) in [
        (
            ToolInputStreaming::BetaHeader,
            Mode::Streaming,
            true,
            vec![None, None],
            both.clone(),
        ),
        (
            ToolInputStreaming::BetaHeader,
            Mode::Unary,
            true,
            vec![None, None],
            both,
        ),
        (
            ToolInputStreaming::BetaHeader,
            Mode::Streaming,
            false,
            vec![None],
            beta_only.clone(),
        ),
        (
            ToolInputStreaming::Off,
            Mode::Streaming,
            true,
            vec![None, None],
            beta_only,
        ),
    ] {
        let wire = provider
            .completion(CLAUDE_SONNET_4_6)
            .with_tool_input_streaming(setting);
        let tools = if with_tool {
            vec![generic_tool("lookup")]
        } else {
            Vec::new()
        };
        assert_eq!(tool_input_streaming_sent(&wire, mode, tools), (eager, beta));
    }

    // Missing field reloads Eager; names round-trip; duplicate beta flag is sent once.
    let wire = AnthropicConfig::new("k")
        .completion(CLAUDE_SONNET_4_6)
        .with_tool_input_streaming(ToolInputStreaming::Off);
    let mut json = serde_json::to_value(&wire).expect("serializes");
    assert_eq!(json["tool_input_streaming"], json!("off"));
    json.as_object_mut()
        .map(|w| remove_preserving_order(w, "tool_input_streaming"));
    assert_eq!(
        serde_json::from_value::<Messages>(json)
            .expect("reloads")
            .tool_input_streaming,
        ToolInputStreaming::Eager
    );

    for (name, streaming) in [
        ("eager", ToolInputStreaming::Eager),
        ("beta_header", ToolInputStreaming::BetaHeader),
        ("off", ToolInputStreaming::Off),
    ] {
        assert_eq!(
            serde_json::from_value::<ToolInputStreaming>(json!(name)).ok(),
            Some(streaming)
        );
        assert_eq!(serde_json::to_value(streaming).ok(), Some(json!(name)));
        assert!(!format!("{streaming:?}").is_empty());
    }
    for unknown in [json!("fine_grained"), json!(1)] {
        assert!(serde_json::from_value::<ToolInputStreaming>(unknown).is_err());
    }
    let dup = AnthropicConfig::new("k")
        .with_beta("fine-grained-tool-streaming-2025-05-14")
        .completion(CLAUDE_SONNET_4_6)
        .with_tool_input_streaming(ToolInputStreaming::BetaHeader);
    assert_eq!(
        tool_input_streaming_sent(&dup, Mode::Streaming, vec![generic_tool("lookup")]).1,
        Some("fine-grained-tool-streaming-2025-05-14".to_owned())
    );
}

/// Claude forces one named tool at most: a choice of one names it, and a
/// choice of several is an error rather than a silently narrowed choice.
#[test]
fn a_forced_choice_names_one_tool() {
    let name = |name: &str| crate::message::ToolName::new(name).expect("tool name");
    let one = tool_choice(message::ToolChoice::Specific {
        function_names: vec![name("get_weather")],
    })
    .expect("one tool is forced");
    assert_eq!(one, json!({ "type": "tool", "name": "get_weather" }));
    assert!(
        tool_choice(message::ToolChoice::Specific {
            function_names: vec![name("get_weather"), name("get_time")],
        })
        .is_err()
    );
}

/// A request's cache points mark the blocks they end: the final tool, the
/// system prompt, the last block of the n-th turn; beside the markers manual
/// caching places, and within the budget, keeping the points furthest into
/// the request.
#[test]
fn cache_points_mark_tools_system_and_messages() {
    use completion::CachePoint::{Messages, System, Tools};

    let history = |points: Vec<completion::CachePoint>| {
        let mut request = completion_request_with_history(
            vec![
                message::Message::from("a"),
                message::Message::assistant("b"),
                message::Message::from("c"),
            ],
            Some("System prompt".to_owned()),
        )
        .tools(vec![generic_tool("first"), generic_tool("last")]);
        request.cache_points = points;
        request
    };
    let marked = |value: &Value, list: &str| -> Vec<bool> {
        value[list]
            .as_array()
            .unwrap()
            .iter()
            .map(|item| match item.get("content") {
                Some(content) => content
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|block| block.get("cache_control").is_some()),
                None => item.get("cache_control").is_some(),
            })
            .collect()
    };
    for (points, prompt_caching, tools, sys, msgs) in [
        (
            vec![Tools, System, Messages(2)],
            false,
            [false, true],
            true,
            [false, true, false],
        ),
        // A fifth point is one too many: the first in the request goes.
        (
            vec![Messages(3), Tools, System, Messages(1), Messages(2)],
            false,
            [false, false],
            true,
            [true, true, true],
        ),
        // Beside manual caching: the tool, the system prompt, the point, the tail.
        (
            vec![Messages(1)],
            true,
            [false, true],
            true,
            [true, false, true],
        ),
        // No points, no markers of their own.
        (
            Vec::new(),
            false,
            [false, false],
            false,
            [false, false, false],
        ),
    ] {
        let req = history(points);
        let value = if prompt_caching {
            cached_body(req)
        } else {
            body_of(req)
        };
        assert_eq!(marked(&value, "tools"), tools);
        assert_eq!(system_has_cache_control(&value), sys);
        assert_eq!(marked(&value, "messages"), msgs);
    }
}

/// A cache point never marks a block twice, skips a turn of thinking
/// alone, and places nothing once explicit tool markers spend the budget.
#[test]
fn a_cache_point_respects_markers_thinking_and_the_budget() {
    let markers = |value: &Value| value.to_string().matches("cache_control").count();
    // Manual caching already marked the system prompt the point ends at.
    let mut request = completion_request_with_history(
        vec![message::Message::from("a")],
        Some("System prompt".to_owned()),
    );
    request.cache_points = vec![completion::CachePoint::System];
    let value = cached_body(request);
    assert!(system_has_cache_control(&value) && last_message_has_cache_control(&value));
    assert_eq!(markers(&value), 2);

    // The point's last turn is thinking alone, which takes no marker.
    let thinking = json!({"type": "thinking", "thinking": "hm", "signature": "sig-1"});
    let wire = AnthropicConfig::new("test-key").completion(CLAUDE_SONNET_4_6);
    let reply =
        json!({"model": CLAUDE_SONNET_4_6, "stop_reason": "end_turn", "content": [thinking]});
    let thought = folded_turn(&wire, &hello_request(), reply);
    let mut request = completion_request_with_history(
        vec![
            message::Message::from("a"),
            message::Message::Assistant(thought),
            message::Message::from("c"),
        ],
        None,
    );
    request.cache_points = vec![completion::CachePoint::Messages(2)];
    let value = body_of(request);
    assert_eq!(value["messages"][1]["content"][0]["type"], "thinking");
    assert_eq!(markers(&value), 0);

    // Four explicit tool markers leave none for the point.
    let mut request =
        completion_request_with_tools(Vec::new(), Some(json!({"tools": cached_tools(4)})));
    request.cache_points = vec![completion::CachePoint::Messages(1)];
    let value = body_of(request);
    assert!(!system_has_cache_control(&value) && !last_message_has_cache_control(&value));
    assert_eq!(markers(&value), 4);
}

/// A repeated cache point marks its block once, a point past the history
/// marks nothing, and a tools point with only deferred tools has no tool
/// to mark.
#[test]
fn repeated_missing_and_deferred_cache_points_mark_nothing_more() {
    use completion::CachePoint::{Messages, Tools};

    let deferred = json!({"name": "later", "description": "d",
        "input_schema": {"type": "object"}, "defer_loading": true});
    let mut request = completion_request_with_tools(Vec::new(), Some(json!({"tools": [deferred]})));
    request.cache_points = vec![Messages(1), Tools, Messages(9), Messages(1)];
    let value = body_of(request);
    assert_eq!(value["tools"][0]["defer_loading"], true);
    assert!(value["tools"][0].get("cache_control").is_none());
    assert!(last_message_has_cache_control(&value));
    assert_eq!(value.to_string().matches("cache_control").count(), 1);
}

/// A message cache point ends the same messages after the history is
/// adapted: a point after a reply's results marks the last result, not the
/// steering text the wire joins it with, and a turn dropped before the
/// point does not push it past the end.
#[test]
fn a_message_cache_point_follows_its_messages_through_adapting() {
    let lookup = || message::ToolName::new("lookup").expect("tool name");
    let body = |chat_history: Vec<message::Message>, turns: usize| {
        let mut request =
            completion_request_with_history(chat_history, None).tools(vec![generic_tool("lookup")]);
        request.cache_points = vec![completion::CachePoint::Messages(turns)];
        body_of(request)
    };
    let value = body(
        vec![
            message::Message::user("Look it up."),
            message::Message::Assistant(message::AssistantMessage::new(vec![
                message::AssistantContent::tool_call("toolu_1", lookup(), json!({})),
            ])),
            message::Message::tool_result(message::CallId::from_wire("toolu_1"), lookup(), "ok"),
            message::Message::user("Also check the docs."),
        ],
        3,
    );
    assert_eq!(
        message_marks(&value),
        [vec![false], vec![false], vec![true, false]],
        "{value:#}"
    );

    let failed = message::AssistantMessage {
        stop: Some(message::StopReason::Error("refused".into())),
        ..message::AssistantMessage::new(vec![message::AssistantContent::text("x")])
    };
    let value = body(
        vec![
            message::Message::user("a"),
            message::Message::Assistant(failed),
            message::Message::user("b"),
            message::Message::assistant("c"),
            message::Message::user("d"),
        ],
        4,
    );
    assert_eq!(
        message_marks(&value),
        [vec![false, false], vec![true], vec![false]],
        "{value:#}"
    );
}

/// A point within a message marks the last block of its items, in an
/// assistant turn as in a user message; items that send no block end the
/// point at the turn before, and a point past the last turn marks nothing.
#[test]
fn a_cache_point_within_a_message_marks_the_last_block_of_its_items() {
    use completion::CachePoint::Within;
    use message::{AssistantContent, AssistantMessage, Message, UserContent};

    let wire = AnthropicConfig::new("test-key").completion(CLAUDE_SONNET_4_6);
    let marks = |message: usize, items: usize| -> Vec<Vec<bool>> {
        let mut request = completion_request_with_history(
            vec![
                Message::user("a"),
                Message::Assistant(AssistantMessage::new(vec![
                    AssistantContent::text("b1"),
                    AssistantContent::text("b2"),
                ])),
                Message::User {
                    content: vec![UserContent::text("c1"), UserContent::text("c2")],
                },
            ],
            None,
        );
        request.cache_points = vec![Within { message, items }];
        let value = serde_json::to_value(body(&wire, &request, Mode::Unary).unwrap()).unwrap();
        message_marks(&value)
    };

    for (message, items, expected) in [
        (1, 1, [vec![false], vec![true, false], vec![false, false]]),
        (2, 1, [vec![false], vec![false, false], vec![true, false]]),
        (2, 0, [vec![false], vec![false, true], vec![false, false]]),
        (3, 1, [vec![false], vec![false, false], vec![false, false]]),
    ] {
        assert_eq!(marks(message, items), expected);
    }
}
