use super::sanitize_schema;
use serde_json::json;

#[test]
fn test_sanitize_strips_ref_sibling_keywords() {
    let mut schema = json!({
        "type": "object",
        "properties": {
            "location": {
                "$ref": "#/$defs/Location",
                "description": "The user's location"
            }
        },
        "$defs": {
            "Location": {
                "type": "object",
                "properties": {
                    "city": { "type": "string" },
                    "state": { "type": "string" }
                }
            }
        }
    });

    sanitize_schema(&mut schema);

    // $ref node should only contain "$ref", no "description"
    let location = &schema["properties"]["location"];
    assert_eq!(location, &json!({ "$ref": "#/$defs/Location" }));

    // The referenced $def should still be fully sanitized
    let location_def = &schema["$defs"]["Location"];
    assert_eq!(location_def["additionalProperties"], json!(false));
    assert!(location_def["required"].as_array().is_some());
}

#[test]
fn test_sanitize_adds_additional_properties_false() {
    let mut schema = json!({
        "type": "object",
        "properties": {
            "name": { "type": "string" }
        }
    });

    sanitize_schema(&mut schema);

    assert_eq!(schema["additionalProperties"], json!(false));
}

#[test]
fn test_sanitize_marks_all_properties_required() {
    let mut schema = json!({
        "type": "object",
        "properties": {
            "a": { "type": "string" },
            "b": { "type": "number" }
        }
    });

    sanitize_schema(&mut schema);

    let required = schema["required"].as_array().unwrap();
    assert!(required.contains(&json!("a")));
    assert!(required.contains(&json!("b")));
    assert_eq!(required.len(), 2);
}

#[test]
fn test_sanitize_converts_one_of_to_any_of() {
    let mut schema = json!({
        "oneOf": [
            { "type": "string" },
            { "type": "number" }
        ]
    });

    sanitize_schema(&mut schema);

    assert!(schema.get("oneOf").is_none());
    assert!(schema["anyOf"].as_array().is_some());
}

#[test]
fn test_sanitize_recurses_into_nested_objects() {
    let mut schema = json!({
        "type": "object",
        "properties": {
            "inner": {
                "type": "object",
                "properties": {
                    "value": { "type": "string" }
                }
            }
        }
    });

    sanitize_schema(&mut schema);

    assert_eq!(
        schema["properties"]["inner"]["additionalProperties"],
        json!(false)
    );
    let inner_required = schema["properties"]["inner"]["required"]
        .as_array()
        .unwrap();
    assert!(inner_required.contains(&json!("value")));
}

#[test]
fn structured_output_keeps_optional_untyped_field() {
    use crate::completion::CompletionRequest;
    use crate::providers::anthropic::{CLAUDE_SONNET_4_6, wire::AnthropicConfig};
    use crate::providers::openai::OpenAIConfig;
    use crate::wire::{Mode, Wire};

    let schema = schemars::Schema::try_from(json!({"title": "AnswerWithMetadata", "type": "object", "properties": {"answer": {"type": "string"}, "metadata": {}}, "required": ["answer"]}))
        .expect("schema parses");
    let expected = json!({"title": "AnswerWithMetadata", "type": "object", "properties": {"answer": {"type": "string"}, "metadata": {}}, "required": ["answer", "metadata"], "additionalProperties": false});
    let req = || CompletionRequest::new("hi").output_schema(schema.clone());
    let m = Mode::Unary;
    let openai = OpenAIConfig::new("sk-test");
    let ant = AnthropicConfig::new("sk-test");
    let chat = openai.chat("gpt-4o-mini").encode(req(), m);
    let resp = openai.responses("gpt-4o-mini").encode(req(), m);
    let claude = ant.completion(CLAUDE_SONNET_4_6).encode(req(), m);
    for (name, encoded, ptr) in [
        ("openai_chat", chat, "/response_format/json_schema/schema"),
        ("openai_responses", resp, "/text/format/schema"),
        ("anthropic", claude, "/output_config/format/schema"),
    ] {
        let body = crate::test_utils::json_body(&encoded.expect(name).request);
        assert_eq!(body.pointer(ptr), Some(&expected), "{name}");
    }
}
