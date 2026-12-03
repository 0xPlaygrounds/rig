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

    let raw = json!({
        "title": "AnswerWithMetadata",
        "type": "object",
        "properties": {
            "answer": { "type": "string" },
            "metadata": {}
        },
        "required": ["answer"]
    });
    let schema = schemars::Schema::try_from(raw);
    assert!(schema.is_ok(), "schema parses");
    let Ok(schema) = schema else {
        return;
    };
    let expected = json!({
        "title": "AnswerWithMetadata",
        "type": "object",
        "properties": {
            "answer": { "type": "string" },
            "metadata": {}
        },
        "required": ["answer", "metadata"],
        "additionalProperties": false
    });
    let request = || CompletionRequest::new("hi").output_schema(schema.clone());

    let chat = OpenAIConfig::new("sk-test")
        .chat("gpt-4o-mini")
        .encode(request(), Mode::Unary);
    assert!(chat.is_ok(), "OpenAI Chat structured output encodes");
    if let Ok(encoded) = chat {
        let body = crate::test_utils::json_body(&encoded.request);
        assert_eq!(
            body.pointer("/response_format/json_schema/schema"),
            Some(&expected)
        );
    }

    let responses = OpenAIConfig::new("sk-test")
        .responses("gpt-4o-mini")
        .encode(request(), Mode::Unary);
    assert!(
        responses.is_ok(),
        "OpenAI Responses structured output encodes"
    );
    if let Ok(encoded) = responses {
        let body = crate::test_utils::json_body(&encoded.request);
        assert_eq!(body.pointer("/text/format/schema"), Some(&expected));
    }

    let anthropic = AnthropicConfig::new("sk-test")
        .completion(CLAUDE_SONNET_4_6)
        .encode(request(), Mode::Unary);
    assert!(anthropic.is_ok(), "Anthropic structured output encodes");
    if let Ok(encoded) = anthropic {
        let body = crate::test_utils::json_body(&encoded.request);
        assert_eq!(
            body.pointer("/output_config/format/schema"),
            Some(&expected)
        );
    }

    // Explicit `additionalProperties: true` with an optional untyped field
    // also keeps that field and marks it required, matching `main`.
    let open = json!({
        "title": "OpenPayload",
        "type": "object",
        "properties": {
            "id": { "type": "string" },
            "payload": {}
        },
        "required": ["id"],
        "additionalProperties": true
    });
    let open_schema = schemars::Schema::try_from(open);
    assert!(open_schema.is_ok(), "open schema parses");
    let Ok(open_schema) = open_schema else {
        return;
    };
    let (_, sanitized_open) = super::structured_output_schema(open_schema);
    assert_eq!(
        sanitized_open,
        json!({
            "title": "OpenPayload",
            "type": "object",
            "properties": {
                "id": { "type": "string" },
                "payload": {}
            },
            "required": ["id", "payload"],
            "additionalProperties": true
        })
    );
}
