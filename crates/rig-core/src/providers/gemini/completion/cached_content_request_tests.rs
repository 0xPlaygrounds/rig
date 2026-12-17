use serde_json::{Map, Value, json};

use super::{GenerateContent, request_body, with_cached_content};
use crate::completion::{CompletionRequest, ToolDefinition};
use crate::error::EncodeError;
use crate::message::{Message, ToolChoice, ToolName, UserContent};
use crate::providers::gemini::GeminiConfig;

const MODEL: &str = "gemini-2.5-flash";
const HANDLE: &str = "cachedContents/abc123";

/// The body `request` sends to [`MODEL`] on the REST wire.
fn body_of(request: CompletionRequest) -> Result<Map<String, Value>, EncodeError> {
    let body = request_body(
        &request,
        &GenerateContent::new(GeminiConfig::new("k"), MODEL),
        MODEL,
        None,
        |_| {},
    )?;
    Ok(body.deserialize()?)
}

fn build(
    preamble: Option<&str>,
    tools: bool,
    tool_choice: bool,
    additional: Option<Value>,
) -> Result<Map<String, Value>, EncodeError> {
    let tool_defs = if tools {
        vec![ToolDefinition {
            name: ToolName::new("probe").expect("tool name"),
            description: "probe".to_owned(),
            parameters: json!({"type": "object", "properties": {}}),
            annotations: Default::default(),
            strict: None,
            provenance: None,
        }]
    } else {
        vec![]
    };
    let messages: Vec<Message> = preamble
        .map(Message::system)
        .into_iter()
        .chain([Message::User {
            content: vec![UserContent::text("hi")],
        }])
        .collect();
    let mut request = CompletionRequest::from(messages)
        .tools(tool_defs)
        .additional_params(additional);
    if tool_choice {
        request = request.tool_choice(ToolChoice::Auto);
    }
    body_of(request)
}

#[test]
fn every_combination_of_owned_fields_is_classified() {
    const MATRIX_HANDLE: &str = "cachedContents/matrix";
    let mut checked = 0usize;
    for system in [false, true] {
        for tools in [false, true] {
            for tool_choice in [false, true] {
                let mut request =
                    build(system.then_some("you are terse"), tools, tool_choice, None)
                        .expect("request should build");
                let outcome = with_cached_content(&mut request, MATRIX_HANDLE);
                let label = format!("system={system} tools={tools} tool_choice={tool_choice}");
                if !system && !tools && !tool_choice {
                    outcome.unwrap_or_else(|e| panic!("{label}: clean request must accept: {e}"));
                    assert_eq!(
                        request.get("cachedContent").and_then(Value::as_str),
                        Some(MATRIX_HANDLE),
                        "{label}"
                    );
                } else {
                    let Err(error) = outcome else {
                        panic!("{label}: the cache owns these fields, so this must be refused");
                    };
                    let message = error.to_string();
                    let clause = message
                        .split_once(". The cached content")
                        .map_or(message.as_str(), |(h, _)| h);
                    if system {
                        assert!(clause.contains("system instruction"), "{label}: {message}");
                    }
                    assert_eq!(clause.contains("tools"), tools, "{label}: {message}");
                    if tool_choice {
                        assert!(clause.contains("tool choice"), "{label}: {message}");
                    }
                    assert!(message.contains(MATRIX_HANDLE), "{label}: {message}");
                }
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 8, "the matrix should be exhaustive");
}

#[test]
fn handle_syntax_is_validated() {
    for (handle, accepted) in [
        ("cachedContents/abc123", true),
        ("cachedContents/", true),
        ("abc123", false),
        ("", false),
        ("cachedcontents/abc", false),
        ("/cachedContents/abc", false),
        ("models/abc", false),
        (" cachedContents/abc", false),
    ] {
        let mut request = build(None, false, false, None).expect("request should build");
        assert_eq!(
            with_cached_content(&mut request, handle).is_ok(),
            accepted,
            "handle {handle:?}"
        );
    }
}

#[test]
fn a_bad_handle_or_a_conflict_is_rejected_before_the_request_goes_out() {
    let cases: [(&str, Option<&str>, bool, &str, &[&str]); 3] = [
        (
            "a bare id is not a handle",
            None,
            false,
            "abc123",
            &["cachedContents/<id>"],
        ),
        (
            "a system instruction conflicts",
            Some("you are a helpful assistant"),
            false,
            HANDLE,
            &["system instruction", HANDLE],
        ),
        (
            "tools conflict with cached content",
            None,
            true,
            HANDLE,
            &["tools"],
        ),
    ];
    for (case, preamble, tools, handle, expected) in cases {
        let mut request = build(preamble, tools, false, None).expect("request should build");
        let Err(error) = with_cached_content(&mut request, handle) else {
            panic!("{case}: the request was accepted");
        };
        let message = error.to_string();
        for fragment in expected {
            assert!(message.contains(fragment), "{case}: {message}");
        }
    }
}

#[test]
fn the_tools_conflict_says_a_cached_tool_set_is_declarations_only() {
    let mut with_tools = build(None, true, false, None).expect("builds");
    let tools_msg = with_cached_content(&mut with_tools, HANDLE)
        .expect_err("tools conflict with cached content")
        .to_string();
    assert!(
        tools_msg.contains("declarations only") && tools_msg.contains("GenerateContent"),
        "{tools_msg}"
    );

    let mut with_preamble = build(Some("you are terse"), false, false, None).expect("builds");
    let preamble_msg = with_cached_content(&mut with_preamble, HANDLE)
        .expect_err("a system instruction conflicts with cached content")
        .to_string();
    assert!(
        !preamble_msg.contains("declarations only"),
        "{preamble_msg}"
    );
}

#[test]
fn a_provider_hosted_tool_conflicts_without_the_function_declaration_caveat() {
    for (label, tools) in [
        ("codeExecution", json!([{"codeExecution": {}}])),
        ("googleSearch", json!([{"googleSearch": {}}])),
        (
            "an empty functionDeclarations list",
            json!([{"functionDeclarations": []}]),
        ),
    ] {
        let mut request =
            build(None, false, false, Some(json!({ "tools": tools }))).expect("builds");
        let message = with_cached_content(&mut request, HANDLE)
            .expect_err("tools conflict")
            .to_string();
        assert!(message.contains("also set tools"), "{label}: {message}");
        assert!(!message.contains("declarations only"), "{label}: {message}");
    }
}

#[test]
fn a_smuggled_function_declaration_still_earns_the_caveat() {
    let mut request = build(
        None,
        false,
        false,
        Some(json!({ "tools": [{"functionDeclarations": [{"name": "probe", "description": "probe"}]}] })),
    )
    .expect("builds");
    let message = with_cached_content(&mut request, HANDLE)
        .expect_err("tools conflict")
        .to_string();
    assert!(message.contains("declarations only"), "{message}");
}

#[test]
fn a_handle_set_only_through_additional_params_is_still_validated() {
    let message = build(
        Some("you are terse"),
        false,
        false,
        Some(json!({"cachedContent": "cachedContents/smuggled"})),
    )
    .expect_err("a preamble alongside a cache handle must be refused")
    .to_string();
    assert!(
        message.contains("system instruction") && message.contains("cachedContents/smuggled"),
        "{message}"
    );
}

#[test]
fn setting_the_handle_twice_with_different_values_is_refused() {
    let mut request = build(
        None,
        false,
        false,
        Some(json!({"cachedContent": "cachedContents/from_params"})),
    )
    .expect("a clean request should build");
    let message = with_cached_content(&mut request, "cachedContents/from_builder")
        .expect_err("two different handles cannot both win")
        .to_string();
    assert!(
        message.contains("from_params") && message.contains("from_builder"),
        "{message}"
    );
}

#[test]
fn a_non_string_handle_in_additional_params_is_refused() {
    let message = build(None, false, false, Some(json!({"cachedContent": 42})))
        .expect_err("a numeric handle should be refused")
        .to_string();
    assert!(message.contains("should be a string"), "{message}");
}

#[test]
fn setting_a_field_twice_is_refused_rather_than_resolved_by_serialization_order() {
    let message = build(
        Some("you are terse"),
        false,
        false,
        Some(json!({ "systemInstruction": {"parts": [{"text": "you are verbose"}], "role": "model"} })),
    )
    .expect_err("a preamble and a smuggled system instruction are two answers")
    .to_string();
    assert!(
        message.contains("set the system instruction twice"),
        "{message}"
    );

    let message = build(
        None,
        false,
        true,
        Some(json!({ "toolConfig": {"functionCallingConfig": {"mode": "ANY"}} })),
    )
    .expect_err("a tool_choice and a smuggled toolConfig are two answers")
    .to_string();
    assert!(message.contains("set the tool choice twice"), "{message}");
}

#[test]
fn the_protos_own_spelling_of_the_handle_is_validated_too() {
    for (preamble, params, expected) in [
        (
            Some("you are terse"),
            json!({"cached_content": HANDLE}),
            "a system instruction",
        ),
        (
            None,
            json!({"cached_content": "abc123"}),
            "cachedContents/<id>",
        ),
        (
            None,
            json!({"cached_content": 7}),
            "additional_params.cached_content",
        ),
        (
            None,
            json!({"cachedContent": "cachedContents/one", "cached_content": "cachedContents/two"}),
            "twice",
        ),
    ] {
        let message = build(preamble, false, false, Some(params))
            .expect_err("invalid proto handle must fail")
            .to_string();
        assert!(message.contains(expected), "{message}");
    }

    let request = build(
        None,
        false,
        false,
        Some(json!({"cached_content": "cachedContents/ok"})),
    )
    .expect("a well-formed handle is accepted under the proto spelling");
    assert_eq!(
        request.get("cachedContent").and_then(Value::as_str),
        Some("cachedContents/ok")
    );
}

#[test]
fn a_hand_built_request_conflicts_on_tools_left_in_additional_params() {
    for (label, tools, wants_caveat) in [
        (
            "function declarations",
            json!([{"functionDeclarations": [{"name": "f", "description": "d"}]}]),
            true,
        ),
        (
            "proto function declarations",
            json!([{"function_declarations": [{"name": "f", "description": "d"}]}]),
            true,
        ),
        (
            "a provider-hosted tool",
            json!([{"codeExecution": {}}]),
            false,
        ),
    ] {
        let mut request = Map::from_iter([
            ("contents".to_owned(), json!([])),
            ("tools".to_owned(), tools),
        ]);
        let message = with_cached_content(&mut request, HANDLE)
            .expect_err("tools conflict with a handle")
            .to_string();
        assert!(message.contains("also set tools"), "{label}: {message}");
        assert_eq!(
            message.contains("declarations only"),
            wants_caveat,
            "{label}: {message}"
        );
    }
}
