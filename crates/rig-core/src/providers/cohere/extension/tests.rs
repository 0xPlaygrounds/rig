use std::collections::{BTreeSet, HashMap};

use serde_json::{Value, json};

use super::*;
use crate::completion::{
    CompletionRequest, Document, OnUnsupported, ProviderOptions, Reasoning, SHARED, ToolDefinition,
};
use crate::message::{ToolChoice, ToolName};
use crate::operation::Completion;
use crate::providers::cohere::{CohereConfig, NativeChat};
use crate::providers::openai::wire::Chat;
use crate::test_utils::json_body;
use crate::test_utils::provider_extensions::{extra_of, raw_reply};
use crate::wire::{Encoded, Mode, Operation, Wire};

const MODEL: &str = "command-a-03-2025";

fn native_wire() -> NativeChat {
    CohereConfig::new("key").native_completion(MODEL)
}

fn compatibility_wire() -> Chat {
    CohereConfig::new("key").completion(MODEL)
}

fn every_field() -> ProviderOptions {
    ProviderOptions::new()
        .set(FREQUENCY_PENALTY, 0.25)
        .set(PRESENCE_PENALTY, 0.5)
        .set(CITATION_MODE, CitationMode::Fast)
        .set(SAFETY_MODE, SafetyMode::Strict)
        .set(PRIORITY, 3)
        .set(TOP_K, 40)
        .set(LOGPROBS, true)
}

fn with(options: ProviderOptions) -> CompletionRequest {
    CompletionRequest::new("q").provider_options(options)
}

/// The path and body `wire` sends for `request`, prepared as the driver
/// prepares it.
fn sent<W: Wire<Op = Completion, Payload = Encoded>>(
    wire: &W,
    request: CompletionRequest,
) -> (String, Value) {
    let request = Completion::prepare(request, &wire.describe()).expect("the request prepares");
    let encoded = wire
        .encode(request, Mode::Unary)
        .expect("the request encodes");
    (
        encoded.request.uri().path().to_owned(),
        json_body(&encoded.request),
    )
}

fn native(options: ProviderOptions) -> Value {
    let (path, body) = sent(&native_wire(), with(options));
    assert_eq!(path, "/v2/chat");
    body
}

fn compatibility(options: ProviderOptions) -> Value {
    let (path, body) = sent(&compatibility_wire(), with(options));
    assert_eq!(path, "/compatibility/v1/chat/completions");
    body
}

fn documents() -> Vec<Document> {
    vec![Document {
        id: "harbor-1".to_owned(),
        text: "Beacon amber-73 is at Dock Seven.".to_owned(),
        additional_props: HashMap::new(),
    }]
}

#[test]
fn every_key_lands_on_the_native_api() {
    let body = native(every_field());
    assert_eq!(body["frequency_penalty"], json!(0.25));
    assert_eq!(body["presence_penalty"], json!(0.5));
    assert_eq!(body["citation_options"], json!({"mode": "FAST"}));
    assert_eq!(body["safety_mode"], json!("STRICT"));
    assert_eq!(body["priority"], json!(3));
    assert_eq!(body["k"], json!(40));
    assert!(body.get("top_k").is_none(), "{body}");
    assert_eq!(body["logprobs"], json!(true));
}

/// The native section is skipped on a request the Compatibility API takes,
/// with no error.
#[test]
fn the_native_section_goes_only_to_the_native_api() {
    let body = compatibility(every_field());
    for key in [
        "citation_options",
        "safety_mode",
        "priority",
        "k",
        "logprobs",
    ] {
        assert!(body.get(key).is_none(), "{key}: {body}");
    }
    assert_eq!(body["presence_penalty"], json!(0.5));
    assert_eq!(body["frequency_penalty"], json!(0.25));
}

#[test]
fn raw_beats_typed() {
    let mut request = with(
        ProviderOptions::new()
            .set(TOP_K, 7)
            .set(FREQUENCY_PENALTY, 0.1),
    );
    request.additional_params = Some(json!({"k": 3, "frequency_penalty": 0.9}));
    let (_, body) = sent(&native_wire(), request);
    assert_eq!(body["k"], json!(3));
    assert_eq!(body["frequency_penalty"], json!(0.9));
}

/// Every JSON pointer to a leaf of `value`, an empty object being a leaf.
fn leaves(value: &Value, at: &str, out: &mut BTreeSet<String>) {
    match value {
        Value::Object(fields) if !fields.is_empty() => {
            for (key, field) in fields {
                leaves(field, &format!("{at}/{key}"), out);
            }
        }
        _ => {
            out.insert(at.to_owned());
        }
    }
}

/// No field writes a leaf that a mapped option or the request's own fields
/// write, or a leaf above or below one, on either API.
#[test]
fn no_field_writes_a_reserved_leaf() {
    let options = every_field();
    let mut provider = BTreeSet::new();
    for section in options.get::<CohereExt>().expect("an entry").values() {
        leaves(section, "", &mut provider);
    }
    assert!(
        options
            .get::<CohereExt>()
            .is_some_and(|entry| entry.contains_key(SHARED))
    );
    for native_api in [true, false] {
        for reasoning in [Reasoning::Off, Reasoning::Budget { tokens: 2048 }] {
            let mut request = CompletionRequest::new("q")
                .reasoning(reasoning)
                .top_p(0.5)
                .seed(1)
                .stop(["END"])
                .parallel_tool_calls(true)
                .on_unsupported(OnUnsupported::Ignore)
                .preamble("be brief".to_owned());
            request.temperature = Some(0.5);
            request.max_tokens = Some(4096);
            request.documents = documents();
            request.tools = vec![
                ToolDefinition::new(
                    ToolName::new("lookup").expect("a tool name"),
                    "a tool",
                    json!({"type": "object"}),
                )
                .into(),
            ];
            request.tool_choice = Some(ToolChoice::Required);
            request.output_schema = Some(schemars::json_schema!({"type": "object"}).into());
            let (_, body) = if native_api {
                sent(&native_wire(), request)
            } else {
                sent(&compatibility_wire(), request)
            };
            let mut owned = BTreeSet::new();
            leaves(&body, "", &mut owned);
            for leaf in &provider {
                for reserved in &owned {
                    assert!(
                        !(leaf == reserved
                            || leaf.starts_with(&format!("{reserved}/"))
                            || reserved.starts_with(&format!("{leaf}/"))),
                        "native {native_api}: {leaf} meets {reserved}"
                    );
                }
            }
        }
    }
}

/// Not a cassette test: no unary Cohere recording carries a tool plan or
/// log probabilities, so this native reply is built here. The recorded
/// fields are read in the `cohere` cassette target.
#[test]
fn extras_read_the_tool_plan_and_logprobs_of_a_native_reply() {
    let raw = json!({
        "id": "r-1",
        "finish_reason": "TOOL_CALL",
        "message": {"role": "assistant", "tool_plan": "I will look it up.", "tool_calls": []},
        "usage": {
            "billed_units": {"input_tokens": 12, "output_tokens": 4, "search_units": 1},
            "tokens": {"input_tokens": 300, "output_tokens": 9},
            "cached_tokens": 128
        },
        "logprobs": [{"token_ids": [1, 2], "text": "Hi", "logprobs": [-0.1, -0.2]}]
    });
    let reply = raw_reply("cohere.chat", CohereExt::PROVIDER, raw);
    assert_eq!(extra_of(&reply, reply::ID).as_deref(), Some("r-1"));
    assert_eq!(
        extra_of(&reply, reply::FINISH_REASON).as_deref(),
        Some("TOOL_CALL")
    );
    assert_eq!(
        extra_of(&reply, reply::TOOL_PLAN).as_deref(),
        Some("I will look it up.")
    );
    assert_eq!(
        extra_of(&reply, reply::BILLED_UNITS),
        Some(BilledUnits {
            input_tokens: Some(12.0),
            output_tokens: Some(4.0),
            search_units: Some(1.0),
            classifications: None,
        })
    );
    assert_eq!(
        extra_of(&reply, reply::TOKENS),
        Some(Tokens {
            input_tokens: Some(300.0),
            output_tokens: Some(9.0),
        })
    );
    assert_eq!(extra_of(&reply, reply::CACHED_TOKENS), Some(128.0));
    assert_eq!(
        extra_of(&reply, reply::LOGPROBS),
        Some(vec![Logprob {
            token_ids: vec![1, 2],
            text: Some("Hi".to_owned()),
            logprobs: vec![-0.1, -0.2],
        }])
    );
    let mistyped = raw_reply(
        "cohere.chat",
        CohereExt::PROVIDER,
        json!({"id": 7, "logprobs": []}),
    );
    assert!(mistyped.extra(reply::ID).is_err());
    assert_eq!(extra_of(&mistyped, reply::LOGPROBS), None);
}
