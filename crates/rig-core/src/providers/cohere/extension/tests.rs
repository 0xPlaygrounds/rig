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

fn leaves(value: &Value, at: &str, out: &mut BTreeSet<String>) {
    match value {
        Value::Object(fields) if !fields.is_empty() => {
            for (k, v) in fields {
                leaves(v, &format!("{at}/{k}"), out);
            }
        }
        _ => {
            out.insert(at.to_owned());
        }
    }
}

#[test]
fn typed_options_route_between_native_and_compatibility_and_respect_raw() {
    let (path, body) = sent(&native_wire(), with(every_field()));
    assert_eq!(path, "/v2/chat");
    assert_eq!(body["frequency_penalty"], json!(0.25));
    assert_eq!(body["presence_penalty"], json!(0.5));
    assert_eq!(body["citation_options"], json!({"mode": "FAST"}));
    assert_eq!(body["safety_mode"], json!("STRICT"));
    assert_eq!(body["priority"], json!(3));
    assert_eq!(body["k"], json!(40));
    assert!(body.get("top_k").is_none(), "{body}");
    assert_eq!(body["logprobs"], json!(true));

    let (path, body) = sent(&compatibility_wire(), with(every_field()));
    assert_eq!(path, "/compatibility/v1/chat/completions");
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

    let mut req = with(
        ProviderOptions::new()
            .set(TOP_K, 7)
            .set(FREQUENCY_PENALTY, 0.1),
    );
    req.additional_params = Some(json!({"k": 3, "frequency_penalty": 0.9}));
    let (_, body) = sent(&native_wire(), req);
    assert_eq!(body["k"], json!(3));
    assert_eq!(body["frequency_penalty"], json!(0.9));
}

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
            .is_some_and(|e| e.contains_key(SHARED))
    );
    let docs = vec![Document {
        id: "harbor-1".to_owned(),
        text: "Beacon amber-73 is at Dock Seven.".to_owned(),
        additional_props: HashMap::new(),
    }];
    for native_api in [true, false] {
        for reasoning in [Reasoning::Off, Reasoning::Budget { tokens: 2048 }] {
            let mut req = CompletionRequest::new("q")
                .reasoning(reasoning)
                .top_p(0.5)
                .seed(1)
                .stop(["END"])
                .parallel_tool_calls(true)
                .on_unsupported(OnUnsupported::Ignore)
                .preamble("be brief".to_owned());
            req.temperature = Some(0.5);
            req.max_tokens = Some(4096);
            req.documents = docs.clone();
            req.tools = vec![
                ToolDefinition::new(
                    ToolName::new("lookup").expect("name"),
                    "a tool",
                    json!({"type": "object"}),
                )
                .into(),
            ];
            req.tool_choice = Some(ToolChoice::Required);
            req.output_schema = Some(schemars::json_schema!({"type": "object"}).into());
            let (_, body) = if native_api {
                sent(&native_wire(), req)
            } else {
                sent(&compatibility_wire(), req)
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
    let r = raw_reply("cohere.chat", CohereExt::PROVIDER, raw);
    assert_eq!(extra_of(&r, reply::ID).as_deref(), Some("r-1"));
    assert_eq!(
        extra_of(&r, reply::FINISH_REASON).as_deref(),
        Some("TOOL_CALL")
    );
    assert_eq!(
        extra_of(&r, reply::TOOL_PLAN).as_deref(),
        Some("I will look it up.")
    );
    assert_eq!(
        extra_of(&r, reply::BILLED_UNITS),
        Some(BilledUnits {
            input_tokens: Some(12.0),
            output_tokens: Some(4.0),
            search_units: Some(1.0),
            classifications: None,
        })
    );
    assert_eq!(
        extra_of(&r, reply::TOKENS),
        Some(Tokens {
            input_tokens: Some(300.0),
            output_tokens: Some(9.0)
        })
    );
    assert_eq!(extra_of(&r, reply::CACHED_TOKENS), Some(128.0));
    assert_eq!(
        extra_of(&r, reply::LOGPROBS),
        Some(vec![Logprob {
            token_ids: vec![1, 2],
            text: Some("Hi".to_owned()),
            logprobs: vec![-0.1, -0.2],
        }])
    );
    let bad = raw_reply(
        "cohere.chat",
        CohereExt::PROVIDER,
        json!({"id": 7, "logprobs": []}),
    );
    assert!(bad.extra(reply::ID).is_err());
    assert_eq!(extra_of(&bad, reply::LOGPROBS), None);
}
