use std::collections::BTreeSet;

use serde_json::{Value, json};

use super::*;
use crate::completion::{
    CompletionRequest, Effort, OnUnsupported, ProviderOptions, Reasoning, ToolDefinition,
};
use crate::message::ToolName;
use crate::operation::Completion;
use crate::providers::ollama::OllamaConfig;
use crate::test_utils::json_body;
use crate::test_utils::provider_extensions::{extra_of, raw_reply};
use crate::wire::{Encoded, Mode, Operation, Wire};

const MODEL: &str = "qwen3:8b";

fn every_field() -> ProviderOptions {
    ProviderOptions::new()
        .set(KEEP_ALIVE, KeepAlive::duration("5m"))
        .set(NUM_CTX, 4096)
        .set(NUM_KEEP, 4)
        .set(TOP_K, 20)
        .set(MIN_P, 0.05)
        .set(REPEAT_PENALTY, 1.1)
        .set(REPEAT_LAST_N, -1)
        .set(NUM_GPU, 10)
        .set(NUM_THREAD, 8)
        .set(LOGPROBS, true)
        .set(TOP_LOGPROBS, 2)
}

fn with(options: ProviderOptions) -> CompletionRequest {
    CompletionRequest::new("q").provider_options(options)
}

fn sent<W: Wire<Op = Completion, Payload = Encoded>>(
    wire: &W,
    request: CompletionRequest,
) -> Value {
    let request = Completion::prepare(request, &wire.describe()).expect("the request prepares");
    json_body(&wire.encode(request, Mode::Unary).expect("encodes").request)
}

fn native(request: CompletionRequest) -> Value {
    sent(&OllamaConfig::new().native_completion(MODEL), request)
}

fn v1(request: CompletionRequest) -> Value {
    sent(&OllamaConfig::new().completion(MODEL), request)
}

fn answers<W>(wire: &W, request: &CompletionRequest) -> (Option<String>, Value, Vec<String>)
where
    W: Wire<Op = Completion, Payload = Encoded> + Clone,
    crate::test_utils::RecordingHttpClient: crate::driver::Transport<W>,
{
    use crate::completion::CheckError;
    let refused = Completion::prepare(request.clone(), &wire.describe())
        .err()
        .and_then(|e| match e {
            crate::error::ProviderError::UnsupportedOption(r) => Some(r.option.into_owned()),
            _ => None,
        });
    let ignored = request.clone().on_unsupported(OnUnsupported::Ignore);
    let model = crate::driver::Model::new(
        wire.clone(),
        crate::test_utils::RecordingHttpClient::new("{}"),
    );
    let listed = match model.check(request) {
        Ok(()) => Vec::new(),
        Err(CheckError::Unsupported(refused)) => refused,
        Err(other) => panic!("{other:?}"),
    };
    let listed = listed
        .iter()
        .map(|r| format!("{}: {}", r.option, r.reason))
        .collect();
    (refused, sent(wire, ignored), listed)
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
fn typed_options_route_across_native_v1_and_messages_and_respect_raw() {
    let duration = with(ProviderOptions::new().set(KEEP_ALIVE, KeepAlive::duration("5m")));
    assert_eq!(native(duration.clone())["keep_alive"], json!("5m"));
    assert_eq!(v1(duration.clone())["keep_alive"], json!("5m"));
    assert_eq!(
        native(with(
            ProviderOptions::new().set(KEEP_ALIVE, KeepAlive::seconds(-1))
        ))["keep_alive"],
        json!(-1)
    );

    let back: CompletionRequest =
        serde_json::from_value(serde_json::to_value(&duration).expect("serializes"))
            .expect("reads");
    let messages = OllamaConfig::new().anthropic_completion(MODEL);
    let (refused, body, listed) = answers(&messages, &duration);
    assert_eq!(refused.as_deref(), Some("ollama.*.keep_alive"));
    assert!(body.get("keep_alive").is_none(), "{body}");
    assert_eq!(
        listed,
        ["ollama.*.keep_alive: Ollama's Anthropic-compatible API does not read it"]
    );
    assert_eq!(answers(&messages, &back), (refused, body, listed));

    let nat = OllamaConfig::new().native_completion(MODEL);
    let compat = OllamaConfig::new().completion(MODEL);
    for req in [&duration, &back] {
        for (refused, body, listed) in [answers(&nat, req), answers(&compat, req)] {
            assert_eq!(refused, None);
            assert_eq!(body["keep_alive"], json!("5m"));
            assert!(listed.is_empty(), "{listed:?}");
        }
    }

    let body = native(with(every_field()));
    assert_eq!(
        body["options"],
        json!({"num_ctx": 4096, "num_keep": 4, "top_k": 20, "min_p": 0.05,
               "repeat_penalty": 1.1, "repeat_last_n": -1, "num_gpu": 10, "num_thread": 8})
    );
    assert_eq!(body["logprobs"], json!(true));
    assert_eq!(body["top_logprobs"], json!(2));

    let mut req = with(ProviderOptions::new().set(NUM_CTX, 4096).set(TOP_K, 20))
        .seed(7)
        .top_p(0.9);
    req.temperature = Some(0.0);
    req.max_tokens = Some(64);
    assert_eq!(
        native(req)["options"],
        json!({"temperature": 0.0, "num_predict": 64, "seed": 7, "top_p": 0.9,
               "num_ctx": 4096, "top_k": 20})
    );

    let v1_body = v1(with(every_field()));
    for key in ["options", "num_ctx", "logprobs", "top_logprobs"] {
        assert!(v1_body.get(key).is_none(), "{key}: {v1_body}");
    }
    assert_eq!(v1_body["keep_alive"], json!("5m"));

    let mut raw_req = with(
        ProviderOptions::new()
            .set(NUM_CTX, 4096)
            .set(LOGPROBS, true),
    );
    raw_req.additional_params = Some(json!({"num_ctx": 2048, "logprobs": false}));
    let body = native(raw_req);
    assert_eq!(body["options"], json!({"num_ctx": 2048}));
    assert_eq!(body["logprobs"], json!(false));
}

#[test]
fn no_field_writes_a_reserved_leaf() {
    let options = every_field();
    let mut provider = BTreeSet::new();
    for section in options.get::<OllamaExt>().expect("an entry").values() {
        leaves(section, "", &mut provider);
    }
    for reasoning in [Reasoning::Off, Reasoning::Effort(Effort::High)] {
        let mut req = CompletionRequest::new("q")
            .reasoning(reasoning)
            .top_p(0.5)
            .seed(1)
            .stop(["END"])
            .on_unsupported(OnUnsupported::Ignore);
        req.temperature = Some(0.5);
        req.max_tokens = Some(64);
        req.tools = vec![
            ToolDefinition::new(
                ToolName::new("lookup").expect("name"),
                "a tool",
                json!({"type": "object"}),
            )
            .into(),
        ];
        req.output_schema = Some(schemars::json_schema!({"type": "object"}).into());
        for body in [native(req.clone()), v1(req)] {
            let mut owned = BTreeSet::new();
            leaves(&body, "", &mut owned);
            for leaf in &provider {
                for reserved in &owned {
                    assert!(
                        !(leaf == reserved
                            || leaf.starts_with(&format!("{reserved}/"))
                            || reserved.starts_with(&format!("{leaf}/"))),
                        "{leaf} meets {reserved}"
                    );
                }
            }
        }
    }
}

#[test]
fn extras_read_the_logprobs_of_a_native_reply() {
    let raw = json!({
        "model": "qwen3:4b",
        "done": true,
        "done_reason": "stop",
        "eval_count": 1,
        "logprobs": [{
            "token": "Hi",
            "logprob": -0.25,
            "bytes": [72, 105],
            "top_logprobs": [{"token": "Hello", "logprob": -1.5, "bytes": [72]}]
        }]
    });
    let r = raw_reply("ollama.chat", OllamaExt::PROVIDER, raw);
    assert_eq!(extra_of(&r, reply::DONE_REASON).as_deref(), Some("stop"));
    assert_eq!(extra_of(&r, reply::EVAL_COUNT), Some(1));
    assert_eq!(
        extra_of(&r, reply::LOGPROBS),
        Some(vec![Logprob {
            token: Some("Hi".to_owned()),
            logprob: Some(-0.25),
            bytes: Some(vec![72, 105]),
            top_logprobs: Some(vec![Logprob {
                token: Some("Hello".to_owned()),
                logprob: Some(-1.5),
                bytes: Some(vec![72]),
                top_logprobs: None,
            }]),
        }])
    );
    let bad = raw_reply(
        "ollama.chat",
        OllamaExt::PROVIDER,
        json!({"eval_count": "x", "model": "qwen3:4b"}),
    );
    assert!(bad.extra(reply::EVAL_COUNT).is_err());
    assert_eq!(extra_of(&bad, reply::MODEL).as_deref(), Some("qwen3:4b"));
}
