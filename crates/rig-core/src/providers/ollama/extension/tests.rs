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

/// The body `wire` sends for `request`, prepared as the driver prepares it.
fn sent<W: Wire<Op = Completion, Payload = Encoded>>(
    wire: &W,
    request: CompletionRequest,
) -> Value {
    let request = Completion::prepare(request, &wire.describe()).expect("the request prepares");
    json_body(
        &wire
            .encode(request, Mode::Unary)
            .expect("the request encodes")
            .request,
    )
}

/// The `/api/chat` body of `request`.
fn native(request: CompletionRequest) -> Value {
    sent(&OllamaConfig::new().native_completion(MODEL), request)
}

/// The `/v1/chat/completions` body of `request`.
fn v1(request: CompletionRequest) -> Value {
    sent(&OllamaConfig::new().completion(MODEL), request)
}

#[test]
fn keep_alive_goes_top_level_on_both_routes() {
    let duration = with(ProviderOptions::new().set(KEEP_ALIVE, KeepAlive::duration("5m")));
    assert_eq!(native(duration.clone())["keep_alive"], json!("5m"));
    assert_eq!(v1(duration)["keep_alive"], json!("5m"));
    let seconds = with(ProviderOptions::new().set(KEEP_ALIVE, KeepAlive::seconds(-1)));
    assert_eq!(native(seconds)["keep_alive"], json!(-1));
}

/// What `wire` answers for `request`: the option `Error` refuses, the body
/// `Ignore` sends, and the refusals `Model::check` lists.
fn answers<W>(wire: &W, request: &CompletionRequest) -> (Option<String>, Value, Vec<String>)
where
    W: Wire<Op = Completion, Payload = Encoded> + Clone,
    crate::test_utils::RecordingHttpClient: crate::driver::Transport<W>,
{
    use crate::completion::CheckError;
    let refused = Completion::prepare(request.clone(), &wire.describe())
        .err()
        .and_then(|error| match error {
            crate::error::ProviderError::UnsupportedOption(refused) => Some(refused),
            _ => None,
        })
        .map(|refused| refused.option.into_owned());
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
        .map(|refusal| format!("{}: {}", refusal.option, refusal.reason))
        .collect();
    (refused, sent(wire, ignored), listed)
}

/// The Anthropic-compatible route reads no `keep_alive`, so its wire
/// refuses it rather than dropping it, and the other two routes send it:
/// the same for a request that went through serde.
#[test]
fn keep_alive_is_refused_on_the_messages_route_only() {
    let request = with(ProviderOptions::new().set(KEEP_ALIVE, KeepAlive::duration("5m")));
    let value = serde_json::to_value(&request).expect("the request serializes");
    let back: CompletionRequest = serde_json::from_value(value).expect("it reads back");

    let messages = OllamaConfig::new().anthropic_completion(MODEL);
    let (refused, body, listed) = answers(&messages, &request);
    assert_eq!(refused.as_deref(), Some("ollama.*.keep_alive"));
    assert!(body.get("keep_alive").is_none(), "{body}");
    assert_eq!(
        listed,
        ["ollama.*.keep_alive: Ollama's Anthropic-compatible API does not read it"]
    );
    assert_eq!(answers(&messages, &back), (refused, body, listed));

    let native = OllamaConfig::new().native_completion(MODEL);
    let v1 = OllamaConfig::new().completion(MODEL);
    for request in [&request, &back] {
        for (refused, body, listed) in [answers(&native, request), answers(&v1, request)] {
            assert_eq!(refused, None);
            assert_eq!(body["keep_alive"], json!("5m"));
            assert!(listed.is_empty(), "{listed:?}");
        }
    }
}

#[test]
fn native_keys_land_in_options_and_at_top_level() {
    let body = native(with(every_field()));
    assert_eq!(
        body["options"],
        json!({"num_ctx": 4096, "num_keep": 4, "top_k": 20, "min_p": 0.05,
               "repeat_penalty": 1.1, "repeat_last_n": -1, "num_gpu": 10, "num_thread": 8})
    );
    assert_eq!(body["logprobs"], json!(true));
    assert_eq!(body["top_logprobs"], json!(2));
}

/// The model parameters join the ones the request and its generation
/// options put in `options`.
#[test]
fn model_options_join_the_request_options() {
    let mut request = with(ProviderOptions::new().set(NUM_CTX, 4096).set(TOP_K, 20))
        .seed(7)
        .top_p(0.9);
    request.temperature = Some(0.0);
    request.max_tokens = Some(64);
    assert_eq!(
        native(request)["options"],
        json!({"temperature": 0.0, "num_predict": 64, "seed": 7, "top_p": 0.9,
               "num_ctx": 4096, "top_k": 20})
    );
}

/// The native section is skipped on `/v1`, with no error; the shared one is
/// sent.
#[test]
fn the_native_section_is_skipped_on_v1() {
    let body = v1(with(every_field()));
    for key in ["options", "num_ctx", "logprobs", "top_logprobs"] {
        assert!(body.get(key).is_none(), "{key}: {body}");
    }
    assert_eq!(body["keep_alive"], json!("5m"));
}

#[test]
fn raw_beats_typed() {
    let mut request = with(
        ProviderOptions::new()
            .set(NUM_CTX, 4096)
            .set(LOGPROBS, true),
    );
    request.additional_params = Some(json!({"num_ctx": 2048, "logprobs": false}));
    let body = native(request);
    assert_eq!(body["options"], json!({"num_ctx": 2048}));
    assert_eq!(body["logprobs"], json!(false));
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
/// write, or a leaf above or below one, on either route.
#[test]
fn no_field_writes_a_reserved_leaf() {
    let options = every_field();
    let mut provider = BTreeSet::new();
    for section in options.get::<OllamaExt>().expect("an entry").values() {
        leaves(section, "", &mut provider);
    }
    for reasoning in [Reasoning::Off, Reasoning::Effort(Effort::High)] {
        let mut request = CompletionRequest::new("q")
            .reasoning(reasoning)
            .top_p(0.5)
            .seed(1)
            .stop(["END"])
            .on_unsupported(OnUnsupported::Ignore);
        request.temperature = Some(0.5);
        request.max_tokens = Some(64);
        request.tools = vec![
            ToolDefinition::new(
                ToolName::new("lookup").expect("a tool name"),
                "a tool",
                json!({"type": "object"}),
            )
            .into(),
        ];
        request.output_schema = Some(schemars::json_schema!({"type": "object"}).into());
        for body in [native(request.clone()), v1(request)] {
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

/// Not a cassette test: no Ollama recording carries log probabilities, so
/// this final record is built here. The recorded fields are read in the
/// `ollama` cassette target.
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
    let reply = raw_reply("ollama.chat", OllamaExt::PROVIDER, raw);
    assert_eq!(
        extra_of(&reply, reply::DONE_REASON).as_deref(),
        Some("stop")
    );
    assert_eq!(extra_of(&reply, reply::EVAL_COUNT), Some(1));
    assert_eq!(
        extra_of(&reply, reply::LOGPROBS),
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
    let mistyped = raw_reply(
        "ollama.chat",
        OllamaExt::PROVIDER,
        json!({"eval_count": "x", "model": "qwen3:4b"}),
    );
    assert!(mistyped.extra(reply::EVAL_COUNT).is_err());
    assert_eq!(
        extra_of(&mistyped, reply::MODEL).as_deref(),
        Some("qwen3:4b")
    );
}
