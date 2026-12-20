use serde_json::{Value, json};

use crate::completion::{CompletionRequest, Effort, GenerationOptions, Reasoning};
use crate::error::ProviderError;
use crate::operation::Completion;
use crate::providers::anthropic::{self, AnthropicConfig};
use crate::providers::openai::{self, OpenAIConfig};
use crate::test_utils::provider_extensions::encoded_body;
use crate::wire::{Body, Encoded, Mode, Operation, Wire};

/// The `x-opencode-session` header of `request`, if any.
fn session(request: &http::Request<Body>) -> Option<&str> {
    request
        .headers()
        .get(super::SESSION_HEADER)
        .and_then(|value| value.to_str().ok())
}

/// A client picks Chat Completions or Responses for each model by the API
/// the catalog lists for it, at the prefix each API sits under.
#[test]
fn a_client_reaches_each_model_on_the_api_its_catalog_row_names() {
    let zen = OpenAIConfig::with_key(&openai::wire::OPENCODE, "sk-test");
    for (model, sent) in [
        (
            "gpt-6-luna",
            "https://opencode.ai/inference/openai/v1/responses",
        ),
        (
            "glm-5.3",
            "https://opencode.ai/inference/openai/v1/chat/completions",
        ),
    ] {
        let encoded = zen
            .completion(model)
            .encode(CompletionRequest::new("hi"), Mode::Unary)
            .expect("encodes");
        assert_eq!(encoded.request.uri(), sent, "{model}");
        assert_eq!(session(&encoded.request), None, "Zen takes no session");
    }

    // A configured route outranks the catalog's.
    let encoded = zen
        .with_route(openai::Route::Chat)
        .completion("gpt-6-luna")
        .encode(CompletionRequest::new("hi"), Mode::Unary)
        .expect("encodes");
    assert_eq!(
        encoded.request.uri(),
        "https://opencode.ai/inference/openai/v1/chat/completions"
    );
}

/// Go refuses a request without `x-opencode-session`: every wire sends the
/// request's cache key there, so a conversation's turns share one session,
/// or a fresh id without one.
#[test]
fn go_names_the_session_on_every_wire() {
    let mut keyed = CompletionRequest::new("hi");
    keyed.options.cache_key = Some("conversation-1".to_owned());

    let go = OpenAIConfig::with_key(&openai::wire::OPENCODE_GO, "sk-test");
    let messages = AnthropicConfig::with_key(&anthropic::wire::OPENCODE_GO, "sk-test")
        .completion("qwen3.8-flash");
    let sent = [
        go.chat("glm-5.3").encode(keyed.clone(), Mode::Streaming),
        go.responses("gpt-6-luna")
            .encode(keyed.clone(), Mode::Streaming),
        messages.encode(keyed, Mode::Streaming),
    ]
    .map(|encoded| encoded.expect("encodes"));
    assert_eq!(
        sent.each_ref()
            .map(|encoded| encoded.request.uri().to_string()),
        [
            "https://opencode.ai/inference/go/openai/v1/chat/completions",
            "https://opencode.ai/inference/go/openai/v1/responses",
            "https://opencode.ai/inference/go/anthropic/v1/messages",
        ]
    );
    for encoded in &sent {
        assert_eq!(session(&encoded.request), Some("conversation-1"));
    }

    let encoded = messages
        .encode(CompletionRequest::new("hi"), Mode::Unary)
        .expect("encodes");
    assert!(session(&encoded.request).is_some_and(|id| !id.is_empty()));
}

/// Neither gateway maps an option but `reasoning`: every wire refuses one,
/// as for a gateway Rig does not ship.
#[test]
fn every_wire_refuses_an_option_but_reasoning() {
    let seeded = || CompletionRequest::new("hi").options(GenerationOptions::default().seed(7));
    for (openai, messages) in [
        (&openai::wire::OPENCODE, &anthropic::wire::OPENCODE),
        (&openai::wire::OPENCODE_GO, &anthropic::wire::OPENCODE_GO),
    ] {
        let openai = OpenAIConfig::with_key(openai, "sk-test");
        let messages = AnthropicConfig::with_key(messages, "sk-test").completion("qwen3.8-flash");
        for described in [
            openai.chat("glm-5.3").describe(),
            openai.responses("gpt-6-luna").describe(),
            messages.describe(),
        ] {
            let prepared = Completion::prepare(seeded(), &described);
            assert!(
                matches!(&prepared, Err(ProviderError::UnsupportedOption(refused)) if refused.option == "seed"),
                "{prepared:?}"
            );
        }
    }
}

/// What `wire` does with `reasoning`: the `keys` of the body it sends, or the
/// option it refuses.
#[derive(Debug, PartialEq)]
enum Answer {
    Sent([Option<Value>; 2]),
    Refused(String),
}

fn reasoned<W>(wire: &W, reasoning: Reasoning, keys: [&str; 2]) -> Answer
where
    W: Wire<Op = Completion, Payload = Encoded>,
{
    let request = CompletionRequest::new("hi")
        .max_tokens(8192)
        .options(GenerationOptions::default().reasoning(reasoning));
    match encoded_body(wire, request, Mode::Streaming) {
        Ok(body) => Answer::Sent(keys.map(|key| body.get(key).cloned())),
        Err(ProviderError::UnsupportedOption(refused)) => {
            Answer::Refused(refused.option.into_owned())
        }
        Err(other) => panic!("expected a body or a refused option, got {other:?}"),
    }
}

/// Chat Completions takes the levels the catalog row lists as
/// `reasoning_effort`. `none` is its only off switch, so a row that lists a
/// `toggle` alone refuses `Off`.
#[test]
fn chat_sends_the_effort_the_row_lists() {
    let refused = || Answer::Refused("reasoning".to_owned());
    let effort = |effort: &str| Answer::Sent([Some(json!(effort)), None]);
    let zen = &openai::wire::OPENCODE;
    let go = &openai::wire::OPENCODE_GO;
    for (dialect, model, reasoning, expected) in [
        (zen, "kimi-k3", Effort::High.into(), effort("high")),
        (zen, "kimi-k3", Effort::Medium.into(), refused()),
        (zen, "kimi-k3", Reasoning::Off, refused()),
        (zen, "minimax-m3", Reasoning::Off, refused()),
        (zen, "qwen3.8-omni-flash", Reasoning::Off, effort("none")),
        (
            zen,
            "qwen3.8-omni-flash",
            Reasoning::Budget { tokens: 2048 },
            refused(),
        ),
        (go, "glm-5.3", Effort::Max.into(), effort("max")),
        (go, "glm-5.3", Reasoning::Off, refused()),
        (go, "kimi-k3", Effort::High.into(), refused()),
        (go, "hy4", Reasoning::Off, effort("none")),
        (go, "unlisted", Effort::XHigh.into(), effort("xhigh")),
        (go, "unlisted", Reasoning::Off, effort("none")),
    ] {
        let wire = OpenAIConfig::with_key(dialect, "sk-test").chat(model);
        assert_eq!(
            reasoned(&wire, reasoning, ["reasoning_effort", "reasoning"]),
            expected,
            "{} {model} {reasoning:?}",
            dialect.name
        );
    }
}

/// Responses takes the levels the catalog row lists as `reasoning.effort`.
#[test]
fn responses_sends_the_effort_the_row_lists() {
    let refused = || Answer::Refused("reasoning".to_owned());
    let effort = |effort: &str| Answer::Sent([Some(json!({"effort": effort})), None]);
    for dialect in [&openai::wire::OPENCODE, &openai::wire::OPENCODE_GO] {
        for (model, reasoning, expected) in [
            ("gpt-6-luna", Effort::High.into(), effort("high")),
            ("gpt-6-luna", Effort::Minimal.into(), refused()),
            ("gpt-6-luna", Reasoning::Off, effort("none")),
            ("gpt-6-luna", Reasoning::Budget { tokens: 2048 }, refused()),
            ("grok-4.7", Effort::XHigh.into(), effort("xhigh")),
            ("grok-4.7", Effort::Max.into(), refused()),
            ("grok-4.7", Reasoning::Off, refused()),
        ] {
            let wire = OpenAIConfig::with_key(dialect, "sk-test").responses(model);
            assert_eq!(
                reasoned(&wire, reasoning, ["reasoning", "reasoning_effort"]),
                expected,
                "{} {model} {reasoning:?}",
                dialect.name
            );
        }
    }
}

/// Messages takes an effort beside adaptive thinking, except on Claude Opus
/// 4.5, which rejects adaptive thinking, and a budget or `disabled` where
/// the catalog row lists them.
#[test]
fn messages_sends_thinking_and_the_effort_the_row_lists() {
    let refused = || Answer::Refused("reasoning".to_owned());
    let adaptive = |effort: &str| {
        Answer::Sent([
            Some(json!({"type": "adaptive"})),
            Some(json!({"effort": effort})),
        ])
    };
    let disabled = || Answer::Sent([Some(json!({"type": "disabled"})), None]);
    let zen = &anthropic::wire::OPENCODE;
    let go = &anthropic::wire::OPENCODE_GO;
    for (dialect, model, reasoning, expected) in [
        (zen, "claude-opus-5-5", Effort::Max.into(), adaptive("max")),
        (zen, "claude-opus-5-5", Reasoning::Off, refused()),
        (
            zen,
            "claude-opus-4-5",
            Effort::High.into(),
            Answer::Sent([None, Some(json!({"effort": "high"}))]),
        ),
        (
            zen,
            "claude-haiku-4-5",
            Reasoning::Budget { tokens: 2048 },
            Answer::Sent([
                Some(json!({"type": "enabled", "budget_tokens": 2048})),
                None,
            ]),
        ),
        (zen, "claude-haiku-5-5", Effort::Low.into(), adaptive("low")),
        (
            zen,
            "qwen3.8-flash",
            Effort::XHigh.into(),
            adaptive("xhigh"),
        ),
        (go, "claude-haiku-5-5", Effort::Low.into(), adaptive("low")),
        (go, "claude-haiku-5-5", Reasoning::Off, disabled()),
        (go, "qwen3.8-flash", Effort::Low.into(), adaptive("low")),
        (go, "qwen3.8-max", Effort::Medium.into(), adaptive("medium")),
        (go, "qwen4-max", Effort::High.into(), adaptive("high")),
        (go, "qwen4-max", Effort::Medium.into(), refused()),
        (go, "minimax-m3", Reasoning::Off, disabled()),
        (go, "minimax-m3", Effort::High.into(), refused()),
        (go, "unlisted", Effort::High.into(), adaptive("high")),
    ] {
        let wire = AnthropicConfig::with_key(dialect, "sk-test").completion(model);
        assert_eq!(
            reasoned(&wire, reasoning, ["thinking", "output_config"]),
            expected,
            "{} {model} {reasoning:?}",
            dialect.name
        );
    }
}
