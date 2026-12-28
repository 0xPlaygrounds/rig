//! Groq's options as the bodies they encode to, and its extras read from a
//! recorded reply. The encoder tests are unit tests because no recording
//! sends typed provider options.

use serde_json::{Value, json};

use super::*;
use crate::completion::{CompletionRequest, OnUnsupported, ProviderOptions};
use crate::error::ProviderError;
use crate::providers::openai::wire::{Chat, GROQ, OpenAIConfig};
use crate::test_utils::provider_extensions::{
    assert_keys_reserve_no_leaf, body_of, encoded_body, extra_of, recorded_reply, reply_of,
};
use crate::wire::Mode;

fn chat_wire(model: &str) -> Chat {
    OpenAIConfig::with_key(&GROQ, "key").chat(model)
}

fn body(options: ProviderOptions) -> Value {
    body_of(&chat_wire("qwen/qwen3-32b"), options)
}

#[test]
fn reasoning_keys_land_at_top_level() {
    let body = body(ProviderOptions::new().set(REASONING_FORMAT, ReasoningFormat::Hidden));
    assert_eq!(body["reasoning_format"], "hidden");
    let body = self::body(ProviderOptions::new().set(INCLUDE_REASONING, false));
    assert_eq!(body["include_reasoning"], false);
}

/// An agent's `reasoning_format` with a run's `include_reasoning` overlaid,
/// which Groq rejects together.
fn both_reasoning_keys(policy: OnUnsupported) -> CompletionRequest {
    let agent = ProviderOptions::new().set(REASONING_FORMAT, ReasoningFormat::Parsed);
    let run = ProviderOptions::new().set(INCLUDE_REASONING, true);
    CompletionRequest::new("hi")
        .provider_options(agent.overlay(&run))
        .on_unsupported(policy)
}

/// What `request` gets: the option it is refused for with the reason, or
/// the body it sends.
#[derive(Debug, PartialEq)]
enum Answer {
    Refused(String, String),
    Sent(Value),
}

fn answer(request: CompletionRequest) -> Answer {
    match encoded_body(&chat_wire("qwen/qwen3-32b"), request, Mode::Unary) {
        Ok(body) => Answer::Sent(body),
        Err(ProviderError::UnsupportedOption(refused)) => {
            Answer::Refused(refused.option.into_owned(), refused.reason)
        }
        Err(other) => panic!("{other}"),
    }
}

/// The body `request` sends.
fn sent(request: CompletionRequest) -> Value {
    match answer(request) {
        Answer::Sent(body) => body,
        refused => panic!("{refused:?}"),
    }
}

/// `request` after a serde round trip.
fn round_trip(request: &CompletionRequest) -> CompletionRequest {
    let value = serde_json::to_value(request).unwrap_or_else(|error| panic!("{error}"));
    serde_json::from_value(value).unwrap_or_else(|error| panic!("{error}"))
}

#[test]
fn include_reasoning_beside_reasoning_format_is_refused() {
    let request = both_reasoning_keys(OnUnsupported::Error);
    let refused = Answer::Refused(
        "groq.*.include_reasoning".to_owned(),
        "Groq rejects `include_reasoning` together with `reasoning_format`".to_owned(),
    );
    assert_eq!(answer(request.clone()), refused);
    assert_eq!(answer(round_trip(&request)), refused);
}

#[test]
fn under_ignore_reasoning_format_wins() {
    let request = both_reasoning_keys(OnUnsupported::Ignore);
    for request in [round_trip(&request), request] {
        let body = sent(request);
        assert_eq!(body["reasoning_format"], "parsed");
        assert!(body.get("include_reasoning").is_none(), "{body}");
    }
}

#[test]
fn either_reasoning_key_alone_is_sent() {
    for options in [
        ProviderOptions::new().set(REASONING_FORMAT, ReasoningFormat::Raw),
        ProviderOptions::new().set(INCLUDE_REASONING, true),
    ] {
        let request = CompletionRequest::new("hi").provider_options(options);
        let body = sent(request);
        assert_eq!(
            body.get("reasoning_format").is_some(),
            body.get("include_reasoning").is_none(),
            "{body}"
        );
    }
}

#[test]
fn search_settings_land_at_top_level() {
    let settings = SearchSettings::new()
        .exclude_domains(["example.com"])
        .include_domains(["rust-lang.org"])
        .country("canada");
    let body = body(ProviderOptions::new().set(SEARCH_SETTINGS, settings));
    assert_eq!(
        body["search_settings"],
        json!({
            "exclude_domains": ["example.com"],
            "include_domains": ["rust-lang.org"],
            "country": "canada"
        })
    );
}

#[test]
fn citation_options_land_at_top_level() {
    let body = body(ProviderOptions::new().set(CITATION_OPTIONS, CitationOptions::Disabled));
    assert_eq!(body["citation_options"], "disabled");
}

#[test]
fn no_option_writes_a_leaf_the_request_or_a_mapped_option_owns() {
    let options = ProviderOptions::new()
        .set(REASONING_FORMAT, ReasoningFormat::Parsed)
        .set(INCLUDE_REASONING, true)
        .set(SEARCH_SETTINGS, SearchSettings::new().country("us"))
        .set(CITATION_OPTIONS, CitationOptions::Enabled);
    assert_keys_reserve_no_leaf(
        &[
            chat_wire("qwen/qwen3-32b"),
            chat_wire("openai/gpt-oss-120b"),
        ],
        GroqExt::PROVIDER,
        &options,
    );
}

#[tokio::test]
async fn extras_from_a_unary_recording() {
    let reply = reply_of(
        chat_wire("qwen/qwen3.8-27b"),
        recorded_reply(
            "groq",
            "agent_tool_sessions/json_object_response_format_roundtrip",
            0,
        ),
    )
    .await;
    assert_eq!(
        extra_of(&reply, reply::X_GROQ)
            .as_ref()
            .and_then(|envelope| envelope.get("id")),
        Some(&json!("req_01m36hjf21egaasf8cq1afm781"))
    );
    assert_eq!(extra_of(&reply, reply::QUEUE_TIME), Some(0.004410393));
    assert_eq!(extra_of(&reply, reply::PROMPT_TIME), Some(0.003381439));
    assert_eq!(extra_of(&reply, reply::COMPLETION_TIME), Some(0.088502995));
    assert_eq!(extra_of(&reply, reply::TOTAL_TIME), Some(0.091884434));
    assert_eq!(
        extra_of(&reply, reply::SERVICE_TIER).as_deref(),
        Some("on_demand")
    );
    assert_eq!(extra_of(&reply, reply::USAGE_BREAKDOWN), None);
    assert_eq!(
        extra_of(&reply, reply::SYSTEM_FINGERPRINT).as_deref(),
        Some("fp_57c7e760a9")
    );
    assert_eq!(extra_of(&reply, reply::EXECUTED_TOOLS), None);
}

/// A stream's `raw` is the unary document: the recorded stream's extras
/// read as the recorded unary answer of the same prompt states them. Each
/// answer times itself.
#[tokio::test]
async fn extras_read_alike_from_a_recorded_stream() {
    use crate::test_utils::provider_extensions::{recorded_reply, streamed_reply_of};

    const SCENARIO: &str = "agent_tool_sessions/parallel_tool_calls_single_turn_{}";
    let read = |reply: crate::completion::CompletionResponse| {
        (
            extra_of(&reply, reply::X_GROQ),
            [reply::QUEUE_TIME, reply::TOTAL_TIME].map(|key| extra_of(&reply, key)),
            [reply::SERVICE_TIER, reply::SYSTEM_FINGERPRINT].map(|key| extra_of(&reply, key)),
        )
    };
    let streamed = read(
        streamed_reply_of(
            chat_wire("model"),
            recorded_reply("groq", &SCENARIO.replace("{}", "streaming"), 0),
        )
        .await,
    );
    let unary = read(
        reply_of(
            chat_wire("model"),
            recorded_reply("groq", &SCENARIO.replace("{}", "nonstreaming"), 0),
        )
        .await,
    );
    for (x_groq, times, _) in [&streamed, &unary] {
        assert!(x_groq.is_some());
        assert!(times.iter().all(Option::is_some));
    }
    assert_eq!(streamed.2, unary.2);
}
