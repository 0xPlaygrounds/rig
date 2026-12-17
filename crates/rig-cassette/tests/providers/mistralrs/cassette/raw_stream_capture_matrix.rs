//! Matrix for raw terminal-record capture on mistral.rs's streaming chat-completions path.

use rig::completion::CompletionRequest;
use serde_json::Value;

use super::super::support::{model_name, with_mistralrs_completions_cassette};
use crate::cassettes::CassetteMode;
use crate::raw_capture::{assert_normalized_lacks, capture_terminal, chat};
use crate::support::{Observed, normalized_without_raw};

const PROVIDER: &str = "mistralrs";

fn request() -> CompletionRequest {
    CompletionRequest::new("/no_think Reply with exactly the single word: pong").max_tokens(64)
}

#[tokio::test]
#[ignore = "unrecorded (no mistral.rs server in this environment)"]
async fn stream_raw_terminal_round_trips_provider_type() {
    let scenario = "raw_stream_capture_matrix/stream_raw_terminal_round_trips_provider_type";
    let obs = Observed::default();
    let sink = obs.clone();
    with_mistralrs_completions_cassette(
        "raw_stream_capture_matrix/stream_raw_terminal_round_trips_provider_type",
        |c| async move {
            capture_terminal(c.chat(model_name()), request(), sink)
                .await
                .expect("stream");
        },
    )
    .await;
    let terminal = obs.take();
    let typed = chat::assert_terminal_round_trips(&terminal);
    assert_eq!(
        typed["usage"]["prompt_tokens"].as_u64(),
        terminal.usage.input_tokens
    );
    assert_eq!(
        typed["usage"]["completion_tokens"].as_u64(),
        terminal.usage.output_tokens
    );
    assert_eq!(terminal.provider(), "openai");
    let (_, frame) = chat::recorded_frames_with_terminal(PROVIDER, scenario);
    assert_eq!(
        terminal.raw["usage"]["prompt_tokens"],
        frame["usage"]["prompt_tokens"]
    );
    assert_eq!(
        terminal.raw["usage"]["completion_tokens"],
        frame["usage"]["completion_tokens"]
    );
}

#[tokio::test]
#[ignore = "unrecorded (no mistral.rs server in this environment)"]
async fn stream_raw_exposes_envelope_fields() {
    let scenario = "raw_stream_capture_matrix/stream_raw_exposes_envelope_fields";
    let obs = Observed::default();
    let sink = obs.clone();
    with_mistralrs_completions_cassette(
        "raw_stream_capture_matrix/stream_raw_exposes_envelope_fields",
        |c| async move {
            capture_terminal(c.chat(model_name()), request(), sink)
                .await
                .expect("stream");
        },
    )
    .await;
    let terminal = obs.take();
    assert_normalized_lacks(
        &normalized_without_raw(terminal.clone()),
        &["system_fingerprint", "object", "created"],
    );
    let (frames, frame) = chat::recorded_frames_with_terminal(PROVIDER, scenario);
    let fp = chat::recorded_envelope_field(&frames, "system_fingerprint", scenario);
    assert_eq!(terminal.raw.get("system_fingerprint"), Some(&fp));
    assert_eq!(terminal.raw["object"], "chat.completion");
    let created = chat::recorded_envelope_field(&frames, "created", scenario);
    match CassetteMode::current() {
        CassetteMode::Replay => assert_eq!(terminal.raw.get("created"), Some(&created)),
        CassetteMode::Record => {
            assert!(terminal.raw.get("created").is_some_and(Value::is_u64) && created.is_u64())
        }
    }
    assert_eq!(terminal.raw["usage"], frame["usage"]);
    assert_eq!(
        terminal.raw.get("system_fingerprint"),
        frames[0].get("system_fingerprint")
    );
}
