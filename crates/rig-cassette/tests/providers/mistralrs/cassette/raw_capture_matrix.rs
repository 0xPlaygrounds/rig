//! Matrix for raw response capture on mistral.rs's blocking chat-completions path.

use rig::completion::CompletionRequest;

use super::super::support::{model_name, with_mistralrs_completions_cassette};
use crate::cassettes::recorded_json_turn;
use crate::raw_capture::{assert_normalized_lacks, capture_completion};
use crate::raw_capture_suites::assert_recorded_chat_body;
use crate::support::{
    Observed, assert_matches_recorded_document, assert_wire_value_matches, normalized_without_raw,
};

const PROVIDER: &str = "mistralrs";
const NORMALIZED_PROVIDER: &str = "openai";

fn request() -> CompletionRequest {
    CompletionRequest::new("/no_think Reply with exactly the single word: pong").max_tokens(64)
}

#[tokio::test]
#[ignore = "unrecorded (no mistral.rs server in this environment)"]
async fn raw_is_the_reply_document() {
    let scenario = "raw_capture_matrix/raw_is_the_reply_document";
    let obs = Observed::default();
    let sink = obs.clone();
    with_mistralrs_completions_cassette(
        "raw_capture_matrix/raw_is_the_reply_document",
        |c| async move {
            capture_completion(c.chat(model_name()), request(), sink)
                .await
                .expect("completion");
        },
    )
    .await;
    let response = obs.take();
    assert_eq!(response.provider(), NORMALIZED_PROVIDER);
    assert!(!response.choice.is_empty());
    let (_, body) = recorded_json_turn(PROVIDER, scenario);
    assert_recorded_chat_body(&body, scenario, true);
    assert_eq!(body["object"], "chat.completion");
    assert_matches_recorded_document(&response.raw, &body, &["id"], "raw is reply document");
    assert_wire_value_matches(&response.raw, &body, "id");
}

#[tokio::test]
#[ignore = "unrecorded (no mistral.rs server in this environment)"]
async fn raw_exposes_envelope_fields() {
    let scenario = "raw_capture_matrix/raw_exposes_envelope_fields";
    let obs = Observed::default();
    let sink = obs.clone();
    with_mistralrs_completions_cassette(
        "raw_capture_matrix/raw_exposes_envelope_fields",
        |c| async move {
            capture_completion(c.chat(model_name()), request(), sink)
                .await
                .expect("completion");
        },
    )
    .await;
    let response = obs.take();
    assert_normalized_lacks(
        &normalized_without_raw(response.clone()),
        &["object", "created", "system_fingerprint"],
    );
    let (_, body) = recorded_json_turn(PROVIDER, scenario);
    assert_recorded_chat_body(&body, scenario, true);
    assert_eq!(body["object"], "chat.completion");
    for field in ["object", "system_fingerprint", "model"] {
        assert_eq!(response.raw.get(field), body.get(field));
    }
    for field in ["created", "id"] {
        assert_wire_value_matches(&response.raw, &body, field);
    }
}

#[tokio::test]
#[ignore = "unrecorded (no mistral.rs server in this environment)"]
async fn normalized_fields_equal_raw_renormalized() {
    let scenario = "raw_capture_matrix/normalized_fields_equal_raw_renormalized";
    let obs = Observed::default();
    let sink = obs.clone();
    with_mistralrs_completions_cassette(
        "raw_capture_matrix/normalized_fields_equal_raw_renormalized",
        |c| async move {
            capture_completion(c.chat(model_name()), request(), sink)
                .await
                .expect("completion");
        },
    )
    .await;
    let response = obs.take();
    let raw = &response.raw;
    assert_eq!(response.provider(), NORMALIZED_PROVIDER);
    assert_eq!(raw["model"].as_str(), response.model());
    assert_eq!(raw["id"].as_str(), response.response_id());
    let finish = raw["choices"][0]["finish_reason"]
        .as_str()
        .unwrap_or_default();
    assert!(!finish.is_empty() && response.finish_reason().is_some());
    assert_eq!(
        raw["usage"]["prompt_tokens"].as_u64(),
        response.usage.input_tokens
    );
    assert_eq!(
        raw["usage"]["total_tokens"].as_u64(),
        response.usage.total_tokens
    );
    assert!(!response.choice.is_empty());
    let (_, body) = recorded_json_turn(PROVIDER, scenario);
    assert_recorded_chat_body(&body, scenario, true);
    assert_eq!(response.model(), body["model"].as_str());
    assert_eq!(
        response.usage.input_tokens,
        body["usage"]["prompt_tokens"].as_u64()
    );
    assert_eq!(
        response.usage.total_tokens,
        body["usage"]["total_tokens"].as_u64()
    );
}
