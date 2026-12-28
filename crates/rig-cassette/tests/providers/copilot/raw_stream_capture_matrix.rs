//! Matrix for raw terminal-record capture on both Copilot streaming routes.

use rig::providers::copilot;
use rig::providers::openai::wire::OpenAiWire;
use serde_json::Value;

use crate::cassettes::{CassetteMode, recorded_sse_json_frames};
use crate::copilot::with_copilot_cassette_result;
use crate::raw_capture::{assert_normalized_lacks, capture_terminal, chat};
use crate::raw_capture_suites::{
    assert_responses_stream_exposes_status, assert_responses_stream_round_trips,
    assert_single_interaction, pong_request, recorded_responses_completed_frame,
};
use crate::support::{Observed, normalized_without_raw};

const PROVIDER: &str = "copilot";

fn recorded_chat_frames(scenario: &str) -> (Vec<Value>, Value) {
    assert_single_interaction(PROVIDER, scenario);
    let frames = recorded_sse_json_frames(PROVIDER, scenario);
    let terminal = frames
        .iter()
        .rev()
        .find(|f| f.get("usage").is_some_and(Value::is_object))
        .cloned()
        .unwrap_or_else(|| panic!("{scenario}: missing usage frame"));
    assert!(terminal.get("copilot_usage").is_some_and(Value::is_object));
    (frames, terminal)
}

#[tokio::test]
#[ignore = "unrecorded (no COPILOT credentials in this environment)"]
async fn chat_stream_raw_terminal_round_trips_provider_type() {
    let scenario = "raw_stream_capture_matrix/chat_stream_raw_terminal_round_trips_provider_type";
    let obs = Observed::default();
    with_copilot_cassette_result(
        "raw_stream_capture_matrix/chat_stream_raw_terminal_round_trips_provider_type",
        |client| {
            let model = client.completion(copilot::GPT_4O);
            assert!(matches!(model.wire, OpenAiWire::Chat(_)));
            capture_terminal(model, pong_request(64), obs.clone())
        },
    )
    .await
    .expect("chat_stream_raw_terminal_round_trips_provider_type");
    let terminal = obs.take();
    let typed = chat::assert_terminal_round_trips(&terminal);
    assert!(typed["usage"].is_object());
    assert_eq!(terminal.provider(), PROVIDER);
    let (_, frame) = recorded_chat_frames(scenario);
    assert_eq!(terminal.raw["usage"], frame["usage"]);
}

#[tokio::test]
#[ignore = "unrecorded (no COPILOT credentials in this environment)"]
async fn chat_stream_raw_exposes_copilot_usage() {
    let scenario = "raw_stream_capture_matrix/chat_stream_raw_exposes_copilot_usage";
    let obs = Observed::default();
    with_copilot_cassette_result(
        "raw_stream_capture_matrix/chat_stream_raw_exposes_copilot_usage",
        |client| {
            capture_terminal(
                client.completion(copilot::GPT_4O),
                pong_request(64),
                obs.clone(),
            )
        },
    )
    .await
    .expect("chat_stream_raw_exposes_copilot_usage");
    let terminal = obs.take();
    assert_normalized_lacks(
        &normalized_without_raw(terminal.clone()),
        &["copilot_usage", "system_fingerprint"],
    );
    let (frames, frame) = recorded_chat_frames(scenario);
    assert_eq!(
        terminal.raw.get("copilot_usage"),
        frame.get("copilot_usage")
    );
    assert_eq!(terminal.raw["usage"], frame["usage"]);
    let fp = frames
        .iter()
        .find_map(|f| f.get("system_fingerprint"))
        .cloned()
        .unwrap_or_else(|| panic!("{scenario}: missing system_fingerprint"));
    match CassetteMode::current() {
        CassetteMode::Replay => assert_eq!(terminal.raw.get("system_fingerprint"), Some(&fp)),
        CassetteMode::Record => assert!(
            terminal
                .raw
                .get("system_fingerprint")
                .is_some_and(Value::is_string)
        ),
    }
    assert_eq!(
        terminal.raw.pointer("/copilot_usage/total_nano_aiu"),
        frame.pointer("/copilot_usage/total_nano_aiu")
    );
}

#[tokio::test]
#[ignore = "unrecorded (no COPILOT credentials in this environment)"]
async fn responses_stream_raw_terminal_round_trips_provider_type() {
    let scenario =
        "raw_stream_capture_matrix/responses_stream_raw_terminal_round_trips_provider_type";
    let obs = Observed::default();
    with_copilot_cassette_result(
        "raw_stream_capture_matrix/responses_stream_raw_terminal_round_trips_provider_type",
        |client| {
            let model = client.completion(copilot::GPT_5_3_CODEX);
            assert!(matches!(model.wire, OpenAiWire::Responses(_)));
            capture_terminal(model, pong_request(64), obs.clone())
        },
    )
    .await
    .expect("responses_stream_raw_terminal_round_trips_provider_type");
    let recorded = recorded_responses_completed_frame(PROVIDER, scenario, false);
    assert_responses_stream_round_trips(&obs.take(), &recorded, true);
}

#[tokio::test]
#[ignore = "unrecorded (no COPILOT credentials in this environment)"]
async fn responses_stream_raw_exposes_terminal_status() {
    let scenario = "raw_stream_capture_matrix/responses_stream_raw_exposes_terminal_status";
    let obs = Observed::default();
    with_copilot_cassette_result(
        "raw_stream_capture_matrix/responses_stream_raw_exposes_terminal_status",
        |client| {
            capture_terminal(
                client.completion(copilot::GPT_5_3_CODEX),
                pong_request(64),
                obs.clone(),
            )
        },
    )
    .await
    .expect("responses_stream_raw_exposes_terminal_status");
    let recorded = recorded_responses_completed_frame(PROVIDER, scenario, false);
    assert_responses_stream_exposes_status(obs.take(), &recorded, false);
}
