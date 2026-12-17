//! Matrix for raw terminal-record capture on ChatGPT's streaming `/responses` path.

use super::super::support::with_chatgpt_cassette;
use super::GPT_5_4;
use crate::raw_capture::capture_terminal;
use crate::raw_capture_suites::{
    assert_responses_stream_exposes_status, assert_responses_stream_round_trips, pong_request,
    recorded_responses_completed_frame,
};
use crate::support::Observed;

const PROVIDER: &str = "chatgpt";

#[tokio::test]
#[ignore = "unrecorded (no CHATGPT credentials in this environment)"]
async fn stream_raw_terminal_round_trips_provider_type() {
    let scenario = "raw_stream_capture_matrix/stream_raw_terminal_round_trips_provider_type";
    let obs = Observed::default();
    let sink = obs.clone();
    with_chatgpt_cassette(
        "raw_stream_capture_matrix/stream_raw_terminal_round_trips_provider_type",
        |client| async move {
            capture_terminal(client.completion(GPT_5_4), pong_request(64), sink)
                .await
                .expect("stream should start");
        },
    )
    .await;
    let recorded = recorded_responses_completed_frame(PROVIDER, scenario, false);
    assert_responses_stream_round_trips(&obs.take(), &recorded, false);
}

#[tokio::test]
#[ignore = "unrecorded (no CHATGPT credentials in this environment)"]
async fn stream_raw_exposes_terminal_status() {
    let scenario = "raw_stream_capture_matrix/stream_raw_exposes_terminal_status";
    let obs = Observed::default();
    let sink = obs.clone();
    with_chatgpt_cassette(
        "raw_stream_capture_matrix/stream_raw_exposes_terminal_status",
        |client| async move {
            capture_terminal(client.completion(GPT_5_4), pong_request(64), sink)
                .await
                .expect("stream should start");
        },
    )
    .await;
    let recorded = recorded_responses_completed_frame(PROVIDER, scenario, false);
    assert_responses_stream_exposes_status(obs.take(), &recorded, true);
}
