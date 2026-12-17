//! Mistral history serialization and response matrix.

use std::sync::{Arc, Mutex};

use anyhow::Result;
use rig_test_support::cassette_models::OpenAiModels;

use super::support::with_mistral_cassette_result;
use crate::chat_matrices::{
    HistoryObservation, HistoryShape as Shape, Surface, Transport, assert_history_cell,
    build_history_request, run_history_cell,
};

#[derive(Clone, Copy, Debug)]
struct Cell {
    transport: Transport,
    model: &'static str,
    surface: Surface,
    shape: Shape,
}

fn cell(transport: Transport, model: &'static str, surface: Surface, shape: Shape) -> Cell {
    Cell {
        transport,
        model,
        surface,
        shape,
    }
}

async fn run_cell(
    client: OpenAiModels,
    c: Cell,
    observed: Arc<Mutex<Option<HistoryObservation>>>,
) -> Result<()> {
    run_history_cell(
        client.completion(c.model),
        build_history_request(c.shape, false),
        c.transport,
        c.surface,
        observed,
    )
    .await
}

fn assert_cell(scenario: &str, c: Cell, observed: Arc<Mutex<Option<HistoryObservation>>>) {
    assert_history_cell(
        "mistral",
        scenario,
        c.model,
        c.transport,
        c.shape,
        true,
        false,
        observed,
    );
}

crate::matrix::case_matrix! {
    wrapper: with_mistral_cassette_result, family: history_roundtrip_matrix_case;
    #[tokio::test]
    #[ignore = "stale cassette: its request predates item-shaped history, and Mistral rate-limited the re-record"]
    blocking_mistral_small_raw_text: ("history_roundtrip_matrix/blocking_mistral_small_raw_text", configured, cell(Transport::Blocking, "mistral-small-latest", Surface::Raw, Shape::Text));
    #[tokio::test]
    #[ignore = "stale cassette: its request predates item-shaped history, and Mistral rate-limited the re-record"]
    blocking_mistral_small_normalized_text: ("history_roundtrip_matrix/blocking_mistral_small_normalized_text", configured, cell(Transport::Blocking, "mistral-small-latest", Surface::Normalized, Shape::Text));
    #[tokio::test]
    #[ignore = "stale cassette: its request predates item-shaped history, and Mistral rate-limited the re-record"]
    streaming_mistral_small_raw_text: ("history_roundtrip_matrix/streaming_mistral_small_raw_text", configured, cell(Transport::Streaming, "mistral-small-latest", Surface::Raw, Shape::Text));
    #[tokio::test]
    #[ignore = "stale cassette: its request predates item-shaped history, and Mistral rate-limited the re-record"]
    streaming_mistral_small_normalized_text: ("history_roundtrip_matrix/streaming_mistral_small_normalized_text", configured, cell(Transport::Streaming, "mistral-small-latest", Surface::Normalized, Shape::Text));
}
