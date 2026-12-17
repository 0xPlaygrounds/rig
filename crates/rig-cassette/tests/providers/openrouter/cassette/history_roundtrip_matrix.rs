//! OpenRouter history serialization and response matrix.

use std::sync::{Arc, Mutex};

use anyhow::Result;
use rig_test_support::cassette_models::OpenAiModels;

use super::super::support::{pinned_order, with_openrouter_cassette_result};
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
    let req = build_history_request(c.shape, true).provider_options(pinned_order(&["OpenAI"]));
    run_history_cell(
        client.completion(c.model),
        req,
        c.transport,
        c.surface,
        observed,
    )
    .await
}

fn assert_cell(scenario: &str, c: Cell, observed: Arc<Mutex<Option<HistoryObservation>>>) {
    assert_history_cell(
        "openrouter",
        scenario,
        c.model,
        c.transport,
        c.shape,
        false,
        true,
        observed,
    );
}

crate::matrix::case_matrix! {
    wrapper: with_openrouter_cassette_result, family: history_roundtrip_matrix_case;
    #[tokio::test]
    blocking_gpt_4_1_mini_normalized_single_tool: ("history_roundtrip_matrix/blocking_gpt_4_1_mini_normalized_single_tool", configured, cell(Transport::Blocking, "openai/gpt-4.1-mini", Surface::Normalized, Shape::SingleTool));
    #[tokio::test]
    streaming_gpt_4_1_mini_normalized_parallel_tool: ("history_roundtrip_matrix/streaming_gpt_4_1_mini_normalized_parallel_tool", configured, cell(Transport::Streaming, "openai/gpt-4.1-mini", Surface::Normalized, Shape::ParallelTool));
}
