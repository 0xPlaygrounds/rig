//! OpenAI Chat Completions history serialization and response matrix.

use std::sync::{Arc, Mutex};

use anyhow::Result;

use super::super::support::{OpenAiCassette, with_openai_cassette_result};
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
    client: OpenAiCassette,
    c: Cell,
    observed: Arc<Mutex<Option<HistoryObservation>>>,
) -> Result<()> {
    run_history_cell(
        client.openai.chat(c.model),
        build_history_request(c.shape, true),
        c.transport,
        c.surface,
        observed,
    )
    .await
}

fn assert_cell(scenario: &str, c: Cell, observed: Arc<Mutex<Option<HistoryObservation>>>) {
    assert_history_cell(
        "openai",
        scenario,
        c.model,
        c.transport,
        c.shape,
        false,
        false,
        observed,
    );
}

crate::matrix::case_matrix! {
    wrapper: with_openai_cassette_result, family: history_roundtrip_matrix_case;
    #[tokio::test]
    streaming_gpt_4o_mini_normalized_parallel_tool: ("chat_history_roundtrip_matrix/streaming_gpt_4o_mini_normalized_parallel_tool", configured, cell(Transport::Streaming, "gpt-4o-mini", Surface::Normalized, Shape::ParallelTool));
}
