//! OpenAI Chat Completions terminal metadata and primary-choice matrix.

use std::sync::{Arc, Mutex};

use anyhow::Result;
use rig::completion::CompletionRequest;
use serde_json::json;

use super::super::support::{OpenAiCassette, with_openai_cassette_result};
use crate::chat_matrices::{
    MetadataExpect, MetadataObservation, MetadataShape as Shape, Transport, assert_metadata_cell,
    run_metadata_cell,
};

#[derive(Clone, Copy, Debug)]
struct Cell {
    transport: Transport,
    model: &'static str,
    shape: Shape,
}

fn cell(transport: Transport, model: &'static str, shape: Shape) -> Cell {
    Cell {
        transport,
        model,
        shape,
    }
}

fn max_tokens(c: Cell) -> u64 {
    if c.shape == Shape::Tool { 16 } else { 1 }
}

async fn run_cell(
    client: OpenAiCassette,
    c: Cell,
    observed: Arc<Mutex<Option<MetadataObservation>>>,
) -> Result<()> {
    let prompt = match c.shape {
        Shape::Tool => "Call the add tool exactly once with x=17 and y=25. Do not answer in prose.",
        _ => "Write the word cobalt exactly 100 times, separated by spaces.",
    };
    let params = match c.shape {
        Shape::PlainTwo => json!({ "n": 2 }),
        Shape::Tool => json!({ "tool_choice": "required" }),
        Shape::PlainOne => json!({}),
    };
    let mut req = CompletionRequest::new(prompt)
        .additional_params(params)
        .max_tokens(max_tokens(c));
    if c.shape == Shape::Tool {
        req = req.tool(rig::tool::tool_definition(&crate::support::Adder));
    }
    run_metadata_cell(client.openai.chat(c.model), req, c.transport, observed).await
}

fn assert_cell(scenario: &str, c: Cell, observed: Arc<Mutex<Option<MetadataObservation>>>) {
    assert_metadata_cell(
        scenario,
        &MetadataExpect {
            provider: "openai",
            model: c.model,
            max_tokens: max_tokens(c),
            transport: c.transport,
            shape: c.shape,
            expected_finish: "length",
            tool_choice: "required",
            emits_two_choices_for_n2: true,
            check_usage_service_tier: false,
            check_top_service_tier: true,
            check_system_fingerprint: true,
            check_openrouter_provider: false,
        },
        observed,
    );
}

crate::matrix::case_matrix! {
    wrapper: with_openai_cassette_result, family: terminal_metadata_matrix_case;
    #[tokio::test]
    blocking_gpt_4o_mini_tiny_plain_two: ("chat_terminal_metadata_matrix/blocking_gpt_4o_mini_tiny_plain_two", configured, cell(Transport::Blocking, "gpt-4o-mini", Shape::PlainTwo));
    #[tokio::test]
    blocking_gpt_4o_mini_tiny_tool: ("chat_terminal_metadata_matrix/blocking_gpt_4o_mini_tiny_tool", configured, cell(Transport::Blocking, "gpt-4o-mini", Shape::Tool));
    #[tokio::test]
    streaming_gpt_4o_mini_tiny_plain_two: ("chat_terminal_metadata_matrix/streaming_gpt_4o_mini_tiny_plain_two", configured, cell(Transport::Streaming, "gpt-4o-mini", Shape::PlainTwo));
}
