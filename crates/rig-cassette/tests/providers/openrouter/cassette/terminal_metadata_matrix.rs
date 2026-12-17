//! OpenRouter terminal metadata and primary-choice matrix.

use std::sync::{Arc, Mutex};

use anyhow::Result;
use rig::completion::CompletionRequest;
use rig_test_support::cassette_models::OpenAiModels;
use serde_json::json;

use super::super::support::{pinned_order, with_openrouter_cassette_result};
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
    if c.shape == Shape::Tool { 48 } else { 1 }
}

async fn run_cell(
    client: OpenAiModels,
    c: Cell,
    observed: Arc<Mutex<Option<MetadataObservation>>>,
) -> Result<()> {
    let prompt = match c.shape {
        Shape::Tool => "Call the add tool exactly once with x=17 and y=25. Do not answer in prose.",
        _ => "Write the word cobalt exactly 100 times, separated by spaces.",
    };
    let params = match c.shape {
        Shape::PlainOne => None,
        Shape::PlainTwo => Some(json!({ "n": 2 })),
        Shape::Tool => Some(json!({ "tool_choice": "required" })),
    };
    let mut req = CompletionRequest::new(prompt)
        .provider_options(pinned_order(&["OpenAI"]))
        .additional_params(params)
        .max_tokens(max_tokens(c));
    if c.shape == Shape::Tool {
        req = req.tool(rig::tool::tool_definition(&crate::support::Adder));
    }
    run_metadata_cell(client.completion(c.model), req, c.transport, observed).await
}

fn assert_cell(scenario: &str, c: Cell, observed: Arc<Mutex<Option<MetadataObservation>>>) {
    assert_metadata_cell(
        scenario,
        &MetadataExpect {
            provider: "openrouter",
            model: c.model,
            max_tokens: max_tokens(c),
            transport: c.transport,
            shape: c.shape,
            expected_finish: if c.shape == Shape::Tool {
                "tool_calls"
            } else {
                "length"
            },
            tool_choice: "required",
            emits_two_choices_for_n2: false,
            check_usage_service_tier: false,
            check_top_service_tier: true,
            check_system_fingerprint: false,
            check_openrouter_provider: true,
        },
        observed,
    );
}

crate::matrix::case_matrix! {
    wrapper: with_openrouter_cassette_result, family: terminal_metadata_matrix_case;
    #[tokio::test]
    blocking_gpt_4o_mini_tiny_plain_one: ("terminal_metadata_matrix/blocking_gpt_4o_mini_tiny_plain_one", configured, cell(Transport::Blocking, "openai/gpt-4o-mini", Shape::PlainOne));
    #[tokio::test]
    blocking_gpt_4_1_mini_tiny_plain_two: ("terminal_metadata_matrix/blocking_gpt_4_1_mini_tiny_plain_two", configured, cell(Transport::Blocking, "openai/gpt-4.1-mini", Shape::PlainTwo));
    #[tokio::test]
    blocking_gpt_4_1_mini_tiny_tool: ("terminal_metadata_matrix/blocking_gpt_4_1_mini_tiny_tool", configured, cell(Transport::Blocking, "openai/gpt-4.1-mini", Shape::Tool));
    #[tokio::test]
    streaming_gpt_4o_mini_tiny_plain_one: ("terminal_metadata_matrix/streaming_gpt_4o_mini_tiny_plain_one", configured, cell(Transport::Streaming, "openai/gpt-4o-mini", Shape::PlainOne));
    #[tokio::test]
    streaming_gpt_4_1_mini_tiny_plain_two: ("terminal_metadata_matrix/streaming_gpt_4_1_mini_tiny_plain_two", configured, cell(Transport::Streaming, "openai/gpt-4.1-mini", Shape::PlainTwo));
    #[tokio::test]
    streaming_gpt_4_1_mini_tiny_tool: ("terminal_metadata_matrix/streaming_gpt_4_1_mini_tiny_tool", configured, cell(Transport::Streaming, "openai/gpt-4.1-mini", Shape::Tool));
}
