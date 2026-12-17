//! Mistral terminal metadata and primary-choice matrix.

use std::sync::{Arc, Mutex};

use anyhow::Result;
use rig::completion::CompletionRequest;
use rig_test_support::cassette_models::OpenAiModels;
use serde_json::json;

use super::support::with_mistral_cassette_result;
use crate::chat_matrices::{
    Limit, MetadataExpect, MetadataObservation, MetadataShape as Shape, Transport,
    assert_metadata_cell, run_metadata_cell,
};

#[derive(Clone, Copy, Debug)]
struct Cell {
    transport: Transport,
    model: &'static str,
    limit: Limit,
    shape: Shape,
}

fn cell(transport: Transport, model: &'static str, limit: Limit, shape: Shape) -> Cell {
    Cell {
        transport,
        model,
        limit,
        shape,
    }
}

fn max_tokens(c: Cell) -> u64 {
    match (c.shape, c.limit) {
        (_, Limit::Tiny) => 1,
        (Shape::Tool, Limit::Roomy) => 64,
        (_, Limit::Roomy) => 8,
    }
}

async fn run_cell(
    client: OpenAiModels,
    c: Cell,
    observed: Arc<Mutex<Option<MetadataObservation>>>,
) -> Result<()> {
    let prompt = match (c.shape, c.limit) {
        (Shape::Tool, _) => {
            "Call the add tool exactly once with x=17 and y=25. Do not answer in prose."
        }
        (_, Limit::Roomy) => "Reply with exactly: cobalt",
        (_, Limit::Tiny) => "Write the word cobalt exactly 100 times, separated by spaces.",
    };
    let params = match c.shape {
        Shape::PlainOne => json!({}),
        Shape::PlainTwo => json!({ "n": 2 }),
        Shape::Tool => json!({ "tool_choice": "any" }),
    };
    let mut req = CompletionRequest::new(prompt)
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
            provider: "mistral",
            model: c.model,
            max_tokens: max_tokens(c),
            transport: c.transport,
            shape: c.shape,
            expected_finish: match (c.shape, c.limit) {
                (Shape::Tool, Limit::Roomy) => "tool_calls",
                (_, Limit::Roomy) => "stop",
                (_, Limit::Tiny) => "length",
            },
            tool_choice: "any",
            emits_two_choices_for_n2: true,
            check_usage_service_tier: true,
            check_top_service_tier: false,
            check_system_fingerprint: false,
            check_openrouter_provider: false,
        },
        observed,
    );
}

crate::matrix::case_matrix! {
    wrapper: with_mistral_cassette_result, family: terminal_metadata_matrix_case;
    #[tokio::test]
    blocking_ministral_3b_roomy_plain_one: ("terminal_metadata_matrix/blocking_ministral_3b_roomy_plain_one", configured, cell(Transport::Blocking, "ministral-3b-latest", Limit::Roomy, Shape::PlainOne));
    #[tokio::test]
    blocking_ministral_3b_roomy_plain_two: ("terminal_metadata_matrix/blocking_ministral_3b_roomy_plain_two", configured, cell(Transport::Blocking, "ministral-3b-latest", Limit::Roomy, Shape::PlainTwo));
    #[tokio::test]
    blocking_ministral_3b_tiny_tool: ("terminal_metadata_matrix/blocking_ministral_3b_tiny_tool", configured, cell(Transport::Blocking, "ministral-3b-latest", Limit::Tiny, Shape::Tool));
    #[tokio::test]
    streaming_mistral_small_tiny_plain_two: ("terminal_metadata_matrix/streaming_mistral_small_tiny_plain_two", configured, cell(Transport::Streaming, "mistral-small-latest", Limit::Tiny, Shape::PlainTwo));
    #[tokio::test]
    streaming_ministral_3b_tiny_plain_one: ("terminal_metadata_matrix/streaming_ministral_3b_tiny_plain_one", configured, cell(Transport::Streaming, "ministral-3b-latest", Limit::Tiny, Shape::PlainOne));
}
