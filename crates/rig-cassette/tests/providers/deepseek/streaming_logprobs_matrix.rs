//! Matrix for streamed Chat Completions log probabilities on DeepSeek.

use std::sync::{Arc, Mutex};

use anyhow::Result;
use rig::completion::{CompletionRequest, GenerationOptions, Reasoning};
use rig::providers::deepseek;
use rig_test_support::cassette_models::OpenAiModels;
use serde_json::json;

use super::support::with_deepseek_cassette_result;
use crate::chat_matrices::{
    LogprobsObservation, Termination, Top, Transport, assert_logprobs_cell, run_logprobs_cell,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Thinking {
    Disabled,
    Low,
}

#[derive(Clone, Copy, Debug)]
struct Cell {
    transport: Transport,
    thinking: Thinking,
    termination: Termination,
    top: Top,
}

fn cell(transport: Transport, thinking: Thinking, termination: Termination, top: Top) -> Cell {
    Cell {
        transport,
        thinking,
        termination,
        top,
    }
}

async fn run_cell(
    client: OpenAiModels,
    c: Cell,
    observed: Arc<Mutex<Option<LogprobsObservation>>>,
) -> Result<()> {
    let options = match c.thinking {
        Thinking::Disabled => GenerationOptions::default().reasoning(Reasoning::Off),
        Thinking::Low => GenerationOptions::default(),
    };
    let mut params = match c.thinking {
        Thinking::Disabled => json!({ "logprobs": true }),
        Thinking::Low => json!({ "reasoning_effort": "low", "logprobs": true }),
    };
    match c.top {
        Top::Absent => {}
        Top::Zero => params["top_logprobs"] = json!(0),
        Top::Two => params["top_logprobs"] = json!(2),
    }
    let prompt = match (c.thinking, c.termination) {
        (Thinking::Disabled, Termination::Stop) => "Reply with exactly: cobalt",
        (Thinking::Disabled, Termination::Length) => {
            "Write the English alphabet in order without spaces."
        }
        (Thinking::Low, Termination::Stop) => "What is 17 + 25? Answer with only the number.",
        (Thinking::Low, Termination::Length) => {
            "Work out 17 + 25 carefully, then answer with only the number."
        }
    };
    let max_tokens = match (c.thinking, c.termination) {
        (_, Termination::Length) => 1,
        (Thinking::Disabled, Termination::Stop) => 8,
        (Thinking::Low, Termination::Stop) => 64,
    };
    let req = CompletionRequest::new(prompt)
        .options(options)
        .additional_params(params)
        .max_tokens(max_tokens);
    run_logprobs_cell(
        client.completion(deepseek::DEEPSEEK_V4_FLASH),
        req,
        c.transport,
        observed,
    )
    .await
}

fn assert_cell(scenario: &str, c: Cell, observed: Arc<Mutex<Option<LogprobsObservation>>>) {
    let request = crate::cassettes::recorded_json_request("deepseek", scenario);
    match c.thinking {
        Thinking::Disabled => assert_eq!(request["thinking"]["type"], "disabled", "{scenario}"),
        Thinking::Low => assert_eq!(request["reasoning_effort"], "low", "{scenario}"),
    }
    assert_logprobs_cell(
        "deepseek",
        scenario,
        c.transport,
        c.termination,
        c.top,
        observed,
    );
}

crate::matrix::case_matrix! {
    wrapper: with_deepseek_cassette_result, family: streaming_logprobs_matrix_case;
    #[tokio::test]
    blocking_disabled_stop_top_zero: ("streaming_logprobs_matrix/blocking_disabled_stop_top_zero", configured, cell(Transport::Blocking, Thinking::Disabled, Termination::Stop, Top::Zero));
    #[tokio::test]
    blocking_disabled_length_top_absent: ("streaming_logprobs_matrix/blocking_disabled_length_top_absent", configured, cell(Transport::Blocking, Thinking::Disabled, Termination::Length, Top::Absent));
    #[tokio::test]
    blocking_low_length_top_absent: ("streaming_logprobs_matrix/blocking_low_length_top_absent", configured, cell(Transport::Blocking, Thinking::Low, Termination::Length, Top::Absent));
    #[tokio::test]
    blocking_low_length_top_two: ("streaming_logprobs_matrix/blocking_low_length_top_two", configured, cell(Transport::Blocking, Thinking::Low, Termination::Length, Top::Two));
    #[tokio::test]
    streaming_disabled_length_top_absent: ("streaming_logprobs_matrix/streaming_disabled_length_top_absent", configured, cell(Transport::Streaming, Thinking::Disabled, Termination::Length, Top::Absent));
    #[tokio::test]
    streaming_disabled_length_top_two: ("streaming_logprobs_matrix/streaming_disabled_length_top_two", configured, cell(Transport::Streaming, Thinking::Disabled, Termination::Length, Top::Two));
    #[tokio::test]
    streaming_low_length_top_absent: ("streaming_logprobs_matrix/streaming_low_length_top_absent", configured, cell(Transport::Streaming, Thinking::Low, Termination::Length, Top::Absent));
    #[tokio::test]
    streaming_low_length_top_two: ("streaming_logprobs_matrix/streaming_low_length_top_two", configured, cell(Transport::Streaming, Thinking::Low, Termination::Length, Top::Two));
}
