//! Matrix for streamed Chat Completions log probabilities on OpenRouter.

use std::sync::{Arc, Mutex};

use anyhow::Result;
use rig::completion::CompletionRequest;
use rig_test_support::cassette_models::OpenAiModels;
use serde_json::json;

use super::super::support::{pinned_order, with_openrouter_cassette_result};
use crate::chat_matrices::{
    LogprobsObservation, Termination, Top, Transport, assert_logprobs_cell,
    assert_openrouter_upstream, run_logprobs_cell,
};

#[derive(Clone, Copy, Debug)]
struct Cell {
    transport: Transport,
    model: &'static str,
    termination: Termination,
    top: Top,
}

fn cell(transport: Transport, model: &'static str, termination: Termination, top: Top) -> Cell {
    Cell {
        transport,
        model,
        termination,
        top,
    }
}

async fn run_cell(
    client: OpenAiModels,
    c: Cell,
    observed: Arc<Mutex<Option<LogprobsObservation>>>,
) -> Result<()> {
    let mut params = json!({ "logprobs": true });
    match c.top {
        Top::Absent => {}
        Top::Zero => params["top_logprobs"] = json!(0),
        Top::Two => params["top_logprobs"] = json!(2),
    }
    let prompt = match (c.model, c.termination) {
        ("openai/gpt-4o-mini", Termination::Stop) => "Reply with exactly: cobalt",
        (_, Termination::Length) => "Write the word cobalt exactly 100 times, separated by spaces.",
        (_, Termination::Stop) => "What is 17 + 25? Answer with only the number.",
    };
    let max_tokens = if c.termination == Termination::Length {
        1
    } else {
        8
    };
    let req = CompletionRequest::new(prompt)
        .provider_options(pinned_order(&["OpenAI"]))
        .additional_params(params)
        .max_tokens(max_tokens);
    run_logprobs_cell(client.completion(c.model), req, c.transport, observed).await
}

fn assert_cell(scenario: &str, c: Cell, observed: Arc<Mutex<Option<LogprobsObservation>>>) {
    let request = crate::cassettes::recorded_json_request("openrouter", scenario);
    assert_eq!(request["model"], c.model, "{scenario}");
    assert_openrouter_upstream("openrouter", scenario, c.transport);
    assert_logprobs_cell(
        "openrouter",
        scenario,
        c.transport,
        c.termination,
        c.top,
        observed,
    );
}

crate::matrix::case_matrix! {
    wrapper: with_openrouter_cassette_result, family: streaming_logprobs_matrix_case;
    #[tokio::test]
    blocking_gpt_4o_mini_length_top_zero: ("streaming_logprobs_matrix/blocking_gpt_4o_mini_length_top_zero", configured, cell(Transport::Blocking, "openai/gpt-4o-mini", Termination::Length, Top::Zero));
    #[tokio::test]
    blocking_gpt_4_1_mini_stop_top_absent: ("streaming_logprobs_matrix/blocking_gpt_4_1_mini_stop_top_absent", configured, cell(Transport::Blocking, "openai/gpt-4.1-mini", Termination::Stop, Top::Absent));
    #[tokio::test]
    streaming_gpt_4_1_mini_stop_top_absent: ("streaming_logprobs_matrix/streaming_gpt_4_1_mini_stop_top_absent", configured, cell(Transport::Streaming, "openai/gpt-4.1-mini", Termination::Stop, Top::Absent));
    #[tokio::test]
    streaming_gpt_4_1_mini_stop_top_two: ("streaming_logprobs_matrix/streaming_gpt_4_1_mini_stop_top_two", configured, cell(Transport::Streaming, "openai/gpt-4.1-mini", Termination::Stop, Top::Two));
}
