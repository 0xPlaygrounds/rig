//! Matrix for streamed Chat Completions log probabilities on OpenAI.

use std::sync::{Arc, Mutex};

use anyhow::Result;
use rig::completion::{CompletionRequest, ProviderOptions};
use rig::providers::openai::extension::{LOGPROBS, chat};

use super::super::support::{OpenAiCassette, with_openai_cassette_result};
use crate::chat_matrices::{
    LogprobsObservation, Termination, Top, Transport, assert_logprobs_cell, run_logprobs_cell,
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
    client: OpenAiCassette,
    c: Cell,
    observed: Arc<Mutex<Option<LogprobsObservation>>>,
) -> Result<()> {
    let mut opts = ProviderOptions::new().set(LOGPROBS, true);
    if c.top == Top::Zero {
        opts = opts.set(chat::TOP_LOGPROBS, 0);
    }
    let prompt = match c.termination {
        Termination::Stop => "What is 17 + 25? Answer with only the number.",
        Termination::Length => "Work out 17 + 25 carefully, then answer with only the number.",
    };
    let max_tokens = if c.termination == Termination::Length {
        1
    } else {
        8
    };
    let req = CompletionRequest::new(prompt)
        .provider_options(opts)
        .max_tokens(max_tokens);
    run_logprobs_cell(client.openai.chat(c.model), req, c.transport, observed).await
}

fn assert_cell(scenario: &str, c: Cell, observed: Arc<Mutex<Option<LogprobsObservation>>>) {
    let request = crate::cassettes::recorded_json_request("openai", scenario);
    assert_eq!(request["model"], c.model, "{scenario}");
    assert_logprobs_cell(
        "openai",
        scenario,
        c.transport,
        c.termination,
        c.top,
        observed,
    );
}

crate::matrix::case_matrix! {
    wrapper: with_openai_cassette_result, family: streaming_logprobs_matrix_case;
    #[tokio::test]
    blocking_gpt_4_1_mini_stop_top_absent: ("chat_streaming_logprobs_matrix/blocking_gpt_4_1_mini_stop_top_absent", configured, cell(Transport::Blocking, "gpt-4.1-mini", Termination::Stop, Top::Absent));
    #[tokio::test]
    blocking_gpt_4_1_mini_length_top_zero: ("chat_streaming_logprobs_matrix/blocking_gpt_4_1_mini_length_top_zero", configured, cell(Transport::Blocking, "gpt-4.1-mini", Termination::Length, Top::Zero));
    #[tokio::test]
    streaming_gpt_4_1_mini_stop_top_absent: ("chat_streaming_logprobs_matrix/streaming_gpt_4_1_mini_stop_top_absent", configured, cell(Transport::Streaming, "gpt-4.1-mini", Termination::Stop, Top::Absent));
    #[tokio::test]
    streaming_gpt_4_1_mini_length_top_zero: ("chat_streaming_logprobs_matrix/streaming_gpt_4_1_mini_length_top_zero", configured, cell(Transport::Streaming, "gpt-4.1-mini", Termination::Length, Top::Zero));
}
