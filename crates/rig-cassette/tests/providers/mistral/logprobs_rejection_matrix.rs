//! Live Mistral logprobs rejection controls.
//!
//! Mistral's API documents no chat-completions logprobs contract, and both accessible chat
//! families reject the OpenAI-compatible request field with error code 3051 (`Logprobs are not
//! enabled for this model`). These controls keep the live evidence for testing terminal
//! metadata in `terminal_metadata_matrix.rs` instead of successful logprobs.
//!
//! The space is transport and model (`mistral-small-latest`, `ministral-3b-latest`). The field
//! is rejected before generation, so `top_logprobs` has no further reachable state: every cell
//! fixes it at `2` and asserts the same typed error. Each test maps to
//! `crates/rig-cassette/fixtures/cassettes/mistral/logprobs_rejection_matrix/<test-name>.yaml`.

use rig_test_support::cassette_models::OpenAiModels;

use anyhow::{Context, Result, bail};
use futures::StreamExt as _;
use serde_json::{Value, json};

use super::support::with_mistral_cassette_result;
use rig::completion::CompletionRequest;
use rig::error::ProviderError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Transport {
    Blocking,
    Streaming,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Model {
    Ministral3b,
}

#[derive(Clone, Copy, Debug)]
struct Cell {
    transport: Transport,
    model: Model,
}

fn model_name(model: Model) -> &'static str {
    match model {
        Model::Ministral3b => "ministral-3b-latest",
    }
}

async fn run_cell(
    client: OpenAiModels,
    cell: Cell,
    observed: &mut Option<ProviderError>,
) -> Result<()> {
    let model = client.completion(model_name(cell.model));
    let request = CompletionRequest::new("Reply with exactly: cobalt")
        .additional_params(json!({ "logprobs": true, "top_logprobs": 2 }))
        .max_tokens(8);

    // A stream can fail at the handshake or on the first error item.
    let error = match cell.transport {
        Transport::Blocking => match model.call(request).await {
            Ok(_) => bail!("Mistral unexpectedly accepted blocking logprobs"),
            Err(error) => error,
        },
        Transport::Streaming => match model.stream(request) {
            Err(error) => error,
            Ok(mut stream) => loop {
                match stream.next().await {
                    Some(Err(error)) => break error,
                    Some(Ok(_)) => continue,
                    None => bail!("Mistral stream ended without rejecting logprobs"),
                }
            },
        },
    };

    *observed = Some(error);
    Ok(())
}

fn recorded_request(scenario: &str) -> Value {
    crate::cassettes::recorded_json_request("mistral", scenario)
}

fn recorded_response(scenario: &str) -> Value {
    crate::cassettes::recorded_json_response("mistral", scenario)
}

fn assert_cell(scenario: &str, cell: Cell, observed: Option<ProviderError>) {
    let request = recorded_request(scenario);
    assert_eq!(request["model"], model_name(cell.model), "{scenario}");
    assert_eq!(request["logprobs"], true, "{scenario}: request premise");
    assert_eq!(
        request["top_logprobs"], 2,
        "{scenario}: top-logprobs premise"
    );
    assert_eq!(request["max_tokens"], 8, "{scenario}: bounded probe");
    assert_eq!(
        request["stream"].as_bool().unwrap_or(false),
        cell.transport == Transport::Streaming,
        "{scenario}: transport"
    );

    let response = recorded_response(scenario);
    assert_eq!(response["object"], "error", "{scenario}: error envelope");
    assert_eq!(response["code"], "3051", "{scenario}: rejection code");
    let message = response["message"]
        .as_str()
        .context("recorded Mistral error should have a message")
        .expect("recorded Mistral error message");
    assert!(
        message.contains("Logprobs are not enabled"),
        "{scenario}: rejection message: {message}"
    );

    let error = observed.expect("test body should capture the provider error");
    assert_eq!(
        error.provider_response_json().expect("error envelope"),
        Some(response),
        "{scenario}"
    );
    let display = error.to_string();
    assert!(
        !display.contains("3051") && !display.contains("Logprobs are not enabled"),
        "{scenario}: {display}"
    );
}

#[tokio::test]
async fn blocking_ministral_3b() -> Result<()> {
    const S: &str = "logprobs_rejection_matrix/blocking_ministral_3b";
    let cell = Cell {
        transport: Transport::Blocking,
        model: Model::Ministral3b,
    };
    let mut observed = None;
    with_mistral_cassette_result(
        "logprobs_rejection_matrix/blocking_ministral_3b",
        |client| run_cell(client, cell, &mut observed),
    )
    .await?;
    assert_cell(S, cell, observed);
    Ok(())
}

#[tokio::test]
async fn streaming_ministral_3b() -> Result<()> {
    const S: &str = "logprobs_rejection_matrix/streaming_ministral_3b";
    let cell = Cell {
        transport: Transport::Streaming,
        model: Model::Ministral3b,
    };
    let mut observed = None;
    with_mistral_cassette_result(
        "logprobs_rejection_matrix/streaming_ministral_3b",
        |client| run_cell(client, cell, &mut observed),
    )
    .await?;
    assert_cell(S, cell, observed);
    Ok(())
}
