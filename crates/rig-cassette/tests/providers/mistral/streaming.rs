//! Mistral streaming coverage, including the migrated example path.

use rig::providers::openai::wire::MISTRAL;
use rig_test_support::cassette_models::OpenAiModels;

use super::DEFAULT_MODEL;
use crate::smoke_suites::{run_example_streaming_prompt, run_streaming_smoke};

#[tokio::test]
#[ignore = "requires MISTRAL_API_KEY"]
async fn streaming_smoke() {
    let client = OpenAiModels::from_env_for(&MISTRAL).expect("MISTRAL_API_KEY should be set");
    run_streaming_smoke(client.completion(DEFAULT_MODEL)).await;
}

#[tokio::test]
#[ignore = "requires MISTRAL_API_KEY"]
async fn example_streaming_prompt() {
    let client = OpenAiModels::from_env_for(&MISTRAL).expect("MISTRAL_API_KEY should be set");
    run_example_streaming_prompt(client.completion(DEFAULT_MODEL)).await;
}
