//! Mistral agent completion smoke test.

use rig::providers::openai::wire::MISTRAL;
use rig_test_support::cassette_models::OpenAiModels;

use super::DEFAULT_MODEL;
use crate::smoke_suites::run_agent_smoke;

#[tokio::test]
#[ignore = "requires MISTRAL_API_KEY"]
async fn completion_smoke() {
    let client = OpenAiModels::from_env_for(&MISTRAL).expect("MISTRAL_API_KEY should be set");
    run_agent_smoke(client.completion(DEFAULT_MODEL)).await;
}
