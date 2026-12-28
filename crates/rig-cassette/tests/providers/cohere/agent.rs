//! Cohere agent completion smoke test.

use rig::providers::cohere;
use rig_test_support::cassette_models::CohereModels;

use crate::smoke_suites::run_agent_smoke;

#[tokio::test]
#[ignore = "requires COHERE_API_KEY"]
async fn completion_smoke() {
    let cohere = CohereModels::from_env().expect("config should build from env");
    run_agent_smoke(cohere.completion(cohere::COMMAND_A_03_2025)).await;
}
