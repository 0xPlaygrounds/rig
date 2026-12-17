//! Groq agent completion smoke test.

use rig::providers::openai::wire::GROQ;
use rig_test_support::cassette_models::OpenAiModels;

use super::AGENT_MODEL;
use crate::smoke_suites::run_agent_smoke;

#[tokio::test]
#[ignore = "requires GROQ_API_KEY"]
async fn completion_smoke() {
    let groq = OpenAiModels::from_env_for(&GROQ).expect("GROQ_API_KEY should be set");
    run_agent_smoke(groq.completion(AGENT_MODEL)).await;
}
