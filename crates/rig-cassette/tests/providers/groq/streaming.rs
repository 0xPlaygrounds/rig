//! Groq streaming smoke test.

use rig::providers::openai::wire::GROQ;
use rig_test_support::cassette_models::OpenAiModels;

use super::STREAMING_MODEL;
use crate::smoke_suites::run_streaming_smoke;

#[tokio::test]
#[ignore = "requires GROQ_API_KEY"]
async fn streaming_smoke() {
    let groq = OpenAiModels::from_env_for(&GROQ).expect("GROQ_API_KEY should be set");
    run_streaming_smoke(groq.completion(STREAMING_MODEL)).await;
}
