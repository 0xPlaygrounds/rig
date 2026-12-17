//! Groq multi-extract regression coverage.

use anyhow::Result;
use rig::providers::openai::wire::GROQ;
use rig_test_support::cassette_models::OpenAiModels;

use super::{MULTI_EXTRACT_NAMES_MODEL, MULTI_EXTRACT_SENTIMENT_MODEL, MULTI_EXTRACT_TOPICS_MODEL};
use crate::smoke_suites::{MULTI_EXTRACT_MODERN_INPUTS, run_multi_extract_basic};

#[tokio::test]
#[ignore = "requires GROQ_API_KEY"]
async fn batch_multi_extract_chain() -> Result<()> {
    let groq = OpenAiModels::from_env_for(&GROQ).expect("GROQ_API_KEY should be set");
    run_multi_extract_basic(
        [
            rig::AgentBuilder::new(groq.completion(MULTI_EXTRACT_NAMES_MODEL)),
            rig::AgentBuilder::new(groq.completion(MULTI_EXTRACT_TOPICS_MODEL)),
            rig::AgentBuilder::new(groq.completion(MULTI_EXTRACT_SENTIMENT_MODEL)),
        ],
        MULTI_EXTRACT_MODERN_INPUTS,
    )
    .await
}
