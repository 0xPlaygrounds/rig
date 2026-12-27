//! Groq extractor smoke test.

use rig::providers::openai::wire::GROQ;
use rig_test_support::cassette_models::OpenAiModels;

use crate::support::{SmokePerson, assert_extractor_smoke};

use super::EXTRACTOR_MODEL;

#[tokio::test]
#[ignore = "requires GROQ_API_KEY"]
async fn extractor_smoke() {
    let groq = OpenAiModels::from_env_for(&GROQ).expect("GROQ_API_KEY should be set");
    let extractor =
        rig::AgentBuilder::new(groq.completion(EXTRACTOR_MODEL)).extractor::<SmokePerson>();

    assert_extractor_smoke(extractor).await;
}
