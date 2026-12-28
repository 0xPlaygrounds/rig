//! Mistral extractor smoke test.

use rig::providers::openai::wire::MISTRAL;
use rig_test_support::cassette_models::OpenAiModels;

use crate::support::{SmokePerson, assert_extractor_smoke};

use super::DEFAULT_MODEL;

#[tokio::test]
#[ignore = "requires MISTRAL_API_KEY"]
async fn extractor_smoke() {
    let client = OpenAiModels::from_env_for(&MISTRAL).expect("MISTRAL_API_KEY should be set");
    let extractor =
        rig::AgentBuilder::new(client.completion(DEFAULT_MODEL)).extractor::<SmokePerson>();

    assert_extractor_smoke(extractor).await;
}
