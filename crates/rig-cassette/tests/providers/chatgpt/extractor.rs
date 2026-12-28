//! ChatGPT extractor smoke test.

use crate::chatgpt::{LIVE_MODEL, live_client};
use crate::support::{SmokePerson, assert_extractor_smoke};

#[tokio::test]
#[ignore = "requires ChatGPT credentials or existing OAuth cache"]
async fn extractor_smoke() {
    let extractor = rig::AgentBuilder::new(live_client().await.completion(LIVE_MODEL))
        .extractor::<SmokePerson>();

    assert_extractor_smoke(extractor).await;
}
