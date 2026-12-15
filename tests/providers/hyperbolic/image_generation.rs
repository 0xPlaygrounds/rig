//! Hyperbolic image generation smoke test.

use rig::providers::hyperbolic;

use crate::support::{IMAGE_PROMPT, assert_nonempty_bytes};
use rig::image_generation::ImageGenerationRequest;

#[tokio::test]
#[ignore = "requires HYPERBOLIC_API_KEY"]
async fn image_generation_smoke() {
    let provider = hyperbolic::from_env().expect("config should build from env");
    let model = provider.image_generation(hyperbolic::SDXL_TURBO);

    let response = model
        .call(
            ImageGenerationRequest::new(IMAGE_PROMPT)
                .width(1024)
                .height(1024),
        )
        .await
        .expect("image generation should succeed");

    assert_nonempty_bytes(&response.image);
}
