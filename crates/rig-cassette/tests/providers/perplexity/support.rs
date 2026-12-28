use std::future::Future;

use rig::providers::openai::wire::PERPLEXITY;
use rig_test_support::cassette_models::OpenAiModels;

use crate::cassettes::CassetteSpec;
use crate::provider_support::run_openai_cassette;

pub(super) async fn with_perplexity_cassette<F, Fut>(spec: impl Into<CassetteSpec>, test_body: F)
where
    F: FnOnce(OpenAiModels) -> Fut,
    Fut: Future<Output = ()>,
{
    run_openai_cassette(
        "perplexity",
        spec,
        "https://api.perplexity.ai",
        &PERPLEXITY,
        "PERPLEXITY_API_KEY",
        false,
        test_body,
    )
    .await;
}
