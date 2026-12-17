use std::future::Future;

use rig::providers::openai::wire::{OpenAIConfig, VENICE};
use rig::providers::venice;
use rig_test_support::cassette_models::OpenAiModels;

use crate::cassettes::CassetteSpec;
use crate::provider_support::{
    run_direct_cassette, run_openai_cassette, run_openai_cassette_result,
};

const VENICE_BASE_URL: &str = venice::VENICE_API_BASE_URL;

pub(super) async fn with_venice_cassette<F, Fut>(spec: impl Into<CassetteSpec>, test_body: F)
where
    F: FnOnce(OpenAiModels) -> Fut,
    Fut: Future<Output = ()>,
{
    run_openai_cassette(
        "venice",
        spec,
        VENICE_BASE_URL,
        &VENICE,
        "VENICE_API_KEY",
        true,
        test_body,
    )
    .await;
}

pub(super) async fn with_venice_direct_cassette<F, Fut>(spec: impl Into<CassetteSpec>, test_body: F)
where
    F: FnOnce(OpenAiModels) -> Fut,
    Fut: Future<Output = ()>,
{
    run_direct_cassette(
        "venice",
        spec,
        VENICE_BASE_URL,
        |c| {
            OpenAiModels::new(
                OpenAIConfig::with_key(&VENICE, c.api_key("VENICE_API_KEY"))
                    .with_base_url(c.base_url()),
                c.direct_http(),
            )
        },
        test_body,
    )
    .await;
}

pub(super) async fn with_venice_cassette_result<F, Fut, E>(
    spec: impl Into<CassetteSpec>,
    test_body: F,
) -> Result<(), E>
where
    F: FnOnce(OpenAiModels) -> Fut,
    Fut: Future<Output = Result<(), E>>,
{
    run_openai_cassette_result(
        "venice",
        spec,
        VENICE_BASE_URL,
        &VENICE,
        "VENICE_API_KEY",
        false,
        test_body,
    )
    .await
}
