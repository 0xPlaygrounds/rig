use std::future::Future;

use rig::providers::openai::wire::{OPENROUTER, OpenAIConfig, Route};
use rig::typesafeai::{Jev, JevConfig};
use rig_test_support::cassette_models::OpenAiModels;

use crate::cassettes::CassetteSpec;
use crate::provider_support::{
    openai_models, run_cassette, run_cassette_checked, run_cassette_result, run_openai_cassette,
    run_openai_cassette_result,
};

const OPENROUTER_BASE_URL: &str = "https://openrouter.ai/api/v1";

pub(super) async fn with_openrouter_cassette<F, Fut>(spec: impl Into<CassetteSpec>, test_body: F)
where
    F: FnOnce(OpenAiModels) -> Fut,
    Fut: Future<Output = ()>,
{
    run_openai_cassette(
        "openrouter",
        spec,
        OPENROUTER_BASE_URL,
        &OPENROUTER,
        "OPENROUTER_API_KEY",
        true,
        test_body,
    )
    .await;
}

pub(super) async fn with_openrouter_checked_cassette<F, Fut>(
    spec: impl Into<CassetteSpec>,
    test_body: F,
    check: impl FnOnce(&std::path::Path, &str),
) where
    F: FnOnce(OpenAiModels) -> Fut,
    Fut: Future<Output = ()>,
{
    run_cassette_checked(
        "openrouter",
        spec,
        OPENROUTER_BASE_URL,
        |c| openai_models(&OPENROUTER, c.api_key("OPENROUTER_API_KEY"), c.base_url()),
        test_body,
        check,
    )
    .await;
}

pub(super) async fn with_openrouter_cassette_result<F, Fut, E>(
    spec: impl Into<CassetteSpec>,
    test_body: F,
) -> Result<(), E>
where
    F: FnOnce(OpenAiModels) -> Fut,
    Fut: Future<Output = Result<(), E>>,
{
    run_openai_cassette_result(
        "openrouter",
        spec,
        OPENROUTER_BASE_URL,
        &OPENROUTER,
        "OPENROUTER_API_KEY",
        false,
        test_body,
    )
    .await
}

pub(super) async fn with_openrouter_jev_cassette_result<F, Fut, E>(
    spec: impl Into<CassetteSpec>,
    configure: impl FnOnce(JevConfig) -> JevConfig,
    test_body: F,
) -> Result<(), E>
where
    F: FnOnce(Jev) -> Fut,
    Fut: Future<Output = Result<(), E>>,
{
    run_cassette_result(
        "openrouter",
        spec,
        OPENROUTER_BASE_URL,
        false,
        |c| {
            configure(
                JevConfig::new(c.api_key("OPENROUTER_API_KEY"))
                    .model("typesafe/jev-1.13")
                    .with_endpoint(format!("{}/systemone", c.base_url())),
            )
            .connect(rig_test_support::cassettes::local_http())
        },
        test_body,
    )
    .await
}

pub(super) async fn with_openrouter_openai_cassette<F, Fut>(
    spec: impl Into<CassetteSpec>,
    test_body: F,
) where
    F: FnOnce(OpenAiModels) -> Fut,
    Fut: Future<Output = ()>,
{
    run_cassette(
        "openrouter",
        spec,
        OPENROUTER_BASE_URL,
        false,
        |c| {
            OpenAiModels::new(
                OpenAIConfig::with_key(&OPENROUTER, c.api_key("OPENROUTER_API_KEY"))
                    .with_base_url(c.base_url())
                    .with_route(Route::Responses),
                rig_test_support::cassettes::local_http(),
            )
        },
        test_body,
    )
    .await;
}

pub(super) fn pinned_order(providers: &[&str]) -> rig::completion::ProviderOptions {
    rig::completion::ProviderOptions::new().set(
        rig::providers::openrouter::extension::PROVIDER,
        rig::providers::openrouter::extension::ProviderPreferences::new()
            .order(providers.iter().copied())
            .allow_fallbacks(false),
    )
}
