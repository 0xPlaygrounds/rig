use std::future::Future;

use rig::providers::openai::wire::{OpenAIConfig, Route};
use rig_test_support::cassette_models::OpenAiModels;

use crate::cassettes::CassetteSpec;
use crate::provider_support::run_cassette;

pub(super) const DEFAULT_BASE_URL: &str = "http://127.0.0.1:1234/v1";
pub(super) const DEFAULT_API_KEY: &str = "local";
pub(super) const DEFAULT_MODEL: &str = "Qwen/Qwen3-4B";
pub(super) const SYSTEM_PROMPT: &str =
    "You are concise. Include a few details so streaming is visible.";

pub(super) fn model_name() -> String {
    std::env::var("MISTRALRS_MODEL").unwrap_or_else(|_| DEFAULT_MODEL.to_string())
}

fn server() -> (String, String) {
    (
        std::env::var("MISTRALRS_BASE_URL").unwrap_or_else(|_| DEFAULT_BASE_URL.to_string()),
        std::env::var("MISTRALRS_API_KEY").unwrap_or_else(|_| DEFAULT_API_KEY.to_string()),
    )
}

pub(super) async fn with_mistralrs_cassette<F, Fut>(spec: impl Into<CassetteSpec>, test_body: F)
where
    F: FnOnce(OpenAiModels) -> Fut,
    Fut: Future<Output = ()>,
{
    let (upstream, api_key) = server();
    run_cassette(
        "mistralrs",
        spec,
        &upstream,
        false,
        |c| {
            OpenAiModels::new(
                OpenAIConfig::new(api_key).with_base_url(c.base_url()),
                rig_test_support::cassettes::local_http(),
            )
        },
        test_body,
    )
    .await;
}

pub(super) async fn with_mistralrs_completions_cassette<F, Fut>(
    spec: impl Into<CassetteSpec>,
    test_body: F,
) where
    F: FnOnce(OpenAiModels) -> Fut,
    Fut: Future<Output = ()>,
{
    let (upstream, api_key) = server();
    run_cassette(
        "mistralrs",
        spec,
        &upstream,
        false,
        |c| {
            OpenAiModels::new(
                OpenAIConfig::new(api_key)
                    .with_base_url(c.base_url())
                    .with_route(Route::Chat),
                rig_test_support::cassettes::local_http(),
            )
        },
        test_body,
    )
    .await;
}

pub(super) async fn with_mistralrs_raw_cassette<F, Fut>(spec: impl Into<CassetteSpec>, test_body: F)
where
    F: FnOnce(String) -> Fut,
    Fut: Future<Output = ()>,
{
    let (upstream, _) = server();
    run_cassette(
        "mistralrs",
        spec,
        &upstream,
        false,
        |c| c.base_url(),
        test_body,
    )
    .await;
}
