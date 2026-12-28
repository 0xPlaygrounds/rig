use std::future::Future;

use rig::providers::openai::wire::MISTRAL;
use rig_test_support::cassette_models::OpenAiModels;

use crate::cassettes::{AccountFailure, CassetteSpec};
use crate::provider_support::{
    finish_openai_started_result, run_openai_cassette, run_openai_cassette_result, start_cassette,
};

const MISTRAL_BASE_URL: &str = "https://api.mistral.ai";

pub(super) async fn with_mistral_cassette<F, Fut>(spec: impl Into<CassetteSpec>, test_body: F)
where
    F: FnOnce(OpenAiModels) -> Fut,
    Fut: Future<Output = ()>,
{
    run_openai_cassette(
        "mistral",
        spec,
        MISTRAL_BASE_URL,
        &MISTRAL,
        "MISTRAL_API_KEY",
        false,
        test_body,
    )
    .await;
}

pub(super) async fn with_mistral_cassette_result<F, Fut, E>(
    spec: impl Into<CassetteSpec>,
    test_body: F,
) -> Result<(), E>
where
    F: FnOnce(OpenAiModels) -> Fut,
    Fut: Future<Output = Result<(), E>>,
{
    run_openai_cassette_result(
        "mistral",
        spec,
        MISTRAL_BASE_URL,
        &MISTRAL,
        "MISTRAL_API_KEY",
        true,
        test_body,
    )
    .await
}

pub(super) async fn with_mistral_cassette_bogus_key_result<F, Fut, E>(
    spec: impl Into<CassetteSpec>,
    test_body: F,
) -> Result<(), E>
where
    F: FnOnce(OpenAiModels) -> Fut,
    Fut: Future<Output = Result<(), E>>,
{
    let cassette = start_cassette("mistral", spec, MISTRAL_BASE_URL).await;
    cassette.expect_account_failure(AccountFailure::Auth);
    finish_openai_started_result(cassette, &MISTRAL, "invalid-edge-matrix-key", test_body).await
}
