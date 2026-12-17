use std::future::Future;

use rig::providers::openai::wire::DEEPSEEK;
use rig_test_support::cassette_models::OpenAiModels;

use crate::cassettes::{AccountFailure, CassetteSpec};
use crate::provider_support::{
    finish_openai_started_result, run_openai_cassette, run_openai_cassette_result, start_cassette,
};

pub(super) use crate::provider_support::collect_raw_stream_outcome;

const DEEPSEEK_BASE_URL: &str = "https://api.deepseek.com";

pub(super) async fn with_deepseek_cassette<F, Fut>(spec: impl Into<CassetteSpec>, test_body: F)
where
    F: FnOnce(OpenAiModels) -> Fut,
    Fut: Future<Output = ()>,
{
    run_openai_cassette(
        "deepseek",
        spec,
        DEEPSEEK_BASE_URL,
        &DEEPSEEK,
        "DEEPSEEK_API_KEY",
        true,
        test_body,
    )
    .await;
}

pub(super) async fn with_deepseek_cassette_result<F, Fut, E>(
    spec: impl Into<CassetteSpec>,
    test_body: F,
) -> Result<(), E>
where
    F: FnOnce(OpenAiModels) -> Fut,
    Fut: Future<Output = Result<(), E>>,
{
    run_openai_cassette_result(
        "deepseek",
        spec,
        DEEPSEEK_BASE_URL,
        &DEEPSEEK,
        "DEEPSEEK_API_KEY",
        false,
        test_body,
    )
    .await
}

pub(super) async fn with_deepseek_cassette_bogus_key_result<F, Fut, E>(
    spec: impl Into<CassetteSpec>,
    test_body: F,
) -> Result<(), E>
where
    F: FnOnce(OpenAiModels) -> Fut,
    Fut: Future<Output = Result<(), E>>,
{
    let cassette = start_cassette("deepseek", spec, DEEPSEEK_BASE_URL).await;
    cassette.expect_account_failure(AccountFailure::Auth);
    finish_openai_started_result(cassette, &DEEPSEEK, "sk-invalid-edge-matrix-key", test_body).await
}
