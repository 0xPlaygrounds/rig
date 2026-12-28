use std::future::Future;

use rig::providers::xai;
use rig_test_support::cassette_models::OpenAiModels;

use crate::cassettes::{AccountFailure, CassetteSpec};
use crate::provider_support::{
    finish_openai_started, run_openai_cassette, run_openai_cassette_result, start_cassette,
};

const XAI_BASE_URL: &str = "https://api.x.ai";

pub(super) async fn with_xai_cassette<F, Fut>(spec: impl Into<CassetteSpec>, test_body: F)
where
    F: FnOnce(OpenAiModels) -> Fut,
    Fut: Future<Output = ()>,
{
    run_openai_cassette(
        "xai",
        spec,
        XAI_BASE_URL,
        &xai::DIALECT,
        "XAI_API_KEY",
        true,
        test_body,
    )
    .await;
}

pub(super) async fn with_xai_cassette_result<F, Fut, E>(
    spec: impl Into<CassetteSpec>,
    test_body: F,
) -> Result<(), E>
where
    F: FnOnce(OpenAiModels) -> Fut,
    Fut: Future<Output = Result<(), E>>,
{
    run_openai_cassette_result(
        "xai",
        spec,
        XAI_BASE_URL,
        &xai::DIALECT,
        "XAI_API_KEY",
        false,
        test_body,
    )
    .await
}

pub(super) async fn with_xai_cassette_bogus_key<F, Fut>(spec: impl Into<CassetteSpec>, test_body: F)
where
    F: FnOnce(OpenAiModels) -> Fut,
    Fut: Future<Output = ()>,
{
    let cassette = start_cassette("xai", spec, XAI_BASE_URL).await;
    cassette.expect_account_failure(AccountFailure::Auth);
    finish_openai_started(
        cassette,
        &xai::DIALECT,
        "xai-invalid-edge-matrix-key",
        test_body,
    )
    .await;
}
