//! Groq model listing smoke test.

use anyhow::Result;
use rig::providers::openai::wire::GROQ;

use super::support::{with_groq_cassette_bogus_key_result, with_groq_cassette_result};
use crate::smoke_suites::assert_list_models_rejected_error;

#[tokio::test]
async fn list_models_smoke() -> Result<()> {
    with_groq_cassette_result("models/list_models_smoke", |c| async move {
        let models = c.list_models().await?;
        anyhow::ensure!(
            !models.is_empty(),
            "expected Groq to return at least one model"
        );
        anyhow::ensure!(models.data.iter().all(|m| !m.id.is_empty()));
        anyhow::ensure!(models.data.iter().any(|m| m.owned_by.is_some()));
        anyhow::ensure!(models.data.iter().any(|m| m.context_length.is_some()));
        Ok::<_, anyhow::Error>(())
    })
    .await
}

#[tokio::test]
async fn list_models_rejected_key_reports_api_error_with_context() -> Result<()> {
    with_groq_cassette_bogus_key_result(
        "models/list_models_rejected_key_reports_api_error_with_context",
        |c| async move {
            let error = c
                .list_models()
                .await
                .expect_err("a bogus key must not list models");
            let provider = format!("provider={}", GROQ.name);
            assert_list_models_rejected_error(
                &error,
                401,
                &[
                    provider.as_str(),
                    GROQ.quirks.models_path,
                    "status 401",
                    "Invalid API Key",
                ],
            )
        },
    )
    .await
}
