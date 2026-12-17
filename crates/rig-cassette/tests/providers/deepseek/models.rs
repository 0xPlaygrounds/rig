//! DeepSeek model listing smoke test.

use super::support::{with_deepseek_cassette, with_deepseek_cassette_bogus_key_result};
use crate::smoke_suites::assert_list_models_rejected_error;

#[tokio::test]
async fn list_models_smoke() {
    with_deepseek_cassette("models/list_models_smoke", |c| async move {
        let models = c
            .list_models()
            .await
            .expect("listing DeepSeek models should succeed");
        assert!(
            !models.is_empty(),
            "expected DeepSeek to return at least one model"
        );
        assert!(
            models
                .iter()
                .any(|m| m.owned_by.as_deref() == Some("deepseek"))
        );
    })
    .await;
}

#[tokio::test]
async fn list_models_rejected_key_reports_api_error_with_context() -> anyhow::Result<()> {
    with_deepseek_cassette_bogus_key_result(
        "models/list_models_rejected_key_reports_api_error_with_context",
        |c| async move {
            let error = c
                .list_models()
                .await
                .expect_err("a bogus key must not list models");
            assert_list_models_rejected_error(
                &error,
                401,
                &["provider=deepseek", "path=/models", "status 401"],
            )
        },
    )
    .await
}
