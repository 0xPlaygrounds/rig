//! Anthropic model listing smoke test.

use super::super::support::{with_anthropic_cassette, with_anthropic_cassette_bogus_key};
use crate::smoke_suites::assert_list_models_rejected_error;

#[tokio::test]
async fn list_models_smoke() {
    with_anthropic_cassette("models/list_models_smoke", |c| async move {
        let models = c
            .list_models()
            .await
            .expect("listing Anthropic models should succeed");
        assert!(
            !models.is_empty(),
            "expected Anthropic to return at least one model"
        );
    })
    .await;
}

#[tokio::test]
async fn list_models_rejected_key_reports_api_error_with_context() {
    with_anthropic_cassette_bogus_key(
        "models/list_models_rejected_key_reports_api_error_with_context",
        |c| async move {
            let error = c
                .list_models()
                .await
                .expect_err("a bogus key must not list models");
            assert_list_models_rejected_error(
                &error,
                401,
                &["provider=anthropic", "path=/v1/models", "status 401"],
            )
            .unwrap();
        },
    )
    .await;
}

mod sonnet_5_5;
