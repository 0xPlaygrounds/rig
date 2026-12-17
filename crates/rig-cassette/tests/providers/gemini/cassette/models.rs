//! Gemini model listing smoke test.

use super::super::support::{with_gemini_cassette, with_gemini_cassette_bogus_key};
use crate::smoke_suites::assert_list_models_rejected_error;

#[tokio::test]
async fn list_models_smoke() {
    with_gemini_cassette("models/list_models_smoke", |c| async move {
        let models = c
            .list_models()
            .await
            .expect("listing Gemini models should succeed");
        assert!(
            !models.is_empty(),
            "expected Gemini to return at least one model"
        );
        let flash = models
            .iter()
            .find(|m| m.id == "gemini-2.5-flash")
            .expect("should contain gemini-2.5-flash");
        assert_eq!(flash.max_output_tokens, Some(65_536));
        assert_eq!(flash.context_length, Some(1_048_576));
        assert!(
            models
                .iter()
                .filter(|m| m.max_output_tokens.is_some())
                .count()
                > 40
        );
    })
    .await;
}

#[tokio::test]
async fn list_models_rejected_key_reports_api_error_with_context() {
    with_gemini_cassette_bogus_key(
        "models/list_models_rejected_key_reports_api_error_with_context",
        |c| async move {
            let error = c
                .list_models()
                .await
                .expect_err("a bogus key must not list models");
            assert_list_models_rejected_error(
                &error,
                400,
                &["provider=gcp.gemini", "path=/v1beta/models", "status 400"],
            )
            .unwrap();
        },
    )
    .await;
}
