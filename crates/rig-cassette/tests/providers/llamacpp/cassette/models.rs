//! llama.cpp model listing smoke test.

use super::super::cassette_support::*;

#[tokio::test]
async fn list_models_smoke() {
    with_llamacpp_cassette("models/list_models_smoke", |c| async move {
        let models = c
            .list_models()
            .await
            .expect("listing llama.cpp models should succeed");
        assert!(
            !models.is_empty(),
            "expected llama.cpp to return at least one model"
        );
    })
    .await;
}
