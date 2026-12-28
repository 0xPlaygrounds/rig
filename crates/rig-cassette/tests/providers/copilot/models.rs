//! Copilot model listing smoke test.

use crate::copilot::with_copilot_cassette;

#[tokio::test]
async fn list_models_smoke() {
    with_copilot_cassette("models/list_models_smoke", |c| async move {
        let models = c
            .list_models()
            .await
            .expect("listing Copilot models should succeed");
        assert!(
            !models.is_empty(),
            "expected Copilot to return at least one model"
        );
    })
    .await;
}
