//! Ollama model listing smoke test.

use rig::providers::ollama::wire::OllamaConfig;
use rig_test_support::cassette_models::OllamaModels;

#[tokio::test]
#[ignore = "requires a local Ollama server"]
async fn list_models_smoke() {
    let ollama = OllamaModels::new(
        OllamaConfig::new(),
        rig_test_support::cassettes::local_http(),
    );
    let models = ollama
        .list_models()
        .await
        .expect("listing Ollama models should succeed");
    assert!(
        !models.is_empty(),
        "expected Ollama to return at least one model"
    );
}
