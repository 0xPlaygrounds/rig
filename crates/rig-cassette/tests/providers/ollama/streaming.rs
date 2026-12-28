//! Migrated from `examples/ollama_streaming.rs`.

use rig_test_support::cassette_models::OllamaModels;

use crate::smoke_suites::run_example_streaming_prompt;

#[tokio::test]
#[ignore = "requires a local Ollama server"]
async fn example_streaming_prompt() {
    let model = OllamaModels::from_env()
        .expect("config should build from env")
        .completion("llama3.2");
    run_example_streaming_prompt(model).await;
}
