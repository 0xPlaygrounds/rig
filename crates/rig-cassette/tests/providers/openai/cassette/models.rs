//! OpenAI model listing smoke test.

use super::super::support::with_openai_cassette;

#[tokio::test]
async fn list_models_smoke() {
    with_openai_cassette("models/list_models_smoke", |c| async move {
        let models = c
            .openai
            .list_models()
            .await
            .expect("listing OpenAI models should succeed");
        assert!(
            !models.is_empty(),
            "expected OpenAI to return at least one model"
        );
    })
    .await;
}

mod gpt_5_2_pro;
mod gpt_5_4_nano;
mod gpt_6_luna;
