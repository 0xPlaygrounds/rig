//! Copilot embeddings smoke test.

use crate::copilot::{live_embedding_model, with_copilot_cassette};
use crate::smoke_suites::run_embeddings_smoke;

#[tokio::test]
async fn embeddings_smoke() {
    with_copilot_cassette("embeddings/embeddings_smoke", |c| async move {
        run_embeddings_smoke(c.embedding(live_embedding_model(), None)).await;
    })
    .await;
}
