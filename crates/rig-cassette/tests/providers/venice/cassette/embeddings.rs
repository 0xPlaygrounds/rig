//! Cassette-backed Venice embeddings coverage.

use rig::providers::venice;

use super::super::support::with_venice_cassette;
use crate::smoke_suites::run_embeddings_smoke;

#[tokio::test]
async fn embeddings_smoke() {
    with_venice_cassette("embeddings/embeddings_smoke", |c| async move {
        run_embeddings_smoke(c.embedding(venice::TEXT_EMBEDDING_QWEN3_0_6B, None)).await;
    })
    .await;
}
