//! Cassette-backed Doubleword embeddings coverage.

use rig::providers::doubleword;

use super::super::support::with_doubleword_cassette;
use crate::smoke_suites::run_embeddings_smoke;

#[tokio::test]
async fn embeddings_smoke() {
    with_doubleword_cassette("embeddings/embeddings_smoke", |c| async move {
        run_embeddings_smoke(c.embedding(doubleword::QWEN3_EMBEDDING_8B, None)).await;
    })
    .await;
}
