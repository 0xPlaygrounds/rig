//! llama.cpp embeddings smoke coverage.

use super::super::cassette_support::*;
use crate::smoke_suites::run_embeddings_smoke;

#[tokio::test]
async fn embeddings_smoke() {
    with_llamacpp_embeddings_cassette("embeddings/embeddings_smoke", |c| async move {
        run_embeddings_smoke(c.embedding(CASSETTE_EMBEDDING_MODEL, None)).await;
    })
    .await;
}
