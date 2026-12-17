//! Recorded embedding matrix for openrouter.

use super::super::support::with_openrouter_cassette;
use crate::smoke_suites::{run_embedding_error_preserves_body, run_embedding_normalized_complete};
use crate::support::EmbeddingMatrixExpectations;

const EXPECT: EmbeddingMatrixExpectations = EmbeddingMatrixExpectations {
    provider: "openrouter",
    reports_usage: true,
    reports_model: true,
    reports_request_id: false,
};

#[tokio::test]
async fn normalized_response_is_complete() {
    with_openrouter_cassette(
        "embedding_matrix/normalized_response_is_complete",
        |c| async move {
            run_embedding_normalized_complete(
                c.embedding("openai/text-embedding-3-small", None),
                &EXPECT,
            )
            .await;
        },
    )
    .await;
}

#[tokio::test]
async fn error_preserves_provider_body() {
    with_openrouter_cassette(
        "embedding_matrix/error_preserves_provider_body",
        |c| async move {
            run_embedding_error_preserves_body(c.embedding("no-such/embedding-model", None)).await;
        },
    )
    .await;
}
