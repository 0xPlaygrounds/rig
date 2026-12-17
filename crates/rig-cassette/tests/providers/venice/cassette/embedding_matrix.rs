//! Recorded embedding matrix for venice.

use rig::providers::venice;

use super::super::support::with_venice_cassette;
use crate::smoke_suites::{
    run_embedding_dimensions_request, run_embedding_error_preserves_body,
    run_embedding_normalized_complete,
};
use crate::support::EmbeddingMatrixExpectations;

const EXPECT: EmbeddingMatrixExpectations = EmbeddingMatrixExpectations {
    provider: "venice",
    reports_usage: true,
    reports_model: true,
    reports_request_id: false,
};

#[tokio::test]
async fn normalized_response_is_complete() {
    with_venice_cassette(
        "embedding_matrix/normalized_response_is_complete",
        |c| async move {
            run_embedding_normalized_complete(
                c.embedding(venice::TEXT_EMBEDDING_QWEN3_0_6B, None),
                &EXPECT,
            )
            .await;
        },
    )
    .await;
}

#[tokio::test]
async fn dimensions_request() {
    with_venice_cassette("embedding_matrix/dimensions_request", |c| async move {
        run_embedding_dimensions_request(
            c.embedding(venice::TEXT_EMBEDDING_QWEN3_0_6B, Some(256)),
            256,
        )
        .await;
    })
    .await;
}

#[tokio::test]
async fn error_preserves_provider_body() {
    with_venice_cassette(
        "embedding_matrix/error_preserves_provider_body",
        |c| async move {
            run_embedding_error_preserves_body(c.embedding("no-such-embedding-model", None)).await;
        },
    )
    .await;
}
