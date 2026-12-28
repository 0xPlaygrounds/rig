//! Recorded embedding matrix for Gemini.

use rig::providers::gemini;

use super::super::support::with_gemini_cassette;
use crate::smoke_suites::{
    run_embedding_dimensions_request, run_embedding_error_preserves_body,
    run_embedding_normalized_complete,
};
use crate::support::EmbeddingMatrixExpectations;

const EXPECT: EmbeddingMatrixExpectations = EmbeddingMatrixExpectations {
    provider: "gcp.gemini",
    reports_usage: false,
    reports_model: false,
    reports_request_id: false,
};

#[tokio::test]
async fn normalized_response_is_complete() {
    with_gemini_cassette(
        "embedding_matrix/normalized_response_is_complete",
        |c| async move {
            run_embedding_normalized_complete(
                c.embedding(gemini::embedding::EMBEDDING_001, None),
                &EXPECT,
            )
            .await;
        },
    )
    .await;
}

#[tokio::test]
async fn dimensions_request() {
    with_gemini_cassette("embedding_matrix/dimensions_request", |c| async move {
        run_embedding_dimensions_request(
            c.embedding(gemini::embedding::EMBEDDING_001, Some(256)),
            256,
        )
        .await;
    })
    .await;
}

#[tokio::test]
async fn error_preserves_provider_body() {
    with_gemini_cassette(
        "embedding_matrix/error_preserves_provider_body",
        |c| async move {
            run_embedding_error_preserves_body(c.embedding("no-such-embedding-model", None)).await;
        },
    )
    .await;
}
