//! Recorded embedding matrix for mistral.

use rig::providers::mistral;

use super::support::with_mistral_cassette;
use crate::smoke_suites::{
    run_embedding_dimensions_request, run_embedding_error_preserves_body,
    run_embedding_normalized_complete,
};
use crate::support::EmbeddingMatrixExpectations;

const EXPECT: EmbeddingMatrixExpectations = EmbeddingMatrixExpectations {
    provider: "mistral",
    reports_usage: true,
    reports_model: true,
    reports_request_id: true,
};

#[tokio::test]
async fn normalized_response_is_complete() {
    with_mistral_cassette(
        "embedding_matrix/normalized_response_is_complete",
        |c| async move {
            run_embedding_normalized_complete(
                c.embedding(mistral::embedding::MISTRAL_EMBED, None),
                &EXPECT,
            )
            .await;
        },
    )
    .await;
}

#[tokio::test]
async fn dimensions_request() {
    with_mistral_cassette("embedding_matrix/dimensions_request", |c| async move {
        run_embedding_dimensions_request(
            c.embedding(mistral::embedding::CODESTRAL_EMBED, Some(64)),
            64,
        )
        .await;
    })
    .await;
}

#[tokio::test]
async fn error_preserves_provider_body() {
    with_mistral_cassette(
        "embedding_matrix/error_preserves_provider_body",
        |c| async move {
            run_embedding_error_preserves_body(c.embedding("no-such-embedding-model", None)).await;
        },
    )
    .await;
}
