//! Recorded embedding matrix for openai.

use rig::providers::openai;

use super::super::support::with_openai_cassette;
use crate::smoke_suites::{run_embedding_dimensions_request, run_embedding_normalized_complete};
use crate::support::EmbeddingMatrixExpectations;

const EXPECT: EmbeddingMatrixExpectations = EmbeddingMatrixExpectations {
    provider: "openai",
    reports_usage: true,
    reports_model: true,
    reports_request_id: true,
};

#[tokio::test]
async fn normalized_response_is_complete() {
    with_openai_cassette(
        "embedding_matrix/normalized_response_is_complete",
        |c| async move {
            run_embedding_normalized_complete(
                c.openai.embedding(openai::TEXT_EMBEDDING_3_SMALL, None),
                &EXPECT,
            )
            .await;
        },
    )
    .await;
}

#[tokio::test]
async fn dimensions_request() {
    with_openai_cassette("embedding_matrix/dimensions_request", |c| async move {
        run_embedding_dimensions_request(
            c.openai
                .embedding(openai::TEXT_EMBEDDING_3_SMALL, Some(512)),
            512,
        )
        .await;
    })
    .await;
}
