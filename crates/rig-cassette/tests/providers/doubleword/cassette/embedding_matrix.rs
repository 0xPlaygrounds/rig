//! Recorded embedding matrix for doubleword.

use rig::providers::doubleword;

use super::super::support::with_doubleword_cassette;
use crate::smoke_suites::run_embedding_normalized_complete;
use crate::support::EmbeddingMatrixExpectations;

const EXPECT: EmbeddingMatrixExpectations = EmbeddingMatrixExpectations {
    provider: "doubleword",
    reports_usage: true,
    reports_model: true,
    reports_request_id: false,
};

#[tokio::test]
async fn normalized_response_is_complete() {
    with_doubleword_cassette(
        "embedding_matrix/normalized_response_is_complete",
        |c| async move {
            run_embedding_normalized_complete(
                c.embedding(doubleword::QWEN3_EMBEDDING_8B, None),
                &EXPECT,
            )
            .await;
        },
    )
    .await;
}
