//! Recorded embedding matrix for Cohere.

use rig::providers::cohere;
use rig_test_support::cassette_models::MapWire;

use super::super::support::with_cohere_cassette;
use crate::smoke_suites::{embedding_inputs, run_embedding_error_preserves_body};
use crate::support::{
    EMBEDDING_INPUTS, EmbeddingMatrixExpectations, assert_normalized_embedding_response,
};

const INPUT_TYPE: &str = "search_document";
const EXPECT: EmbeddingMatrixExpectations = EmbeddingMatrixExpectations {
    provider: "cohere",
    reports_usage: true,
    reports_model: false,
    reports_request_id: false,
};

#[tokio::test]
async fn normalized_response_is_complete() {
    with_cohere_cassette(
        "embedding_matrix/normalized_response_is_complete",
        |c| async move {
            let model = c
                .embedding(cohere::EMBED_V4, None)
                .map_wire(|w| w.with_input_type(INPUT_TYPE));
            let response = model
                .call(embedding_inputs())
                .await
                .expect("embedding request should succeed");
            assert_normalized_embedding_response(&response, &EMBEDDING_INPUTS, &EXPECT);
            assert!(
                response.response_id.is_some(),
                "Cohere reports a response id: {response:?}"
            );
        },
    )
    .await;
}

#[tokio::test]
async fn error_preserves_provider_body() {
    with_cohere_cassette(
        "embedding_matrix/error_preserves_provider_body",
        |c| async move {
            let model = c
                .embedding("no-such-embedding-model", None)
                .map_wire(|w| w.with_input_type(INPUT_TYPE));
            run_embedding_error_preserves_body(model).await;
        },
    )
    .await;
}
