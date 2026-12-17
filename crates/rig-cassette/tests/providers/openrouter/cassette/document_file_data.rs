//! OpenRouter PDF `file_data` streaming cassette test.

use super::super::document_file_data::{
    DOCUMENT_MODEL, PAGE_TWO_VERIFIER, PAGE_VERIFIERS, assert_no_verifier_leaked_into_prompt,
    assert_openrouter_wire_file_data, document_question,
};
use super::super::support::with_openrouter_cassette;
use crate::support::{assert_nonempty_response, collect_stream_final_response};

const DOCUMENT_PREAMBLE: &str =
    "Answer using only the attached PDF. Keep answers short and return exact visible tokens.";

fn verifier_suffix(verifier: &str) -> &str {
    verifier.rsplit('-').next().expect("verifier suffix")
}

fn assert_verifier_response(response: &str, expected_verifier: &str) {
    assert_nonempty_response(response);
    let expected_suffix = verifier_suffix(expected_verifier);
    assert!(
        response.contains(expected_verifier) || response.contains(expected_suffix),
        "expected {expected_verifier} or {expected_suffix}, got {response:?}"
    );
    for verifier in PAGE_VERIFIERS {
        if verifier != expected_verifier {
            let suffix = verifier_suffix(verifier);
            assert!(!response.contains(verifier) && !response.contains(suffix));
        }
    }
}

#[tokio::test]
async fn streaming_document_file_data_roundtrip_live() {
    with_openrouter_cassette(
        "document_file_data/streaming_document_file_data_roundtrip_live",
        |client| async move {
            let agent = rig::AgentBuilder::new(client.completion(DOCUMENT_MODEL))
                .preamble(DOCUMENT_PREAMBLE)
                .build();
            let stream_prompt = document_question(2);
            assert_no_verifier_leaked_into_prompt(&stream_prompt);
            assert_openrouter_wire_file_data(stream_prompt.clone());
            let mut stream = agent.prompt(stream_prompt).stream();
            let response = collect_stream_final_response(&mut stream)
                .await
                .expect("OpenRouter streaming should read PDF file_data document");
            assert_verifier_response(&response, PAGE_TWO_VERIFIER);
        },
    )
    .await;
}
