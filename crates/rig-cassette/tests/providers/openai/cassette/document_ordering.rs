//! Focused OpenAI cassette coverage for request document ordering.
use rig::providers::openai;

use crate::document_ordering::{
    PROMPT, SYSTEM_INSTRUCTION, assert_ordering_answer, ordering_request,
};

#[tokio::test]
async fn responses_keeps_documents_after_system_before_history() {
    super::super::support::with_openai_cassette(
        "document_ordering/responses_keeps_documents_after_system_before_history",
        |client| async move {
            let response = client
                .openai
                .completion(openai::GPT_4O)
                .call(
                    ordering_request()
                        .max_tokens(32)
                        .provider_options(super::super::support::stateless()),
                )
                .await
                .expect("OpenAI Responses document ordering request should succeed");

            assert_ordering_answer(&response.choice);
        },
    )
    .await;

    assert_responses_request_order(
        "document_ordering/responses_keeps_documents_after_system_before_history",
    );
}

fn assert_responses_request_order(scenario: &str) {
    let body = crate::cassettes::recorded_json_request("openai", scenario);
    let input = body["input"]
        .as_array()
        .expect("OpenAI Responses request should contain input[]");
    assert_eq!(body["instructions"], SYSTEM_INSTRUCTION);
    assert_eq!(
        input.len(),
        3,
        "expected document, assistant history, and prompt input items after lifting system instructions: {body:#}"
    );
    assert_eq!(input[0]["role"], "user");
    assert!(
        input[0].to_string().contains("<file id: ordering-note>"),
        "expected first input item to contain normalized document: {body:#}"
    );
    // A hand-built turn is rebuilt as a completed message item.
    assert_eq!(input[1]["role"], "assistant");
    assert_eq!(input[1]["content"][0]["type"], "output_text");
    assert_eq!(input[1]["content"][0]["text"], "Acknowledged.");
    assert_eq!(input[2]["role"], "user");
    assert!(input[2].to_string().contains(PROMPT));
}
