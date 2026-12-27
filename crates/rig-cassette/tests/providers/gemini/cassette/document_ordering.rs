//! Focused Gemini cassette coverage for request document ordering.

use crate::document_ordering::{
    PROMPT, SYSTEM_INSTRUCTION, assert_ordering_answer, ordering_request,
};

#[tokio::test]
async fn interactions_keeps_documents_after_system_before_history() {
    super::super::support::with_gemini_cassette(
        "document_ordering/interactions_keeps_documents_after_system_before_history",
        |client| async move {
            let response = client
                .interactions("gemini-3-flash-preview")
                .call(ordering_request().max_tokens(512))
                .await
                .expect("Gemini interactions document ordering request should succeed");

            assert_ordering_answer(&response.choice);
        },
    )
    .await;

    assert_interactions_request_order(
        "document_ordering/interactions_keeps_documents_after_system_before_history",
    );
}

fn assert_interactions_request_order(scenario: &str) {
    let body = crate::cassettes::recorded_json_request("gemini", scenario);
    assert_eq!(body["system_instruction"], SYSTEM_INSTRUCTION);

    let input = body["input"]
        .as_array()
        .expect("Gemini interactions request should contain input[]");
    assert_eq!(
        input.len(),
        3,
        "expected document, assistant history, and prompt turns: {body:#}"
    );
    assert_eq!(input[0]["type"], "user_input");
    assert!(
        input[0].to_string().contains("<file id: ordering-note>"),
        "expected first input turn to contain normalized document context text: {body:#}"
    );
    assert_eq!(input[1]["type"], "model_output");
    assert!(
        input[1].to_string().contains("Acknowledged."),
        "expected second input turn to preserve assistant history: {body:#}"
    );
    assert_eq!(input[2]["type"], "user_input");
    assert!(
        input[2].to_string().contains(PROMPT),
        "expected final input turn to remain prompt: {body:#}"
    );
}
