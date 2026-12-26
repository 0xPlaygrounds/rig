//! Focused OpenRouter cassette coverage for request document ordering.

use super::super::{DEFAULT_MODEL, support::with_openrouter_cassette};
use crate::document_ordering::{
    PROMPT, SYSTEM_INSTRUCTION, assert_ordering_answer, ordering_request,
};

#[tokio::test]
async fn chat_completions_keeps_documents_after_system_before_history() {
    with_openrouter_cassette(
        "document_ordering/chat_completions_keeps_documents_after_system_before_history",
        |client| async move {
            let response = client
                .completion(DEFAULT_MODEL)
                .call(ordering_request().max_tokens(32))
                .await
                .expect("OpenRouter document ordering request should succeed");

            assert_ordering_answer(&response.choice);
        },
    )
    .await;

    assert_chat_request_order(
        "document_ordering/chat_completions_keeps_documents_after_system_before_history",
    );
}

fn assert_chat_request_order(scenario: &str) {
    let body = crate::cassettes::recorded_json_request("openrouter", scenario);
    let messages = body["messages"]
        .as_array()
        .expect("OpenRouter request should contain messages[]");
    assert_eq!(
        messages.len(),
        4,
        "expected system, document, assistant history, and prompt messages: {body:#}"
    );
    assert_eq!(messages[0]["role"], "system");
    assert!(messages[0].to_string().contains(SYSTEM_INSTRUCTION));
    assert_eq!(messages[1]["role"], "user");
    assert!(
        messages[1].to_string().contains("<file id: ordering-note>"),
        "expected second message to contain normalized document: {body:#}"
    );
    assert_eq!(messages[2]["role"], "assistant");
    assert!(messages[2].to_string().contains("Acknowledged."));
    assert_eq!(messages[3]["role"], "user");
    assert!(messages[3].to_string().contains(PROMPT));
}
