//! The request of the document ordering cells. Each provider's cell asserts
//! where its own wire puts the system instruction, the document and the
//! history.

use rig::completion::{AssistantContent, CompletionRequest, Document, Message};

use crate::support::{assert_contains_any_case_insensitive, assistant_text};

pub(crate) const SYSTEM_INSTRUCTION: &str = "Answer with the exact token from the document only.";
pub(crate) const PROMPT: &str = "According to the document, what is the ordering token?";
const DOCUMENT_ANSWER: &str = "violet-needle";

/// A system instruction, an assistant turn, a document and the prompt, at
/// temperature zero. The caller sets its token limit.
pub(crate) fn ordering_request() -> CompletionRequest {
    CompletionRequest::new(PROMPT)
        .message(Message::system(SYSTEM_INSTRUCTION))
        .message(Message::assistant("Acknowledged."))
        .document(Document {
            id: "ordering-note".to_string(),
            text: format!("The ordering token is {DOCUMENT_ANSWER}."),
            additional_props: Default::default(),
        })
        .temperature(0.0)
}

/// Asserts the reply names the token only the document holds.
pub(crate) fn assert_ordering_answer(choice: &[AssistantContent]) {
    assert_contains_any_case_insensitive(&assistant_text(choice), &[DOCUMENT_ANSWER]);
}
