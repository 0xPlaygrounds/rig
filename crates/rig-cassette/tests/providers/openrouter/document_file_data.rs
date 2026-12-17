//! OpenRouter wire coverage for PDF `file_data` document messages.

use base64::{Engine, prelude::BASE64_STANDARD};
use rig::completion::CompletionRequest;
use rig::message::{
    DocumentContent, DocumentMediaType, DocumentSourceKind, Message as RigMessage, Text,
    UserContent as RigUserContent,
};
use rig::providers::openai::wire::{Chat, OPENROUTER, OpenAIConfig};
use rig::wire::{Body, Mode, Wire};
use serde_json::Value;

pub(super) const DOCUMENT_MODEL: &str = "google/gemini-2.5-flash";
const VERIFIER_FIXTURE_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/data/file-id-verifiers.pdf"
);
pub(super) const PAGE_TWO_VERIFIER: &str = "rig-file-id-page-two-verifier-8c27";
pub(super) const PAGE_VERIFIERS: [&str; 3] = [
    "rig-file-id-page-one-verifier-3a91",
    PAGE_TWO_VERIFIER,
    "rig-file-id-page-three-verifier-f54e",
];

fn verifier_document() -> DocumentContent {
    let bytes = std::fs::read(VERIFIER_FIXTURE_PATH).expect("verifier fixture PDF");
    DocumentContent {
        data: DocumentSourceKind::base64(BASE64_STANDARD.encode(bytes)).into(),
        media_type: Some(DocumentMediaType::PDF),
        additional_params: None,
    }
}

pub(super) fn document_question(page_number: u8) -> RigMessage {
    RigMessage::User {
        content: vec![
            RigUserContent::Document(verifier_document()),
            RigUserContent::Text(Text::new(format!(
                "What verifier token is printed on page {page_number}? Reply with only the exact token."
            ))),
        ],
    }
}

pub(super) fn assert_openrouter_wire_file_data(message: RigMessage) {
    let encoded = Chat::new(OpenAIConfig::with_key(&OPENROUTER, "k"), DOCUMENT_MODEL)
        .encode(CompletionRequest::new(message), Mode::Unary)
        .expect("PDF document should encode");
    let Body::Bytes(bytes) = encoded.request.body() else {
        panic!("expected serialized JSON body");
    };
    let body: Value = serde_json::from_slice(bytes).expect("JSON body");
    let messages = body["messages"].as_array().expect("messages array");
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0]["role"], "user");
    let content = messages[0]["content"].as_array().expect("content array");
    assert!(!content.is_empty());
    let file_blocks: Vec<_> = content.iter().filter(|b| b["type"] == "file").collect();
    assert_eq!(file_blocks.len(), 1);
    let file = file_blocks[0]["file"].as_object().expect("file object");
    assert_eq!(
        file.get("filename").and_then(Value::as_str),
        Some("document.pdf")
    );
    assert!(
        file.get("file_data")
            .and_then(Value::as_str)
            .is_some_and(|s| s.starts_with("data:application/pdf;base64,"))
    );
    assert!(file.get("file_id").is_none());
}

pub(super) fn assert_no_verifier_leaked_into_prompt(message: &RigMessage) {
    let RigMessage::User { content } = message else {
        return;
    };
    for part in content {
        let RigUserContent::Text(Text { text, .. }) = part else {
            continue;
        };
        for verifier in PAGE_VERIFIERS {
            assert!(
                !text.contains(verifier),
                "prompt text leaked verifier {verifier}"
            );
        }
    }
}

#[test]
fn document_file_data_wire_assertions_cover_pdf_prompt() {
    let message = document_question(2);
    assert_no_verifier_leaked_into_prompt(&message);
    assert_openrouter_wire_file_data(message);
}
