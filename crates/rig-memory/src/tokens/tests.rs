use std::sync::Arc;

use rig_core::completion::{CompletionRequest, Message, ToolDefinition};

use super::*;

fn tools() -> Vec<Arc<ToolDefinition>> {
    let schema = serde_json::json!({
        "type": "object",
        "properties": {"path": {"type": "string", "description": "x".repeat(4_000)}},
    });
    let name = rig_core::message::ToolName::new("read").expect("a name");
    vec![Arc::new(ToolDefinition::new(name, "Reads a file.", schema))]
}

/// A request built to send counts its tools and each of its messages: a system prompt, the
/// user's message and a reply.
#[test]
fn a_request_built_to_send_counts_its_tools_and_messages() {
    let messages = [
        Message::system("You are a coding agent."),
        Message::user("read the file"),
        Message::assistant("x".repeat(400)),
    ];
    let mut request = CompletionRequest::new(Message::user("unused"));
    request.chat_history = messages.iter().cloned().map(Arc::new).collect();
    request.tools.clone_from(&tools());
    let offered = request_estimate(&request);
    request.tools.clear();
    assert!(request_estimate(&request) < offered, "the tools count");
    let each: usize = messages.iter().map(message_estimate).sum();
    assert_eq!(request_estimate(&request), each as u64);
}

#[test]
fn an_image_costs_about_twelve_hundred_tokens() {
    let image = rig_core::message::UserContent::image_base64(
        "aGk=",
        Some(rig_core::message::ImageMediaType::PNG),
        None,
    );
    assert_eq!(user_tokens(&image), ATTACHMENT_TOKENS);
}

/// A byte length above 2^24 is not representable as `f32`; its token count
/// still rounds up.
#[test]
fn a_large_byte_length_rounds_up() {
    assert_eq!(bytes_to_tokens((1 << 24) + 1), 4_194_305);
}

#[test]
fn value_json_len_matches_serializer_bytes() {
    let controls: String = (0u8..=0x1F).map(char::from).collect();
    let value = serde_json::json!({
        "null": null,
        "bools": [true, false],
        "nums": [0, -42, 12.5],
        "text": format!("héllo 🚀 {controls} \"q\" \\s\n\t"),
        "empty": [{}, []],
    });
    assert_eq!(value_json_len(&value), json_len(&value));
}
