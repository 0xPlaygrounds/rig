//! Estimating how many tokens a message ([`message_estimate`]), a tool
//! definition ([`tool_estimate`]) and a request built to send
//! ([`request_estimate`]) cost.

use rig_core::completion::{CompletionRequest, Message, ToolDefinition, Usage};
use rig_core::conversation::MessageId;
use rig_core::json_utils::json_len;
use rig_core::message::{AssistantContent, ToolResultContent, UserContent};
use serde::{Deserialize, Serialize};

/// About how many tokens an image, or another attachment, costs.
pub const ATTACHMENT_TOKENS: usize = 1_200;

/// The fixed cost of each message and each tool definition.
const MESSAGE_OVERHEAD: usize = 4;

/// Four bytes per token, rounded up, so a non-empty input costs at least one
/// token.
fn bytes_to_tokens(bytes: usize) -> usize {
    bytes.div_ceil(4)
}

/// Extra bytes added when `serde_json` escapes a UTF-8 byte inside a string.
const JSON_ESCAPE_EXTRA: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        #[allow(clippy::indexing_slicing)]
        {
            table[i] = match i as u8 {
                b'"' | b'\\' | 0x08 | 0x0C | b'\n' | b'\r' | b'\t' => 1,
                0x00..=0x1F => 5,
                _ => 0,
            };
        }
        i += 1;
    }
    table
};

/// Exact UTF-8 byte length of a JSON-escaped string (excluding surrounding
/// quotes), matching `serde_json::to_writer`.
#[allow(clippy::indexing_slicing)]
fn json_escaped_byte_len(text: &str) -> usize {
    let bytes = text.as_bytes();
    let (mut a0, mut a1, mut a2, mut a3) = (0usize, 0usize, 0usize, 0usize);
    let mut chunks = bytes.chunks_exact(4);
    for chunk in &mut chunks {
        if let [b0, b1, b2, b3] = *chunk {
            a0 += usize::from(JSON_ESCAPE_EXTRA[usize::from(b0)]);
            a1 += usize::from(JSON_ESCAPE_EXTRA[usize::from(b1)]);
            a2 += usize::from(JSON_ESCAPE_EXTRA[usize::from(b2)]);
            a3 += usize::from(JSON_ESCAPE_EXTRA[usize::from(b3)]);
        }
    }
    let mut extra = a0 + a1 + a2 + a3;
    for &b in chunks.remainder() {
        extra += usize::from(JSON_ESCAPE_EXTRA[usize::from(b)]);
    }
    bytes.len().saturating_add(extra)
}

/// Exact serialized JSON byte length of a JSON object map.
fn map_json_len(map: &serde_json::Map<String, serde_json::Value>) -> usize {
    let mut len = 2usize.saturating_add(map.len().saturating_sub(1));
    for (key, val) in map {
        len = len
            .saturating_add(3)
            .saturating_add(json_escaped_byte_len(key))
            .saturating_add(value_json_len(val));
    }
    len
}

/// Exact serialized JSON byte length of `value` without running the generic
/// serializer over objects and arrays.
fn value_json_len(value: &serde_json::Value) -> usize {
    match value {
        serde_json::Value::Null => 4,
        serde_json::Value::Bool(true) => 4,
        serde_json::Value::Bool(false) => 5,
        serde_json::Value::Number(number) => json_len(number),
        serde_json::Value::String(text) => 2usize.saturating_add(json_escaped_byte_len(text)),
        serde_json::Value::Array(items) => {
            let mut len = 2usize.saturating_add(items.len().saturating_sub(1));
            for item in items {
                len = len.saturating_add(value_json_len(item));
            }
            len
        }
        serde_json::Value::Object(map) => map_json_len(map),
    }
}

/// About how many tokens the definition of a tool costs as a request sends
/// it: its name, description and parameters' JSON, plus the message overhead.
pub fn tool_estimate(tool: &ToolDefinition) -> usize {
    let bytes = tool.name.len().saturating_add(tool.description.len());
    bytes_to_tokens(bytes.saturating_add(value_json_len(&tool.parameters)))
        .saturating_add(MESSAGE_OVERHEAD)
}

/// About how many tokens one item of a user message costs, without the
/// per-message overhead.
fn user_tokens(content: &UserContent) -> usize {
    match content {
        UserContent::Text(text) => bytes_to_tokens(text.text.len()),
        UserContent::ToolResult(result) => result
            .content
            .iter()
            .map(|c| match c {
                ToolResultContent::Text(t) => bytes_to_tokens(t.text.len()),
                ToolResultContent::Json { value } => bytes_to_tokens(value_json_len(value)),
                ToolResultContent::Image(_) => ATTACHMENT_TOKENS,
            })
            .fold(0, usize::saturating_add),
        UserContent::Image(_)
        | UserContent::Audio(_)
        | UserContent::Video(_)
        | UserContent::Document(_) => ATTACHMENT_TOKENS,
    }
}

/// About how many tokens one item of an assistant message costs, without the
/// per-message overhead.
fn assistant_tokens(content: &AssistantContent) -> usize {
    match content {
        AssistantContent::Text(text) => bytes_to_tokens(text.text.len()),
        AssistantContent::Reasoning(reasoning) => bytes_to_tokens(reasoning.text.len()),
        AssistantContent::ToolCall(call) => {
            let name_bytes = call.function.name.len();
            let args_bytes = map_json_len(&call.function.arguments);
            bytes_to_tokens(name_bytes + args_bytes)
        }
        AssistantContent::Image(_) => ATTACHMENT_TOKENS,
        // A provider-only item is sent back to the model that made it.
        AssistantContent::Opaque(opaque) => bytes_to_tokens(value_json_len(&opaque.item)),
        other => bytes_to_tokens(json_len(other)),
    }
}

/// About how many tokens `message` costs: four bytes per token of each
/// text-bearing part, rounded up per part, [`ATTACHMENT_TOKENS`] per
/// attachment, and four tokens of message overhead. A tool call counts its
/// name bytes plus its serialized argument bytes.
///
/// ```
/// use rig_core::completion::Message;
/// use rig_memory::message_estimate;
///
/// assert_eq!(message_estimate(&Message::user("12345678")), 2 + 4);
/// ```
pub fn message_estimate(message: &Message) -> usize {
    let content_tokens = match message {
        Message::User { content } => content
            .iter()
            .map(user_tokens)
            .fold(0, usize::saturating_add),
        Message::Assistant(turn) => turn
            .content
            .iter()
            .map(assistant_tokens)
            .fold(0, usize::saturating_add),
        Message::System { content } => bytes_to_tokens(content.len()),
    };
    content_tokens.saturating_add(MESSAGE_OVERHEAD)
}

/// The usage a provider reported for an agent's last reply, and the last
/// entry of the conversation it counts: the reply, or the request's last
/// message when the reply added none. It anchors the estimate of the next
/// request: the reported tokens plus an estimate of the messages after it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Anchor {
    /// What the provider reported. Its input counts every token the
    /// request sent, the tool definitions included.
    pub usage: Usage,
    /// The last entry it counts.
    pub through: MessageId,
}

/// The estimate of a request sent as it is: its messages by
/// [`message_estimate`] and its tools by [`tool_estimate`]. Its documents are
/// not counted.
///
/// ```
/// use rig_core::completion::{CompletionRequest, Message};
/// use rig_memory::request_estimate;
///
/// let request = CompletionRequest::new(Message::user("12345678"));
/// assert_eq!(request_estimate(&request), 2 + 4);
/// ```
pub fn request_estimate(request: &CompletionRequest) -> u64 {
    let tools = request.tools.iter().map(|tool| tool_estimate(tool));
    let messages = request
        .chat_history
        .iter()
        .map(|message| message_estimate(message));
    tools.chain(messages).fold(0, usize::saturating_add) as u64
}

#[cfg(test)]
mod tests;
