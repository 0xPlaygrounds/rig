//! Cohere's OpenAI Compatibility API: reasoning under `reasoning_content`,
//! text, and a tool call streamed in fragments. Only its vision models read
//! images.

use rig_core::providers::openai::wire::COHERE;

use super::chat::{self, ChatHistory};

pub const FIXTURE: ChatHistory = ChatHistory {
    dialect: &COHERE,
    model: "command-a-vision-07-2025",
    other_model: "command-a-reasoning-08-2025",
    text_only_model: Some("command-a-03-2025"),
    rich: chat::reasoning_call,
    rich_deltas: chat::reasoning_call_deltas,
    interleaved: None,
    has_items: true,
};

rig_history_conformance::history_conformance_suite! {
    wire: "cohere",
    fixture: FIXTURE,
}
