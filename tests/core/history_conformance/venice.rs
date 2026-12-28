//! Venice: text and a tool call.

use rig_core::providers::openai::wire::VENICE;

use super::chat::{self, ChatHistory};

pub const FIXTURE: ChatHistory = ChatHistory {
    dialect: &VENICE,
    model: "venice-uncensored",
    other_model: "qwen3-4b",
    text_only_model: None,
    rich: chat::text_call,
    rich_deltas: chat::text_call_deltas,
    interleaved: None,
    has_items: true,
};

rig_history_conformance::history_conformance_suite! {
    wire: "venice",
    fixture: FIXTURE,
}
