//! Doubleword: text and a tool call.

use rig_core::providers::openai::wire::DOUBLEWORD;

use super::chat::{self, ChatHistory};

pub const FIXTURE: ChatHistory = ChatHistory {
    dialect: &DOUBLEWORD,
    model: "Qwen/Qwen3.5-397B-A17B-FP8",
    other_model: "Qwen/Qwen3-VL-235B-A22B-Instruct-FP8",
    text_only_model: None,
    rich: chat::text_call,
    rich_deltas: chat::text_call_deltas,
    interleaved: None,
    has_items: true,
};

rig_history_conformance::history_conformance_suite! {
    wire: "doubleword",
    fixture: FIXTURE,
}
