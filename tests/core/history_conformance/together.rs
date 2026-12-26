//! Together AI: text and a tool call.

use rig_core::providers::openai::wire::TOGETHER;

use super::chat::{self, ChatHistory};

pub const FIXTURE: ChatHistory = ChatHistory {
    dialect: &TOGETHER,
    model: "meta-llama/Llama-3.3-70B-Instruct-Turbo",
    other_model: "Qwen/Qwen2.5-72B-Instruct-Turbo",
    text_only_model: None,
    rich: chat::text_call,
    rich_deltas: chat::text_call_deltas,
    interleaved: None,
    has_items: true,
};

rig_history_conformance::history_conformance_suite! {
    wire: "together",
    fixture: FIXTURE,
}
