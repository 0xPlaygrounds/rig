//! A local `llama-server`: reasoning under `reasoning_content`, text, and
//! a tool call. It reads images in tool results.

use rig_core::providers::openai::wire::LLAMACPP;

use super::chat::{self, ChatHistory};

pub const FIXTURE: ChatHistory = ChatHistory {
    dialect: &LLAMACPP,
    model: "Qwen3-VL-2B-Instruct-Q8_0",
    other_model: "Qwen3-4B-Q8_0",
    text_only_model: None,
    rich: chat::reasoning_call,
    rich_deltas: chat::reasoning_call_deltas,
    interleaved: None,
    has_items: true,
};

rig_history_conformance::history_conformance_suite! {
    wire: "llamacpp",
    fixture: FIXTURE,
}
