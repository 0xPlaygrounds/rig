//! Hugging Face's inference router: text and a tool call.

use rig_core::providers::openai::wire::HUGGINGFACE;

use super::chat::{self, ChatHistory};

pub const FIXTURE: ChatHistory = ChatHistory {
    dialect: &HUGGINGFACE,
    model: "meta-llama/Llama-3.3-70B-Instruct",
    other_model: "Qwen/Qwen2.5-72B-Instruct",
    text_only_model: None,
    rich: chat::text_call,
    rich_deltas: chat::text_call_deltas,
    interleaved: None,
    has_items: true,
};

rig_history_conformance::history_conformance_suite! {
    wire: "huggingface",
    fixture: FIXTURE,
}
