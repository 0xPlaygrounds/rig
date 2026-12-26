//! Moonshot's Chat half: Kimi reasoning under `reasoning_content`, text,
//! and a tool call. Kimi K2 before K2.5 reads no images.

use rig_core::providers::openai::wire::MOONSHOT;

use super::chat::{self, ChatHistory};

pub const FIXTURE: ChatHistory = ChatHistory {
    dialect: &MOONSHOT,
    model: rig_core::providers::moonshot::KIMI_K2_6,
    other_model: rig_core::providers::moonshot::KIMI_K3,
    text_only_model: Some("kimi-k2-0905-preview"),
    rich: chat::reasoning_call,
    rich_deltas: chat::reasoning_call_deltas,
    interleaved: None,
    has_items: true,
};

rig_history_conformance::history_conformance_suite! {
    wire: "moonshot",
    fixture: FIXTURE,
}
