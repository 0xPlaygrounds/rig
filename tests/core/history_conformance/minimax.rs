//! MiniMax's Chat half: text and a tool call. M2 models read no images.

use rig_core::providers::openai::wire::MINIMAX;

use super::chat::{self, ChatHistory};

pub const FIXTURE: ChatHistory = ChatHistory {
    dialect: &MINIMAX,
    model: "MiniMax-M3",
    other_model: rig_core::providers::minimax::MINIMAX_M2_7,
    text_only_model: Some(rig_core::providers::minimax::MINIMAX_M2_7),
    rich: chat::text_call,
    rich_deltas: chat::text_call_deltas,
    interleaved: None,
    has_items: true,
};

rig_history_conformance::history_conformance_suite! {
    wire: "minimax",
    fixture: FIXTURE,
}
