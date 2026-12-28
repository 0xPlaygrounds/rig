//! Xiaomi MiMo's Chat half: reasoning under `reasoning_content`, text,
//! and a tool call. MiMo V2 Flash and Pro read no images.

use rig_core::providers::openai::wire::XIAOMIMIMO;

use super::chat::{self, ChatHistory};

pub const FIXTURE: ChatHistory = ChatHistory {
    dialect: &XIAOMIMIMO,
    model: rig_core::providers::xiaomimimo::MIMO_V2_6_PRO,
    other_model: rig_core::providers::xiaomimimo::MIMO_V2_6_FLASH,
    text_only_model: None,
    rich: chat::reasoning_call,
    rich_deltas: chat::reasoning_call_deltas,
    interleaved: None,
    has_items: true,
};

rig_history_conformance::history_conformance_suite! {
    wire: "xiaomimimo",
    fixture: FIXTURE,
}
