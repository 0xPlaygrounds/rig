//! Z.AI's Chat half: GLM reasoning under `reasoning_content`, text, and a
//! tool call. GLM vision models put `v` after the version; the rest read
//! no images.

use rig_core::providers::openai::wire::ZAI;

use super::chat::{self, ChatHistory};

pub const FIXTURE: ChatHistory = ChatHistory {
    dialect: &ZAI,
    model: rig_core::providers::zai::GLM_4_5V,
    other_model: rig_core::providers::zai::GLM_4_6,
    text_only_model: Some(rig_core::providers::zai::GLM_4_6),
    rich: chat::reasoning_call,
    rich_deltas: chat::reasoning_call_deltas,
    interleaved: None,
    has_items: true,
};

rig_history_conformance::history_conformance_suite! {
    wire: "zai",
    fixture: FIXTURE,
}
