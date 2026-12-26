//! Hyperbolic: text only, for it takes no tools, so calls and results
//! reach it as text.

use rig_core::providers::openai::wire::HYPERBOLIC;

use super::chat::{self, ChatHistory};

pub const FIXTURE: ChatHistory = ChatHistory {
    dialect: &HYPERBOLIC,
    model: rig_core::providers::hyperbolic::LLAMA_3_3_70B,
    other_model: rig_core::providers::hyperbolic::QWEN_2_5_72B,
    text_only_model: None,
    rich: chat::text_only,
    rich_deltas: chat::text_only_deltas,
    interleaved: None,
    has_items: false,
};

rig_history_conformance::history_conformance_suite! {
    wire: "hyperbolic",
    fixture: FIXTURE,
}
