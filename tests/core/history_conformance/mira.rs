//! Mira's gateway: text only, with every message's content one string.
//! It takes no tools and its models read no images.

use rig_core::providers::openai::wire::MIRA;

use super::chat::{self, ChatHistory};

pub const FIXTURE: ChatHistory = ChatHistory {
    dialect: &MIRA,
    model: "gpt-4o",
    other_model: "claude-3.5-sonnet",
    text_only_model: Some("llama-3.3-70b"),
    rich: chat::text_only,
    rich_deltas: chat::text_only_deltas,
    interleaved: None,
    has_items: false,
};

rig_history_conformance::history_conformance_suite! {
    wire: "mira",
    fixture: FIXTURE,
}
