//! Perplexity: text with the citations and search results its replies
//! carry beside the message. It takes no tools, so calls and results reach
//! it as text.

use rig_core::providers::openai::wire::PERPLEXITY;

use super::chat::{self, ChatHistory};

pub const FIXTURE: ChatHistory = ChatHistory {
    dialect: &PERPLEXITY,
    model: "sonar-pro",
    other_model: "sonar",
    text_only_model: None,
    rich: chat::text_only,
    rich_deltas: chat::text_only_deltas,
    interleaved: None,
    has_items: false,
};

rig_history_conformance::history_conformance_suite! {
    wire: "perplexity",
    fixture: FIXTURE,
}
