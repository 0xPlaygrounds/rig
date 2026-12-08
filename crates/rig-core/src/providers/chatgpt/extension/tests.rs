//! ChatGPT's options serialize to their one section, writing no leaf the
//! request or its generation options own, and its reply keys read a reply
//! built in the test. The recorded reply is read in the Responses wire's
//! tests.

use super::*;
use crate::completion::ProviderOptions;
use crate::providers::openai::extension::reply as openai;
use crate::providers::openai::extension::{CyberAccess, ItemPhase};
use crate::test_utils::provider_extensions::{extra_of, raw_reply};
use serde_json::json;

#[test]
fn a_fully_set_section_serializes_under_the_responses_route() {
    let entry = ProviderOptions::new()
        .set(PROMPT_CACHE_KEY, "conversation-1")
        .insert(CLIENT_METADATA, "originator", "rig")
        .set(
            ACCESS_PROGRAMS,
            AccessPrograms::cyber(CyberAccess::Standard),
        );
    let sections = serde_json::to_value(entry.get::<ChatGptExt>()).expect("the sections serialize");
    assert_eq!(
        sections,
        json!({"openai.responses": {
            "prompt_cache_key": "conversation-1",
            "client_metadata": {"originator": "rig"},
            "access_programs": {"cyber": "standard"}
        }})
    );
    for reserved in [
        "store",
        "model",
        "input",
        "instructions",
        "reasoning",
        "service_tier",
        "text",
    ] {
        assert!(
            sections["openai.responses"].get(reserved).is_none(),
            "{reserved}"
        );
    }
}

/// A terminal response with a message item reads its phase, and OpenAI's
/// own keys read nothing of it.
#[test]
fn reply_keys_read_a_message_phase() {
    let response = raw_reply(
        "openai.responses",
        ChatGptExt::PROVIDER,
        json!({
            "service_tier": "priority",
            "output": [
                {"type": "reasoning", "id": "rs_1"},
                {"type": "message", "id": "msg_1", "phase": "commentary"}
            ]
        }),
    );
    assert_eq!(
        extra_of(&response, reply::SERVICE_TIER).as_deref(),
        Some("priority")
    );
    assert_eq!(
        extra_of(&response, reply::PHASES),
        Some(vec![ItemPhase {
            id: "msg_1".to_owned(),
            phase: Some("commentary".to_owned()),
        }])
    );
    assert_eq!(extra_of(&response, openai::SERVICE_TIER), None);
}
