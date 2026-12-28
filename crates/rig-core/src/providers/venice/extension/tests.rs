//! Venice's options as the bodies they encode to, and its extras read from
//! a recorded reply. The encoder tests are unit tests because no recording
//! sends typed provider options.

use serde_json::json;

use super::*;
use crate::completion::ProviderOptions;
use crate::providers::openai::wire::{Chat, OpenAIConfig, VENICE};
use crate::test_utils::provider_extensions::{
    assert_keys_reserve_no_leaf, body_of, extra_of, recorded_reply, reply_of,
};

fn chat_wire() -> Chat {
    OpenAIConfig::with_key(&VENICE, "key").chat("qwen3-5-9b")
}

/// Every key, set.
fn every_key() -> ProviderOptions {
    ProviderOptions::new()
        .set(PROMPT_CACHE_KEY, "k1")
        .set(CHARACTER_SLUG, "alan-watts")
        .set(STRIP_THINKING_RESPONSE, true)
        .set(ENABLE_WEB_SEARCH, WebSearchMode::On)
        .set(ENABLE_WEB_SCRAPING, true)
        .set(ENABLE_X_SEARCH, true)
        .set(ENABLE_WEB_CITATIONS, true)
        .set(INCLUDE_SEARCH_RESULTS_IN_STREAM, true)
        .set(RETURN_SEARCH_RESULTS_AS_DOCUMENTS, true)
        .set(INCLUDE_VENICE_SYSTEM_PROMPT, false)
}

#[test]
fn parameter_keys_land_under_venice_parameters() {
    let body = body_of(&chat_wire(), every_key());
    assert_eq!(body["prompt_cache_key"], "k1");
    assert_eq!(
        body["venice_parameters"],
        json!({
            "character_slug": "alan-watts",
            "strip_thinking_response": true,
            "enable_web_search": "on",
            "enable_web_scraping": true,
            "enable_x_search": true,
            "enable_web_citations": true,
            "include_search_results_in_stream": true,
            "return_search_results_as_documents": true,
            "include_venice_system_prompt": false
        })
    );
}

/// A run's parameter replaces the agent's at its own pointer and keeps the
/// agent's others in the same block.
#[test]
fn an_overlay_keeps_the_other_parameters() {
    let agent = ProviderOptions::new()
        .set(ENABLE_WEB_SEARCH, WebSearchMode::Auto)
        .set(CHARACTER_SLUG, "alan-watts");
    let run = ProviderOptions::new().set(ENABLE_WEB_SEARCH, WebSearchMode::Off);
    let body = body_of(&chat_wire(), agent.overlay(&run));
    assert_eq!(
        body["venice_parameters"],
        json!({"character_slug": "alan-watts", "enable_web_search": "off"})
    );
}

#[test]
fn no_option_writes_a_leaf_the_request_or_a_mapped_option_owns() {
    assert_keys_reserve_no_leaf(&[chat_wire()], VeniceExt::PROVIDER, &every_key());
}

#[tokio::test]
async fn extras_from_a_unary_recording() {
    let reply = reply_of(
        chat_wire(),
        recorded_reply("venice", "agent/completion_smoke", 0),
    )
    .await;
    let cost = extra_of(&reply, reply::COST).unwrap_or_default();
    assert_eq!(cost.usd, Some(0.0002562));
    assert_eq!(cost.diem, Some(0.0));
    let echo = extra_of(&reply, reply::VENICE_PARAMETERS).unwrap_or_default();
    assert_eq!(echo.enable_e2ee, Some(true));
    assert_eq!(echo.include_venice_system_prompt, Some(true));
    assert_eq!(echo.enable_web_search, Some(WebSearchMode::Off));
    assert_eq!(echo.disable_thinking, Some(false));
    assert_eq!(echo.web_search_citations, Some(Vec::new()));
}

/// A stream's `raw` is the unary document: the recorded stream's cost reads
/// as the recorded unary answer of the same prompt states it. Venice echoes
/// its parameters in a unary body only.
#[tokio::test]
async fn extras_read_alike_from_a_recorded_stream() {
    use crate::test_utils::provider_extensions::{recorded_reply, streamed_reply_of};

    const SCENARIO: &str = "turn_termination_matrix/{}_truncated_turn_reports_length_and_cap";
    let read = |reply: crate::completion::CompletionResponse| {
        (
            extra_of(&reply, reply::COST),
            extra_of(&reply, reply::VENICE_PARAMETERS),
        )
    };
    let streamed = read(
        streamed_reply_of(
            chat_wire(),
            recorded_reply("venice", &SCENARIO.replace("{}", "streaming"), 0),
        )
        .await,
    );
    let unary = read(
        reply_of(
            chat_wire(),
            recorded_reply("venice", &SCENARIO.replace("{}", "blocking"), 0),
        )
        .await,
    );
    assert!(streamed.0.is_some());
    assert_eq!(streamed.0, unary.0);
    assert!(unary.1.is_some());
    assert_eq!(streamed.1, None);
}
