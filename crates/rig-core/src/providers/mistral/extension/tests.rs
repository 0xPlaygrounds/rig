//! Mistral's options as the bodies they encode to, and its extras read
//! from a recorded reply. The encoder tests are unit tests because no
//! recording sends typed provider options.

use serde_json::json;

use super::*;
use crate::completion::ProviderOptions;
use crate::providers::openai::wire::{Chat, MISTRAL, OpenAIConfig};
use crate::test_utils::provider_extensions::{
    assert_keys_reserve_no_leaf, body_of, recorded_reply, reply_of,
};

fn chat_wire(model: &str) -> Chat {
    OpenAIConfig::with_key(&MISTRAL, "key").chat(model)
}

/// Every key, set.
fn every_key() -> ProviderOptions {
    ProviderOptions::new()
        .set(PROMPT_MODE, PromptMode::Reasoning)
        .set(SAFE_PROMPT, true)
        .set(PROMPT_CACHE_KEY, "tenant-1")
        .set(FREQUENCY_PENALTY, 0.3)
        .set(PRESENCE_PENALTY, 0.4)
        .set(PREDICTION, Prediction::content("draft"))
}

#[test]
fn every_key_lands_at_top_level() {
    let body = body_of(&chat_wire("magistral-medium-latest"), every_key());
    assert_eq!(body["prompt_mode"], "reasoning");
    assert_eq!(body["safe_prompt"], true);
    assert_eq!(body["prompt_cache_key"], "tenant-1");
    assert_eq!(body["frequency_penalty"], 0.3);
    assert_eq!(body["presence_penalty"], 0.4);
    assert_eq!(
        body["prediction"],
        json!({"type": "content", "content": "draft"})
    );
}

#[test]
fn no_option_writes_a_leaf_the_request_or_a_mapped_option_owns() {
    assert_keys_reserve_no_leaf(
        &[
            chat_wire("magistral-medium-latest"),
            chat_wire("mistral-large-latest"),
        ],
        MistralExt::PROVIDER,
        &every_key(),
    );
}

#[tokio::test]
async fn extras_from_a_unary_recording() {
    let reply = reply_of(
        chat_wire("voxtral-small-latest"),
        recorded_reply(
            "mistral",
            "multimodal_content/blocking_raw_model_sends_audio",
            0,
        ),
    )
    .await;
    let extras = reply
        .extras::<MistralExt>()
        .unwrap_or_else(|| panic!("a Mistral reply"))
        .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(extras.service_tier.as_deref(), Some("standard"));
    assert_eq!(extras.prompt_audio_seconds, Some(5));
    assert_eq!(extras.num_cached_tokens, None);
    let details = extras.prompt_tokens_details.unwrap_or_default();
    assert_eq!(details.audio_tokens, Some(375));
    assert_eq!(details.cached_tokens, Some(9));
}

/// A stream's `raw` is the unary document: the recorded stream's extras
/// read as the recorded unary answer of the same prompt states them. The
/// cache was cold for one answer only.
#[tokio::test]
async fn extras_read_alike_from_a_recorded_stream() {
    use crate::test_utils::provider_extensions::{recorded_reply, streamed_reply_of};

    let read = |reply: crate::completion::CompletionResponse| {
        reply
            .extras::<MistralExt>()
            .unwrap_or_else(|| panic!("a Mistral reply"))
            .unwrap_or_else(|error| panic!("{error}"))
    };
    let streamed = read(
        streamed_reply_of(
            chat_wire("model"),
            recorded_reply("mistral", "history_survival_matrix/streaming", 0),
        )
        .await,
    );
    let unary = read(
        reply_of(
            chat_wire("model"),
            recorded_reply("mistral", "history_survival_matrix/unary", 0),
        )
        .await,
    );
    assert_eq!(streamed.service_tier, unary.service_tier);
    assert_eq!(streamed.prompt_audio_seconds, unary.prompt_audio_seconds);
    assert_eq!(streamed.num_cached_tokens, unary.num_cached_tokens);
    assert!(streamed.prompt_tokens_details.is_some());
}
