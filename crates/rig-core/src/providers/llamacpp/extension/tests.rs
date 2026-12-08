//! llama.cpp's options as the bodies they encode to, and its extras read
//! from a recorded reply. The encoder tests are unit tests because no
//! recording sends typed provider options.

use serde_json::json;

use super::*;
use crate::completion::ProviderOptions;
use crate::providers::openai::wire::{Chat, LLAMACPP, OpenAIConfig};
use crate::test_utils::provider_extensions::{
    assert_keys_reserve_no_leaf, body_of, recorded_reply, reply_of,
};

fn chat_wire() -> Chat {
    OpenAIConfig::with_key(&LLAMACPP, "key").chat(crate::providers::llamacpp::LLAMA_CPP)
}

/// Every key, set.
fn every_key() -> ProviderOptions {
    ProviderOptions::new()
        .insert(CHAT_TEMPLATE_KWARGS, "enable_thinking", json!(false))
        .set(REASONING_FORMAT, ReasoningFormat::DeepseekLegacy)
        .set(N_PROBS, 3)
        .set(SAMPLERS, ["top_k", "temperature"].map(String::from))
        .set(TOP_K, 20)
        .set(MIN_P, 0.1)
        .set(TYPICAL_P, 0.9)
        .set(MIROSTAT, 2)
        .set(MIROSTAT_TAU, 5.0)
        .set(MIROSTAT_ETA, 0.1)
        .set(ID_SLOT, 1)
        .set(TIMINGS_PER_TOKEN, true)
}

#[test]
fn every_key_lands_at_top_level() {
    let body = body_of(&chat_wire(), every_key());
    assert_eq!(
        body["chat_template_kwargs"],
        json!({"enable_thinking": false})
    );
    assert_eq!(body["reasoning_format"], "deepseek-legacy");
    assert_eq!(body["n_probs"], 3);
    assert_eq!(body["samplers"], json!(["top_k", "temperature"]));
    assert_eq!(body["top_k"], 20);
    assert_eq!(body["min_p"], 0.1);
    assert_eq!(body["typical_p"], 0.9);
    assert_eq!(body["mirostat"], 2);
    assert_eq!(body["mirostat_tau"], 5.0);
    assert_eq!(body["mirostat_eta"], 0.1);
    assert_eq!(body["id_slot"], 1);
    assert_eq!(body["timings_per_token"], true);
}

#[test]
fn no_option_writes_a_leaf_the_request_or_a_mapped_option_owns() {
    assert_keys_reserve_no_leaf(&[chat_wire()], LlamaCppExt::PROVIDER, &every_key());
}

#[tokio::test]
async fn extras_from_a_unary_recording() {
    let reply = reply_of(
        chat_wire(),
        recorded_reply("llamacpp", "agent/completion_smoke", 0),
    )
    .await;
    let extras = reply
        .extras::<LlamaCppExt>()
        .unwrap_or_else(|| panic!("a llama.cpp reply"))
        .unwrap_or_else(|error| panic!("{error}"));
    let timings = extras.timings.unwrap_or_default();
    assert_eq!(timings.cache_n, Some(0));
    assert_eq!(timings.prompt_n, Some(40));
    assert_eq!(timings.prompt_ms, Some(84.787));
    assert_eq!(timings.predicted_n, Some(46));
    assert_eq!(timings.predicted_ms, Some(254.504));
}

/// A stream's `raw` is the unary document: the recorded stream's timings
/// read as the recorded unary answer of the same prompt states them. Each
/// answer measures its own milliseconds.
#[tokio::test]
async fn extras_read_alike_from_a_recorded_stream() {
    use crate::test_utils::provider_extensions::{recorded_reply, streamed_reply_of};

    let read = |reply: crate::completion::CompletionResponse| {
        reply
            .extras::<LlamaCppExt>()
            .unwrap_or_else(|| panic!("a llama.cpp reply"))
            .unwrap_or_else(|error| panic!("{error}"))
            .timings
            .unwrap_or_default()
    };
    let streamed = read(
        streamed_reply_of(
            chat_wire(),
            recorded_reply(
                "llamacpp",
                "truncation_matrix/streaming_tool_call_cut_mid_arguments",
                0,
            ),
        )
        .await,
    );
    let unary = read(
        reply_of(
            chat_wire(),
            recorded_reply(
                "llamacpp",
                "truncation_matrix/tool_call_cut_mid_arguments",
                0,
            ),
        )
        .await,
    );
    assert!(streamed.prompt_ms.is_some() && streamed.predicted_ms.is_some());
    assert_eq!(streamed.cache_n, unary.cache_n);
    assert_eq!(streamed.prompt_n, unary.prompt_n);
    assert_eq!(streamed.predicted_n, unary.predicted_n);
}
