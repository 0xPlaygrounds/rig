//! Together AI's options as the bodies they encode to, and its extras. The
//! encoder tests are unit tests because no recording sends typed provider
//! options. No Together recording exists, so the extras test decodes a
//! reply built here.

use serde_json::json;

use super::*;
use crate::completion::ProviderOptions;
use crate::providers::openai::wire::{Chat, OpenAIConfig, TOGETHER};
use crate::test_utils::provider_extensions::{
    assert_keys_reserve_no_leaf, body_of, chat_reply, reply_of,
};

const MODEL: &str = "Qwen/Qwen3-235B-A22B-Thinking-2507";

fn chat_wire() -> Chat {
    OpenAIConfig::with_key(&TOGETHER, "key").chat(MODEL)
}

/// Every key, set.
fn every_key() -> ProviderOptions {
    ProviderOptions::new()
        .insert(CHAT_TEMPLATE_KWARGS, "enable_thinking", json!(false))
        .set(TOP_K, 50)
        .set(MIN_P, 0.05)
        .set(REPETITION_PENALTY, 1.2)
        .set(SAFETY_MODEL, "meta-llama/Meta-Llama-Guard-3-8B")
}

#[test]
fn every_key_lands_at_top_level() {
    let body = body_of(&chat_wire(), every_key());
    assert_eq!(
        body["chat_template_kwargs"],
        json!({"enable_thinking": false})
    );
    assert_eq!(body["top_k"], 50);
    assert_eq!(body["min_p"], 0.05);
    assert_eq!(body["repetition_penalty"], 1.2);
    assert_eq!(body["safety_model"], "meta-llama/Meta-Llama-Guard-3-8B");
}

#[test]
fn no_option_writes_a_leaf_the_request_or_a_mapped_option_owns() {
    assert_keys_reserve_no_leaf(&[chat_wire()], TogetherExt::PROVIDER, &every_key());
}

#[tokio::test]
async fn extras_from_a_built_reply() {
    let reply = reply_of(
        chat_wire(),
        chat_reply(json!({
            "warnings": [{"message": "max_tokens was reduced"}],
            "choices": [{"message": {"reasoning": "The user greets."}}]
        })),
    )
    .await;
    let extras = reply
        .extras::<TogetherExt>()
        .unwrap_or_else(|| panic!("a Together reply"))
        .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(
        extras.warnings,
        Some(vec![json!({"message": "max_tokens was reduced"})])
    );
    assert_eq!(extras.reasoning.as_deref(), Some("The user greets."));
}
