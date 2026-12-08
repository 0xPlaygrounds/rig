//! Z.AI's options as the bodies they encode to, and its extras. The encoder
//! tests are unit tests because no recording sends typed provider options.
//! No Z.AI recording exists, so the extras test decodes a reply built here.

use serde_json::{Value, json};

use super::*;
use crate::completion::{CompletionRequest, CompletionResponse, ProviderOptions, Reasoning};
use crate::providers::anthropic::extension::reply as anthropic;
use crate::providers::anthropic::wire::{AnthropicConfig, Messages, ZAI as MESSAGES_ZAI};
use crate::providers::openai::wire::{Chat, OpenAIConfig, ZAI};
use crate::test_utils::provider_extensions::{
    assert_keys_reserve_no_leaf, body_of, chat_reply, encoded_body, reply_of,
};
use crate::wire::{Mode, WireFrame};

const MODEL: &str = crate::providers::zai::GLM_4_6;

fn chat_wire() -> Chat {
    OpenAIConfig::with_key(&ZAI, "key").chat(MODEL)
}

#[test]
fn top_level_keys_land_at_top_level() {
    let body = body_of(
        &chat_wire(),
        ProviderOptions::new()
            .set(DO_SAMPLE, false)
            .set(REQUEST_ID, "req-1")
            .set(USER_ID, "user-1"),
    );
    assert_eq!(body["do_sample"], false);
    assert_eq!(body["request_id"], "req-1");
    assert_eq!(body["user_id"], "user-1");
}

#[test]
fn clear_thinking_joins_the_mapped_thinking() {
    let request = CompletionRequest::new("hi")
        .opt(CLEAR_THINKING, false)
        .reasoning(Reasoning::Off);
    let body =
        encoded_body(&chat_wire(), request, Mode::Unary).unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(
        body["thinking"],
        json!({"type": "disabled", "clear_thinking": false})
    );
}

#[test]
fn no_option_writes_a_leaf_the_request_or_a_mapped_option_owns() {
    let options = ProviderOptions::new()
        .set(DO_SAMPLE, true)
        .set(REQUEST_ID, "r")
        .set(USER_ID, "u")
        .set(CLEAR_THINKING, true);
    assert_keys_reserve_no_leaf(
        &[
            chat_wire(),
            OpenAIConfig::with_key(&ZAI, "key").chat("glm-5"),
        ],
        ZaiExt::PROVIDER,
        &options,
    );
}

#[tokio::test]
async fn extras_from_a_built_reply() {
    let reply = reply_of(chat_wire(), chat_reply(json!({"request_id": "req-9"}))).await;
    let extras = reply
        .extras::<ZaiExt>()
        .unwrap_or_else(|| panic!("a Z.AI reply"))
        .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(extras.request_id.as_deref(), Some("req-9"));
}

fn messages_wire() -> Messages {
    AnthropicConfig::with_key(&MESSAGES_ZAI, "sk-test").completion(crate::providers::zai::GLM_4_6)
}

/// The response `reply` folds into on Z.AI's Messages wire.
fn folded(reply: &Value) -> CompletionResponse {
    crate::test_utils::decode_reply(
        &messages_wire(),
        &CompletionRequest::new("hi"),
        Mode::Unary,
        [WireFrame::Text(reply.to_string())],
        reply.clone(),
    )
    .expect("the reply folds")
}

/// Built here, not recorded: no Z.AI Messages reply is recorded.
#[test]
fn extras_read_the_messages_stop_fields() {
    let reply = json!({
        "type": "message", "id": "msg_1", "model": crate::providers::zai::GLM_4_6, "role": "assistant",
        "content": [{"type": "text", "text": "alpha"}],
        "stop_reason": "stop_sequence", "stop_sequence": "alpha",
        "usage": {"input_tokens": 1, "output_tokens": 1}
    });
    let response = folded(&reply);
    let extras = response
        .extras::<ZaiExt>()
        .expect("a Z.AI reply")
        .expect("the extras read");
    assert_eq!(extras.stop_reason.as_deref(), Some("stop_sequence"));
    assert_eq!(extras.stop_sequence.as_deref(), Some("alpha"));
    assert!(matches!(response.extra(anthropic::STOP_REASON), Ok(None)));
}
