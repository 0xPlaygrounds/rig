//! DeepSeek's reply keys read from a recorded unary reply. DeepSeek has no
//! typed request option.

use super::*;
use crate::providers::openai::wire::{DEEPSEEK, OpenAIConfig};
use crate::providers::openrouter::extension::reply as openrouter;
use crate::test_utils::provider_extensions::{extra_of, recorded_reply, reply_of};

const MODEL: &str = crate::providers::deepseek::DEEPSEEK_FLASH;

#[tokio::test]
async fn extras_from_a_unary_recording() {
    let reply = reply_of(
        OpenAIConfig::with_key(&DEEPSEEK, "key").chat(MODEL),
        recorded_reply("deepseek", "portability_matrix/from_openai_responses", 0),
    )
    .await;
    assert_eq!(extra_of(&reply, reply::PROMPT_CACHE_HIT_TOKENS), Some(256));
    assert_eq!(extra_of(&reply, reply::PROMPT_CACHE_MISS_TOKENS), Some(247));
    assert_eq!(extra_of(&reply, reply::REASONING_TOKENS), Some(25));
    assert_eq!(
        extra_of(&reply, reply::SYSTEM_FINGERPRINT).as_deref(),
        Some("aeb56401ca74e127821c4f9126dcb669")
    );
    assert!(matches!(reply.extra(openrouter::COST), Ok(None)));
}

/// A stream's `raw` is the unary document, so the extras of the recorded
/// stream equal those of the recorded unary answer of the same prompt, its
/// cache counters included.
#[tokio::test]
async fn extras_read_alike_from_a_recorded_stream() {
    use crate::test_utils::provider_extensions::{recorded_reply, streamed_reply_of};

    const SCENARIO: &str =
        "followup_hunt_matrix/{}_stop_sequence_reaches_the_wire_and_stops_generation";
    let wire = || OpenAIConfig::with_key(&DEEPSEEK, "key").chat(MODEL);
    let read = |reply: crate::completion::CompletionResponse| {
        (
            [
                reply::PROMPT_CACHE_HIT_TOKENS,
                reply::PROMPT_CACHE_MISS_TOKENS,
                reply::REASONING_TOKENS,
            ]
            .map(|key| extra_of(&reply, key)),
            extra_of(&reply, reply::SYSTEM_FINGERPRINT),
        )
    };
    let streamed = read(
        streamed_reply_of(
            wire(),
            recorded_reply("deepseek", &SCENARIO.replace("{}", "streaming"), 0),
        )
        .await,
    );
    let unary = read(
        reply_of(
            wire(),
            recorded_reply("deepseek", &SCENARIO.replace("{}", "blocking"), 0),
        )
        .await,
    );
    assert_eq!(streamed, unary);
    let [hit, miss, _] = streamed.0;
    assert!(hit.is_some());
    assert!(miss.is_some());
}
