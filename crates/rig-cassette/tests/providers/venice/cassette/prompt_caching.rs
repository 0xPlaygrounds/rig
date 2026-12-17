//! Venice prompt-caching cassette suite.

use rig::providers::openai::wire::VENICE;
use rig::providers::venice;
use rig_test_support::cassette_models::OpenAiModels;

use super::super::support::with_venice_cassette;
use crate::cache_conformance::{CacheProbe, CacheSupport, assert_cache_key_stable};
use crate::smoke_suites::{
    CacheExpect, assert_cache_prefix, run_cache_live_economics, run_cache_probe_blocking,
    run_cache_probe_stream,
};

const CACHE_MODEL: &str = venice::QWEN3_5_9B;
const SUPPORT: CacheSupport = CacheSupport {
    provider: "venice",
    explicit_breakpoints: false,
    reports_writes: false,
    min_cacheable_tokens: 1024,
    cache_key_field: None,
    hit_ratio_floor: 0.80,
};
const KEYED_SUPPORT: CacheSupport = CacheSupport {
    cache_key_field: Some("prompt_cache_key"),
    ..SUPPORT
};

fn probe() -> CacheProbe {
    CacheProbe::new("venice prompt caching")
}

#[tokio::test]
#[ignore = "stale cassette: its request predates the rebuilt Chat history, and Venice cached none of a byte-identical second turn in all three re-record attempts"]
async fn blocking_probe_hits_and_keeps_hitting_as_the_prefix_grows() {
    with_venice_cassette("prompt_caching/blocking_probe", |c| async move {
        run_cache_probe_blocking(
            c.completion(CACHE_MODEL),
            &probe(),
            &SUPPORT,
            CacheExpect::Conformance,
            "blocking probe",
        )
        .await;
    })
    .await;
    assert_cache_prefix("venice", "prompt_caching/blocking_probe", Some(&SUPPORT));
}

#[tokio::test]
async fn streaming_probe_survives_the_streaming_accumulator() {
    with_venice_cassette("prompt_caching/streaming_probe", |c| async move {
        run_cache_probe_stream(
            c.completion(CACHE_MODEL),
            &probe(),
            &SUPPORT,
            CacheExpect::Conformance,
            "streaming probe",
        )
        .await;
    })
    .await;
    assert_cache_prefix("venice", "prompt_caching/streaming_probe", Some(&SUPPORT));
}

#[tokio::test]
async fn prompt_cache_key_reaches_the_wire_and_is_stable() {
    with_venice_cassette("prompt_caching/cache_key_stable", |c| async move {
        let probe = CacheProbe {
            max_tokens: 1024,
            ..probe()
        }
        .with_provider_options(rig::completion::ProviderOptions::new().set(
            rig::providers::venice::extension::PROMPT_CACHE_KEY,
            "rig-cache-conformance-venice",
        ));
        run_cache_probe_blocking(
            c.completion(CACHE_MODEL),
            &probe,
            &KEYED_SUPPORT,
            CacheExpect::Conformance,
            "keyed probe",
        )
        .await;
    })
    .await;
    assert_cache_prefix("venice", "prompt_caching/cache_key_stable", Some(&SUPPORT));
    assert_cache_key_stable("venice", "prompt_caching/cache_key_stable", &KEYED_SUPPORT);
}

#[tokio::test]
#[ignore = "requires VENICE_API_KEY and spends real tokens"]
async fn live_cache_economics() {
    let client = OpenAiModels::from_env_for(&VENICE).expect("VENICE_API_KEY");
    run_cache_live_economics(client.completion(CACHE_MODEL), &probe(), &SUPPORT).await;
}
