//! OpenRouter prompt-caching cassette suite.

use rig_test_support::cassette_models::OpenAiModels;

use super::super::support::with_openrouter_cassette;
use crate::cache_conformance::{CacheProbe, CacheSupport};
use crate::smoke_suites::{
    CacheExpect, assert_cache_prefix, run_cache_live_economics, run_cache_probe_blocking,
    run_cache_probe_stream,
};

const CACHE_MODEL: &str = "openai/gpt-4o-mini";
const SUPPORT: CacheSupport = CacheSupport {
    provider: "openrouter",
    explicit_breakpoints: false,
    reports_writes: false,
    min_cacheable_tokens: 1024,
    cache_key_field: None,
    hit_ratio_floor: 0.80,
};

fn probe() -> CacheProbe {
    CacheProbe::new("openrouter prompt caching")
}

#[tokio::test]
async fn blocking_probe_hits_and_keeps_hitting_as_the_prefix_grows() {
    with_openrouter_cassette("prompt_caching/blocking_probe", |c| async move {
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
    assert_cache_prefix("openrouter", "prompt_caching/blocking_probe", None);
}

#[tokio::test]
async fn streaming_probe_survives_the_streaming_accumulator() {
    with_openrouter_cassette("prompt_caching/streaming_probe", |c| async move {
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
    assert_cache_prefix("openrouter", "prompt_caching/streaming_probe", None);
}

#[tokio::test]
#[ignore = "requires OPENROUTER_API_KEY and spends real tokens"]
async fn live_cache_economics() {
    let client = OpenAiModels::from_env_for(&rig::providers::openai::wire::OPENROUTER)
        .expect("OPENROUTER_API_KEY");
    run_cache_live_economics(client.completion(CACHE_MODEL), &probe(), &SUPPORT).await;
}
