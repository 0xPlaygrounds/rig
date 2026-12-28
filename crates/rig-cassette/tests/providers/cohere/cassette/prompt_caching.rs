//! Cohere prompt-caching cassette suite.

use rig::providers::cohere;

use super::super::support::with_cohere_cassette;
use crate::cache_conformance::{CacheProbe, CacheSupport};
use crate::smoke_suites::{
    CacheExpect, assert_cache_prefix, run_cache_agent_loop_probe, run_cache_probe_blocking,
    run_cache_probe_stream,
};

const CACHE_MODEL: &str = cohere::COMMAND_A_03_2025;
const SUPPORT: CacheSupport = CacheSupport {
    provider: "cohere",
    explicit_breakpoints: false,
    reports_writes: false,
    min_cacheable_tokens: 1024,
    cache_key_field: None,
    hit_ratio_floor: 0.80,
};

fn probe() -> CacheProbe {
    CacheProbe::new("cohere prompt caching")
}

#[tokio::test]
#[ignore = "stale cassette: its request predates the rebuilt Chat history, and Cohere never warmed past its first cached block in all three re-record attempts"]
async fn blocking_probe_warms_to_a_full_cache_hit_over_three_turns() {
    with_cohere_cassette("prompt_caching/blocking_probe", |c| async move {
        run_cache_probe_blocking(
            c.completion(CACHE_MODEL),
            &probe(),
            &SUPPORT,
            CacheExpect::WarmsOverTurns,
            "blocking probe",
        )
        .await;
    })
    .await;
    assert_cache_prefix("cohere", "prompt_caching/blocking_probe", Some(&SUPPORT));
}

#[tokio::test]
#[ignore = "re-recording on the Compatibility API failed three times: it reports cached_tokens 0 on every turn"]
async fn streaming_probe_warms_to_a_full_cache_hit_over_three_turns() {
    with_cohere_cassette("prompt_caching/streaming_probe", |c| async move {
        run_cache_probe_stream(
            c.completion(CACHE_MODEL),
            &probe(),
            &SUPPORT,
            CacheExpect::WarmsOverTurns,
            "streaming probe",
        )
        .await;
    })
    .await;
    assert_cache_prefix("cohere", "prompt_caching/streaming_probe", Some(&SUPPORT));
}

#[tokio::test]
async fn agent_loop_does_not_move_its_own_prefix() {
    with_cohere_cassette("prompt_caching/agent_loop", |c| async move {
        run_cache_agent_loop_probe(c.completion(CACHE_MODEL), &probe(), "cohere").await;
    })
    .await;
    assert_cache_prefix("cohere", "prompt_caching/agent_loop", Some(&SUPPORT));
}
