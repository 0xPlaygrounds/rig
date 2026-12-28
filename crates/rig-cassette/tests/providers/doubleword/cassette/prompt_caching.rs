//! Doubleword prompt-caching cassette suite.

use rig::providers::doubleword;

use super::super::support::with_doubleword_cassette;
use crate::cache_conformance::{CacheProbe, CacheSupport};
use crate::smoke_suites::{
    CacheExpect, assert_cache_prefix, run_cache_probe_blocking, run_cache_probe_stream,
};

const CACHE_MODEL: &str = doubleword::QWEN3_5_9B;
const SUPPORT: CacheSupport = CacheSupport {
    provider: "doubleword",
    explicit_breakpoints: false,
    reports_writes: false,
    min_cacheable_tokens: 1024,
    cache_key_field: None,
    hit_ratio_floor: 0.80,
};

fn probe() -> CacheProbe {
    CacheProbe::new("doubleword prompt caching")
}

#[tokio::test]
#[ignore = "stale cassette: its third request predates the merge of the user messages around a reasoning-only turn, and Doubleword cached none of a byte-identical second turn in all six re-record attempts"]
async fn blocking_probe_hits_and_keeps_hitting_as_the_prefix_grows() {
    with_doubleword_cassette("prompt_caching/blocking_probe", |c| async move {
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
    assert_cache_prefix("doubleword", "prompt_caching/blocking_probe", None);
}

#[tokio::test]
async fn streaming_probe_survives_the_streaming_accumulator() {
    with_doubleword_cassette("prompt_caching/streaming_probe", |c| async move {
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
    assert_cache_prefix("doubleword", "prompt_caching/streaming_probe", None);
}
