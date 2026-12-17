//! Perplexity prompt-caching cassette suite.

use rig::providers::perplexity;

use super::super::support::with_perplexity_cassette;
use crate::cache_conformance::{CacheProbe, CacheSupport};
use crate::smoke_suites::{
    CacheExpect, assert_cache_prefix, run_cache_probe_blocking, run_cache_probe_stream,
};

const CACHE_MODEL: &str = perplexity::SONAR;
const SUPPORT: CacheSupport = CacheSupport {
    provider: "perplexity",
    explicit_breakpoints: false,
    reports_writes: false,
    min_cacheable_tokens: 1024,
    cache_key_field: None,
    hit_ratio_floor: 0.80,
};

fn probe() -> CacheProbe {
    CacheProbe::new("perplexity prompt caching")
}

#[tokio::test]
async fn blocking_probe_observes_no_meaningful_prefix_cache() {
    with_perplexity_cassette("prompt_caching/blocking_probe", |c| async move {
        run_cache_probe_blocking(
            c.completion(CACHE_MODEL),
            &probe(),
            &SUPPORT,
            CacheExpect::NoMeaningfulCache,
            "blocking probe",
        )
        .await;
    })
    .await;
    assert_cache_prefix("perplexity", "prompt_caching/blocking_probe", None);
}

#[tokio::test]
async fn streaming_probe_observes_no_meaningful_prefix_cache() {
    with_perplexity_cassette("prompt_caching/streaming_probe", |c| async move {
        run_cache_probe_stream(
            c.completion(CACHE_MODEL),
            &probe(),
            &SUPPORT,
            CacheExpect::NoMeaningfulCache,
            "streaming probe",
        )
        .await;
    })
    .await;
    assert_cache_prefix("perplexity", "prompt_caching/streaming_probe", None);
}
