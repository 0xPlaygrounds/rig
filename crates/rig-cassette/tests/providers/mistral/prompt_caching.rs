//! Mistral prompt-caching cassette suite.

use rig::providers::mistral;

use super::support::with_mistral_cassette;
use crate::cache_conformance::{CacheProbe, CacheSupport};
use crate::smoke_suites::{
    CacheExpect, assert_cache_prefix, run_cache_probe_blocking, run_cache_probe_stream,
};

const CACHE_MODEL: &str = mistral::MISTRAL_LARGE;
const SUPPORT: CacheSupport = CacheSupport {
    provider: "mistral",
    explicit_breakpoints: false,
    reports_writes: false,
    min_cacheable_tokens: 1024,
    cache_key_field: None,
    hit_ratio_floor: 0.80,
};

fn probe() -> CacheProbe {
    CacheProbe::new("mistral prompt caching").with_padding(60, "mistral prompt caching")
}

#[tokio::test]
async fn blocking_probe_surfaces_the_cache_read_mistral_reports() {
    with_mistral_cassette("prompt_caching/blocking_probe", |c| async move {
        run_cache_probe_blocking(
            c.completion(CACHE_MODEL),
            &probe(),
            &SUPPORT,
            CacheExpect::ReadSurfaced,
            "blocking probe",
        )
        .await;
    })
    .await;
    assert_cache_prefix("mistral", "prompt_caching/blocking_probe", None);
}

#[tokio::test]
async fn streaming_probe_surfaces_the_cache_read_mistral_reports() {
    with_mistral_cassette("prompt_caching/streaming_probe", |c| async move {
        run_cache_probe_stream(
            c.completion(CACHE_MODEL),
            &probe(),
            &SUPPORT,
            CacheExpect::ReadSurfaced,
            "streaming probe",
        )
        .await;
    })
    .await;
    assert_cache_prefix("mistral", "prompt_caching/streaming_probe", None);
}
