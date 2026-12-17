//! Groq prompt-caching cassette suite.

use super::support::with_groq_prompt_caching_cassette;
use crate::cache_conformance::{CacheProbe, CacheSupport};
use crate::smoke_suites::{
    CacheExpect, assert_cache_prefix, run_cache_probe_blocking, run_cache_probe_stream,
};

const CACHE_MODEL: &str = rig::providers::groq::GPT_OSS_20B;
const SUPPORT: CacheSupport = CacheSupport {
    provider: "groq",
    explicit_breakpoints: false,
    reports_writes: false,
    min_cacheable_tokens: 1024,
    cache_key_field: None,
    hit_ratio_floor: 0.80,
};

fn probe() -> CacheProbe {
    CacheProbe::new("groq prompt caching").with_padding(60, "groq prompt caching")
}

#[tokio::test]
async fn blocking_probe_surfaces_the_cache_read_groq_reports() {
    with_groq_prompt_caching_cassette("prompt_caching/blocking_probe", |c| async move {
        let probe = CacheProbe {
            max_tokens: 1024,
            ..probe()
        };
        run_cache_probe_blocking(
            c.completion(CACHE_MODEL),
            &probe,
            &SUPPORT,
            CacheExpect::ReadSurfaced,
            "blocking probe",
        )
        .await;
    })
    .await;
    assert_cache_prefix("groq", "prompt_caching/blocking_probe", None);
}

#[tokio::test]
#[ignore = "stale cassette: its request predates item-shaped history, and Groq's cache never warmed in any re-record attempt"]
async fn streaming_probe_surfaces_the_cache_read_groq_reports() {
    with_groq_prompt_caching_cassette("prompt_caching/streaming_probe", |c| async move {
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
    assert_cache_prefix("groq", "prompt_caching/streaming_probe", None);
}
