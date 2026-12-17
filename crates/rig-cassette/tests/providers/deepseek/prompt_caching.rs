//! DeepSeek prompt-caching cassette suite.

use rig::providers::deepseek;
use rig::providers::openai::wire::DEEPSEEK;
use rig_test_support::cassette_models::OpenAiModels;

use super::support::with_deepseek_cassette;
use crate::cache_conformance::{CacheProbe, CacheSupport};
use crate::smoke_suites::{
    CacheExpect, assert_cache_prefix, run_cache_live_economics, run_cache_probe_stream,
};

const CACHE_MODEL: &str = deepseek::DEEPSEEK_V4_FLASH;
const SUPPORT: CacheSupport = CacheSupport {
    provider: "deepseek",
    explicit_breakpoints: false,
    reports_writes: false,
    min_cacheable_tokens: 64,
    cache_key_field: None,
    hit_ratio_floor: 0.80,
};

fn probe() -> CacheProbe {
    CacheProbe::new("deepseek prompt caching")
}

#[tokio::test]
async fn streaming_probe_survives_the_streaming_accumulator() {
    with_deepseek_cassette("prompt_caching/streaming_probe", |c| async move {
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
    assert_cache_prefix("deepseek", "prompt_caching/streaming_probe", None);
}

#[tokio::test]
#[ignore = "requires DEEPSEEK_API_KEY and spends real tokens"]
async fn live_cache_economics() {
    let client = OpenAiModels::from_env_for(&DEEPSEEK).expect("DEEPSEEK_API_KEY");
    run_cache_live_economics(client.completion(CACHE_MODEL), &probe(), &SUPPORT).await;
}
