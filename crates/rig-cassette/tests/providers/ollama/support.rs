use std::future::Future;

use rig::providers::ollama::wire::OllamaConfig;
use rig_test_support::cassette_models::OllamaModels;

use crate::cassettes::CassetteSpec;
use crate::provider_support::run_cassette;

pub(super) async fn with_ollama_cassette<F, Fut>(spec: impl Into<CassetteSpec>, test_body: F)
where
    F: FnOnce(OllamaModels) -> Fut,
    Fut: Future<Output = ()>,
{
    run_cassette(
        "ollama",
        spec,
        "http://localhost:11434",
        true,
        |c| {
            OllamaModels::new(
                OllamaConfig::new().with_base_url(c.base_url()),
                rig_test_support::cassettes::local_http(),
            )
        },
        test_body,
    )
    .await;
}
