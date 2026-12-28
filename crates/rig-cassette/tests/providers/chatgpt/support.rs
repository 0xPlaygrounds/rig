use std::future::Future;

use rig::providers::chatgpt;
use rig::providers::openai::OpenAIConfig;
use rig_test_support::cassette_models::OpenAiModels;

use crate::cassettes::CassetteSpec;
use crate::provider_support::run_cassette;

pub(super) async fn with_chatgpt_cassette<F, Fut>(spec: impl Into<CassetteSpec>, test_body: F)
where
    F: FnOnce(OpenAiModels) -> Fut,
    Fut: Future<Output = ()>,
{
    run_cassette(
        "chatgpt",
        spec,
        "https://chatgpt.com/backend-api/codex",
        false,
        |c| {
            OpenAiModels::new(
                OpenAIConfig::with_key(&chatgpt::DIALECT, c.api_key("CHATGPT_ACCESS_TOKEN"))
                    .with_account_id(c.api_key("CHATGPT_ACCOUNT_ID"))
                    .with_base_url(c.base_url())
                    .with_instructions(""),
                rig_test_support::cassettes::local_http(),
            )
        },
        test_body,
    )
    .await;
}
