//! Azure's Chat options as the bodies they encode to, and its extras. The
//! encoder tests are unit tests because no recording sends typed provider
//! options. No Azure recording exists, so the extras test decodes
//! Copilot's recorded reply, which carries the same content-filter fields,
//! through the Azure wire.

use serde_json::{Value, json};

use super::*;
use crate::completion::{CompletionRequest, ProviderOptions};
use crate::providers::openai::extension::{self as openai, OpenAiExt};
use crate::providers::openai::wire::{AZURE, Chat, OpenAIConfig};
use crate::test_utils::provider_extensions::{
    assert_keys_reserve_no_leaf, body_of, recorded_reply, reply_of,
};

fn chat_wire(api_version: &str) -> Chat {
    OpenAIConfig::with_key(&AZURE, "key")
        .with_base_url("https://example.openai.azure.com")
        .with_api_version(api_version)
        .chat(crate::providers::azure::GPT_4O_MINI)
}

fn body(options: ProviderOptions) -> Value {
    body_of(&chat_wire("2025-04-01-preview"), options)
}

#[test]
fn data_sources_land_at_top_level() {
    let source = json!({
        "type": "azure_search",
        "parameters": {"endpoint": "https://search.example", "index_name": "docs"}
    });
    let body = body(ProviderOptions::new().push(DATA_SOURCES, source.clone()));
    assert_eq!(body["data_sources"], json!([source]));
}

/// Azure sets OpenAI's own Chat keys, bound to its marker, and an unbound
/// OpenAI key never reaches it.
#[test]
fn openai_chat_keys_land_on_azure() {
    let request = CompletionRequest::new("hi")
        .opt(openai::LOGPROBS.on::<AzureExt>(), true)
        .opt(openai::CHAT_TOP_LOGPROBS.on::<AzureExt>(), 2)
        .opt(openai::LOGPROBS, false);
    let body = body(request.provider_options.clone());
    assert_eq!(body["logprobs"], true);
    assert_eq!(body["top_logprobs"], 2);
    assert!(request.provider_options.contains::<OpenAiExt>());
}

#[test]
fn no_option_writes_a_leaf_the_request_or_a_mapped_option_owns() {
    let options = ProviderOptions::new()
        .insert(openai::LOGIT_BIAS.on::<AzureExt>(), 1, 1)
        .set(openai::PRESENCE_PENALTY.on::<AzureExt>(), 0.2)
        .push(DATA_SOURCES, json!({"type": "azure_search"}));
    assert_keys_reserve_no_leaf(
        &[chat_wire("2024-10-21"), chat_wire("2025-04-01-preview")],
        AzureExt::PROVIDER,
        &options,
    );
}

#[tokio::test]
async fn extras_from_a_recorded_content_filtered_reply() {
    let reply = reply_of(
        chat_wire("2025-04-01-preview"),
        recorded_reply("copilot", "agent/completion_smoke", 0),
    )
    .await;
    let extras = reply
        .extras::<AzureExt>()
        .unwrap_or_else(|| panic!("an Azure reply"))
        .unwrap_or_else(|error| panic!("{error}"));
    let prompt_filter = extras.prompt_filter_results.unwrap_or_default();
    assert_eq!(
        prompt_filter.first().map(|result| &result["prompt_index"]),
        Some(&json!(0))
    );
    assert_eq!(
        extras
            .content_filter_results
            .as_ref()
            .and_then(|results| results.pointer("/hate/filtered")),
        Some(&json!(false))
    );
    assert_eq!(extras.service_tier.as_deref(), Some("default"));
    assert_eq!(
        extras
            .completion_tokens_details
            .and_then(|details| details.rejected_prediction_tokens),
        Some(0)
    );
}
