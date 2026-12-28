//! Copilot structured output coverage, including the migrated example path.

use crate::copilot::{LIVE_MODEL, with_copilot_cassette};
use crate::smoke_suites::{
    run_structured_output_smoke, run_weather_prompt_typed_and_output_schema,
};

#[tokio::test]
async fn structured_output_smoke() {
    with_copilot_cassette(
        "structured_output/structured_output_smoke",
        |client| async move {
            run_structured_output_smoke(client.completion(LIVE_MODEL)).await;
        },
    )
    .await;
}

#[tokio::test]
async fn prompt_typed_and_output_schema() {
    with_copilot_cassette(
        "structured_output/prompt_typed_and_output_schema",
        |client| async move {
            run_weather_prompt_typed_and_output_schema(
                client.completion(LIVE_MODEL),
                client.completion(LIVE_MODEL),
            )
            .await;
        },
    )
    .await;
}
