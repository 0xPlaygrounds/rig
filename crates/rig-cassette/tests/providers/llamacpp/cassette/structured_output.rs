//! llama.cpp structured output coverage.

use super::super::cassette_support::{CASSETTE_MODEL, with_llamacpp_cassette};
use crate::smoke_suites::{WeatherForecast, assert_weather_forecast, run_structured_output_smoke};

const WEATHER_PREAMBLE: &str = "You are a helpful weather assistant. Return ONLY JSON matching exactly this schema: \
     {\"city\": string, \"current\": {\"temperature_f\": number, \"humidity_pct\": integer, \"description\": string}}. \
     Every field is required. Use Fahrenheit for temperature_f. Do not omit keys. Do not wrap the JSON in markdown.";

#[tokio::test]
async fn structured_output_smoke() {
    with_llamacpp_cassette(
        "structured_output/structured_output_smoke",
        |client| async move {
            run_structured_output_smoke(client.completion(CASSETTE_MODEL)).await;
        },
    )
    .await;
}

#[tokio::test]
async fn prompt_typed_extended_details_structured_output() {
    with_llamacpp_cassette(
        "structured_output/prompt_typed_extended_details_structured_output",
        |client| async move {
            let agent = rig::AgentBuilder::new(client.completion(CASSETTE_MODEL))
                .preamble(WEATHER_PREAMBLE)
                .temperature(0.0)
                .build();
            let extended = agent
                .prompt_typed::<WeatherForecast>(
                    "Return JSON weather data for Los Angeles with fields city, current.temperature_f, current.humidity_pct, and current.description.",
                )
                .await
                .expect("extended prompt_typed should succeed");
            assert_weather_forecast(&extended.output, &["los angeles", "la"]);
            assert!(extended.usage.total_tokens.is_some_and(|n| n > 0));
        },
    )
    .await;
}
