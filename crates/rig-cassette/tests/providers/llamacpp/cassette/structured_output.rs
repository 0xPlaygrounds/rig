//! llama.cpp structured output coverage, including the migrated example path.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::support::{
    STRUCTURED_OUTPUT_PROMPT, SmokeStructuredOutput, assert_contains_any_case_insensitive,
    assert_nonempty_response, assert_smoke_structured_output,
};

use super::super::cassette_support::*;

const WEATHER_PREAMBLE: &str = "You are a helpful weather assistant. Return ONLY JSON matching exactly this schema: \
     {\"city\": string, \"current\": {\"temperature_f\": number, \"humidity_pct\": integer, \"description\": string}}. \
     Every field is required. Use Fahrenheit for temperature_f. Do not omit keys. Do not wrap the JSON in markdown.";

#[derive(Debug, Deserialize, JsonSchema, Serialize)]
struct Conditions {
    temperature_f: f64,
    humidity_pct: u8,
    description: String,
}

#[derive(Debug, Deserialize, JsonSchema, Serialize)]
struct WeatherForecast {
    city: String,
    current: Conditions,
}

fn assert_weather_forecast(forecast: &WeatherForecast, expected_city: &[&str]) {
    assert_nonempty_response(&forecast.city);
    assert_contains_any_case_insensitive(&forecast.city, expected_city);
    assert_nonempty_response(&forecast.current.description);
    assert!(
        forecast.current.temperature_f.is_finite(),
        "temperature should be finite"
    );
    assert!(
        (-100.0..=150.0).contains(&forecast.current.temperature_f),
        "temperature should be in a plausible Fahrenheit range, got {}",
        forecast.current.temperature_f
    );
    assert!(
        forecast.current.humidity_pct <= 100,
        "humidity should be within 0..=100, got {}",
        forecast.current.humidity_pct
    );
}

#[tokio::test]
async fn structured_output_smoke() {
    with_llamacpp_cassette(
        "structured_output/structured_output_smoke",
        |client| async move {
            let agent = rig::AgentBuilder::new(client.completion(CASSETTE_MODEL)).build();

            let response: SmokeStructuredOutput = agent
                .prompt(STRUCTURED_OUTPUT_PROMPT)
                .typed()
                .await
                .expect("structured output prompt should succeed")
                .output;

            assert_smoke_structured_output(&response);
        },
    )
    .await;
}

#[tokio::test]
async fn prompt_typed_extended_details_structured_output() {
    with_llamacpp_cassette("structured_output/prompt_typed_extended_details_structured_output", |client| async move {
        let model = CASSETTE_MODEL;
        let agent = rig::AgentBuilder::new(client.completion(model))
            .preamble(WEATHER_PREAMBLE)
            .temperature(0.0)
            .build();

        let extended = agent
            .prompt(
                "Return JSON weather data for Los Angeles with fields city, current.temperature_f, current.humidity_pct, and current.description.",
            )
            .typed::<WeatherForecast>()
            .await
            .expect("extended prompt_typed should succeed");
        assert_weather_forecast(&extended.output, &["los angeles", "la"]);
        assert!(
            extended.usage.total_tokens.is_some_and(|n| n > 0),
            "usage should be populated"
        );
    })
    .await;
}
