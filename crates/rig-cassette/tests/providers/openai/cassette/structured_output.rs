//! OpenAI structured output coverage, including the migrated example path.

use rig::agent::OutputMode;
use rig::providers::openai::{self, OpenAIConfig};
use rig::test_utils::RecordingHttpClient;
use rig_agent::test_utils::decode_structured_output;

use super::super::support::with_openai_cassette;
use crate::smoke_suites::run_weather_prompt_typed_and_output_schema;
use crate::support::{
    STRUCTURED_OUTPUT_PROMPT, SmokeStructuredOutput, assert_smoke_structured_output,
    smoke_structured_output_value,
};

fn output_tool_response(name: &str) -> String {
    serde_json::json!({
        "id": "resp_runtime_acceptance",
        "object": "response",
        "created_at": 0,
        "status": "completed",
        "model": "gpt-4o",
        "output": [{
            "type": "function_call",
            "id": "fc_runtime_acceptance",
            "arguments": smoke_structured_output_value().to_string(),
            "call_id": "call_runtime_acceptance",
            "name": name,
            "status": "completed"
        }],
        "tools": []
    })
    .to_string()
}

#[tokio::test]
async fn classic_tool_mode_maps_through_openai_responses() {
    let http = RecordingHttpClient::new(output_tool_response("final_result"));
    let client = OpenAIConfig::new("test-key");
    let agent = rig::AgentBuilder::new(client.connect(http.clone()).completion(openai::GPT_4O))
        .output_schema::<SmokeStructuredOutput>()
        .output_mode(OutputMode::Tool)
        .build();
    let response = agent
        .prompt(STRUCTURED_OUTPUT_PROMPT)
        .await
        .expect("Tool-mode run")
        .output();
    let structured: SmokeStructuredOutput =
        decode_structured_output("openai_classic_tool_mode", &response).expect("deserialize");
    assert_smoke_structured_output(&structured);
    let requests = http.requests();
    assert_eq!(requests.len(), 1);
    let body: serde_json::Value = serde_json::from_slice(&requests[0].body).expect("JSON");
    assert_eq!(body["tools"][0]["name"], "final_result");
    assert_ne!(
        body.pointer("/text/format/type").and_then(|v| v.as_str()),
        Some("json_schema")
    );
}

#[tokio::test]
async fn prompt_typed_and_output_schema() {
    with_openai_cassette(
        "structured_output/prompt_typed_and_output_schema",
        |client| async move {
            run_weather_prompt_typed_and_output_schema(
                client.openai.completion(openai::GPT_4O),
                client.openai.completion(openai::GPT_4O),
            )
            .await;
        },
    )
    .await;
}
