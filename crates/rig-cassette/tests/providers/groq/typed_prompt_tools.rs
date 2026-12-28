//! Groq typed-output plus tool-call coverage.

use anyhow::Result;
use rig::providers::openai::wire::GROQ;
use rig_test_support::cassette_models::OpenAiModels;

use super::TYPED_PROMPT_TOOLS_MODEL;
use crate::smoke_suites::run_typed_prompt_weather;

#[tokio::test]
#[ignore = "requires GROQ_API_KEY"]
async fn prompt_typed_with_tool_call_roundtrip() -> Result<()> {
    let groq = OpenAiModels::from_env_for(&GROQ).expect("GROQ_API_KEY should be set");
    run_typed_prompt_weather(
        rig::AgentBuilder::new(groq.completion(TYPED_PROMPT_TOOLS_MODEL)),
        "You are a helpful assistant. When asked about weather, call the `weather` tool exactly once with the requested city. \
         The only valid tool name is `weather`; never invent or call any other tool. \
         After receiving the weather tool result, do not call any more tools. \
         Then respond with ONLY minified JSON matching exactly this schema: \
         {\"city\": string, \"weather\": string}. \
         The `city` field is required and must contain the requested city exactly. \
         The `weather` field is required and must contain the tool result verbatim. \
         For the prompt asking about London, a valid final answer looks like: \
         {\"city\":\"London\",\"weather\":\"The weather in London is all fire and brimstone\"}. \
         DO NOT wrap the JSON in markdown or add explanatory text.",
        "Hello, whats the weather in London?",
        None,
        None,
    )
    .await
}
