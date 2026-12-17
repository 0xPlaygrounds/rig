//! Cohere streaming grammar cassette coverage.

use rig::completion::{CompletionRequest, FinishReason};
use rig::message::ToolChoice;

use super::super::{
    CASSETTE_MODEL,
    support::{IntegerSubtract, with_cohere_cassette},
};
use crate::provider_support::drain_stream;

#[tokio::test]
async fn none_tool_choice_streams_text() {
    with_cohere_cassette(
        "streaming_grammar/none_tool_choice_streams_text",
        |client| async move {
            let model = client.completion(CASSETTE_MODEL);
            let request =
                CompletionRequest::new("Calculate 8 - 3. Answer directly without calling a tool.")
                    .tool(rig::tool::tool_definition(&IntegerSubtract))
                    .tool_choice(ToolChoice::None)
                    .max_tokens(32);
            let run = drain_stream(model.stream(request).expect("stream should start")).await;

            assert!(!run.text.trim().is_empty(), "NONE should stream text");
            assert!(run.tool_calls.is_empty(), "NONE must suppress tool calls");
            assert_eq!(
                run.response
                    .as_ref()
                    .and_then(|response| response.finish_reason()),
                Some(FinishReason::Stop)
            );
        },
    )
    .await;
}
