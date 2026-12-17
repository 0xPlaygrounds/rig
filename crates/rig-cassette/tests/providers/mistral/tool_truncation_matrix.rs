//! Mistral tool-call argument truncation matrix.

use std::sync::{Arc, Mutex};

use anyhow::Result;
use futures::StreamExt as _;
use rig::completion::{CompletionRequest, FinishReason};
use rig::message::AssistantContent;
use rig::streaming::{Item, StreamEvent};
use serde_json::{Value, json};

use super::support::with_mistral_cassette_result;
use crate::chat_matrices::{
    TRUNCATION_PREAMBLE, TRUNCATION_PROMPT, assert_recorded_truncated_tool_stream,
    file_report_tool_definition,
};

#[derive(Default)]
struct Observation {
    finish_reason: Option<FinishReason>,
    arguments: Vec<Value>,
    errors: Vec<String>,
}

#[tokio::test]
async fn streaming_ministral_3b_low_model() -> Result<()> {
    const S: &str = "tool_truncation_matrix/streaming_ministral_3b_low_model";
    let observed = Arc::new(Mutex::new(None));
    with_mistral_cassette_result("tool_truncation_matrix/streaming_ministral_3b_low_model", {
        let observed = Arc::clone(&observed);
        move |client| async move {
            let model = client.completion("ministral-3b-latest");
            let req = CompletionRequest::new(TRUNCATION_PROMPT)
                .preamble(TRUNCATION_PREAMBLE.to_owned())
                .tool(file_report_tool_definition())
                .additional_params(json!({ "tool_choice": "any" }))
                .max_tokens(4);
            let mut obs = Observation::default();
            match model.stream(req) {
                Err(e) => obs.errors.push(e.to_string()),
                Ok(mut stream) => {
                    while let Some(item) = stream.next().await {
                        match item {
                            Ok(Item::Event(StreamEvent::End {
                                content: AssistantContent::ToolCall(tc),
                                ..
                            })) => obs.arguments.push(tc.function.arguments_value()),
                            Ok(_) => {}
                            Err(e) => obs.errors.push(e.to_string()),
                        }
                    }
                    if let Ok(terminal) = stream.finish().await {
                        obs.finish_reason = terminal.finish_reason();
                    }
                }
            }
            *observed.lock().expect("mutex") = Some(obs);
            Ok::<_, anyhow::Error>(())
        }
    })
    .await?;

    assert_recorded_truncated_tool_stream("mistral", S, "ministral-3b-latest", 4, "any", true);
    let obs = observed.lock().expect("mutex").take().expect("observation");
    anyhow::ensure!(obs.errors.is_empty(), "{S}: {:?}", obs.errors);
    anyhow::ensure!(obs.finish_reason == Some(FinishReason::Length), "{S}");
    anyhow::ensure!(obs.arguments.len() == 1, "{S}");
    let summary = obs.arguments[0]["summary"].as_str().unwrap_or_default();
    anyhow::ensure!(TRUNCATION_PROMPT.starts_with(summary) && summary != TRUNCATION_PROMPT);
    Ok(())
}
