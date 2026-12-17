//! Raw provider response capture on DeepSeek's streaming chat-completions path.

use futures::StreamExt as _;
use rig::completion::CompletionRequest;
use rig::message::AssistantContent;
use rig::providers::deepseek;
use rig::streaming::{Item, StreamEvent};
use serde_json::json;

use super::support::with_deepseek_cassette_result;
use crate::raw_capture::{assert_no_request_id, chat};
use crate::support::Observed;

#[tokio::test]
async fn stream_reasoning_raw_round_trips_terminal_type() {
    const SCENARIO: &str =
        "raw_stream_capture_matrix/stream_reasoning_raw_round_trips_terminal_type";
    let observed = Observed::default();
    let sink = observed.clone();
    with_deepseek_cassette_result(
        "raw_stream_capture_matrix/stream_reasoning_raw_round_trips_terminal_type",
        |client| async move {
            let req =
                CompletionRequest::new("What is 17 multiplied by 23? Reply with only the number.")
                    .additional_params(json!({ "thinking": { "type": "enabled" } }))
                    .max_tokens(640);
            let mut stream = client.completion(deepseek::DEEPSEEK_V4_FLASH).stream(req)?;
            let (mut reasoning, mut text) = (String::new(), String::new());
            while let Some(item) = stream.next().await {
                match item.expect("stream item") {
                    Item::Event(StreamEvent::Reasoning { text: r, .. }) => reasoning.push_str(&r),
                    Item::Event(StreamEvent::End {
                        content: AssistantContent::Reasoning(r),
                        ..
                    }) => reasoning = r.text,
                    Item::Event(StreamEvent::Text { text: chunk, .. }) => text.push_str(&chunk),
                    _ => {}
                }
            }
            let terminal = stream.finish().await.expect("terminal record");
            sink.put((reasoning, text, terminal));
            Ok::<(), anyhow::Error>(())
        },
    )
    .await
    .expect("stream_reasoning_raw_round_trips_terminal_type should replay from its cassette");

    let (reasoning, text, terminal) = observed.take();
    chat::assert_terminal_round_trips(&terminal);
    let frame = chat::recorded_sole_usage_frame("deepseek", SCENARIO);
    chat::assert_terminal_reproduces_frame(&terminal, "deepseek", &frame, "the recorded frame");
    assert_no_request_id(terminal.provider_request_id.as_deref(), "deepseek");
    let request_body = crate::cassettes::recorded_json_request("deepseek", SCENARIO);
    assert_eq!(request_body["stream"], json!(true));
    assert_eq!(request_body["thinking"], json!({ "type": "enabled" }));

    let recorded_reasoning: String =
        crate::cassettes::recorded_sse_json_frames("deepseek", SCENARIO)
            .iter()
            .filter_map(|f| f["choices"][0]["delta"]["reasoning_content"].as_str())
            .collect();
    assert!(!recorded_reasoning.trim().is_empty());
    assert_eq!(reasoning, recorded_reasoning);
    assert!(!text.is_empty());
    assert_eq!(
        terminal.raw["choices"][0]["message"]["reasoning_content"],
        json!(recorded_reasoning)
    );
}
