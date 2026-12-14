//! Demonstrates a streamed run over prior conversation history.
//! Requires `OPENAI_API_KEY`.
//! Run it to see a streamed continuation of an existing exchange.

use anyhow::{Result, anyhow};
use futures::StreamExt;
use rig::prelude::*;
use rig::providers::openai::{self, OpenAI};
use rig::wasm_compat::WasmBoxedStream;

const PREAMBLE: &str = "You are a comedian here to entertain the user using humour and jokes.";
const PROMPT: &str = "Entertain me!";

async fn collect_stream_final_response(
    stream: &mut WasmBoxedStream<'static, Result<MultiTurnStreamItem, PromptError>>,
) -> Result<String> {
    let mut final_response = None;

    while let Some(item) = stream.next().await {
        if let MultiTurnStreamItem::FinalResponse(response) = item? {
            final_response = Some(response.output().to_owned());
        }
    }

    final_response.ok_or_else(|| anyhow!("stream finished without a final response"))
}

fn sample_history() -> Vec<Message> {
    vec![
        Message::user("Tell me a joke!"),
        Message::assistant("Why did the chicken cross the road?\n\nTo get to the other side!"),
    ]
}

#[tokio::main]
async fn main() -> Result<()> {
    let agent = AgentBuilder::new(OpenAI::from_env()?.completion(openai::GPT_4O))
        .preamble(PREAMBLE)
        .build();

    let history = sample_history();
    let mut stream = agent.prompt(PROMPT).history(&history).stream();
    let response = collect_stream_final_response(&mut stream).await?;
    println!("{response}");

    Ok(())
}
