//! Demonstrates a streamed run over prior conversation history.
//! Requires `OPENAI_API_KEY`.
//! Run it to see a streamed continuation of an existing exchange.

use anyhow::Result;
use rig::agent::PromptResponse;
use rig::prelude::*;
use rig::providers::openai::{self, OpenAI};

const PREAMBLE: &str = "You are a comedian here to entertain the user using humour and jokes.";
const PROMPT: &str = "Entertain me!";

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
    let stream = agent.prompt(PROMPT).history(history).stream();
    let response = PromptResponse::from_stream(stream).await?;
    println!("{response}");

    Ok(())
}
