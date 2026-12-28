//! Demonstrates a streamed run over prior conversation history.
//! Requires `OPENAI_API_KEY`.
//! Run it to see a streamed continuation of an existing exchange.

use anyhow::Result;
use rig::prelude::*;
use rig::providers::openai::{GPT_4O, OpenAI};

#[tokio::main]
async fn main() -> Result<()> {
    let reply = OpenAI::from_env()?
        .completion(GPT_4O)
        .instruct("You are a comedian here to entertain the user using humour and jokes.")
        .prompt("Entertain me!")
        .history([
            Message::user("Tell me a joke!"),
            Message::assistant("Why did the chicken cross the road?\n\nTo get to the other side!"),
        ])
        .stream_text(|_| eprint!("."))
        .await?;
    eprintln!();
    println!("{reply}");

    Ok(())
}
