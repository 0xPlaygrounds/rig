//! Demonstrates the smallest useful agent setup with OpenAI.
//! Requires `OPENAI_API_KEY`.
//! Run it to see the provider/client/agent/prompt flow end to end.

use anyhow::Result;
use rig::ModelExt;
use rig::providers::openai::{GPT_4O, OpenAI};

#[tokio::main]
async fn main() -> Result<()> {
    let response = OpenAI::from_env()?
        .completion(GPT_4O)
        .instruct("You are a comedian here to entertain the user using humour and jokes.")
        .prompt("Entertain me!")
        .await?;
    println!("{response}");

    Ok(())
}
