//! Demonstrates keeping a conversation across prompts.
//!
//! The conversation is kept by `rig::memory`: each run starts from its
//! messages, the messages the run added (the prompt first) are appended to it
//! afterwards, and it is saved. A file store (`DirStore`, feature `fs` of
//! `rig-memory`) keeps it between processes the same way. With `--stream`
//! each prompt is streamed and the final response carries the same messages.
//!
//! Requires `OPENAI_API_KEY`.

use anyhow::Result;
use rig::providers::openai::{GPT_4O, OpenAI};
use rig::{ModelExt, memory};

const USER: &str = "user-123";

#[tokio::main]
async fn main() -> Result<()> {
    let streamed = std::env::args().any(|arg| arg == "--stream");
    let agent = OpenAI::from_env()?
        .completion(GPT_4O)
        .instruct("You are a helpful assistant with persistent memory.")
        .build();

    let store = memory::MemoryStore::default();
    let mut conversation = memory::load(&store, USER)?;
    for (turn, prompt) in ["My name is Alice.", "What's my name?"]
        .into_iter()
        .enumerate()
    {
        let request = agent.prompt(prompt).shared_history(conversation.messages());
        let reply = if streamed {
            request.stream_text(|_| {}).await?
        } else {
            request.await?
        };
        println!("turn {}: {reply}", turn + 1);
        conversation.extend(reply.messages);
        memory::save(&store, USER, &mut conversation)?;
    }

    Ok(())
}
