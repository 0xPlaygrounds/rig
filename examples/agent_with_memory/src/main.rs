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
use rig::agent::PromptResponse;
use rig::prelude::*;
use rig::providers::openai::{self, OpenAI};

#[tokio::main]
async fn main() -> Result<()> {
    let streamed = std::env::args().any(|arg| arg == "--stream");
    let agent = AgentBuilder::new(OpenAI::from_env()?.completion(openai::GPT_4O))
        .preamble("You are a helpful assistant with persistent memory.")
        .memory(rig::memory::MemoryStore::default())
        .conversation("user-123")
        .build();
    for (turn, prompt) in ["My name is Alice.", "What's my name?"]
        .into_iter()
        .enumerate()
    {
        let request = agent.prompt(prompt);
        let reply = if streamed {
            PromptResponse::from_stream(request.stream()).await?
        } else {
            request.await?
        };
        println!("turn {}: {}", turn + 1, reply.output());
    }

    Ok(())
}
