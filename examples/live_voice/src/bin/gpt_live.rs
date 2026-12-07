//! Asks GPT Live a spoken question over a WebSocket and writes its spoken
//! answer to a file. The model delegates the weather question to this
//! program, which answers it.
//!
//! Requires `OPENAI_API_KEY`. `OPENAI_LIVE_MODEL` names another model.
//!
//! ```sh
//! cargo run -p live_voice --bin gpt_live [CLIP.wav [REPLY.wav]]
//! ```

use anyhow::Result;
use rig::providers::openai::{OpenAIConfig, gpt_live::GptLive};

#[tokio::main]
async fn main() -> Result<()> {
    let model = std::env::var("OPENAI_LIVE_MODEL").unwrap_or_else(|_| "gpt-live-1".to_owned());
    let (clip, out) = live_voice::files("gpt_live");
    let dial = OpenAIConfig::from_env()?.live_socket()?;
    let mut setup = live_voice::setup(&model)?;
    // This provider is given no tool list: it is told to delegate.
    setup.instructions = "Answer in one short sentence. For a question about the weather, \
        delegate to the client, and say what it answers."
        .to_owned();
    live_voice::converse(GptLive::new(setup), dial, &clip, &out).await
}
