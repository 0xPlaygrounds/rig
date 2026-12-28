//! Asks OpenAI Realtime a spoken question over a WebSocket and writes its
//! spoken answer to a file.
//!
//! Requires `OPENAI_API_KEY`. `OPENAI_REALTIME_MODEL` names another model.
//!
//! ```sh
//! cargo run -p live_voice --bin openai_realtime [CLIP.wav [REPLY.wav]]
//! ```

use anyhow::Result;
use rig::providers::openai::{OpenAIConfig, realtime::Realtime};

#[tokio::main]
async fn main() -> Result<()> {
    let model =
        std::env::var("OPENAI_REALTIME_MODEL").unwrap_or_else(|_| "gpt-realtime-mini".to_owned());
    let (clip, out) = live_voice::files("openai_realtime");
    let dial = OpenAIConfig::from_env()?.realtime_socket(&model)?;
    live_voice::converse(Realtime::new(live_voice::setup(&model)?), dial, &clip, &out).await
}
