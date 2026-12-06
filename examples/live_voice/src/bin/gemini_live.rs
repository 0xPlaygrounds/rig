//! Asks Gemini Live a spoken question over a WebSocket and writes its
//! spoken answer to a file.
//!
//! Requires `GEMINI_API_KEY`. `GEMINI_LIVE_MODEL` names another model.
//!
//! ```sh
//! cargo run -p live_voice --bin gemini_live [CLIP.wav [REPLY.wav]]
//! ```

use anyhow::Result;
use rig::providers::gemini::{GeminiConfig, live::GeminiLive};

#[tokio::main]
async fn main() -> Result<()> {
    let model = std::env::var("GEMINI_LIVE_MODEL");
    let model = model.unwrap_or_else(|_| "gemini-2.5-flash-native-audio-latest".to_owned());
    let (clip, out) = live_voice::files("gemini_live");
    let dial = GeminiConfig::from_env()?.live_socket()?;
    live_voice::converse(
        GeminiLive::new(live_voice::setup(&model)?),
        dial,
        &clip,
        &out,
    )
    .await
}
