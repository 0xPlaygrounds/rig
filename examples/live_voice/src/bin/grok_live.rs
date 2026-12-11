//! Asks xAI Grok Voice a spoken question over `/v1/realtime` and writes its
//! spoken answer to a file.
//!
//! Requires `XAI_API_KEY`. `XAI_VOICE_MODEL` names another model and
//! `XAI_VOICE_NAME` selects a built-in voice (default `Ara`).
//!
//! ```sh
//! cargo run -p live_voice --bin grok_live [CLIP.wav [REPLY.wav]]
//! ```

use anyhow::Result;
use rig::live::VoiceId;
use rig::providers::openai::OpenAIConfig;
use rig::providers::xai;

#[tokio::main]
async fn main() -> Result<()> {
    let model =
        std::env::var("XAI_VOICE_MODEL").unwrap_or_else(|_| xai::GROK_VOICE_LATEST.to_owned());
    let voice = std::env::var("XAI_VOICE_NAME").unwrap_or_else(|_| "Ara".to_owned());
    let (clip, out) = live_voice::files("grok_live");
    let config = OpenAIConfig::from_env_with(&xai::DIALECT)?;
    let dial = xai::live::socket(&config, &model)?;
    let mut setup = live_voice::setup(&model)?;
    setup.voice = Some(VoiceId::Named(voice));
    live_voice::converse(xai::live::new(setup), dial, &clip, &out).await
}
