//! Asks GPT Live a spoken question over WebRTC and writes its spoken answer
//! to a file: the events on the data channel, the audio on tracks. The
//! model delegates the weather question to this program, which answers it.
//!
//! Requires `OPENAI_API_KEY`. `OPENAI_LIVE_MODEL` names another model.
//!
//! ```sh
//! cargo run -p live_voice --bin gpt_live_webrtc [CLIP.wav [REPLY.wav]]
//! ```

use anyhow::Result;
use live_voice::call::{alone, call};
use rig::live::AudioFormat;
use rig::providers::openai::{OpenAIConfig, gpt_live::GptLive};

#[tokio::main]
async fn main() -> Result<()> {
    let model = std::env::var("OPENAI_LIVE_MODEL").unwrap_or_else(|_| "gpt-live-1".to_owned());
    let files = live_voice::files("gpt_live_webrtc");
    let (config, http) = (
        OpenAIConfig::from_env()?,
        rig::rig_reqwest::ReqwestClient::default(),
    );
    let mut setup = live_voice::setup(&model)?;
    // This provider is given no tool list: it is told to delegate.
    setup.instructions = "Answer in one short sentence. For a question about the weather, \
        delegate to the client, and say what it answers."
        .to_owned();
    // The session's track is G.711: 8 kHz once decoded.
    let (machine, session) = GptLive::for_call(setup, AudioFormat::pcm16(8_000));
    let exchange = async |offer| config.live_offer(&session, offer)?.post(&http).await;
    let machine = call(machine, "oai-events", exchange, alone, (&files.0, &files.1)).await?;
    println!(
        "held back: {} track frames outside any reply",
        machine.held()
    );
    Ok(())
}
