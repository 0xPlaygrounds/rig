//! Asks OpenAI Realtime a spoken question over WebRTC and writes its spoken
//! answer to a file: the events on the data channel, the audio on tracks.
//!
//! Requires `OPENAI_API_KEY`. `OPENAI_REALTIME_MODEL` names another model.
//!
//! ```sh
//! cargo run -p live_voice --bin openai_realtime_webrtc [CLIP.wav [REPLY.wav]]
//! ```

use anyhow::Result;
use live_voice::call::{alone, call};
use rig::live::AudioFormat;
use rig::providers::openai::{OpenAIConfig, realtime::Realtime};

#[tokio::main]
async fn main() -> Result<()> {
    let model =
        std::env::var("OPENAI_REALTIME_MODEL").unwrap_or_else(|_| "gpt-realtime-mini".to_owned());
    let files = live_voice::files("openai_realtime_webrtc");
    let (config, http) = (
        OpenAIConfig::from_env()?,
        rig::rig_reqwest::ReqwestClient::default(),
    );
    // The call's track is G.711: 8 kHz once decoded.
    let (machine, session) =
        Realtime::for_call(live_voice::setup(&model)?, AudioFormat::pcm16(8_000));
    let exchange = async |offer| config.realtime_offer(&session, offer)?.post(&http).await;
    let machine = call(machine, "oai-events", exchange, alone, (&files.0, &files.1)).await?;
    println!(
        "held back: {} track frames outside any reply",
        machine.held()
    );
    Ok(())
}
