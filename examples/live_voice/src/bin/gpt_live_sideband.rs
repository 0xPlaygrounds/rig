//! Attaches a GPT Live sideband socket (`GptLive::sideband`) to an existing
//! session, inspects its configuration with `Describe`, toggles `Mute`, sends
//! commentary, and detaches cleanly without closing the primary session on drop.
//!
//! Requires `OPENAI_API_KEY` and `OPENAI_LIVE_SESSION_ID`.
//!
//! ```sh
//! OPENAI_LIVE_SESSION_ID=live_123 cargo run -p live_voice --bin gpt_live_sideband
//! ```

use std::ops::ControlFlow;
use std::time::Instant;

use anyhow::{Result, anyhow};
use rig::link::socket::Sockets;
use rig::live::{ContextChannel, LiveControl, LiveEvent, LiveOptions};
use rig::providers::openai::OpenAIConfig;
use rig::providers::openai::gpt_live::GptLive;
use rig::rig_tungstenite::TungsteniteClient;
use rig::session::{Clock, LinkSession};

#[tokio::main]
async fn main() -> Result<()> {
    let session_id = std::env::var("OPENAI_LIVE_SESSION_ID")
        .map_err(|_| anyhow!("set OPENAI_LIVE_SESSION_ID to the active GPT Live session id"))?;
    let config = OpenAIConfig::from_env()?;
    let dial = config.live_sideband(&session_id)?;
    let sockets = Sockets::new(TungsteniteClient::new());
    let mut sideband =
        LinkSession::open(GptLive::sideband(LiveOptions::gpt_live()), &sockets, dial);
    let clock = Instant::now();

    let mut ready = false;
    while !ready {
        if sideband.turn(&clock).await?.is_break() {
            return Ok(());
        }
        while let Some(ev) = sideband.event() {
            if matches!(ev, LiveEvent::Ready { .. }) {
                ready = true;
            }
        }
    }

    let _ = sideband.control(clock.now(), LiveControl::Describe)?;
    let _ = sideband.control(
        clock.now(),
        LiveControl::Context {
            channel: ContextChannel::Commentary,
            text: "Confirm the caller's mailing address.".into(),
            about: None,
        },
    )?;

    while matches!(sideband.turn(&clock).await?, ControlFlow::Continue(())) {
        while let Some(ev) = sideband.event() {
            match ev {
                LiveEvent::Described(snapshot) => {
                    println!("attached session snapshot: id={:?}", snapshot.id);
                    return Ok(());
                }
                LiveEvent::Error(err) => return Err(anyhow!(err)),
                _ => {}
            }
        }
    }
    Ok(())
}
