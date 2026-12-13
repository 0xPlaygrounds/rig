//! Attaches a GPT Live sideband socket (`GptLive::sideband`) to an existing
//! session, inspects its configuration with `Describe`, toggles `Mute`, sends
//! commentary, waits for correlated receipts, and detaches cleanly without
//! closing the primary session on drop.
//!
//! Requires `OPENAI_API_KEY` and `OPENAI_LIVE_SESSION_ID`.
//!
//! ```sh
//! OPENAI_LIVE_SESSION_ID=live_123 cargo run -p live_voice --bin gpt_live_sideband
//! ```

use std::ops::ControlFlow;
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow, bail};
use rig::link::socket::Sockets;
use rig::live::LiveEvent;
use rig::providers::openai::OpenAIConfig;
use rig::providers::openai::gpt_live::{ContextChannel, GptLive, GptLiveControl, GptLiveEvent};
use rig::rig_tungstenite::TungsteniteClient;
use rig::session::{Clock, LinkSession};

#[tokio::main]
async fn main() -> Result<()> {
    let session_id = std::env::var("OPENAI_LIVE_SESSION_ID")
        .map_err(|_| anyhow!("set OPENAI_LIVE_SESSION_ID to the active GPT Live session id"))?;
    let config = OpenAIConfig::from_env()?;
    let dial = config.live_sideband(&session_id)?;
    let sockets = Sockets::new(TungsteniteClient::new());
    let mut sideband = LinkSession::open(
        GptLive::sideband(GptLive::default_options()),
        &sockets,
        dial,
    );
    let clock = Instant::now();
    let deadline = Duration::from_secs(30);

    let mut ready = false;
    while !ready {
        if clock.now() >= deadline {
            bail!("timed out waiting for sideband Ready");
        }
        if sideband.turn(&clock).await?.is_break() {
            bail!("sideband closed before Ready");
        }
        while let Some(ev) = sideband.event() {
            match ev {
                LiveEvent::Ready { .. } => ready = true,
                LiveEvent::Error(err) => return Err(anyhow!(err)),
                _ => {}
            }
        }
    }

    let ControlFlow::Continue(describe_cmd) =
        sideband.native(clock.now(), GptLiveControl::Describe)?
    else {
        bail!("sideband closed before Describe");
    };
    let ControlFlow::Continue(mute_cmd) =
        sideband.native(clock.now(), GptLiveControl::Mute(true))?
    else {
        bail!("sideband closed before Mute(true)");
    };
    let ControlFlow::Continue(unmute_cmd) =
        sideband.native(clock.now(), GptLiveControl::Mute(false))?
    else {
        bail!("sideband closed before Mute(false)");
    };
    let ControlFlow::Continue(commentary_cmd) = sideband.native(
        clock.now(),
        GptLiveControl::Context {
            channel: ContextChannel::Commentary,
            text: "Confirm the caller's mailing address.".into(),
            about: None,
        },
    )?
    else {
        bail!("sideband closed before Commentary");
    };

    let (mut describe_ack, mut described, mut mute_ack, mut unmute_ack, mut commentary_ack) =
        (false, false, false, false, false);
    while !(describe_ack && described && mute_ack && unmute_ack && commentary_ack) {
        if clock.now() >= deadline {
            bail!("timed out awaiting sideband receipts");
        }
        if sideband.turn(&clock).await?.is_break() {
            bail!("sideband closed before all commands were acknowledged");
        }
        while let Some(ev) = sideband.event() {
            match ev {
                LiveEvent::Accepted { command, .. } => {
                    if command == describe_cmd {
                        describe_ack = true;
                    } else if command == mute_cmd {
                        mute_ack = true;
                    } else if command == unmute_cmd {
                        unmute_ack = true;
                    } else if command == commentary_cmd {
                        commentary_ack = true;
                    }
                }
                // Only the report that answers this Describe counts.
                LiveEvent::Native(GptLiveEvent::Described { command, snapshot })
                    if command == Some(describe_cmd) =>
                {
                    let Some(snapshot) = snapshot else {
                        bail!("the session answered Describe with no session object");
                    };
                    described = true;
                    println!(
                        "attached session snapshot: has_id={} model={:?}",
                        snapshot.id.is_some(),
                        snapshot.model
                    );
                }
                LiveEvent::Refused { command, error } => {
                    bail!("sideband command {command:?} refused: {error}");
                }
                LiveEvent::Error(err) => return Err(anyhow!(err)),
                _ => {}
            }
        }
    }

    println!("sideband verified Describe, Mute/Unmute, and Commentary; detaching cleanly");
    Ok(())
}
