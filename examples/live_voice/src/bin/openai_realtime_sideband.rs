//! Holds an OpenAI Realtime call over WebRTC and steers it from a second
//! connection, as an application server would: a WebSocket attached to the
//! call gives it its instructions and its tool, sees the tool call and
//! answers it. The call's own data channel sets nothing up and answers no
//! tool call: it reads the call's events, and ends the call once the
//! attached socket has ended.
//!
//! Requires `OPENAI_API_KEY`. `OPENAI_REALTIME_MODEL` names another model.
//!
//! ```sh
//! cargo run -p live_voice --bin openai_realtime_sideband [CLIP.wav [REPLY.wav]]
//! ```

use anyhow::{Result, anyhow};
use live_voice::call::call;
use rig::link::socket::Sockets;
use rig::live::{AudioFormat, LiveSetup};
use rig::providers::openai::{OpenAIConfig, realtime::Realtime};
use rig::session::LinkSession;
use rig::tungstenite::TungsteniteClient;

#[tokio::main]
async fn main() -> Result<()> {
    let model =
        std::env::var("OPENAI_REALTIME_MODEL").unwrap_or_else(|_| "gpt-realtime-mini".to_owned());
    let files = live_voice::files("openai_realtime_sideband");
    let (config, http) = (
        OpenAIConfig::from_env()?,
        rig::rig_reqwest::ReqwestClient::default(),
    );
    // The call's offer names the model and gives no instructions or tools: the server's socket does.
    let bare = LiveSetup {
        model: model.clone(),
        ..LiveSetup::default()
    };
    let (machine, session) = Realtime::for_call(bare, AudioFormat::PCM_8K)?;
    let exchange = async |offer| config.realtime_offer(&session, offer)?.post(&http).await;
    let attach = |call: Option<&str>| {
        let call = call.ok_or_else(|| anyhow!("the answer named no call"))?;
        let dial = config.realtime_sideband(call)?;
        let sideband = Realtime::sideband(live_voice::setup(&model)?);
        let sockets = Sockets::new(TungsteniteClient::new());
        Ok(Some(LinkSession::open_validated(sideband, &sockets, dial)?))
    };
    call(
        machine,
        "oai-events",
        exchange,
        attach,
        (&files.0, &files.1),
    )
    .await?;
    Ok(())
}
