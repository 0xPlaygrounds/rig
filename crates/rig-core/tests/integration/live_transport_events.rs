//! Integration tests for GPT Live telephony/transport events (`transport.*`),
//! `info` notifications, and ignoring reflected `session.input_audio.append`
//! frames so caller audio is never mistaken for assistant output audio.

use std::ops::ControlFlow;
use std::time::Duration;

use anyhow::{Result, ensure};
use rig_core::link::socket::Sockets;
use rig_core::live::{LiveControl, LiveEvent, LiveSetup};
use rig_core::providers::openai::OpenAIConfig;
use rig_core::providers::openai::gpt_live::{GptLive, GptLiveEvent, TransportEvent};
use rig_core::session::{Clock as SessionClock, LinkSession};
use rig_http::tungstenite::TungsteniteClient;
use rig_live_fakes::{Clock, Fake, Protocol, Script};
use serde_json::json;

#[derive(Clone)]
struct FakeClock(Clock);

impl SessionClock for FakeClock {
    fn now(&self) -> Duration {
        self.0.now()
    }

    fn wait_until(&self, at: Duration) -> rig_core::wasm_compat::WasmBoxedFuture<'static, ()> {
        let clock = self.0.clone();
        Box::pin(async move {
            clock.reach(at).await;
        })
    }
}

#[tokio::test]
async fn transport_and_info_events_decode_and_reflected_input_audio_is_not_output() -> Result<()> {
    let script = Script::new()
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start"}))
        .send([
            json!({
                "type": "session.started",
                "session": {"id": "live_tr", "model": "gpt-live-1.1"}
            }),
            json!({"type": "transport.ringing", "call_id": "call_1"}),
            json!({"type": "transport.answered", "call_id": "call_1"}),
            json!({"type": "transport.dtmf.received", "digit": "5", "duration_ms": 120}),
            json!({"type": "transport.dtmf.send", "digit": "#", "duration_ms": 80}),
            json!({
                "type": "transport.failed",
                "code": "sip_503",
                "message": "remote trunk unavailable"
            }),
            json!({
                "type": "info",
                "code": "session_notice",
                "message": "call recording disabled"
            }),
            // Reflected input audio MUST be ignored as output audio.
            json!({
                "type": "session.input_audio.append",
                "audio": "//8AAP//AAD//w==",
                "start_ms": 0,
                "end_ms": 100
            }),
        ])
        .expect(json!({"type": "session.close"}))
        .send([json!({"type": "session.closed", "reason": "done"})])
        .close(1000, "");

    let clock = FakeClock(Clock::new());
    let fake = Fake::start(Protocol::GptLive, script, &clock.0).await?;
    let cfg = OpenAIConfig::new("sk-test").with_base_url(format!("{}/v1", fake.http_url()));
    let sockets = Sockets::new(TungsteniteClient::new());
    let setup = LiveSetup {
        model: "gpt-live-1.1".into(),
        instructions: "Be concise.".into(),
        ..LiveSetup::default()
    };
    let mut session = LinkSession::open(GptLive::new(setup), &sockets, cfg.live_socket()?);

    let mut events = Vec::new();
    let mut saw_info = false;
    while !saw_info {
        let turn = session.turn(&clock).await?;
        ensure!(matches!(turn, ControlFlow::Continue(())));
        while let Some(ev) = session.event() {
            if matches!(ev, LiveEvent::Native(GptLiveEvent::Info { .. })) {
                saw_info = true;
            }
            events.push(ev);
        }
    }

    // Drain any further buffered reflected audio frame before closing.
    let _ = session.control(clock.now(), LiveControl::Close)?;
    while matches!(session.turn(&clock).await?, ControlFlow::Continue(())) {
        while let Some(ev) = session.event() {
            events.push(ev);
        }
    }
    while let Some(ev) = session.event() {
        events.push(ev);
    }

    ensure!(events.contains(&LiveEvent::Native(GptLiveEvent::Transport(
        TransportEvent::Ringing {
            call_id: Some("call_1".to_owned()),
        }
    ))));
    ensure!(events.contains(&LiveEvent::Native(GptLiveEvent::Transport(
        TransportEvent::Answered {
            call_id: Some("call_1".to_owned()),
        }
    ))));
    ensure!(events.contains(&LiveEvent::Native(GptLiveEvent::Transport(
        TransportEvent::DtmfReceived {
            digit: "5".to_owned(),
            duration_ms: Some(120),
        }
    ))));
    ensure!(events.contains(&LiveEvent::Native(GptLiveEvent::Transport(
        TransportEvent::DtmfSend {
            digit: "#".to_owned(),
            duration_ms: Some(80),
        }
    ))));
    ensure!(events.contains(&LiveEvent::Native(GptLiveEvent::Transport(
        TransportEvent::Failed {
            code: Some("sip_503".to_owned()),
            message: "remote trunk unavailable".to_owned(),
        }
    ))));
    ensure!(events.contains(&LiveEvent::Native(GptLiveEvent::Info {
        code: Some("session_notice".to_owned()),
        message: "call recording disabled".to_owned(),
    })));
    ensure!(
        !events
            .iter()
            .any(|ev| matches!(ev, LiveEvent::Audio(_) | LiveEvent::ReplyStarted { .. })),
        "reflected input audio must never be emitted as output audio or start a reply: {events:?}"
    );

    let _ = fake.finish().await?;
    Ok(())
}
