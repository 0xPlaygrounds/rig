//! Smoke proof for `rig-live-fakes` wired as a native dev-dependency of `rig-core`:
//! drives a real `GptLive` session over `rig_http::tungstenite` against `Protocol::GptLive`
//! on one shared virtual clock and checks that credentials never appear in events.

use std::ops::ControlFlow;
use std::time::Duration;

use anyhow::{Result, ensure};
use rig_core::link::socket::Sockets;
use rig_core::live::{LiveControl, LiveEvent, LiveSetup};
use rig_core::providers::openai::OpenAIConfig;
use rig_core::providers::openai::gpt_live::GptLive;
use rig_core::session::{Clock as SessionClock, LinkSession};
use rig_http::tungstenite::TungsteniteClient;
use rig_live_fakes::{Clock, Fake, Protocol, Script};
use serde_json::json;

/// Adapts `rig_live_fakes::Clock` to `rig_core::session::Clock` so the fake
/// peer and the `LinkSession` advance on one deterministic virtual timeline.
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
async fn gpt_live_round_trips_against_fake_on_shared_clock_without_leaking_key() -> Result<()> {
    let canary_key = "sk-canary-secret-never-log-0192837465";
    let script = Script::new()
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start", "session": {"model": "gpt-live-1"}}))
        .send([
            json!({"type": "session.started", "session": {"id": "live_smoke_1", "model": "gpt-live-1"}}),
            json!({"type": "session.output_transcript.delta", "delta": "Hello from the fake."}),
        ])
        .expect(json!({"type": "session.close"}))
        .send([json!({"type": "session.closed", "reason": "done"})])
        .close(1000, "");

    let clock = Clock::new();
    let fake = Fake::start(Protocol::GptLive, script, &clock).await?;
    let session_clock = FakeClock(clock);

    let config = OpenAIConfig::new(canary_key).with_base_url(format!("{}/v1", fake.http_url()));
    let setup = LiveSetup {
        model: "gpt-live-1".into(),
        instructions: "Be brief.".into(),
        ..LiveSetup::default()
    };
    let mut session = LinkSession::open(
        GptLive::new(setup),
        &Sockets::new(TungsteniteClient::new()),
        config.live_socket()?,
    );

    let mut events = Vec::new();
    let mut sent_close = false;
    loop {
        let turn =
            tokio::time::timeout(Duration::from_secs(5), session.turn(&session_clock)).await??;
        while let Some(event) = session.event() {
            let debug = format!("{event:?}");
            ensure!(
                !debug.contains(canary_key),
                "credential canary leaked into LiveEvent: {debug}"
            );
            if matches!(event, LiveEvent::Said { .. }) && !sent_close {
                sent_close = true;
                let flow = session.control(session_clock.now(), LiveControl::Close)?;
                ensure!(
                    matches!(flow, ControlFlow::Continue(_)),
                    "close command should keep session open until peer confirms: {flow:?}"
                );
            }
            events.push(event);
        }
        if matches!(turn, ControlFlow::Break(())) {
            break;
        }
    }

    session.close(&session_clock).await?;
    fake.finish().await?;

    ensure!(
        events.iter().any(|event| matches!(
            event,
            LiveEvent::Ready {
                session: Some(id),
                model,
                ..
            } if id == "live_smoke_1" && model == "gpt-live-1"
        )),
        "expected Ready event from fake: {events:?}"
    );
    ensure!(
        events.iter().any(|event| matches!(
            event,
            LiveEvent::Said { text, .. } if text == "Hello from the fake."
        )),
        "expected Said event from fake: {events:?}"
    );
    ensure!(
        events
            .iter()
            .any(|event| matches!(event, LiveEvent::Ended(reason) if reason == "done")),
        "expected Ended event from fake: {events:?}"
    );
    Ok(())
}
