//! Configurable `close_wait` (10 s default vs 2 s override), final
//! `SessionSnapshot` emitted as `LiveEvent::Described` before `Ended`, and
//! `LinkError::CloseTimedOut(close_wait)` when the provider never answers.

use std::ops::ControlFlow;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use anyhow::{Result, ensure};
use rig_core::error::{LinkError, ProviderError};
use rig_core::link::socket::Sockets;
use rig_core::live::{LiveControl, LiveEvent, LiveSetup};
use rig_core::providers::openai::OpenAIConfig;
use rig_core::providers::openai::gpt_live::{GptLive, GptLiveEvent};
use rig_core::session::{Clock as SessionClock, LinkSession};
use rig_http::tungstenite::TungsteniteClient;
use rig_live_fakes::{Clock, Fake, Protocol, Script};
use serde_json::json;
use tokio::sync::Notify;

#[derive(Clone)]
struct FakeClock {
    clock: Clock,
    deadline_armed: Arc<Notify>,
}

impl SessionClock for FakeClock {
    fn now(&self) -> Duration {
        self.clock.now()
    }

    fn wait_until(&self, at: Duration) -> rig_core::wasm_compat::WasmBoxedFuture<'static, ()> {
        let clock = self.clock.clone();
        let armed = Arc::clone(&self.deadline_armed);
        Box::pin(async move {
            armed.notify_one();
            clock.reach(at).await;
        })
    }
}

fn setup() -> LiveSetup {
    LiveSetup {
        model: "gpt-live-1".into(),
        instructions: "Be brief.".into(),
        ..LiveSetup::default()
    }
}

/// With default `close_wait` (10 s), a `session.closed` arriving after 3 s
/// carrying a final session snapshot ends cleanly with `Described` before
/// `Ended`.
#[tokio::test]
async fn default_close_wait_emits_final_described_before_ended() -> Result<()> {
    let script = Script::new()
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start"}))
        .send([
            json!({"type": "session.started", "session": {"id": "live_close_1", "model": "gpt-live-1"}}),
        ])
        .expect(json!({"type": "session.close"}))
        .wait(Duration::from_secs(3))
        .send([json!({
            "type": "session.closed",
            "reason": "client_requested",
            "session": {
                "id": "live_close_1",
                "model": "gpt-live-1",
                "status": "closed",
                "final_turns": 2
            }
        })])
        .close(1000, "");

    let clock = Clock::new();
    let deadline_armed = Arc::new(Notify::new());
    let done = Arc::new(AtomicBool::new(false));
    let fake = Fake::start(Protocol::GptLive, script, &clock).await?;
    let session_clock = FakeClock {
        clock: clock.clone(),
        deadline_armed: Arc::clone(&deadline_armed),
    };
    let config = OpenAIConfig::new("sk-test").with_base_url(format!("{}/v1", fake.http_url()));
    let mut session = LinkSession::open(
        GptLive::new(setup()),
        &Sockets::new(TungsteniteClient::new()),
        config.live_socket()?,
    );

    let mut events = Vec::new();
    let mut close_sent = false;
    let done_driver = Arc::clone(&done);
    let driver = tokio::spawn(async move {
        deadline_armed.notified().await;
        for _ in 0..16 {
            if done_driver.load(Ordering::Acquire) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
            clock.advance(Duration::from_millis(500));
        }
    });

    loop {
        let turn =
            tokio::time::timeout(Duration::from_secs(5), session.turn(&session_clock)).await??;
        while let Some(ev) = session.event() {
            if matches!(ev, LiveEvent::Ready { .. }) && !close_sent {
                close_sent = true;
                let _ = session.control(session_clock.now(), LiveControl::Close)?;
            }
            events.push(ev);
        }
        if matches!(turn, ControlFlow::Break(())) {
            break;
        }
    }
    done.store(true, Ordering::Release);
    driver.await?;
    session.close(&session_clock).await?;
    fake.finish().await?;

    let described_idx = events
        .iter()
        .position(|ev| {
            matches!(
                ev,
                LiveEvent::Native(GptLiveEvent::Described {
                    command: None,
                    snapshot: Some(snap),
                })
                    if snap.id.as_deref() == Some("live_close_1")
                        && snap.status.as_deref() == Some("closed")
                        && snap.extra.get("final_turns") == Some(&json!(2))
            )
        })
        .ok_or_else(|| anyhow::anyhow!("missing final Described event; got {events:?}"))?;
    let ended_idx = events
        .iter()
        .position(|ev| matches!(ev, LiveEvent::Ended(r) if r == "client_requested"))
        .ok_or_else(|| anyhow::anyhow!("missing Ended event"))?;
    ensure!(described_idx < ended_idx, "Described must precede Ended");

    Ok(())
}

/// With `close_wait: 2 s`, a server that delays 3 s (or never answers) fails
/// at 2 s with `LinkError::CloseTimedOut(Duration::from_secs(2))`.
#[tokio::test]
async fn custom_close_wait_times_out_at_configured_duration() -> Result<()> {
    for server_delay in [Duration::from_secs(3), Duration::from_secs(30)] {
        let script = Script::new()
            .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
            .expect(json!({"type": "session.start"}))
            .send([
                json!({"type": "session.started", "session": {"id": "live_close_2", "model": "gpt-live-1"}}),
            ])
            .expect(json!({"type": "session.close"}))
            .wait(server_delay);

        let clock = Clock::new();
        let deadline_armed = Arc::new(Notify::new());
        let fake = Fake::start(Protocol::GptLive, script, &clock).await?;
        let session_clock = FakeClock {
            clock: clock.clone(),
            deadline_armed: Arc::clone(&deadline_armed),
        };
        let config = OpenAIConfig::new("sk-test").with_base_url(format!("{}/v1", fake.http_url()));
        let mut session = LinkSession::open(
            GptLive::new(setup()).with_close_wait(Duration::from_secs(2)),
            &Sockets::new(TungsteniteClient::new()),
            config.live_socket()?,
        );

        let mut close_sent = false;
        let driver = tokio::spawn(async move {
            deadline_armed.notified().await;
            clock.advance(Duration::from_secs(2));
        });

        let mut timed_out = false;
        loop {
            match tokio::time::timeout(Duration::from_secs(5), session.turn(&session_clock)).await?
            {
                Ok(turn) => {
                    while let Some(ev) = session.event() {
                        if matches!(ev, LiveEvent::Ready { .. }) && !close_sent {
                            close_sent = true;
                            let _ = session.control(session_clock.now(), LiveControl::Close)?;
                        }
                    }
                    if matches!(turn, ControlFlow::Break(())) {
                        break;
                    }
                }
                Err(ProviderError::Link(LinkError::CloseTimedOut(wait))) => {
                    ensure!(wait == Duration::from_secs(2));
                    timed_out = true;
                    break;
                }
                Err(other) => anyhow::bail!("unexpected error: {other}"),
            }
        }
        driver.await?;
        drop(session);
        drop(fake);
        ensure!(timed_out, "expected CloseTimedOut(2s)");
    }

    Ok(())
}
