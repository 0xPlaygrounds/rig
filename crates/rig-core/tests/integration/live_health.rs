//! Integration tests for transport health telemetry: periodic `LinkHealth`
//! snapshots (`heartbeat: Some(5 s)`, `Some(1 s)`, and `None`), single-in-flight
//! WebSocket ping/pong RTT and outstanding-ping tracking, output-gap tracking,
//! extended `LinkStats`, and content-free `live_transport` tracing events.

use std::fmt;
use std::ops::ControlFlow;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;

use anyhow::{Result, ensure};
use bytes::Bytes;
use futures::{Sink, Stream};
use rig_core::driver::{Exchange, Opening, Transport};
use rig_core::error::ProviderError;
use rig_core::link::socket::opened as socket_opened;
use rig_core::live::{LiveEvent, LiveSetup, LiveSocket};
use rig_core::providers::openai::gpt_live::GptLive;
use rig_core::session::{Clock as SessionClock, LinkHealth, LinkSession};
use rig_core::ws_client::{Frame, WebSocket};
use rig_live_fakes::Clock;
use serde_json::json;
use tokio::sync::mpsc;
use tracing::field::{Field, Visit};
use tracing_subscriber::layer::{Context as LayerContext, SubscriberExt};
use tracing_subscriber::{Layer, Registry};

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

struct MockSink {
    tx: mpsc::UnboundedSender<Frame>,
}

impl Sink<Frame> for MockSink {
    type Error = rig_core::http_client::Error;

    fn poll_ready(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn start_send(self: Pin<&mut Self>, item: Frame) -> Result<(), Self::Error> {
        self.tx
            .send(item)
            .map_err(|_| rig_core::http_client::Error::permanent("closed"))
    }

    fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn poll_close(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }
}

struct MockStream {
    rx: mpsc::UnboundedReceiver<Result<Frame, rig_core::http_client::Error>>,
}

impl Stream for MockStream {
    type Item = Result<Frame, rig_core::http_client::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.rx.poll_recv(cx)
    }
}

#[derive(Clone)]
struct ScriptedSocketTransport {
    socket: Arc<Mutex<Option<WebSocket>>>,
}

impl Transport<LiveSocket> for ScriptedSocketTransport {
    fn send(
        &self,
        _dial: rig_core::http_client::Request<rig_core::http_client::NoBody>,
        _exchange: Exchange,
    ) -> Opening<String, String, rig_core::live::LiveLane> {
        let ws = self.socket.lock().ok().and_then(|mut guard| guard.take());
        match ws {
            Some(ws) => Opening::ready(socket_opened(ws)),
            None => Opening::failed(ProviderError::Response("socket already taken".into())),
        }
    }
}

fn make_socket_pair() -> (
    ScriptedSocketTransport,
    mpsc::UnboundedReceiver<Frame>,
    mpsc::UnboundedSender<Result<Frame, rig_core::http_client::Error>>,
) {
    let (up_tx, up_rx) = mpsc::unbounded_channel();
    let (down_tx, down_rx) = mpsc::unbounded_channel();
    let ws = WebSocket {
        sink: Box::pin(MockSink { tx: up_tx }),
        stream: Box::pin(MockStream { rx: down_rx }),
        status: http::StatusCode::SWITCHING_PROTOCOLS,
        headers: http::HeaderMap::new(),
    };
    (
        ScriptedSocketTransport {
            socket: Arc::new(Mutex::new(Some(ws))),
        },
        up_rx,
        down_tx,
    )
}

#[derive(Default)]
struct TraceCapture {
    events: Arc<Mutex<Vec<String>>>,
}

struct FieldCollector(Vec<String>);

impl Visit for FieldCollector {
    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        self.0.push(format!("{}={:?}", field.name(), value));
    }
}

impl<S: tracing::Subscriber> Layer<S> for TraceCapture {
    fn on_event(&self, event: &tracing::Event<'_>, _ctx: LayerContext<'_, S>) {
        if event.metadata().target() == "live_transport" {
            let mut collector = FieldCollector(Vec::new());
            event.record(&mut collector);
            if let Ok(mut guard) = self.events.lock() {
                guard.push(collector.0.join(" "));
            }
        }
    }
}

fn dummy_dial() -> Result<rig_core::http_client::Request<rig_core::http_client::NoBody>> {
    Ok(rig_core::http_client::Request::builder()
        .method(http::Method::GET)
        .uri("wss://api.openai.example/v1/live/sessions")
        .body(rig_core::http_client::NoBody)?)
}

fn setup() -> LiveSetup {
    LiveSetup {
        model: "gpt-live-1.1".into(),
        instructions: "Secret caller text that must never appear in live_transport logs.".into(),
        ..LiveSetup::default()
    }
}

#[tokio::test]
async fn heartbeat_measures_ping_rtt_outstanding_ping_output_gap_and_emits_content_free_tracing()
-> Result<()> {
    let captured = Arc::new(Mutex::new(Vec::new()));
    let subscriber = Registry::default().with(TraceCapture {
        events: Arc::clone(&captured),
    });
    let _guard = tracing::subscriber::set_default(subscriber);

    for interval in [Duration::from_secs(5), Duration::from_secs(1)] {
        let clock = FakeClock(Clock::new());
        let (transport, mut up_rx, down_tx) = make_socket_pair();
        let mut session = LinkSession::open(GptLive::new(setup()), &transport, dummy_dial()?)
            .with_heartbeat(Some(interval));

        // Send session.started immediately so the session opens cleanly.
        down_tx
            .send(Ok(Frame::Text(
                json!({
                    "type": "session.started",
                    "session": {"id": "live_h", "model": "gpt-live-1.1"}
                })
                .to_string(),
            )))
            .map_err(|_| anyhow::anyhow!("send failed"))?;

        let mut ready = false;
        while !ready {
            let _ = session.turn(&clock).await?;
            while let Some(ev) = session.event() {
                if matches!(ev, LiveEvent::Ready { .. }) {
                    ready = true;
                }
            }
        }

        // Trigger the idle/heartbeat poll at t=0 so Ping #1 goes out immediately.
        {
            let mut pending = std::pin::pin!(session.turn(&clock));
            let _ = futures::poll!(pending.as_mut());
        }

        // Drain outbound frames until we observe Ping #1.
        let mut pings: Vec<Bytes> = Vec::new();
        while let Ok(frame) = up_rx.try_recv() {
            if let Frame::Ping(payload) = frame {
                pings.push(payload);
            }
        }
        ensure!(
            pings.len() == 1,
            "expected exactly 1 ping in flight at t=0, got {}",
            pings.len()
        );
        let ping1 = pings
            .first()
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("missing ping1"))?;

        // Unsolicited empty Pong and mismatched Pong must NOT settle Ping #1.
        clock.0.advance(Duration::from_millis(10));
        down_tx
            .send(Ok(Frame::Pong(Bytes::new())))
            .map_err(|_| anyhow::anyhow!("send empty pong failed"))?;
        down_tx
            .send(Ok(Frame::Pong(Bytes::from_static(b"wrong---"))))
            .map_err(|_| anyhow::anyhow!("send wrong pong failed"))?;
        {
            let mut pending = std::pin::pin!(session.turn(&clock));
            let _ = futures::poll!(pending.as_mut());
        }
        ensure!(
            session.stats().ping_rtt.is_none(),
            "empty/mismatched Pong must not settle Ping #1"
        );

        // Fake answers Ping #1 after 40 ms total (30 ms more); poll the session so it reads the Pong at t=40 ms.
        clock.0.advance(Duration::from_millis(30));
        down_tx
            .send(Ok(Frame::Pong(ping1)))
            .map_err(|_| anyhow::anyhow!("send pong failed"))?;
        {
            let mut pending = std::pin::pin!(session.turn(&clock));
            let _ = futures::poll!(pending.as_mut());
        }

        // Fake stalls output for 700 ms once, then sends a transcript frame.
        clock.0.advance(Duration::from_millis(700));
        down_tx
            .send(Ok(Frame::Text(
                json!({
                    "type": "session.output_transcript.delta",
                    "delta": "PRIVATE_FRAME_TEXT_SHOULD_NOT_LOG"
                })
                .to_string(),
            )))
            .map_err(|_| anyhow::anyhow!("send transcript failed"))?;
        let _ = session.turn(&clock).await?;

        // Keep ONE pending turn alive on an idle link, advance the clock with ZERO
        // inbound frames, and verify the heartbeat timer itself wakes the turn!
        let remaining = interval.saturating_sub(clock.now());
        let clock_adv = clock.0.clone();
        let wake_task = tokio::spawn(async move {
            tokio::task::yield_now().await;
            clock_adv.advance(remaining);
        });
        let turn = session.turn(&clock).await?;
        wake_task.await?;
        ensure!(matches!(turn, ControlFlow::Continue(())));
        let h1: LinkHealth = session
            .health()
            .ok_or_else(|| anyhow::anyhow!("expected first LinkHealth at {interval:?}"))?;
        ensure!(
            h1.ping_rtt == Some(Duration::from_millis(40)),
            "expected 40 ms RTT on first heartbeat, got {:?}",
            h1.ping_rtt
        );
        ensure!(h1.ping_outstanding.is_none());
        ensure!(
            h1.output_gap
                .is_some_and(|gap| gap >= Duration::from_millis(700)),
            "expected output_gap >= 700 ms, got {:?}",
            h1.output_gap
        );

        while let Ok(frame) = up_rx.try_recv() {
            if let Frame::Ping(payload) = frame {
                pings.push(payload);
            }
        }
        ensure!(
            pings.len() == 2,
            "expected Ping #2 after first heartbeat, got {} total pings",
            pings.len()
        );

        // Do NOT answer Ping #2! Advance to second heartbeat (`2 * interval`):
        // must report ping_outstanding == interval AND MUST NOT send a 3rd ping!
        clock.0.advance(interval);
        let turn = session.turn(&clock).await?;
        ensure!(matches!(turn, ControlFlow::Continue(())));
        let h2: LinkHealth = session
            .health()
            .ok_or_else(|| anyhow::anyhow!("expected second LinkHealth at 2 * {interval:?}"))?;
        ensure!(
            h2.ping_outstanding == Some(interval),
            "expected ping_outstanding == {interval:?}, got {:?}",
            h2.ping_outstanding
        );
        while let Ok(frame) = up_rx.try_recv() {
            if let Frame::Ping(payload) = frame {
                pings.push(payload);
            }
        }
        ensure!(
            pings.len() == 2,
            "at most one ping may be in flight; expected 2 total pings, got {}",
            pings.len()
        );

        let stats = session.stats();
        ensure!(stats.ping_rtt == Some(Duration::from_millis(40)));
        ensure!(stats.ping_outstanding == Some(interval));
        ensure!(
            stats
                .max_output_gap
                .is_some_and(|gap| gap >= Duration::from_millis(700))
        );
    }

    // Verify tracing events carry the required content-free fields and zero frame text.
    let logs = captured.lock().map(|g| g.join("\n")).unwrap_or_default();
    ensure!(
        logs.contains("live_transport=true"),
        "missing live_transport: {logs}"
    );
    ensure!(
        logs.contains("ping_outstanding_ms="),
        "missing ping_outstanding_ms: {logs}"
    );
    ensure!(logs.contains("backlog_ms="), "missing backlog_ms: {logs}");
    ensure!(
        !logs.contains("PRIVATE_FRAME_TEXT_SHOULD_NOT_LOG") && !logs.contains("Secret caller text"),
        "live_transport tracing leaked frame or prompt text: {logs}"
    );

    Ok(())
}

#[tokio::test]
async fn heartbeat_none_sends_no_pings_and_emits_no_health_events() -> Result<()> {
    let clock = FakeClock(Clock::new());
    let (transport, mut up_rx, down_tx) = make_socket_pair();
    let mut session =
        LinkSession::open(GptLive::new(setup()), &transport, dummy_dial()?).with_heartbeat(None);

    down_tx
        .send(Ok(Frame::Text(
            json!({
                "type": "session.started",
                "session": {"id": "live_no_hb", "model": "gpt-live-1.1"}
            })
            .to_string(),
        )))
        .map_err(|_| anyhow::anyhow!("send failed"))?;
    let _ = session.turn(&clock).await?;

    clock.0.advance(Duration::from_secs(30));
    let _ = session.native(
        clock.now(),
        rig_core::providers::openai::gpt_live::GptLiveControl::Describe,
    )?;
    {
        let mut pending = std::pin::pin!(session.turn(&clock));
        let _ = futures::poll!(pending.as_mut());
    }

    let mut ping_count = 0usize;
    while let Ok(frame) = up_rx.try_recv() {
        if matches!(frame, Frame::Ping(_)) {
            ping_count = ping_count.saturating_add(1);
        }
    }
    ensure!(ping_count == 0, "heartbeat: None must send zero pings");
    ensure!(
        session.health().is_none(),
        "heartbeat: None must emit zero LinkHealth events"
    );
    Ok(())
}
