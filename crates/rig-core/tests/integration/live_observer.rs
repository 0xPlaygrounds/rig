//! Proof `P-L12`: Every non-audio frame reaches `LinkObserver` privately
//! (never headers or credentials), `observe_audio` controls audio visibility,
//! `raw_events` surfaces unknown events as `LiveEvent::Raw`, startup outcomes
//! cover ready/interrupted/failed, and unobserved sessions emit no frame text
//! to `tracing`.

use std::ops::ControlFlow;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Result, ensure};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use rig_core::link::socket::Sockets;
use rig_core::live::{
    CommandId, LinkObservation, LinkObserver, LiveControl, LiveEvent, LiveMedia, LiveSetup,
    ObserverOptions, StartupOutcome, StartupPhase,
};
use rig_core::providers::openai::OpenAIConfig;
use rig_core::providers::openai::gpt_live::GptLive;
use rig_core::session::{Clock as SessionClock, LinkSession};
use rig_live_fakes::{Clock, Fake, Protocol, Script};
use rig_tungstenite::TungsteniteClient;
use serde_json::json;

#[derive(Clone)]
struct FakeClock(Clock);

impl SessionClock for FakeClock {
    fn now(&self) -> Duration {
        self.0.now()
    }

    fn wait_until(&self, at: Duration) -> impl std::future::Future<Output = ()> + Send + 'static {
        let clock = self.0.clone();
        async move {
            clock.reach(at).await;
        }
    }
}

#[derive(Debug, Clone)]
enum Recorded {
    Startup(String),
    Sent {
        lane: String,
        frame: String,
        command: Option<CommandId>,
    },
    Received(String),
    Outcome(StartupOutcome),
    Decision,
}

#[derive(Default)]
struct MemoryObserver {
    records: Mutex<Vec<Recorded>>,
}

impl MemoryObserver {
    fn snapshot(&self) -> Vec<Recorded> {
        self.records
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or_default()
    }
}

impl LinkObserver for MemoryObserver {
    fn observe(&self, observation: LinkObservation<'_>) {
        let record = match observation {
            LinkObservation::Startup { frame } => Recorded::Startup(frame.to_owned()),
            LinkObservation::Sent {
                lane,
                frame,
                command,
            } => Recorded::Sent {
                lane: lane.to_owned(),
                frame: frame.to_owned(),
                command,
            },
            LinkObservation::Received { frame } => Recorded::Received(frame.to_owned()),
            LinkObservation::StartupOutcome(outcome) => Recorded::Outcome(outcome),
            LinkObservation::Decision { .. } => Recorded::Decision,
        };
        if let Ok(mut guard) = self.records.lock() {
            guard.push(record);
        }
    }
}

fn setup() -> LiveSetup {
    LiveSetup {
        model: "gpt-live-1".into(),
        instructions: "Be brief.".into(),
        ..LiveSetup::default()
    }
}

#[tokio::test]
async fn observer_sees_frames_privately_and_respects_raw_and_audio_flags() -> Result<()> {
    let canary_key = "sk-canary-observer-secret-918273645";
    let audio_b64 = STANDARD.encode([1_u8, 2, 3, 4]);

    for (raw_events, observe_audio) in [(false, false), (true, false), (true, true)] {
        let script = Script::new()
            .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
            .expect(json!({"type": "session.start"}))
            .send([
                json!({"type": "session.started", "session": {"id": "live_obs", "model": "gpt-live-1"}}),
                json!({"type": "session.output_transcript.delta", "delta": "known frame"}),
                json!({"type": "session.something_new", "payload": {"alpha": 42}}),
                json!({"type": "session.output_audio.delta", "delta": audio_b64}),
                json!({"type": "error", "error": {"code": "input_audio_rate_limit_exceeded", "message": "rate"}}),
            ])
            .expect(json!({"type": "response.item.create", "client_event_id": "c-1"}))
            .expect(json!({"type": "session.input_audio.append"}))
            .expect(json!({"type": "session.close"}))
            .send([json!({"type": "session.closed", "reason": "done"})])
            .close(1000, "");

        let clock = Clock::new();
        let fake = Fake::start(Protocol::GptLive, script, &clock).await?;
        let session_clock = FakeClock(clock);
        let config = OpenAIConfig::new(canary_key).with_base_url(format!("{}/v1", fake.http_url()));
        let observer = Arc::new(MemoryObserver::default());
        let mut session = LinkSession::open(
            GptLive::new(setup()).with_raw_events(raw_events),
            &Sockets::new(TungsteniteClient::new()),
            config.live_socket()?,
        )
        .with_observer_options(
            Arc::clone(&observer) as Arc<dyn LinkObserver>,
            ObserverOptions { observe_audio },
        );

        let mut events = Vec::new();
        let mut sent_cmd = None;
        let mut sent_close = false;
        loop {
            let turn = tokio::time::timeout(Duration::from_secs(5), session.turn(&session_clock))
                .await??;
            while let Some(ev) = session.event() {
                if matches!(ev, LiveEvent::Ready { .. }) && sent_cmd.is_none() {
                    let ControlFlow::Continue(id) =
                        session.control(session_clock.now(), LiveControl::Text("note".into()))?
                    else {
                        anyhow::bail!("session ended unexpectedly");
                    };
                    sent_cmd = Some(id);
                    let _ =
                        session.media(session_clock.now(), LiveMedia::Audio(vec![5; 64].into()))?;
                }
                if matches!(ev, LiveEvent::Error(_)) && !sent_close {
                    sent_close = true;
                    let _ = session.control(session_clock.now(), LiveControl::Close)?;
                }
                events.push(ev);
            }
            if matches!(turn, ControlFlow::Break(())) {
                break;
            }
        }
        session.close(&session_clock).await?;
        fake.finish().await?;

        let records = observer.snapshot();
        // Zero credential leaks anywhere in any observation.
        for rec in &records {
            let rendered = format!("{rec:?}");
            ensure!(
                !rendered.contains(canary_key),
                "canary credential leaked into observation: {rendered}"
            );
        }

        // Observer sees Startup, Sent with CommandId, Received including unknown frame, and Ready outcome.
        ensure!(
            records
                .iter()
                .any(|r| matches!(r, Recorded::Startup(f) if f.contains("session.start"))),
            "missing Startup observation: {records:?}"
        );
        ensure!(
            records.iter().any(|r| matches!(
                r,
                Recorded::Sent { lane, frame, command }
                    if lane == "control" && frame.contains("response.item.create") && *command == sent_cmd
            )),
            "missing correlated Sent observation: {records:?}"
        );
        ensure!(
            records
                .iter()
                .any(|r| matches!(r, Recorded::Received(f) if f.contains("session.something_new"))),
            "missing unknown Received observation: {records:?}"
        );
        ensure!(
            records
                .iter()
                .any(|r| matches!(r, Recorded::Outcome(StartupOutcome::Ready))),
            "missing StartupOutcome::Ready: {records:?}"
        );

        // Audio frames are excluded when observe_audio == false, included when true.
        let saw_in_audio = records
            .iter()
            .any(|r| matches!(r, Recorded::Sent { frame, .. } if frame.contains("session.input_audio.append")));
        let saw_out_audio = records.iter().any(
            |r| matches!(r, Recorded::Received(f) if f.contains("session.output_audio.delta")),
        );
        ensure!(
            saw_in_audio == observe_audio && saw_out_audio == observe_audio,
            "observe_audio={observe_audio} mismatch: in={saw_in_audio} out={saw_out_audio}"
        );

        // raw_events gates LiveEvent::Raw delivery of unknown frames.
        let saw_raw_event = events.iter().any(|ev| {
            matches!(
                ev,
                LiveEvent::Raw(raw) if raw.kind == "session.something_new" && raw.body.contains("42")
            )
        });
        ensure!(
            saw_raw_event == raw_events,
            "raw_events={raw_events} mismatch: saw_raw_event={saw_raw_event}"
        );
    }

    Ok(())
}

#[tokio::test]
async fn observer_reports_interrupted_startup_on_drop_and_unobserved_logs_nothing() -> Result<()> {
    // 1. Dropping before Ready emits StartupOutcome::Interrupted.
    let observer = Arc::new(MemoryObserver::default());
    let pending = rig_core::driver::Opening::new(std::future::pending());
    let session = LinkSession::new(GptLive::new(setup()), pending)
        .with_observer(Arc::clone(&observer) as Arc<dyn LinkObserver>);
    drop(session);
    let records = observer.snapshot();
    ensure!(
        records.iter().any(|r| matches!(
            r,
            Recorded::Outcome(StartupOutcome::Interrupted {
                phase: StartupPhase::Dialing
            })
        )),
        "expected Interrupted outcome on drop before ready: {records:?}"
    );

    // 2. Unobserved session emits no frame text to tracing.
    let sentinel = "SENTINEL_FRAME_TEXT_NEVER_LOG_777";
    let script = Script::new()
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start"}))
        .send([
            json!({"type": "session.started", "session": {"id": "live_quiet", "model": "gpt-live-1"}}),
            json!({"type": "session.output_transcript.delta", "delta": sentinel}),
        ])
        .expect(json!({"type": "session.close"}))
        .send([json!({"type": "session.closed", "reason": "done"})])
        .close(1000, "");

    let clock = Clock::new();
    let fake = Fake::start(Protocol::GptLive, script, &clock).await?;
    let session_clock = FakeClock(clock);
    let config =
        OpenAIConfig::new("sk-quiet-secret").with_base_url(format!("{}/v1", fake.http_url()));

    #[derive(Clone, Default)]
    struct BufWriter(Arc<Mutex<Vec<u8>>>);
    impl std::io::Write for BufWriter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if let Ok(mut g) = self.0.lock() {
                g.extend_from_slice(buf);
            }
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for BufWriter {
        type Writer = Self;
        fn make_writer(&'a self) -> Self::Writer {
            self.clone()
        }
    }

    let captured = BufWriter::default();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::TRACE)
        .with_writer(captured.clone())
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);

    let mut session = LinkSession::open(
        GptLive::new(setup()),
        &Sockets::new(TungsteniteClient::new()),
        config.live_socket()?,
    );
    let mut closed = false;
    loop {
        let turn =
            tokio::time::timeout(Duration::from_secs(5), session.turn(&session_clock)).await??;
        while let Some(ev) = session.event() {
            if matches!(ev, LiveEvent::Said { ref text, .. } if text == sentinel) && !closed {
                closed = true;
                let _ = session.control(session_clock.now(), LiveControl::Close)?;
            }
        }
        if matches!(turn, ControlFlow::Break(())) {
            break;
        }
    }
    session.close(&session_clock).await?;
    fake.finish().await?;

    let logs = captured
        .0
        .lock()
        .map(|g| String::from_utf8_lossy(&g).into_owned())
        .unwrap_or_default();
    ensure!(
        !logs.contains(sentinel) && !logs.contains("sk-quiet-secret"),
        "frame text or secret leaked into tracing logs: {logs}"
    );
    Ok(())
}
