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
    CommandId, LinkObservation, LinkObserver, LiveControl, LiveEvent, LiveLane, LiveMedia,
    LiveSetup, ObserverOptions, StartupOutcome, StartupPhase,
};
use rig_core::providers::openai::OpenAIConfig;
use rig_core::providers::openai::gpt_live::{GptLive, GptLiveControl};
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
        lane: LiveLane,
        frame: String,
        command: Option<CommandId>,
    },
    Received(String),
    Outcome(StartupOutcome),
    Decision {
        kind: String,
        detail: serde_json::Value,
    },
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
                lane,
                frame: frame.to_owned(),
                command,
            },
            LinkObservation::Received { frame } => Recorded::Received(frame.to_owned()),
            LinkObservation::StartupOutcome(outcome) => Recorded::Outcome(outcome),
            LinkObservation::Decision { kind, detail } => Recorded::Decision {
                kind: kind.to_owned(),
                detail: detail.clone(),
            },
            LinkObservation::Health(_) => return,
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
            .expect(json!({"type": "response.item.create", "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "note"}]}}))
            .expect(json!({"type": "session.update", "client_event_id": "c-2"}))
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
                    let ControlFlow::Continue(describe) =
                        session.native(session_clock.now(), GptLiveControl::Describe)?
                    else {
                        anyhow::bail!("session ended before describe");
                    };
                    ensure!(id != describe);
                    sent_cmd = Some(describe);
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

        // Observer sees Startup, Sent with CommandId, Received including unknown frame,
        // and exactly one StartupOutcome::Ready (no duplicates).
        let startup_count = records
            .iter()
            .filter(|r| matches!(r, Recorded::Startup(f) if f.contains("session.start")))
            .count();
        ensure!(
            startup_count == 1,
            "expected exactly 1 Startup observation, got {startup_count}: {records:?}"
        );
        // The observer correlates wire IDs only. Never invent one for an item.
        let items = records
            .iter()
            .filter(|r| {
                matches!(
                    r,
                    Recorded::Sent { lane: LiveLane::Control, frame, command: None }
                        if frame.contains("response.item.create") && !frame.contains("client_event_id")
                )
            })
            .count();
        ensure!(
            items == 1,
            "expected exactly one untagged item: {records:?}"
        );
        let sent_count = records
            .iter()
            .filter(|r| {
                matches!(
                    r,
                    Recorded::Sent { lane, frame, command }
                        if *lane == LiveLane::Control
                            && frame.contains("session.update")
                            && *command == sent_cmd
                )
            })
            .count();
        ensure!(
            sent_count == 1,
            "expected exactly 1 correlated Sent observation, got {sent_count}: {records:?}"
        );
        let unknown_count = records
            .iter()
            .filter(|r| matches!(r, Recorded::Received(f) if f.contains("session.something_new")))
            .count();
        ensure!(
            unknown_count == 1,
            "expected exactly 1 unknown Received observation, got {unknown_count}: {records:?}"
        );
        let outcome_count = records
            .iter()
            .filter(|r| matches!(r, Recorded::Outcome(_)))
            .count();
        ensure!(
            outcome_count == 1
                && records
                    .iter()
                    .any(|r| matches!(r, Recorded::Outcome(StartupOutcome::Ready))),
            "expected exactly 1 StartupOutcome::Ready, got {outcome_count}: {records:?}"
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

#[tokio::test]
async fn observer_structural_audio_filter_scrubbed_startup_failures_and_open_phase() -> Result<()> {
    use futures::SinkExt as _;
    use rig_core::driver::{Opened, Opening};
    use rig_core::link::Recv;
    use rig_core::live::{ErrorClass, LiveError, LiveInput, LiveLane, LiveMachine, LiveSocket};
    use rig_core::session::{Input, Machine, Tx};
    use std::num::NonZeroU64;

    // 1. from_opened(...).with_observer(...) dropped before first turn reports
    // Interrupted { phase: Starting } (not Dialing).
    let obs = Arc::new(MemoryObserver::default());
    let up = futures::sink::drain().sink_map_err(|never| match never {});
    let opened: Opened<String, String, LiveLane> = Opened::duplex(up, futures::stream::pending());
    let session = LinkSession::from_opened(GptLive::new(setup()), opened)
        .with_observer(Arc::clone(&obs) as Arc<dyn LinkObserver>);
    drop(session);
    let recs = obs.snapshot();
    ensure!(
        recs.len() == 1
            && matches!(
                recs.first(),
                Some(Recorded::Outcome(StartupOutcome::Interrupted {
                    phase: StartupPhase::Starting
                }))
            ),
        "from_opened drop must report Interrupted(Starting): {recs:?}"
    );

    // 2. Dial failure with HTTP body canary reports scrubbed StartupOutcome::Failed.
    let body_canary = "CANARY_HTTP_DIAL_BODY_SECRET";
    let dial_obs = Arc::new(MemoryObserver::default());
    let dial_err =
        rig_core::ProviderError::from_http_response(http::StatusCode::UNAUTHORIZED, body_canary);
    let mut dial_session = LinkSession::new(GptLive::new(setup()), Opening::failed(dial_err))
        .with_observer(Arc::clone(&dial_obs) as Arc<dyn LinkObserver>);
    let clock = FakeClock(Clock::new());
    let _ = dial_session.turn(&clock).await;
    drop(dial_session);
    let dial_recs = dial_obs.snapshot();
    let dial_outcomes: Vec<_> = dial_recs
        .iter()
        .filter(|r| matches!(r, Recorded::Outcome(_)))
        .collect();
    ensure!(
        dial_outcomes.len() == 1
            && matches!(
                dial_outcomes.first(),
                Some(Recorded::Outcome(StartupOutcome::Failed {
                    phase: StartupPhase::Dialing,
                    detail,
                })) if !detail.contains(body_canary) && detail.contains("401")
            ),
        "dial failure must emit exactly 1 scrubbed Failed outcome: {dial_recs:?}"
    );

    // 3. Structural audio filtering + custom machine take()/emit(Ready) + note() +
    // scrubbed fatal provider code on both Error and Refused paths.
    struct CustomMachine;
    impl Machine for CustomMachine {
        type Link = LiveSocket;
        type Command = LiveInput<u32>;
        type Event = LiveEvent<(CommandId, u32)>;

        fn step(
            &mut self,
            _now: Duration,
            input: Input<Self::Command, LiveSocket>,
            out: &mut Tx<LiveSocket, Self::Event>,
        ) -> Result<ControlFlow<()>, rig_core::ProviderError> {
            match input {
                Input::Command(LiveInput::Control(id, LiveControl::Native(value))) => {
                    out.emit(LiveEvent::Native((id, value)))?;
                }
                Input::Opened(_) => {
                    // Emit an older event, send spaced Gemini startup, then on first frame
                    // pop the old event AND emit Ready (leaving queue len unchanged!) + Decision note.
                    out.send(LiveLane::Control, " { \"setup\": {} } ".into())?;
                    out.emit(LiveEvent::PersonStarted { item: None })?;
                }
                Input::Frame(_, frame) if frame.contains("TRIGGER_READY") => {
                    let _ = out.take();
                    out.note("admit", json!({"accepted": true}));
                    out.emit(LiveEvent::Ready {
                        session: Some("custom".into()),
                        model: "m".into(),
                        input: None,
                        output: None,
                    })?;
                }
                _ => {}
            }
            Ok(ControlFlow::Continue(()))
        }
    }
    impl LiveMachine for CustomMachine {
        type NativeControl = u32;
        type NativeEvent = (CommandId, u32);

        fn next_command_id(&self) -> CommandId {
            CommandId::new(NonZeroU64::MIN)
        }
        fn command_id_prefix(&self) -> &'static str {
            "c"
        }
        fn capabilities(&self) -> rig_core::live::LiveCapabilities {
            rig_core::live::LiveCapabilities::default()
        }
        fn is_audio_wire_frame(obj: &serde_json::Map<String, serde_json::Value>) -> bool {
            rig_core::providers::gemini::live::GeminiLive::is_audio_wire_frame(obj)
        }
        fn is_startup_wire_frame(obj: &serde_json::Map<String, serde_json::Value>) -> bool {
            rig_core::providers::gemini::live::GeminiLive::is_startup_wire_frame(obj)
        }
    }

    let escaped_gemini_audio = r#"{"serverContent":{"modelTurn":{"parts":[{"\u0069nlineData":{"mimeType":"audio/pcm","data":"AAAA"}}]}}}"#;
    let text_mentioning_inline =
        r#"{"serverContent":{"modelTurn":{"parts":[{"text":"inlineData is a key name"}]}}}"#;
    let truncated_audio = r#"{"type":"session.output_audio.delta","delta":"AAAA"#;
    let ready_trigger = r#"{"type":"TRIGGER_READY"}"#;

    let frames = vec![
        Ok(Recv::Frame(
            LiveLane::Control,
            escaped_gemini_audio.to_owned(),
        )),
        Ok(Recv::Frame(
            LiveLane::Control,
            text_mentioning_inline.to_owned(),
        )),
        Ok(Recv::Frame(LiveLane::Control, truncated_audio.to_owned())),
        Ok(Recv::Frame(LiveLane::Control, ready_trigger.to_owned())),
    ];
    let up = futures::sink::drain().sink_map_err(|never| match never {});
    let opened: Opened<String, String, LiveLane> =
        Opened::duplex(up, futures::stream::iter(frames));
    let custom_obs = Arc::new(MemoryObserver::default());
    let mut custom_session = LinkSession::from_opened(CustomMachine, opened)
        .with_observer(Arc::clone(&custom_obs) as Arc<dyn LinkObserver>);
    for _ in 0..8 {
        if custom_session.turn(&clock).await?.is_break()
            || custom_obs
                .snapshot()
                .iter()
                .any(|r| matches!(r, Recorded::Outcome(StartupOutcome::Ready)))
        {
            break;
        }
    }
    ensure!(matches!(
        custom_session.event(),
        Some(LiveEvent::Ready { .. })
    ));
    let ControlFlow::Continue(id) = custom_session.native(clock.now(), 42)? else {
        anyhow::bail!("session ended on native control");
    };
    ensure!(custom_session.event() == Some(LiveEvent::Native((id, 42))));
    drop(custom_session);

    let custom_recs = custom_obs.snapshot();
    // Escaped \u0069nlineData and truncated frame must NOT be observed.
    ensure!(
        !custom_recs
            .iter()
            .any(|r| matches!(r, Recorded::Received(f) if f.contains("AAAA"))),
        "escaped Gemini audio or truncated frame leaked into observer: {custom_recs:?}"
    );
    // Text mentioning "inlineData" MUST be observed.
    ensure!(
        custom_recs
            .iter()
            .any(|r| matches!(r, Recorded::Received(f) if f.contains("inlineData is a key name"))),
        "text containing 'inlineData' was falsely suppressed: {custom_recs:?}"
    );
    // Whitespace-padded `{ "setup": {} }` MUST be observed as Startup.
    ensure!(
        custom_recs
            .iter()
            .any(|r| matches!(r, Recorded::Startup(f) if f.contains("\"setup\""))),
        "whitespace-padded Gemini setup missed Startup classification: {custom_recs:?}"
    );
    // Taking an old event and emitting Ready in the same step MUST still settle Ready + Decision.
    ensure!(
        custom_recs
            .iter()
            .filter(|r| matches!(r, Recorded::Outcome(_)))
            .count()
            == 1
            && custom_recs
                .iter()
                .any(|r| matches!(r, Recorded::Outcome(StartupOutcome::Ready))),
        "Ready after out.take() missed StartupOutcome::Ready: {custom_recs:?}"
    );
    ensure!(
        custom_recs.iter().any(|r| matches!(
            r,
            Recorded::Decision { kind, detail } if kind == "admit" && detail == &json!({"accepted": true})
        )),
        "missing Decision observation: {custom_recs:?}"
    );

    // 4. Fatal startup error via Refused with canary in code/message emits scrubbed Failed.
    struct FatalRefusedMachine;
    impl Machine for FatalRefusedMachine {
        type Link = LiveSocket;
        type Command = LiveInput;
        type Event = LiveEvent;

        fn step(
            &mut self,
            _now: Duration,
            input: Input<LiveInput, LiveSocket>,
            out: &mut Tx<LiveSocket, LiveEvent>,
        ) -> Result<ControlFlow<()>, rig_core::ProviderError> {
            if matches!(input, Input::Opened(_)) {
                out.emit(LiveEvent::Refused {
                    command: CommandId::new(NonZeroU64::MIN),
                    error: LiveError::Provider {
                        code: Some("CANARY_PROVIDER_CODE".into()),
                        message: "CANARY_PROVIDER_MSG".into(),
                        param: None,
                        class: ErrorClass::EndsSession,
                    },
                })?;
                return Ok(ControlFlow::Break(()));
            }
            Ok(ControlFlow::Continue(()))
        }
    }
    impl LiveMachine for FatalRefusedMachine {
        type NativeControl = std::convert::Infallible;
        type NativeEvent = std::convert::Infallible;

        fn next_command_id(&self) -> CommandId {
            CommandId::new(NonZeroU64::MIN)
        }
        fn command_id_prefix(&self) -> &'static str {
            "c"
        }
        fn capabilities(&self) -> rig_core::live::LiveCapabilities {
            rig_core::live::LiveCapabilities::default()
        }
        fn is_audio_wire_frame(_: &serde_json::Map<String, serde_json::Value>) -> bool {
            false
        }
        fn is_startup_wire_frame(_: &serde_json::Map<String, serde_json::Value>) -> bool {
            false
        }
    }

    let refused_obs = Arc::new(MemoryObserver::default());
    let up = futures::sink::drain().sink_map_err(|never| match never {});
    let opened: Opened<String, String, LiveLane> = Opened::duplex(up, futures::stream::pending());
    let mut refused_session = LinkSession::from_opened(FatalRefusedMachine, opened)
        .with_observer(Arc::clone(&refused_obs) as Arc<dyn LinkObserver>);
    let _ = refused_session.turn(&clock).await?;
    drop(refused_session);
    let refused_recs = refused_obs.snapshot();
    ensure!(
        refused_recs.len() == 1
            && matches!(
                refused_recs.first(),
                Some(Recorded::Outcome(StartupOutcome::Failed {
                    phase: StartupPhase::Starting,
                    detail,
                })) if !detail.contains("CANARY_PROVIDER_CODE")
                    && !detail.contains("CANARY_PROVIDER_MSG")
            ),
        "fatal Refused before Ready must emit scrubbed Failed outcome: {refused_recs:?}"
    );

    Ok(())
}
