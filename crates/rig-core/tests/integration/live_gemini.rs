//! Integration tests for Gemini Live: credential-sourced WebSocket dialing,
//! one-shot `SetupRecovery`, session resumption & `goAway`, grouped startup
//! history (sent undeclared, see `historyConfig`), batched tool calls
//! with `live_provider_boundary` telemetry, context window compression,
//! pre-roll audio buffering, and silent-socket timeouts.

use std::fmt;
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Result, ensure};
use bytes::Bytes;
use rig_core::driver::{HttpCredentialSource, Signed};
use rig_core::error::ProviderError;
use rig_core::http_client::HeaderMap;
use rig_core::link::socket::Sockets;
use rig_core::live::{
    AudioFormat, CallClosed, CallEnd, HistoryItem, LiveControl, LiveEvent, LiveMedia, LiveSetup,
};
use rig_core::providers::gemini::GeminiConfig;
use rig_core::providers::gemini::live::{ContextWindowCompression, GeminiLive, GeminiLiveEvent};
use rig_core::session::{Clock as SessionClock, LinkSession};
use rig_http::tungstenite::TungsteniteClient;
use rig_live_fakes::{Clock, Fake, Protocol, Script};
use serde_json::{Value, json};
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

struct CountingBearerSource {
    calls: Arc<AtomicUsize>,
}

impl HttpCredentialSource for CountingBearerSource {
    async fn auth_headers(&self) -> Result<HeaderMap, ProviderError> {
        let n = self.calls.fetch_add(1, Ordering::SeqCst).saturating_add(1);
        let mut headers = HeaderMap::new();
        let val = http::HeaderValue::from_str(&format!("Bearer adc-token-{n}"))
            .map_err(|_| ProviderError::request("invalid token"))?;
        headers.insert(http::header::AUTHORIZATION, val);
        Ok(headers)
    }
}

#[derive(Default)]
struct BoundaryCapture {
    events: Arc<Mutex<Vec<String>>>,
}

struct FieldCollector(Vec<String>);

impl Visit for FieldCollector {
    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        self.0.push(format!("{}={:?}", field.name(), value));
    }
}

impl<S: tracing::Subscriber> Layer<S> for BoundaryCapture {
    fn on_event(&self, event: &tracing::Event<'_>, _ctx: LayerContext<'_, S>) {
        if event.metadata().target() == "live_provider_boundary" {
            let mut collector = FieldCollector(Vec::new());
            event.record(&mut collector);
            if let Ok(mut guard) = self.events.lock() {
                guard.push(collector.0.join(" "));
            }
        }
    }
}

fn base_setup() -> LiveSetup {
    LiveSetup {
        model: "gemini-2.5-flash-native-audio-latest".into(),
        instructions: "Be helpful.".into(),
        ..LiveSetup::default()
    }
}

#[tokio::test]
async fn credential_source_signs_every_gemini_live_dial_without_api_key() -> Result<()> {
    let clock = FakeClock(Clock::new());
    let script = Script::new()
        .expect_open(json!({
            "upgrade": "websocket",
            "headers": {"authorization": "Bearer adc-token-1"}
        }))
        .expect(json!({"setup": {"model": "models/gemini-2.5-flash-native-audio-latest"}}))
        .send([json!({"setupComplete": {}})])
        .close(1000, "")
        // Second dial must invoke the credential source again for a fresh token.
        .expect_open(json!({
            "upgrade": "websocket",
            "headers": {"authorization": "Bearer adc-token-2"}
        }))
        .expect(json!({"setup": {"model": "models/gemini-2.5-flash-native-audio-latest"}}))
        .send([json!({"setupComplete": {}})])
        .close(1000, "");

    let fake = Fake::start(Protocol::GeminiLive, script, &clock.0).await?;
    let cfg = GeminiConfig::new("unused-fixed-key").with_base_url(fake.http_url());
    let dial = cfg.live_socket_unsigned()?;
    ensure!(
        !dial.headers().contains_key("x-goog-api-key"),
        "unsigned Gemini Live dial must carry no x-goog-api-key header"
    );

    // Verify `GeminiLive::dial_url` preserves exact path + query string without
    // appending a trailing slash, and maps https -> wss.
    let explicit = GeminiLive::dial_url(
        "https://us-central1-aiplatform.googleapis.com/ws/google.cloud.aiplatform.v1beta1.LlmBidiService/BidiGenerateContent?alt=ws",
    )?;
    ensure!(
        explicit.uri()
            == "wss://us-central1-aiplatform.googleapis.com/ws/google.cloud.aiplatform.v1beta1.LlmBidiService/BidiGenerateContent?alt=ws",
        "dial_url must preserve exact path and query without trailing slash, got {}",
        explicit.uri()
    );
    ensure!(!explicit.headers().contains_key("x-goog-api-key"));
    ensure!(GeminiLive::dial_url("ftp://example.com/ws").is_err());

    // Qualified Vertex AI model resource names must pass through without a bogus `models/` prefix.
    let mut vertex_setup = base_setup();
    vertex_setup.model =
        "projects/demo-proj/locations/us-central1/publishers/google/models/gemini-live-2.5".into();
    ensure!(rig_core::live::LiveMachine::validate_setup(&GeminiLive::new(vertex_setup)).is_ok());

    let calls = Arc::new(AtomicUsize::new(0));
    let signed_ws = Signed::new(
        TungsteniteClient::new(),
        CountingBearerSource {
            calls: Arc::clone(&calls),
        },
    );
    let sockets = Sockets::new(signed_ws);

    for expected_calls in [1usize, 2] {
        let mut session = LinkSession::open(
            GeminiLive::new(base_setup()),
            &sockets,
            cfg.live_socket_unsigned()?,
        );
        let mut ready = false;
        while matches!(session.turn(&clock).await?, ControlFlow::Continue(())) {
            while let Some(ev) = session.event() {
                if matches!(ev, LiveEvent::Ready { .. }) {
                    ready = true;
                }
            }
        }
        ensure!(ready, "expected Ready on dial #{expected_calls}");
        ensure!(
            calls.load(Ordering::SeqCst) == expected_calls,
            "expected credential source to be called on every dial"
        );
    }

    let _ = fake.finish().await?;
    Ok(())
}

#[tokio::test]
async fn setup_recovery_sends_one_replacement_retains_it_on_reconnect_and_never_sends_third()
-> Result<()> {
    let clock = FakeClock(Clock::new());
    let mut initial = base_setup();
    initial.extra = Some(json!({"generationConfig": {"thinkingConfig": {"thinkingBudget": 128}}}));
    let mut fallback = base_setup();
    fallback.instructions = "Recovered fallback setup.".into();

    // Session 1: server refuses initial setup -> machine sends fallback once -> ready.
    // Session 2 (via for_reconnect): machine sends fallback directly (NEVER the refused initial setup!).
    // Session 3: if fallback is also refused, machine closes and NEVER sends a third setup.
    let script = Script::new()
        .expect_open(json!({"upgrade": "websocket"}))
        .expect(json!({"setup": {"systemInstruction": {"parts": [{"text": "Be helpful."}]}}}))
        .send([json!({
            "error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "thinkingConfig unsupported"}
        })])
        .expect(json!({"setup": {"systemInstruction": {"parts": [{"text": "Recovered fallback setup."}]}}}))
        .send([json!({"setupComplete": {}})])
        .close(1000, "")
        // Reconnect must send the recovered setup immediately, NOT the refused initial setup.
        .expect_open(json!({"upgrade": "websocket"}))
        .expect(json!({"setup": {"systemInstruction": {"parts": [{"text": "Recovered fallback setup."}]}}}))
        .send([json!({"setupComplete": {}})])
        .close(1000, "")
        // If even the replacement setup is refused, NO third setup may be sent!
        .expect_open(json!({"upgrade": "websocket"}))
        .expect(json!({"setup": {"systemInstruction": {"parts": [{"text": "Be helpful."}]}}}))
        .send([json!({
            "error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "bad initial"}
        })])
        .expect(json!({"setup": {"systemInstruction": {"parts": [{"text": "Recovered fallback setup."}]}}}))
        .send([json!({
            "error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "fallback also refused"}
        })]);

    let fake = Fake::start(Protocol::GeminiLive, script, &clock.0).await?;
    let cfg = GeminiConfig::new("sk-gem").with_base_url(fake.http_url());
    let sockets = Sockets::new(TungsteniteClient::new());

    // Session 1
    let mut s1 = LinkSession::open(
        GeminiLive::new(initial.clone()).with_setup_recovery(fallback.clone()),
        &sockets,
        cfg.live_socket()?,
    );
    let mut s1_ready = false;
    while matches!(s1.turn(&clock).await?, ControlFlow::Continue(())) {
        while let Some(ev) = s1.event() {
            if matches!(ev, LiveEvent::Ready { .. }) {
                s1_ready = true;
            }
        }
    }
    ensure!(s1_ready, "expected Ready after one-shot setup recovery");
    ensure!(s1.machine().active_setup().instructions == "Recovered fallback setup.");

    // Session 2: reconnect keeps recovered setup
    let mut s2 = LinkSession::open(s1.machine().for_reconnect(), &sockets, cfg.live_socket()?);
    let mut s2_ready = false;
    while matches!(s2.turn(&clock).await?, ControlFlow::Continue(())) {
        while let Some(ev) = s2.event() {
            if matches!(ev, LiveEvent::Ready { .. }) {
                s2_ready = true;
            }
        }
    }
    ensure!(s2_ready, "expected Ready on reconnect with recovered setup");

    // Session 3: second refusal ends session without sending a third setup
    let mut s3 = LinkSession::open(
        GeminiLive::new(initial).with_setup_recovery(fallback),
        &sockets,
        cfg.live_socket()?,
    );
    let mut saw_error = false;
    while matches!(s3.turn(&clock).await?, ControlFlow::Continue(())) {
        while let Some(ev) = s3.event() {
            if matches!(ev, LiveEvent::Error(_)) {
                saw_error = true;
            }
        }
    }
    while let Some(ev) = s3.event() {
        if matches!(ev, LiveEvent::Error(_)) {
            saw_error = true;
        }
    }
    ensure!(
        saw_error,
        "expected terminal Error after replacement refusal"
    );

    let recorded = fake.finish().await?;
    let setup_count = recorded
        .iter()
        .filter(|f| f.value.get("setup").is_some())
        .count();
    ensure!(
        setup_count == 5,
        "expected exactly 5 total setups (2 + 1 + 2, never a 3rd setup), got {setup_count}"
    );
    Ok(())
}

#[tokio::test]
async fn resumption_handle_go_away_and_resume_skips_initial_history() -> Result<()> {
    let clock = FakeClock(Clock::new());
    let script = Script::new()
        .expect_open(json!({"upgrade": "websocket"}))
        .expect(json!({"setup": {"sessionResumption": {}}}))
        .send([
            json!({"setupComplete": {}}),
            json!({
                "sessionResumptionUpdate": {
                    "newHandle": "handles/sess_abc123",
                    "resumable": true
                }
            }),
            json!({"goAway": {"timeLeft": "30.5s"}}),
        ])
        .close(1000, "")
        // Resumed session carries sessionResumption.handle and sends NO historyConfig / clientContent!
        .expect_open(json!({"upgrade": "websocket"}))
        .expect(json!({"setup": {"sessionResumption": {"handle": "handles/sess_abc123"}}}))
        .send([json!({"setupComplete": {}})])
        .close(1000, "");

    let fake = Fake::start(Protocol::GeminiLive, script, &clock.0).await?;
    let cfg = GeminiConfig::new("sk-gem").with_base_url(fake.http_url());
    let sockets = Sockets::new(TungsteniteClient::new());

    let mut s1 = LinkSession::open(
        GeminiLive::new(base_setup()).with_resumption(true),
        &sockets,
        cfg.live_socket()?,
    );
    let mut handle = None;
    let mut go_away = None;
    while matches!(s1.turn(&clock).await?, ControlFlow::Continue(())) {
        while let Some(ev) = s1.event() {
            match ev {
                LiveEvent::Native(GeminiLiveEvent::Resumable { handle: h }) => handle = Some(h),
                LiveEvent::Native(GeminiLiveEvent::GoAway { time_left }) => {
                    go_away = Some(time_left);
                }
                _ => {}
            }
        }
    }
    ensure!(handle.as_deref() == Some("handles/sess_abc123"));
    ensure!(go_away == Some(Some(Duration::from_millis(30_500))));

    // Resume with handle even when setup.history is populated: must NOT send historyConfig or clientContent!
    let mut resumed_setup = base_setup();
    resumed_setup.history = vec![HistoryItem::Person("Old turn".into())];
    let handle = handle.ok_or_else(|| anyhow::anyhow!("missing resumption handle"))?;
    let mut s2 = LinkSession::open(
        GeminiLive::new(resumed_setup).with_resume(handle),
        &sockets,
        cfg.live_socket()?,
    );
    while matches!(s2.turn(&clock).await?, ControlFlow::Continue(())) {
        while s2.event().is_some() {}
    }

    let recorded = fake.finish().await?;
    let setups: Vec<&Value> = recorded
        .iter()
        .filter_map(|f| f.value.get("setup"))
        .collect();
    ensure!(setups.len() == 2);
    let second_setup = setups
        .get(1)
        .ok_or_else(|| anyhow::anyhow!("missing second setup"))?;
    ensure!(
        second_setup.get("historyConfig").is_none(),
        "resumed session must not send historyConfig: {second_setup}"
    );
    ensure!(
        !recorded
            .iter()
            .any(|f| f.value.get("clientContent").is_some()),
        "resumed session must continue without sending initial clientContent history"
    );
    Ok(())
}

// Tracing registers callsites process-wide. Keep the local subscriber's lifetime
// separate from tests that also emit the tool or turn boundary without a subscriber.
static BOUNDARY_SITES: tokio::sync::RwLock<()> = tokio::sync::RwLock::const_new(());

#[tokio::test]
async fn startup_history_groups_adjacent_same_role_turns_with_tool_calls_and_results() -> Result<()>
{
    let _sites = BOUNDARY_SITES.read().await;
    let clock = FakeClock(Clock::new());
    let script = Script::new()
        .expect_open(json!({"upgrade": "websocket"}))
        .expect(json!({"setup": {}}))
        .send([json!({"setupComplete": {}})])
        .expect(json!({"clientContent": {"turnComplete": false}}))
        .send([json!({
            "serverContent": {
                "outputTranscription": {"text": "Your name is Sam Rivera."},
                "turnComplete": true
            }
        })])
        .close(1000, "");

    let fake = Fake::start(Protocol::GeminiLive, script, &clock.0).await?;
    let cfg = GeminiConfig::new("sk-gem").with_base_url(fake.http_url());
    let sockets = Sockets::new(TungsteniteClient::new());

    let mut setup = base_setup();
    setup.model = "gemini-3.8-live".into();
    setup.history = vec![
        HistoryItem::Person("My name is Sam Rivera.".into()),
        HistoryItem::Assistant("Let me save that for you.".into()),
        // Adjacent model turn (Assistant + ToolCall) MUST group into ONE "model" turn!
        HistoryItem::ToolCall {
            id: "call_1".into(),
            name: "save_name".into(),
            arguments: json!({"name": "Sam Rivera"}),
        },
        // Adjacent user turn (ToolResult + Person) MUST group into ONE "user" turn!
        HistoryItem::ToolResult {
            id: "call_1".into(),
            name: "save_name".into(),
            output: json!({"saved": true}),
        },
        HistoryItem::Person("Great, thanks!".into()),
    ];

    let mut session = LinkSession::open(GeminiLive::new(setup), &sockets, cfg.live_socket()?);
    let mut said = String::new();
    while matches!(session.turn(&clock).await?, ControlFlow::Continue(())) {
        while let Some(ev) = session.event() {
            if let LiveEvent::Said { text, .. } = ev {
                said.push_str(&text);
            }
        }
    }
    ensure!(said.contains("Sam Rivera"));

    let recorded = fake.finish().await?;
    let client_content = recorded
        .iter()
        .find_map(|f| f.value.get("clientContent"))
        .ok_or_else(|| anyhow::anyhow!("missing initial clientContent"))?;
    let turns = client_content
        .get("turns")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("missing turns array"))?;
    ensure!(
        turns.len() == 3,
        "expected 5 items to group into 3 turns (user, model[text+call], user[result+text]), got {}: {turns:?}",
        turns.len()
    );
    ensure!(turns.first().and_then(|t| t.get("role")) == Some(&json!("user")));
    ensure!(turns.get(1).and_then(|t| t.get("role")) == Some(&json!("model")));
    ensure!(
        turns
            .get(1)
            .and_then(|t| t.get("parts"))
            .and_then(Value::as_array)
            .map(Vec::len)
            == Some(2)
    );
    ensure!(
        turns
            .get(1)
            .and_then(|t| t.pointer("/parts/1/functionCall/name"))
            == Some(&json!("save_name"))
    );
    ensure!(turns.get(2).and_then(|t| t.get("role")) == Some(&json!("user")));
    ensure!(
        turns
            .get(2)
            .and_then(|t| t.get("parts"))
            .and_then(Value::as_array)
            .map(Vec::len)
            == Some(2)
    );
    ensure!(
        turns
            .get(2)
            .and_then(|t| t.pointer("/parts/0/functionResponse/id"))
            == Some(&json!("call_1"))
    );
    Ok(())
}

#[tokio::test]
async fn three_tool_calls_arrive_as_one_ordered_batch_with_boundary_facts() -> Result<()> {
    let _isolation = rig_core::test_utils::scoped_tracing_subscriber_guard().await;
    let _sites = BOUNDARY_SITES.write().await;
    let captured = Arc::new(Mutex::new(Vec::new()));
    let subscriber = Registry::default().with(BoundaryCapture {
        events: Arc::clone(&captured),
    });
    let _guard = tracing::subscriber::set_default(subscriber);

    // Warm both `live_provider_boundary` callsites and rebuild tracing's global
    // interest cache so an unguarded concurrent or earlier test cannot leave
    // either callsite cached as `Interest::never()`.
    {
        use rig_core::live::{LiveLane, LiveSocket};
        use rig_core::session::{Input, Machine, Tx};

        let mut warm = GeminiLive::new(base_setup());
        let mut tx = Tx::<LiveSocket, LiveEvent<GeminiLiveEvent>>::default();
        for frame in [
            r#"{"setupComplete":{}}"#,
            r#"{"toolCall":{"functionCalls":[{"id":"warm","name":"noop","args":{}}]}}"#,
            r#"{"serverContent":{"turnComplete":true}}"#,
        ] {
            let _ = warm.step(
                Duration::ZERO,
                Input::Frame(LiveLane::Control, frame.into()),
                &mut tx,
            )?;
        }
        tracing::callsite::rebuild_interest_cache();
        if let Ok(mut guard) = captured.lock() {
            guard.clear();
        }
    }

    let clock = FakeClock(Clock::new());
    let script = Script::new()
        .expect_open(json!({"upgrade": "websocket"}))
        .expect(json!({"setup": {}}))
        .send([
            json!({"setupComplete": {}}),
            json!({
                "toolCall": {
                    "functionCalls": [
                        {"id": "c1", "name": "lookup_a", "args": {"k": 1}},
                        {"id": "c2", "name": "lookup_b", "args": {"k": 2}},
                        {"id": "c3", "name": "lookup_c", "args": {"k": 3}}
                    ]
                }
            }),
            // Separate generationComplete-only and turnComplete-only frames so
            // conflating the two flags would fail this test!
            json!({
                "serverContent": {
                    "generationComplete": true,
                    "turnComplete": false
                }
            }),
            json!({
                "serverContent": {
                    "generationComplete": false,
                    "turnComplete": true
                }
            }),
        ])
        .close(1000, "");

    let fake = Fake::start(Protocol::GeminiLive, script, &clock.0).await?;
    let cfg = GeminiConfig::new("sk-gem").with_base_url(fake.http_url());
    let sockets = Sockets::new(TungsteniteClient::new());

    let mut session =
        LinkSession::open(GeminiLive::new(base_setup()), &sockets, cfg.live_socket()?);
    let mut events = Vec::new();
    while matches!(session.turn(&clock).await?, ControlFlow::Continue(())) {
        while let Some(ev) = session.event() {
            events.push(ev);
        }
    }
    while let Some(ev) = session.event() {
        events.push(ev);
    }

    // All three batched calls arrive in wire order under the SAME single
    // ReplyStarted reply ID, accompanied by the `live_provider_boundary`
    // call_count=3 telemetry event.
    let started_replies: Vec<u64> = events
        .iter()
        .filter_map(|ev| match ev {
            LiveEvent::ReplyStarted { reply } => Some(*reply),
            _ => None,
        })
        .collect();
    ensure!(
        started_replies == vec![1],
        "expected a single shared ReplyStarted for the 3-call batch, got {started_replies:?}"
    );
    let calls: Vec<(u64, &str, &str, &str)> = events
        .iter()
        .filter_map(|ev| match ev {
            LiveEvent::ToolCall {
                reply,
                call,
                name,
                arguments,
            } => Some((*reply, call.as_str(), name.as_str(), arguments.as_str())),
            _ => None,
        })
        .collect();
    ensure!(
        calls
            == vec![
                (1, "c1", "lookup_a", r#"{"k":1}"#),
                (1, "c2", "lookup_b", r#"{"k":2}"#),
                (1, "c3", "lookup_c", r#"{"k":3}"#),
            ],
        "expected 3 ordered ToolCall events sharing reply 1, got {calls:?}"
    );

    let events_logged = captured.lock().map(|g| g.clone()).unwrap_or_default();
    ensure!(
        events_logged.len() == 3,
        "expected 3 distinct boundary events (tool batch, generation_complete, turn_complete), got {events_logged:?}"
    );
    ensure!(
        events_logged
            .first()
            .is_some_and(|e| e.contains("call_count=3")
                && e.contains("generation_complete=false")
                && e.contains("turn_complete=false")),
        "unexpected batch boundary event: {events_logged:?}"
    );
    ensure!(
        events_logged.get(1).is_some_and(
            |e| e.contains("generation_complete=true") && e.contains("turn_complete=false")
        ),
        "expected distinct generation_complete-only event: {events_logged:?}"
    );
    ensure!(
        events_logged.get(2).is_some_and(
            |e| e.contains("generation_complete=false") && e.contains("turn_complete=true")
        ),
        "expected distinct turn_complete-only event: {events_logged:?}"
    );
    let logs = events_logged.join("\n");
    ensure!(
        !logs.contains("lookup_a") && !logs.contains("lookup_b") && !logs.contains("lookup_c"),
        "boundary telemetry must stay content-free (no tool names/args): {logs}"
    );

    let _ = fake.finish().await?;
    Ok(())
}

#[tokio::test]
async fn compression_pre_roll_and_silent_timeout_proven_at_two_settings_each() -> Result<()> {
    // Verify each of the 3 options at TWO distinct settings!
    let cases = [
        (
            ContextWindowCompression::new(32_000, 16_000),
            Duration::from_millis(100), // 3,200 bytes @ 16kHz PCM16
            Duration::from_secs(5),
        ),
        (
            ContextWindowCompression::new(64_000, 24_000),
            Duration::from_millis(250), // 8,000 bytes @ 16kHz PCM16
            Duration::from_secs(12),
        ),
    ];

    for (compression, pre_roll, silent_timeout) in cases {
        let clock = FakeClock(Clock::new());
        let expected_bytes = AudioFormat::PCM_16K.bytes_for(pre_roll);
        // Feed MORE audio than pre_roll capacity before setupComplete so we prove the exact cap!
        let oversized_audio = Bytes::from(vec![0x11_u8; expected_bytes.saturating_add(1_600)]);

        let script = Script::new()
            .expect_open(json!({"upgrade": "websocket"}))
            .expect(json!({
                "setup": {
                    "contextWindowCompression": {
                        "triggerTokens": compression.trigger_tokens.to_string(),
                        "slidingWindow": {
                            "targetTokens": compression.target_tokens.to_string()
                        }
                    }
                }
            }))
            // Wait 1 s before setupComplete so pre-roll audio arrives while !ready.
            .wait(Duration::from_secs(1))
            .send([json!({"setupComplete": {}})])
            // After setupComplete, expect the flushed pre-roll audio frame.
            .expect(json!({"realtimeInput": {"audio": {"mimeType": "audio/pcm;rate=16000"}}}))
            // Stay completely silent past `silent_timeout` so the machine times out!
            .wait(silent_timeout.saturating_add(Duration::from_secs(5)));

        let fake = Fake::start(Protocol::GeminiLive, script, &clock.0).await?;
        let cfg = GeminiConfig::new("sk-gem").with_base_url(fake.http_url());
        let sockets = Sockets::new(TungsteniteClient::new());

        let machine = GeminiLive::new(base_setup())
            .with_context_compression(compression)
            .with_pre_roll(pre_roll)
            .with_silent_timeout(silent_timeout);
        let mut session = LinkSession::open(machine, &sockets, cfg.live_socket()?);

        // Turn 1: complete WebSocket dial -> Opened -> queues setup; drive the session
        // concurrently with `fake.settled(2)` (frame 1 = open, frame 2 = setup) so TCP
        // flush completes and the fake has armed `.wait(1s)`.
        ensure!(matches!(
            session.turn(&clock).await?,
            ControlFlow::Continue(())
        ));
        tokio::select! {
            turn = session.turn(&clock) => {
                let _ = turn?;
            }
            res = fake.settled(2) => res?,
        }

        // Buffer multi-chunk pre-roll audio exceeding capacity BEFORE setupComplete arrives,
        // and verify odd-length PCM16 chunk emits an error instead of misaligning samples!
        let _ = session.media(clock.now(), LiveMedia::Audio(Bytes::from(vec![0x01_u8; 3])))?;
        let odd_err = session.event();
        ensure!(
            matches!(odd_err, Some(LiveEvent::Error(_))),
            "expected error for odd-length PCM16 pre-roll chunk, got {odd_err:?}"
        );
        let half = oversized_audio.len() / 2;
        let even_half = half & !1;
        let _ = session.media(
            clock.now(),
            LiveMedia::Audio(oversized_audio.slice(..even_half)),
        )?;
        let _ = session.media(
            clock.now(),
            LiveMedia::Audio(oversized_audio.slice(even_half..)),
        )?;

        // Advance past the 1 s setupComplete delay deterministically now that the fake is settled.
        clock.0.advance(Duration::from_secs(1));
        let mut ready = false;
        while !ready {
            ensure!(matches!(
                session.turn(&clock).await?,
                ControlFlow::Continue(())
            ));
            while let Some(ev) = session.event() {
                if matches!(ev, LiveEvent::Ready { .. }) {
                    ready = true;
                }
            }
        }
        // Drive the outbound TCP flush concurrently until the fake confirms receipt of frame #3 (audio)!
        tokio::select! {
            turn = session.turn(&clock) => {
                let _ = turn?;
            }
            res = fake.settled(3) => res?,
        }

        // Advance to just BEFORE `silent_timeout`: must NOT time out yet.
        let almost = silent_timeout.saturating_sub(Duration::from_millis(100));
        clock.0.advance(almost);
        {
            let mut pending = std::pin::pin!(session.turn(&clock));
            ensure!(
                futures::poll!(pending.as_mut()).is_pending(),
                "must not time out before silent_timeout={silent_timeout:?}"
            );
        }

        // Advance across `silent_timeout`: must fail with ProviderError::Stalled(silent_timeout)!
        clock.0.advance(Duration::from_millis(200));
        let err = session.turn(&clock).await.err().ok_or_else(|| {
            anyhow::anyhow!("expected silent-socket timeout at {silent_timeout:?}")
        })?;
        ensure!(
            matches!(err, ProviderError::Stalled(limit) if limit == silent_timeout),
            "expected ProviderError::Stalled({silent_timeout:?}), got {err:?}"
        );
        // Advance manual clock past the fake script's trailing wait so fake.finish() completes immediately.
        drop(session);
        clock.0.advance(Duration::from_secs(10));

        let recorded = fake.finish().await?;
        let audio_bytes: usize = recorded
            .iter()
            .filter_map(|f| {
                f.value
                    .pointer("/realtimeInput/audio/data")
                    .and_then(Value::as_str)
            })
            .filter_map(|b64| {
                base64::Engine::decode(&base64::engine::general_purpose::STANDARD, b64).ok()
            })
            .map(|buf| buf.len())
            .sum();
        ensure!(
            audio_bytes == expected_bytes,
            "expected pre-roll flush of exact {expected_bytes} bytes for {pre_roll:?}, got {audio_bytes}"
        );

        let _ = LiveControl::<std::convert::Infallible>::Close;
    }
    Ok(())
}

#[test]
fn gemini_batch_rejects_malformed_preflights_overflow_and_drains_unsettled_on_transport_close()
-> Result<()> {
    use rig_core::live::{LiveInput, LiveLane, LiveMachine, LiveSocket};
    use rig_core::session::{Input, Machine, Tx};

    let _sites = BOUNDARY_SITES.blocking_read();
    // 1. Mixed malformed (missing id / missing name) + valid batch emits ONLY
    // the valid calls (never `call == ""`) and deduplicates repeated IDs.
    let mut m = GeminiLive::new(base_setup());
    let mut tx = Tx::<LiveSocket, LiveEvent<GeminiLiveEvent>>::default();
    let _ = m.step(
        Duration::ZERO,
        Input::Frame(LiveLane::Control, r#"{"setupComplete":{}}"#.into()),
        &mut tx,
    )?;
    while tx.take().is_some() {}

    let mixed_batch = json!({
        "toolCall": {
            "functionCalls": [
                {"name": "no_id", "args": {}},
                {"id": "no_name", "args": {}},
                {"id": "c_answer", "name": "ok_a", "args": {}},
                {"id": "c_answer", "name": "ok_a_dup", "args": {}},
                {"id": "c_cancel", "name": "ok_b", "args": {}},
                {"id": "c_wait", "name": "ok_c", "args": {}}
            ]
        }
    });
    let _ = m.step(
        Duration::ZERO,
        Input::Frame(LiveLane::Control, mixed_batch.to_string()),
        &mut tx,
    )?;
    let mut announced = Vec::new();
    while let Some(ev) = tx.take() {
        if let LiveEvent::ToolCall { call, .. } = ev {
            announced.push(call);
        }
    }
    ensure!(
        announced == vec!["c_answer", "c_cancel", "c_wait"],
        "expected only valid deduplicated calls, got {announced:?}"
    );

    // Answer c_answer and cancel c_cancel, then close the transport: the answer waited
    // for c_wait, and was never sent.
    let cmd = m.next_command_id();
    let _ = m.step(
        Duration::ZERO,
        Input::Command(LiveInput::Control(
            cmd,
            LiveControl::ToolResult {
                reply: 1,
                call: "c_answer".into(),
                output: "{}".into(),
            },
        )),
        &mut tx,
    )?;
    let _ = m.step(
        Duration::ZERO,
        Input::Frame(
            LiveLane::Control,
            r#"{"toolCallCancellation":{"ids":["c_cancel"]}}"#.into(),
        ),
        &mut tx,
    )?;
    let settled: Vec<_> = std::iter::from_fn(|| tx.take())
        .filter_map(|ev| match ev {
            LiveEvent::ToolCallEnded { reply, call, end } => Some((reply, call, end)),
            _ => None,
        })
        .collect();
    ensure!(
        matches!(settled.as_slice(), [(1, call, CallEnd::Closed { why: CallClosed::Withdrawn, unsent: false })] if call == "c_cancel"),
        "{settled:?}"
    );
    let _ = m.step(Duration::ZERO, Input::Closed(None), &mut tx)?;
    let mut failed = Vec::new();
    while let Some(ev) = tx.take() {
        if let LiveEvent::ToolCallEnded {
            call,
            end:
                CallEnd::Closed {
                    why: CallClosed::Session(_),
                    unsent,
                },
            ..
        } = ev
        {
            failed.push((call, unsent));
        }
    }
    let expected = [("c_answer".to_owned(), true), ("c_wait".to_owned(), false)];
    ensure!(
        failed == expected,
        "the held answer is told unsent: {failed:?}"
    );

    // 2. Oversized 33-call batch is rejected BEFORE opening a reply or mutating Replies.
    let mut overflow = GeminiLive::new(base_setup());
    let mut otx = Tx::<LiveSocket, LiveEvent<GeminiLiveEvent>>::default();
    let _ = overflow.step(
        Duration::ZERO,
        Input::Frame(LiveLane::Control, r#"{"setupComplete":{}}"#.into()),
        &mut otx,
    )?;
    while otx.take().is_some() {}
    let too_many: Vec<Value> = (0..33)
        .map(|i| json!({"id": format!("c_{i}"), "name": "f", "args": {}}))
        .collect();
    let res = overflow.step(
        Duration::ZERO,
        Input::Frame(
            LiveLane::Control,
            json!({"toolCall": {"functionCalls": too_many}}).to_string(),
        ),
        &mut otx,
    );
    ensure!(res.is_err(), "33-call batch must be rejected");
    ensure!(
        otx.take().is_none(),
        "rejected oversized batch must not emit ReplyStarted or partial ToolCall events"
    );
    Ok(())
}
