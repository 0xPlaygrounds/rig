//! Proof `P-L7`: Provider error classification under `ErrorPolicy`
//! (default GPT Live policy, custom survivable policy, and strict policy),
//! command correlation on `content_filter`, `param` preservation, and failing
//! every pending delegation before closing on `EndsSession`.

use std::ops::ControlFlow;
use std::time::Duration;

use anyhow::{Result, ensure};
use rig_core::link::socket::Sockets;
use rig_core::live::{
    ErrorClass, ErrorMatch, ErrorPolicy, LiveControl, LiveError, LiveEvent, LiveSetup,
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

fn setup() -> LiveSetup {
    LiveSetup {
        model: "gpt-live-1".into(),
        instructions: "Be brief.".into(),
        ..LiveSetup::default()
    }
}

#[tokio::test]
async fn default_gpt_live_policy_survives_four_classes_and_ends_on_unknown() -> Result<()> {
    // 1. All four survivable error classes keep the session alive and carry param/command.
    let script = Script::new()
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start"}))
        .send([
            json!({"type": "session.started", "session": {"id": "live_err", "model": "gpt-live-1"}}),
            // Pending delegation that will be named by decision_failed.
            json!({"type": "session.delegation.created", "delegation": {"id": "dlg_1", "target": "client"}}),
            // Case 1: input_audio_rate_limit_exceeded
            json!({"type": "error", "error": {"code": "input_audio_rate_limit_exceeded", "message": "slow down"}}),
            // Case 2: decision_failed naming pending delegation dlg_1
            json!({"type": "error", "error": {"code": "decision_failed", "message": "delegation dlg_1 failed", "param": "dlg_1"}}),
            // Case 3: invalid_value size refusal
            json!({"type": "error", "error": {"code": "invalid_value", "message": "Input exceeds maximum of 500 tokens", "param": "content"}}),
        ])
        // Client sends a text command; server refuses it with content_filter naming c-1.
        .expect(json!({"type": "response.item.create", "client_event_id": "c-1"}))
        .send([
            // Case 4: content_filter naming append c-1
            json!({
                "type": "error",
                "client_event_id": "c-1",
                "error": {"code": "content_filter", "message": "blocked by moderation", "param": "item.content"}
            }),
            // Prove the session is still alive by emitting a transcript delta!
            json!({"type": "session.output_transcript.delta", "delta": "still alive"}),
        ])
        .expect(json!({"type": "session.close"}))
        .send([json!({"type": "session.closed", "reason": "done"})])
        .close(1000, "");

    let clock = Clock::new();
    let fake = Fake::start(Protocol::GptLive, script, &clock).await?;
    let session_clock = FakeClock(clock);
    let config = OpenAIConfig::new("sk-test").with_base_url(format!("{}/v1", fake.http_url()));
    let mut session = LinkSession::open(
        GptLive::new(setup()),
        &Sockets::new(TungsteniteClient::new()),
        config.live_socket()?,
    );

    let mut events = Vec::new();
    let mut cmd_id = None;
    let mut closed = false;
    loop {
        let turn =
            tokio::time::timeout(Duration::from_secs(5), session.turn(&session_clock)).await??;
        while let Some(ev) = session.event() {
            if matches!(
                ev,
                LiveEvent::Error(LiveError::Provider {
                    code: Some(ref c),
                    ..
                }) if c == "invalid_value"
            ) && cmd_id.is_none()
            {
                let ControlFlow::Continue(id) =
                    session.control(session_clock.now(), LiveControl::Text("hello".into()))?
                else {
                    anyhow::bail!("session ended unexpectedly before content_filter");
                };
                cmd_id = Some(id);
            }
            if matches!(ev, LiveEvent::Said { ref text, .. } if text == "still alive") && !closed {
                closed = true;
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

    let expected_cmd = cmd_id.ok_or_else(|| anyhow::anyhow!("command never sent"))?;

    // Check Case 1: rate limit survivable.
    ensure!(events.iter().any(|ev| matches!(
        ev,
        LiveEvent::Error(LiveError::Provider {
            code: Some(c),
            class: ErrorClass::Survivable,
            ..
        }) if c == "input_audio_rate_limit_exceeded"
    )));
    // Check Case 2: decision_failed fails delegation dlg_1 and is survivable.
    ensure!(events.iter().any(|ev| matches!(
        ev,
        LiveEvent::DecisionFailed {
            delegation: Some(d),
            error: LiveError::Provider {
                code: Some(c),
                class: ErrorClass::Survivable,
                ..
            },
        } if d == "dlg_1" && c == "decision_failed"
    )));
    // Check Case 3: invalid_value size refusal carries param = Some("content") and is survivable.
    ensure!(events.iter().any(|ev| matches!(
        ev,
        LiveEvent::Error(LiveError::Provider {
            code: Some(c),
            param: Some(p),
            class: ErrorClass::Survivable,
            ..
        }) if c == "invalid_value" && p == "content"
    )));
    // Check Case 4: content_filter correlates to command and carries param.
    ensure!(events.iter().any(|ev| matches!(
        ev,
        LiveEvent::Refused {
            command,
            error: LiveError::Provider {
                code: Some(c),
                param: Some(p),
                command: Some(err_cmd),
                class: ErrorClass::Survivable,
                ..
            },
        } if *command == expected_cmd && *err_cmd == expected_cmd && c == "content_filter" && p == "item.content"
    )));
    // Session continued past all four survivable errors.
    ensure!(
        events
            .iter()
            .any(|ev| matches!(ev, LiveEvent::Said { text, .. } if text == "still alive"))
    );

    // 2. Unknown error `something_new` ends the session and fails every pending delegation FIRST.
    let fatal_script = Script::new()
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start"}))
        .send([
            json!({"type": "session.started", "session": {"id": "live_fatal", "model": "gpt-live-1"}}),
            json!({"type": "session.delegation.created", "delegation": {"id": "dlg_open", "target": "client"}}),
            json!({"type": "error", "error": {"code": "something_new", "message": "fatal boom", "param": "session"}}),
        ])
        .close(1000, "");

    let clock = Clock::new();
    let fake = Fake::start(Protocol::GptLive, fatal_script, &clock).await?;
    let session_clock = FakeClock(clock);
    let config = OpenAIConfig::new("sk-test").with_base_url(format!("{}/v1", fake.http_url()));
    let mut session = LinkSession::open(
        GptLive::new(setup()),
        &Sockets::new(TungsteniteClient::new()),
        config.live_socket()?,
    );
    let mut fatal_events = Vec::new();
    loop {
        let turn =
            tokio::time::timeout(Duration::from_secs(5), session.turn(&session_clock)).await??;
        while let Some(ev) = session.event() {
            fatal_events.push(ev);
        }
        if matches!(turn, ControlFlow::Break(())) {
            break;
        }
    }
    session.close(&session_clock).await?;
    fake.finish().await?;

    let failed_pos = fatal_events.iter().position(|ev| {
        matches!(
            ev,
            LiveEvent::DecisionFailed {
                delegation: Some(d),
                error: LiveError::Provider {
                    code: Some(c),
                    class: ErrorClass::EndsSession,
                    ..
                },
            } if d == "dlg_open" && c == "something_new"
        )
    });
    let err_pos = fatal_events.iter().position(|ev| {
        matches!(
            ev,
            LiveEvent::Error(LiveError::Provider {
                code: Some(c),
                param: Some(p),
                class: ErrorClass::EndsSession,
                ..
            }) if c == "something_new" && p == "session"
        )
    });
    ensure!(
        matches!((failed_pos, err_pos), (Some(f), Some(e)) if f < e),
        "pending delegation must fail before fatal error event: {fatal_events:?}"
    );
    Ok(())
}

#[tokio::test]
async fn custom_and_strict_error_policies_override_defaults() -> Result<()> {
    // 1. Custom policy that also survives `something_new` keeps the session open.
    let allow_script = Script::new()
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start"}))
        .send([
            json!({"type": "session.started", "session": {"id": "live_custom", "model": "gpt-live-1"}}),
            json!({"type": "error", "error": {"code": "something_new", "message": "allowed now"}}),
            json!({"type": "session.output_transcript.delta", "delta": "survived"}),
        ])
        .expect(json!({"type": "session.close"}))
        .send([json!({"type": "session.closed", "reason": "done"})])
        .close(1000, "");

    let clock = Clock::new();
    let fake = Fake::start(Protocol::GptLive, allow_script, &clock).await?;
    let session_clock = FakeClock(clock);
    let config = OpenAIConfig::new("sk-test").with_base_url(format!("{}/v1", fake.http_url()));
    let policy = ErrorPolicy::gpt_live().allow(ErrorMatch::code("something_new"));
    let mut session = LinkSession::open(
        GptLive::new(setup()).with_error_policy(policy),
        &Sockets::new(TungsteniteClient::new()),
        config.live_socket()?,
    );
    let mut events = Vec::new();
    let mut closed = false;
    loop {
        let turn =
            tokio::time::timeout(Duration::from_secs(5), session.turn(&session_clock)).await??;
        while let Some(ev) = session.event() {
            if matches!(ev, LiveEvent::Said { ref text, .. } if text == "survived") && !closed {
                closed = true;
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
    ensure!(events.iter().any(|ev| matches!(
        ev,
        LiveEvent::Error(LiveError::Provider {
            code: Some(c),
            class: ErrorClass::Survivable,
            ..
        }) if c == "something_new"
    )));
    ensure!(
        events
            .iter()
            .any(|ev| matches!(ev, LiveEvent::Said { text, .. } if text == "survived"))
    );

    // 2. Strict policy survives nothing: even input_audio_rate_limit_exceeded ends the session.
    let strict_script = Script::new()
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start"}))
        .send([
            json!({"type": "session.started", "session": {"id": "live_strict", "model": "gpt-live-1"}}),
            json!({"type": "error", "error": {"code": "input_audio_rate_limit_exceeded", "message": "rate"}}),
        ])
        .close(1000, "");

    let clock = Clock::new();
    let fake = Fake::start(Protocol::GptLive, strict_script, &clock).await?;
    let session_clock = FakeClock(clock);
    let config = OpenAIConfig::new("sk-test").with_base_url(format!("{}/v1", fake.http_url()));
    let mut session = LinkSession::open(
        GptLive::new(setup()).with_error_policy(ErrorPolicy::strict()),
        &Sockets::new(TungsteniteClient::new()),
        config.live_socket()?,
    );
    let mut strict_events = Vec::new();
    loop {
        let turn =
            tokio::time::timeout(Duration::from_secs(5), session.turn(&session_clock)).await??;
        while let Some(ev) = session.event() {
            strict_events.push(ev);
        }
        if matches!(turn, ControlFlow::Break(())) {
            break;
        }
    }
    session.close(&session_clock).await?;
    fake.finish().await?;
    ensure!(strict_events.iter().any(|ev| matches!(
        ev,
        LiveEvent::Error(LiveError::Provider {
            code: Some(c),
            class: ErrorClass::EndsSession,
            ..
        }) if c == "input_audio_rate_limit_exceeded"
    )));
    Ok(())
}
