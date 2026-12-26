//! Native Decisions delegation lifecycle, single-delegation `decision_failed`
//! isolation, fatal close / socket close draining all pending delegations
//! before ending, and provider-triggered decisions carrying `trigger` and
//! `source`.

use std::ops::ControlFlow;
use std::time::Duration;

use anyhow::{Result, ensure};
use rig_core::decision::{Answer, ChoiceValue};
use rig_core::link::socket::Sockets;
use rig_core::live::{ErrorClass, LiveControl, LiveError, LiveEvent, LiveSetup};
use rig_core::providers::openai::OpenAIConfig;
use rig_core::providers::openai::gpt_live::{
    DecisionSource, DelegationTarget, GptLive, GptLiveEvent,
};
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

fn setup() -> LiveSetup {
    LiveSetup {
        model: "gpt-live-1".into(),
        instructions: "Be brief.".into(),
        ..LiveSetup::default()
    }
}

/// Script 1: two Decisions delegations `d1` and `d2` are pending; the server
/// sends `decision_failed` naming `d1` in its message. Only `d1` fails, the
/// session stays open, and `d2`'s `Decided` arrives cleanly afterward.
#[tokio::test]
async fn decision_failed_fails_only_named_delegation_and_keeps_session_open() -> Result<()> {
    let script = Script::new()
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start"}))
        .send([
            json!({"type": "session.started", "session": {"id": "live_dec_1", "model": "gpt-live-1"}}),
            json!({"type": "session.delegation.created", "delegation": {"id": "d1", "target": "decisions"}}),
            json!({"type": "session.delegation.created", "delegation": {"id": "d2", "target": "decisions"}}),
            json!({
                "type": "error",
                "error": {
                    "code": "decision_failed",
                    "message": "native decision for d1 timed out"
                }
            }),
            json!({
                "type": "decision.event",
                "delegation_id": "d2",
                "event": {
                    "type": "decision.completed",
                    "model": "gpt-6-luna",
                    "answers": [
                        {
                            "type": "choice",
                            "name": "helper",
                            "choice": "HEAVY",
                            "confidence": 0.92,
                            "distribution": {"LIGHT": 0.08, "HEAVY": 0.92}
                        }
                    ]
                }
            }),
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
    let mut closed = false;
    loop {
        let turn =
            tokio::time::timeout(Duration::from_secs(5), session.turn(&session_clock)).await??;
        while let Some(ev) = session.event() {
            if matches!(ev, LiveEvent::Native(GptLiveEvent::Decided { .. })) && !closed {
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

    // Both delegations were announced with target Decisions.
    let delegated_ids: Vec<&str> = events
        .iter()
        .filter_map(|ev| match ev {
            LiveEvent::Native(GptLiveEvent::Delegated {
                delegation,
                target: DelegationTarget::Decisions,
                ..
            }) => Some(delegation.as_str()),
            _ => None,
        })
        .collect();
    ensure!(delegated_ids == ["d1", "d2"], "got {delegated_ids:?}");

    // Only d1 got DecisionFailed across the entire session (never d2, never on close).
    let failed_ids: Vec<Option<&str>> = events
        .iter()
        .filter_map(|ev| match ev {
            LiveEvent::Native(GptLiveEvent::DecisionFailed { delegation, .. }) => {
                Some(delegation.as_deref())
            }
            _ => None,
        })
        .collect();
    ensure!(failed_ids == [Some("d1")], "got {failed_ids:?}");
    ensure!(events.iter().any(|ev| matches!(
        ev,
        LiveEvent::Native(GptLiveEvent::DecisionFailed {
            delegation: Some(id),
            error: LiveError::Provider {
                code: Some(code),
                class: ErrorClass::Survivable,
                ..
            },
        }) if id == "d1" && code == "decision_failed"
    )));

    // d2 arrived via Decided with its choice, confidence, and distribution.
    let decided = events.iter().find_map(|ev| match ev {
        LiveEvent::Native(GptLiveEvent::Decided {
            delegation,
            trigger,
            source,
            decision,
        }) => Some((delegation, trigger, source, decision)),
        _ => None,
    });
    let Some((delegation, trigger, source, decision)) = decided else {
        anyhow::bail!("expected LiveEvent::Decided for d2");
    };
    ensure!(delegation.as_deref() == Some("d2"));
    ensure!(trigger.is_none());
    ensure!(source.is_none());
    ensure!(decision.model.as_deref() == Some("gpt-6-luna"));
    ensure!(decision.answers.len() == 1);
    match decision.answers.first() {
        Some(Answer::Choice {
            name,
            choice: ChoiceValue::String(label),
            confidence: Some(conf),
            distribution: Some(dist),
            ..
        }) => {
            ensure!(name.as_deref() == Some("helper"));
            ensure!(label == "HEAVY");
            ensure!((0.0..=1.0).contains(conf));
            let sum: f64 = dist.values().sum();
            ensure!((sum - 1.0).abs() <= 0.01, "distribution sum={sum}");
        }
        other => anyhow::bail!("unexpected answer: {other:?}"),
    }

    Ok(())
}

/// Script 2a & 2b: two Decisions delegations `d1` and `d2` are pending when
/// the server ends the session (`session.closed`) or drops the socket. Every
/// pending delegation gets `DecisionFailed` before `Ended` / session close.
#[tokio::test]
async fn pending_decisions_all_fail_before_ended_on_session_or_socket_close() -> Result<()> {
    // 2a: server sends `session.closed` while both d1 and d2 are pending.
    let close_script = Script::new()
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start"}))
        .send([
            json!({"type": "session.started", "session": {"id": "live_dec_2a", "model": "gpt-live-1"}}),
            json!({"type": "session.delegation.created", "delegation": {"id": "d1", "target": "decisions"}}),
            json!({"type": "session.delegation.created", "delegation": {"id": "d2", "target": "decisions"}}),
            json!({"type": "session.closed", "reason": "server_shutdown"}),
        ])
        .close(1000, "");

    let clock = Clock::new();
    let fake = Fake::start(Protocol::GptLive, close_script, &clock).await?;
    let session_clock = FakeClock(clock);
    let config = OpenAIConfig::new("sk-test").with_base_url(format!("{}/v1", fake.http_url()));
    let mut session = LinkSession::open(
        GptLive::new(setup()),
        &Sockets::new(TungsteniteClient::new()),
        config.live_socket()?,
    );

    let mut events = Vec::new();
    loop {
        let turn =
            tokio::time::timeout(Duration::from_secs(5), session.turn(&session_clock)).await??;
        while let Some(ev) = session.event() {
            events.push(ev);
        }
        if matches!(turn, ControlFlow::Break(())) {
            break;
        }
    }
    session.close(&session_clock).await?;
    fake.finish().await?;

    let d1_idx = events
        .iter()
        .position(
            |ev| matches!(ev, LiveEvent::Native(GptLiveEvent::DecisionFailed { delegation: Some(d), .. }) if d == "d1"),
        )
        .ok_or_else(|| anyhow::anyhow!("missing DecisionFailed for d1"))?;
    let d2_idx = events
        .iter()
        .position(
            |ev| matches!(ev, LiveEvent::Native(GptLiveEvent::DecisionFailed { delegation: Some(d), .. }) if d == "d2"),
        )
        .ok_or_else(|| anyhow::anyhow!("missing DecisionFailed for d2"))?;
    let ended_idx = events
        .iter()
        .position(|ev| matches!(ev, LiveEvent::Ended(r) if r == "server_shutdown"))
        .ok_or_else(|| anyhow::anyhow!("missing Ended"))?;
    ensure!(d1_idx < ended_idx && d2_idx < ended_idx);

    // 2b: server closes the WebSocket abruptly while d1 and d2 are pending.
    let drop_script = Script::new()
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start"}))
        .send([
            json!({"type": "session.started", "session": {"id": "live_dec_2b", "model": "gpt-live-1"}}),
            json!({"type": "session.delegation.created", "delegation": {"id": "d1", "target": "decisions"}}),
            json!({"type": "session.delegation.created", "delegation": {"id": "d2", "target": "decisions"}}),
        ])
        .close(1011, "unexpected_drop");

    let clock = Clock::new();
    let fake = Fake::start(Protocol::GptLive, drop_script, &clock).await?;
    let session_clock = FakeClock(clock);
    let config = OpenAIConfig::new("sk-test").with_base_url(format!("{}/v1", fake.http_url()));
    let mut session = LinkSession::open(
        GptLive::new(setup()),
        &Sockets::new(TungsteniteClient::new()),
        config.live_socket()?,
    );

    let mut drop_events = Vec::new();
    loop {
        let turn =
            tokio::time::timeout(Duration::from_secs(5), session.turn(&session_clock)).await??;
        while let Some(ev) = session.event() {
            drop_events.push(ev);
        }
        if matches!(turn, ControlFlow::Break(())) {
            break;
        }
    }
    session.close(&session_clock).await?;
    fake.finish().await?;

    let d1_drop = drop_events
        .iter()
        .position(
            |ev| matches!(ev, LiveEvent::Native(GptLiveEvent::DecisionFailed { delegation: Some(d), .. }) if d == "d1"),
        )
        .ok_or_else(|| anyhow::anyhow!("missing DecisionFailed for d1 on socket close"))?;
    let d2_drop = drop_events
        .iter()
        .position(
            |ev| matches!(ev, LiveEvent::Native(GptLiveEvent::DecisionFailed { delegation: Some(d), .. }) if d == "d2"),
        )
        .ok_or_else(|| anyhow::anyhow!("missing DecisionFailed for d2 on socket close"))?;
    let closed_err = drop_events
        .iter()
        .position(|ev| matches!(ev, LiveEvent::Error(LiveError::Closed { code: 1011, .. })))
        .ok_or_else(|| anyhow::anyhow!("missing Closed(1011) error"))?;
    ensure!(d1_drop < closed_err && d2_drop < closed_err);

    Ok(())
}

/// Script 3: a provider-triggered `decision.event` with no `delegation_id`,
/// carrying `trigger_id` and `source_event_type: "input"`.
#[tokio::test]
async fn provider_started_decision_preserves_trigger_and_input_source() -> Result<()> {
    let script = Script::new()
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start"}))
        .send([
            json!({"type": "session.started", "session": {"id": "live_dec_3", "model": "gpt-live-1"}}),
            json!({
                "type": "decision.event",
                "trigger_id": "trig_42",
                "source_event_type": "input",
                "source_event_id": "evt_in_9",
                "answers": [
                    {
                        "type": "predicate",
                        "name": "wants_save",
                        "probability": 0.88
                    }
                ]
            }),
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
    let mut closed = false;
    loop {
        let turn =
            tokio::time::timeout(Duration::from_secs(5), session.turn(&session_clock)).await??;
        while let Some(ev) = session.event() {
            if matches!(ev, LiveEvent::Native(GptLiveEvent::Decided { .. })) && !closed {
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

    let matched = events.iter().any(|ev| {
        matches!(
            ev,
            LiveEvent::Native(GptLiveEvent::Decided {
                delegation: None,
                trigger: Some(trigger),
                source: Some(DecisionSource::InputTranscript { event }),
                decision,
            }) if trigger == "trig_42"
                && event == "evt_in_9"
                && matches!(
                    decision.answers.first(),
                    Some(Answer::Predicate { name: Some(n), probability, .. })
                        if n == "wants_save" && (*probability - 0.88).abs() < 1e-6
                )
        )
    });
    ensure!(
        matched,
        "expected provider-started Decided event; got {events:?}"
    );
    Ok(())
}
