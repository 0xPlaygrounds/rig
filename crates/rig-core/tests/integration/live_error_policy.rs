//! Proof `P-L7`: Provider error classification under `ErrorPolicy`
//! (default GPT Live policy, custom survivable policy, and strict policy),
//! command correlation on `content_filter`, `param` preservation, and failing
//! every pending delegation before closing on `EndsSession`.

use std::ops::ControlFlow;
use std::time::Duration;

use anyhow::{Result, ensure};
use rig_core::link::socket::Sockets;
use rig_core::live::{
    CallClosed, CallEnd, ErrorClass, ErrorMatch, ErrorPolicy, LiveControl, LiveError, LiveEvent,
    LiveSetup,
};
use rig_core::providers::openai::OpenAIConfig;
use rig_core::providers::openai::gpt_live::{
    ContextChannel, GptLive, GptLiveControl, GptLiveEvent,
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
        // Use an ID-bearing context append for the correlated refusal.
        .expect(json!({"type": "session.thinking.append", "client_event_id": "c-1", "content": "hello"}))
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
                let ControlFlow::Continue(id) = session.native(
                    session_clock.now(),
                    GptLiveControl::Context {
                        channel: ContextChannel::Thinking,
                        text: "hello".into(),
                        about: None,
                    },
                )?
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
        LiveEvent::Native(GptLiveEvent::DecisionFailed {
            delegation: Some(d),
            error: LiveError::Provider {
                code: Some(c),
                class: ErrorClass::Survivable,
                ..
            },
        }) if d == "dlg_1" && c == "decision_failed"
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
                class: ErrorClass::Survivable,
                ..
            },
        } if *command == expected_cmd && c == "content_filter" && p == "item.content"
    )));
    // Session continued past all four survivable errors.
    ensure!(
        events
            .iter()
            .any(|ev| matches!(ev, LiveEvent::Said { text, .. } if text == "still alive"))
    );

    // 2. Unknown error `something_new` ends the session, fails BOTH pending
    // delegations and any pending command receipt FIRST, and initiates client
    // close (the fake does NOT close on its own).
    let fatal_script = Script::new()
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start"}))
        .send([
            json!({"type": "session.started", "session": {"id": "live_fatal", "model": "gpt-live-1"}}),
            json!({"type": "session.delegation.created", "delegation": {"id": "dlg_open_1", "target": "client"}}),
            json!({"type": "session.delegation.created", "delegation": {"id": "dlg_open_2", "target": "client"}}),
        ])
        .expect(json!({"type": "response.item.create", "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "pending"}]}}))
        .send([
            json!({"type": "error", "error": {"code": "something_new", "message": "fatal boom", "param": "session"}}),
        ]);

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
    let mut pending_cmd = None;
    loop {
        let turn =
            tokio::time::timeout(Duration::from_secs(5), session.turn(&session_clock)).await??;
        while let Some(ev) = session.event() {
            if matches!(ev, LiveEvent::ToolCall { ref call, .. } if call == "dlg_open_2")
                && pending_cmd.is_none()
            {
                let ControlFlow::Continue(id) =
                    session.control(session_clock.now(), LiveControl::Text("pending".into()))?
                else {
                    anyhow::bail!("session ended early");
                };
                pending_cmd = Some(id);
            }
            fatal_events.push(ev);
        }
        if matches!(turn, ControlFlow::Break(())) {
            break;
        }
    }
    session.close(&session_clock).await?;
    fake.finish().await?;

    let expected_pending = pending_cmd.ok_or_else(|| anyhow::anyhow!("missing pending_cmd"))?;
    let failed_pos_1 = fatal_events.iter().position(|ev| {
        matches!(
            ev,
            LiveEvent::ToolCallEnded {
                call,
                end: CallEnd::Closed {why: CallClosed::Session(LiveError::Provider {
                    code: Some(c),
                    class: ErrorClass::EndsSession,
                    ..
                }),unsent:false}, ..
            } if call == "dlg_open_1" && c == "something_new"
        )
    });
    let failed_pos_2 = fatal_events.iter().position(|ev| {
        matches!(
            ev,
            LiveEvent::ToolCallEnded {
                call,
                end: CallEnd::Closed {why: CallClosed::Session(LiveError::Provider {
                    code: Some(c),
                    class: ErrorClass::EndsSession,
                    ..
                }),unsent:false}, ..
            } if call == "dlg_open_2" && c == "something_new"
        )
    });
    let refused_pending_pos = fatal_events.iter().position(|ev| {
        matches!(
            ev,
            LiveEvent::Refused {
                command,
                error: LiveError::Provider {
                    code: Some(c),
                    class: ErrorClass::EndsSession,
                    ..
                },
            } if *command == expected_pending && c == "something_new"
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
        matches!(
            (failed_pos_1, failed_pos_2, refused_pending_pos, err_pos),
            (Some(f1), Some(f2), Some(r), Some(e)) if f1 < f2 && f2 < r && r < e
        ),
        "all pending delegations and receipts must fail before fatal error event: {fatal_events:?}"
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
    let policy = GptLive::default_error_policy().allow(ErrorMatch::code("something_new"));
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

#[test]
fn decision_failed_matches_exact_delegation_id_and_realtime_fails_unsettled_calls() -> Result<()> {
    use rig_core::live::{LiveInput, LiveLane, LiveMachine, LiveOptions, LiveSocket};
    use rig_core::providers::openai::realtime::Realtime;
    use rig_core::session::{Input, Machine, Tx};

    // 1. Prefix collision: dlg_1 queued before dlg_10; error naming dlg_10 must
    // retire ONLY dlg_10, leaving dlg_1 open for its tool result.
    let mut gpt = GptLive::new(setup());
    let mut tx = Tx::<LiveSocket, LiveEvent<GptLiveEvent>>::default();
    let _ = gpt.step(
        Duration::ZERO,
        Input::Frame(
            LiveLane::Control,
            r#"{"type":"session.started","session":{"id":"s","model":"gpt-live-1"}}"#.into(),
        ),
        &mut tx,
    )?;
    let _ = gpt.step(
        Duration::ZERO,
        Input::Frame(
            LiveLane::Control,
            r#"{"type":"session.delegation.created","delegation":{"id":"dlg_1","target":"client"}}"#
                .into(),
        ),
        &mut tx,
    )?;
    let _ = gpt.step(
        Duration::ZERO,
        Input::Frame(
            LiveLane::Control,
            r#"{"type":"session.delegation.created","delegation":{"id":"dlg_10","target":"client"}}"#
                .into(),
        ),
        &mut tx,
    )?;
    while tx.take().is_some() {}
    let _ = gpt.step(
        Duration::ZERO,
        Input::Frame(
            LiveLane::Control,
            r#"{"type":"error","error":{"code":"decision_failed","message":"delegation dlg_10 failed","param":"dlg_10"}}"#
                .into(),
        ),
        &mut tx,
    )?;
    let mut failed_ids = Vec::new();
    let mut withdrawn = Vec::new();
    while let Some(ev) = tx.take() {
        if let LiveEvent::ToolCallEnded {
            reply: 1,
            call,
            end:
                CallEnd::Closed {
                    why: CallClosed::Withdrawn,
                    unsent: false,
                },
        } = &ev
        {
            ensure!(
                failed_ids == ["dlg_10"],
                "native failure must precede terminal"
            );
            withdrawn.push(call.clone());
        }
        if let LiveEvent::Native(GptLiveEvent::DecisionFailed {
            delegation: Some(id),
            ..
        }) = ev
        {
            failed_ids.push(id);
        }
    }
    ensure!(
        failed_ids == ["dlg_10"] && withdrawn == ["dlg_10"],
        "expected only dlg_10 to fail, got {failed_ids:?}"
    );
    // dlg_1 must still accept its ToolResult without UnknownCall refusal.
    let cid = gpt.next_command_id();
    let _ = gpt.step(
        Duration::ZERO,
        Input::Command(LiveInput::Control(
            cid,
            LiveControl::ToolResult {
                reply: 1,
                call: "dlg_1".into(),
                output: "ok".into(),
            },
        )),
        &mut tx,
    )?;
    ensure!(
        matches!(tx.take(), Some(LiveEvent::ToolCallEnded {reply:1,call,end:CallEnd::Queued}) if call == "dlg_1")
            && tx.take().is_none(),
        "dlg_1 must remain answerable after dlg_10 failed"
    );

    // 2. Realtime with strict policy and two unsettled calls (one Waiting, one
    // Given awaiting reply end) emits ToolCallEnded for BOTH before Error.
    let mut rt = Realtime::<LiveSocket>::new(setup()).with_options(LiveOptions {
        error_policy: ErrorPolicy::strict(),
        ..LiveOptions::default()
    });
    let mut rtx = Tx::<LiveSocket, LiveEvent>::default();
    let _ = rt.step(
        Duration::ZERO,
        Input::Frame(
            LiveLane::Control,
            r#"{"type":"session.created","session":{"id":"rt","model":"gpt-realtime"}}"#.into(),
        ),
        &mut rtx,
    )?;
    let _ = rt.step(
        Duration::ZERO,
        Input::Frame(
            LiveLane::Control,
            r#"{"type":"session.updated","session":{"id":"rt","model":"gpt-realtime"}}"#.into(),
        ),
        &mut rtx,
    )?;
    let _ = rt.step(
        Duration::ZERO,
        Input::Frame(
            LiveLane::Control,
            r#"{"type":"response.created","response":{"id":"r1"}}"#.into(),
        ),
        &mut rtx,
    )?;
    let _ = rt.step(
        Duration::ZERO,
        Input::Frame(
            LiveLane::Control,
            r#"{"type":"response.function_call_arguments.done","response_id":"r1","call_id":"c_given","name":"f","arguments":"{}"}"#.into(),
        ),
        &mut rtx,
    )?;
    let _ = rt.step(
        Duration::ZERO,
        Input::Frame(
            LiveLane::Control,
            r#"{"type":"response.function_call_arguments.done","response_id":"r1","call_id":"c_wait","name":"f","arguments":"{}"}"#.into(),
        ),
        &mut rtx,
    )?;
    // Supply c_given while response r1 is still open -> stays Owed::Given.
    let rc = rt.next_command_id();
    let _ = rt.step(
        Duration::ZERO,
        Input::Command(LiveInput::Control(
            rc,
            LiveControl::ToolResult {
                reply: 1,
                call: "c_given".into(),
                output: "ans".into(),
            },
        )),
        &mut rtx,
    )?;
    while rtx.take().is_some() {}
    let _ = rt.step(
        Duration::ZERO,
        Input::Frame(
            LiveLane::Control,
            r#"{"type":"error","error":{"code":"fatal_rt","message":"boom"}}"#.into(),
        ),
        &mut rtx,
    )?;
    let mut rt_events = Vec::new();
    while let Some(ev) = rtx.take() {
        rt_events.push(ev);
    }
    let pos_given = rt_events
        .iter()
        .position(|ev| matches!(ev, LiveEvent::ToolCallEnded {call, end: CallEnd::Closed {why: CallClosed::Session(_), unsent: true}, ..} if call == "c_given"));
    let pos_wait = rt_events
        .iter()
        .position(|ev| matches!(ev, LiveEvent::ToolCallEnded {call, end: CallEnd::Closed {why: CallClosed::Session(_), unsent: false}, ..} if call == "c_wait"));
    let pos_err = rt_events
        .iter()
        .position(|ev| matches!(ev, LiveEvent::Error(LiveError::Provider { .. })));
    ensure!(
        matches!((pos_given, pos_wait, pos_err), (Some(g), Some(w), Some(e)) if g < e && w < e),
        "Realtime must fail both Given and Waiting calls before fatal Error: {rt_events:?}"
    );

    // 3. Realtime transport close drains ONLY unsettled calls (not settled/cancelled),
    // and never double-emits on a subsequent close.
    let mut rt_close = Realtime::<LiveSocket>::new(setup());
    let mut c_tx = Tx::<LiveSocket, LiveEvent>::default();
    for frame in [
        r#"{"type":"session.created","session":{"id":"rt2","model":"gpt-realtime"}}"#,
        r#"{"type":"session.updated","session":{"id":"rt2","model":"gpt-realtime"}}"#,
        r#"{"type":"response.created","response":{"id":"r1"}}"#,
        r#"{"type":"response.function_call_arguments.done","response_id":"r1","call_id":"c_done","name":"f","arguments":"{}"}"#,
        r#"{"type":"response.function_call_arguments.done","response_id":"r1","call_id":"c_pending","name":"f","arguments":"{}"}"#,
        r#"{"type":"response.done","response":{"id":"r1","status":"completed"}}"#,
    ] {
        let _ = rt_close.step(
            Duration::ZERO,
            Input::Frame(LiveLane::Control, frame.into()),
            &mut c_tx,
        )?;
    }
    // Settle c_done immediately (response r1 already ended -> Done).
    let done_cmd = rt_close.next_command_id();
    let _ = rt_close.step(
        Duration::ZERO,
        Input::Command(LiveInput::Control(
            done_cmd,
            LiveControl::ToolResult {
                reply: 1,
                call: "c_done".into(),
                output: "ok".into(),
            },
        )),
        &mut c_tx,
    )?;
    while c_tx.take().is_some() {}
    let _ = rt_close.step(Duration::ZERO, Input::Closed(None), &mut c_tx)?;
    let mut close_failed = Vec::new();
    while let Some(ev) = c_tx.take() {
        if let LiveEvent::ToolCallEnded {
            call,
            end:
                CallEnd::Closed {
                    why: CallClosed::Session(_),
                    ..
                },
            ..
        } = ev
        {
            close_failed.push(call);
        }
    }
    ensure!(
        close_failed == vec!["c_pending"],
        "Realtime transport close must fail only unsettled call c_pending: {close_failed:?}"
    );
    Ok(())
}
