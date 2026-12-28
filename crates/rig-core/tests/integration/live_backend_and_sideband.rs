//! Integration tests for GPT Live Responses backend delegation (`response.event`
//! -> `LiveEvent::Native(GptLiveEvent::Backend)` + `LiveEvent::ToolCall`,
//! `ToolResult` via `response.item.create` without `delegation_id`,
//! `BackendItem`, `RunBackend`, and holding the delegation open across tool
//! rounds) AND `GptLive::sideband` + `OpenAIConfig::live_sideband`.

use std::ops::ControlFlow;
use std::time::Duration;

use anyhow::{Result, ensure};
use bytes::Bytes;
use rig_core::completion::ToolDefinition;
use rig_core::link::socket::Sockets;
use rig_core::live::{
    AudioFormat, LiveControl, LiveError, LiveEvent, LiveMedia, LiveSetup, ReplyBoundary,
    ReplyEndReason,
};
use rig_core::message::ToolName;
use rig_core::providers::openai::OpenAIConfig;
use rig_core::providers::openai::gpt_live::{
    BackendEvent, ContextChannel, Delegation, DelegationTarget, GptLive, GptLiveControl,
    GptLiveEvent, ResponsesBackend,
};
use rig_core::session::{Clock as SessionClock, LinkSession};
use rig_http::tungstenite::TungsteniteClient;
use rig_live_fakes::{Clock, Fake, Protocol, Script};
use serde_json::{Value, json};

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

fn call_reply(events: &[LiveEvent<GptLiveEvent>], id: &str) -> Result<u64> {
    events
        .iter()
        .find_map(|event| match event {
            LiveEvent::ToolCall { reply, call, .. } if call == id => Some(*reply),
            _ => None,
        })
        .ok_or_else(|| anyhow::anyhow!("missing tool call {id}"))
}

#[tokio::test]
async fn responses_backend_tool_round_routes_via_response_item_create_without_delegation_id()
-> Result<()> {
    let silence_1200ms = base64::Engine::encode(
        &base64::engine::general_purpose::STANDARD,
        vec![0_u8; AudioFormat::PCM_24K.bytes_for(Duration::from_millis(1200))],
    );
    let sound_100ms = base64::Engine::encode(
        &base64::engine::general_purpose::STANDARD,
        vec![0x7f_u8; AudioFormat::PCM_24K.bytes_for(Duration::from_millis(100))],
    );

    let script = Script::new()
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start"}))
        .send([
            json!({
                "type": "session.started",
                "session": {"id": "live_resp", "model": "gpt-live-1.1"}
            }),
            json!({"type": "session.output_audio.delta", "delta": sound_100ms}),
            json!({
                "type": "session.delegation.created",
                "delegation": {
                    "id": "del_resp_1",
                    "target": "responses",
                    "response_id": "resp_1"
                }
            }),
            json!({
                "type": "response.event",
                "delegation_id": "del_resp_1",
                "event": {
                    "type": "response.created",
                    "response": {"id": "resp_1", "status": "in_progress"}
                }
            }),
            json!({
                "type": "response.event",
                "delegation_id": "del_resp_1",
                "event": {
                    "type": "response.output_item.done",
                    "item": {
                        "type": "function_call",
                        "call_id": "fc_save_1",
                        "name": "save_answer",
                        "arguments": "{\"field\":\"full_name\",\"value\":\"Sam Rivera\"}"
                    }
                }
            }),
            // First response completes while tool call is still awaiting result:
            // delegation MUST stay open and hold the reply across silence!
            json!({
                "type": "response.event",
                "delegation_id": "del_resp_1",
                "event": {
                    "type": "response.completed",
                    "response": {"id": "resp_1", "status": "completed"}
                }
            }),
            json!({"type": "session.output_audio.delta", "delta": silence_1200ms}),
        ])
        // ToolResult MUST be sent as `response.item.create` (NOT commentary!)
        .expect(json!({
            "type": "response.item.create",
            "event_id":"c-1",
            "item": {
                "type": "function_call_output",
                "call_id": "fc_save_1",
                "output": "{\"saved\":true}"
            }
        }))
        .send([json!({
            "type": "response.item.created"
        })])
        // RunBackend MUST send `response.create`
        .expect(json!({
            "type": "response.create",
            "event_id": "c-2"
        }))
        .send([
            json!({
                "type": "response.event",
                "delegation_id": "del_resp_1",
                "client_event_id": "c-2",
                "event": {
                    "type": "response.created",
                    "response": {"id": "resp_2", "status": "in_progress"}
                }
            }),
            json!({
                "type": "response.event",
                "delegation_id": "del_resp_1",
                "event": {
                    "type": "response.output_text.delta",
                    "response_id": "resp_2",
                    "delta": "Saved Sam Rivera."
                }
            }),
            json!({
                "type": "response.event",
                "delegation_id": "del_resp_1",
                "event": {
                    "type": "response.completed",
                    "response": {"id": "resp_2", "status": "completed"}
                }
            }),
        ])
        .expect(json!({"type": "session.close"}))
        .send([json!({"type": "session.closed", "reason": "done"})])
        .close(1000, "");

    let clock = FakeClock(Clock::new());
    let fake = Fake::start(Protocol::GptLive, script, &clock.0).await?;
    let cfg = OpenAIConfig::new("sk-test").with_base_url(format!("{}/v1", fake.http_url()));
    let sockets = Sockets::new(TungsteniteClient::new());

    let tool = ToolDefinition {
        name: ToolName::new("save_answer")?,
        description: "Save a form answer".into(),
        parameters: json!({
            "type": "object",
            "properties": {
                "field": {"type": "string"},
                "value": {"type": "string"}
            },
            "required": ["field", "value"]
        }),
        annotations: Default::default(),
        strict: None,
        provenance: None,
    };
    let setup = LiveSetup {
        model: "gpt-live-1.1".into(),
        instructions: "Collect form answers.".into(),
        ..LiveSetup::default()
    };
    let machine = GptLive::new(setup)
        .with_delegation(Delegation::Responses(Box::new(ResponsesBackend {
            model: "gpt-6.2-sol".into(),
            tools: vec![tool],
            ..ResponsesBackend::default()
        })))
        .with_reply_boundary(ReplyBoundary {
            hold_for_backend: true,
            ..ReplyBoundary::default()
        });
    rig_core::live::LiveMachine::validate_setup(&machine)?;
    let mut session = LinkSession::open(machine, &sockets, cfg.live_socket()?);

    // Drive until we receive the backend tool call and the 1.2 s silence frame.
    let mut events = Vec::new();
    let mut saw_tool_call = false;
    let mut saw_first_completed = false;
    while !(saw_tool_call && saw_first_completed) {
        let _ = session.turn(&clock).await?;
        while let Some(ev) = session.event() {
            if matches!(ev, LiveEvent::ToolCall { ref call, .. } if call == "fc_save_1") {
                saw_tool_call = true;
            }
            if matches!(
                ev,
                LiveEvent::Native(GptLiveEvent::Backend {
                    event: BackendEvent::Lifecycle { ref kind, .. },
                    ..
                }) if kind == "response.completed"
            ) {
                saw_first_completed = true;
            }
            events.push(ev);
        }
    }
    // Consume the trailing silence frame and verify reply is STILL HELD open!
    let _ = session.turn(&clock).await?;
    while let Some(ev) = session.event() {
        events.push(ev);
    }
    ensure!(
        !events
            .iter()
            .any(|ev| matches!(ev, LiveEvent::ReplyEnded { .. })),
        "delegation and reply must stay open until tool result + resumed response completes: {events:?}"
    );

    // Send ToolResult + RunBackend.
    let ControlFlow::Continue(tool_cmd) = session.control(
        clock.now(),
        LiveControl::ToolResult {
            reply: call_reply(&events, "fc_save_1")?,
            call: "fc_save_1".into(),
            output: "{\"saved\":true}".into(),
        },
    )?
    else {
        anyhow::bail!("session closed early");
    };
    let ControlFlow::Continue(run_cmd) = session.native(clock.now(), GptLiveControl::RunBackend)?
    else {
        anyhow::bail!("session closed early");
    };

    let mut saw_reply_ended = false;
    let mut saw_tool_ack = false;
    let mut saw_run_ack = false;
    let mut saw_text_delta = false;
    while !saw_reply_ended {
        let _ = session.turn(&clock).await?;
        while let Some(ev) = session.event() {
            match &ev {
                LiveEvent::Accepted { command, .. } if *command == tool_cmd => saw_tool_ack = true,
                LiveEvent::Accepted { command, .. } if *command == run_cmd => saw_run_ack = true,
                LiveEvent::Native(GptLiveEvent::Backend {
                    delegation,
                    event: BackendEvent::TextDelta(delta),
                    ..
                }) if delegation.as_deref() == Some("del_resp_1")
                    && delta == "Saved Sam Rivera." =>
                {
                    saw_text_delta = true;
                }
                LiveEvent::ReplyEnded {
                    why: ReplyEndReason::Backend,
                    ..
                } => saw_reply_ended = true,
                _ => {}
            }
            events.push(ev);
        }
    }

    ensure!(!saw_tool_ack, "an untagged item must not settle a command");
    ensure!(saw_run_ack, "expected receipt for response.create");
    ensure!(saw_text_delta, "expected BackendEvent::TextDelta");
    ensure!(events.iter().any(|ev| matches!(
        ev,
        LiveEvent::Native(GptLiveEvent::Delegated {
            delegation,
            target: DelegationTarget::Responses,
            ..
        }) if delegation == "del_resp_1"
    )));

    let _ = session.control(clock.now(), LiveControl::Close)?;
    while matches!(session.turn(&clock).await?, ControlFlow::Continue(())) {
        while session.event().is_some() {}
    }

    let recorded = fake.finish().await?;
    // Verify the outbound `response.item.create` frame has NO `delegation_id` key!
    let item_create = recorded
        .iter()
        .find(|f| f.value.get("type").and_then(Value::as_str) == Some("response.item.create"))
        .ok_or_else(|| anyhow::anyhow!("missing recorded response.item.create"))?;
    ensure!(item_create.value.get("client_event_id").is_none());
    ensure!(
        item_create.value.get("delegation_id").is_none(),
        "response.item.create must NOT carry delegation_id: {}",
        item_create.value
    );
    ensure!(
        !recorded
            .iter()
            .any(|f| f.value.get("type").and_then(Value::as_str)
                == Some("session.commentary.append")),
        "Responses delegation ToolResult must not be sent as commentary"
    );

    Ok(())
}

#[tokio::test]
async fn gpt_live_sideband_sends_no_startup_refuses_audio_steers_controls_and_drop_does_not_close()
-> Result<()> {
    let script = Script::new()
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions/live_42/attach"}))
        .expect(json!({
            "type": "session.update",
            "event_id": "sb-1",
            "session": {}
        }))
        .send([json!({
            "type": "session.updated",
            "client_event_id": "sb-1",
            "session": {"id": "live_42", "model": "gpt-live-1.1", "status": "active"}
        })])
        .expect(json!({
            "type": "session.thinking.append",
            "event_id": "sb-2",
            "delegation_id": null,
            "content": "Caller name verified."
        }))
        .send([json!({
            "type": "session.thinking.appended",
            "client_event_id": "sb-2"
        })])
        .expect(json!({
            "type": "session.commentary.append",
            "event_id": "sb-3",
            "delegation_id": null,
            "content": "Move to the next question."
        }))
        .send([json!({
            "type": "session.commentary.appended",
            "client_event_id": "sb-3"
        })]);

    let clock = FakeClock(Clock::new());
    let fake = Fake::start(Protocol::GptLive, script, &clock.0).await?;
    let cfg = OpenAIConfig::new("sk-test").with_base_url(format!("{}/v1", fake.http_url()));
    let sockets = Sockets::new(TungsteniteClient::new());

    let req = cfg.live_sideband("live_42")?;
    ensure!(
        req.uri()
            .to_string()
            .ends_with("/v1/live/sessions/live_42/attach")
    );
    ensure!(cfg.live_sideband("bad/id").is_err());

    let mut sideband =
        LinkSession::open(GptLive::sideband(GptLive::default_options()), &sockets, req);

    // Sideband becomes Ready on Opened without sending session.start.
    let mut ready = false;
    while !ready {
        let _ = sideband.turn(&clock).await?;
        while let Some(ev) = sideband.event() {
            if matches!(ev, LiveEvent::Ready { .. }) {
                ready = true;
            }
        }
    }

    // Audio on a sideband is refused with Unsupported.
    let _ = sideband.media(
        clock.now(),
        LiveMedia::Audio(Bytes::from_static(&[1, 2, 3, 4])),
    )?;
    ensure!(matches!(
        sideband.event(),
        Some(LiveEvent::Error(LiveError::Unsupported(_)))
    ));

    // Describe (no-op update), Thinking append, Commentary append all accepted.
    let ControlFlow::Continue(c1) = sideband.native(clock.now(), GptLiveControl::Describe)? else {
        anyhow::bail!("closed");
    };
    let ControlFlow::Continue(c2) = sideband.native(
        clock.now(),
        GptLiveControl::Context {
            channel: ContextChannel::Thinking,
            text: "Caller name verified.".into(),
            about: None,
        },
    )?
    else {
        anyhow::bail!("closed");
    };
    let ControlFlow::Continue(c3) = sideband.native(
        clock.now(),
        GptLiveControl::Context {
            channel: ContextChannel::Commentary,
            text: "Move to the next question.".into(),
            about: None,
        },
    )?
    else {
        anyhow::bail!("closed");
    };

    let mut accepted = Vec::new();
    let mut saw_described = false;
    while accepted.len() < 3 || !saw_described {
        let _ = sideband.turn(&clock).await?;
        while let Some(ev) = sideband.event() {
            match ev {
                LiveEvent::Accepted { command, .. } => accepted.push(command),
                LiveEvent::Native(GptLiveEvent::Described {
                    command: Some(command),
                    snapshot: Some(snap),
                }) if command == c1 && snap.id.as_deref() == Some("live_42") => {
                    saw_described = true;
                }
                _ => {}
            }
        }
    }
    ensure!(accepted == vec![c1, c2, c3]);

    // Dropping the sideband does NOT send `session.close`.
    drop(sideband);
    let recorded = fake.finish().await?;
    ensure!(
        !recorded
            .iter()
            .any(|f| f.value.get("type").and_then(Value::as_str) == Some("session.start")),
        "sideband must NEVER send session.start"
    );
    ensure!(
        !recorded
            .iter()
            .any(|f| f.value.get("type").and_then(Value::as_str) == Some("session.close")),
        "dropping a sideband must NOT send session.close"
    );

    Ok(())
}

#[tokio::test]
async fn responses_backend_handles_failure_missing_delegation_id_concurrency_dedup_and_missing_call_id()
-> Result<()> {
    let clock = FakeClock(Clock::new());
    let sound_b64 = base64::Engine::encode(
        &base64::engine::general_purpose::STANDARD,
        vec![0x20u8; 960],
    );
    let silence_b64 = base64::Engine::encode(
        &base64::engine::general_purpose::STANDARD,
        vec![0x00u8; 48_000],
    );

    let script = Script::new()
        .expect_open(json!({"path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start"}))
        .send([
            json!({
                "type": "session.started",
                "session": {"id": "live_edge", "model": "gpt-live-1.1"}
            }),
            // Case 1: Two concurrent delegations A and B.
            json!({
                "type": "session.output_audio.delta",
                "delta": sound_b64
            }),
            json!({
                "type": "session.delegation.created",
                "delegation": {"id": "del_a", "target": "responses", "response_id": "resp_a1"}
            }),
            json!({
                "type": "session.delegation.created",
                "delegation": {"id": "del_b", "target": "responses", "response_id": "resp_b1"}
            }),
            // Malformed function_call without `call_id` (only `id`) must stay Other, not ToolCall.
            json!({
                "type": "response.event",
                "delegation_id": "del_a",
                "event": {
                    "type": "response.output_item.done",
                    "response_id": "resp_a1",
                    "item": {
                        "type": "function_call",
                        "id": "item_only_no_call_id",
                        "name": "bad_call",
                        "arguments": "{}"
                    }
                }
            }),
            // Delegation A emits a real tool call `fc_a`.
            json!({
                "type": "response.event",
                "delegation_id": "del_a",
                "event": {
                    "type": "response.output_item.done",
                    "response_id": "resp_a1",
                    "item": {
                        "type": "function_call",
                        "call_id": "fc_a",
                        "name": "lookup",
                        "arguments": "{}"
                    }
                }
            }),
            // Delegation B completes while A still has `fc_a` waiting! B must retire cleanly.
            json!({
                "type": "response.event",
                "delegation_id": "del_b",
                "event": {
                    "type": "response.completed",
                    "response": {"id": "resp_b1", "status": "completed"}
                }
            }),
            // Trailing silence holds the reply because A is still pending.
            json!({
                "type": "session.output_audio.delta",
                "delta": silence_b64
            }),
        ])
        // Caller answers `fc_a` -> fake sends duplicate replay of `fc_a` AND then resumed completion WITHOUT delegation_id!
        .expect(json!({
            "type": "response.item.create",
            "event_id":"c-1",
            "item": {"type": "function_call_output", "call_id": "fc_a"}
        }))
        .send([
            json!({
                "type": "response.item.created",
                "client_event_id": "c-1"
            }),
            // Duplicate replay of already-settled `fc_a` must NOT recreate a phantom pending call.
            json!({
                "type": "response.event",
                "delegation_id": "del_a",
                "event": {
                    "type": "response.output_item.done",
                    "response_id": "resp_a1",
                    "item": {
                        "type": "function_call",
                        "call_id": "fc_a",
                        "name": "lookup",
                        "arguments": "{}"
                    }
                }
            }),
            // Resumed turn completes WITHOUT `delegation_id` (sole remaining delegation is `del_a`)!
            json!({
                "type": "response.event",
                "event": {
                    "type": "response.completed",
                    "response": {"id": "resp_a2", "status": "completed"}
                }
            }),
            // Case 2: Delegation C starts, announces `fc_c`, silence holds reply, then `response.failed`!
            json!({
                "type": "session.output_audio.delta",
                "delta": sound_b64
            }),
            json!({
                "type": "session.delegation.created",
                "delegation": {"id": "del_c", "target": "responses", "response_id": "resp_c1"}
            }),
            json!({
                "type": "response.event",
                "delegation_id": "del_c",
                "event": {
                    "type": "response.output_item.done",
                    "response_id": "resp_c1",
                    "item": {
                        "type": "function_call",
                        "call_id": "fc_c",
                        "name": "save",
                        "arguments": "{}"
                    }
                }
            }),
            json!({
                "type": "session.output_audio.delta",
                "delta": silence_b64
            }),
            json!({
                "type": "response.event",
                "delegation_id": "del_c",
                "event": {
                    "type": "response.failed",
                    "response": {"id": "resp_c1", "status": "failed", "error": {"message": "backend down"}}
                }
            }),
        ]);

    let fake = Fake::start(Protocol::GptLive, script, &clock.0).await?;
    let cfg = OpenAIConfig::new("sk-edge-test").with_base_url(format!("{}/v1", fake.http_url()));
    let dial = cfg.live_socket()?;
    let setup = LiveSetup {
        model: "gpt-live-1.1".into(),
        ..LiveSetup::default()
    };
    let machine = GptLive::new(setup)
        .with_delegation(Delegation::Responses(Box::new(ResponsesBackend {
            model: "gpt-5.4-mini".into(),
            ..ResponsesBackend::default()
        })))
        .with_reply_boundary(ReplyBoundary {
            hold_for_backend: true,
            ..ReplyBoundary::default()
        });
    let sockets = Sockets::new(TungsteniteClient::new());
    let mut session = LinkSession::open(machine, &sockets, dial);

    let mut events = Vec::new();
    let mut saw_fc_a = false;
    while !saw_fc_a {
        ensure!(
            matches!(session.turn(&clock).await?, ControlFlow::Continue(())),
            "session ended before fc_a: {events:?}"
        );
        while let Some(ev) = session.event() {
            if matches!(&ev, LiveEvent::ToolCall { call, .. } if call == "fc_a") {
                saw_fc_a = true;
            }
            events.push(ev);
        }
    }
    // Drain B's completion + silence; reply 1 must still be held open for A.
    for _ in 0..2 {
        ensure!(
            matches!(session.turn(&clock).await?, ControlFlow::Continue(())),
            "session ended while draining B+silence: {events:?}"
        );
        while let Some(ev) = session.event() {
            events.push(ev);
        }
    }
    ensure!(
        !events.iter().any(
            |ev| matches!(ev, LiveEvent::ToolCall { call, .. } if call == "item_only_no_call_id")
        ),
        "missing call_id must NOT fall back to item.id"
    );
    ensure!(
        !events
            .iter()
            .any(|ev| matches!(ev, LiveEvent::ReplyEnded { .. })),
        "reply 1 must stay held while delegation A awaits fc_a"
    );

    // Answer fc_a -> duplicate replay + resumed completion with NO delegation_id must release reply 1!
    let _ = session.control(
        clock.now(),
        LiveControl::ToolResult {
            reply: call_reply(&events, "fc_a")?,
            call: "fc_a".into(),
            output: "ok".into(),
        },
    )?;
    let mut reply1_ended = false;
    while !reply1_ended {
        ensure!(
            matches!(session.turn(&clock).await?, ControlFlow::Continue(())),
            "session ended before reply 1 ended: {events:?}"
        );
        while let Some(ev) = session.event() {
            if matches!(
                ev,
                LiveEvent::ReplyEnded {
                    reply: 1,
                    why: ReplyEndReason::Backend,
                    ..
                }
            ) {
                reply1_ended = true;
            }
            events.push(ev);
        }
    }
    let fc_a_calls = events
        .iter()
        .filter(|ev| matches!(ev, LiveEvent::ToolCall { call, .. } if call == "fc_a"))
        .count();
    ensure!(
        fc_a_calls == 1,
        "duplicate replay of fc_a must not re-emit ToolCall"
    );

    // Case 2: Delegation C fails while fc_c is waiting -> reply 2 must end immediately!
    let mut reply2_ended = false;
    while !reply2_ended {
        ensure!(
            matches!(session.turn(&clock).await?, ControlFlow::Continue(())),
            "session ended before reply 2 ended: {events:?}"
        );
        while let Some(ev) = session.event() {
            if matches!(
                ev,
                LiveEvent::ReplyEnded {
                    reply: 2,
                    why: ReplyEndReason::Backend,
                    ..
                }
            ) {
                reply2_ended = true;
            }
            events.push(ev);
        }
    }

    // Late ToolResult for failed delegation C's `fc_c` must be refused, never routed!
    let ControlFlow::Continue(late_cmd) = session.control(
        clock.now(),
        LiveControl::ToolResult {
            reply: call_reply(&events, "fc_c")?,
            call: "fc_c".into(),
            output: "too late".into(),
        },
    )?
    else {
        anyhow::bail!("session closed");
    };
    let mut refused_late = false;
    while let Some(ev) = session.event() {
        if matches!(
            ev,
            LiveEvent::Refused {
                command,
                error: LiveError::UnknownCall { .. }
            } if command == late_cmd
        ) {
            refused_late = true;
        }
    }
    ensure!(
        refused_late,
        "stale ToolResult after response.failed must be refused with UnknownCall"
    );

    drop(session);
    let _ = fake.finish().await?;
    Ok(())
}
