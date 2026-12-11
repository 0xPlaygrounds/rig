//! Proofs `P-L3`, `P-L4`, `P-L6`, `P-L8`, and `P-L10` (offline fake scripts):
//! decision context items, context channels (including explicit `delegation_id: null`
//! on commentary and `Unsupported` on Gemini Live), append size refusals
//! (`LiveError::TooLong` without auto-resend), `LiveEvent::Usage` keeping omitted
//! counters as `None`, and session controls (`Mute`, tri-state `SessionPatch`,
//! `Describe` + `SessionSnapshot::extra`).

use std::ops::ControlFlow;
use std::time::Duration;

use anyhow::{Result, ensure};
use rig_core::completion::{Effort, Reasoning, Verbosity};
use rig_core::link::socket::Sockets;
use rig_core::live::{
    ContextChannel, DecisionItem, LiveControl, LiveError, LiveEvent, LiveMachine, LiveSetup, Patch,
    SessionPatch, split_at_lines,
};
use rig_core::providers::gemini::live::GeminiLive;
use rig_core::providers::openai::OpenAIConfig;
use rig_core::providers::openai::gpt_live::GptLive;
use rig_core::session::{Clock as SessionClock, LinkSession};
use rig_live_fakes::{Clock, Fake, Protocol, Script};
use rig_tungstenite::TungsteniteClient;
use serde_json::{Value, json};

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

/// P-L3 + P-L4: decision context item add/delete correlation and all three
/// context channels (including explicit `delegation_id: null` on commentary
/// and `Unsupported` on Gemini Live).
#[tokio::test]
async fn decision_items_and_context_channels_round_trip_and_gemini_refuses() -> Result<()> {
    let script = Script::new()
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start"}))
        .send([
            json!({"type": "session.started", "session": {"id": "live_ctrl_1", "model": "gpt-live-1"}}),
        ])
        // P-L3: add two decision items, delete the first.
        .expect(json!({
            "type": "decision.item.create",
            "client_event_id": "c-1",
            "item": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Workspace: Address field"}]
            }
        }))
        .send([json!({
            "type": "decision.item.created",
            "client_event_id": "c-1",
            "event_id": "ev_add_1",
            "item_id": "di_1"
        })])
        .expect(json!({
            "type": "decision.item.create",
            "client_event_id": "c-2"
        }))
        .send([json!({
            "type": "decision.item.created",
            "client_event_id": "c-2",
            "event_id": "ev_add_2"
        })])
        .expect(json!({
            "type": "decision.item.delete",
            "client_event_id": "c-3",
            "item_id": "di_1"
        }))
        .send([json!({
            "type": "decision.item.deleted",
            "client_event_id": "c-3",
            "event_id": "ev_del_1"
        })])
        // P-L4: instructions, thinking, commentary (null delegation_id), commentary (bound delegation_id).
        .expect(json!({
            "type": "session.instructions.append",
            "client_event_id": "c-4",
            "content": "Speak only English."
        }))
        .send([json!({
            "type": "session.instructions.appended",
            "client_event_id": "c-4",
            "event_id": "ev_inst",
            "start_ms": 0,
            "end_ms": 100
        })])
        .expect(json!({
            "type": "session.thinking.append",
            "client_event_id": "c-5",
            "content": "The form now shows Phone."
        }))
        .send([json!({
            "type": "session.thinking.appended",
            "client_event_id": "c-5",
            "event_id": "ev_think",
            "start_ms": 100,
            "end_ms": 200
        })])
        .expect(json!({
            "type": "session.commentary.append",
            "client_event_id": "c-6",
            "delegation_id": null,
            "content": "Ask for the phone number."
        }))
        .send([
            json!({
                "type": "session.commentary.appended",
                "client_event_id": "c-6",
                "event_id": "ev_comm_null",
                "start_ms": 200,
                "end_ms": 300
            }),
            json!({"type": "session.output_transcript.delta", "delta": "What is your phone number?"}),
        ])
        .expect(json!({
            "type": "session.commentary.append",
            "client_event_id": "c-7",
            "delegation_id": "dlg_bound",
            "content": "Saved."
        }))
        .send([json!({
            "type": "session.commentary.appended",
            "client_event_id": "c-7",
            "event_id": "ev_comm_bound"
        })])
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

    let mut stage = 0_u8;
    let mut cmd_ids = Vec::new();
    let mut events = Vec::new();
    loop {
        let turn =
            tokio::time::timeout(Duration::from_secs(5), session.turn(&session_clock)).await??;
        while let Some(ev) = session.event() {
            match (stage, &ev) {
                (0, LiveEvent::Ready { .. }) => {
                    let ControlFlow::Continue(id) = session.control(
                        session_clock.now(),
                        LiveControl::AddDecisionItem(DecisionItem::user(
                            "Workspace: Address field",
                        )),
                    )?
                    else {
                        anyhow::bail!("session ended early");
                    };
                    cmd_ids.push(id);
                    stage = 1;
                }
                (1, LiveEvent::DecisionItemAdded { item, .. }) => {
                    ensure!(item.as_deref() == Some("di_1"));
                    let ControlFlow::Continue(id) = session.control(
                        session_clock.now(),
                        LiveControl::AddDecisionItem(DecisionItem::system("Activity: saved")),
                    )?
                    else {
                        anyhow::bail!("session ended early");
                    };
                    cmd_ids.push(id);
                    stage = 2;
                }
                (2, LiveEvent::DecisionItemAdded { item, .. }) => {
                    // Older receipt omitting item_id stays None.
                    ensure!(item.is_none());
                    let ControlFlow::Continue(id) = session.control(
                        session_clock.now(),
                        LiveControl::RemoveDecisionItem("di_1".into()),
                    )?
                    else {
                        anyhow::bail!("session ended early");
                    };
                    cmd_ids.push(id);
                    stage = 3;
                }
                (3, LiveEvent::DecisionItemRemoved { item, .. }) => {
                    // Tracked removal falls back to the sent item id even when receipt omits it.
                    ensure!(item == "di_1");
                    let ControlFlow::Continue(id) = session.control(
                        session_clock.now(),
                        LiveControl::Context {
                            channel: ContextChannel::Instructions,
                            text: "Speak only English.".into(),
                            about: None,
                        },
                    )?
                    else {
                        anyhow::bail!("session ended early");
                    };
                    cmd_ids.push(id);
                    stage = 4;
                }
                (4, LiveEvent::Accepted { .. }) => {
                    let ControlFlow::Continue(id) = session.control(
                        session_clock.now(),
                        LiveControl::Context {
                            channel: ContextChannel::Thinking,
                            text: "The form now shows Phone.".into(),
                            about: None,
                        },
                    )?
                    else {
                        anyhow::bail!("session ended early");
                    };
                    cmd_ids.push(id);
                    stage = 5;
                }
                (5, LiveEvent::Accepted { .. }) => {
                    let ControlFlow::Continue(id) = session.control(
                        session_clock.now(),
                        LiveControl::Context {
                            channel: ContextChannel::Commentary,
                            text: "Ask for the phone number.".into(),
                            about: None,
                        },
                    )?
                    else {
                        anyhow::bail!("session ended early");
                    };
                    cmd_ids.push(id);
                    stage = 6;
                }
                (6, LiveEvent::Said { text, .. }) => {
                    ensure!(text == "What is your phone number?");
                    let ControlFlow::Continue(id) = session.control(
                        session_clock.now(),
                        LiveControl::Context {
                            channel: ContextChannel::Commentary,
                            text: "Saved.".into(),
                            about: Some("dlg_bound".into()),
                        },
                    )?
                    else {
                        anyhow::bail!("session ended early");
                    };
                    cmd_ids.push(id);
                    stage = 7;
                }
                (7, LiveEvent::Accepted { .. }) => {
                    let _ = session.control(session_clock.now(), LiveControl::Close)?;
                    stage = 8;
                }
                _ => {}
            }
            events.push(ev);
        }
        if matches!(turn, ControlFlow::Break(())) {
            break;
        }
    }
    session.close(&session_clock).await?;
    let transcript = fake.finish().await?;

    ensure!(stage == 8, "expected stage 8, got {stage}");
    ensure!(cmd_ids.len() == 7);
    // No add or delete triggered a decision.
    ensure!(
        !events
            .iter()
            .any(|ev| matches!(ev, LiveEvent::Decided { .. }))
    );

    // Verify commentary with `about: None` explicitly wrote `"delegation_id": null`
    // (key present, value null), not omitted.
    let found_null_key = transcript.iter().any(|frame| {
        frame.value.get("type").and_then(Value::as_str) == Some("session.commentary.append")
            && frame.value.get("client_event_id").and_then(Value::as_str) == Some("c-6")
            && frame
                .value
                .as_object()
                .is_some_and(|obj| obj.get("delegation_id") == Some(&Value::Null))
    });
    ensure!(
        found_null_key,
        "commentary with about: None must explicitly serialize `delegation_id: null`"
    );

    // P-L4: Gemini Live refuses Context channels with Unsupported.
    let gemini_script = Script::new()
        .expect_open(json!({"upgrade": "websocket"}))
        .expect(json!({"setup": {"model": "models/gemini-live-2.5-flash"}}))
        .send([json!({"setupComplete": {}})])
        .close(1000, "");
    let gclock = Clock::new();
    let gfake = Fake::start(Protocol::GeminiLive, gemini_script, &gclock).await?;
    let gsclock = FakeClock(gclock);
    let gsetup = LiveSetup {
        model: "models/gemini-live-2.5-flash".into(),
        instructions: "Be brief.".into(),
        ..LiveSetup::default()
    };
    let req = http::Request::builder()
        .method(http::Method::GET)
        .uri(gfake.ws_url())
        .body(rig_core::http_client::NoBody)?;
    let mut gsession = LinkSession::open(
        GeminiLive::new(gsetup),
        &Sockets::new(TungsteniteClient::new()),
        req,
    );
    let mut g_refused = false;
    let mut g_sent = false;
    loop {
        let turn = tokio::time::timeout(Duration::from_secs(5), gsession.turn(&gsclock)).await??;
        while let Some(ev) = gsession.event() {
            if matches!(ev, LiveEvent::Ready { .. }) && !g_sent {
                g_sent = true;
                let _ = gsession.control(
                    gsclock.now(),
                    LiveControl::Context {
                        channel: ContextChannel::Thinking,
                        text: "note".into(),
                        about: None,
                    },
                )?;
            }
            if matches!(
                ev,
                LiveEvent::Refused {
                    error: LiveError::Unsupported(_),
                    ..
                }
            ) {
                g_refused = true;
                let _ = gsession.control(gsclock.now(), LiveControl::Close)?;
            }
        }
        if matches!(turn, ControlFlow::Break(())) {
            break;
        }
    }
    gsession.close(&gsclock).await?;
    gfake.finish().await?;
    ensure!(
        g_refused,
        "Gemini Live must refuse Context with Unsupported"
    );

    Ok(())
}

/// P-L6: size refusal emits `LiveError::TooLong { command, limit }`, keeps the
/// session open, never auto-resends, and accepts `split_at_lines` chunks after.
#[tokio::test]
async fn append_too_long_refuses_without_auto_resend_and_accepts_split_parts() -> Result<()> {
    let long_text = "alpha line\nbeta line\ngamma line\ndelta line";
    let parts = split_at_lines(long_text, 22);
    ensure!(parts.len() >= 2 && parts.concat() == long_text);

    let mut script = Script::new()
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start"}))
        .send([
            json!({"type": "session.started", "session": {"id": "live_long", "model": "gpt-live-1"}}),
        ])
        .expect(json!({
            "type": "session.thinking.append",
            "client_event_id": "c-1",
            "content": long_text
        }))
        .send([json!({
            "type": "error",
            "client_event_id": "c-1",
            "error": {
                "code": "invalid_value",
                "message": "Input exceeds maximum of 500 tokens",
                "param": "content"
            }
        })]);

    for (idx, part) in parts.iter().enumerate() {
        let cid = format!("c-{}", idx.saturating_add(2));
        script = script
            .expect(json!({
                "type": "session.thinking.append",
                "client_event_id": cid,
                "content": part
            }))
            .send([json!({
                "type": "session.thinking.appended",
                "client_event_id": cid,
                "event_id": format!("ev_{cid}")
            })]);
    }
    script = script
        .expect(json!({"type": "session.close"}))
        .send([json!({"type": "session.closed", "reason": "done"})])
        .close(1000, "");

    let machine = GptLive::new(setup());
    ensure!(machine.capabilities().limits.max_append_tokens == Some(500));

    let clock = Clock::new();
    let fake = Fake::start(Protocol::GptLive, script, &clock).await?;
    let session_clock = FakeClock(clock);
    let config = OpenAIConfig::new("sk-test").with_base_url(format!("{}/v1", fake.http_url()));
    let mut session = LinkSession::open(
        machine,
        &Sockets::new(TungsteniteClient::new()),
        config.live_socket()?,
    );

    let mut long_cmd = None;
    let mut next_part = 0_usize;
    let mut saw_too_long = false;
    let mut accepted_parts = 0_usize;
    loop {
        let turn =
            tokio::time::timeout(Duration::from_secs(5), session.turn(&session_clock)).await??;
        while let Some(ev) = session.event() {
            match ev {
                LiveEvent::Ready { .. } => {
                    let ControlFlow::Continue(id) = session.control(
                        session_clock.now(),
                        LiveControl::Context {
                            channel: ContextChannel::Thinking,
                            text: long_text.into(),
                            about: None,
                        },
                    )?
                    else {
                        anyhow::bail!("session ended early");
                    };
                    long_cmd = Some(id);
                }
                LiveEvent::Refused {
                    command,
                    error:
                        LiveError::TooLong {
                            command: err_cmd,
                            limit,
                        },
                } => {
                    ensure!(Some(command) == long_cmd && command == err_cmd);
                    ensure!(limit == Some(500));
                    saw_too_long = true;
                    if let Some(first) = parts.get(next_part) {
                        next_part = next_part.saturating_add(1);
                        let _ = session.control(
                            session_clock.now(),
                            LiveControl::Context {
                                channel: ContextChannel::Thinking,
                                text: first.clone(),
                                about: None,
                            },
                        )?;
                    }
                }
                LiveEvent::Accepted { .. } => {
                    accepted_parts = accepted_parts.saturating_add(1);
                    if let Some(part) = parts.get(next_part) {
                        next_part = next_part.saturating_add(1);
                        let _ = session.control(
                            session_clock.now(),
                            LiveControl::Context {
                                channel: ContextChannel::Thinking,
                                text: part.clone(),
                                about: None,
                            },
                        )?;
                    } else {
                        let _ = session.control(session_clock.now(), LiveControl::Close)?;
                    }
                }
                _ => {}
            }
        }
        if matches!(turn, ControlFlow::Break(())) {
            break;
        }
    }
    session.close(&session_clock).await?;
    let transcript = fake.finish().await?;

    ensure!(saw_too_long);
    ensure!(accepted_parts == parts.len());
    // Exactly one copy of the long text was ever sent on the wire (no auto-resend).
    let long_copies = transcript
        .iter()
        .filter(|f| f.value.get("content").and_then(Value::as_str) == Some(long_text))
        .count();
    ensure!(long_copies == 1, "expected 1 long frame, saw {long_copies}");

    Ok(())
}

/// P-L8 + P-L10: cumulative usage + context fill keeping absent counters as
/// `None`, plus `Mute`, tri-state `SessionPatch` (`Keep` omitted, `Clear` ->
/// `null`, `Set` -> value), and `Describe` decoding `SessionSnapshot::extra`.
#[tokio::test]
async fn usage_mute_patch_tristate_and_describe_snapshot() -> Result<()> {
    let script = Script::new()
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start"}))
        .send([
            json!({"type": "session.started", "session": {"id": "live_u_1", "model": "gpt-live-1"}}),
            // P-L8: first usage omits output counters (must stay None, never Some(0)).
            json!({
                "type": "session.usage.updated",
                "usage": {
                    "input_tokens": 120,
                    "input_token_details": {"audio_tokens": 100, "cached_tokens": 0}
                },
                "context_window": {"usage_ratio": 0.25}
            }),
            // Second usage grows, then third reports a compaction fall as-is.
            json!({
                "type": "session.usage.updated",
                "usage": {
                    "input_tokens": 240,
                    "output_tokens": 60,
                    "input_token_details": {"text_tokens": 40, "audio_tokens": 200},
                    "output_token_details": {"text_tokens": 20, "audio_tokens": 40}
                },
                "context_window": {"usage_ratio": 0.50}
            }),
            json!({
                "type": "session.usage.updated",
                "usage": {"input_tokens": 260, "output_tokens": 70},
                "context_window": {"usage_ratio": 0.15}
            }),
        ])
        // P-L10: Mute(true), Mute(false), Update(SessionPatch), Describe.
        .expect(json!({"type": "session.input_audio.mute", "client_event_id": "c-1"}))
        .send([json!({"type": "session.muted", "client_event_id": "c-1"})])
        .expect(json!({"type": "session.input_audio.unmute", "client_event_id": "c-2"}))
        .send([json!({"type": "session.unmuted", "client_event_id": "c-2"})])
        .expect(json!({"type": "session.update", "client_event_id": "c-3"}))
        .send([json!({
            "type": "session.updated",
            "client_event_id": "c-3",
            "session": {
                "id": "live_u_1",
                "model": "gpt-live-1",
                "status": "active",
                "muted": false,
                "custom_flag": 42
            }
        })])
        .expect(json!({"type": "session.update", "client_event_id": "c-4", "session": {}}))
        .send([json!({
            "type": "session.updated",
            "client_event_id": "c-4",
            "session": {
                "id": "live_u_1",
                "model": "gpt-live-1",
                "instructions": "Be brief.",
                "provider_extra": {"tier": "priority"}
            }
        })])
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

    let mut stage = 0_u8;
    let mut usages = Vec::new();
    let mut muted_events = Vec::new();
    let mut snapshots = Vec::new();
    loop {
        let turn =
            tokio::time::timeout(Duration::from_secs(5), session.turn(&session_clock)).await??;
        while let Some(ev) = session.event() {
            match ev {
                LiveEvent::Usage { usage, context } => {
                    usages.push((usage, context));
                    if usages.len() == 3 && stage == 0 {
                        let _ = session.control(session_clock.now(), LiveControl::Mute(true))?;
                        stage = 1;
                    }
                }
                LiveEvent::Muted(flag) => {
                    muted_events.push(flag);
                    if stage == 1 && flag {
                        let _ = session.control(session_clock.now(), LiveControl::Mute(false))?;
                        stage = 2;
                    } else if stage == 2 && !flag {
                        let patch = SessionPatch {
                            instructions: Patch::Clear,
                            max_output_tokens: Patch::Keep,
                            reasoning: Patch::Set(Reasoning::Effort(Effort::Medium)),
                            verbosity: Patch::Set(Verbosity::Low),
                            ..SessionPatch::default()
                        };
                        let _ = session.control(session_clock.now(), LiveControl::Update(patch))?;
                        stage = 3;
                    }
                }
                LiveEvent::Described(snap) => {
                    snapshots.push(snap);
                    if stage == 3 {
                        let _ = session.control(session_clock.now(), LiveControl::Describe)?;
                        stage = 4;
                    } else if stage == 4 {
                        let _ = session.control(session_clock.now(), LiveControl::Close)?;
                        stage = 5;
                    }
                }
                _ => {}
            }
        }
        if matches!(turn, ControlFlow::Break(())) {
            break;
        }
    }
    session.close(&session_clock).await?;
    let transcript = fake.finish().await?;

    // Check P-L8: omitted counters stay None, explicit zero stays Some(0), fall reported as-is.
    ensure!(usages.len() == 3);
    if let Some((first_usage, first_ctx)) = usages.first() {
        ensure!(first_usage.input_tokens == Some(120));
        ensure!(first_usage.input_audio_tokens == Some(100));
        ensure!(first_usage.input_cached_tokens == Some(0));
        ensure!(first_usage.input_text_tokens.is_none());
        ensure!(first_usage.output_tokens.is_none());
        ensure!(first_usage.output_text_tokens.is_none());
        ensure!(first_usage.output_audio_tokens.is_none());
        ensure!(first_ctx.map(|c| c.ratio) == Some(0.25));
    }
    if let Some((second_usage, second_ctx)) = usages.get(1) {
        ensure!(second_usage.input_tokens == Some(240));
        ensure!(second_usage.output_tokens == Some(60));
        ensure!(second_usage.input_text_tokens == Some(40));
        ensure!(second_usage.output_text_tokens == Some(20));
        ensure!(second_usage.output_audio_tokens == Some(40));
        ensure!(second_ctx.map(|c| c.ratio) == Some(0.50));
    }
    if let Some((_, third_ctx)) = usages.get(2) {
        ensure!(third_ctx.map(|c| c.ratio) == Some(0.15));
    }

    // Check P-L10: mute sequence, snapshots + extra, and tri-state SessionPatch JSON.
    ensure!(muted_events == [true, false]);
    ensure!(snapshots.len() == 2);
    if let Some(first_snap) = snapshots.first() {
        ensure!(first_snap.id.as_deref() == Some("live_u_1"));
        ensure!(first_snap.model.as_deref() == Some("gpt-live-1"));
        ensure!(first_snap.status.as_deref() == Some("active"));
        ensure!(first_snap.muted == Some(false));
        ensure!(first_snap.extra.get("custom_flag") == Some(&json!(42)));
    }
    if let Some(second_snap) = snapshots.get(1) {
        ensure!(second_snap.instructions.as_deref() == Some("Be brief."));
        ensure!(second_snap.extra.get("provider_extra") == Some(&json!({"tier": "priority"})));
    }

    let update_frame = transcript
        .iter()
        .map(|f| &f.value)
        .find(|v| {
            v.get("type").and_then(Value::as_str) == Some("session.update")
                && v.get("client_event_id").and_then(Value::as_str) == Some("c-3")
        })
        .ok_or_else(|| anyhow::anyhow!("missing session.update frame c-3"))?;
    let del = update_frame
        .pointer("/session/delegation")
        .and_then(Value::as_object)
        .ok_or_else(|| anyhow::anyhow!("missing session.delegation object in {update_frame}"))?;
    // Clear -> explicit null; Keep -> omitted; Set -> encoded value.
    ensure!(del.get("instructions") == Some(&Value::Null));
    ensure!(!del.contains_key("max_output_tokens"));
    ensure!(del.get("reasoning") == Some(&json!({"effort": "medium"})));
    ensure!(del.get("text") == Some(&json!({"verbosity": "low"})));

    Ok(())
}
