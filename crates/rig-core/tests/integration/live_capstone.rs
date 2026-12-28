//! End-to-end capstone proof combining GPT Live (`gpt-live-1.1`, voice `marin`,
//! 16 kHz wall-time paced `InputTrack`, duplex `ReplyBoundary`, `Utterances`,
//! `Delegation::Decisions` on `gpt-6-luna`, seeded two-turn `history`,
//! `store: false`, `LinkObserver`, `DecisionItem`, `ContextChannel::Thinking`,
//! committed `name_sam_rivera.wav` clip with `Activity` marks, an `Observed`
//! Responses helper turn with `OutputSchema` + `Deadline` + `save_answer`
//! in-memory form tool, `ContextChannel::Commentary`, `Usage`,
//! `Mute(true)` / `Mute(false)`, and clean `Close`).

use std::collections::{BTreeMap, BTreeSet};
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Result, bail, ensure};
use bytes::Bytes;
use rig_core::completion::{CompletionRequest, OutputSchema, ToolDefinition};
use rig_core::decision::{Answer, ChoiceOption, ChoiceValue, Question};
use rig_core::driver::Deadline;
use rig_core::http_client::DynHttpClient;
use rig_core::link::socket::Sockets;
use rig_core::live::{
    Activity, AudioFormat, CaptionAdmission, HistoryItem, InputTrack, LinkObservation,
    LinkObserver, LiveControl, LiveEvent, LiveMedia, LiveSetup, Pacing, ReplyBoundary, Utterances,
    VoiceId,
};
use rig_core::message::Message;
use rig_core::providers::openai::gpt_live::{
    ContextChannel, DecisionItem, Delegation, DelegationTarget, GptLive, GptLiveControl,
    GptLiveEvent,
};
use rig_core::providers::openai::{GPT_LIVE_1_1, OpenAIConfig};
use rig_core::session::{Clock as SessionClock, LinkSession};
use rig_http::observer::{Observation, Observed, Observer, observing};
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

#[derive(Default)]
struct LiveAudit {
    saw_startup: bool,
    sent_types: BTreeSet<String>,
    received_count: usize,
    raw_frames: Vec<String>,
}

#[derive(Default)]
struct LiveAuditObserver {
    audit: Mutex<LiveAudit>,
}

impl LinkObserver for LiveAuditObserver {
    fn observe(&self, event: LinkObservation<'_>) {
        if let Ok(mut guard) = self.audit.lock() {
            match event {
                LinkObservation::Startup { frame } => {
                    guard.saw_startup = true;
                    guard.raw_frames.push(frame.to_owned());
                }
                LinkObservation::Sent { frame, .. } => {
                    if let Ok(v) = serde_json::from_str::<Value>(frame)
                        && let Some(kind) = v.get("type").and_then(Value::as_str)
                    {
                        guard.sent_types.insert(kind.to_owned());
                    }
                    guard.raw_frames.push(frame.to_owned());
                }
                LinkObservation::Received { frame } => {
                    guard.received_count = guard.received_count.saturating_add(1);
                    guard.raw_frames.push(frame.to_owned());
                }
                other => {
                    guard.raw_frames.push(format!("{other:?}"));
                }
            }
        }
    }
}

#[derive(Default)]
struct HttpAudit {
    request_bodies: Vec<String>,
    statuses: Vec<u16>,
    other_logs: Vec<String>,
}

#[derive(Default)]
struct HttpAuditObserver {
    audit: Mutex<HttpAudit>,
}

impl Observer for HttpAuditObserver {
    fn observe(&self, event: Observation<'_>) {
        if let Ok(mut guard) = self.audit.lock() {
            match event {
                Observation::Request { body, .. } => {
                    guard
                        .request_bodies
                        .push(String::from_utf8_lossy(body).into_owned());
                }
                Observation::Status { status, .. } => {
                    guard.statuses.push(status);
                }
                other => {
                    guard.other_logs.push(format!("{other:?}"));
                }
            }
        }
    }
}

fn load_name_sam_rivera_pcm16_16k() -> Result<Vec<u8>> {
    // Committed 8 kHz WAV clip in rig-cassette/fixtures/clips/name_sam_rivera.wav,
    // upsampled 2x by zero-order sample duplication to 16 kHz PCM16 for GPT Live input.
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let clip_path = manifest_dir.join("../rig-cassette/fixtures/clips/name_sam_rivera.wav");
    let raw = std::fs::read(&clip_path)?;
    ensure!(
        raw.len() > 44 && raw.get(..4) == Some(b"RIFF"),
        "expected committed WAV clip at {}",
        clip_path.display()
    );
    let pcm8k = raw.get(44..).unwrap_or_default();
    let mut pcm16k = Vec::with_capacity(pcm8k.len().saturating_mul(2));
    for sample in pcm8k.chunks_exact(2) {
        pcm16k.extend_from_slice(sample);
        pcm16k.extend_from_slice(sample);
    }
    // Feed the first 200 ms (two 100 ms ticks) so wall-time pacing stays deterministic and fast.
    let limit = AudioFormat::PCM_16K.bytes_for(Duration::from_millis(200));
    pcm16k.truncate(limit);
    Ok(pcm16k)
}

#[tokio::test]
async fn delegated_form_filling_call_end_to_end_capstone() -> Result<()> {
    tokio::time::timeout(Duration::from_secs(15), run_capstone())
        .await
        .map_err(|_| anyhow::anyhow!("capstone timed out after 15s"))?
}

async fn run_capstone() -> Result<()> {
    let clock = FakeClock(Clock::new());
    let pcm16k = load_name_sam_rivera_pcm16_16k()?;
    ensure!(pcm16k.len() == AudioFormat::PCM_16K.bytes_for(Duration::from_millis(200)));

    // 1. Helper Responses HTTP fake (observed + Deadline + OutputSchema + save_answer tool).
    let helper_script = Script::new()
        .expect_open(json!({
            "method": "POST",
            "path": "/v1/responses",
            "body": {
                "model": "gpt-6.2-sol",
                "text": {"format": {"type": "json_schema", "name": "helper_result"}},
                "tools": [{"type": "function", "name": "save_answer"}]
            }
        }))
        .respond(
            200,
            json!({
                "id": "resp_helper_1",
                "object": "response",
                "status": "completed",
                "model": "gpt-6.2-sol",
                "output": [
                    {
                        "type": "function_call",
                        "id": "fc_item_1",
                        "call_id": "call_save_1",
                        "name": "save_answer",
                        "arguments": "{\"field\":\"name\",\"value\":\"Sam Rivera\"}"
                    }
                ],
                "usage": {"input_tokens": 42, "output_tokens": 18, "total_tokens": 60}
            }),
        );
    let helper_fake = Fake::start(Protocol::Http, helper_script, &clock.0).await?;

    // 2. GPT Live WebSocket fake running the full delegated form-filling sequence.
    let live_script = Script::new()
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({
            "type": "session.start",
            "session": {
                "model": "gpt-live-1.1",
                "audio": {"output": {"voice": "marin"}},
                "store": false,
                "delegation": {
                    "type": "decisions",
                    "decisions": {
                        "model": "gpt-6-luna",
                        "questions": [{
                            "type": "choice",
                            "name": "helper"
                        }]
                    }
                },
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "Hello, I need to complete the form."}]
                    },
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Sure, what is your full name?"}]
                    }
                ]
            }
        }))
        .send([json!({
            "type": "session.started",
            "session": {"id": "live_cap_1", "model": "gpt-live-1.1"}
        })])
        // Step 2: decision item + thinking append receipts BEFORE audio clip.
        .expect(json!({"type": "decision.item.create", "event_id": "c-1"}))
        .send([json!({
            "type": "decision.item.created",
            "client_event_id": "c-1",
            "item": {"id": "di_cap_1"}
        })])
        .expect(json!({"type": "session.thinking.append", "event_id": "c-2"}))
        .send([json!({
            "type": "session.thinking.appended",
            "client_event_id": "c-2"
        })])
        // Step 3: wall-time paced 16 kHz audio frames from name_sam_rivera.wav.
        .expect(json!({"type": "session.input_audio.append"}))
        .expect(json!({"type": "session.input_audio.append"}))
        .send([
            json!({
                "type": "session.input_transcript.delta",
                "delta": "My name is Sam Rivera."
            }),
            json!({
                "type": "session.delegation.created",
                "delegation": {"id": "del_cap_1", "target": "decisions"}
            }),
            json!({
                "type": "decision.event",
                "delegation_id": "del_cap_1",
                "event": {
                    "type": "decision.completed",
                    "model": "gpt-6-luna",
                    "answers": [
                        {
                            "type": "choice",
                            "name": "helper",
                            "choice": "LIGHT",
                            "confidence": 0.94
                        }
                    ]
                }
            }),
        ])
        // Step 5: commentary about the delegation -> accepted -> assistant asks for address + usage.
        .expect(json!({
            "type": "session.commentary.append",
            "event_id": "c-3",
            "delegation_id": "del_cap_1",
            "content": "The name Sam Rivera was saved. Ask for the address."
        }))
        .send([
            json!({
                "type": "session.commentary.appended",
                "client_event_id": "c-3"
            }),
            json!({
                "type": "session.output_transcript.delta",
                "delta": "Thank you, Sam. What is your mailing address?"
            }),
            json!({
                "type": "session.usage.updated",
                "usage": {"input_tokens": 120, "output_tokens": 45}
            }),
        ])
        // Step 6: Mute(true), Mute(false), and Close.
        .expect(json!({"type": "session.input_audio.mute", "event_id": "c-4"}))
        .send([json!({"type": "session.input_audio.muted", "client_event_id": "c-4"})])
        .expect(json!({"type": "session.input_audio.unmute", "event_id": "c-5"}))
        .send([json!({"type": "session.input_audio.unmuted", "client_event_id": "c-5"})])
        .expect(json!({"type": "session.close"}))
        .send([json!({"type": "session.closed", "reason": "complete"})])
        .close(1000, "");
    let live_fake = Fake::start(Protocol::GptLive, live_script, &clock.0).await?;

    let secret_key = "sk-capstone-secret-never-logged";
    let voice_cfg =
        OpenAIConfig::new(secret_key).with_base_url(format!("{}/v1", live_fake.http_url()));
    let helper_cfg =
        OpenAIConfig::new(secret_key).with_base_url(format!("{}/v1", helper_fake.http_url()));

    // Configure full GPT Live machine.
    let setup = LiveSetup {
        model: GPT_LIVE_1_1.into(),
        instructions: "Collect the caller's full name and address.".into(),
        voice: Some(VoiceId::Named("marin".into())),
        history: vec![
            HistoryItem::Person("Hello, I need to complete the form.".into()),
            HistoryItem::Assistant("Sure, what is your full name?".into()),
        ],
        ..LiveSetup::default()
    };
    let track = InputTrack {
        format: AudioFormat::PCM_16K,
        pacing: Pacing::WallTime {
            tick: Duration::from_millis(100),
            max_per_tick: Duration::from_millis(110),
            fill_silence: false,
        },
        stale_after: None,
        backlog_report: Some(Duration::from_millis(500)),
        capacity_bytes: AudioFormat::PCM_16K.bytes_for(Duration::from_secs(10)),
    };
    let machine = GptLive::new(setup)
        .with_delegation(Delegation::Decisions {
            model: "gpt-6-luna".into(),
            questions: vec![Question::choice(
                Some("helper".into()),
                "Choose LIGHT or HEAVY helper work.",
                vec![ChoiceOption::new("LIGHT"), ChoiceOption::new("HEAVY")],
            )],
        })
        .with_store(false)
        .with_options(GptLive::default_options())
        .with_input_track(track)?
        .with_reply_boundary(ReplyBoundary {
            silence_ends_after: Duration::from_millis(600),
            hold_for_backend: true,
            ..ReplyBoundary::default()
        })
        .with_utterances(Utterances {
            admission: CaptionAdmission::Every,
            quiet: Duration::from_millis(400),
            deadline_after_end: Duration::from_millis(1_000),
            ..Utterances::default()
        });

    let live_observer = Arc::new(LiveAuditObserver::default());
    let live_observer_dyn: Arc<dyn LinkObserver> =
        Arc::clone(&live_observer) as Arc<dyn LinkObserver>;
    let sockets = Sockets::new(TungsteniteClient::new());
    let mut session = LinkSession::open(machine, &sockets, voice_cfg.live_socket()?)
        .with_observer(live_observer_dyn);

    let mut provider_events: Vec<&'static str> = Vec::new();
    let mut form: BTreeMap<String, String> = BTreeMap::new();
    let mut save_calls = 0usize;
    let mut assistant_text = String::new();

    // 1. Wait for Ready.
    let mut ready = false;
    while !ready {
        ensure!(matches!(
            session.turn(&clock).await?,
            ControlFlow::Continue(())
        ));
        while let Some(ev) = session.event() {
            match ev {
                LiveEvent::Ready { .. } => ready = true,
                LiveEvent::Error(err) => bail!("unexpected live error before Ready: {err}"),
                _ => {}
            }
        }
    }

    // 2. Add decision item + thinking append; wait for BOTH receipts before clip playback.
    let ControlFlow::Continue(item_cmd) = session.native(
        clock.now(),
        GptLiveControl::AddDecisionItem(DecisionItem::user(
            "Workspace: the form shows the Name field.",
        )),
    )?
    else {
        bail!("closed before item");
    };
    let ControlFlow::Continue(think_cmd) = session.native(
        clock.now(),
        GptLiveControl::Context {
            channel: ContextChannel::Thinking,
            text: "Workspace: the form shows the Name field.".into(),
            about: None,
        },
    )?
    else {
        bail!("closed before thinking");
    };
    let (mut item_ack, mut think_ack) = (false, false);
    while !(item_ack && think_ack) {
        ensure!(matches!(
            session.turn(&clock).await?,
            ControlFlow::Continue(())
        ));
        while let Some(ev) = session.event() {
            match ev {
                LiveEvent::Accepted { command, .. } => {
                    if command == item_cmd {
                        item_ack = true;
                    }
                    if command == think_cmd {
                        think_ack = true;
                    }
                }
                LiveEvent::Refused { command, error } => {
                    bail!("setup command {command:?} refused: {error}");
                }
                LiveEvent::Error(err) => bail!("unexpected error awaiting receipts: {err}"),
                _ => {}
            }
        }
    }

    // 3. Play name_sam_rivera.wav (200 ms @ 16 kHz) with wall-time ticks, then mark Activity::Ended.
    let mut saw_delegated = false;
    let mut decided_tier: Option<String> = None;
    let mut active_delegation: Option<String> = None;
    let mut person_said = String::new();

    let _ = session.media(clock.now(), LiveMedia::Activity(Activity::Started))?;
    let _ = session.media(clock.now(), LiveMedia::Audio(Bytes::from(pcm16k)))?;
    // Advance pacing ticks until both audio frames reach the fake (open + start + item + think + 2 audio = 6).
    for _ in 0..4 {
        clock.0.advance(Duration::from_millis(100));
        let reached = tokio::select! {
            biased;
            res = live_fake.settled(6) => {
                res?;
                true
            }
            res = session.turn(&clock) => {
                ensure!(matches!(res?, ControlFlow::Continue(())));
                false
            }
        };
        while let Some(ev) = session.event() {
            match ev {
                LiveEvent::PersonSaid { text, .. } => {
                    person_said.push_str(&text);
                    provider_events.push("person_said");
                }
                LiveEvent::Native(GptLiveEvent::Delegated {
                    delegation,
                    target: DelegationTarget::Decisions,
                    ..
                }) => {
                    saw_delegated = true;
                    active_delegation = Some(delegation);
                    provider_events.push("delegated");
                }
                LiveEvent::Native(GptLiveEvent::Decided {
                    delegation,
                    decision,
                    ..
                }) => {
                    if let Some(d) = delegation {
                        active_delegation = Some(d);
                    }
                    decided_tier = decision.answers.iter().find_map(|ans| match ans {
                        Answer::Choice {
                            name,
                            choice: ChoiceValue::String(label),
                            ..
                        } if name.as_deref() == Some("helper") => Some(label.clone()),
                        _ => None,
                    });
                    provider_events.push("decided");
                }
                LiveEvent::Error(err) => {
                    bail!("unexpected live error during audio playback: {err}")
                }
                _ => {}
            }
        }
        if reached {
            break;
        }
    }
    let _ = session.media(clock.now(), LiveMedia::Activity(Activity::Ended))?;

    // 4. Receive transcript + Delegated + Decided, close utterance on quiet ticks, run observed helper turn.
    while !(saw_delegated && decided_tier.is_some()) {
        ensure!(matches!(
            session.turn(&clock).await?,
            ControlFlow::Continue(())
        ));
        while let Some(ev) = session.event() {
            match ev {
                LiveEvent::PersonSaid { text, .. } => {
                    person_said.push_str(&text);
                    provider_events.push("person_said");
                }
                LiveEvent::Native(GptLiveEvent::Delegated {
                    delegation,
                    target: DelegationTarget::Decisions,
                    ..
                }) => {
                    saw_delegated = true;
                    active_delegation = Some(delegation);
                    provider_events.push("delegated");
                }
                LiveEvent::Native(GptLiveEvent::Decided {
                    delegation,
                    decision,
                    ..
                }) => {
                    if let Some(d) = delegation {
                        active_delegation = Some(d);
                    }
                    decided_tier = decision.answers.iter().find_map(|ans| match ans {
                        Answer::Choice {
                            name,
                            choice: ChoiceValue::String(label),
                            ..
                        } if name.as_deref() == Some("helper") => Some(label.clone()),
                        _ => None,
                    });
                    provider_events.push("decided");
                }
                LiveEvent::Error(err) => bail!("unexpected live error before decision: {err}"),
                _ => {}
            }
        }
    }
    // Advance past the 400 ms quiet window until Utterances emits `PersonSaid`.
    for _ in 0..4 {
        if !person_said.is_empty() {
            break;
        }
        clock.0.advance(Duration::from_millis(450));
        ensure!(matches!(
            session.turn(&clock).await?,
            ControlFlow::Continue(())
        ));
        while let Some(ev) = session.event() {
            if let LiveEvent::PersonSaid { text, .. } = ev {
                person_said.push_str(&text);
                provider_events.push("person_said");
            }
        }
    }
    ensure!(
        person_said.contains("Sam"),
        "expected PersonSaid containing Sam, got `{person_said}`"
    );
    ensure!(
        decided_tier.as_deref() == Some("LIGHT"),
        "expected scripted LIGHT decision, got {decided_tier:?}"
    );

    // Run observed helper Responses turn with OutputSchema + Deadline + save_answer tool.
    let http_observer = Arc::new(HttpAuditObserver::default());
    let observed_http = Observed::new(rig_reqwest::shared());
    let helper_model = helper_cfg
        .connect(DynHttpClient::new(observed_http))
        .completion("gpt-6.2-sol")
        .layer(Deadline::total(Duration::from_secs(30)));
    let save_tool = ToolDefinition::new(
        "save_answer".try_into()?,
        "Save one field to the in-memory form.",
        json!({
            "type": "object",
            "properties": {
                "field": {"type": "string"},
                "value": {"type": "string"}
            },
            "required": ["field", "value"],
            "additionalProperties": false
        }),
    );
    let schema: schemars::Schema = serde_json::from_value(json!({
        "type": "object",
        "properties": {"status": {"type": "string"}},
        "required": ["status"],
        "additionalProperties": false
    }))?;
    let mut helper_req = CompletionRequest::new(Message::user(format!(
        "Caller said: {person_said} Save the name field."
    )));
    helper_req.tools = vec![save_tool.into()];
    helper_req.output_schema = Some(OutputSchema::named("helper_result", schema));
    let http_observer_dyn: Arc<dyn Observer> = Arc::clone(&http_observer) as Arc<dyn Observer>;
    let helper_reply = observing(http_observer_dyn, helper_model.call(helper_req)).await?;
    for call in helper_reply.tool_calls() {
        if call.function.name == "save_answer" {
            save_calls = save_calls.saturating_add(1);
            if let (Some(field), Some(val)) = (
                call.function.arguments.get("field").and_then(Value::as_str),
                call.function.arguments.get("value").and_then(Value::as_str),
            ) {
                form.insert(field.to_owned(), val.to_owned());
            }
        }
    }
    ensure!(save_calls == 1, "expected exactly 1 save_answer call");
    ensure!(form.get("name").map(String::as_str) == Some("Sam Rivera"));

    // 5. Send Commentary about the delegation, read Accepted + reply asking for address + Usage.
    let ControlFlow::Continue(commentary_cmd) = session.native(
        clock.now(),
        GptLiveControl::Context {
            channel: ContextChannel::Commentary,
            text: "The name Sam Rivera was saved. Ask for the address.".into(),
            about: active_delegation,
        },
    )?
    else {
        bail!("closed before commentary");
    };
    let (mut commentary_ack, mut saw_usage) = (false, false);
    while !(commentary_ack && saw_usage) {
        ensure!(matches!(
            session.turn(&clock).await?,
            ControlFlow::Continue(())
        ));
        while let Some(ev) = session.event() {
            match ev {
                LiveEvent::Accepted { command, .. } if command == commentary_cmd => {
                    commentary_ack = true;
                }
                LiveEvent::Refused { command, error } => {
                    bail!("commentary command {command:?} refused: {error}");
                }
                LiveEvent::Said { text, .. } => assistant_text.push_str(&text),
                LiveEvent::Usage { usage, .. } => {
                    ensure!(usage.input_tokens == Some(120) && usage.output_tokens == Some(45));
                    saw_usage = true;
                }
                LiveEvent::Error(err) => bail!("unexpected live error after commentary: {err}"),
                _ => {}
            }
        }
    }
    ensure!(
        assistant_text.to_ascii_lowercase().contains("address"),
        "expected assistant reply asking for address, got `{assistant_text}`"
    );

    // 6. Mute(true), Mute(false), and clean Close.
    let ControlFlow::Continue(mute_cmd) =
        session.native(clock.now(), GptLiveControl::Mute(true))?
    else {
        bail!("closed before Mute(true)");
    };
    let mut muted_states = Vec::new();
    let mut mute_ack = false;
    while !(mute_ack && !muted_states.is_empty()) {
        ensure!(matches!(
            session.turn(&clock).await?,
            ControlFlow::Continue(())
        ));
        while let Some(ev) = session.event() {
            match ev {
                LiveEvent::Accepted { command, .. } if command == mute_cmd => mute_ack = true,
                LiveEvent::Refused { command, error } => {
                    bail!("mute command {command:?} refused: {error}");
                }
                LiveEvent::Native(GptLiveEvent::Muted(m)) => muted_states.push(m),
                _ => {}
            }
        }
    }
    let ControlFlow::Continue(unmute_cmd) =
        session.native(clock.now(), GptLiveControl::Mute(false))?
    else {
        bail!("closed before Mute(false)");
    };
    let mut unmute_ack = false;
    while !(unmute_ack && muted_states.len() >= 2) {
        ensure!(matches!(
            session.turn(&clock).await?,
            ControlFlow::Continue(())
        ));
        while let Some(ev) = session.event() {
            match ev {
                LiveEvent::Accepted { command, .. } if command == unmute_cmd => unmute_ack = true,
                LiveEvent::Refused { command, error } => {
                    bail!("unmute command {command:?} refused: {error}");
                }
                LiveEvent::Native(GptLiveEvent::Muted(m)) => muted_states.push(m),
                _ => {}
            }
        }
    }
    ensure!(muted_states == vec![true, false]);

    let _ = session.control(clock.now(), LiveControl::Close)?;
    let mut ended_reason = None;
    while matches!(session.turn(&clock).await?, ControlFlow::Continue(())) {
        while let Some(ev) = session.event() {
            if let LiveEvent::Ended(r) = ev {
                ended_reason = Some(r);
            }
        }
    }
    while let Some(ev) = session.event() {
        if let LiveEvent::Ended(r) = ev {
            ended_reason = Some(r);
        }
    }
    ensure!(ended_reason.as_deref() == Some("complete"));

    // Verify structured observer observations & zero credential leakage across BOTH observers.
    {
        let live = live_observer
            .audit
            .lock()
            .map_err(|_| anyhow::anyhow!("live observer lock poisoned"))?;
        ensure!(live.saw_startup, "live observer must observe Startup frame");
        for expected in [
            "decision.item.create",
            "session.thinking.append",
            "session.commentary.append",
            "session.input_audio.mute",
            "session.input_audio.unmute",
            "session.close",
        ] {
            ensure!(
                live.sent_types.contains(expected),
                "live observer missing Sent frame `{expected}`: {:?}",
                live.sent_types
            );
        }
        ensure!(
            live.received_count >= 6,
            "live observer must record received server frames, got {}",
            live.received_count
        );
        ensure!(
            live.raw_frames.iter().all(|f| !f.contains(secret_key)),
            "live observer must never leak credentials"
        );
    }
    {
        let http = http_observer
            .audit
            .lock()
            .map_err(|_| anyhow::anyhow!("http observer lock poisoned"))?;
        ensure!(
            http.statuses == vec![200],
            "http observer must observe HTTP 200 status, got {:?}",
            http.statuses
        );
        ensure!(
            http.request_bodies.len() == 1
                && http.request_bodies.first().is_some_and(|b| {
                    b.contains("gpt-6.2-sol")
                        && b.contains("save_answer")
                        && b.contains("My name is Sam Rivera.")
                }),
            "http observer must capture the Responses request body containing model, tool, and transcript"
        );
        ensure!(
            http.request_bodies.iter().all(|b| !b.contains(secret_key))
                && http.other_logs.iter().all(|l| !l.contains(secret_key)),
            "http observer must never leak credentials"
        );
    }

    // Verify provider event ordering (delegated strictly before decided).
    let delegated_pos = provider_events
        .iter()
        .position(|e| *e == "delegated")
        .ok_or_else(|| anyhow::anyhow!("missing delegated event"))?;
    let decided_pos = provider_events
        .iter()
        .position(|e| *e == "decided")
        .ok_or_else(|| anyhow::anyhow!("missing decided event"))?;
    ensure!(
        delegated_pos < decided_pos,
        "delegated must precede decided: {provider_events:?}"
    );

    let _ = helper_fake.finish().await?;
    let live_log = live_fake.finish().await?;
    let audio_frames = live_log
        .iter()
        .filter(|f| {
            f.value.get("type").and_then(Value::as_str) == Some("session.input_audio.append")
        })
        .collect::<Vec<_>>();
    ensure!(
        audio_frames.len() == 2
            && audio_frames.iter().all(|f| {
                f.value
                    .get("audio")
                    .and_then(Value::as_str)
                    .is_some_and(|b64| !b64.is_empty())
            }),
        "expected 2 non-empty paced input_audio.append frames, got {}",
        audio_frames.len()
    );
    Ok(())
}
