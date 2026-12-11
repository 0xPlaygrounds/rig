//! End-to-end capstone proof combining GPT Live (`gpt-live-1.1`, voice `marin`,
//! 16 kHz wall-time paced `InputTrack`, duplex `ReplyBoundary`, `Utterances`,
//! `Delegation::Decisions` on `gpt-6-luna`, seeded two-turn `history`,
//! `store: false`, `LinkObserver`, `DecisionItem`, `ContextChannel::Thinking`,
//! committed `name_sam_rivera.wav` clip with `PersonActivity` marks, an
//! `Observed` Responses helper turn with `OutputSchema` + `StallPolicy` +
//! `save_answer` in-memory form tool, `ContextChannel::Commentary`, `Usage`,
//! `Mute(true)` / `Mute(false)`, and clean `Close`).

use std::collections::BTreeMap;
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Result, ensure};
use bytes::Bytes;
use rig_core::completion::{CompletionRequest, OutputSchema, ToolDefinition};
use rig_core::decision::{Answer, ChoiceOption, ChoiceValue, Question};
use rig_core::driver::StallPolicy;
use rig_core::http_client::DynHttpClient;
use rig_core::link::socket::Sockets;
use rig_core::live::{
    Activity, AudioFormat, CaptionAdmission, ContextChannel, DecisionItem, Delegation,
    DelegationTarget, HistoryItem, InputTrack, LinkObservation, LinkObserver, LiveControl,
    LiveEvent, LiveMedia, LiveOptions, LiveSetup, Pacing, ReplyBoundary, Utterances, VoiceId,
};
use rig_core::message::Message;
use rig_core::providers::openai::gpt_live::GptLive;
use rig_core::providers::openai::{GPT_LIVE_1_1, OpenAIConfig};
use rig_core::session::{Clock as SessionClock, LinkSession};
use rig_http::observer::{Observation, Observed, Observer, observing};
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

#[derive(Default)]
struct LiveAuditObserver {
    events: Mutex<Vec<String>>,
}

impl LinkObserver for LiveAuditObserver {
    fn observe(&self, event: LinkObservation<'_>) {
        let line = format!("{event:?}");
        if let Ok(mut guard) = self.events.lock() {
            guard.push(line);
        }
    }
}

#[derive(Default)]
struct HttpAuditObserver {
    events: Mutex<Vec<String>>,
}

impl Observer for HttpAuditObserver {
    fn observe(&self, event: Observation<'_>) {
        let line = format!("{event:?}");
        if let Ok(mut guard) = self.events.lock() {
            guard.push(line);
        }
    }
}

fn load_name_sam_rivera_pcm16_16k() -> Result<Vec<u8>> {
    // Committed 8 kHz WAV clip in rig-cassette/fixtures/clips/name_sam_rivera.wav,
    // upsampled 2x by linear sample duplication to 16 kHz PCM16 for GPT Live input.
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
    let clock = FakeClock(Clock::new());
    let pcm16k = load_name_sam_rivera_pcm16_16k()?;
    ensure!(pcm16k.len() == AudioFormat::PCM_16K.bytes_for(Duration::from_millis(200)));

    // 1. Helper Responses HTTP fake (observed + StallPolicy + OutputSchema + save_answer tool).
    let helper_script = Script::new()
        .expect_open(json!({
            "method": "POST",
            "path": "/v1/responses",
            "body": {
                "model": "gpt-6.2-sol",
                "text": {"format": {"type": "json_schema", "name": "helper_result"}}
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
                "store": false
            }
        }))
        .send([json!({
            "type": "session.started",
            "session": {"id": "live_cap_1", "model": "gpt-live-1.1"}
        })])
        // Step 2: decision item + thinking append receipts BEFORE audio clip.
        .expect(json!({"type": "decision.item.create", "client_event_id": "c-1"}))
        .send([json!({
            "type": "decision.item.created",
            "client_event_id": "c-1",
            "item": {"id": "di_cap_1"}
        })])
        .expect(json!({"type": "session.thinking.append", "client_event_id": "c-2"}))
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
        // Step 5: commentary about the delegation -> accepted -> assistant asks for address!
        .expect(json!({
            "type": "session.commentary.append",
            "client_event_id": "c-3",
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
        .expect(json!({"type": "session.input_audio.mute", "client_event_id": "c-4"}))
        .send([json!({"type": "session.muted", "client_event_id": "c-4"})])
        .expect(json!({"type": "session.input_audio.unmute", "client_event_id": "c-5"}))
        .send([json!({"type": "session.unmuted", "client_event_id": "c-5"})])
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
        delegation: Delegation::Decisions {
            model: "gpt-6-luna".into(),
            questions: vec![Question::choice(
                Some("helper".into()),
                "Choose LIGHT or HEAVY helper work.",
                vec![ChoiceOption::new("LIGHT"), ChoiceOption::new("HEAVY")],
            )],
        },
        history: vec![
            HistoryItem::Person("Hello, I need to complete the form.".into()),
            HistoryItem::Assistant("Sure, what is your full name?".into()),
        ],
        store: Some(false),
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
        .with_options(LiveOptions::gpt_live())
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

    let mut milestones: Vec<&'static str> = Vec::new();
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
            if matches!(ev, LiveEvent::Ready { .. }) {
                ready = true;
            }
        }
    }

    // 2. Add decision item + thinking append; wait for BOTH receipts before clip playback.
    let ControlFlow::Continue(item_cmd) = session.control(
        clock.now(),
        LiveControl::AddDecisionItem(DecisionItem::user(
            "Workspace: the form shows the Name field.",
        )),
    )?
    else {
        anyhow::bail!("closed before item");
    };
    let ControlFlow::Continue(think_cmd) = session.control(
        clock.now(),
        LiveControl::Context {
            channel: ContextChannel::Thinking,
            text: "Workspace: the form shows the Name field.".into(),
            about: None,
        },
    )?
    else {
        anyhow::bail!("closed before thinking");
    };
    let (mut item_ack, mut think_ack) = (false, false);
    while !(item_ack && think_ack) {
        ensure!(matches!(
            session.turn(&clock).await?,
            ControlFlow::Continue(())
        ));
        while let Some(ev) = session.event() {
            if let LiveEvent::Accepted { command, .. } = ev {
                if command == item_cmd {
                    item_ack = true;
                }
                if command == think_cmd {
                    think_ack = true;
                }
            }
        }
    }
    milestones.push("setup_receipts");

    // 3. Play name_sam_rivera.wav (200 ms @ 16 kHz) with PersonActivity marks and wall-time ticks.
    let _ = session.media(clock.now(), LiveMedia::Activity(Activity::Started))?;
    let _ = session.media(clock.now(), LiveMedia::Audio(Bytes::from(pcm16k)))?;
    let _ = session.media(clock.now(), LiveMedia::Activity(Activity::Ended))?;
    // Advance two 100 ms pacing ticks so both audio frames flush to the fake!
    for _ in 0..2 {
        clock.0.advance(Duration::from_millis(100));
        let _ = session.turn(&clock).await?;
    }

    // 4. Receive transcript + Delegated + Decided, close utterance on quiet tick, run observed helper turn!
    let mut saw_delegated = false;
    let mut decided_tier: Option<String> = None;
    let mut active_delegation: Option<String> = None;
    let mut person_said = String::new();

    while !(saw_delegated && decided_tier.is_some()) {
        ensure!(matches!(
            session.turn(&clock).await?,
            ControlFlow::Continue(())
        ));
        while let Some(ev) = session.event() {
            match ev {
                LiveEvent::PersonSaid { text, .. } => {
                    person_said.push_str(&text);
                    milestones.push("person_said");
                }
                LiveEvent::Delegated {
                    delegation,
                    target: DelegationTarget::Decisions,
                    ..
                } => {
                    saw_delegated = true;
                    active_delegation = Some(delegation);
                    milestones.push("delegated");
                }
                LiveEvent::Decided {
                    delegation,
                    decision,
                    ..
                } => {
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
                    milestones.push("decided");
                }
                _ => {}
            }
        }
    }
    // Advance quiet window (400 ms) so Utterances emits `PersonSaid` containing "Sam".
    if person_said.is_empty() {
        clock.0.advance(Duration::from_millis(450));
        let _ = session.turn(&clock).await?;
        while let Some(ev) = session.event() {
            if let LiveEvent::PersonSaid { text, .. } = ev {
                person_said.push_str(&text);
                milestones.push("person_said");
            }
        }
    }
    ensure!(
        person_said.contains("Sam"),
        "expected PersonSaid containing Sam, got `{person_said}`"
    );
    ensure!(
        matches!(decided_tier.as_deref(), Some("LIGHT" | "HEAVY")),
        "expected LIGHT or HEAVY decision, got {decided_tier:?}"
    );

    // Run observed helper Responses turn with OutputSchema + StallPolicy + save_answer tool!
    let http_observer = Arc::new(HttpAuditObserver::default());
    let observed_http = Observed::new(rig_reqwest::shared());
    let helper_model = helper_cfg
        .connect(DynHttpClient::new(observed_http))
        .completion("gpt-6.2-sol")
        .layer(StallPolicy::new(Duration::from_secs(30)));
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
    let mut helper_req = CompletionRequest::new(Message::user(
        "Caller said: My name is Sam Rivera. Save the name field.",
    ));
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
    milestones.push("form_saved");

    // 5. Send Commentary about the delegation, read Accepted + reply asking for address + Usage.
    let ControlFlow::Continue(commentary_cmd) = session.control(
        clock.now(),
        LiveControl::Context {
            channel: ContextChannel::Commentary,
            text: "The name Sam Rivera was saved. Ask for the address.".into(),
            about: active_delegation,
        },
    )?
    else {
        anyhow::bail!("closed before commentary");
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
                    milestones.push("commentary_accepted");
                }
                LiveEvent::Said { text, .. } => assistant_text.push_str(&text),
                LiveEvent::Usage { usage, .. } => {
                    ensure!(usage.input_tokens == Some(120) && usage.output_tokens == Some(45));
                    saw_usage = true;
                }
                _ => {}
            }
        }
    }
    ensure!(
        assistant_text.to_ascii_lowercase().contains("address"),
        "expected assistant reply asking for address, got `{assistant_text}`"
    );

    // 6. Mute(true), Mute(false), and clean Close.
    let _ = session.control(clock.now(), LiveControl::Mute(true))?;
    let mut muted_states = Vec::new();
    while muted_states.is_empty() {
        ensure!(matches!(
            session.turn(&clock).await?,
            ControlFlow::Continue(())
        ));
        while let Some(ev) = session.event() {
            if let LiveEvent::Muted(m) = ev {
                muted_states.push(m);
            }
        }
    }
    let _ = session.control(clock.now(), LiveControl::Mute(false))?;
    while muted_states.len() < 2 {
        ensure!(matches!(
            session.turn(&clock).await?,
            ControlFlow::Continue(())
        ));
        while let Some(ev) = session.event() {
            if let LiveEvent::Muted(m) = ev {
                muted_states.push(m);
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

    // Verify observer coverage & zero credential leakage across BOTH observers!
    let live_log = live_observer
        .events
        .lock()
        .map(|g| g.join("\n"))
        .unwrap_or_default();
    let http_log = http_observer
        .events
        .lock()
        .map(|g| g.join("\n"))
        .unwrap_or_default();
    ensure!(
        !live_log.is_empty(),
        "live observer must see session frames"
    );
    ensure!(
        !http_log.is_empty(),
        "http observer must see helper attempt"
    );
    ensure!(
        !live_log.contains(secret_key) && !http_log.contains(secret_key),
        "observers must NEVER leak credentials"
    );

    // Verify milestone ordering (setup receipts before delegation/decision/save/commentary).
    let pos = |label: &str| milestones.iter().position(|m| *m == label);
    ensure!(pos("setup_receipts") < pos("delegated"));
    ensure!(pos("delegated") < pos("decided"));
    ensure!(pos("decided") < pos("form_saved"));
    ensure!(pos("form_saved") < pos("commentary_accepted"));

    let _ = helper_fake.finish().await?;
    let _ = live_fake.finish().await?;
    Ok(())
}
