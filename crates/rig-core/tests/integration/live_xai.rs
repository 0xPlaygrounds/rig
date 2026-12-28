//! Offline loopback WebSocket integration tests for xAI Grok Voice Agent
//! (`/v1/realtime` dial, xAI `session.update` wire shape, configurable audio
//! formats, `response.audio.delta` + `response.audio_transcript.delta`, tool
//! calling, `RealtimeControl::SetLanguage` via `language_hint`, and observer
//! audio/credential scrubbing).

use std::ops::ControlFlow;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Result, ensure};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use rig_core::completion::ToolDefinition;
use rig_core::link::socket::Sockets;
use rig_core::live::{
    AudioFormat, LanguageTag, LinkObservation, LinkObserver, LiveControl, LiveEvent, LiveMedia,
    LiveSetup, ReplyEndReason, ReplyStatus, VoiceId,
};
use rig_core::message::ToolName;
use rig_core::providers::openai::OpenAIConfig;
use rig_core::providers::xai;
use rig_core::providers::xai::live::RealtimeControl;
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

#[derive(Default)]
struct AuditObserver {
    frames: Mutex<Vec<String>>,
}

impl LinkObserver for AuditObserver {
    fn observe(&self, observation: LinkObservation<'_>) {
        if let Ok(mut guard) = self.frames.lock() {
            match observation {
                LinkObservation::Startup { frame }
                | LinkObservation::Sent { frame, .. }
                | LinkObservation::Received { frame } => guard.push(frame.to_owned()),
                other => guard.push(format!("{other:?}")),
            }
        }
    }
}

#[tokio::test]
async fn grok_voice_round_trips_audio_tool_call_language_hint_and_scrubs_observer() -> Result<()> {
    let secret = "xai-canary-secret-998877";
    let audio_100ms_b64 = STANDARD.encode(vec![0x22_u8; 3_200]); // 100 ms @ 16 kHz PCM16

    let script = Script::new()
        .expect_open(json!({
            "upgrade": "websocket",
            "path": "/v1/realtime",
            "headers": {"authorization": format!("Bearer {secret}")}
        }))
        .send([json!({"type": "conversation.created"})])
        .expect(json!({
            "type": "session.update",
            "session": {
                "voice": "Ara",
                "instructions": "Answer concisely.",
                "turn_detection": {"type": "server_vad"},
                "audio": {
                    "input": {"format": {"type": "audio/pcm", "rate": 16000}},
                    "output": {"format": {"type": "audio/pcm", "rate": 16000}}
                }
            }
        }))
        .send([json!({
            "type": "session.updated",
            "session": {
                "id": "xai_live_1",
                "model": "grok-voice-latest",
                "voice": "Ara",
                "turn_detection": {"type": "server_vad"}
            }
        })])
        .expect(json!({"type": "input_audio_buffer.append"}))
        .send([
            json!({"type": "input_audio_buffer.speech_started"}),
            json!({"type": "input_audio_buffer.speech_stopped"}),
            json!({
                "type": "conversation.item.input_audio_transcription.completed",
                "transcript": "What is the weather in Austin?"
            }),
            json!({"type": "response.created", "response": {"id": "resp_1"}}),
            json!({
                "type": "response.function_call_arguments.done",
                "response_id": "resp_1",
                "call_id": "call_weather_1",
                "name": "get_weather",
                "arguments": "{\"city\":\"Austin\"}"
            }),
            json!({"type": "response.done", "response": {"id": "resp_1", "status": "completed"}}),
        ])
        .expect(json!({
            "type": "conversation.item.create",
            "item": {
                "type": "function_call_output",
                "call_id": "call_weather_1",
                "output": "{\"temp_f\":76}"
            }
        }))
        .expect(json!({"type": "response.create"}))
        .send([
            json!({"type": "response.created", "response": {"id": "resp_2"}}),
            json!({
                "type": "response.audio.delta",
                "response_id": "resp_2",
                "item_id": "item_2",
                "content_index": 0,
                "delta": audio_100ms_b64
            }),
            json!({
                "type": "response.audio_transcript.delta",
                "response_id": "resp_2",
                "delta": "It is 76 degrees in Austin."
            }),
            json!({"type": "response.done", "response": {"id": "resp_2", "status": "completed"}}),
        ])
        .expect(json!({
            "type": "session.update",
            "event_id": "xai-2",
            "session": {
                "audio": {
                    "input": {
                        "transcription": {"language_hint": "es"}
                    }
                }
            }
        }))
        .send([json!({
            "type": "session.updated",
            "event_id": "evt_lang_ack",
            "session": {
                "audio": {
                    "input": {
                        "transcription": {"language_hint": "es"}
                    }
                }
            }
        })])
        .close(1000, "");

    let clock = FakeClock(Clock::new());
    let fake = Fake::start(Protocol::OpenAiRealtime, script, &clock.0).await?;
    let cfg = OpenAIConfig::with_key(&xai::DIALECT, secret).with_base_url(fake.http_url());
    let dial = xai::live::socket(&cfg, xai::GROK_VOICE_LATEST)?;
    ensure!(
        dial.uri()
            .to_string()
            .ends_with("/v1/realtime?model=grok-voice-latest")
    );

    let weather_tool = ToolDefinition {
        name: ToolName::new("get_weather")?,
        description: "Look up local weather".into(),
        parameters: json!({
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
        }),
        annotations: Default::default(),
        strict: None,
        provenance: None,
    };
    let setup = LiveSetup {
        model: xai::GROK_VOICE_LATEST.into(),
        instructions: "Answer concisely.".into(),
        voice: Some(VoiceId::Named("Ara".into())),
        tools: vec![weather_tool],
        ..LiveSetup::default()
    };
    let machine = xai::live::new(setup).with_audio_format(AudioFormat::PCM_16K);
    let observer = Arc::new(AuditObserver::default());
    let sockets = Sockets::new(TungsteniteClient::new());
    let mut session = LinkSession::open_validated(machine, &sockets, dial)?
        .with_observer(Arc::clone(&observer) as Arc<dyn LinkObserver>);

    let mut events = Vec::new();
    let mut sent_mic = false;
    let mut answered_tool = false;
    let mut lang_cmd = None;
    let mut saw_lang_ack = false;

    while matches!(session.turn(&clock).await?, ControlFlow::Continue(())) {
        while let Some(ev) = session.event() {
            match &ev {
                LiveEvent::Ready { .. } if !sent_mic => {
                    sent_mic = true;
                    let _ = session.media(
                        clock.now(),
                        LiveMedia::Audio(Bytes::from(vec![0x10_u8; 640])),
                    )?;
                }
                LiveEvent::ToolCall {
                    reply, call, name, ..
                } if call == "call_weather_1" && name == "get_weather" && !answered_tool => {
                    answered_tool = true;
                    let _ = session.control(
                        clock.now(),
                        LiveControl::ToolResult {
                            reply: *reply,
                            call: call.clone(),
                            output: "{\"temp_f\":76}".into(),
                        },
                    )?;
                }
                LiveEvent::ReplyEnded {
                    reply: 2,
                    status: ReplyStatus::Completed,
                    why: ReplyEndReason::Provider,
                } if lang_cmd.is_none() => {
                    if let ControlFlow::Continue(id) = session.native(
                        clock.now(),
                        RealtimeControl::SetLanguage(LanguageTag::new("es")?),
                    )? {
                        lang_cmd = Some(id);
                    }
                }
                LiveEvent::Accepted { command, .. } if Some(*command) == lang_cmd => {
                    saw_lang_ack = true;
                }
                _ => {}
            }
            events.push(ev);
        }
    }
    while let Some(ev) = session.event() {
        if matches!(&ev, LiveEvent::Accepted { command, .. } if Some(*command) == lang_cmd) {
            saw_lang_ack = true;
        }
        events.push(ev);
    }

    ensure!(
        saw_lang_ack,
        "expected Accepted receipt for xAI SetLanguage"
    );
    ensure!(
        events.iter().any(
            |ev| matches!(ev, LiveEvent::Heard { text: t, done: true, .. } if t.contains("Austin"))
        ),
        "expected person transcript: {events:?}"
    );
    ensure!(
        events
            .iter()
            .any(|ev| matches!(ev, LiveEvent::Audio(chunk) if chunk.reply == 2 && chunk.data.len() == 3_200)),
        "expected 16 kHz output audio chunk on reply 2: {events:?}"
    );
    ensure!(
        events.iter().any(
            |ev| matches!(ev, LiveEvent::Said { reply: 2, text, .. } if text.contains("76 degrees"))
        ),
        "expected assistant transcript on reply 2: {events:?}"
    );

    {
        let observed = observer
            .frames
            .lock()
            .map_err(|_| anyhow::anyhow!("observer lock poisoned"))?;
        ensure!(
            observed.iter().any(|f| f.contains("session.updated"))
                && observed
                    .iter()
                    .any(|f| f.contains("response.audio_transcript.delta")),
            "observer must receive non-audio session and transcript frames: {observed:?}"
        );
        ensure!(
            observed.iter().all(|f| !f.contains(secret)),
            "observer must never receive xAI credentials"
        );
        ensure!(
            observed.iter().all(|f| {
                !f.contains("response.audio.delta")
                    && !f.contains(&audio_100ms_b64)
                    && !f.contains("input_audio_buffer.append")
            }),
            "observer with default observe_audio: false must withhold xAI audio frames"
        );
    }

    let recorded = fake.finish().await?;
    let initial_update = recorded
        .iter()
        .find(|f| f.value.get("type").and_then(Value::as_str) == Some("session.update"))
        .ok_or_else(|| anyhow::anyhow!("missing session.update"))?;
    ensure!(
        initial_update.value.pointer("/session/type").is_none(),
        "xAI session.update must not include OpenAI `type: realtime`: {}",
        initial_update.value
    );
    Ok(())
}
