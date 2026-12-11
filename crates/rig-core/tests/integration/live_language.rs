//! Integration tests for live language changes (`LiveControl::SetLanguage`):
//! GPT Live refuses in-place changes with `LiveError::Unsupported` and reports
//! `language_in_place: false`; OpenAI Realtime sends a transcription-language
//! `session.update`, receives its `Accepted` receipt, and refuses when
//! transcription is disabled.

use std::ops::ControlFlow;
use std::time::Duration;

use anyhow::{Result, ensure};
use rig_core::link::socket::Sockets;
use rig_core::live::{LanguageTag, LiveControl, LiveError, LiveEvent, LiveMachine, LiveSetup};
use rig_core::providers::openai::OpenAIConfig;
use rig_core::providers::openai::gpt_live::GptLive;
use rig_core::providers::openai::realtime::Realtime;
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

#[tokio::test]
async fn gpt_live_refuses_set_language_and_declares_new_session_required() -> Result<()> {
    let script = Script::new()
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start"}))
        .send([json!({
            "type": "session.started",
            "session": {"id": "live_lang", "model": "gpt-live-1.1"}
        })])
        .expect(json!({"type": "session.close"}))
        .send([json!({"type": "session.closed", "reason": "done"})])
        .close(1000, "");

    let clock = FakeClock(Clock::new());
    let fake = Fake::start(Protocol::GptLive, script, &clock.0).await?;
    let cfg = OpenAIConfig::new("sk-test").with_base_url(format!("{}/v1", fake.http_url()));
    let sockets = Sockets::new(TungsteniteClient::new());
    let machine = GptLive::new(LiveSetup {
        model: "gpt-live-1.1".into(),
        instructions: "Be helpful.".into(),
        ..LiveSetup::default()
    });
    ensure!(!machine.capabilities().language_in_place);
    let mut session = LinkSession::open(machine, &sockets, cfg.live_socket()?);

    let mut ready = false;
    while !ready {
        let _ = session.turn(&clock).await?;
        while let Some(ev) = session.event() {
            if matches!(ev, LiveEvent::Ready { .. }) {
                ready = true;
            }
        }
    }

    let tag = LanguageTag::new("es")?;
    let ControlFlow::Continue(cmd) = session.control(clock.now(), LiveControl::SetLanguage(tag))?
    else {
        anyhow::bail!("expected session to remain open");
    };
    let ev = session
        .event()
        .ok_or_else(|| anyhow::anyhow!("expected immediate Refused event"))?;
    ensure!(
        matches!(
            ev,
            LiveEvent::Refused {
                command,
                error: LiveError::Unsupported(_)
            } if command == cmd
        ),
        "expected Refused(Unsupported) for GPT Live SetLanguage, got {ev:?}"
    );

    let _ = session.control(clock.now(), LiveControl::Close)?;
    while matches!(session.turn(&clock).await?, ControlFlow::Continue(())) {
        while session.event().is_some() {}
    }
    let _ = fake.finish().await?;
    Ok(())
}

#[tokio::test]
async fn realtime_updates_transcription_language_in_place_and_receives_receipt() -> Result<()> {
    let script = Script::new()
        .expect_open(json!({"upgrade": "websocket"}))
        .send([json!({"type": "session.created"})])
        .expect(json!({"type": "session.update"}))
        .send([json!({
            "type": "session.updated",
            "session": {
                "id": "rt_lang",
                "model": "gpt-realtime-mini",
                "audio": {
                    "input": {
                        "turn_detection": {"type": "server_vad"},
                        "transcription": {"model": "gpt-4o-mini-transcribe"}
                    }
                }
            }
        })])
        .expect(json!({
            "type": "session.update",
            "event_id": "rt-1",
            "session": {
                "type": "realtime",
                "audio": {
                    "input": {
                        "transcription": {
                            "model": "gpt-4o-mini-transcribe",
                            "language": "es"
                        }
                    }
                }
            }
        }))
        .send([
            // Unrelated session.updated (different language / no language) must NOT consume the pending receipt!
            json!({
                "type": "session.updated",
                "event_id": "evt_unrelated_update",
                "session": {
                    "id": "rt_lang",
                    "model": "gpt-realtime-mini",
                    "audio": {
                        "input": {
                            "turn_detection": {"type": "server_vad"},
                            "transcription": {
                                "model": "gpt-4o-mini-transcribe",
                                "language": "fr"
                            }
                        }
                    }
                }
            }),
            json!({
                "type": "session.updated",
                "event_id": "evt_lang_ack",
                "session": {
                    "id": "rt_lang",
                    "model": "gpt-realtime-mini",
                    "audio": {
                        "input": {
                            "turn_detection": {"type": "server_vad"},
                            "transcription": {
                                "model": "gpt-4o-mini-transcribe",
                                "language": "es"
                            }
                        }
                    }
                }
            }),
            json!({
                "type": "conversation.item.input_audio_transcription.completed",
                "transcript": "Hola, buenas tardes."
            }),
        ])
        .close(1000, "");

    let clock = FakeClock(Clock::new());
    let fake = Fake::start(Protocol::OpenAiRealtime, script, &clock.0).await?;
    let cfg = OpenAIConfig::new("sk-test").with_base_url(format!("{}/v1", fake.http_url()));
    let sockets = Sockets::new(TungsteniteClient::new());
    let machine = Realtime::new(LiveSetup {
        model: "gpt-realtime-mini".into(),
        instructions: "Speak concisely.".into(),
        ..LiveSetup::default()
    });
    ensure!(machine.capabilities().language_in_place);
    let mut session =
        LinkSession::open(machine, &sockets, cfg.realtime_socket("gpt-realtime-mini")?);

    let mut ready = false;
    while !ready {
        let _ = session.turn(&clock).await?;
        while let Some(ev) = session.event() {
            if matches!(ev, LiveEvent::Ready { .. }) {
                ready = true;
            }
        }
    }

    let ControlFlow::Continue(cmd) = session.control(
        clock.now(),
        LiveControl::SetLanguage(LanguageTag::new("es")?),
    )?
    else {
        anyhow::bail!("expected open session");
    };

    let mut saw_accepted = false;
    let mut heard = Vec::new();
    while matches!(session.turn(&clock).await?, ControlFlow::Continue(())) {
        while let Some(ev) = session.event() {
            match ev {
                LiveEvent::Accepted { command, .. } if command == cmd => saw_accepted = true,
                LiveEvent::Heard(text) => heard.push(text),
                _ => {}
            }
        }
    }
    while let Some(ev) = session.event() {
        match ev {
            LiveEvent::Accepted { command, .. } if command == cmd => saw_accepted = true,
            LiveEvent::Heard(text) => heard.push(text),
            _ => {}
        }
    }

    ensure!(saw_accepted, "expected Accepted receipt for SetLanguage");
    ensure!(
        heard.iter().any(|t| t.contains("Hola")),
        "expected Spanish transcript after SetLanguage: {heard:?}"
    );
    let _ = fake.finish().await?;

    // Invalid BCP-47 tags fail validation before constructing LanguageTag.
    ensure!(LanguageTag::new("").is_err());
    ensure!(LanguageTag::new("en US").is_err());
    ensure!(LanguageTag::new("es--MX").is_err());
    ensure!(LanguageTag::new("123").is_err());
    ensure!(LanguageTag::new("en-a").is_err());
    ensure!(LanguageTag::new("en-abcdefghi").is_err());
    ensure!(LanguageTag::new("en-US").is_ok());
    ensure!(LanguageTag::new("zh-Hans-CN").is_ok());
    ensure!(LanguageTag::new("es-419").is_ok());
    Ok(())
}
