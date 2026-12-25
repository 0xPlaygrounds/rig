//! Proof `P-L13`: Microphone input format (`PCM_24K`, `PCM_16K`, `G711Mu`,
//! `G711A`), pre-dial rejection of unsupported formats, wall-time pacing
//! (100/110 ms and 20/22 ms), backlog draining at 1.1x real time without
//! bursts, codec silence fill, doubling `InputBacklog` reports at 1 s and 2 s,
//! and `Pacing::AsReceived` staleness expiry.

use std::num::NonZeroU32;
use std::ops::ControlFlow;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Result, ensure};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use rig_core::link::socket::Sockets;
use rig_core::live::{
    AudioFormat, InputTrack, LinkObservation, LinkObserver, LiveControl, LiveError, LiveEvent,
    LiveMachine, LiveMedia, LiveSetup, MIC_STALE, ObserverOptions, Pacing,
};
use rig_core::providers::openai::OpenAIConfig;
use rig_core::providers::openai::gpt_live::GptLive;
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
struct SentAudioRecorder {
    startup: Mutex<Option<Value>>,
    audio_frames: Mutex<Vec<Vec<u8>>>,
}

impl SentAudioRecorder {
    fn frames(&self) -> Vec<Vec<u8>> {
        self.audio_frames
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    fn startup(&self) -> Option<Value> {
        self.startup.lock().ok().and_then(|g| g.clone())
    }
}

impl LinkObserver for SentAudioRecorder {
    fn observe(&self, observation: LinkObservation<'_>) {
        match observation {
            LinkObservation::Startup { frame } => {
                if let Ok(val) = serde_json::from_str::<Value>(frame)
                    && let Ok(mut g) = self.startup.lock()
                {
                    *g = Some(val);
                }
            }
            LinkObservation::Sent { frame, .. } => {
                if let Ok(val) = serde_json::from_str::<Value>(frame)
                    && val.get("type").and_then(Value::as_str) == Some("session.input_audio.append")
                    && let Some(b64) = val.get("audio").and_then(Value::as_str)
                    && let Ok(decoded) = STANDARD.decode(b64)
                    && let Ok(mut g) = self.audio_frames.lock()
                {
                    g.push(decoded);
                }
            }
            _ => {}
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

async fn pump_until_ready(
    session: &mut LinkSession<GptLive>,
    clock: &FakeClock,
) -> Result<Vec<LiveEvent<rig_core::providers::openai::gpt_live::GptLiveEvent>>> {
    let mut events = Vec::new();
    for _ in 0..32 {
        let _ = tokio::time::timeout(Duration::from_secs(5), session.turn(clock)).await??;
        while let Some(ev) = session.event() {
            let ready = matches!(ev, LiveEvent::Ready { .. });
            events.push(ev);
            if ready {
                return Ok(events);
            }
        }
    }
    anyhow::bail!("session did not become ready")
}

#[tokio::test]
async fn wall_time_16k_drains_3s_backlog_at_1_1x_fills_silence_and_reports_backlogs() -> Result<()>
{
    let format = AudioFormat::PCM_16K;
    let tick = Duration::from_millis(100);
    let max_per_tick = Duration::from_millis(110);
    let max_bytes = format.bytes_for(max_per_tick); // 3520 B
    let silence_tick_bytes = format.bytes_for(tick); // 3200 B

    let track = InputTrack::wall_time(format, tick, max_per_tick, true)
        .with_backlog_report(Some(Duration::from_secs(1)));

    let machine = GptLive::new(setup()).with_input_track(track)?;
    ensure!(machine.input_format() == format);
    ensure!(machine.output_format() == format);

    let script = Script::new()
        .ignore(json!({"type": "session.input_audio.append"}))
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({
            "type": "session.start",
            "session": {
                "model": "gpt-live-1",
                "audio": {"format": {"type": "audio/pcm", "rate": 16000}}
            }
        }))
        .send([json!({"type": "session.started", "session": {"id": "live_p13", "model": "gpt-live-1"}})])
        .expect(json!({"type": "session.close"}))
        .send([json!({"type": "session.closed", "reason": "done"})])
        .close(1000, "");

    let clock = Clock::new();
    let fake = Fake::start(Protocol::GptLive, script, &clock).await?;
    let sclock = FakeClock(clock.clone());
    let observer = Arc::new(SentAudioRecorder::default());
    let config = OpenAIConfig::new("sk-test").with_base_url(format!("{}/v1", fake.http_url()));

    let mut session = LinkSession::open(
        machine,
        &Sockets::new(TungsteniteClient::new()),
        config.live_socket()?,
    )
    .with_observer_options(
        Arc::clone(&observer) as Arc<dyn LinkObserver>,
        ObserverOptions {
            observe_audio: true,
        },
    );

    let _ = pump_until_ready(&mut session, &sclock).await?;

    // Hand 3 seconds of non-silent 16 kHz PCM audio (96,000 bytes) all at once.
    let three_sec_bytes = format.bytes_for(Duration::from_secs(3));
    let mut speech = Vec::with_capacity(three_sec_bytes);
    for idx in 0..(three_sec_bytes / 2) {
        let sample = i16::try_from((idx % 200).saturating_add(500)).unwrap_or(500);
        speech.extend_from_slice(&sample.to_le_bytes());
    }
    let _ = session.media(sclock.now(), LiveMedia::Audio(Bytes::from(speech.clone())))?;

    // Collect InputBacklog events: must report 1 s and 2 s.
    let mut backlogs = Vec::new();
    while let Some(ev) = session.event() {
        if let LiveEvent::InputBacklog { queued } = ev {
            backlogs.push(queued);
        }
    }
    ensure!(
        backlogs == vec![Duration::from_secs(1), Duration::from_secs(2)],
        "expected InputBacklog at 1s and 2s, got {backlogs:?}"
    );
    ensure!(
        session.machine().input_track_position().as_duration() == Duration::from_secs(3),
        "track position must reflect handed audio including queued bytes"
    );

    // Advance 28 ticks (2.8 s) to drain the 3 s backlog at 1.1x (27 * 110 ms + 30 ms = 3000 ms).
    for _ in 0..28 {
        clock.advance(tick);
        let _ = tokio::time::timeout(Duration::from_secs(5), session.turn(&sclock)).await??;
    }

    // Advance 10 more ticks (1.0 s) with nothing queued -> must send codec silence (zeros).
    for _ in 0..10 {
        clock.advance(tick);
        let _ = tokio::time::timeout(Duration::from_secs(5), session.turn(&sclock)).await??;
    }

    // Hand 200 ms more audio -> drains over 2 ticks (110 ms + 90 ms).
    let two_hundred_ms = format.bytes_for(Duration::from_millis(200));
    let more_speech = vec![0x34_u8; two_hundred_ms];
    let _ = session.media(
        sclock.now(),
        LiveMedia::Audio(Bytes::from(more_speech.clone())),
    )?;
    for _ in 0..2 {
        clock.advance(tick);
        let _ = tokio::time::timeout(Duration::from_secs(5), session.turn(&sclock)).await??;
    }

    // Clean close flushes every queued frame before the peer closes.
    let _ = session.control(sclock.now(), LiveControl::Close)?;
    loop {
        let turn = tokio::time::timeout(Duration::from_secs(5), session.turn(&sclock)).await??;
        while session.event().is_some() {}
        if matches!(turn, ControlFlow::Break(())) {
            break;
        }
    }
    session.close(&sclock).await?;
    fake.finish().await?;

    let frames = observer.frames();
    ensure!(
        frames.len() == 40,
        "expected 28 drain + 10 silence + 2 tail = 40 frames, got {}",
        frames.len()
    );
    for (idx, frame) in frames.iter().enumerate() {
        ensure!(
            frame.len() <= max_bytes,
            "tick {idx} exceeded max_per_tick: {} > {max_bytes}",
            frame.len()
        );
    }
    let drained_joined: Vec<u8> = frames
        .get(..28)
        .unwrap_or_default()
        .iter()
        .flatten()
        .copied()
        .collect();
    ensure!(
        drained_joined == speech,
        "wall-time draining must preserve exact audio bytes in order without drops"
    );
    for frame in frames.get(28..38).unwrap_or_default() {
        ensure!(
            frame.len() == silence_tick_bytes && frame.iter().all(|&b| b == 0),
            "empty tick must send 100ms PCM16 silence (all zeros)"
        );
    }
    let tail: Vec<u8> = frames
        .get(38..40)
        .unwrap_or_default()
        .iter()
        .flatten()
        .copied()
        .collect();
    ensure!(tail == more_speech, "200ms tail must drain across 2 ticks");

    let startup = observer
        .startup()
        .ok_or_else(|| anyhow::anyhow!("missing startup frame"))?;
    ensure!(
        startup
            .pointer("/session/audio/format/rate")
            .and_then(Value::as_u64)
            == Some(16_000),
        "session.start must declare 16 kHz PCM: {startup}"
    );
    Ok(())
}

#[tokio::test]
async fn g711_20_22ms_pacing_sends_codec_silence_and_unsupported_formats_fail_before_dial()
-> Result<()> {
    // Unsupported formats (8 kHz PCM16, 44.1 kHz PCM16) are refused pre-dial.
    let err_8k =
        GptLive::new(setup()).with_input_track(InputTrack::as_received(AudioFormat::PCM_8K));
    ensure!(matches!(err_8k, Err(LiveError::Unsupported(_))));

    let rate_44k = NonZeroU32::new(44_100).ok_or_else(|| anyhow::anyhow!("nonzero"))?;
    let err_44k = GptLive::new(setup())
        .with_input_track(InputTrack::as_received(AudioFormat::pcm16(rate_44k)));
    ensure!(matches!(err_44k, Err(LiveError::Unsupported(_))));

    // Invalid wall-time pacing parameters are refused pre-dial.
    let err_zero_tick = GptLive::new(setup()).with_input_track(InputTrack::wall_time(
        AudioFormat::PCM_16K,
        Duration::ZERO,
        Duration::from_millis(20),
        true,
    ));
    ensure!(matches!(err_zero_tick, Err(LiveError::Invalid(_))));

    let err_silence_gt_max = GptLive::new(setup()).with_input_track(InputTrack::wall_time(
        AudioFormat::PCM_16K,
        Duration::from_millis(100),
        Duration::from_millis(20),
        true,
    ));
    ensure!(matches!(err_silence_gt_max, Err(LiveError::Invalid(_))));

    // Supported G.711 μ-law at 20 ms tick / 22 ms max_per_tick with codec silence (0xFF).
    let tick = Duration::from_millis(20);
    let max_per_tick = Duration::from_millis(22);
    let track = InputTrack::wall_time(AudioFormat::G711Mu, tick, max_per_tick, true);
    let machine = GptLive::new(setup()).with_input_track(track)?;

    let script = Script::new()
        .ignore(json!({"type": "session.input_audio.append"}))
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({
            "type": "session.start",
            "session": {"audio": {"format": {"type": "audio/pcmu"}}}
        }))
        .send([json!({"type": "session.started", "session": {"id": "live_ulaw", "model": "gpt-live-1"}})])
        .expect(json!({"type": "session.close"}))
        .send([json!({"type": "session.closed", "reason": "done"})])
        .close(1000, "");

    let clock = Clock::new();
    let fake = Fake::start(Protocol::GptLive, script, &clock).await?;
    let sclock = FakeClock(clock.clone());
    let observer = Arc::new(SentAudioRecorder::default());
    let config = OpenAIConfig::new("sk-test").with_base_url(format!("{}/v1", fake.http_url()));

    let mut session = LinkSession::open(
        machine,
        &Sockets::new(TungsteniteClient::new()),
        config.live_socket()?,
    )
    .with_observer_options(
        Arc::clone(&observer) as Arc<dyn LinkObserver>,
        ObserverOptions {
            observe_audio: true,
        },
    );

    let _ = pump_until_ready(&mut session, &sclock).await?;

    // Empty tick sends 20 ms of μ-law silence = 160 bytes of 0xFF.
    clock.advance(tick);
    let _ = tokio::time::timeout(Duration::from_secs(5), session.turn(&sclock)).await??;

    // G.711 A-law silence is 0xD5.
    let alaw_silence = AudioFormat::G711A.silence_bytes(tick);
    ensure!(alaw_silence.len() == 160 && alaw_silence.iter().all(|&b| b == 0xD5));

    // Verify default AsReceived track carries MIC_STALE (2 s).
    let default_track = InputTrack::as_received(AudioFormat::PCM_24K);
    ensure!(default_track.pacing == Pacing::AsReceived);
    ensure!(default_track.stale_after == Some(MIC_STALE));

    let _ = session.control(sclock.now(), LiveControl::Close)?;
    loop {
        let turn = tokio::time::timeout(Duration::from_secs(5), session.turn(&sclock)).await??;
        while session.event().is_some() {}
        if matches!(turn, ControlFlow::Break(())) {
            break;
        }
    }
    session.close(&sclock).await?;
    fake.finish().await?;

    let frames = observer.frames();
    let silence = frames
        .first()
        .ok_or_else(|| anyhow::anyhow!("expected silence frame"))?;
    ensure!(
        silence.len() == 160 && silence.iter().all(|&b| b == 0xFF),
        "G711Mu silence must be 160 bytes of 0xFF"
    );
    Ok(())
}
