//! Proof `P-L14`: Configurable `ReplyBoundary` (`silence_ends_after`,
//! `silence_level`, `cut_on_caption`, `hold_for_backend`, `substantive_after`,
//! and typed `ReplyEndReason` on every `LiveEvent::ReplyEnded`).

use std::ops::ControlFlow;
use std::time::Duration;

use anyhow::{Result, ensure};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use rig_core::link::socket::Sockets;
use rig_core::live::{
    AudioFormat, LiveControl, LiveEvent, LiveSetup, ReplyBoundary, ReplyEndReason, ReplyStatus,
    SilenceLevel,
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

fn setup() -> LiveSetup {
    LiveSetup {
        model: "gpt-live-1".into(),
        instructions: "Be brief.".into(),
        ..LiveSetup::default()
    }
}

/// Build `count` 100 ms PCM16 24 kHz audio frames at linear `amplitude`.
fn audio_frames(count: usize, amplitude: i16) -> Vec<Value> {
    let bytes_per_100ms = AudioFormat::PCM_24K.bytes_for(Duration::from_millis(100));
    let mut pcm = Vec::with_capacity(bytes_per_100ms);
    for _ in 0..(bytes_per_100ms / 2) {
        pcm.extend_from_slice(&amplitude.to_le_bytes());
    }
    let encoded = STANDARD.encode(pcm);
    (0..count)
        .map(|_| json!({"type": "session.output_audio.delta", "delta": encoded}))
        .collect()
}

async fn run_boundary_script(
    boundary: ReplyBoundary,
    frames: Vec<Value>,
    answer_delegation: bool,
) -> Result<(
    Vec<LiveEvent<rig_core::providers::openai::gpt_live::GptLiveEvent>>,
    bool,
)> {
    let mut server_frames = vec![json!({
        "type": "session.started",
        "session": {"id": "live_p14", "model": "gpt-live-1"}
    })];
    server_frames.extend(frames);
    server_frames.push(json!({"type": "test.boundary_done"}));

    let mut script = Script::new()
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start"}))
        .send(server_frames);
    if answer_delegation {
        script = script.ignore(json!({"type": "session.commentary.append"}));
    }
    let script = script
        .expect(json!({"type": "session.close"}))
        .send([json!({"type": "session.closed", "reason": "done"})])
        .close(1000, "");

    let clock = Clock::new();
    let fake = Fake::start(Protocol::GptLive, script, &clock).await?;
    let sclock = FakeClock(clock);
    let config = OpenAIConfig::new("sk-test").with_base_url(format!("{}/v1", fake.http_url()));

    let machine = GptLive::new(setup())
        .with_raw_events(true)
        .with_reply_boundary(boundary);
    let mut session = LinkSession::open(
        machine,
        &Sockets::new(TungsteniteClient::new()),
        config.live_socket()?,
    );

    let mut events = Vec::new();
    let mut pending_calls = Vec::new();
    let mut saw_marker = false;

    while !saw_marker {
        let _ = tokio::time::timeout(Duration::from_secs(5), session.turn(&sclock)).await??;
        while let Some(ev) = session.event() {
            if let LiveEvent::ToolCall {
                reply, ref call, ..
            } = ev
            {
                pending_calls.push((reply, call.clone()));
            }
            if matches!(ev, LiveEvent::Raw(ref raw) if raw.kind == "test.boundary_done") {
                saw_marker = true;
            } else {
                events.push(ev);
            }
        }
    }

    if answer_delegation {
        for (reply, call) in pending_calls {
            let _ = session.control(
                sclock.now(),
                LiveControl::ToolResult {
                    reply,
                    call,
                    output: "done".into(),
                },
            )?;
            while let Some(ev) = session.event() {
                events.push(ev);
            }
        }
    }

    let _ = session.control(sclock.now(), LiveControl::Close)?;
    loop {
        let turn = tokio::time::timeout(Duration::from_secs(5), session.turn(&sclock)).await??;
        while let Some(ev) = session.event() {
            events.push(ev);
        }
        if matches!(turn, ControlFlow::Break(())) {
            break;
        }
    }

    let substantive = session.machine().last_reply_substantive();
    session.close(&sclock).await?;
    fake.finish().await?;
    Ok((events, substantive))
}

#[tokio::test]
async fn silence_ends_after_1s_vs_500ms_and_substantive_threshold() -> Result<()> {
    // 2 s speech -> 0.6 s silence -> 1 s speech -> 1.5 s silence.
    let mut frames = Vec::new();
    frames.extend(audio_frames(20, 1200)); // 2.0 s speech
    frames.extend(audio_frames(6, 0)); // 0.6 s silence
    frames.extend(audio_frames(10, 1200)); // 1.0 s speech
    frames.extend(audio_frames(15, 0)); // 1.5 s silence

    // 1. Default 1 s silence: ONE reply across the 0.6 s gap, ended after 1.5 s silence.
    let (events_1s, sub_1s) = run_boundary_script(
        ReplyBoundary {
            silence_ends_after: Duration::from_secs(1),
            substantive_after: Some(Duration::from_millis(1_500)),
            ..ReplyBoundary::default()
        },
        frames.clone(),
        false,
    )
    .await?;
    let ended_1s: Vec<_> = events_1s
        .iter()
        .filter_map(|e| match e {
            LiveEvent::ReplyEnded { reply, status, why } => Some((*reply, status.clone(), *why)),
            _ => None,
        })
        .collect();
    ensure!(
        ended_1s == vec![(1, ReplyStatus::Completed, ReplyEndReason::Silence)],
        "1s silence bound must merge across 0.6s gap into 1 reply: {ended_1s:?}"
    );
    ensure!(sub_1s, "3s combined reply must be substantive (> 1.5s)");

    // 2. 500 ms silence: TWO replies (first 2.0s is substantive, second 1.0s is NOT).
    let (events_500ms, sub_last) = run_boundary_script(
        ReplyBoundary {
            silence_ends_after: Duration::from_millis(500),
            substantive_after: Some(Duration::from_millis(1_500)),
            ..ReplyBoundary::default()
        },
        frames,
        false,
    )
    .await?;
    let ended_500ms: Vec<_> = events_500ms
        .iter()
        .filter_map(|e| match e {
            LiveEvent::ReplyEnded { reply, status, why } => Some((*reply, status.clone(), *why)),
            _ => None,
        })
        .collect();
    ensure!(
        ended_500ms
            == vec![
                (1, ReplyStatus::Completed, ReplyEndReason::Silence),
                (2, ReplyStatus::Completed, ReplyEndReason::Silence),
            ],
        "500ms silence bound must split across 0.6s gap into 2 replies: {ended_500ms:?}"
    );
    ensure!(
        !sub_last,
        "second reply (1.0s) must NOT cross substantive_after (1.5s)"
    );
    Ok(())
}

#[tokio::test]
async fn cut_on_caption_and_hold_for_backend_and_silence_level() -> Result<()> {
    // 1. Caption arrives during speech: cut_on_caption=false keeps reply open; true cuts it.
    let mut caption_frames = Vec::new();
    caption_frames.extend(audio_frames(5, 1200));
    caption_frames.push(json!({"type": "session.input_transcript.delta", "delta": "hold on"}));
    caption_frames.extend(audio_frames(5, 1200));
    caption_frames.extend(audio_frames(10, 0));

    let (no_cut_events, _) = run_boundary_script(
        ReplyBoundary {
            cut_on_caption: false,
            ..ReplyBoundary::default()
        },
        caption_frames.clone(),
        false,
    )
    .await?;
    let no_cut_ended: Vec<_> = no_cut_events
        .iter()
        .filter_map(|e| match e {
            LiveEvent::ReplyEnded { reply, status, why } => Some((*reply, status.clone(), *why)),
            _ => None,
        })
        .collect();
    ensure!(
        no_cut_ended == vec![(1, ReplyStatus::Completed, ReplyEndReason::Silence)],
        "cut_on_caption=false must not cut on caption: {no_cut_ended:?}"
    );

    let (cut_events, _) = run_boundary_script(
        ReplyBoundary {
            cut_on_caption: true,
            ..ReplyBoundary::default()
        },
        caption_frames,
        false,
    )
    .await?;
    let cut_ended: Vec<_> = cut_events
        .iter()
        .filter_map(|e| match e {
            LiveEvent::ReplyEnded { reply, status, why } => Some((*reply, status.clone(), *why)),
            _ => None,
        })
        .collect();
    ensure!(
        cut_ended == vec![(1, ReplyStatus::Cut, ReplyEndReason::Cut)],
        "cut_on_caption=true must end reply 1 with Cut without leaking trailing speech into reply 2: {cut_ended:?}"
    );
    let emitted_audio_chunks = cut_events
        .iter()
        .filter(|e| matches!(e, LiveEvent::Audio(_)))
        .count();
    ensure!(
        emitted_audio_chunks == 5,
        "trailing 5 speech frames after caption cut must be held back, emitted {emitted_audio_chunks}"
    );

    // 2. hold_for_backend=true holds reply open across silence until delegation is answered,
    //    AND clears the hold if sound resumes before the delegation answers!
    let mut backend_frames = Vec::new();
    backend_frames.extend(audio_frames(3, 1200));
    backend_frames.push(json!({
        "type": "session.delegation.created",
        "delegation": {"id": "dlg_hold", "target": "client"}
    }));
    backend_frames.extend(audio_frames(15, 0)); // 1.5s silence while delegation waits

    // Without answering delegation, reply stays open until the session ends.
    let (held_events, _) = run_boundary_script(
        ReplyBoundary {
            hold_for_backend: true,
            ..ReplyBoundary::default()
        },
        backend_frames.clone(),
        false,
    )
    .await?;
    ensure!(
        !held_events.iter().any(
            |e| matches!(e, LiveEvent::ReplyEnded { why, .. } if *why != ReplyEndReason::Session)
        ),
        "hold_for_backend=true must hold reply open across 1.5s silence: {held_events:?}"
    );

    // Once the delegation is answered while still silent, reply closes with ReplyEndReason::Backend!
    let (released_events, _) = run_boundary_script(
        ReplyBoundary {
            hold_for_backend: true,
            ..ReplyBoundary::default()
        },
        backend_frames.clone(),
        true,
    )
    .await?;
    ensure!(
        released_events.iter().any(|e| matches!(
            e,
            LiveEvent::ReplyEnded {
                reply: 1,
                status: ReplyStatus::Completed,
                why: ReplyEndReason::Backend,
            }
        )),
        "answering held delegation must close reply with ReplyEndReason::Backend: {released_events:?}"
    );

    // If sound resumes after silence held the reply, answering the delegation must NOT end mid-speech!
    let mut resumed_frames = backend_frames;
    resumed_frames.extend(audio_frames(2, 1200)); // sound resumes!
    let (resumed_events, _) = run_boundary_script(
        ReplyBoundary {
            hold_for_backend: true,
            ..ReplyBoundary::default()
        },
        resumed_frames,
        true,
    )
    .await?;
    ensure!(
        !resumed_events.iter().any(
            |e| matches!(e, LiveEvent::ReplyEnded { why, .. } if *why != ReplyEndReason::Session)
        ),
        "resumed sound must clear hold_for_backend so tool result does not end reply mid-speech: {resumed_events:?}"
    );

    // 3. G.711 A-law idle silence (`0xD5`) does not start a reply and ends an A-law reply cleanly.
    let alaw_silence =
        STANDARD.encode(AudioFormat::G711A.silence_bytes(Duration::from_millis(100)));
    let alaw_speech = STANDARD.encode(vec![
        0x2A_u8;
        AudioFormat::G711A.bytes_for(Duration::from_millis(100))
    ]);
    let mut alaw_frames = vec![
        json!({"type": "session.started", "session": {"id": "live_alaw", "model": "gpt-live-1"}}),
        json!({"type": "session.output_audio.delta", "delta": alaw_silence}),
        json!({"type": "session.output_audio.delta", "delta": alaw_speech}),
    ];
    for _ in 0..10 {
        alaw_frames.push(json!({"type": "session.output_audio.delta", "delta": alaw_silence}));
    }
    alaw_frames.push(json!({"type": "test.boundary_done"}));
    let alaw_script = Script::new()
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start"}))
        .send(alaw_frames)
        .expect(json!({"type": "session.close"}))
        .send([json!({"type": "session.closed", "reason": "done"})])
        .close(1000, "");
    let alaw_clock = Clock::new();
    let alaw_fake = Fake::start(Protocol::GptLive, alaw_script, &alaw_clock).await?;
    let alaw_sclock = FakeClock(alaw_clock);
    let alaw_cfg =
        OpenAIConfig::new("sk-test").with_base_url(format!("{}/v1", alaw_fake.http_url()));
    let alaw_machine = GptLive::new(setup())
        .with_input_track(rig_core::live::InputTrack::as_received(AudioFormat::G711A))?
        .with_raw_events(true);
    let mut alaw_sess = LinkSession::open(
        alaw_machine,
        &Sockets::new(TungsteniteClient::new()),
        alaw_cfg.live_socket()?,
    );
    let mut alaw_events = Vec::new();
    let mut saw_alaw_done = false;
    while !saw_alaw_done {
        let _ =
            tokio::time::timeout(Duration::from_secs(5), alaw_sess.turn(&alaw_sclock)).await??;
        while let Some(ev) = alaw_sess.event() {
            if matches!(ev, LiveEvent::Raw(ref raw) if raw.kind == "test.boundary_done") {
                saw_alaw_done = true;
            } else {
                alaw_events.push(ev);
            }
        }
    }
    let _ = alaw_sess.control(alaw_sclock.now(), LiveControl::Close)?;
    loop {
        let turn =
            tokio::time::timeout(Duration::from_secs(5), alaw_sess.turn(&alaw_sclock)).await??;
        while let Some(ev) = alaw_sess.event() {
            alaw_events.push(ev);
        }
        if matches!(turn, ControlFlow::Break(())) {
            break;
        }
    }
    alaw_sess.close(&alaw_sclock).await?;
    alaw_fake.finish().await?;
    ensure!(
        alaw_events.iter().any(|e| matches!(
            e,
            LiveEvent::ReplyEnded {
                reply: 1,
                status: ReplyStatus::Completed,
                why: ReplyEndReason::Silence,
            }
        )),
        "A-law silence must end reply 1 cleanly: {alaw_events:?}"
    );
    // Leading silence frame must NOT have been emitted as audio.
    let alaw_audio_count = alaw_events
        .iter()
        .filter(|e| matches!(e, LiveEvent::Audio(_)))
        .count();
    ensure!(
        alaw_audio_count == 11,
        "expected 1 speech + 10 trailing silence chunks, got {alaw_audio_count}"
    );

    // 4. Custom silence_level(500) treats amplitude 200 as silence.
    let mut floor_frames = Vec::new();
    floor_frames.extend(audio_frames(5, 1200));
    floor_frames.extend(audio_frames(10, 200)); // amplitude 200 <= 500 -> 1.0s silence!
    let (floor_events, _) = run_boundary_script(
        ReplyBoundary {
            silence_level: Some(SilenceLevel(500)),
            ..ReplyBoundary::default()
        },
        floor_frames,
        false,
    )
    .await?;
    ensure!(floor_events.iter().any(|e| matches!(
        e,
        LiveEvent::ReplyEnded {
            reply: 1,
            why: ReplyEndReason::Silence,
            ..
        }
    )));
    Ok(())
}
