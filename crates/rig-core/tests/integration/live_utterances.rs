//! Proof `P-L15`: Caller activity (`Activity`), caption admission (`Every` vs
//! `Heard { after_end }`, unmarked/stopped fallback, observer `Decision` drop
//! record), and the `UtteranceClose` reasons (`Quiet`, `Deadline`,
//! `NextSpeech`, `Reply`, `Session`), including tick-only closes without any
//! incoming provider frame.

use std::ops::ControlFlow;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Result, ensure};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use rig_core::link::socket::Sockets;
use rig_core::live::{
    Activity, AudioFormat, CaptionAdmission, LinkObservation, LinkObserver, LiveControl, LiveEvent,
    LiveMedia, LiveSetup, ReplyBoundary, TrackAt, UtteranceClose, Utterances,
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
struct DecisionObserver {
    decisions: Mutex<Vec<(String, Value)>>,
}

impl DecisionObserver {
    fn snapshot(&self) -> Vec<(String, Value)> {
        self.decisions.lock().map(|g| g.clone()).unwrap_or_default()
    }
}

impl LinkObserver for DecisionObserver {
    fn observe(&self, observation: LinkObservation<'_>) {
        if let LinkObservation::Decision { kind, detail } = observation
            && let Ok(mut g) = self.decisions.lock()
        {
            g.push((kind.to_owned(), detail.clone()));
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

fn speech_chunk_ms(ms: u64) -> Value {
    let bytes = AudioFormat::PCM_24K.bytes_for(Duration::from_millis(ms));
    let mut pcm = Vec::with_capacity(bytes);
    for _ in 0..(bytes / 2) {
        pcm.extend_from_slice(&1200_i16.to_le_bytes());
    }
    json!({"type": "session.output_audio.delta", "delta": STANDARD.encode(pcm)})
}

async fn wait_ready(session: &mut LinkSession<GptLive>, clock: &FakeClock) -> Result<()> {
    for _ in 0..32 {
        let _ = tokio::time::timeout(Duration::from_secs(5), session.turn(clock)).await??;
        while let Some(ev) = session.event() {
            if matches!(ev, LiveEvent::Ready { .. }) {
                return Ok(());
            }
        }
    }
    anyhow::bail!("session did not reach Ready")
}

async fn finish_close(
    session: &mut LinkSession<GptLive>,
    clock: &FakeClock,
    events: &mut Vec<LiveEvent<rig_core::providers::openai::gpt_live::GptLiveEvent>>,
) -> Result<()> {
    let _ = session.control(clock.now(), LiveControl::Close)?;
    loop {
        let turn = tokio::time::timeout(Duration::from_secs(5), session.turn(clock)).await??;
        while let Some(ev) = session.event() {
            events.push(ev);
        }
        if matches!(turn, ControlFlow::Break(())) {
            break;
        }
    }
    Ok(())
}

#[tokio::test]
async fn utterance_closes_on_quiet_tick_without_provider_frame_and_drops_late_captions()
-> Result<()> {
    // Tests:
    // - Quiet close at 800 ms on tick with NO incoming provider frame.
    // - CaptionAdmission::Heard { after_end: 4s } drops a caption arriving 5 s after end
    //   and records the drop in LinkObserver (`caption_admission`, `admitted: false`).
    let script = Script::new()
        .ignore(json!({"type": "session.input_audio.append"}))
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start"}))
        .send([
            json!({"type": "session.started", "session": {"id": "live_q", "model": "gpt-live-1"}}),
            json!({"type": "session.input_transcript.delta", "delta": "caller phrase one"}),
            json!({"type": "session.input_transcript.delta", "delta": "and two"}),
        ])
        .wait(Duration::from_secs(5))
        .send([json!({"type": "session.input_transcript.delta", "delta": "phantom late echo"})])
        .expect(json!({"type": "session.close"}))
        .send([json!({"type": "session.closed", "reason": "done"})])
        .close(1000, "");

    let clock = Clock::new();
    let fake = Fake::start(Protocol::GptLive, script, &clock).await?;
    let sclock = FakeClock(clock.clone());
    let observer = Arc::new(DecisionObserver::default());
    let config = OpenAIConfig::new("sk-test").with_base_url(format!("{}/v1", fake.http_url()));

    let machine = GptLive::new(setup()).with_utterances(Utterances {
        admission: CaptionAdmission::Heard {
            after_end: Duration::from_secs(4),
        },
        quiet: Duration::from_millis(800),
        ..Utterances::default()
    });
    let mut session = LinkSession::open(
        machine,
        &Sockets::new(TungsteniteClient::new()),
        config.live_socket()?,
    )
    .with_observer(Arc::clone(&observer) as Arc<dyn LinkObserver>);

    wait_ready(&mut session, &sclock).await?;
    let _ = session.media(sclock.now(), LiveMedia::Activity(Activity::Started))?;

    // Receive the two transcript deltas while speaking.
    let mut heard = Vec::new();
    while heard.len() < 2 {
        let _ = tokio::time::timeout(Duration::from_secs(5), session.turn(&sclock)).await??;
        while let Some(ev) = session.event() {
            if let LiveEvent::Heard { text, .. } = ev {
                heard.push(text);
            }
        }
    }

    // Mark speech ended at t = 0.
    let _ = session.media(
        sclock.now(),
        LiveMedia::Activity(Activity::EndedAt(TrackAt::ZERO)),
    )?;

    // Advance 700 ms (short of 800 ms quiet): must NOT close yet!
    let mut events = Vec::new();
    clock.advance(Duration::from_millis(700));
    let _ = tokio::time::timeout(Duration::from_millis(20), session.turn(&sclock)).await;
    while let Some(ev) = session.event() {
        events.push(ev);
    }
    ensure!(
        !events
            .iter()
            .any(|e| matches!(e, LiveEvent::PersonSaid { .. })),
        "must not close before 800ms quiet"
    );

    // Advance 100 ms -> t = 800 ms: closes on tick with NO provider frame arriving!
    clock.advance(Duration::from_millis(100));
    let _ = tokio::time::timeout(Duration::from_secs(5), session.turn(&sclock)).await??;
    while let Some(ev) = session.event() {
        events.push(ev);
    }
    ensure!(
        events.contains(&LiveEvent::PersonSaid {
            text: "caller phrase one and two".into(),
            why: UtteranceClose::Quiet,
        }),
        "expected Quiet close at 800ms: {events:?}"
    );

    // Advance input track position by 5 s (> 4 s `after_end` grace) before the late caption arrives.
    let five_sec_silence = AudioFormat::PCM_24K.silence_bytes(Duration::from_secs(5));
    let _ = session.media(sclock.now(), LiveMedia::Audio(five_sec_silence))?;

    // Advance to t = 5 s -> fake sends "phantom late echo" at track_at = 5 s (> 4 s grace).
    clock.advance(Duration::from_millis(4_200));
    let _ = tokio::time::timeout(Duration::from_secs(5), session.turn(&sclock)).await??;
    while let Some(ev) = session.event() {
        events.push(ev);
    }
    ensure!(
        !events
            .iter()
            .any(|e| matches!(e, LiveEvent::Heard { text: t, .. } if t.contains("phantom"))),
        "late fragment outside 4s grace must be dropped: {events:?}"
    );
    let decisions = observer.snapshot();
    ensure!(
        decisions.iter().any(|(kind, detail)| {
            kind == "caption_admission"
                && detail.get("admitted").and_then(Value::as_bool) == Some(false)
                && detail.get("reason").and_then(Value::as_str) == Some("unheard")
        }),
        "observer must record dropped late caption: {decisions:?}"
    );

    finish_close(&mut session, &sclock, &mut events).await?;
    session.close(&sclock).await?;
    fake.finish().await?;

    let person_said_count = events
        .iter()
        .filter(|e| matches!(e, LiveEvent::PersonSaid { .. }))
        .count();
    ensure!(
        person_said_count == 1,
        "must emit exactly 1 PersonSaid (late dropped fragment must not open a 2nd): {events:?}"
    );
    Ok(())
}

#[tokio::test]
async fn utterance_closes_on_deadline_next_speech_substantive_reply_and_session() -> Result<()> {
    // 1. Deadline close (deadline_after_end = 1 s, quiet = 800 ms; fragments arrive at 0ms, 500ms, 900ms -> closes at 1000ms).
    let script_deadline = Script::new()
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start"}))
        .send([
            json!({"type": "session.started", "session": {"id": "live_dl", "model": "gpt-live-1"}}),
            json!({"type": "session.input_transcript.delta", "delta": "part one"}),
        ])
        .wait(Duration::from_millis(500))
        .send([json!({"type": "session.input_transcript.delta", "delta": "part two"})])
        .wait(Duration::from_millis(400))
        .send([json!({"type": "session.input_transcript.delta", "delta": "part three"})])
        .expect(json!({"type": "session.close"}))
        .send([json!({"type": "session.closed", "reason": "done"})])
        .close(1000, "");

    let clock_dl = Clock::new();
    let fake_dl = Fake::start(Protocol::GptLive, script_deadline, &clock_dl).await?;
    let sclock_dl = FakeClock(clock_dl.clone());
    let cfg_dl = OpenAIConfig::new("sk-test").with_base_url(format!("{}/v1", fake_dl.http_url()));
    let mut sess_dl = LinkSession::open(
        GptLive::new(setup()).with_utterances(Utterances {
            admission: CaptionAdmission::Every,
            quiet: Duration::from_millis(800),
            deadline_after_end: Duration::from_secs(1),
            ..Utterances::default()
        }),
        &Sockets::new(TungsteniteClient::new()),
        cfg_dl.live_socket()?,
    );
    wait_ready(&mut sess_dl, &sclock_dl).await?;
    let _ = sess_dl.media(sclock_dl.now(), LiveMedia::Activity(Activity::Started))?;
    // Receive "part one", then mark Ended at t = 0.
    let mut dl_events = Vec::new();
    while !dl_events
        .iter()
        .any(|e| matches!(e, LiveEvent::Heard { text: t, .. } if t == "part one"))
    {
        let _ = tokio::time::timeout(Duration::from_secs(5), sess_dl.turn(&sclock_dl)).await??;
        while let Some(ev) = sess_dl.event() {
            dl_events.push(ev);
        }
    }
    let _ = sess_dl.media(sclock_dl.now(), LiveMedia::Activity(Activity::Ended))?;

    // t = 500ms: "part two" arrives (pushes quiet out to 1300ms > 1000ms deadline).
    clock_dl.advance(Duration::from_millis(500));
    while !dl_events
        .iter()
        .any(|e| matches!(e, LiveEvent::Heard { text: t, .. } if t == "part two"))
    {
        let _ = tokio::time::timeout(Duration::from_secs(5), sess_dl.turn(&sclock_dl)).await??;
        while let Some(ev) = sess_dl.event() {
            dl_events.push(ev);
        }
    }
    // t = 900ms: "part three" arrives (pushes quiet out to 1700ms).
    clock_dl.advance(Duration::from_millis(400));
    while !dl_events
        .iter()
        .any(|e| matches!(e, LiveEvent::Heard { text: t, .. } if t == "part three"))
    {
        let _ = tokio::time::timeout(Duration::from_secs(5), sess_dl.turn(&sclock_dl)).await??;
        while let Some(ev) = sess_dl.event() {
            dl_events.push(ev);
        }
    }
    // t = 1000ms: Deadline fires even though quiet is still 700ms away!
    clock_dl.advance(Duration::from_millis(100));
    let _ = tokio::time::timeout(Duration::from_secs(5), sess_dl.turn(&sclock_dl)).await??;
    while let Some(ev) = sess_dl.event() {
        dl_events.push(ev);
    }
    ensure!(
        dl_events.contains(&LiveEvent::PersonSaid {
            text: "part one part two part three".into(),
            why: UtteranceClose::Deadline,
        }),
        "expected Deadline close at 1000ms: {dl_events:?}"
    );
    finish_close(&mut sess_dl, &sclock_dl, &mut dl_events).await?;
    sess_dl.close(&sclock_dl).await?;
    fake_dl.finish().await?;

    // 2. NextSpeech + Session close: next Started closes utterance 1 and assigns next fragment to utterance 2.
    let script_next = Script::new()
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start"}))
        .send([
            json!({"type": "session.started", "session": {"id": "live_ns", "model": "gpt-live-1"}}),
            json!({"type": "session.input_transcript.delta", "delta": "first turn"}),
        ])
        .wait(Duration::from_millis(200))
        .send([json!({"type": "session.input_transcript.delta", "delta": "second turn"})])
        .expect(json!({"type": "session.close"}))
        .send([json!({"type": "session.closed", "reason": "done"})])
        .close(1000, "");

    let clock_ns = Clock::new();
    let fake_ns = Fake::start(Protocol::GptLive, script_next, &clock_ns).await?;
    let sclock_ns = FakeClock(clock_ns.clone());
    let cfg_ns = OpenAIConfig::new("sk-test").with_base_url(format!("{}/v1", fake_ns.http_url()));
    let mut sess_ns = LinkSession::open(
        GptLive::new(setup()).with_utterances(Utterances::default()),
        &Sockets::new(TungsteniteClient::new()),
        cfg_ns.live_socket()?,
    );
    wait_ready(&mut sess_ns, &sclock_ns).await?;
    let _ = sess_ns.media(sclock_ns.now(), LiveMedia::Activity(Activity::Started))?;
    let mut ns_events = Vec::new();
    while !ns_events
        .iter()
        .any(|e| matches!(e, LiveEvent::Heard { text: t, .. } if t == "first turn"))
    {
        let _ = tokio::time::timeout(Duration::from_secs(5), sess_ns.turn(&sclock_ns)).await??;
        while let Some(ev) = sess_ns.event() {
            ns_events.push(ev);
        }
    }
    let _ = sess_ns.media(sclock_ns.now(), LiveMedia::Activity(Activity::Ended))?;
    // Before quiet elapses, next speech starts -> closes utterance 1 with NextSpeech!
    clock_ns.advance(Duration::from_millis(100));
    let _ = sess_ns.media(sclock_ns.now(), LiveMedia::Activity(Activity::Started))?;
    while let Some(ev) = sess_ns.event() {
        ns_events.push(ev);
    }
    ensure!(ns_events.contains(&LiveEvent::PersonSaid {
        text: "first turn".into(),
        why: UtteranceClose::NextSpeech,
    }));
    // "second turn" arrives and closes on Session close!
    clock_ns.advance(Duration::from_millis(100));
    while !ns_events
        .iter()
        .any(|e| matches!(e, LiveEvent::Heard { text: t, .. } if t == "second turn"))
    {
        let _ = tokio::time::timeout(Duration::from_secs(5), sess_ns.turn(&sclock_ns)).await??;
        while let Some(ev) = sess_ns.event() {
            ns_events.push(ev);
        }
    }
    finish_close(&mut sess_ns, &sclock_ns, &mut ns_events).await?;
    sess_ns.close(&sclock_ns).await?;
    fake_ns.finish().await?;
    ensure!(
        ns_events.contains(&LiveEvent::PersonSaid {
            text: "second turn".into(),
            why: UtteranceClose::Session,
        }),
        "session close must flush open second utterance: {ns_events:?}"
    );

    // 3. Substantive Reply close (`UtteranceClose::Reply`).
    let script_reply = Script::new()
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start"}))
        .send([
            json!({"type": "session.started", "session": {"id": "live_rep", "model": "gpt-live-1"}}),
            json!({"type": "session.input_transcript.delta", "delta": "save and move on"}),
            speech_chunk_ms(1_600),
        ])
        .expect(json!({"type": "session.close"}))
        .send([json!({"type": "session.closed", "reason": "done"})])
        .close(1000, "");

    let clock_rep = Clock::new();
    let fake_rep = Fake::start(Protocol::GptLive, script_reply, &clock_rep).await?;
    let sclock_rep = FakeClock(clock_rep);
    let cfg_rep = OpenAIConfig::new("sk-test").with_base_url(format!("{}/v1", fake_rep.http_url()));
    let mut sess_rep = LinkSession::open(
        GptLive::new(setup())
            .with_reply_boundary(ReplyBoundary {
                substantive_after: Some(Duration::from_millis(1_500)),
                ..ReplyBoundary::default()
            })
            .with_utterances(Utterances::default()),
        &Sockets::new(TungsteniteClient::new()),
        cfg_rep.live_socket()?,
    );
    wait_ready(&mut sess_rep, &sclock_rep).await?;
    let mut rep_events = Vec::new();
    while !rep_events
        .iter()
        .any(|e| matches!(e, LiveEvent::PersonSaid { .. }))
    {
        let _ = tokio::time::timeout(Duration::from_secs(5), sess_rep.turn(&sclock_rep)).await??;
        while let Some(ev) = sess_rep.event() {
            rep_events.push(ev);
        }
    }
    ensure!(rep_events.contains(&LiveEvent::PersonSaid {
        text: "save and move on".into(),
        why: UtteranceClose::Reply,
    }));
    finish_close(&mut sess_rep, &sclock_rep, &mut rep_events).await?;
    sess_rep.close(&sclock_rep).await?;
    fake_rep.finish().await?;

    // 4. Default (no `with_utterances`): emits only `Heard`, zero `PersonSaid`.
    let script_off = Script::new()
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start"}))
        .send([
            json!({"type": "session.started", "session": {"id": "live_off", "model": "gpt-live-1"}}),
            json!({"type": "session.input_transcript.delta", "delta": "plain heard"}),
        ])
        .expect(json!({"type": "session.close"}))
        .send([json!({"type": "session.closed", "reason": "done"})])
        .close(1000, "");
    let clock_off = Clock::new();
    let fake_off = Fake::start(Protocol::GptLive, script_off, &clock_off).await?;
    let sclock_off = FakeClock(clock_off);
    let cfg_off = OpenAIConfig::new("sk-test").with_base_url(format!("{}/v1", fake_off.http_url()));
    let mut sess_off = LinkSession::open(
        GptLive::new(setup()),
        &Sockets::new(TungsteniteClient::new()),
        cfg_off.live_socket()?,
    );
    wait_ready(&mut sess_off, &sclock_off).await?;
    let mut off_events = Vec::new();
    while !off_events
        .iter()
        .any(|e| matches!(e, LiveEvent::Heard { text: t, .. } if t == "plain heard"))
    {
        let _ = tokio::time::timeout(Duration::from_secs(5), sess_off.turn(&sclock_off)).await??;
        while let Some(ev) = sess_off.event() {
            off_events.push(ev);
        }
    }
    finish_close(&mut sess_off, &sclock_off, &mut off_events).await?;
    sess_off.close(&sclock_off).await?;
    fake_off.finish().await?;
    ensure!(
        !off_events
            .iter()
            .any(|e| matches!(e, LiveEvent::PersonSaid { .. })),
        "without with_utterances, no PersonSaid should be emitted"
    );

    // 5. Bare Ended with no transcribed words emits NO empty PersonSaid,
    //    and a late caption arriving inside grace after Quiet re-arms Quiet!
    let script_edge = Script::new()
        .expect_open(json!({"upgrade": "websocket", "path": "/v1/live/sessions"}))
        .expect(json!({"type": "session.start"}))
        .send([json!({"type": "session.started", "session": {"id": "live_edge", "model": "gpt-live-1"}})])
        .wait(Duration::from_millis(1_000))
        .send([json!({"type": "session.input_transcript.delta", "delta": "[secret phrase] late words"})])
        .expect(json!({"type": "session.close"}))
        .send([json!({"type": "session.closed", "reason": "done"})])
        .close(1000, "");
    let clock_edge = Clock::new();
    let fake_edge = Fake::start(Protocol::GptLive, script_edge, &clock_edge).await?;
    let sclock_edge = FakeClock(clock_edge.clone());
    let obs_edge = Arc::new(DecisionObserver::default());
    let cfg_edge =
        OpenAIConfig::new("sk-test").with_base_url(format!("{}/v1", fake_edge.http_url()));
    let mut sess_edge = LinkSession::open(
        GptLive::new(setup())
            .with_utterances(Utterances {
                admission: CaptionAdmission::Heard {
                    after_end: Duration::from_secs(4),
                },
                quiet: Duration::from_millis(400),
                ..Utterances::default()
            })
            .with_input_transcript_filter(rig_core::live::TranscriptFilter::SoundTags {
                max_len: 31,
                report: true,
            }),
        &Sockets::new(TungsteniteClient::new()),
        cfg_edge.live_socket()?,
    )
    .with_observer(Arc::clone(&obs_edge) as Arc<dyn LinkObserver>);
    wait_ready(&mut sess_edge, &sclock_edge).await?;
    // Bare Started + Ended with zero captions -> Quiet fires at 400ms but emits NO empty PersonSaid!
    let _ = sess_edge.media(sclock_edge.now(), LiveMedia::Activity(Activity::Started))?;
    let _ = sess_edge.media(sclock_edge.now(), LiveMedia::Activity(Activity::Ended))?;
    clock_edge.advance(Duration::from_millis(400));
    let _ = tokio::time::timeout(Duration::from_secs(5), sess_edge.turn(&sclock_edge)).await??;
    let mut edge_events = Vec::new();
    while let Some(ev) = sess_edge.event() {
        edge_events.push(ev);
    }
    ensure!(
        !edge_events
            .iter()
            .any(|e| matches!(e, LiveEvent::PersonSaid { .. })),
        "bare Ended with no text must not emit empty PersonSaid: {edge_events:?}"
    );

    // At t = 1000ms (still inside 4s grace since TrackAt == 0), late caption arrives -> re-arms Quiet!
    clock_edge.advance(Duration::from_millis(600));
    while !edge_events
        .iter()
        .any(|e| matches!(e, LiveEvent::Heard { .. }))
    {
        let _ =
            tokio::time::timeout(Duration::from_secs(5), sess_edge.turn(&sclock_edge)).await??;
        while let Some(ev) = sess_edge.event() {
            edge_events.push(ev);
        }
    }
    // 400ms later (t = 1400ms), Quiet MUST fire for the late caption!
    clock_edge.advance(Duration::from_millis(400));
    let _ = tokio::time::timeout(Duration::from_secs(5), sess_edge.turn(&sclock_edge)).await??;
    while let Some(ev) = sess_edge.event() {
        edge_events.push(ev);
    }
    ensure!(
        edge_events.contains(&LiveEvent::PersonSaid {
            text: "late words".into(),
            why: UtteranceClose::Quiet,
        }),
        "late caption inside grace must re-arm Quiet: {edge_events:?}"
    );
    // Sound-tag observer note must contain ONLY counts, NEVER the bracketed text!
    let obs_decisions = obs_edge.snapshot();
    ensure!(
        obs_decisions.iter().any(|(kind, detail)| {
            kind == "sound_tags"
                && detail.get("removed_sounds").and_then(Value::as_u64) == Some(1)
                && !detail.to_string().contains("secret phrase")
        }),
        "sound_tags observer note must report counts only without transcript text: {obs_decisions:?}"
    );
    finish_close(&mut sess_edge, &sclock_edge, &mut edge_events).await?;
    sess_edge.close(&sclock_edge).await?;
    fake_edge.finish().await?;

    Ok(())
}
