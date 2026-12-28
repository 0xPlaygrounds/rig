use std::path::PathBuf;
use std::time::Duration;

use futures::{SinkExt as _, StreamExt as _};
use rig_core::live::{
    Activity, AudioFormat, LiveEvent, LiveLane, LiveMedia, LiveSetup, SpeechDetector, TrackAt,
    UtteranceClose, Utterances,
};
use rig_core::providers::openai::gpt_live::GptLive;
use rig_core::session::{Clock, LinkSession};
use serde::Deserialize;
use vad_marks::{
    LagPolicy, ProbScorer, SILERO_V5_SHA256, SampleRate, Silero, SileroConfig, VadDetector,
    VadError, VadTier,
};

#[derive(Debug, Deserialize)]
struct Sidecar {
    sample_rate: u32,
    duration_ms: u64,
    phrases: Vec<PhraseEdge>,
}

#[derive(Debug, Deserialize)]
struct PhraseEdge {
    start_ms: u64,
    end_ms: u64,
    #[allow(dead_code)]
    text: String,
}

fn fixture_paths() -> (PathBuf, PathBuf) {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    (
        root.join("three_phrases_16k.wav"),
        root.join("three_phrases_16k.json"),
    )
}

fn read_u16_le(slice: &[u8], offset: usize) -> Option<u16> {
    let bytes = slice.get(offset..offset.checked_add(2)?)?;
    Some(u16::from_le_bytes([*bytes.first()?, *bytes.get(1)?]))
}

fn read_u32_le(slice: &[u8], offset: usize) -> Option<u32> {
    let bytes = slice.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_le_bytes([
        *bytes.first()?,
        *bytes.get(1)?,
        *bytes.get(2)?,
        *bytes.get(3)?,
    ]))
}

fn read_wav_pcm16_mono(path: &std::path::Path, expected_rate: u32) -> Vec<i16> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(bytes.get(..4), Some(b"RIFF".as_slice()), "not a RIFF file");
    assert_eq!(
        bytes.get(8..12),
        Some(b"WAVE".as_slice()),
        "not a WAVE file"
    );

    let mut offset = 12usize;
    let mut fmt_ok = false;
    let mut data_pcm: Option<Vec<i16>> = None;

    while let Some(header) = bytes.get(offset..offset.saturating_add(8)) {
        if header.len() < 8 {
            break;
        }
        let chunk_id = header.get(..4);
        let chunk_len = usize::try_from(read_u32_le(header, 4).unwrap_or(0)).unwrap_or(usize::MAX);
        let payload_start = offset
            .checked_add(8)
            .unwrap_or_else(|| panic!("WAV header offset overflow"));
        let payload_end = payload_start
            .checked_add(chunk_len)
            .unwrap_or_else(|| panic!("WAV chunk length overflow"));
        let payload = bytes
            .get(payload_start..payload_end)
            .unwrap_or_else(|| panic!("truncated WAV chunk in {}", path.display()));

        if chunk_id == Some(b"fmt ".as_slice()) {
            let audio_fmt = read_u16_le(payload, 0).unwrap_or(0);
            let channels = read_u16_le(payload, 2).unwrap_or(0);
            let rate = read_u32_le(payload, 4).unwrap_or(0);
            let bits = read_u16_le(payload, 14).unwrap_or(0);
            assert_eq!(audio_fmt, 1, "WAV must be uncompressed PCM");
            assert_eq!(channels, 1, "WAV must be mono");
            assert_eq!(rate, expected_rate, "WAV sample rate mismatch");
            assert_eq!(bits, 16, "WAV must be 16-bit PCM");
            fmt_ok = true;
        } else if chunk_id == Some(b"data".as_slice()) {
            assert_eq!(payload.len() % 2, 0, "odd byte count in 16-bit PCM data");
            data_pcm = Some(
                payload
                    .chunks_exact(2)
                    .map(|pair| {
                        let lo = pair.first().copied().unwrap_or(0);
                        let hi = pair.get(1).copied().unwrap_or(0);
                        i16::from_le_bytes([lo, hi])
                    })
                    .collect(),
            );
        }

        let padded = chunk_len
            .checked_add(chunk_len & 1)
            .unwrap_or_else(|| panic!("WAV pad overflow"));
        offset = payload_start
            .checked_add(padded)
            .unwrap_or_else(|| panic!("WAV next chunk offset overflow"));
    }

    assert!(fmt_ok, "WAV file {} missing fmt chunk", path.display());
    data_pcm.unwrap_or_else(|| panic!("WAV file {} missing data chunk", path.display()))
}

/// Offline integration test proving `VadDetector` marks feed `GptLive`
/// (`LiveMedia::Activity`) and `Utterances` unchanged, closing an utterance
/// and emitting `LiveEvent::PersonSaid`.
#[test]
fn detector_marks_drive_live_utterances_and_emit_person_said() {
    struct EnergyScorer;
    impl ProbScorer for EnergyScorer {
        fn score(&mut self, window: &[f32], _rate: SampleRate) -> Result<f32, VadError> {
            let energy: f32 = window.iter().map(|s| s.abs()).sum::<f32>() / window.len() as f32;
            Ok(if energy > 0.01 { 0.95 } else { 0.02 })
        }
        fn reset(&mut self) {}
    }

    let (wav_path, json_path) = fixture_paths();
    let pcm = read_wav_pcm16_mono(&wav_path, 16_000);
    let sidecar: Sidecar = serde_json::from_str(
        &std::fs::read_to_string(&json_path).unwrap_or_else(|e| panic!("read sidecar: {e}")),
    )
    .unwrap_or_else(|e| panic!("parse sidecar: {e}"));
    assert_eq!(sidecar.sample_rate, 16_000);
    assert_eq!(sidecar.duration_ms, 20_000);
    assert_eq!(sidecar.phrases.len(), 3);

    let cfg = SileroConfig {
        sample_rate: SampleRate::Rate16k,
        primary: VadTier {
            start_threshold: 0.5,
            end_threshold: 0.35,
            min_speech: Duration::from_millis(96),
            min_silence: Duration::from_millis(480),
        },
        secondary: None,
        lag: None,
    };
    let mut detector =
        VadDetector::new(EnergyScorer, cfg).unwrap_or_else(|e| panic!("valid config: {e}"));

    let mut marks = Vec::new();
    for (idx, chunk) in pcm.chunks(320).enumerate() {
        let at = TrackAt(Duration::from_millis(u64::try_from(idx).unwrap_or(0) * 20));
        for mark in detector.push(chunk, at) {
            marks.push((at, mark));
        }
    }
    let started = marks
        .iter()
        .filter(|(_, m)| matches!(m, Activity::Started))
        .count();
    let ended = marks
        .iter()
        .filter(|(_, m)| matches!(m, Activity::EndedAt(_)))
        .count();
    assert_eq!(started, 3, "expected 3 speech starts: {marks:?}");
    assert_eq!(ended, 3, "expected 3 speech ends: {marks:?}");

    // Drive `GptLive` with `Utterances` using the first phrase's detector marks,
    // an incoming transcript delta, and a manual clock tick past the quiet deadline.
    let setup = LiveSetup {
        model: "gpt-live-1".into(),
        instructions: "Listen.".into(),
        ..LiveSetup::default()
    };
    let utterances = Utterances {
        quiet: Duration::from_millis(200),
        ..Utterances::default()
    };
    let machine = GptLive::new(setup)
        .with_input_track(rig_core::live::InputTrack::as_received(
            AudioFormat::PCM_16K,
        ))
        .unwrap_or_else(|e| panic!("track: {e}"))
        .with_utterances(utterances);
    let frames = vec![
        Ok(rig_core::link::Recv::Frame(
            LiveLane::Control,
            r#"{"type":"session.started","session":{"id":"live_vad","model":"gpt-live-1"}}"#
                .to_owned(),
        )),
        Ok(rig_core::link::Recv::Frame(
            LiveLane::Control,
            r#"{"type":"session.input_transcript.delta","start_ms":1500,"end_ms":5298,"delta":"Hello my name is Sam Rivera"}"#
                .to_owned(),
        )),
    ];
    let opened = rig_core::driver::Opened::duplex(
        futures::sink::drain().sink_map_err(|never| match never {}),
        futures::stream::iter(frames).chain(futures::stream::pending()),
    );
    let mut session = LinkSession::from_opened(machine, opened);

    struct ManualClock(std::sync::Arc<std::sync::atomic::AtomicU64>);
    impl Clock for ManualClock {
        fn now(&self) -> Duration {
            Duration::from_millis(self.0.load(std::sync::atomic::Ordering::SeqCst))
        }
        fn wait_until(
            &self,
            deadline: Duration,
        ) -> rig_core::wasm_compat::WasmBoxedFuture<'static, ()> {
            let cell = std::sync::Arc::clone(&self.0);
            Box::pin(async move {
                let target = u64::try_from(deadline.as_millis()).unwrap_or(u64::MAX);
                cell.fetch_max(target, std::sync::atomic::Ordering::SeqCst);
            })
        }
    }
    let clock = ManualClock(std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)));

    let (start_at, start_mark) = marks
        .iter()
        .find(|(_, m)| matches!(m, Activity::Started))
        .copied()
        .unwrap_or_else(|| panic!("missing Started mark"));
    let (end_at, end_mark) = marks
        .iter()
        .find(|(_, m)| matches!(m, Activity::EndedAt(_)))
        .copied()
        .unwrap_or_else(|| panic!("missing EndedAt mark"));

    // Turn 1 opens the session (sends session.start); Turn 2 reads session.started -> Ready.
    let _ = futures::executor::block_on(session.turn(&clock));
    let _ = futures::executor::block_on(session.turn(&clock));
    clock.0.store(
        u64::try_from(start_at.as_duration().as_millis()).unwrap_or(0),
        std::sync::atomic::Ordering::SeqCst,
    );
    assert!(
        session
            .media(clock.now(), LiveMedia::Activity(start_mark))
            .is_ok()
    );
    // Turn 3 reads session.input_transcript.delta while speech is active.
    let _ = futures::executor::block_on(session.turn(&clock));
    clock.0.store(
        u64::try_from(end_at.as_duration().as_millis()).unwrap_or(0),
        std::sync::atomic::Ordering::SeqCst,
    );
    assert!(
        session
            .media(clock.now(), LiveMedia::Activity(end_mark))
            .is_ok()
    );
    // Turn 4 advances clock past `quiet` (200 ms) -> Utterances emits LiveEvent::PersonSaid.
    let _ = futures::executor::block_on(session.turn(&clock));

    let mut saw_person_said = false;
    while let Some(ev) = session.event() {
        if let LiveEvent::PersonSaid { text, why } = ev {
            assert_eq!(text, "Hello my name is Sam Rivera");
            assert_eq!(why, UtteranceClose::Quiet);
            saw_person_said = true;
        }
    }
    assert!(
        saw_person_said,
        "detector marks + transcript must emit LiveEvent::PersonSaid"
    );
}

/// Real Silero v5 ONNX verification against the committed 20 s 3-phrase clip
/// at both 16 kHz (two threshold settings) and 8 kHz (decimated), plus lag/recovery
/// and clean close.
///
/// Run with `RIG_VAD_MODEL_PATH=/path/to/silero_vad.onnx cargo nextest run -p vad_marks -- --ignored`.
#[test]
#[ignore = "requires local Silero v5 ONNX weights (set RIG_VAD_MODEL_PATH)"]
fn silero_detects_three_phrases_within_edges_and_reports_lag() {
    let model_path = std::env::var("RIG_VAD_MODEL_PATH").unwrap_or_else(|_| {
        panic!(
            "set RIG_VAD_MODEL_PATH to a downloaded Silero v5 ONNX model matching SHA-256 {}",
            SILERO_V5_SHA256
        )
    });

    let (wav_path, json_path) = fixture_paths();
    let pcm = read_wav_pcm16_mono(&wav_path, 16_000);
    let sidecar: Sidecar = serde_json::from_str(
        &std::fs::read_to_string(&json_path).unwrap_or_else(|e| panic!("read sidecar: {e}")),
    )
    .unwrap_or_else(|e| panic!("parse sidecar: {e}"));

    for (name, tier) in [
        (
            "default_sensitive",
            VadTier {
                start_threshold: 0.45,
                end_threshold: 0.30,
                min_speech: Duration::from_millis(96),
                min_silence: Duration::from_millis(500),
            },
        ),
        (
            "stricter",
            VadTier {
                start_threshold: 0.55,
                end_threshold: 0.35,
                min_speech: Duration::from_millis(128),
                min_silence: Duration::from_millis(640),
            },
        ),
    ] {
        let cfg = SileroConfig {
            sample_rate: SampleRate::Rate16k,
            primary: tier,
            secondary: None,
            lag: Some(LagPolicy {
                warn_after: Duration::from_millis(150),
                recover_below: Duration::from_millis(50),
            }),
        };
        let mut vad = Silero::from_file_verified(&model_path, SILERO_V5_SHA256, cfg)
            .unwrap_or_else(|e| panic!("{name}: load silero: {e}"));

        let mut starts = Vec::new();
        let mut ends = Vec::new();
        for (idx, chunk) in pcm.chunks(320).enumerate() {
            let ms = u64::try_from(idx).unwrap_or(0) * 20;
            let at = TrackAt(Duration::from_millis(ms));
            for mark in vad.push_with_clock(chunk, at, Duration::from_millis(ms)) {
                match mark {
                    Activity::Started => starts.push(ms),
                    Activity::EndedAt(pos) => {
                        ends.push(u64::try_from(pos.as_duration().as_millis()).unwrap_or(0));
                    }
                    Activity::Ended => ends.push(ms),
                    Activity::Lagging { .. } => panic!("{name}: unexpected lag on real-time feed"),
                    Activity::Stopped => panic!("{name}: unexpected stop"),
                }
            }
        }

        assert_eq!(
            starts.len(),
            3,
            "{name}: expected 3 Started marks, got starts={starts:?} ends={ends:?}"
        );
        assert_eq!(
            ends.len(),
            3,
            "{name}: expected 3 Ended marks, got starts={starts:?} ends={ends:?}"
        );

        for (i, phrase) in sidecar.phrases.iter().enumerate() {
            let start = starts.get(i).copied().unwrap_or(0);
            let end = ends.get(i).copied().unwrap_or(0);
            let expected_onset =
                phrase.start_ms + u64::try_from(tier.min_speech.as_millis()).unwrap_or(0);
            assert!(
                start.abs_diff(expected_onset) <= 200,
                "{name}: phrase {i} start {start}ms too far from expected onset {expected_onset}ms",
            );
            assert!(
                end.abs_diff(phrase.end_ms) <= 250,
                "{name}: phrase {i} end {end}ms too far from sidecar end {}ms",
                phrase.end_ms
            );
        }

        // Contiguous slow-feed lag & recovery + clean close stop.
        vad.reset();
        let mut saw_lag = false;
        let frame = pcm.get(24_000..24_320).unwrap_or(&[]);
        let _ = vad.push_with_clock(frame, TrackAt::ZERO, Duration::ZERO);
        for mark in vad.push_with_clock(
            frame,
            TrackAt(Duration::from_millis(20)),
            Duration::from_millis(300),
        ) {
            if matches!(mark, Activity::Lagging { .. }) {
                saw_lag = true;
            }
        }
        assert!(saw_lag, "{name}: slow feed must emit Activity::Lagging");
        assert!(vad.is_lagging());
        // Burst contiguous frames to catch back up to wall clock 300ms.
        for step in 2..=15u64 {
            let _ = vad.push_with_clock(
                frame,
                TrackAt(Duration::from_millis(step * 20)),
                Duration::from_millis(300),
            );
        }
        assert!(!vad.is_lagging(), "{name}: catching up must clear lag");

        let close_marks: Vec<_> = vad.close().into_iter().collect();
        assert!(close_marks.contains(&Activity::Stopped));
        assert!(vad.is_stopped());
    }

    // Also verify real Silero v5 ONNX at 8 kHz (decimated 2:1) detects all 3 phrases.
    let pcm_8k: Vec<i16> = pcm.iter().step_by(2).copied().collect();
    let cfg_8k = SileroConfig {
        sample_rate: SampleRate::Rate8k,
        primary: VadTier {
            start_threshold: 0.45,
            end_threshold: 0.30,
            min_speech: Duration::from_millis(96),
            min_silence: Duration::from_millis(500),
        },
        secondary: None,
        lag: None,
    };
    let mut vad_8k = Silero::from_file_verified(&model_path, SILERO_V5_SHA256, cfg_8k)
        .unwrap_or_else(|e| panic!("8k load silero: {e}"));
    let marks_8k = vad_8k.push_all_with_clock(&pcm_8k, TrackAt::ZERO, Duration::ZERO);
    let starts_8k = marks_8k
        .iter()
        .filter(|m| matches!(m, Activity::Started))
        .count();
    let ends_8k = marks_8k
        .iter()
        .filter(|m| matches!(m, Activity::EndedAt(_)))
        .count();
    assert_eq!(starts_8k, 3, "8 kHz must detect 3 starts: {marks_8k:?}");
    assert_eq!(ends_8k, 3, "8 kHz must detect 3 ends: {marks_8k:?}");
}
