use std::path::PathBuf;
use std::time::Duration;

use futures::SinkExt as _;
use rig_core::live::{
    Activity, AudioFormat, LiveMedia, LiveSetup, SpeechDetector, TrackAt, Utterances,
};
use rig_core::providers::openai::gpt_live::GptLive;
use rig_core::session::LinkSession;
use rig_vad::{
    LagPolicy, ProbScorer, SILERO_V5_SHA256, SampleRate, Silero, SileroConfig, VadDetector,
    VadError, VadTier,
};
use serde::Deserialize;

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

fn read_wav_pcm16(path: &std::path::Path) -> Vec<i16> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    // Locate the `data` chunk cleanly rather than assuming a fixed 44-byte header.
    let mut offset = 12usize;
    while let Some(header) = bytes.get(offset..offset + 8) {
        let len_bytes: [u8; 4] = [
            header.get(4).copied().unwrap_or(0),
            header.get(5).copied().unwrap_or(0),
            header.get(6).copied().unwrap_or(0),
            header.get(7).copied().unwrap_or(0),
        ];
        let chunk_len = usize::try_from(u32::from_le_bytes(len_bytes)).unwrap_or(0);
        let payload_start = offset.saturating_add(8);
        if header.get(..4) == Some(b"data") {
            let payload = bytes
                .get(payload_start..payload_start.saturating_add(chunk_len))
                .unwrap_or_default();
            return payload
                .chunks_exact(2)
                .map(|pair| {
                    let lo = pair.first().copied().unwrap_or(0);
                    let hi = pair.get(1).copied().unwrap_or(0);
                    i16::from_le_bytes([lo, hi])
                })
                .collect();
        }
        offset = payload_start.saturating_add(chunk_len + (chunk_len & 1));
    }
    panic!("WAV file {} has no data chunk", path.display());
}

/// Offline integration test proving `VadDetector` marks feed `GptLive`
/// (`LiveMedia::Activity`) and `Utterances` unchanged, with zero threads or
/// external model downloads required.
#[test]
fn detector_marks_drive_live_utterances_unchanged() {
    struct EnergyScorer;
    impl ProbScorer for EnergyScorer {
        fn score(&mut self, window: &[f32], _rate: SampleRate) -> Result<f32, VadError> {
            let energy: f32 = window.iter().map(|s| s.abs()).sum::<f32>() / window.len() as f32;
            Ok(if energy > 0.01 { 0.95 } else { 0.02 })
        }
        fn reset(&mut self) {}
    }

    let (wav_path, json_path) = fixture_paths();
    let pcm = read_wav_pcm16(&wav_path);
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
        intra_threads: 1,
    };
    let mut detector =
        VadDetector::new(EnergyScorer, cfg).unwrap_or_else(|e| panic!("valid config: {e}"));

    // Feed 20 ms frames (320 samples at 16 kHz) and collect Activity marks.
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

    // Verify the exact same Activity marks feed `GptLive` via `LiveMedia::Activity`
    // and close an utterance cleanly.
    let setup = LiveSetup {
        model: "gpt-live-1".into(),
        instructions: "Listen.".into(),
        ..LiveSetup::default()
    };
    let machine = GptLive::new(setup)
        .with_input_track(rig_core::live::InputTrack::as_received(
            AudioFormat::PCM_16K,
        ))
        .unwrap_or_else(|e| panic!("track: {e}"))
        .with_utterances(Utterances::default());
    let opened = rig_core::driver::Opened::duplex(
        futures::sink::drain().sink_map_err(|never| match never {}),
        futures::stream::iter([Ok(rig_core::link::Recv::Frame(
            rig_core::live::LiveLane::Control,
            r#"{"type":"session.started","session":{"id":"live_vad","model":"gpt-live-1"}}"#
                .to_owned(),
        ))]),
    );
    let mut session = LinkSession::from_opened(machine, opened);
    // Feed first speech Started and EndedAt directly from the detector marks.
    if let Some((at, start_mark)) = marks.iter().find(|(_, m)| matches!(m, Activity::Started)) {
        assert!(
            session
                .media(at.as_duration(), LiveMedia::Activity(*start_mark))
                .is_ok()
        );
    }
    if let Some((at, end_mark)) = marks
        .iter()
        .find(|(_, m)| matches!(m, Activity::EndedAt(_)))
    {
        assert!(
            session
                .media(at.as_duration(), LiveMedia::Activity(*end_mark))
                .is_ok()
        );
    }
}

/// Real Silero v5 ONNX verification against the committed 20 s 3-phrase clip.
///
/// Run with `RIG_VAD_MODEL_PATH=/path/to/silero_vad.onnx cargo nextest run -p rig-vad -- --ignored`.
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
    let pcm = read_wav_pcm16(&wav_path);
    let sidecar: Sidecar = serde_json::from_str(
        &std::fs::read_to_string(&json_path).unwrap_or_else(|e| panic!("read sidecar: {e}")),
    )
    .unwrap_or_else(|e| panic!("parse sidecar: {e}"));

    // Run at two distinct threshold/min_speech/min_silence configurations.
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
            intra_threads: 1,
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
                        ends.push(u64::try_from(pos.as_duration().as_millis()).unwrap_or(0))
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

        // Each speech start and end must fall close to the sidecar's phrase edges
        // (accounting for min_speech onset delay and Silero's 32 ms window quantization).
        for (i, phrase) in sidecar.phrases.iter().enumerate() {
            let start = starts.get(i).copied().unwrap_or(0);
            let end = ends.get(i).copied().unwrap_or(0);
            let expected_onset =
                phrase.start_ms + u64::try_from(tier.min_speech.as_millis()).unwrap_or(0);
            assert!(
                start.abs_diff(expected_onset) <= 200,
                "{name}: phrase {i} start {start}ms too far from expected onset {expected_onset}ms (phrase start {}ms)",
                phrase.start_ms
            );
            assert!(
                end.abs_diff(phrase.end_ms) <= 250,
                "{name}: phrase {i} end {end}ms too far from sidecar end {}ms",
                phrase.end_ms
            );
        }

        // Slow-feed lag & recovery + clean close stop.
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
        let _ = vad.push_with_clock(
            frame,
            TrackAt(Duration::from_millis(300)),
            Duration::from_millis(300),
        );
        assert!(!vad.is_lagging(), "{name}: catching up must clear lag");

        let close_marks: Vec<_> = vad.close().into_iter().collect();
        assert!(close_marks.contains(&Activity::Stopped));
        assert!(vad.is_stopped());
    }
}
