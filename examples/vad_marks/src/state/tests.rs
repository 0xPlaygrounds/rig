use std::collections::VecDeque;
use std::time::Duration;

use rig_core::live::{Activity, TrackAt};

use super::{ProbScorer, VadDetector};
use crate::config::{LagPolicy, SampleRate, SileroConfig, VadTier};
use crate::error::VadError;

struct ScriptScorer {
    probs: VecDeque<Result<f32, &'static str>>,
    resets: usize,
}

impl ScriptScorer {
    fn from_probs(probs: impl IntoIterator<Item = f32>) -> Self {
        Self {
            probs: probs.into_iter().map(Ok).collect(),
            resets: 0,
        }
    }
}

impl ProbScorer for ScriptScorer {
    fn score(&mut self, _window: &[f32], _rate: SampleRate) -> Result<f32, VadError> {
        match self.probs.pop_front() {
            Some(Ok(p)) => Ok(p),
            Some(Err(msg)) => Err(VadError::Inference(msg.to_owned())),
            None => Ok(0.0),
        }
    }

    fn reset(&mut self) {
        self.resets = self.resets.saturating_add(1);
    }
}

#[test]
fn config_validation_rejects_bad_thresholds_and_lag_policy() {
    let mut bad = SileroConfig::default();
    bad.primary.end_threshold = 0.8;
    bad.primary.start_threshold = 0.5;
    assert!(VadDetector::new(ScriptScorer::from_probs([]), bad).is_err());

    let mut nan_cfg = SileroConfig::default();
    nan_cfg.primary.start_threshold = f32::NAN;
    assert!(VadDetector::new(ScriptScorer::from_probs([]), nan_cfg).is_err());

    let bad_lag = SileroConfig {
        lag: Some(LagPolicy {
            warn_after: Duration::from_millis(50),
            recover_below: Duration::from_millis(100),
        }),
        ..SileroConfig::default()
    };
    assert!(VadDetector::new(ScriptScorer::from_probs([]), bad_lag).is_err());

    // Equal warn_after and recover_below is also rejected so recovery is unambiguous.
    let equal_lag = SileroConfig {
        lag: Some(LagPolicy {
            warn_after: Duration::from_millis(100),
            recover_below: Duration::from_millis(100),
        }),
        ..SileroConfig::default()
    };
    assert!(VadDetector::new(ScriptScorer::from_probs([]), equal_lag).is_err());
}

#[test]
fn short_silence_gap_below_min_silence_emits_no_end() {
    let mut probs = Vec::new();
    probs.extend(std::iter::repeat_n(0.9, 10));
    probs.extend(std::iter::repeat_n(0.05, 5));
    probs.extend(std::iter::repeat_n(0.9, 10));
    probs.extend(std::iter::repeat_n(0.05, 12));

    let cfg = SileroConfig {
        sample_rate: SampleRate::Rate16k,
        primary: VadTier {
            start_threshold: 0.5,
            end_threshold: 0.35,
            min_speech: Duration::from_millis(128),
            min_silence: Duration::from_millis(320),
        },
        secondary: None,
        lag: None,
    };
    let mut vad = VadDetector::new(ScriptScorer::from_probs(probs), cfg)
        .unwrap_or_else(|e| panic!("valid config: {e}"));

    let frame = vec![0i16; 320];
    let mut marks = Vec::new();
    for idx in 0..65u64 {
        let at = TrackAt(Duration::from_millis(idx * 20));
        let now = Duration::from_millis(idx * 20);
        for mark in vad.push_with_clock(&frame, at, now) {
            marks.push((at, mark));
        }
    }

    let starts = marks
        .iter()
        .filter(|(_, m)| matches!(m, Activity::Started))
        .count();
    let ends = marks
        .iter()
        .filter(|(_, m)| matches!(m, Activity::EndedAt(_)))
        .count();
    assert_eq!(
        starts, 1,
        "short gap must not split one utterance: {marks:?}"
    );
    assert_eq!(
        ends, 1,
        "final silence must close utterance once: {marks:?}"
    );
}

#[test]
fn chunk_invariance_and_lossless_overflow_on_large_pushes() {
    // 32 ms minima: speech(1), silence(1), speech(1) -> 3 marks in a single 96 ms slice.
    let pattern = vec![0.9, 0.05, 0.9, 0.05];
    let cfg = SileroConfig {
        sample_rate: SampleRate::Rate16k,
        primary: VadTier {
            start_threshold: 0.5,
            end_threshold: 0.35,
            min_speech: Duration::from_millis(32),
            min_silence: Duration::from_millis(32),
        },
        secondary: None,
        lag: None,
    };

    // Single large push of 4 windows (2048 samples = 128 ms) via push_all_with_clock.
    let pcm = vec![0i16; 512 * 4];
    let mut one_shot = VadDetector::new(ScriptScorer::from_probs(pattern.clone()), cfg)
        .unwrap_or_else(|e| panic!("valid config: {e}"));
    let whole_marks = one_shot.push_all_with_clock(&pcm, TrackAt::ZERO, Duration::ZERO);
    assert_eq!(
        whole_marks,
        vec![
            Activity::Started,
            Activity::EndedAt(TrackAt(Duration::from_millis(32))),
            Activity::Started,
            Activity::EndedAt(TrackAt(Duration::from_millis(96))),
        ]
    );

    // Same samples fed in 20 ms (320-sample) slices must produce identical marks.
    let mut chunked = VadDetector::new(ScriptScorer::from_probs(pattern.clone()), cfg)
        .unwrap_or_else(|e| panic!("valid config: {e}"));
    let mut chunked_marks = Vec::new();
    for (idx, chunk) in pcm.chunks(320).enumerate() {
        let at = TrackAt(Duration::from_millis(u64::try_from(idx).unwrap_or(0) * 20));
        chunked_marks.extend(chunked.push_all_with_clock(chunk, at, at.as_duration()));
    }
    assert_eq!(whole_marks, chunked_marks, "chunk invariance violated");

    // Through the 2-slot ActivityBatch API (`push_with_clock`), overflow marks are
    // preserved and drained cleanly on subsequent calls/close instead of dropped.
    let mut batched = VadDetector::new(ScriptScorer::from_probs(pattern), cfg)
        .unwrap_or_else(|e| panic!("valid config: {e}"));
    let mut drained: Vec<Activity> = batched
        .push_with_clock(&pcm, TrackAt::ZERO, Duration::ZERO)
        .into_iter()
        .collect();
    assert_eq!(drained.len(), 2);
    // Subsequent calls drain the remaining queued marks + Stopped on close.
    drained.extend(batched.push_with_clock(
        &[],
        TrackAt(Duration::from_millis(128)),
        Duration::ZERO,
    ));
    drained.extend(batched.close());
    assert_eq!(
        drained,
        vec![
            Activity::Started,
            Activity::EndedAt(TrackAt(Duration::from_millis(32))),
            Activity::Started,
            Activity::EndedAt(TrackAt(Duration::from_millis(96))),
            Activity::Stopped,
        ]
    );
}

#[test]
fn two_tier_close_never_backdates_last_speech_edge() {
    // Primary starts and hears speech on windows 1..=3 (ends after 1 silent window = 32ms);
    // Secondary starts on window 1 only (end_threshold 0.95) and holds for 5 silent windows.
    // Closing at window 4 (while primary expired and secondary is still in silence hold)
    // must still stamp window 3 (96ms), NOT secondary's older window 1 (32ms).
    let probs = [0.96, 0.70, 0.70, 0.05];
    let cfg = SileroConfig {
        sample_rate: SampleRate::Rate16k,
        primary: VadTier {
            start_threshold: 0.60,
            end_threshold: 0.50,
            min_speech: Duration::from_millis(32),
            min_silence: Duration::from_millis(32),
        },
        secondary: Some(VadTier {
            start_threshold: 0.95,
            end_threshold: 0.95,
            min_speech: Duration::from_millis(32),
            min_silence: Duration::from_millis(320),
        }),
        lag: None,
    };
    let mut vad = VadDetector::new(ScriptScorer::from_probs(probs), cfg)
        .unwrap_or_else(|e| panic!("valid config: {e}"));

    let frame = vec![0i16; 512];
    for idx in 0..4u64 {
        let at = TrackAt(Duration::from_millis(idx * 32));
        let _ = vad.push_all_with_clock(&frame, at, at.as_duration());
    }
    assert!(
        vad.is_speaking(),
        "secondary silence hold keeps utterance open"
    );
    let closed = vad.close_all();
    assert_eq!(
        closed,
        vec![
            Activity::EndedAt(TrackAt(Duration::from_millis(96))),
            Activity::Stopped,
        ]
    );
}

#[test]
fn discontinuity_clears_pending_resets_scorer_and_never_stitches_audio() {
    let cfg = SileroConfig {
        sample_rate: SampleRate::Rate16k,
        primary: VadTier {
            start_threshold: 0.5,
            end_threshold: 0.35,
            min_speech: Duration::from_millis(32),
            min_silence: Duration::from_millis(32),
        },
        secondary: None,
        lag: None,
    };
    let mut vad = VadDetector::new(ScriptScorer::from_probs([0.9, 0.05]), cfg)
        .unwrap_or_else(|e| panic!("valid config: {e}"));

    // 256 samples (16 ms) at t=0 leaves half a window pending.
    let half = vec![0i16; 256];
    let m0 = vad.push_all_with_clock(&half, TrackAt::ZERO, Duration::ZERO);
    assert!(m0.is_empty());

    // Jump to t=1000 ms with another 256 samples: must NOT stitch into a 32 ms window!
    let m1 = vad.push_all_with_clock(
        &half,
        TrackAt(Duration::from_secs(1)),
        Duration::from_secs(1),
    );
    assert!(
        m1.is_empty(),
        "discontinuous halves must not be stitched: {m1:?}"
    );

    // Next contiguous 256 samples at t=1016 ms completes the window at t=1032 ms.
    let m2 = vad.push_all_with_clock(
        &half,
        TrackAt(Duration::from_millis(1016)),
        Duration::from_millis(1016),
    );
    assert_eq!(m2, vec![Activity::Started]);
    let m3 = vad.push_all_with_clock(
        &vec![0i16; 512],
        TrackAt(Duration::from_millis(1032)),
        Duration::from_millis(1032),
    );
    assert_eq!(
        m3,
        vec![Activity::EndedAt(TrackAt(Duration::from_millis(1032)))]
    );
}

#[test]
fn slow_feed_reports_lag_recovers_empty_push_ignored_and_errors_retained() {
    let cfg = SileroConfig {
        sample_rate: SampleRate::Rate16k,
        primary: VadTier {
            start_threshold: 0.5,
            end_threshold: 0.35,
            min_speech: Duration::from_millis(32),
            min_silence: Duration::from_millis(128),
        },
        secondary: None,
        lag: Some(LagPolicy {
            warn_after: Duration::from_millis(100),
            recover_below: Duration::from_millis(20),
        }),
    };

    let mut vad = VadDetector::new(ScriptScorer::from_probs([0.9, 0.9, 0.9, 0.9, 0.9]), cfg)
        .unwrap_or_else(|e| panic!("valid config: {e}"));
    let frame = vec![0i16; 512]; // 32 ms

    // Empty push must not anchor lag or emit Lagging.
    assert!(
        vad.push_with_clock(&[], TrackAt::ZERO, Duration::ZERO)
            .is_empty()
    );
    assert!(
        vad.push_with_clock(&[], TrackAt::ZERO, Duration::from_secs(5))
            .is_empty()
    );

    // Real anchor at t=0, clock=5000ms.
    let m0 = vad.push_with_clock(&frame, TrackAt::ZERO, Duration::from_secs(5));
    assert!(m0.iter().any(|m| matches!(m, Activity::Started)));
    assert!(!vad.is_lagging());

    // Wall clock jumps 200 ms while audio only advanced 32 ms -> lag = 168 ms >= 100 ms.
    let m1 = vad.push_with_clock(
        &frame,
        TrackAt(Duration::from_millis(32)),
        Duration::from_millis(5200),
    );
    assert!(
        m1.iter().any(
            |m| matches!(m, Activity::Lagging { behind } if behind >= Duration::from_millis(100))
        ),
        "expected Lagging mark, got {m1:?}"
    );
    assert!(vad.is_lagging());

    // Catch back up (reanchor_lag after intentional pause clears lag).
    vad.reanchor_lag();
    assert!(!vad.is_lagging());

    // Out-of-range finite probability (1.5) stops detector and preserves error.
    let mut vad_oob = VadDetector::new(ScriptScorer::from_probs([1.5]), cfg)
        .unwrap_or_else(|e| panic!("valid config: {e}"));
    let oob_marks: Vec<_> = vad_oob
        .push_with_clock(&frame, TrackAt::ZERO, Duration::ZERO)
        .into_iter()
        .collect();
    assert_eq!(oob_marks, vec![Activity::Stopped]);
    assert!(vad_oob.is_stopped());
    assert!(matches!(vad_oob.take_error(), Some(VadError::Inference(_))));

    // Scorer error transitions immediately to Stopped and retains VadError.
    let failing = ScriptScorer {
        probs: VecDeque::from([Err("ort error")]),
        resets: 0,
    };
    let mut vad_err =
        VadDetector::new(failing, cfg).unwrap_or_else(|e| panic!("valid config: {e}"));
    let err_marks: Vec<_> = vad_err
        .push_with_clock(&frame, TrackAt::ZERO, Duration::ZERO)
        .into_iter()
        .collect();
    assert_eq!(err_marks, vec![Activity::Stopped]);
    assert!(vad_err.is_stopped());
    assert!(matches!(vad_err.last_error(), Some(VadError::Inference(msg)) if msg == "ort error"));
}
