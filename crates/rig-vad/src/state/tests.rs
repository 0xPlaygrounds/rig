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

    let zero_threads = SileroConfig {
        intra_threads: 0,
        ..SileroConfig::default()
    };
    assert!(VadDetector::new(ScriptScorer::from_probs([]), zero_threads).is_err());
}

#[test]
fn short_silence_gap_below_min_silence_emits_no_end() {
    // 10 windows of speech (320 ms), 5 windows of silence (160 ms < 320 ms), 10 windows of speech,
    // then 12 windows of silence (384 ms >= 320 ms).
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
        intra_threads: 1,
    };
    let mut vad = VadDetector::new(ScriptScorer::from_probs(probs), cfg)
        .unwrap_or_else(|e| panic!("valid config: {e}"));

    // Feed 20 ms (320-sample) frames to prove arbitrary frame chunking.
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
fn two_tier_mode_holds_speech_across_soft_continuation() {
    // Primary requires 0.6 to start and drops below 0.45; secondary holds speech down to 0.25.
    let mut probs = Vec::new();
    probs.extend(std::iter::repeat_n(0.8, 5)); // starts both
    probs.extend(std::iter::repeat_n(0.30, 8)); // below primary end (0.45), above secondary end (0.25)
    probs.extend(std::iter::repeat_n(0.05, 10)); // silence on both

    let cfg = SileroConfig {
        sample_rate: SampleRate::Rate16k,
        primary: VadTier {
            start_threshold: 0.6,
            end_threshold: 0.45,
            min_speech: Duration::from_millis(64),
            min_silence: Duration::from_millis(128),
        },
        secondary: Some(VadTier {
            start_threshold: 0.4,
            end_threshold: 0.25,
            min_speech: Duration::from_millis(64),
            min_silence: Duration::from_millis(128),
        }),
        lag: None,
        intra_threads: 1,
    };
    let mut vad = VadDetector::new(ScriptScorer::from_probs(probs), cfg)
        .unwrap_or_else(|e| panic!("valid config: {e}"));

    let frame = vec![0i16; 512]; // exact 32 ms window
    let mut ended_at = None;
    for idx in 0..23u64 {
        let at = TrackAt(Duration::from_millis(idx * 32));
        for mark in vad.push_with_clock(&frame, at, Duration::from_millis(idx * 32)) {
            if let Activity::EndedAt(pos) = mark {
                ended_at = Some(pos);
            }
        }
    }
    // Last soft speech window was window 13 (13 * 32ms = 416ms), NOT window 5 (160ms).
    assert_eq!(ended_at, Some(TrackAt(Duration::from_millis(13 * 32))));
}

#[test]
fn slow_feed_reports_lag_recovers_and_close_or_error_stops_detector() {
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
        intra_threads: 1,
    };

    let mut vad = VadDetector::new(ScriptScorer::from_probs([0.9, 0.9, 0.9, 0.9, 0.9]), cfg)
        .unwrap_or_else(|e| panic!("valid config: {e}"));
    let frame = vec![0i16; 512]; // 32 ms

    // Anchor at t=0
    let m0 = vad.push_with_clock(&frame, TrackAt::ZERO, Duration::ZERO);
    assert!(m0.iter().any(|m| matches!(m, Activity::Started)));
    assert!(!vad.is_lagging());

    // Wall clock jumps 200 ms while audio only advanced 32 ms -> lag = 168 ms >= 100 ms.
    let m1 = vad.push_with_clock(
        &frame,
        TrackAt(Duration::from_millis(32)),
        Duration::from_millis(200),
    );
    assert!(
        m1.iter().any(
            |m| matches!(m, Activity::Lagging { behind } if behind >= Duration::from_millis(100))
        ),
        "expected Lagging mark, got {m1:?}"
    );
    assert!(vad.is_lagging());

    // Catch back up: audio at 200 ms while wall clock is 200 ms -> behind = 0 <= 20 ms.
    let _ = vad.push_with_clock(
        &frame,
        TrackAt(Duration::from_millis(200)),
        Duration::from_millis(200),
    );
    assert!(!vad.is_lagging(), "detector must recover when caught up");

    // Closing while speaking emits EndedAt + Stopped and ignores subsequent pushes.
    let closed: Vec<_> = vad.close().into_iter().collect();
    assert_eq!(closed.len(), 2);
    assert!(matches!(closed.first(), Some(Activity::EndedAt(_))));
    assert_eq!(closed.get(1), Some(&Activity::Stopped));
    assert!(vad.is_stopped());
    assert!(
        vad.push_with_clock(
            &frame,
            TrackAt(Duration::from_millis(232)),
            Duration::from_millis(232),
        )
        .is_empty()
    );

    // Inference failure transitions immediately to Stopped and emits Activity::Stopped.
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
}
