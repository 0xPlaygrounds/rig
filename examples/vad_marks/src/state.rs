//! Pure, deterministic voice-activity state machine decoupled from ONNX I/O.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use rig_core::live::{Activity, ActivityBatch, SpeechDetector, TrackAt};

use crate::config::{LagPolicy, SampleRate, SileroConfig, VadTier};
use crate::error::VadError;

/// Tolerance for treating adjacent incoming PCM chunks as contiguous (1 ms).
const CONTIGUITY_TOLERANCE: Duration = Duration::from_millis(1);

/// Probability scorer backing [`VadDetector`].
///
/// Implementations receive a single normalized `f32` audio window of length
/// `rate.window_samples()` (values in `[-1.0, 1.0]`) and return the speech
/// probability in `[0.0, 1.0]`.
pub trait ProbScorer: Send {
    /// Score one audio window at `rate`, returning speech probability in `[0.0, 1.0]`.
    ///
    /// # Errors
    /// Returns [`VadError::Inference`] if inference fails.
    fn score(&mut self, window: &[f32], rate: SampleRate) -> Result<f32, VadError>;

    /// Reset internal recurrent state (for example LSTM hidden state).
    fn reset(&mut self);
}

#[derive(Default)]
struct TierTracker {
    speaking: bool,
    pending: Duration,
}

impl TierTracker {
    /// Return true only for voiced windows, not the trailing silence hold.
    fn step(&mut self, tier: VadTier, prob: f32, window: Duration) -> bool {
        let (threshold, minimum) = if self.speaking {
            (tier.end_threshold, tier.min_silence)
        } else {
            (tier.start_threshold, tier.min_speech)
        };
        let voiced = prob >= threshold;
        if voiced == self.speaking {
            self.pending = Duration::ZERO;
        } else {
            self.pending = self.pending.saturating_add(window);
            if self.pending >= minimum {
                self.speaking = voiced;
                self.pending = Duration::ZERO;
            }
        }
        voiced && self.speaking
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct LagTracker {
    anchor: Option<(Duration, Duration)>,
    lagging: bool,
}

impl LagTracker {
    fn reset(&mut self) {
        self.anchor = None;
        self.lagging = false;
    }

    fn observe(
        &mut self,
        policy: LagPolicy,
        track_pos: Duration,
        clock: Duration,
    ) -> Option<Duration> {
        let &mut (base_track, base_clock) = self.anchor.get_or_insert((track_pos, clock));
        let audio_elapsed = track_pos.saturating_sub(base_track);
        let wall_elapsed = clock.saturating_sub(base_clock);
        let behind = wall_elapsed.saturating_sub(audio_elapsed);
        if self.lagging {
            if behind <= policy.recover_below {
                self.lagging = false;
            }
            None
        } else if behind >= policy.warn_after {
            self.lagging = true;
            Some(behind)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Lifecycle {
    Active,
    Stopped,
}

/// Generic voice activity detector driving a [`ProbScorer`] through validated
/// framing, two-tier hysteresis, real-time lag detection, and clean stop
/// semantics.
///
/// Starts no background threads; every transition happens synchronously inside
/// [`SpeechDetector::push`], [`push_with_clock`](Self::push_with_clock),
/// [`push_all_with_clock`](Self::push_all_with_clock), or
/// [`close`](Self::close).
///
/// Use either [`SpeechDetector::push`] (wall-clock domain) or the explicit
/// `*_with_clock` methods consistently between [`reset`](Self::reset) calls so
/// lag timestamps share one clock origin.
///
/// Note that [`Activity::Started`] carries no timestamp and is emitted once
/// `min_speech` of qualifying audio has been observed (typically one window
/// past `min_speech`), whereas [`Activity::EndedAt`] stamps the exact last
/// speech window edge before trailing silence.
pub struct VadDetector<S> {
    scorer: S,
    config: SileroConfig,
    primary: TierTracker,
    secondary: TierTracker,
    utterance_last_speech: Option<TrackAt>,
    /// Holds strictly fewer than `window_samples` trailing samples between calls.
    pending: Vec<f32>,
    pending_start: Option<TrackAt>,
    expected_next: Option<TrackAt>,
    pending_marks: VecDeque<Activity>,
    lag: LagTracker,
    origin: Instant,
    lifecycle: Lifecycle,
    last_error: Option<VadError>,
}

impl<S: ProbScorer> VadDetector<S> {
    /// Construct a detector around `scorer` using validated `config`.
    ///
    /// # Errors
    /// Returns [`VadError::InvalidConfig`] when `config` fails validation.
    pub fn new(scorer: S, config: SileroConfig) -> Result<Self, VadError> {
        config.validate()?;
        let window_samples = config.sample_rate.window_samples();
        Ok(Self {
            scorer,
            config,
            primary: TierTracker::default(),
            secondary: TierTracker::default(),
            utterance_last_speech: None,
            pending: Vec::with_capacity(window_samples),
            pending_start: None,
            expected_next: None,
            pending_marks: VecDeque::new(),
            lag: LagTracker::default(),
            origin: Instant::now(),
            lifecycle: Lifecycle::Active,
            last_error: None,
        })
    }

    /// Active detector configuration.
    #[must_use]
    pub const fn config(&self) -> &SileroConfig {
        &self.config
    }

    /// Whether the detector is currently inside a spoken segment.
    #[must_use]
    pub const fn is_speaking(&self) -> bool {
        self.utterance_last_speech.is_some()
    }

    /// Whether the detector is currently lagging behind real time.
    #[must_use]
    pub const fn is_lagging(&self) -> bool {
        self.lag.lagging
    }

    /// Whether the detector has permanently stopped (due to [`Self::close`] or
    /// an inference error).
    #[must_use]
    pub const fn is_stopped(&self) -> bool {
        matches!(self.lifecycle, Lifecycle::Stopped)
    }

    /// Inspect the terminal inference error that stopped this detector, if any.
    #[must_use]
    pub const fn last_error(&self) -> Option<&VadError> {
        self.last_error.as_ref()
    }

    /// Take the terminal inference error that stopped this detector, if any.
    pub fn take_error(&mut self) -> Option<VadError> {
        self.last_error.take()
    }

    /// Re-anchor real-time lag tracking on the next non-empty audio push (for
    /// example after an intentional capture mute or hold pause).
    pub fn reanchor_lag(&mut self) {
        self.lag.reset();
    }

    fn drain_batch(&mut self) -> ActivityBatch {
        let mut batch = ActivityBatch::new();
        while batch.len() < 2 {
            let Some(mark) = self.pending_marks.pop_front() else {
                break;
            };
            batch.push(mark);
        }
        batch
    }

    fn reset_audio(&mut self) {
        self.pending.clear();
        self.pending_start = None;
        self.scorer.reset();
        self.lag.reset();
    }

    fn reset_tiers(&mut self) {
        self.primary = TierTracker::default();
        self.secondary = TierTracker::default();
        self.utterance_last_speech = None;
    }

    fn handle_discontinuity(&mut self, at: TrackAt, expected: TrackAt, out: &mut Vec<Activity>) {
        self.reset_audio();
        if let Some(end) = self.utterance_last_speech {
            let hold = self.config.primary.min_silence;
            let hold = self
                .config
                .secondary
                .map_or(hold, |tier| hold.max(tier.min_silence));
            if at >= expected && at.0.saturating_sub(expected.0) < hold {
                return;
            }
            out.push(Activity::EndedAt(end));
        }
        self.reset_tiers();
    }

    fn score_window(&mut self, start: TrackAt, out: &mut Vec<Activity>) -> Result<(), VadError> {
        let rate = self.config.sample_rate;
        let prob = self.scorer.score(&self.pending, rate)?;
        if !(0.0..=1.0).contains(&prob) {
            return Err(VadError::Inference(format!(
                "speech probability out of [0.0, 1.0]: {prob}"
            )));
        }
        let window = rate.window_duration();
        let primary = self.primary.step(self.config.primary, prob, window);
        let secondary = self
            .config
            .secondary
            .is_some_and(|tier| self.secondary.step(tier, prob, window));
        if primary || secondary {
            let end = TrackAt(start.0.saturating_add(window));
            if self.utterance_last_speech.replace(end).is_none() {
                out.push(Activity::Started);
            }
        } else if !self.primary.speaking
            && !self.secondary.speaking
            && let Some(end) = self.utterance_last_speech.take()
        {
            out.push(Activity::EndedAt(end));
        }
        Ok(())
    }

    fn stop(&mut self, out: &mut Vec<Activity>) {
        self.lifecycle = Lifecycle::Stopped;
        self.utterance_last_speech = None;
        self.pending.clear();
        self.pending_start = None;
        self.expected_next = None;
        out.push(Activity::Stopped);
    }

    /// Feed one mono 16-bit PCM slice at track position `at` with explicit
    /// monotonic clock `now`, returning **every** emitted [`Activity`] mark
    /// losslessly in order (including any previously queued overflow marks).
    ///
    /// This satisfies chunk invariance (with lag disabled): feeding a
    /// contiguous recording as one slice or as many smaller slices yields the
    /// exact same sequence of speech transitions.
    pub fn push_all_with_clock(
        &mut self,
        pcm: &[i16],
        at: TrackAt,
        now: Duration,
    ) -> Vec<Activity> {
        let mut out: Vec<Activity> = self.pending_marks.drain(..).collect();
        if matches!(self.lifecycle, Lifecycle::Stopped) || pcm.is_empty() {
            return out;
        }

        if let Some(expected) = self.expected_next
            && at.as_duration().abs_diff(expected.as_duration()) > CONTIGUITY_TOLERANCE
        {
            self.handle_discontinuity(at, expected, &mut out);
        }

        let rate = self.config.sample_rate;
        let chunk_dur = rate.duration_of_samples(pcm.len());
        let track_end = at.as_duration().saturating_add(chunk_dur);

        if let Some(policy) = self.config.lag
            && let Some(behind) = self.lag.observe(policy, track_end, now)
        {
            out.push(Activity::Lagging { behind });
        }

        let size = rate.window_samples();
        let mut rest = pcm;
        while !rest.is_empty() {
            let start = *self.pending_start.get_or_insert_with(|| {
                let offset = rate.duration_of_samples(pcm.len() - rest.len());
                TrackAt(at.0.saturating_add(offset))
            });
            let take = (size - self.pending.len()).min(rest.len());
            let (samples, tail) = rest.split_at(take);
            self.pending
                .extend(samples.iter().map(|&s| f32::from(s) / 32_768.0));
            if self.pending.len() < size {
                break;
            }
            if let Err(error) = self.score_window(start, &mut out) {
                self.last_error = Some(error);
                self.stop(&mut out);
                return out;
            }
            self.pending.clear();
            self.pending_start = None;
            rest = tail;
        }
        self.expected_next = Some(TrackAt(track_end));
        out
    }

    /// Feed one mono 16-bit PCM frame at track position `at`, using an
    /// explicit monotonic clock reading `now` for deterministic lag detection.
    ///
    /// Returns up to 2 marks in [`ActivityBatch`]; if a single large slice
    /// produces more than 2 marks, overflow marks are buffered internally and
    /// delivered on subsequent calls (or [`close_all`](Self::close_all)) so
    /// no mark is ever dropped.
    pub fn push_with_clock(&mut self, pcm: &[i16], at: TrackAt, now: Duration) -> ActivityBatch {
        let produced = self.push_all_with_clock(pcm, at, now);
        self.pending_marks.extend(produced);
        self.drain_batch()
    }

    /// Signal closed input and stop the detector cleanly, returning every
    /// remaining mark (any buffered overflow marks, [`Activity::EndedAt`] if
    /// speaking, and [`Activity::Stopped`]).
    pub fn close_all(&mut self) -> Vec<Activity> {
        let mut out: Vec<Activity> = self.pending_marks.drain(..).collect();
        if matches!(self.lifecycle, Lifecycle::Stopped) {
            return out;
        }
        if let Some(end) = self.utterance_last_speech {
            out.push(Activity::EndedAt(end));
        }
        self.stop(&mut out);
        out
    }

    /// Signal closed input and stop the detector cleanly.
    ///
    /// If speech was active, emits [`Activity::EndedAt`] followed by
    /// [`Activity::Stopped`]. Calling `close` on an already-stopped detector
    /// returns any remaining buffered marks or an empty batch.
    pub fn close(&mut self) -> ActivityBatch {
        let produced = self.close_all();
        self.pending_marks.extend(produced);
        self.drain_batch()
    }

    /// Reset buffered audio, tier state, lag state, errors, and scorer
    /// recurrent state, returning the detector to active operation.
    pub fn reset(&mut self) {
        self.reset_audio();
        self.reset_tiers();
        self.expected_next = None;
        self.pending_marks.clear();
        self.origin = Instant::now();
        self.lifecycle = Lifecycle::Active;
        self.last_error = None;
    }
}

impl<S: ProbScorer> SpeechDetector for VadDetector<S> {
    fn push(&mut self, pcm: &[i16], at: TrackAt) -> ActivityBatch {
        let now = self.origin.elapsed();
        self.push_with_clock(pcm, at, now)
    }
}

#[cfg(test)]
mod tests;
