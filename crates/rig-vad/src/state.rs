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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TierMode {
    Quiet { pending_speech: Duration },
    Speaking { pending_silence: Duration },
}

#[derive(Clone, Copy, Debug)]
struct TierTracker {
    tier: VadTier,
    mode: TierMode,
}

impl TierTracker {
    fn new(tier: VadTier) -> Self {
        Self {
            tier,
            mode: TierMode::Quiet {
                pending_speech: Duration::ZERO,
            },
        }
    }

    fn reset(&mut self) {
        self.mode = TierMode::Quiet {
            pending_speech: Duration::ZERO,
        };
    }

    fn is_speaking(&self) -> bool {
        matches!(self.mode, TierMode::Speaking { .. })
    }

    /// Step this tier on one scored window. Returns `true` when this window
    /// qualifies as active speech for this tier (either starting or sustaining
    /// speech).
    fn step(&mut self, prob: f32, window_dur: Duration) -> bool {
        match &mut self.mode {
            TierMode::Quiet { pending_speech } => {
                if prob >= self.tier.start_threshold {
                    *pending_speech = pending_speech.saturating_add(window_dur);
                    if *pending_speech >= self.tier.min_speech {
                        self.mode = TierMode::Speaking {
                            pending_silence: Duration::ZERO,
                        };
                        return true;
                    }
                } else {
                    *pending_speech = Duration::ZERO;
                }
                false
            }
            TierMode::Speaking { pending_silence } => {
                if prob >= self.tier.end_threshold {
                    *pending_silence = Duration::ZERO;
                    true
                } else {
                    *pending_silence = pending_silence.saturating_add(window_dur);
                    if *pending_silence >= self.tier.min_silence {
                        self.mode = TierMode::Quiet {
                            pending_speech: Duration::ZERO,
                        };
                    }
                    false
                }
            }
        }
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
        let (base_track, base_clock) = match self.anchor {
            Some(pair) => pair,
            None => {
                self.anchor = Some((track_pos, clock));
                return None;
            }
        };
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
    secondary: Option<TierTracker>,
    speaking: bool,
    utterance_last_speech: Option<TrackAt>,
    /// Holds strictly fewer than `window_samples` trailing samples between calls.
    pending: Vec<f32>,
    pending_start: Option<TrackAt>,
    expected_next: Option<TrackAt>,
    window_buf: Vec<f32>,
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
            primary: TierTracker::new(config.primary),
            secondary: config.secondary.map(TierTracker::new),
            speaking: false,
            utterance_last_speech: None,
            pending: Vec::with_capacity(window_samples),
            pending_start: None,
            expected_next: None,
            window_buf: Vec::with_capacity(window_samples),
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
        self.speaking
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

    fn handle_discontinuity(&mut self, at: TrackAt, out: &mut Vec<Activity>) {
        // Never stitch audio across a gap or backward seek.
        self.pending.clear();
        self.pending_start = None;
        self.scorer.reset();
        self.lag.reset();

        if self.speaking {
            let ended_at = self.utterance_last_speech.unwrap_or(TrackAt::ZERO);
            let min_silence = self.secondary.map_or(self.config.primary.min_silence, |s| {
                self.config.primary.min_silence.max(s.tier.min_silence)
            });
            let backward = self
                .expected_next
                .is_some_and(|exp| at.as_duration() < exp.as_duration());
            let gap = self.expected_next.map_or(Duration::ZERO, |exp| {
                at.as_duration().saturating_sub(exp.as_duration())
            });
            if backward || gap >= min_silence {
                self.speaking = false;
                self.utterance_last_speech = None;
                self.primary.reset();
                if let Some(secondary) = self.secondary.as_mut() {
                    secondary.reset();
                }
                out.push(Activity::EndedAt(ended_at));
            }
        } else {
            self.primary.reset();
            if let Some(secondary) = self.secondary.as_mut() {
                secondary.reset();
            }
        }
    }

    fn score_window(&mut self, window_start: TrackAt, out: &mut Vec<Activity>) -> bool {
        let window_dur = self.config.sample_rate.window_duration();
        let window_end = TrackAt(window_start.as_duration().saturating_add(window_dur));

        let score = self.scorer.score(&self.window_buf, self.config.sample_rate);
        let prob = match score {
            Ok(p) if p.is_finite() && (0.0..=1.0).contains(&p) => p,
            Ok(p) => {
                self.stop_with_error(
                    VadError::Inference(format!("speech probability out of [0.0, 1.0]: {p}")),
                    out,
                );
                return false;
            }
            Err(err) => {
                self.stop_with_error(err, out);
                return false;
            }
        };

        let primary_voiced = self.primary.step(prob, window_dur);
        let secondary_voiced = self
            .secondary
            .as_mut()
            .is_some_and(|s| s.step(prob, window_dur));

        let now_speaking = self.primary.is_speaking()
            || self
                .secondary
                .as_ref()
                .is_some_and(TierTracker::is_speaking);

        if !self.speaking && now_speaking {
            self.speaking = true;
            self.utterance_last_speech = Some(window_end);
            out.push(Activity::Started);
        } else if self.speaking && now_speaking {
            if primary_voiced || secondary_voiced {
                self.utterance_last_speech = Some(window_end);
            }
        } else if self.speaking && !now_speaking {
            self.speaking = false;
            let ended_at = self.utterance_last_speech.take().unwrap_or(window_end);
            out.push(Activity::EndedAt(ended_at));
        }

        true
    }

    fn stop_with_error(&mut self, err: VadError, out: &mut Vec<Activity>) {
        self.last_error = Some(err);
        self.lifecycle = Lifecycle::Stopped;
        self.speaking = false;
        self.utterance_last_speech = None;
        self.pending.clear();
        self.pending_start = None;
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
            self.handle_discontinuity(at, &mut out);
        }

        let rate = self.config.sample_rate;
        let chunk_dur = rate.duration_of_samples(pcm.len());
        let track_end = at.as_duration().saturating_add(chunk_dur);

        if let Some(policy) = self.config.lag
            && let Some(behind) = self.lag.observe(policy, track_end, now)
        {
            out.push(Activity::Lagging { behind });
        }

        let window_samples = rate.window_samples();
        let window_dur = rate.window_duration();
        let mut cursor = 0usize;

        // Complete a partial buffered window without copying the entire input.
        if !self.pending.is_empty() {
            let need = window_samples.saturating_sub(self.pending.len());
            let take = need.min(pcm.len());
            if let Some(head) = pcm.get(..take) {
                self.pending
                    .extend(head.iter().map(|&sample| f32::from(sample) / 32_768.0));
            }
            cursor = take;
            if self.pending.len() == window_samples {
                let win_start = self.pending_start.unwrap_or(at);
                self.window_buf.clear();
                self.window_buf.extend_from_slice(&self.pending);
                self.pending.clear();
                self.pending_start = None;
                if !self.score_window(win_start, &mut out) {
                    return out;
                }
            }
        }

        // Process full windows straight out of `pcm` in O(n) time without front-draining.
        while pcm.len().saturating_sub(cursor) >= window_samples {
            let win_start = TrackAt(
                at.as_duration()
                    .saturating_add(rate.duration_of_samples(cursor)),
            );
            self.window_buf.clear();
            if let Some(slice) = pcm.get(cursor..cursor.saturating_add(window_samples)) {
                self.window_buf
                    .extend(slice.iter().map(|&sample| f32::from(sample) / 32_768.0));
            }
            cursor = cursor.saturating_add(window_samples);
            if !self.score_window(win_start, &mut out) {
                return out;
            }
        }

        // Retain strictly fewer than `window_samples` leftover samples.
        if cursor < pcm.len() {
            let rem_start = TrackAt(
                at.as_duration()
                    .saturating_add(rate.duration_of_samples(cursor)),
            );
            if self.pending.is_empty() {
                self.pending_start = Some(rem_start);
            } else if self.pending_start.is_none() {
                self.pending_start = Some(TrackAt(at.as_duration().saturating_add(
                    window_dur.saturating_sub(
                        rate.duration_of_samples(window_samples.saturating_sub(self.pending.len())),
                    ),
                )));
            }
            if let Some(tail) = pcm.get(cursor..) {
                self.pending
                    .extend(tail.iter().map(|&sample| f32::from(sample) / 32_768.0));
            }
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
        if self.speaking {
            self.speaking = false;
            let ended_at = self.utterance_last_speech.take().unwrap_or(TrackAt::ZERO);
            out.push(Activity::EndedAt(ended_at));
        }
        self.lifecycle = Lifecycle::Stopped;
        self.pending.clear();
        self.pending_start = None;
        self.expected_next = None;
        out.push(Activity::Stopped);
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
        self.scorer.reset();
        self.primary.reset();
        if let Some(secondary) = self.secondary.as_mut() {
            secondary.reset();
        }
        self.speaking = false;
        self.utterance_last_speech = None;
        self.pending.clear();
        self.pending_start = None;
        self.expected_next = None;
        self.pending_marks.clear();
        self.lag.reset();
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
