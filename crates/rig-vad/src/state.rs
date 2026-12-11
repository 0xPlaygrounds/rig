//! Pure, deterministic voice-activity state machine decoupled from ONNX I/O.

use std::time::{Duration, Instant};

use rig_core::live::{Activity, ActivityBatch, SpeechDetector, TrackAt};

use crate::config::{LagPolicy, SampleRate, SileroConfig, VadTier};
use crate::error::VadError;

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
    Quiet {
        pending_speech: Duration,
    },
    Speaking {
        pending_silence: Duration,
        last_speech_at: TrackAt,
    },
}

#[derive(Clone, Copy, Debug)]
struct TierTracker {
    tier: VadTier,
    mode: TierMode,
    last_speech_at: TrackAt,
}

impl TierTracker {
    fn new(tier: VadTier) -> Self {
        Self {
            tier,
            mode: TierMode::Quiet {
                pending_speech: Duration::ZERO,
            },
            last_speech_at: TrackAt::ZERO,
        }
    }

    fn reset(&mut self) {
        self.mode = TierMode::Quiet {
            pending_speech: Duration::ZERO,
        };
        self.last_speech_at = TrackAt::ZERO;
    }

    fn is_speaking(&self) -> bool {
        matches!(self.mode, TierMode::Speaking { .. })
    }

    fn step(&mut self, prob: f32, window_dur: Duration, window_end: TrackAt) {
        match &mut self.mode {
            TierMode::Quiet { pending_speech } => {
                if prob >= self.tier.start_threshold {
                    *pending_speech = pending_speech.saturating_add(window_dur);
                    if *pending_speech >= self.tier.min_speech {
                        self.last_speech_at = window_end;
                        self.mode = TierMode::Speaking {
                            pending_silence: Duration::ZERO,
                            last_speech_at: window_end,
                        };
                    }
                } else {
                    *pending_speech = Duration::ZERO;
                }
            }
            TierMode::Speaking {
                pending_silence,
                last_speech_at,
            } => {
                if prob >= self.tier.end_threshold {
                    *pending_silence = Duration::ZERO;
                    *last_speech_at = window_end;
                    self.last_speech_at = window_end;
                } else {
                    *pending_silence = pending_silence.saturating_add(window_dur);
                    if *pending_silence >= self.tier.min_silence {
                        self.last_speech_at = *last_speech_at;
                        self.mode = TierMode::Quiet {
                            pending_speech: Duration::ZERO,
                        };
                    }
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
        if behind >= policy.warn_after {
            if !self.lagging {
                self.lagging = true;
                return Some(behind);
            }
        } else if behind <= policy.recover_below {
            self.lagging = false;
        }
        None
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
/// [`SpeechDetector::push`], [`push_with_clock`](Self::push_with_clock), or
/// [`close`](Self::close).
pub struct VadDetector<S> {
    scorer: S,
    config: SileroConfig,
    primary: TierTracker,
    secondary: Option<TierTracker>,
    speaking: bool,
    last_speech_at: TrackAt,
    pending: Vec<f32>,
    pending_start: Option<TrackAt>,
    lag: LagTracker,
    origin: Instant,
    lifecycle: Lifecycle,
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
            last_speech_at: TrackAt::ZERO,
            pending: Vec::with_capacity(window_samples.saturating_mul(2)),
            pending_start: None,
            lag: LagTracker::default(),
            origin: Instant::now(),
            lifecycle: Lifecycle::Active,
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

    /// Feed one mono 16-bit PCM frame at track position `at`, using an
    /// explicit monotonic clock reading `now` for deterministic lag detection.
    pub fn push_with_clock(&mut self, pcm: &[i16], at: TrackAt, now: Duration) -> ActivityBatch {
        let mut batch = ActivityBatch::new();
        if matches!(self.lifecycle, Lifecycle::Stopped) {
            return batch;
        }

        if let Some(policy) = self.config.lag {
            let track_end = at
                .as_duration()
                .saturating_add(self.config.sample_rate.duration_of_samples(pcm.len()));
            if let Some(behind) = self.lag.observe(policy, track_end, now) {
                batch.push(Activity::Lagging { behind });
            }
        }

        if pcm.is_empty() {
            return batch;
        }

        if self.pending.is_empty() {
            self.pending_start = Some(at);
        }
        self.pending
            .extend(pcm.iter().map(|&sample| f32::from(sample) / 32_768.0));

        let window_samples = self.config.sample_rate.window_samples();
        let window_dur = self.config.sample_rate.window_duration();

        while self.pending.len() >= window_samples {
            let window_start = self.pending_start.unwrap_or(at);
            let window_end = TrackAt(window_start.as_duration().saturating_add(window_dur));

            let prob = {
                let Some(slice) = self.pending.get(..window_samples) else {
                    break;
                };
                self.scorer.score(slice, self.config.sample_rate)
            };
            self.pending.drain(..window_samples);
            self.pending_start = if self.pending.is_empty() {
                None
            } else {
                Some(window_end)
            };

            let Some(prob) = prob.ok().filter(|p| p.is_finite()) else {
                self.lifecycle = Lifecycle::Stopped;
                self.speaking = false;
                self.pending.clear();
                self.pending_start = None;
                batch.push(Activity::Stopped);
                return batch;
            };

            self.primary.step(prob, window_dur, window_end);
            if let Some(secondary) = self.secondary.as_mut() {
                secondary.step(prob, window_dur, window_end);
            }

            let now_speaking = self.primary.is_speaking()
                || self
                    .secondary
                    .as_ref()
                    .is_some_and(TierTracker::is_speaking);

            if now_speaking {
                let latest = self.secondary.as_ref().filter(|t| t.is_speaking()).map_or(
                    self.primary.last_speech_at,
                    |t| {
                        if self.primary.is_speaking() {
                            TrackAt(
                                self.primary
                                    .last_speech_at
                                    .as_duration()
                                    .max(t.last_speech_at.as_duration()),
                            )
                        } else {
                            t.last_speech_at
                        }
                    },
                );
                self.last_speech_at = latest;
            }

            if !self.speaking && now_speaking {
                self.speaking = true;
                batch.push(Activity::Started);
            } else if self.speaking && !now_speaking {
                self.speaking = false;
                let ended_at = self
                    .secondary
                    .as_ref()
                    .map_or(self.primary.last_speech_at, |t| {
                        TrackAt(
                            self.primary
                                .last_speech_at
                                .as_duration()
                                .max(t.last_speech_at.as_duration()),
                        )
                    });
                self.last_speech_at = ended_at;
                batch.push(Activity::EndedAt(ended_at));
            }
        }

        batch
    }

    /// Signal closed input and stop the detector cleanly.
    ///
    /// If speech was active, emits [`Activity::EndedAt`] followed by
    /// [`Activity::Stopped`]. Calling `close` on an already-stopped detector
    /// returns an empty batch.
    pub fn close(&mut self) -> ActivityBatch {
        let mut batch = ActivityBatch::new();
        if matches!(self.lifecycle, Lifecycle::Stopped) {
            return batch;
        }
        if self.speaking {
            self.speaking = false;
            batch.push(Activity::EndedAt(self.last_speech_at));
        }
        self.lifecycle = Lifecycle::Stopped;
        self.pending.clear();
        self.pending_start = None;
        batch.push(Activity::Stopped);
        batch
    }

    /// Reset buffered audio, tier state, lag state, and scorer recurrent state,
    /// returning the detector to active operation.
    pub fn reset(&mut self) {
        self.scorer.reset();
        self.primary.reset();
        if let Some(secondary) = self.secondary.as_mut() {
            secondary.reset();
        }
        self.speaking = false;
        self.last_speech_at = TrackAt::ZERO;
        self.pending.clear();
        self.pending_start = None;
        self.lag.reset();
        self.origin = Instant::now();
        self.lifecycle = Lifecycle::Active;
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
