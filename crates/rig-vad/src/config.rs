//! Validated configuration types for local Silero voice activity detection.

use std::time::Duration;

use rig_core::live::AudioFormat;

use crate::error::VadError;

/// Sample rate supported by Silero VAD v5.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub enum SampleRate {
    /// 8 kHz mono 16-bit PCM (256-sample windows, 32-sample rolling context).
    Rate8k,
    /// 16 kHz mono 16-bit PCM (512-sample windows, 64-sample rolling context).
    #[default]
    Rate16k,
}

impl SampleRate {
    /// Sample rate in Hz.
    #[must_use]
    pub const fn hz(self) -> u32 {
        match self {
            Self::Rate8k => 8_000,
            Self::Rate16k => 16_000,
        }
    }

    /// Number of new samples consumed per Silero inference window (32 ms).
    #[must_use]
    pub const fn window_samples(self) -> usize {
        match self {
            Self::Rate8k => 256,
            Self::Rate16k => 512,
        }
    }

    /// Number of trailing samples prepended from the prior window as context.
    #[must_use]
    pub const fn context_samples(self) -> usize {
        match self {
            Self::Rate8k => 32,
            Self::Rate16k => 64,
        }
    }

    /// Duration of one Silero inference window (32 ms at both 8 kHz and 16 kHz).
    #[must_use]
    pub const fn window_duration(self) -> Duration {
        Duration::from_millis(32)
    }

    /// Corresponding [`AudioFormat`].
    #[must_use]
    pub const fn audio_format(self) -> AudioFormat {
        match self {
            Self::Rate8k => AudioFormat::PCM_8K,
            Self::Rate16k => AudioFormat::PCM_16K,
        }
    }

    /// Exact duration of `samples` PCM samples at this sample rate.
    #[must_use]
    pub fn duration_of_samples(self, samples: usize) -> Duration {
        let rate = u128::from(self.hz());
        let nanos = u128::try_from(samples)
            .unwrap_or(u128::MAX)
            .saturating_mul(1_000_000_000)
            / rate;
        let secs = u64::try_from(nanos / 1_000_000_000).unwrap_or(u64::MAX);
        let subsec_nanos = u32::try_from(nanos % 1_000_000_000).unwrap_or(0);
        Duration::new(secs, subsec_nanos)
    }
}

/// Threshold and minimum-duration settings for one VAD sensitivity tier.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VadTier {
    /// Speech probability above which a frame counts as speech (`(0.0, 1.0]`).
    pub start_threshold: f32,
    /// Speech probability below which active speech counts as silence (`(0.0, start_threshold]`).
    pub end_threshold: f32,
    /// Continuous speech required before emitting [`rig_core::live::Activity::Started`].
    pub min_speech: Duration,
    /// Continuous silence required before emitting [`rig_core::live::Activity::EndedAt`].
    pub min_silence: Duration,
}

impl Default for VadTier {
    fn default() -> Self {
        Self {
            start_threshold: 0.5,
            end_threshold: 0.35,
            min_speech: Duration::from_millis(128),
            min_silence: Duration::from_millis(320),
        }
    }
}

impl VadTier {
    /// Validate probability bounds and hysteresis ordering.
    ///
    /// # Errors
    /// Returns [`VadError::InvalidConfig`] when thresholds are non-finite, out
    /// of `(0.0, 1.0]`, or when `end_threshold > start_threshold`.
    pub fn validate(&self, field: &'static str) -> Result<(), VadError> {
        if !self.start_threshold.is_finite()
            || self.start_threshold <= 0.0
            || self.start_threshold > 1.0
        {
            return Err(VadError::InvalidConfig {
                field,
                reason: "start_threshold must be finite and in (0.0, 1.0]".into(),
            });
        }
        if !self.end_threshold.is_finite()
            || self.end_threshold <= 0.0
            || self.end_threshold > self.start_threshold
        {
            return Err(VadError::InvalidConfig {
                field,
                reason: "end_threshold must be finite and in (0.0, start_threshold]".into(),
            });
        }
        Ok(())
    }
}

/// Policy for detecting and recovering from real-time processing lag.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LagPolicy {
    /// Emit [`rig_core::live::Activity::Lagging`] once processing falls behind
    /// incoming audio track time by at least this duration.
    pub warn_after: Duration,
    /// Clear the lagging state once lag drops to or below this duration,
    /// allowing future stalls to be reported again.
    pub recover_below: Duration,
}

impl Default for LagPolicy {
    fn default() -> Self {
        Self {
            warn_after: Duration::from_millis(150),
            recover_below: Duration::from_millis(50),
        }
    }
}

impl LagPolicy {
    /// Validate lag thresholds.
    ///
    /// # Errors
    /// Returns [`VadError::InvalidConfig`] when `warn_after` is zero or
    /// `recover_below > warn_after`.
    pub fn validate(&self) -> Result<(), VadError> {
        if self.warn_after.is_zero() {
            return Err(VadError::InvalidConfig {
                field: "lag.warn_after",
                reason: "warn_after must be greater than zero".into(),
            });
        }
        if self.recover_below > self.warn_after {
            return Err(VadError::InvalidConfig {
                field: "lag.recover_below",
                reason: "recover_below must not exceed warn_after".into(),
            });
        }
        Ok(())
    }
}

/// Complete configuration for [`crate::Silero`] and [`crate::VadDetector`].
///
/// Supports one primary [`VadTier`] plus an optional secondary confirmation
/// tier (when set, either tier can sustain active speech until both tiers
/// observe `min_silence`, and either tier meeting its `min_speech` can trigger
/// speech onset).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SileroConfig {
    /// Audio sample rate (`8 kHz` or `16 kHz`).
    pub sample_rate: SampleRate,
    /// Primary detection tier.
    pub primary: VadTier,
    /// Optional secondary tier for two-tier onset/hold detection.
    pub secondary: Option<VadTier>,
    /// Optional real-time lag detection and recovery policy.
    pub lag: Option<LagPolicy>,
    /// Intra-op ONNX Runtime thread count (defaults to `1`, spawning no extra threads).
    pub intra_threads: usize,
}

impl Default for SileroConfig {
    fn default() -> Self {
        Self {
            sample_rate: SampleRate::Rate16k,
            primary: VadTier::default(),
            secondary: None,
            lag: Some(LagPolicy::default()),
            intra_threads: 1,
        }
    }
}

impl SileroConfig {
    /// Validate all fields of this configuration.
    ///
    /// # Errors
    /// Returns [`VadError::InvalidConfig`] if any threshold, lag policy, or
    /// thread count is invalid.
    pub fn validate(&self) -> Result<(), VadError> {
        self.primary.validate("primary")?;
        if let Some(secondary) = &self.secondary {
            secondary.validate("secondary")?;
        }
        if let Some(lag) = &self.lag {
            lag.validate()?;
        }
        if self.intra_threads == 0 {
            return Err(VadError::InvalidConfig {
                field: "intra_threads",
                reason: "intra_threads must be at least 1".into(),
            });
        }
        Ok(())
    }
}
