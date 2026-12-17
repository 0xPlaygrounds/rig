//! Low-latency offline voice activity & barge-in detector wrapping `rig-vad`
//! (`32 ms` frames at `16 kHz`).
//!
//! Incoming `24 kHz` (or `8 kHz`) PCM16 audio is automatically resampled to
//! `16 kHz` via [`Pcm16Resampler`] before entering `rig-vad`'s 512-sample
//! (`32 ms`) inference window. With the default single-window onset policy
//! (`min_speech = 32 ms`), [`VoiceActivity::SpeechStart`] fires in `< 64 ms`
//! from speech onset to drive immediate local playback hush.

use std::path::Path;
use std::time::{Duration, Instant};

use rig_core::live::{Activity, AudioFormat, TrackAt};
use rig_vad::{LagPolicy, ProbScorer, SampleRate, Silero, SileroConfig, VadDetector, VadError, VadTier};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::resample::{Pcm16Resampler, PcmRate};

/// Low-latency voice activity edge emitted by [`BargeInDetector`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceActivity {
    /// Speech onset detected — caller should immediately cut local playback.
    SpeechStart,
    /// Speech offset detected after trailing silence hysteresis.
    SpeechEnd,
}

/// Timestamped [`VoiceActivity`] transition in input stream time.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VoiceActivityEvent {
    /// Speech start or speech end edge.
    pub activity: VoiceActivity,
    /// Position in the audio stream corresponding to this transition.
    pub at: Duration,
}

/// Errors produced when configuring or feeding [`BargeInDetector`].
#[derive(Debug, Error)]
pub enum BargeInError {
    /// Underlying `rig-vad` configuration, I/O, checksum, or ONNX load error.
    #[error(transparent)]
    Vad(#[from] VadError),
    /// Little-endian PCM16 input byte slice had an odd length.
    #[error("PCM16 byte slice length must be even, got {len} bytes")]
    OddByteLength {
        /// Offending byte length.
        len: usize,
    },
}

/// Configuration for [`BargeInDetector`].
///
/// Defaults tune `rig-vad` for fast barge-in detection (`< 64 ms` from speech
/// onset at `16 kHz` with `32 ms` windows) while preserving silence hysteresis
/// to prevent chattering on short intra-word pauses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BargeInConfig {
    /// Speech probability threshold above which a 32 ms frame counts as speech.
    pub start_threshold: f32,
    /// Speech probability threshold below which active speech counts as silence.
    pub end_threshold: f32,
    /// Continuous speech required before emitting [`VoiceActivity::SpeechStart`].
    /// Default is `32 ms` (one Silero window) for `< 64 ms` barge-in latency.
    pub min_speech: Duration,
    /// Continuous silence required before emitting [`VoiceActivity::SpeechEnd`].
    /// Default is `256 ms` (eight 32 ms windows).
    pub min_silence: Duration,
    /// Optional secondary confirmation tier passed to `rig-vad`.
    pub secondary: Option<VadTier>,
    /// Optional real-time lag detection policy (`None` by default for deterministic
    /// offline and bursty-input behavior).
    pub lag: Option<LagPolicy>,
}

impl Default for BargeInConfig {
    fn default() -> Self {
        Self {
            start_threshold: 0.5,
            end_threshold: 0.35,
            min_speech: Duration::from_millis(32),
            min_silence: Duration::from_millis(256),
            secondary: None,
            lag: None,
        }
    }
}

impl BargeInConfig {
    /// Convert into a validated `16 kHz` [`SileroConfig`] for `rig-vad`.
    #[must_use]
    pub fn to_silero_config(&self) -> SileroConfig {
        SileroConfig {
            sample_rate: SampleRate::Rate16k,
            primary: VadTier {
                start_threshold: self.start_threshold,
                end_threshold: self.end_threshold,
                min_speech: self.min_speech,
                min_silence: self.min_silence,
            },
            secondary: self.secondary,
            lag: self.lag,
        }
    }
}

/// Pure safe Rust deterministic acoustic speech scorer implementing
/// [`rig_vad::ProbScorer`].
///
/// Scores `32 ms` normalized `f32` audio windows using mean-removed (AC) RMS
/// energy gated by a speech-band zero-crossing rate check. Pure silence, DC
/// offsets, and low-level noise floor score near `0.0`; voiced speech and
/// synthetic formant tones score near `1.0`.
///
/// Intended for offline deterministic testing and fallback operation when
/// Silero ONNX model weights are not installed on disk.
#[derive(Clone, Copy, Debug)]
pub struct AcousticVoiceScorer {
    /// AC RMS level mapped to 0.5 probability (normalized PCM amplitude in `[0, 1]`).
    pub rms_midpoint: f32,
    /// Minimum speech-band zero-crossing rate (rejects DC / sub-bass drift).
    pub min_zcr: f32,
    /// Maximum speech-band zero-crossing rate (rejects ultrasonic hiss).
    pub max_zcr: f32,
}

impl Default for AcousticVoiceScorer {
    fn default() -> Self {
        Self {
            rms_midpoint: 0.03,
            min_zcr: 0.004,
            max_zcr: 0.45,
        }
    }
}

impl ProbScorer for AcousticVoiceScorer {
    fn score(&mut self, window: &[f32], _rate: SampleRate) -> Result<f32, VadError> {
        if window.is_empty() {
            return Ok(0.0);
        }

        let inv_n = 1.0_f32 / (window.len() as f32);
        let mean: f32 = window.iter().copied().sum::<f32>() * inv_n;

        let mut energy_sum = 0.0_f32;
        let mut crossings = 0usize;
        let mut prev_pos: Option<bool> = None;

        for &raw in window {
            let centered = raw - mean;
            energy_sum = centered.mul_add(centered, energy_sum);
            let pos = centered >= 0.0;
            if let Some(was_pos) = prev_pos
                && was_pos != pos
            {
                crossings = crossings.saturating_add(1);
            }
            prev_pos = Some(pos);
        }

        let rms = (energy_sum * inv_n).sqrt();
        if !rms.is_finite() || rms <= 1e-6 {
            return Ok(0.0);
        }

        let zcr = (crossings as f32) * inv_n;
        if zcr < self.min_zcr || zcr > self.max_zcr {
            return Ok(0.0);
        }

        let midpoint = self.rms_midpoint.max(1e-5);
        let z = ((rms - midpoint) / (midpoint * 0.25)).clamp(-20.0, 20.0);
        let prob = 1.0_f32 / (1.0_f32 + (-z).exp());
        Ok(prob.clamp(0.0, 1.0))
    }

    fn reset(&mut self) {}
}

struct BoxedScorer(Box<dyn ProbScorer>);

impl ProbScorer for BoxedScorer {
    fn score(&mut self, window: &[f32], rate: SampleRate) -> Result<f32, VadError> {
        self.0.score(window, rate)
    }

    fn reset(&mut self) {
        self.0.reset();
    }
}

enum VadBackend {
    Silero(Silero),
    Scorer(VadDetector<BoxedScorer>),
}

impl VadBackend {
    fn push_all_with_clock(&mut self, pcm: &[i16], at: TrackAt, now: Duration) -> Vec<Activity> {
        match self {
            Self::Silero(silero) => silero.push_all_with_clock(pcm, at, now),
            Self::Scorer(detector) => detector.push_all_with_clock(pcm, at, now),
        }
    }

    fn close_all(&mut self) -> Vec<Activity> {
        match self {
            Self::Silero(silero) => silero.close_all(),
            Self::Scorer(detector) => detector.close_all(),
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Silero(silero) => silero.reset(),
            Self::Scorer(detector) => detector.reset(),
        }
    }

    const fn is_speaking(&self) -> bool {
        match self {
            Self::Silero(silero) => silero.is_speaking(),
            Self::Scorer(detector) => detector.is_speaking(),
        }
    }
}

/// Offline `rig-vad` barge-in detector with automatic `24 kHz` / `8 kHz` ->
/// `16 kHz` resampling and reusable scratch buffering.
pub struct BargeInDetector {
    input_rate: PcmRate,
    resampler: Pcm16Resampler,
    backend: VadBackend,
    scratch_16k: Vec<i16>,
    scratch_in: Vec<i16>,
    samples_16k_fed: u64,
    origin: Instant,
}

impl BargeInDetector {
    /// Load a real Silero v5 ONNX model from `path`, resampling `input_rate`
    /// automatically to `16 kHz` (`32 ms` frames).
    ///
    /// # Errors
    /// Returns [`BargeInError::Vad`] on invalid config, I/O, or ONNX load error.
    pub fn from_silero_file(
        path: impl AsRef<Path>,
        input_rate: PcmRate,
        config: BargeInConfig,
    ) -> Result<Self, BargeInError> {
        let silero = Silero::from_file(path, config.to_silero_config())?;
        Ok(Self::from_backend(input_rate, VadBackend::Silero(silero)))
    }

    /// Load a SHA-256 verified Silero v5 ONNX model from `path`.
    ///
    /// # Errors
    /// Returns [`BargeInError::Vad`] on invalid config, checksum mismatch, I/O,
    /// or ONNX load error.
    pub fn from_silero_file_verified(
        path: impl AsRef<Path>,
        expected_sha256: &str,
        input_rate: PcmRate,
        config: BargeInConfig,
    ) -> Result<Self, BargeInError> {
        let silero =
            Silero::from_file_verified(path, expected_sha256, config.to_silero_config())?;
        Ok(Self::from_backend(input_rate, VadBackend::Silero(silero)))
    }

    /// Load a real Silero v5 ONNX model from in-memory bytes.
    ///
    /// # Errors
    /// Returns [`BargeInError::Vad`] on invalid config or ONNX load error.
    pub fn from_silero_bytes(
        bytes: &[u8],
        input_rate: PcmRate,
        config: BargeInConfig,
    ) -> Result<Self, BargeInError> {
        let silero = Silero::from_bytes(bytes, config.to_silero_config())?;
        Ok(Self::from_backend(input_rate, VadBackend::Silero(silero)))
    }

    /// Construct a detector backed by `rig-vad`'s [`VadDetector`] driving a
    /// custom [`ProbScorer`].
    ///
    /// # Errors
    /// Returns [`BargeInError::Vad`] when `config` fails validation.
    pub fn with_scorer(
        scorer: impl ProbScorer + 'static,
        input_rate: PcmRate,
        config: BargeInConfig,
    ) -> Result<Self, BargeInError> {
        let boxed = BoxedScorer(Box::new(scorer));
        let detector = VadDetector::new(boxed, config.to_silero_config())?;
        Ok(Self::from_backend(input_rate, VadBackend::Scorer(detector)))
    }

    /// Construct a zero-weights offline detector backed by `rig-vad`'s
    /// [`VadDetector`] and [`AcousticVoiceScorer`].
    ///
    /// # Errors
    /// Returns [`BargeInError::Vad`] when `config` fails validation.
    pub fn offline_acoustic(
        input_rate: PcmRate,
        config: BargeInConfig,
    ) -> Result<Self, BargeInError> {
        Self::with_scorer(AcousticVoiceScorer::default(), input_rate, config)
    }

    fn from_backend(input_rate: PcmRate, backend: VadBackend) -> Self {
        Self {
            input_rate,
            resampler: Pcm16Resampler::new(input_rate, PcmRate::Hz16000),
            backend,
            scratch_16k: Vec::with_capacity(1_024),
            scratch_in: Vec::with_capacity(1_536),
            samples_16k_fed: 0,
            origin: Instant::now(),
        }
    }

    /// Configured input PCM sample rate.
    #[must_use]
    pub const fn input_rate(&self) -> PcmRate {
        self.input_rate
    }

    /// Internal VAD processing sample rate (`16 kHz`).
    #[must_use]
    pub const fn vad_rate(&self) -> PcmRate {
        PcmRate::Hz16000
    }

    /// Whether the detector currently considers speech active.
    #[must_use]
    pub const fn is_speaking(&self) -> bool {
        self.backend.is_speaking()
    }

    /// Current stream timeline position processed by the internal `16 kHz` VAD.
    #[must_use]
    pub fn stream_position(&self) -> Duration {
        AudioFormat::PCM_16K.duration(self.samples_16k_fed.saturating_mul(2))
    }

    /// Returns `true` when `event` should trigger an immediate local playback
    /// cut (barge-in).
    #[must_use]
    pub const fn should_trigger_local_cut(event: VoiceActivityEvent) -> bool {
        matches!(event.activity, VoiceActivity::SpeechStart)
    }

    /// Convert a [`VoiceActivityEvent`] into a `rig-core` [`Activity`] mark for
    /// forwarding into [`rig_core::live::LiveMedia::Activity`].
    #[must_use]
    pub const fn to_rig_activity(event: VoiceActivityEvent) -> Activity {
        match event.activity {
            VoiceActivity::SpeechStart => Activity::Started,
            VoiceActivity::SpeechEnd => Activity::EndedAt(TrackAt(event.at)),
        }
    }

    /// Push mono PCM16 samples at [`Self::input_rate`] using the detector's
    /// wall clock.
    pub fn push_pcm16(&mut self, pcm: &[i16]) -> Vec<VoiceActivityEvent> {
        let now = self.origin.elapsed();
        self.push_pcm16_with_clock(pcm, now)
    }

    /// Push mono PCM16 samples at [`Self::input_rate`] using an explicit
    /// monotonic clock `now` (deterministic for tests and virtual clocks).
    pub fn push_pcm16_with_clock(
        &mut self,
        pcm: &[i16],
        now: Duration,
    ) -> Vec<VoiceActivityEvent> {
        if pcm.is_empty() {
            return Vec::new();
        }

        let at = TrackAt(self.stream_position());
        let (fed_count, marks) = if self.input_rate == PcmRate::Hz16000 {
            let marks = self.backend.push_all_with_clock(pcm, at, now);
            (pcm.len(), marks)
        } else {
            self.scratch_16k.clear();
            let written = self.resampler.process(pcm, &mut self.scratch_16k);
            let marks = self
                .backend
                .push_all_with_clock(&self.scratch_16k, at, now);
            (written, marks)
        };

        self.samples_16k_fed = self.samples_16k_fed.saturating_add(fed_count as u64);
        let end_pos = self.stream_position();
        map_activities(marks, end_pos)
    }

    /// Push little-endian PCM16 bytes at [`Self::input_rate`] using the
    /// detector's wall clock.
    ///
    /// # Errors
    /// Returns [`BargeInError::OddByteLength`] when `bytes.len()` is odd.
    pub fn push_le_bytes(&mut self, bytes: &[u8]) -> Result<Vec<VoiceActivityEvent>, BargeInError> {
        let now = self.origin.elapsed();
        self.push_le_bytes_with_clock(bytes, now)
    }

    /// Push little-endian PCM16 bytes at [`Self::input_rate`] with explicit
    /// monotonic clock `now`.
    ///
    /// # Errors
    /// Returns [`BargeInError::OddByteLength`] when `bytes.len()` is odd.
    pub fn push_le_bytes_with_clock(
        &mut self,
        bytes: &[u8],
        now: Duration,
    ) -> Result<Vec<VoiceActivityEvent>, BargeInError> {
        if !bytes.len().is_multiple_of(2) {
            return Err(BargeInError::OddByteLength { len: bytes.len() });
        }
        self.scratch_in.clear();
        let (chunks, _) = bytes.as_chunks::<2>();
        self.scratch_in
            .extend(chunks.iter().map(|&pair| i16::from_le_bytes(pair)));
        let pcm = std::mem::take(&mut self.scratch_in);
        let events = self.push_pcm16_with_clock(&pcm, now);
        self.scratch_in = pcm;
        Ok(events)
    }

    /// Flush any open speech segment when the microphone closes.
    pub fn close(&mut self) -> Vec<VoiceActivityEvent> {
        let marks = self.backend.close_all();
        map_activities(marks, self.stream_position())
    }

    /// Reset resampler, timeline, and VAD state for a fresh turn or session.
    pub fn reset(&mut self) {
        self.resampler.reset();
        self.backend.reset();
        self.samples_16k_fed = 0;
        self.origin = Instant::now();
    }
}

fn map_activities(marks: Vec<Activity>, fallback_at: Duration) -> Vec<VoiceActivityEvent> {
    marks
        .into_iter()
        .filter_map(|mark| match mark {
            Activity::Started => Some(VoiceActivityEvent {
                activity: VoiceActivity::SpeechStart,
                at: fallback_at,
            }),
            Activity::Ended => Some(VoiceActivityEvent {
                activity: VoiceActivity::SpeechEnd,
                at: fallback_at,
            }),
            Activity::EndedAt(track) => Some(VoiceActivityEvent {
                activity: VoiceActivity::SpeechEnd,
                at: track.0,
            }),
            Activity::Stopped | Activity::Lagging { .. } => None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;

    fn silence(rate: PcmRate, duration_ms: u32) -> Vec<i16> {
        vec![0_i16; rate.samples_for_ms(duration_ms)]
    }

    fn synthetic_speech(rate: PcmRate, duration_ms: u32) -> Vec<i16> {
        let n = rate.samples_for_ms(duration_ms);
        let sr = f64::from(rate.hz());
        (0..n)
            .map(|i| {
                let t = (i as f64) / sr;
                let wave = 0.55 * (2.0 * PI * 220.0 * t).sin()
                    + 0.35 * (2.0 * PI * 660.0 * t).sin()
                    + 0.20 * (2.0 * PI * 1_450.0 * t).sin();
                (wave * 14_000.0).round() as i16
            })
            .collect()
    }

    #[test]
    fn barge_in_onset_under_64ms_on_24k_stream() {
        let rate = PcmRate::Hz24000;
        let mut detector =
            BargeInDetector::offline_acoustic(rate, BargeInConfig::default()).unwrap();

        let onset_ms = 256_u32;
        let speech_ms = 320_u32;
        let mut stream = Vec::new();
        stream.extend(silence(rate, onset_ms));
        stream.extend(synthetic_speech(rate, speech_ms));
        stream.extend(silence(rate, 480));

        let chunk_ms = 16_u32;
        let chunk_len = rate.samples_for_ms(chunk_ms);
        let mut observed = Vec::new();

        for (idx, chunk) in stream.chunks(chunk_len).enumerate() {
            let chunk_end = Duration::from_millis(((idx as u64) + 1) * u64::from(chunk_ms));
            for ev in detector.push_pcm16_with_clock(chunk, chunk_end) {
                observed.push((chunk_end, ev));
            }
        }

        let start = observed
            .iter()
            .find(|(_, ev)| ev.activity == VoiceActivity::SpeechStart)
            .expect("expected SpeechStart");
        let end = observed
            .iter()
            .find(|(_, ev)| ev.activity == VoiceActivity::SpeechEnd)
            .expect("expected SpeechEnd");

        assert!(BargeInDetector::should_trigger_local_cut(start.1));
        let onset = Duration::from_millis(u64::from(onset_ms));
        assert!(start.0 >= onset);
        assert!(start.0.saturating_sub(onset) < Duration::from_millis(64));
        assert!(end.1.at >= Duration::from_millis(u64::from(onset_ms + speech_ms) - 32));
        assert!(!detector.is_speaking());
    }
}
