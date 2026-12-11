//! ONNX Runtime Silero v5 voice activity detector implementing
//! [`rig_core::live::SpeechDetector`].

use std::path::Path;
use std::time::Duration;

use ort::session::Session;
use ort::value::Tensor;
use rig_core::live::{ActivityBatch, SpeechDetector, TrackAt};
use sha2::{Digest, Sha256};

use crate::config::{SampleRate, SileroConfig};
use crate::error::VadError;
use crate::state::{ProbScorer, VadDetector};

/// Official published download URL for Silero VAD v5.1.2 (`silero_vad.onnx`).
pub const SILERO_V5_URL: &str =
    "https://github.com/snakers4/silero-vad/raw/v5.1.2/src/silero_vad/data/silero_vad.onnx";

/// Pinned SHA-256 hex digest of the published Silero VAD v5.1.2 ONNX weights.
pub const SILERO_V5_SHA256: &str =
    "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f";

/// Recurrent state tensor element count for Silero VAD v5 (`[2, 1, 128]`).
const STATE_LEN: usize = 2 * 128;

/// Compute the lowercase hexadecimal SHA-256 digest of `bytes`.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

/// Verify that `bytes` matches `expected_hex` (case-insensitive SHA-256).
///
/// # Errors
/// Returns [`VadError::ChecksumMismatch`] when the computed digest differs.
pub fn verify_model_sha256(bytes: &[u8], expected_hex: &str) -> Result<(), VadError> {
    let actual = sha256_hex(bytes);
    if !actual.eq_ignore_ascii_case(expected_hex) {
        return Err(VadError::ChecksumMismatch {
            expected: expected_hex.to_ascii_lowercase(),
            actual,
        });
    }
    Ok(())
}

struct OnnxScorer {
    session: Session,
    context: Vec<f32>,
    state: Vec<f32>,
    input_buf: Vec<f32>,
}

impl OnnxScorer {
    fn from_session(session: Session, rate: SampleRate) -> Self {
        let context_len = rate.context_samples();
        let window_len = rate.window_samples();
        Self {
            session,
            context: vec![0.0; context_len],
            state: vec![0.0; STATE_LEN],
            input_buf: vec![0.0; context_len.saturating_add(window_len)],
        }
    }

    fn build_session(bytes: &[u8], intra_threads: usize) -> Result<Session, VadError> {
        let builder = Session::builder()
            .map_err(|err| VadError::ModelLoad(err.to_string()))?
            .with_intra_threads(intra_threads)
            .map_err(|err| VadError::ModelLoad(err.to_string()))?
            .with_inter_threads(1)
            .map_err(|err| VadError::ModelLoad(err.to_string()))?
            .with_parallel_execution(false)
            .map_err(|err| VadError::ModelLoad(err.to_string()))?;
        builder
            .commit_from_memory(bytes)
            .map_err(|err| VadError::ModelLoad(err.to_string()))
    }
}

impl ProbScorer for OnnxScorer {
    fn score(&mut self, window: &[f32], rate: SampleRate) -> Result<f32, VadError> {
        let context_len = rate.context_samples();
        let expected_window = rate.window_samples();
        if window.len() != expected_window {
            return Err(VadError::Inference(format!(
                "expected {expected_window} samples, got {}",
                window.len()
            )));
        }

        let total_len = context_len.saturating_add(expected_window);
        if self.input_buf.len() != total_len {
            self.input_buf.resize(total_len, 0.0);
        }
        if let Some(ctx_dst) = self.input_buf.get_mut(..context_len) {
            ctx_dst.copy_from_slice(&self.context);
        }
        if let Some(win_dst) = self.input_buf.get_mut(context_len..total_len) {
            win_dst.copy_from_slice(window);
        }

        let input_tensor = Tensor::from_array(([1usize, total_len], self.input_buf.as_slice()))
            .map_err(|err| VadError::Inference(err.to_string()))?;
        let state_tensor = Tensor::from_array(([2usize, 1, 128], self.state.as_slice()))
            .map_err(|err| VadError::Inference(err.to_string()))?;
        let sr = [i64::from(rate.hz())];
        let sr_tensor = Tensor::from_array(([1usize], sr.as_slice()))
            .map_err(|err| VadError::Inference(err.to_string()))?;

        let outputs = self
            .session
            .run(
                ort::inputs![
                    "input" => input_tensor,
                    "state" => state_tensor,
                    "sr" => sr_tensor,
                ]
                .map_err(|err| VadError::Inference(err.to_string()))?,
            )
            .map_err(|err| VadError::Inference(err.to_string()))?;

        let Some(output_val) = outputs.get("output") else {
            return Err(VadError::Inference("missing `output` tensor".into()));
        };
        let (_, prob_slice) = output_val
            .try_extract_raw_tensor::<f32>()
            .map_err(|err| VadError::Inference(err.to_string()))?;
        let Some(&prob) = prob_slice.first() else {
            return Err(VadError::Inference("empty `output` tensor".into()));
        };

        let Some(next_state_val) = outputs.get("stateN") else {
            return Err(VadError::Inference("missing `stateN` tensor".into()));
        };
        let (_, next_state_slice) = next_state_val
            .try_extract_raw_tensor::<f32>()
            .map_err(|err| VadError::Inference(err.to_string()))?;
        if next_state_slice.len() != STATE_LEN {
            return Err(VadError::Inference(format!(
                "unexpected `stateN` length {}, expected {STATE_LEN}",
                next_state_slice.len()
            )));
        }
        self.state.copy_from_slice(next_state_slice);

        // Retain trailing `context_len` samples of this window for the next frame.
        if let Some(tail) = window.get(expected_window.saturating_sub(context_len)..) {
            self.context.copy_from_slice(tail);
        }

        Ok(prob)
    }

    fn reset(&mut self) {
        self.context.fill(0.0);
        self.state.fill(0.0);
    }
}

/// Local Silero v5 ONNX voice activity detector implementing
/// [`SpeechDetector`].
///
/// Spawns no background threads and reads no hardcoded model path.
pub struct Silero {
    inner: VadDetector<OnnxScorer>,
}

impl Silero {
    /// Load a Silero v5 ONNX model from `path` with `config`.
    ///
    /// # Errors
    /// Returns [`VadError::InvalidConfig`], [`VadError::Io`], or
    /// [`VadError::ModelLoad`].
    pub fn from_file(path: impl AsRef<Path>, config: SileroConfig) -> Result<Self, VadError> {
        config.validate()?;
        let bytes = std::fs::read(path)?;
        Self::from_bytes(&bytes, config)
    }

    /// Load a Silero v5 ONNX model from `path`, verifying its SHA-256 digest
    /// against `expected_sha256` before initializing ONNX Runtime.
    ///
    /// # Errors
    /// Returns [`VadError::InvalidConfig`], [`VadError::Io`],
    /// [`VadError::ChecksumMismatch`], or [`VadError::ModelLoad`].
    pub fn from_file_verified(
        path: impl AsRef<Path>,
        expected_sha256: &str,
        config: SileroConfig,
    ) -> Result<Self, VadError> {
        config.validate()?;
        let bytes = std::fs::read(path)?;
        verify_model_sha256(&bytes, expected_sha256)?;
        Self::from_bytes(&bytes, config)
    }

    /// Load a Silero v5 ONNX model from in-memory bytes with `config`.
    ///
    /// # Errors
    /// Returns [`VadError::InvalidConfig`] or [`VadError::ModelLoad`].
    pub fn from_bytes(bytes: &[u8], config: SileroConfig) -> Result<Self, VadError> {
        config.validate()?;
        let session = OnnxScorer::build_session(bytes, config.intra_threads)?;
        let scorer = OnnxScorer::from_session(session, config.sample_rate);
        let inner = VadDetector::new(scorer, config)?;
        Ok(Self { inner })
    }

    /// Active detector configuration.
    #[must_use]
    pub const fn config(&self) -> &SileroConfig {
        self.inner.config()
    }

    /// Whether the detector is currently inside a spoken segment.
    #[must_use]
    pub const fn is_speaking(&self) -> bool {
        self.inner.is_speaking()
    }

    /// Whether the detector is currently lagging behind real time.
    #[must_use]
    pub const fn is_lagging(&self) -> bool {
        self.inner.is_lagging()
    }

    /// Whether the detector has stopped.
    #[must_use]
    pub const fn is_stopped(&self) -> bool {
        self.inner.is_stopped()
    }

    /// Push one mono 16-bit PCM frame with an explicit monotonic clock reading
    /// `now` (for deterministic lag testing).
    pub fn push_with_clock(&mut self, pcm: &[i16], at: TrackAt, now: Duration) -> ActivityBatch {
        self.inner.push_with_clock(pcm, at, now)
    }

    /// Close the input stream cleanly, flushing any active speech end and
    /// emitting [`rig_core::live::Activity::Stopped`].
    pub fn close(&mut self) -> ActivityBatch {
        self.inner.close()
    }

    /// Reset internal audio buffers, tier state, and Silero LSTM state.
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

impl SpeechDetector for Silero {
    fn push(&mut self, pcm: &[i16], at: TrackAt) -> ActivityBatch {
        self.inner.push(pcm, at)
    }
}

#[cfg(test)]
mod tests;
