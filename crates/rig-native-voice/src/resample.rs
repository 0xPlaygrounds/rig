//! Pure safe Rust PCM16 resamplers for Native Rig voice plumbing.
//!
//! Provides two streaming resamplers:
//! 1. [`Pcm16Resampler`]: exact polyphase windowed-sinc FIR resampler between
//!    `8_000 Hz`, `16_000 Hz`, and `24_000 Hz` (reused from validated
//!    `constellation-voice` DSP). Every pairwise ratio reduces to `L / M` with
//!    `L, M <= 3`, requiring zero heap allocations on the hot path and > 60 dB
//!    anti-aliasing rejection.
//! 2. [`ArbitraryRateResampler`]: streaming fractional-phase linear resampler
//!    with optional simple pre-filtering for arbitrary OS hardware device rates
//!    (e.g. `44_100 Hz`, `48_000 Hz`, `96_000 Hz` from `cpal`) <-> canonical
//!    voice rates (`24_000 Hz` / `16_000 Hz`).

use std::f64::consts::PI;

use rig_core::live::AudioFormat;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Taps per polyphase branch. Must be even so the prototype filter is symmetric.
/// 32 taps per phase gives > 60 dB anti-aliasing stopband rejection with only
/// ~0.67 ms group delay at 24 kHz and 512 bytes of stack state.
const TAPS_PER_PHASE: usize = 32;

/// Maximum interpolation factor `L` across all supported rate pairs (`8k -> 24k`).
const MAX_UP: usize = 3;

/// Supported canonical mono 16-bit PCM sample rates for voice wire & VAD plumbing.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub enum PcmRate {
    /// 8 kHz mono 16-bit PCM (telephony / narrowband VAD).
    Hz8000,
    /// 16 kHz mono 16-bit PCM (Silero `rig-vad` & Gemini Live input).
    Hz16000,
    /// 24 kHz mono 16-bit PCM (OpenAI Realtime, GPT Live, Grok Voice, Gemini output).
    Hz24000,
}

impl PcmRate {
    /// Sample rate in Hz.
    #[must_use]
    pub const fn hz(self) -> u32 {
        match self {
            Self::Hz8000 => 8_000,
            Self::Hz16000 => 16_000,
            Self::Hz24000 => 24_000,
        }
    }

    /// Construct from an exact Hz value (`8_000`, `16_000`, or `24_000`).
    #[must_use]
    pub const fn from_hz(hz: u32) -> Option<Self> {
        match hz {
            8_000 => Some(Self::Hz8000),
            16_000 => Some(Self::Hz16000),
            24_000 => Some(Self::Hz24000),
            _ => None,
        }
    }

    /// Corresponding [`AudioFormat`].
    #[must_use]
    pub const fn audio_format(self) -> AudioFormat {
        match self {
            Self::Hz8000 => AudioFormat::PCM_8K,
            Self::Hz16000 => AudioFormat::PCM_16K,
            Self::Hz24000 => AudioFormat::PCM_24K,
        }
    }

    /// Construct from a `rig_core::live::AudioFormat` when it is PCM16 at
    /// `8_000`, `16_000`, or `24_000` Hz.
    #[must_use]
    pub const fn from_audio_format(format: AudioFormat) -> Option<Self> {
        match format {
            AudioFormat::Pcm16 { rate } => Self::from_hz(rate.get()),
            AudioFormat::G711Mu | AudioFormat::G711A => None,
        }
    }

    /// Exact number of mono samples in `ms` milliseconds.
    #[must_use]
    pub const fn samples_for_ms(self, ms: u32) -> usize {
        (self.hz() as usize / 1_000).saturating_mul(ms as usize)
    }

    /// Exact rational `(up, down)` ratio `(L, M)` converting `self -> to`.
    #[must_use]
    pub const fn ratio_to(self, to: Self) -> (usize, usize) {
        match (self, to) {
            (Self::Hz8000, Self::Hz8000)
            | (Self::Hz16000, Self::Hz16000)
            | (Self::Hz24000, Self::Hz24000) => (1, 1),
            (Self::Hz8000, Self::Hz16000) => (2, 1),
            (Self::Hz16000, Self::Hz8000) => (1, 2),
            (Self::Hz8000, Self::Hz24000) => (3, 1),
            (Self::Hz24000, Self::Hz8000) => (1, 3),
            (Self::Hz16000, Self::Hz24000) => (3, 2),
            (Self::Hz24000, Self::Hz16000) => (2, 3),
        }
    }
}

/// Errors returned by resampler operations.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Error)]
pub enum ResampleError {
    /// Caller-supplied output slice was smaller than the exact sample count
    /// needed for this input chunk.
    #[error("output buffer too small: need {needed} samples, have {available}")]
    OutputBufferTooSmall {
        /// Minimum number of samples required.
        needed: usize,
        /// Slice length provided by caller.
        available: usize,
    },
    /// Little-endian PCM16 byte slice had an odd number of bytes.
    #[error("PCM16 byte slice length must be even, got {len} bytes")]
    OddByteLength {
        /// Offending byte length.
        len: usize,
    },
    /// Sample rate was zero.
    #[error("sample rate must be non-zero (from={from_hz}, to={to_hz})")]
    InvalidRate {
        /// Requested source rate in Hz.
        from_hz: u32,
        /// Requested destination rate in Hz.
        to_hz: u32,
    },
}

/// Pure safe Rust streaming polyphase windowed-sinc PCM16 resampler.
///
/// Holds all filter coefficients and delay-line state inline on the stack
/// (zero heap allocations).
#[derive(Clone, Debug)]
pub struct Pcm16Resampler {
    from: PcmRate,
    to: PcmRate,
    up: usize,
    down: usize,
    /// Polyphase filter branches `coeffs[phase][tap]` for `phase in 0..up`.
    coeffs: [[f32; TAPS_PER_PHASE]; MAX_UP],
    /// Circular delay line of recent input samples (`f32` in PCM16 scale).
    history: [f32; TAPS_PER_PHASE],
    /// Index of the most recently written sample in `history`.
    head: usize,
    /// Current upsampled polyphase offset (always maintained in `0..down`).
    phase: usize,
}

impl Pcm16Resampler {
    /// Build a new streaming resampler converting `from` Hz to `to` Hz.
    #[must_use]
    pub fn new(from: PcmRate, to: PcmRate) -> Self {
        let (up, down) = from.ratio_to(to);
        let coeffs = build_polyphase_table(up, down);
        Self {
            from,
            to,
            up,
            down,
            coeffs,
            history: [0.0; TAPS_PER_PHASE],
            head: 0,
            phase: 0,
        }
    }

    /// Configured source sample rate.
    #[must_use]
    pub const fn from_rate(&self) -> PcmRate {
        self.from
    }

    /// Configured target sample rate.
    #[must_use]
    pub const fn to_rate(&self) -> PcmRate {
        self.to
    }

    /// Clear delay-line history and polyphase phase back to initial state.
    pub fn reset(&mut self) {
        self.history.fill(0.0);
        self.head = 0;
        self.phase = 0;
    }

    /// Exact number of output samples produced for `input_samples` starting
    /// from a freshly constructed/reset resampler.
    #[must_use]
    pub const fn exact_output_len(from: PcmRate, to: PcmRate, input_samples: usize) -> usize {
        if input_samples == 0 {
            return 0;
        }
        let (up, down) = from.ratio_to(to);
        if up == down {
            return input_samples;
        }
        let total_ticks = input_samples.saturating_mul(up);
        (total_ticks.saturating_sub(1)) / down + 1
    }

    /// Exact number of output samples this resampler will produce on the next
    /// call with `input_samples`, accounting for its current streaming phase.
    #[must_use]
    pub const fn expected_output_samples(&self, input_samples: usize) -> usize {
        if input_samples == 0 {
            return 0;
        }
        if self.up == self.down {
            return input_samples;
        }
        let total_ticks = input_samples.saturating_mul(self.up);
        if self.phase >= total_ticks {
            0
        } else {
            (total_ticks - 1 - self.phase) / self.down + 1
        }
    }

    /// Zero-allocation hot-path resampling into a caller-provided slice.
    ///
    /// Returns the exact number of output samples written into `output`.
    ///
    /// # Errors
    /// Returns [`ResampleError::OutputBufferTooSmall`] when `output.len()` is
    /// smaller than [`Self::expected_output_samples`].
    pub fn process_into_slice(
        &mut self,
        input: &[i16],
        output: &mut [i16],
    ) -> Result<usize, ResampleError> {
        let needed = self.expected_output_samples(input.len());
        if output.len() < needed {
            return Err(ResampleError::OutputBufferTooSmall {
                needed,
                available: output.len(),
            });
        }
        if self.from == self.to {
            if let Some(dst) = output.get_mut(..needed) {
                dst.copy_from_slice(input);
            }
            return Ok(needed);
        }

        let mut written = 0usize;
        for &sample in input {
            self.push_sample(sample, |out_sample| {
                if let Some(slot) = output.get_mut(written) {
                    *slot = out_sample;
                    written = written.saturating_add(1);
                }
            });
        }
        Ok(written)
    }

    /// Append resampled samples for `input` into `output`, returning how many
    /// samples were appended. Performs zero allocations if `output` already has
    /// sufficient spare capacity.
    pub fn process(&mut self, input: &[i16], output: &mut Vec<i16>) -> usize {
        let needed = self.expected_output_samples(input.len());
        output.reserve(needed);
        if self.from == self.to {
            output.extend_from_slice(input);
            return needed;
        }

        let start = output.len();
        for &sample in input {
            self.push_sample(sample, |out_sample| output.push(out_sample));
        }
        output.len().saturating_sub(start)
    }

    /// Convenience helper allocating and returning a new `Vec<i16>`.
    #[must_use]
    pub fn process_vec(&mut self, input: &[i16]) -> Vec<i16> {
        let mut out = Vec::with_capacity(self.expected_output_samples(input.len()));
        let _ = self.process(input, &mut out);
        out
    }

    /// Resample little-endian PCM16 bytes directly into `output` without
    /// allocating an intermediate `Vec<i16>`.
    ///
    /// Returns the number of output bytes appended.
    ///
    /// # Errors
    /// Returns [`ResampleError::OddByteLength`] when `input.len()` is odd.
    pub fn process_le_bytes(
        &mut self,
        input: &[u8],
        output: &mut Vec<u8>,
    ) -> Result<usize, ResampleError> {
        if !input.len().is_multiple_of(2) {
            return Err(ResampleError::OddByteLength { len: input.len() });
        }
        let in_samples = input.len() / 2;
        let out_samples = self.expected_output_samples(in_samples);
        let out_bytes = out_samples.saturating_mul(2);
        output.reserve(out_bytes);

        if self.from == self.to {
            output.extend_from_slice(input);
            return Ok(out_bytes);
        }

        let start = output.len();
        let (chunks, _) = input.as_chunks::<2>();
        for &pair in chunks {
            let sample = i16::from_le_bytes(pair);
            self.push_sample(sample, |out_sample| {
                output.extend_from_slice(&out_sample.to_le_bytes());
            });
        }
        Ok(output.len().saturating_sub(start))
    }

    #[inline]
    fn push_sample(&mut self, sample: i16, mut emit: impl FnMut(i16)) {
        self.head = if self.head == 0 {
            TAPS_PER_PHASE - 1
        } else {
            self.head - 1
        };
        if let Some(slot) = self.history.get_mut(self.head) {
            *slot = f32::from(sample);
        }

        while self.phase < self.up {
            let y = self.convolve(self.phase);
            emit(clamp_f32_to_i16(y));
            self.phase = self.phase.saturating_add(self.down);
        }
        self.phase = self.phase.saturating_sub(self.up);
    }

    #[inline]
    fn convolve(&self, branch: usize) -> f32 {
        let Some(taps) = self.coeffs.get(branch) else {
            return 0.0;
        };
        let (tail, wrap) = self.history.split_at(self.head);
        let split = wrap.len();
        let (taps_first, taps_second) = taps.split_at(split);

        let mut acc = 0.0_f32;
        for (&h, &x) in taps_first.iter().zip(wrap.iter()) {
            acc = h.mul_add(x, acc);
        }
        for (&h, &x) in taps_second.iter().zip(tail.iter()) {
            acc = h.mul_add(x, acc);
        }
        acc
    }
}

/// Streaming arbitrary-rate PCM16 resampler for native OS hardware rates
/// (`44_100 Hz`, `48_000 Hz`, `96_000 Hz`, etc.) converting to/from canonical
/// voice rates (`24_000 Hz`, `16_000 Hz`, `8_000 Hz`).
///
/// Uses a continuous phase accumulator and 4-point Hermite cubic interpolation
/// (with a simple one-pole anti-aliasing pre-filter when downsampling by more
/// than 1.2x), keeping state strictly fixed-size with zero heap allocations on
/// the audio path.
#[derive(Clone, Debug)]
pub struct ArbitraryRateResampler {
    from_hz: u32,
    to_hz: u32,
    step: f64,
    phase: f64,
    /// Last 4 input samples `[s_{n-3}, s_{n-2}, s_{n-1}, s_n]` for cubic interpolation.
    window: [f32; 4],
    /// Single-pole lowpass state for downsampling anti-aliasing.
    lp_alpha: f32,
    lp_state: f32,
    primed: bool,
}

impl ArbitraryRateResampler {
    /// Construct a streaming resampler converting `from_hz` -> `to_hz`.
    ///
    /// # Errors
    /// Returns [`ResampleError::InvalidRate`] if either rate is 0.
    pub fn new(from_hz: u32, to_hz: u32) -> Result<Self, ResampleError> {
        if from_hz == 0 || to_hz == 0 {
            return Err(ResampleError::InvalidRate { from_hz, to_hz });
        }
        let step = f64::from(from_hz) / f64::from(to_hz);
        // Gentle one-pole pre-filter only when downsampling meaningfully.
        let lp_alpha = if to_hz < from_hz {
            let ratio = f64::from(to_hz) / f64::from(from_hz);
            let fc = 0.42 * ratio;
            let rc = 1.0 / (2.0 * PI * fc);
            (1.0 / (1.0 + rc)).clamp(0.05, 1.0) as f32
        } else {
            1.0
        };
        Ok(Self {
            from_hz,
            to_hz,
            step,
            phase: 0.0,
            window: [0.0; 4],
            lp_alpha,
            lp_state: 0.0,
            primed: false,
        })
    }

    /// Source sample rate in Hz.
    #[must_use]
    pub const fn from_hz(&self) -> u32 {
        self.from_hz
    }

    /// Target sample rate in Hz.
    #[must_use]
    pub const fn to_hz(&self) -> u32 {
        self.to_hz
    }

    /// Reset internal filter and phase state.
    pub fn reset(&mut self) {
        self.phase = 0.0;
        self.window = [0.0; 4];
        self.lp_state = 0.0;
        self.primed = false;
    }

    /// Append resampled mono PCM16 samples for `input` into `output`, returning
    /// the number of samples appended.
    pub fn process(&mut self, input: &[i16], output: &mut Vec<i16>) -> usize {
        if input.is_empty() {
            return 0;
        }
        if self.from_hz == self.to_hz {
            output.extend_from_slice(input);
            return input.len();
        }
        let estimated = ((input.len() as f64) / self.step).ceil() as usize + 2;
        output.reserve(estimated);
        let start = output.len();

        for &raw in input {
            let filtered = if self.lp_alpha >= 0.999 {
                f32::from(raw)
            } else {
                let x = f32::from(raw);
                if !self.primed {
                    self.lp_state = x;
                } else {
                    self.lp_state = self.lp_alpha.mul_add(x - self.lp_state, self.lp_state);
                }
                self.lp_state
            };

            if !self.primed {
                self.window = [filtered; 4];
                self.primed = true;
            } else {
                self.window[0] = self.window[1];
                self.window[1] = self.window[2];
                self.window[2] = self.window[3];
                self.window[3] = filtered;
            }

            while self.phase < 1.0 {
                let y = hermite_interp(
                    self.window[0],
                    self.window[1],
                    self.window[2],
                    self.window[3],
                    self.phase as f32,
                );
                output.push(clamp_f32_to_i16(y));
                self.phase += self.step;
            }
            self.phase -= 1.0;
        }

        output.len().saturating_sub(start)
    }

    /// Convenience helper allocating and returning a new `Vec<i16>`.
    #[must_use]
    pub fn process_vec(&mut self, input: &[i16]) -> Vec<i16> {
        let mut out = Vec::new();
        let _ = self.process(input, &mut out);
        out
    }
}

#[inline]
fn hermite_interp(y0: f32, y1: f32, y2: f32, y3: f32, t: f32) -> f32 {
    let c0 = y1;
    let c1 = 0.5 * (y2 - y0);
    let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
    let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
    ((c3 * t + c2) * t + c1) * t + c0
}

#[inline]
fn clamp_f32_to_i16(sample: f32) -> i16 {
    if !sample.is_finite() {
        return 0;
    }
    let clamped = sample.clamp(f32::from(i16::MIN), f32::from(i16::MAX));
    clamped.round() as i16
}

fn build_polyphase_table(up: usize, down: usize) -> [[f32; TAPS_PER_PHASE]; MAX_UP] {
    let mut table = [[0.0_f32; TAPS_PER_PHASE]; MAX_UP];
    if up == 0 || up > MAX_UP || down == 0 {
        return table;
    }

    let total_taps = TAPS_PER_PHASE.saturating_mul(up);
    let center = (total_taps.saturating_sub(1)) as f64 / 2.0;

    let ratio = (up as f64) / (down as f64);
    let cutoff = 0.42 * ratio.min(1.0);

    for (phase, branch) in table.iter_mut().take(up).enumerate() {
        let mut raw = [0.0_f64; TAPS_PER_PHASE];
        let mut sum = 0.0_f64;

        for (k, slot) in raw.iter_mut().enumerate() {
            let idx = k.saturating_mul(up).saturating_add(phase);
            let x = (idx as f64) - center;
            let sinc_arg = 2.0 * cutoff * (x / (up as f64));
            let sinc = if sinc_arg.abs() < 1e-12 {
                1.0
            } else {
                let pix = PI * sinc_arg;
                pix.sin() / pix
            };
            let w = blackman_harris(idx, total_taps);
            let val = sinc * w;
            *slot = val;
            sum += val;
        }

        let norm = if sum.abs() > 1e-12 { 1.0 / sum } else { 1.0 };
        for (dst, &val) in branch.iter_mut().zip(raw.iter()) {
            *dst = (val * norm) as f32;
        }
    }

    table
}

fn blackman_harris(idx: usize, len: usize) -> f64 {
    if len <= 1 {
        return 1.0;
    }
    let a0 = 0.358_75;
    let a1 = 0.488_29;
    let a2 = 0.141_28;
    let a3 = 0.011_68;
    let phase = (2.0 * PI * (idx as f64)) / ((len - 1) as f64);
    a0 - a1 * phase.cos() + a2 * (2.0 * phase).cos() - a3 * (3.0 * phase).cos()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_wave(rate: PcmRate, freq_hz: f64, amplitude: f64, duration_ms: u32) -> Vec<i16> {
        let n = rate.samples_for_ms(duration_ms);
        let sr = f64::from(rate.hz());
        (0..n)
            .map(|i| {
                let sample = amplitude * (2.0 * PI * freq_hz * (i as f64) / sr).sin();
                sample.round() as i16
            })
            .collect()
    }

    fn rms(samples: &[i16]) -> f64 {
        if samples.is_empty() {
            return 0.0;
        }
        let sum_sq: f64 = samples
            .iter()
            .map(|&s| {
                let v = f64::from(s);
                v * v
            })
            .sum();
        (sum_sq / (samples.len() as f64)).sqrt()
    }

    fn dft_magnitude(samples: &[i16], rate: PcmRate, freq_hz: f64) -> f64 {
        if samples.is_empty() {
            return 0.0;
        }
        let sr = f64::from(rate.hz());
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        for (n, &s) in samples.iter().enumerate() {
            let angle = 2.0 * PI * freq_hz * (n as f64) / sr;
            let v = f64::from(s);
            re += v * angle.cos();
            im -= v * angle.sin();
        }
        2.0 * (re * re + im * im).sqrt() / (samples.len() as f64)
    }

    #[test]
    fn exact_ratios_and_chunk_invariance() {
        let rates = [PcmRate::Hz8000, PcmRate::Hz16000, PcmRate::Hz24000];
        for &from in &rates {
            for &to in &rates {
                let input = sine_wave(from, 440.0, 12_000.0, 120);
                let mut whole = Pcm16Resampler::new(from, to);
                let whole_out = whole.process_vec(&input);
                assert_eq!(
                    whole_out.len(),
                    Pcm16Resampler::exact_output_len(from, to, input.len()),
                    "unexpected output length for {from:?} -> {to:?}"
                );

                // Chunked streaming must produce bit-identical output.
                let mut streamed = Pcm16Resampler::new(from, to);
                let mut streamed_out = Vec::new();
                for chunk in input.chunks(37) {
                    let expected = streamed.expected_output_samples(chunk.len());
                    let written = streamed.process(chunk, &mut streamed_out);
                    assert_eq!(written, expected);
                }
                assert_eq!(streamed_out, whole_out);
            }
        }
    }

    #[test]
    fn spectral_fidelity_and_anti_aliasing() {
        let high_tone = sine_wave(PcmRate::Hz24000, 10_000.0, 20_000.0, 200);
        let mut down = Pcm16Resampler::new(PcmRate::Hz24000, PcmRate::Hz16000);
        let out = down.process_vec(&high_tone);
        let in_rms = rms(&high_tone[64..high_tone.len() - 64]);
        let out_rms = rms(&out[64..out.len() - 64]);
        assert!(out_rms < in_rms * 0.01);

        let speech_tone = sine_wave(PcmRate::Hz24000, 750.0, 16_000.0, 200);
        down.reset();
        let out_speech = down.process_vec(&speech_tone);
        let steady = &out_speech[64..out_speech.len() - 64];
        let mag = dft_magnitude(steady, PcmRate::Hz16000, 750.0);
        assert!(mag > 14_000.0);
    }

    #[test]
    fn arbitrary_rate_resampler_handles_hardware_rates() {
        assert_eq!(
            ArbitraryRateResampler::new(0, 24_000).unwrap_err(),
            ResampleError::InvalidRate {
                from_hz: 0,
                to_hz: 24_000
            }
        );

        for (from_hz, to_hz) in [
            (48_000_u32, 24_000_u32),
            (44_100, 24_000),
            (24_000, 48_000),
            (24_000, 44_100),
            (48_000, 48_000),
        ] {
            let in_len = (from_hz as usize) / 5; // 200 ms
            let input: Vec<i16> = (0..in_len)
                .map(|i| {
                    let t = (i as f64) / f64::from(from_hz);
                    (14_000.0 * (2.0 * PI * 600.0 * t).sin()).round() as i16
                })
                .collect();

            let mut r = ArbitraryRateResampler::new(from_hz, to_hz).unwrap();
            let out = r.process_vec(&input);
            let expected = (to_hz as usize) / 5;
            assert!(
                out.len().abs_diff(expected) <= 4,
                "len mismatch for {from_hz}->{to_hz}: got {}, expected ~{expected}",
                out.len()
            );

            // Chunked streaming produces identical output to whole-buffer call.
            let mut r_chunked = ArbitraryRateResampler::new(from_hz, to_hz).unwrap();
            let mut out_chunked = Vec::new();
            for chunk in input.chunks(113) {
                r_chunked.process(chunk, &mut out_chunked);
            }
            assert_eq!(out_chunked, out);
        }
    }
}
