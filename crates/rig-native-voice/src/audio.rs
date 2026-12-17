//! Native microphone & speaker audio I/O (`cpal 0.17`) and deterministic
//! virtual audio backend for headless testing.
//!
//! Design guarantees:
//! - Hard mic-off ([`MicMode::Off`]) physically drops the OS capture stream so
//!   no hardware microphone stays open and no wake-word detector can listen.
//! - Local playback hush ([`AudioOutputStream::hush`]) clears queued audio
//!   immediately without waiting on the network and returns the exact
//!   [`Duration`] of reply audio actually played by the speaker before cut.
//! - Real-time `cpal` callbacks never panic, never block on contended locks
//!   (using `try_lock`), and cap queue memory strictly.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::resample::{ArbitraryRateResampler, PcmRate};

/// Canonical internal PCM16 mono sample rate (`24_000 Hz`).
pub const CANONICAL_RATE: PcmRate = PcmRate::Hz24000;

/// Maximum buffered capture backlog (~2 seconds at hardware rate) before
/// dropping oldest samples so the audio callback stays bounded.
const MAX_CAPTURE_BACKLOG_SECS: usize = 2;

/// Maximum buffered playback queue (~15 seconds at hardware rate).
const MAX_PLAYBACK_QUEUE_SECS: usize = 15;

/// Explicit microphone and listening mode.
///
/// Keeps hard mic-off, mute, locally wakeable sleep, push-to-talk, and
/// hands-free strictly distinct per the Native Rig audio contract.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MicMode {
    /// Hardware microphone stream is closed/dropped. Cannot hear a wake word.
    #[default]
    Off,
    /// Microphone stream may stay warm for fast toggle, but all frames are
    /// dropped before VAD and cloud providers.
    Muted,
    /// Locally wakeable sleep: mic feeds local VAD only; zero audio is sent to
    /// any cloud provider until explicitly woken.
    Sleep,
    /// Push-to-talk: frames are sent to the provider only while PTT is pressed;
    /// releasing PTT emits `EndOfSpeech`.
    PushToTalk,
    /// Always conversational when listening: local VAD drives barge-in hush and
    /// speech onset context capture while streaming to the active provider.
    HandsFree,
}

impl MicMode {
    /// Whether this mode requires an open hardware/virtual microphone stream.
    #[must_use]
    pub const fn requires_input_stream(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// Whether local VAD should inspect incoming frames in this mode.
    #[must_use]
    pub const fn runs_local_vad(self) -> bool {
        matches!(self, Self::Sleep | Self::PushToTalk | Self::HandsFree)
    }

    /// Whether this mode may forward microphone frames to a cloud live provider
    /// given the current push-to-talk key state.
    #[must_use]
    pub const fn forwards_to_provider(self, ptt_active: bool) -> bool {
        match self {
            Self::HandsFree => true,
            Self::PushToTalk => ptt_active,
            Self::Off | Self::Muted | Self::Sleep => false,
        }
    }
}

/// Descriptive metadata for an OS or virtual audio device.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct AudioDeviceInfo {
    /// Human-readable device name.
    pub name: String,
    /// Whether this device is the host default.
    pub is_default: bool,
}

/// Errors returned by audio device enumeration, stream setup, or I/O.
#[derive(Debug, Error)]
pub enum AudioError {
    /// No default or matching audio device was found.
    #[error("audio device unavailable: {0}")]
    DeviceUnavailable(String),
    /// Device configuration or stream creation failed.
    #[error("audio stream error: {0}")]
    Stream(String),
    /// PCM16 byte slice had an odd length.
    #[error("PCM16 byte slice length must be even, got {len} bytes")]
    OddByteLength {
        /// Offending length in bytes.
        len: usize,
    },
    /// Internal resampler failed to initialize for device sample rate.
    #[error("invalid audio device sample rate: {0} Hz")]
    InvalidSampleRate(u32),
}

/// Live microphone capture stream producing canonical `24 kHz` mono PCM16.
pub trait AudioInputStream: Send {
    /// Native device sample rate in Hz.
    fn device_sample_rate_hz(&self) -> u32;

    /// Drain up to `max_samples` mono `24 kHz` PCM16 samples into `out`.
    ///
    /// Returns the number of samples appended. Never blocks waiting for audio.
    ///
    /// # Errors
    /// Returns [`AudioError::Stream`] if the underlying audio stream failed.
    fn take_pcm_24k(&mut self, max_samples: usize, out: &mut Vec<i16>) -> Result<usize, AudioError>;
}

/// Live speaker output stream accepting canonical `24 kHz` mono PCM16.
pub trait AudioOutputStream: Send {
    /// Native device sample rate in Hz.
    fn device_sample_rate_hz(&self) -> u32;

    /// Queue mono `24 kHz` PCM16 samples for speaker playback.
    ///
    /// # Errors
    /// Returns [`AudioError::Stream`] if the underlying audio stream failed.
    fn push_pcm_24k(&mut self, samples: &[i16]) -> Result<(), AudioError>;

    /// Queue little-endian mono `24 kHz` PCM16 bytes for speaker playback.
    ///
    /// # Errors
    /// Returns [`AudioError::OddByteLength`] on odd byte counts or
    /// [`AudioError::Stream`] on device failure.
    fn push_pcm_24k_le_bytes(&mut self, bytes: &[u8]) -> Result<(), AudioError> {
        if !bytes.len().is_multiple_of(2) {
            return Err(AudioError::OddByteLength { len: bytes.len() });
        }
        let (chunks, _) = bytes.as_chunks::<2>();
        let samples: Vec<i16> = chunks.iter().map(|&p| i16::from_le_bytes(p)).collect();
        self.push_pcm_24k(&samples)
    }

    /// Immediately clear all unplayed queued audio on the local speaker and
    /// return the exact [`Duration`] actually played since the last
    /// [`Self::reset_played_duration`] or [`Self::hush`].
    fn hush(&mut self) -> Duration;

    /// Exact [`Duration`] of non-silence audio played out to the speaker since
    /// the last reset/hush.
    fn played_duration(&self) -> Duration;

    /// Reset the per-reply played duration counter (called at new reply start).
    fn reset_played_duration(&mut self);

    /// Remaining unplayed audio currently buffered in the speaker queue.
    fn queued_duration(&self) -> Duration;
}

/// Factory for opening native or virtual microphone and speaker streams.
pub trait AudioBackend: Send + Sync {
    /// List available input (microphone) devices.
    ///
    /// # Errors
    /// Returns [`AudioError::Stream`] if device enumeration fails.
    fn list_input_devices(&self) -> Result<Vec<AudioDeviceInfo>, AudioError>;

    /// List available output (speaker) devices.
    ///
    /// # Errors
    /// Returns [`AudioError::Stream`] if device enumeration fails.
    fn list_output_devices(&self) -> Result<Vec<AudioDeviceInfo>, AudioError>;

    /// Open a microphone capture stream (`None` = host default device).
    ///
    /// # Errors
    /// Returns [`AudioError`] if the device is unavailable or cannot open.
    fn open_input(&self, device_name: Option<&str>) -> Result<Box<dyn AudioInputStream>, AudioError>;

    /// Open a speaker playback stream (`None` = host default device).
    ///
    /// # Errors
    /// Returns [`AudioError`] if the device is unavailable or cannot open.
    fn open_output(
        &self,
        device_name: Option<&str>,
    ) -> Result<Box<dyn AudioOutputStream>, AudioError>;
}

// =============================================================================
// Real native `cpal 0.17` audio backend
// =============================================================================

/// Real native OS microphone and speaker backend powered by `cpal 0.17`.
#[derive(Clone, Copy, Debug, Default)]
pub struct CpalAudioBackend;

impl CpalAudioBackend {
    /// Create a native `cpal` audio backend using the host default audio API.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

struct CpalSharedInput {
    samples: VecDeque<i16>,
    max_samples: usize,
    failed: Option<String>,
}

impl CpalSharedInput {
    fn new(max_samples: usize) -> Self {
        Self {
            samples: VecDeque::with_capacity(max_samples.min(65_536)),
            max_samples: max_samples.max(1),
            failed: None,
        }
    }

    fn push_sample(&mut self, sample: i16) {
        if self.samples.len() >= self.max_samples {
            let _ = self.samples.pop_front();
        }
        self.samples.push_back(sample);
    }
}

/// Real `cpal` microphone input stream. Dropping stops and releases the device.
pub struct CpalInputStream {
    device_rate: u32,
    shared: Arc<Mutex<CpalSharedInput>>,
    resampler: ArbitraryRateResampler,
    hw_scratch: Vec<i16>,
    _stream: cpal::Stream,
}

impl AudioInputStream for CpalInputStream {
    fn device_sample_rate_hz(&self) -> u32 {
        self.device_rate
    }

    fn take_pcm_24k(&mut self, max_samples: usize, out: &mut Vec<i16>) -> Result<usize, AudioError> {
        if max_samples == 0 {
            return Ok(0);
        }
        let mut guard = self
            .shared
            .lock()
            .map_err(|_| AudioError::Stream("microphone queue mutex poisoned".to_owned()))?;
        if let Some(err) = &guard.failed {
            return Err(AudioError::Stream(err.clone()));
        }
        let max_hw = ((max_samples as u64)
            .saturating_mul(u64::from(self.device_rate))
            .div_ceil(u64::from(CANONICAL_RATE.hz()))) as usize;
        let to_take = max_hw.min(guard.samples.len());
        self.hw_scratch.clear();
        self.hw_scratch.extend(guard.samples.drain(..to_take));
        drop(guard);

        if self.hw_scratch.is_empty() {
            return Ok(0);
        }
        Ok(self.resampler.process(&self.hw_scratch, out))
    }
}

struct CpalSharedOutput {
    samples: VecDeque<i16>,
    max_samples: usize,
    failed: Option<String>,
}

impl CpalSharedOutput {
    fn new(max_samples: usize) -> Self {
        Self {
            samples: VecDeque::with_capacity(max_samples.min(131_072)),
            max_samples: max_samples.max(1),
            failed: None,
        }
    }
}

/// Real `cpal` speaker output stream. Dropping stops and releases the device.
pub struct CpalOutputStream {
    device_rate: u32,
    shared: Arc<Mutex<CpalSharedOutput>>,
    played_hw_samples: Arc<AtomicU64>,
    resampler: ArbitraryRateResampler,
    hw_scratch: Vec<i16>,
    _stream: cpal::Stream,
}

impl CpalOutputStream {
    fn hw_samples_to_duration(&self, samples: u64) -> Duration {
        let rate = u64::from(self.device_rate.max(1));
        let nanos = u128::from(samples)
            .saturating_mul(1_000_000_000)
            / u128::from(rate);
        Duration::from_nanos(u64::try_from(nanos).unwrap_or(u64::MAX))
    }
}

impl AudioOutputStream for CpalOutputStream {
    fn device_sample_rate_hz(&self) -> u32 {
        self.device_rate
    }

    fn push_pcm_24k(&mut self, samples: &[i16]) -> Result<(), AudioError> {
        if samples.is_empty() {
            return Ok(());
        }
        self.hw_scratch.clear();
        let _ = self.resampler.process(samples, &mut self.hw_scratch);

        let mut guard = self
            .shared
            .lock()
            .map_err(|_| AudioError::Stream("speaker queue mutex poisoned".to_owned()))?;
        if let Some(err) = &guard.failed {
            return Err(AudioError::Stream(err.clone()));
        }
        for &s in &self.hw_scratch {
            if guard.samples.len() >= guard.max_samples {
                let _ = guard.samples.pop_front();
            }
            guard.samples.push_back(s);
        }
        Ok(())
    }

    fn hush(&mut self) -> Duration {
        if let Ok(mut guard) = self.shared.lock() {
            guard.samples.clear();
        }
        self.resampler.reset();
        let played = self.played_hw_samples.swap(0, Ordering::AcqRel);
        self.hw_samples_to_duration(played)
    }

    fn played_duration(&self) -> Duration {
        let played = self.played_hw_samples.load(Ordering::Acquire);
        self.hw_samples_to_duration(played)
    }

    fn reset_played_duration(&mut self) {
        self.played_hw_samples.store(0, Ordering::Release);
    }

    fn queued_duration(&self) -> Duration {
        let queued = self
            .shared
            .lock()
            .map(|g| g.samples.len() as u64)
            .unwrap_or(0);
        self.hw_samples_to_duration(queued)
    }
}

fn cpal_device_name(device: &cpal::Device) -> String {
    device
        .description()
        .map(|d| d.name().to_owned())
        .unwrap_or_else(|_| "unknown-audio-device".to_owned())
}

impl AudioBackend for CpalAudioBackend {
    fn list_input_devices(&self) -> Result<Vec<AudioDeviceInfo>, AudioError> {
        let host = cpal::default_host();
        let default_name = host.default_input_device().map(|d| cpal_device_name(&d));
        let devices = host
            .input_devices()
            .map_err(|e| AudioError::Stream(e.to_string()))?;
        Ok(devices
            .map(|d| {
                let name = cpal_device_name(&d);
                let is_default = default_name.as_deref() == Some(name.as_str());
                AudioDeviceInfo { name, is_default }
            })
            .collect())
    }

    fn list_output_devices(&self) -> Result<Vec<AudioDeviceInfo>, AudioError> {
        let host = cpal::default_host();
        let default_name = host.default_output_device().map(|d| cpal_device_name(&d));
        let devices = host
            .output_devices()
            .map_err(|e| AudioError::Stream(e.to_string()))?;
        Ok(devices
            .map(|d| {
                let name = cpal_device_name(&d);
                let is_default = default_name.as_deref() == Some(name.as_str());
                AudioDeviceInfo { name, is_default }
            })
            .collect())
    }

    fn open_input(&self, device_name: Option<&str>) -> Result<Box<dyn AudioInputStream>, AudioError> {
        let host = cpal::default_host();
        let device = match device_name {
            Some(wanted) => host
                .input_devices()
                .map_err(|e| AudioError::Stream(e.to_string()))?
                .find(|d| cpal_device_name(d) == wanted)
                .ok_or_else(|| {
                    AudioError::DeviceUnavailable(format!("input device `{wanted}` not found"))
                })?,
            None => host
                .default_input_device()
                .ok_or_else(|| AudioError::DeviceUnavailable("no default microphone".to_owned()))?,
        };

        let config = device
            .default_input_config()
            .map_err(|e| AudioError::Stream(e.to_string()))?;
        let device_rate = config.sample_rate();
        let channels = usize::from(config.channels()).max(1);
        let sample_format = config.sample_format();
        let stream_config: cpal::StreamConfig = config.into();

        let resampler = ArbitraryRateResampler::new(device_rate, CANONICAL_RATE.hz())
            .map_err(|_| AudioError::InvalidSampleRate(device_rate))?;
        let shared = Arc::new(Mutex::new(CpalSharedInput::new(
            (device_rate as usize).saturating_mul(MAX_CAPTURE_BACKLOG_SECS),
        )));

        let err_shared = Arc::clone(&shared);
        let on_err = move |err: cpal::StreamError| {
            if let Ok(mut guard) = err_shared.lock() {
                guard.failed = Some(err.to_string());
            }
        };

        let data_shared = Arc::clone(&shared);
        let stream = match sample_format {
            cpal::SampleFormat::F32 => device.build_input_stream(
                &stream_config,
                move |data: &[f32], _: &cpal::InputCallbackInfo| {
                    let Ok(mut guard) = data_shared.try_lock() else {
                        return;
                    };
                    if guard.failed.is_some() {
                        return;
                    }
                    let inv_ch = 1.0_f32 / (channels as f32);
                    for frame in data.chunks(channels) {
                        let mono: f32 = frame.iter().copied().sum::<f32>() * inv_ch;
                        let pcm = (mono.clamp(-1.0, 1.0) * f32::from(i16::MAX)).round() as i16;
                        guard.push_sample(pcm);
                    }
                },
                on_err,
                None,
            ),
            cpal::SampleFormat::I16 => device.build_input_stream(
                &stream_config,
                move |data: &[i16], _: &cpal::InputCallbackInfo| {
                    let Ok(mut guard) = data_shared.try_lock() else {
                        return;
                    };
                    if guard.failed.is_some() {
                        return;
                    }
                    for frame in data.chunks(channels) {
                        let sum: i32 = frame.iter().map(|&s| i32::from(s)).sum();
                        let mono = (sum / (channels as i32)).clamp(
                            i32::from(i16::MIN),
                            i32::from(i16::MAX),
                        ) as i16;
                        guard.push_sample(mono);
                    }
                },
                on_err,
                None,
            ),
            cpal::SampleFormat::U16 => device.build_input_stream(
                &stream_config,
                move |data: &[u16], _: &cpal::InputCallbackInfo| {
                    let Ok(mut guard) = data_shared.try_lock() else {
                        return;
                    };
                    if guard.failed.is_some() {
                        return;
                    }
                    for frame in data.chunks(channels) {
                        let sum: i32 = frame.iter().map(|&s| i32::from(s) - 32_768).sum();
                        let mono = (sum / (channels as i32)).clamp(
                            i32::from(i16::MIN),
                            i32::from(i16::MAX),
                        ) as i16;
                        guard.push_sample(mono);
                    }
                },
                on_err,
                None,
            ),
            other => {
                return Err(AudioError::Stream(format!(
                    "unsupported microphone sample format `{other:?}`"
                )));
            }
        }
        .map_err(|e| AudioError::Stream(e.to_string()))?;

        stream
            .play()
            .map_err(|e| AudioError::Stream(e.to_string()))?;

        Ok(Box::new(CpalInputStream {
            device_rate,
            shared,
            resampler,
            hw_scratch: Vec::with_capacity(2_048),
            _stream: stream,
        }))
    }

    fn open_output(
        &self,
        device_name: Option<&str>,
    ) -> Result<Box<dyn AudioOutputStream>, AudioError> {
        let host = cpal::default_host();
        let device = match device_name {
            Some(wanted) => host
                .output_devices()
                .map_err(|e| AudioError::Stream(e.to_string()))?
                .find(|d| cpal_device_name(d) == wanted)
                .ok_or_else(|| {
                    AudioError::DeviceUnavailable(format!("output device `{wanted}` not found"))
                })?,
            None => host
                .default_output_device()
                .ok_or_else(|| AudioError::DeviceUnavailable("no default speaker".to_owned()))?,
        };

        let config = device
            .default_output_config()
            .map_err(|e| AudioError::Stream(e.to_string()))?;
        let device_rate = config.sample_rate();
        let channels = usize::from(config.channels()).max(1);
        let sample_format = config.sample_format();
        let stream_config: cpal::StreamConfig = config.into();

        let resampler = ArbitraryRateResampler::new(CANONICAL_RATE.hz(), device_rate)
            .map_err(|_| AudioError::InvalidSampleRate(device_rate))?;
        let shared = Arc::new(Mutex::new(CpalSharedOutput::new(
            (device_rate as usize).saturating_mul(MAX_PLAYBACK_QUEUE_SECS),
        )));
        let played_hw_samples = Arc::new(AtomicU64::new(0));

        let err_shared = Arc::clone(&shared);
        let on_err = move |err: cpal::StreamError| {
            if let Ok(mut guard) = err_shared.lock() {
                guard.failed = Some(err.to_string());
            }
        };

        let data_shared = Arc::clone(&shared);
        let played_counter = Arc::clone(&played_hw_samples);
        let stream = match sample_format {
            cpal::SampleFormat::F32 => device.build_output_stream(
                &stream_config,
                move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                    let mut played_now = 0_u64;
                    if let Ok(mut guard) = data_shared.try_lock() {
                        for frame in data.chunks_mut(channels) {
                            if let Some(sample) = guard.samples.pop_front() {
                                played_now = played_now.saturating_add(1);
                                frame.fill(f32::from(sample) / 32_768.0);
                            } else {
                                frame.fill(0.0);
                            }
                        }
                    } else {
                        data.fill(0.0);
                    }
                    if played_now > 0 {
                        played_counter.fetch_add(played_now, Ordering::Relaxed);
                    }
                },
                on_err,
                None,
            ),
            cpal::SampleFormat::I16 => device.build_output_stream(
                &stream_config,
                move |data: &mut [i16], _: &cpal::OutputCallbackInfo| {
                    let mut played_now = 0_u64;
                    if let Ok(mut guard) = data_shared.try_lock() {
                        for frame in data.chunks_mut(channels) {
                            if let Some(sample) = guard.samples.pop_front() {
                                played_now = played_now.saturating_add(1);
                                frame.fill(sample);
                            } else {
                                frame.fill(0);
                            }
                        }
                    } else {
                        data.fill(0);
                    }
                    if played_now > 0 {
                        played_counter.fetch_add(played_now, Ordering::Relaxed);
                    }
                },
                on_err,
                None,
            ),
            cpal::SampleFormat::U16 => device.build_output_stream(
                &stream_config,
                move |data: &mut [u16], _: &cpal::OutputCallbackInfo| {
                    let mut played_now = 0_u64;
                    if let Ok(mut guard) = data_shared.try_lock() {
                        for frame in data.chunks_mut(channels) {
                            if let Some(sample) = guard.samples.pop_front() {
                                played_now = played_now.saturating_add(1);
                                let unsigned = (i32::from(sample) + 32_768) as u16;
                                frame.fill(unsigned);
                            } else {
                                frame.fill(32_768);
                            }
                        }
                    } else {
                        data.fill(32_768);
                    }
                    if played_now > 0 {
                        played_counter.fetch_add(played_now, Ordering::Relaxed);
                    }
                },
                on_err,
                None,
            ),
            other => {
                return Err(AudioError::Stream(format!(
                    "unsupported speaker sample format `{other:?}`"
                )));
            }
        }
        .map_err(|e| AudioError::Stream(e.to_string()))?;

        stream
            .play()
            .map_err(|e| AudioError::Stream(e.to_string()))?;

        Ok(Box::new(CpalOutputStream {
            device_rate,
            shared,
            played_hw_samples,
            resampler,
            hw_scratch: Vec::with_capacity(4_096),
            _stream: stream,
        }))
    }
}

// =============================================================================
// Deterministic in-memory virtual audio backend (for headless tests & dry runs)
// =============================================================================

#[derive(Default)]
struct VirtualAudioState {
    mic_queue: VecDeque<i16>,
    speaker_queue: VecDeque<i16>,
    played_history: Vec<i16>,
    played_reply_samples: u64,
    hush_count: u64,
    input_open_count: u64,
    output_open_count: u64,
}

/// Deterministic in-memory audio backend for headless testing without live
/// OS audio hardware.
#[derive(Clone)]
pub struct VirtualAudioBackend {
    state: Arc<Mutex<VirtualAudioState>>,
    input_open: Arc<AtomicBool>,
    output_open: Arc<AtomicBool>,
    auto_play_pushed: Arc<AtomicBool>,
}

impl Default for VirtualAudioBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl VirtualAudioBackend {
    /// Create a fresh virtual audio backend.
    ///
    /// By default, audio pushed to the speaker stays queued until
    /// [`Self::advance_playback`] consumes it, allowing deterministic tests of
    /// partial heard duration and immediate local [`AudioOutputStream::hush`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(VirtualAudioState::default())),
            input_open: Arc::new(AtomicBool::new(false)),
            output_open: Arc::new(AtomicBool::new(false)),
            auto_play_pushed: Arc::new(AtomicBool::new(false)),
        }
    }

    /// When enabled, samples pushed to the speaker immediately advance
    /// `played_duration` as if played instantaneously.
    pub fn set_auto_play(&self, auto_play: bool) {
        self.auto_play_pushed.store(auto_play, Ordering::Release);
    }

    /// Inject mono `24 kHz` PCM16 microphone samples into the virtual mic.
    pub fn push_mic_24k(&self, samples: &[i16]) {
        if let Ok(mut guard) = self.state.lock() {
            guard.mic_queue.extend(samples.iter().copied());
        }
    }

    /// Simulate the virtual speaker playing up to `duration` of queued audio,
    /// returning the number of `24 kHz` samples consumed.
    pub fn advance_playback(&self, duration: Duration) -> usize {
        let count = ((duration.as_nanos() * u128::from(CANONICAL_RATE.hz())) / 1_000_000_000)
            as usize;
        let Ok(mut guard) = self.state.lock() else {
            return 0;
        };
        let take = count.min(guard.speaker_queue.len());
        for _ in 0..take {
            if let Some(s) = guard.speaker_queue.pop_front() {
                guard.played_history.push(s);
                guard.played_reply_samples = guard.played_reply_samples.saturating_add(1);
            }
        }
        take
    }

    /// Whether a microphone capture stream is currently open.
    #[must_use]
    pub fn is_input_open(&self) -> bool {
        self.input_open.load(Ordering::Acquire)
    }

    /// Whether a speaker playback stream is currently open.
    #[must_use]
    pub fn is_output_open(&self) -> bool {
        self.output_open.load(Ordering::Acquire)
    }

    /// Total number of times [`AudioOutputStream::hush`] was invoked.
    #[must_use]
    pub fn hush_count(&self) -> u64 {
        self.state.lock().map(|g| g.hush_count).unwrap_or(0)
    }

    /// Number of unplayed `24 kHz` samples currently queued in the virtual speaker.
    #[must_use]
    pub fn queued_speaker_samples(&self) -> usize {
        self.state
            .lock()
            .map(|g| g.speaker_queue.len())
            .unwrap_or(0)
    }

    /// Number of `24 kHz` samples recorded as played out to the speaker.
    #[must_use]
    pub fn total_played_samples(&self) -> usize {
        self.state
            .lock()
            .map(|g| g.played_history.len())
            .unwrap_or(0)
    }

    /// Number of times an input stream was opened.
    #[must_use]
    pub fn input_open_count(&self) -> u64 {
        self.state.lock().map(|g| g.input_open_count).unwrap_or(0)
    }
}

struct VirtualInputStream {
    state: Arc<Mutex<VirtualAudioState>>,
    open_flag: Arc<AtomicBool>,
}

impl Drop for VirtualInputStream {
    fn drop(&mut self) {
        self.open_flag.store(false, Ordering::Release);
    }
}

impl AudioInputStream for VirtualInputStream {
    fn device_sample_rate_hz(&self) -> u32 {
        CANONICAL_RATE.hz()
    }

    fn take_pcm_24k(&mut self, max_samples: usize, out: &mut Vec<i16>) -> Result<usize, AudioError> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| AudioError::Stream("virtual mic mutex poisoned".to_owned()))?;
        let take = max_samples.min(guard.mic_queue.len());
        out.extend(guard.mic_queue.drain(..take));
        Ok(take)
    }
}

struct VirtualOutputStream {
    state: Arc<Mutex<VirtualAudioState>>,
    open_flag: Arc<AtomicBool>,
    auto_play: Arc<AtomicBool>,
}

impl Drop for VirtualOutputStream {
    fn drop(&mut self) {
        self.open_flag.store(false, Ordering::Release);
    }
}

impl AudioOutputStream for VirtualOutputStream {
    fn device_sample_rate_hz(&self) -> u32 {
        CANONICAL_RATE.hz()
    }

    fn push_pcm_24k(&mut self, samples: &[i16]) -> Result<(), AudioError> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| AudioError::Stream("virtual speaker mutex poisoned".to_owned()))?;
        if self.auto_play.load(Ordering::Acquire) {
            guard.played_history.extend_from_slice(samples);
            guard.played_reply_samples = guard
                .played_reply_samples
                .saturating_add(samples.len() as u64);
        } else {
            guard.speaker_queue.extend(samples.iter().copied());
        }
        Ok(())
    }

    fn hush(&mut self) -> Duration {
        let Ok(mut guard) = self.state.lock() else {
            return Duration::ZERO;
        };
        guard.speaker_queue.clear();
        guard.hush_count = guard.hush_count.saturating_add(1);
        let played = guard.played_reply_samples;
        guard.played_reply_samples = 0;
        CANONICAL_RATE
            .audio_format()
            .duration(played.saturating_mul(2))
    }

    fn played_duration(&self) -> Duration {
        let played = self
            .state
            .lock()
            .map(|g| g.played_reply_samples)
            .unwrap_or(0);
        CANONICAL_RATE
            .audio_format()
            .duration(played.saturating_mul(2))
    }

    fn reset_played_duration(&mut self) {
        if let Ok(mut guard) = self.state.lock() {
            guard.played_reply_samples = 0;
        }
    }

    fn queued_duration(&self) -> Duration {
        let queued = self
            .state
            .lock()
            .map(|g| g.speaker_queue.len() as u64)
            .unwrap_or(0);
        CANONICAL_RATE
            .audio_format()
            .duration(queued.saturating_mul(2))
    }
}

impl AudioBackend for VirtualAudioBackend {
    fn list_input_devices(&self) -> Result<Vec<AudioDeviceInfo>, AudioError> {
        Ok(vec![AudioDeviceInfo {
            name: "virtual-mic".to_owned(),
            is_default: true,
        }])
    }

    fn list_output_devices(&self) -> Result<Vec<AudioDeviceInfo>, AudioError> {
        Ok(vec![AudioDeviceInfo {
            name: "virtual-speaker".to_owned(),
            is_default: true,
        }])
    }

    fn open_input(&self, _device_name: Option<&str>) -> Result<Box<dyn AudioInputStream>, AudioError> {
        self.input_open.store(true, Ordering::Release);
        if let Ok(mut guard) = self.state.lock() {
            guard.input_open_count = guard.input_open_count.saturating_add(1);
        }
        Ok(Box::new(VirtualInputStream {
            state: Arc::clone(&self.state),
            open_flag: Arc::clone(&self.input_open),
        }))
    }

    fn open_output(
        &self,
        _device_name: Option<&str>,
    ) -> Result<Box<dyn AudioOutputStream>, AudioError> {
        self.output_open.store(true, Ordering::Release);
        if let Ok(mut guard) = self.state.lock() {
            guard.output_open_count = guard.output_open_count.saturating_add(1);
        }
        Ok(Box::new(VirtualOutputStream {
            state: Arc::clone(&self.state),
            open_flag: Arc::clone(&self.output_open),
            auto_play: Arc::clone(&self.auto_play_pushed),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn virtual_audio_tracks_open_drop_played_and_hush() {
        let backend = VirtualAudioBackend::new();
        assert!(!backend.is_input_open());
        assert!(!backend.is_output_open());

        {
            let mut input = backend.open_input(None).unwrap();
            let mut output = backend.open_output(None).unwrap();
            assert!(backend.is_input_open());
            assert!(backend.is_output_open());

            backend.push_mic_24k(&[100, -200, 300]);
            let mut captured = Vec::new();
            assert_eq!(input.take_pcm_24k(10, &mut captured).unwrap(), 3);
            assert_eq!(captured, vec![100, -200, 300]);

            // Push 200 ms of audio (4,800 samples at 24 kHz), play 50 ms, then hush.
            let reply_pcm = vec![500_i16; CANONICAL_RATE.samples_for_ms(200)];
            output.push_pcm_24k(&reply_pcm).unwrap();
            assert_eq!(output.queued_duration(), Duration::from_millis(200));

            let consumed = backend.advance_playback(Duration::from_millis(50));
            assert_eq!(consumed, CANONICAL_RATE.samples_for_ms(50));
            assert_eq!(output.played_duration(), Duration::from_millis(50));
            assert_eq!(output.queued_duration(), Duration::from_millis(150));

            let heard = output.hush();
            assert_eq!(heard, Duration::from_millis(50));
            assert_eq!(output.queued_duration(), Duration::ZERO);
            assert_eq!(output.played_duration(), Duration::ZERO);
            assert_eq!(backend.hush_count(), 1);
        }

        // Dropping streams physically releases virtual mic & speaker.
        assert!(!backend.is_input_open());
        assert!(!backend.is_output_open());
    }

    #[test]
    fn mic_mode_contracts_distinguish_off_muted_sleep_ptt_handsfree() {
        assert!(!MicMode::Off.requires_input_stream());
        assert!(!MicMode::Off.runs_local_vad());
        assert!(!MicMode::Off.forwards_to_provider(true));

        assert!(MicMode::Muted.requires_input_stream());
        assert!(!MicMode::Muted.runs_local_vad());
        assert!(!MicMode::Muted.forwards_to_provider(true));

        assert!(MicMode::Sleep.requires_input_stream());
        assert!(MicMode::Sleep.runs_local_vad());
        assert!(!MicMode::Sleep.forwards_to_provider(true));

        assert!(MicMode::PushToTalk.requires_input_stream());
        assert!(MicMode::PushToTalk.runs_local_vad());
        assert!(!MicMode::PushToTalk.forwards_to_provider(false));
        assert!(MicMode::PushToTalk.forwards_to_provider(true));

        assert!(MicMode::HandsFree.requires_input_stream());
        assert!(MicMode::HandsFree.runs_local_vad());
        assert!(MicMode::HandsFree.forwards_to_provider(false));
    }
}
