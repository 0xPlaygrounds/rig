//! The default microphone and speaker, each a queue of mono 16-bit samples
//! shared with its device's audio thread, and a WAV clip in the
//! microphone's place for tests.

use std::collections::VecDeque;
use std::f64::consts::PI;
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};

use cpal::ErrorKind;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

/// Mono samples at another rate, by linear interpolation.
pub fn resample(samples: &[i16], from: u32, to: u32) -> Vec<i16> {
    if from == to || samples.is_empty() || from == 0 {
        return samples.to_vec();
    }
    let count = (samples.len() as u64 * u64::from(to) / u64::from(from)) as usize;
    (0..count)
        .map(|i| {
            let at = i as f64 * f64::from(from) / f64::from(to);
            let (low, part) = (at.floor() as usize, at.fract());
            let first = f64::from(samples.get(low).copied().unwrap_or_default());
            let next = f64::from(samples.get(low + 1).copied().unwrap_or(first as i16));
            (first + (next - first) * part) as i16
        })
        .collect()
}

/// Takes out of a stream what the lower rate it goes to cannot hold, which
/// [`resample`] would turn into noise in the speech.
pub(crate) struct LowPass {
    taps: Vec<f32>,
    /// The end of what passed, one sample less than there are taps.
    held: Vec<i16>,
}

impl LowPass {
    /// For a stream at `from` that is resampled to `to`. It changes nothing
    /// unless `to` is lower.
    pub(crate) fn new(from: u32, to: u32) -> Self {
        let mut taps = vec![1.0];
        if to > 0 && from > to {
            let ratio = f64::from(to) / f64::from(from);
            // A windowed sinc (Blackman), down 74 dB from half of `to` up.
            let half = (32.0 / ratio).ceil();
            let cutoff = 0.457 * ratio;
            let tap = |i: usize| {
                let x = i as f64 - half;
                let turn = PI * x / half;
                let window = 0.42 + 0.5 * turn.cos() + 0.08 * (2.0 * turn).cos();
                let sinc = match x == 0.0 {
                    true => 2.0 * cutoff,
                    false => (2.0 * PI * cutoff * x).sin() / (PI * x),
                };
                (sinc * window) as f32
            };
            taps = (0..=2 * half as usize).map(tap).collect();
            let sum: f32 = taps.iter().sum();
            taps.iter_mut().for_each(|tap| *tap /= sum);
        }
        let held = vec![0; taps.len() - 1];
        Self { taps, held }
    }

    /// The stream's next `samples`, as many as went in.
    pub(crate) fn pass(&mut self, samples: &[i16]) -> Vec<i16> {
        self.held.extend(samples);
        let weigh = |window: &[i16]| {
            let weighed = window.iter().zip(&self.taps);
            let sum: f32 = weighed.map(|(&sample, tap)| f32::from(sample) * tap).sum();
            sum.round() as i16
        };
        let passed = self.held.windows(self.taps.len()).map(weigh).collect();
        self.held.drain(..samples.len());
        passed
    }
}

#[derive(Default)]
pub(crate) struct Shared {
    pub(crate) samples: VecDeque<i16>,
    /// The speaker keeps what it holds, and is silent.
    pub(crate) paused: bool,
    failed: Option<String>,
}

/// A device's stream and the samples between it and this side.
pub struct Device {
    /// Samples a second of the device.
    pub rate: u32,
    shared: Arc<Mutex<Shared>>,
    stream: Option<cpal::Stream>,
}

impl Device {
    /// A device with nothing behind it but what the test `shared` with it.
    #[cfg(any(test, feature = "companion-trial"))]
    pub(crate) fn pretend(rate: u32, shared: &Arc<Mutex<Shared>>) -> Self {
        let shared = shared.clone();
        Self {
            rate,
            shared,
            stream: None,
        }
    }

    fn shared(&self) -> Result<MutexGuard<'_, Shared>, String> {
        let shared = self.shared.lock();
        let shared = shared.map_err(|_| "the audio thread panicked".to_owned())?;
        match &shared.failed {
            Some(error) => Err(format!("the audio device failed: {error}")),
            None => Ok(shared),
        }
    }

    /// Take up to `count` of the samples held, the oldest first.
    pub fn take(&self, count: usize) -> Result<Vec<i16>, String> {
        let mut shared = self.shared()?;
        let count = count.min(shared.samples.len());
        Ok(shared.samples.drain(..count).collect())
    }

    /// Give the speaker `samples` to play after what it holds.
    pub fn give(&self, samples: Vec<i16>) -> Result<(), String> {
        self.shared()?.samples.extend(samples);
        Ok(())
    }

    /// What it holds, for who does not have it.
    pub(crate) fn sounds(&self) -> Sounds {
        Sounds(self.shared.clone())
    }

    /// How many samples it holds.
    pub fn held(&self) -> usize {
        self.shared().map_or(0, |shared| shared.samples.len())
    }
}

/// Of a speaker that another one has.
pub(crate) struct Sounds(Arc<Mutex<Shared>>);

impl Sounds {
    /// How many samples it still has to play.
    pub(crate) fn held(&self) -> usize {
        self.0.lock().map_or(0, |shared| shared.samples.len())
    }

    /// Silences it at once, or lets it go on from there.
    pub(crate) fn pause(&self, paused: bool) {
        if let Ok(mut shared) = self.0.lock() {
            shared.paused = paused;
        }
    }
}

/// Keeps why a stream failed. It goes on after a gap in the sound, and without real-time priority.
fn failing(shared: &Arc<Mutex<Shared>>) -> impl FnMut(cpal::Error) + Send + 'static {
    let shared = shared.clone();
    move |error| {
        if matches!(error.kind(), ErrorKind::Xrun | ErrorKind::RealtimeDenied) {
            return;
        }
        if let Ok(mut shared) = shared.lock() {
            shared.failed = Some(error.to_string());
        }
    }
}

/// The default microphone, its first channel. It keeps the newest two
/// seconds when nobody reads it.
pub fn microphone() -> Result<Device, String> {
    let device = prepare_microphone()?;
    device.start()?;
    Ok(device)
}

impl Device {
    pub(crate) fn start(&self) -> Result<(), String> {
        if let Some(stream) = &self.stream {
            stream.play().map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

pub(crate) fn prepare_microphone() -> Result<Device, String> {
    let device = cpal::default_host().default_input_device();
    let device = device.ok_or("no default microphone")?;
    let config = device.default_input_config().map_err(|e| e.to_string())?;
    let (rate, channels) = (config.sample_rate(), usize::from(config.channels()));
    let shared = Arc::new(Mutex::new(Shared::default()));
    let filled = shared.clone();
    let take = move |data: &[f32], _: &cpal::InputCallbackInfo| {
        let Ok(mut shared) = filled.lock() else {
            return;
        };
        let first = data.iter().step_by(channels.max(1));
        let samples = first.map(|sample| (sample.clamp(-1.0, 1.0) * 32_767.0) as i16);
        shared.samples.extend(samples);
        let over = shared.samples.len().saturating_sub(2 * rate as usize);
        shared.samples.drain(..over);
    };
    let stream = device
        .build_input_stream(config.config(), take, failing(&shared), None)
        .map_err(|e| e.to_string())?;
    Ok(Device {
        rate,
        shared,
        stream: Some(stream),
    })
}

/// The default speaker: each sample on every channel, silence when it holds none.
pub fn speaker() -> Result<Device, String> {
    let device = cpal::default_host().default_output_device();
    let device = device.ok_or("no default speaker")?;
    let config = device.default_output_config().map_err(|e| e.to_string())?;
    let (rate, channels) = (config.sample_rate(), usize::from(config.channels()));
    let shared = Arc::new(Mutex::new(Shared::default()));
    let held = shared.clone();
    let give = move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
        let mut shared = held.lock().ok();
        for frame in data.chunks_mut(channels.max(1)) {
            let sample = shared
                .as_mut()
                .filter(|shared| !shared.paused)
                .and_then(|shared| shared.samples.pop_front());
            frame.fill(f32::from(sample.unwrap_or_default()) / 32_768.0);
        }
    };
    let stream = device
        .build_output_stream(config.config(), give, failing(&shared), None)
        .map_err(|e| e.to_string())?;
    stream.play().map_err(|e| e.to_string())?;
    Ok(Device {
        rate,
        shared,
        stream: Some(stream),
    })
}

/// The samples and rate of a 16-bit PCM WAV file, its first channel.
pub fn read_wav(path: &Path) -> Result<(Vec<i16>, u32), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let bad = || format!("{}: not a 16-bit PCM WAV file", path.display());
    if bytes.get(..4) != Some(b"RIFF") || bytes.get(8..12) != Some(b"WAVE") {
        return Err(bad());
    }
    let word = |at: usize| -> Option<u32> {
        let four = bytes.get(at..at + 4)?;
        Some(u32::from_le_bytes(four.try_into().ok()?))
    };
    let (mut at, mut format, mut data) = (12, None, None);
    while let (Some(id), Some(size)) = (bytes.get(at..at + 4), word(at + 4)) {
        let body = at + 8;
        let end = (body + size as usize).min(bytes.len());
        match id {
            b"fmt " => {
                let channels = bytes
                    .get(body + 2..body + 4)
                    .map(|b| u16::from_le_bytes([b[0], b[1]]));
                let bits = bytes
                    .get(body + 14..body + 16)
                    .map(|b| u16::from_le_bytes([b[0], b[1]]));
                format = Some((
                    channels.ok_or_else(bad)?,
                    word(body + 4).ok_or_else(bad)?,
                    bits.ok_or_else(bad)?,
                ));
            }
            b"data" => data = bytes.get(body..end),
            _ => {}
        }
        at = end + (size as usize & 1);
    }
    let ((channels, rate, bits), data) = (format.ok_or_else(bad)?, data.ok_or_else(bad)?);
    if bits != 16 || channels == 0 {
        return Err(bad());
    }
    let samples = data
        .chunks_exact(2 * usize::from(channels))
        .map(|frame| i16::from_le_bytes([frame[0], frame[1]]))
        .collect();
    Ok((samples, rate))
}

/// The header of a 16-bit mono PCM WAV file of `size` bytes of samples.
fn wav_header(rate: u32, size: u32) -> Vec<u8> {
    let mut header = Vec::with_capacity(44);
    header.extend_from_slice(b"RIFF");
    header.extend_from_slice(&size.saturating_add(36).to_le_bytes());
    header.extend_from_slice(b"WAVEfmt ");
    header.extend_from_slice(&16_u32.to_le_bytes());
    header.extend_from_slice(&1_u16.to_le_bytes());
    header.extend_from_slice(&1_u16.to_le_bytes());
    header.extend_from_slice(&rate.to_le_bytes());
    header.extend_from_slice(&(rate * 2).to_le_bytes());
    header.extend_from_slice(&2_u16.to_le_bytes());
    header.extend_from_slice(&16_u16.to_le_bytes());
    header.extend_from_slice(b"data");
    header.extend_from_slice(&size.to_le_bytes());
    header
}

/// `samples` as a 16-bit mono PCM WAV file.
pub(crate) fn wav(samples: &[i16], rate: u32) -> Vec<u8> {
    let size = u32::try_from(samples.len() * 2).unwrap_or(u32::MAX);
    let mut file = wav_header(rate, size);
    file.extend(samples.iter().flat_map(|sample| sample.to_le_bytes()));
    file
}

/// A 16-bit mono PCM WAV file written as the samples come. Its header says
/// how long it is once it is dropped; a file never closed still plays.
pub struct WavWriter {
    file: std::fs::File,
    bytes: u32,
}

impl WavWriter {
    pub fn create(path: &Path, rate: u32) -> std::io::Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut file = std::fs::File::create(path)?;
        file.write_all(&wav_header(rate, u32::MAX))?;
        Ok(Self { file, bytes: 0 })
    }

    /// Adds little-endian 16-bit samples.
    pub fn write(&mut self, pcm: &[u8]) {
        if self.file.write_all(pcm).is_ok() {
            self.bytes = self
                .bytes
                .saturating_add(u32::try_from(pcm.len()).unwrap_or(u32::MAX));
        }
    }
}

impl Drop for WavWriter {
    fn drop(&mut self) {
        let sizes = [(4, self.bytes.saturating_add(36)), (40, self.bytes)];
        for (at, size) in sizes {
            if self.file.seek(SeekFrom::Start(at)).is_ok() {
                drop(self.file.write_all(&size.to_le_bytes()));
            }
        }
    }
}

/// A pair of private Unix datagram paths. Only the receiving end binds;
/// each tick sends at most one frame, even if a whole reply arrived at once.
pub(crate) struct Wire {
    #[cfg(unix)]
    socket: std::os::unix::net::UnixDatagram,
    #[cfg(unix)]
    identity: (u64, u64),
    input: std::path::PathBuf,
    output: std::path::PathBuf,
    playing: VecDeque<i16>,
}

#[cfg(unix)]
fn socket_identity(path: &Path) -> std::io::Result<(u64, u64)> {
    use std::os::unix::fs::{FileTypeExt, MetadataExt};

    let meta = path.symlink_metadata()?;
    if !meta.file_type().is_socket() {
        return Err(std::io::Error::other("wire path is not a socket"));
    }
    Ok((meta.dev(), meta.ino()))
}

impl Wire {
    const RATE: u32 = 24_000;
    const SAMPLES: usize = Self::RATE as usize * crate::engine::FRAME_MS as usize / 1000;

    #[cfg(unix)]
    pub fn open(input: &Path, output: &Path) -> Result<Self, String> {
        if input == output {
            return Err("wire input and output must be different sockets".into());
        }
        use std::io::ErrorKind;
        use std::os::unix::net::UnixDatagram;

        // Serialize stale-socket reclamation between simultaneous restarts.
        let error = |why: std::io::Error| format!("{}: {why}", input.display());
        let parent = input.parent().filter(|p| !p.as_os_str().is_empty());
        let directory = std::fs::File::open(parent.unwrap_or(Path::new("."))).map_err(error)?;
        directory.lock().map_err(error)?;
        let socket = match UnixDatagram::bind(input) {
            Err(why) if why.kind() == ErrorKind::AddrInUse => {
                let stale = socket_identity(input).map_err(error)?;
                let probe = UnixDatagram::unbound().map_err(error)?;
                match probe.connect(input) {
                    Ok(()) => return Err(format!("{}: wire has a live owner", input.display())),
                    Err(e) if e.kind() == ErrorKind::ConnectionRefused => {
                        if socket_identity(input).map_err(error)? == stale {
                            std::fs::remove_file(input).map_err(error)?;
                        }
                    }
                    Err(e) if e.kind() == ErrorKind::NotFound => {}
                    Err(e) => return Err(error(e)),
                }
                UnixDatagram::bind(input).map_err(error)?
            }
            other => other.map_err(error)?,
        };
        let wire = Self {
            socket,
            identity: socket_identity(input).map_err(error)?,
            input: input.into(),
            output: output.into(),
            playing: VecDeque::new(),
        };
        wire.socket
            .set_nonblocking(true)
            .map_err(|why| why.to_string())?;
        Ok(wire)
    }

    #[cfg(not(unix))]
    pub fn open(_: &Path, _: &Path) -> Result<Self, String> {
        Err("voice wires require Unix datagram sockets".into())
    }

    pub fn give(&mut self, samples: &[i16], rate: u32) {
        self.playing.extend(resample(samples, rate, Self::RATE));
    }

    pub fn playing(&self) -> bool {
        !self.playing.is_empty()
    }

    pub fn hush(&mut self) {
        self.playing.clear();
    }

    /// One 40 ms frame each way, mono s16le. An absent or backed-up reader
    /// loses the frame, never stalls the clock. No incoming packet is silence.
    #[cfg(unix)]
    pub fn tick(&mut self, rate: u32) -> Vec<i16> {
        let mut pcm = [0; Self::SAMPLES * 2];
        let count = self.playing.len().min(Self::SAMPLES);
        if count > 0 {
            for (sample, bytes) in self.playing.drain(..count).zip(pcm.chunks_exact_mut(2)) {
                bytes.copy_from_slice(&sample.to_le_bytes());
            }
            let _ = self.socket.send_to(&pcm, &self.output);
        }
        let Ok((size, from)) = self.socket.recv_from(&mut pcm) else {
            return Vec::new();
        };
        if size != pcm.len() || from.as_pathname() != Some(&self.output) {
            return Vec::new();
        }
        let samples: Vec<_> = pcm
            .chunks_exact(2)
            .map(|bytes| i16::from_le_bytes([bytes[0], bytes[1]]))
            .collect();
        resample(&samples, Self::RATE, rate)
    }

    #[cfg(not(unix))]
    pub fn tick(&mut self, _: u32) -> Vec<i16> {
        Vec::new()
    }
}

#[cfg(unix)]
impl Drop for Wire {
    fn drop(&mut self) {
        if socket_identity(&self.input).ok() == Some(self.identity) {
            let _ = std::fs::remove_file(&self.input);
        }
    }
}

#[cfg(test)]
mod tests;
