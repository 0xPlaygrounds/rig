//! Where the examples' audio comes from and goes to: a WAV file each way.
//! With the `devices` feature the name [`DEVICE`] in a file's place is the
//! default microphone or the default speaker.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};

use anyhow::Result;

use crate::wav::Wav;

/// The name that stands for the default device where a file is named.
pub const DEVICE: &str = "device";

/// The person's audio, a frame at a time.
pub struct Source {
    clip: VecDeque<Vec<i16>>,
    /// Samples a frame, and samples a second.
    frame: usize,
    rate: u32,
    microphone: Option<devices::Device>,
}

impl Source {
    /// The clip at `path`, or the microphone, as frames of `frame` samples at `rate`.
    pub fn open(path: &Path, rate: u32, frame: usize) -> Result<Self> {
        let (mut clip, mut microphone) = (VecDeque::new(), None);
        if path == Path::new(DEVICE) {
            microphone = Some(devices::microphone()?);
            println!("listening to the default microphone");
        } else {
            let speech = Wav::read(path)?.at_rate(rate);
            let seconds = speech.len() as f64 / f64::from(rate);
            println!("speaking {} ({seconds:.1} s)", path.display());
            clip = speech.chunks(frame.max(1)).map(<[i16]>::to_vec).collect();
        }
        Ok(Self {
            clip,
            frame,
            rate,
            microphone,
        })
    }

    /// The next frame: the clip's and then silence, or what the microphone
    /// took since the last one, with silence where it took too little.
    pub fn next(&mut self) -> Result<Vec<i16>> {
        let mut frame = match &self.microphone {
            Some(microphone) => {
                let wanted = self.frame as u64 * u64::from(microphone.rate) / u64::from(self.rate);
                let samples = microphone.take(wanted as usize)?;
                let rate = microphone.rate;
                Wav { rate, samples }.at_rate(self.rate)
            }
            None => self.clip.pop_front().unwrap_or_default(),
        };
        frame.resize(self.frame, 0);
        Ok(frame)
    }
}

/// The replies' audio.
pub struct Sink {
    rate: u32,
    out: PathBuf,
    pcm: Vec<u8>,
    speaker: Option<devices::Device>,
}

impl Sink {
    /// A sink of 16-bit PCM at `rate`: the file `out`, written when the sink
    /// is finished, or the speaker.
    pub fn open(out: &Path, rate: u32) -> Result<Self> {
        let device = out == Path::new(DEVICE);
        let speaker = device.then(devices::speaker).transpose()?;
        Ok(Self {
            rate,
            out: out.to_owned(),
            pcm: Vec::new(),
            speaker,
        })
    }

    /// Play `pcm`.
    pub fn play(&mut self, pcm: &[u8]) -> Result<()> {
        let Some(speaker) = &self.speaker else {
            self.pcm.extend_from_slice(pcm);
            return Ok(());
        };
        let samples = pcm.chunks_exact(2).filter_map(|pair| match pair {
            [low, high] => Some(i16::from_le_bytes([*low, *high])),
            _ => None,
        });
        let (rate, samples) = (self.rate, samples.collect());
        speaker.give(Wav { rate, samples }.at_rate(speaker.rate))
    }

    /// Drop what the speaker has not played yet: the person spoke over it.
    /// A file keeps what it was given.
    pub fn hush(&mut self) -> Result<()> {
        let held = self
            .speaker
            .as_ref()
            .map(|speaker| speaker.take(usize::MAX));
        held.transpose().map(drop)
    }

    /// Write what was played, or wait until the speaker took it.
    pub fn finish(self) -> Result<()> {
        if let Some(speaker) = &self.speaker {
            return speaker.drain();
        }
        Wav::write(&self.out, self.rate, &self.pcm)?;
        let seconds = self.pcm.len() as f64 / f64::from(self.rate * 2);
        println!(
            "wrote {} ({} bytes, {seconds:.1} s)",
            self.out.display(),
            self.pcm.len()
        );
        Ok(())
    }
}

/// The default input and output devices. Each runs on the audio thread of
/// its host and shares a queue of mono samples with this side. A stream is
/// opened for `f32` samples: a device that cannot give them fails to open.
#[cfg(feature = "devices")]
mod devices {
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex, MutexGuard};

    use anyhow::{Context, Result, anyhow, bail};
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

    /// The samples between the device and this side, and the stream's error if it failed.
    #[derive(Default)]
    struct Shared {
        samples: VecDeque<i16>,
        failed: Option<String>,
        /// This side has read the queue: the microphone keeps what it takes.
        reading: bool,
    }

    pub struct Device {
        /// Samples a second of the device.
        pub rate: u32,
        shared: Arc<Mutex<Shared>>,
        _stream: cpal::Stream,
    }

    impl Device {
        fn shared(&self) -> Result<MutexGuard<'_, Shared>> {
            let shared = self.shared.lock();
            let shared = shared.map_err(|_| anyhow!("the audio thread panicked"))?;
            match &shared.failed {
                Some(error) => Err(anyhow!("the audio device failed: {error}")),
                None => Ok(shared),
            }
        }

        /// Take up to `count` of the samples held, the oldest first.
        pub fn take(&self, count: usize) -> Result<Vec<i16>> {
            let mut shared = self.shared()?;
            shared.reading = true;
            let count = count.min(shared.samples.len());
            Ok(shared.samples.drain(..count).collect())
        }

        /// Give the speaker `samples` to play after what it holds.
        pub fn give(&self, samples: Vec<i16>) -> Result<()> {
            self.shared()?.samples.extend(samples);
            Ok(())
        }

        /// Wait until the speaker took what it was given: the device may
        /// still hold its last buffer. One that takes nothing for a second fails.
        pub fn drain(&self) -> Result<()> {
            let (mut left, mut stalled) = (usize::MAX, 0);
            loop {
                let held = self.shared()?.samples.len();
                stalled = if held < left { 0 } else { stalled + 1 };
                match (held, stalled) {
                    (0, _) => return Ok(()),
                    (_, 50..) => bail!("the speaker stopped with {held} samples unplayed"),
                    _ => left = held,
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        }
    }

    fn failing(shared: &Arc<Mutex<Shared>>) -> impl FnMut(cpal::StreamError) + Send + 'static {
        let shared = shared.clone();
        move |error| {
            if let Ok(mut shared) = shared.lock() {
                shared.failed = Some(error.to_string());
            }
        }
    }

    /// The default microphone, its first channel. It keeps nothing until it
    /// is first read, and fails once it holds a second that nobody read.
    pub fn microphone() -> Result<Device> {
        let device = cpal::default_host().default_input_device();
        let device = device.context("no default microphone")?;
        let config = device.default_input_config()?;
        let (rate, channels) = (config.sample_rate(), usize::from(config.channels()));
        let shared = Arc::new(Mutex::new(Shared::default()));
        let filled = shared.clone();
        let take = move |data: &[f32], _: &cpal::InputCallbackInfo| {
            let Ok(mut shared) = filled.lock() else {
                return;
            };
            if !shared.reading || shared.failed.is_some() {
                return;
            }
            let first = data.iter().step_by(channels.max(1));
            let samples = first.map(|sample| (sample.clamp(-1.0, 1.0) * 32_767.0) as i16);
            shared.samples.extend(samples);
            if shared.samples.len() > rate as usize {
                shared.failed = Some("a second of the microphone went unread".to_owned());
            }
        };
        let stream = device.build_input_stream(&config.config(), take, failing(&shared), None)?;
        stream.play()?;
        Ok(Device {
            rate,
            shared,
            _stream: stream,
        })
    }

    /// The default speaker: each sample on every channel, and silence when it holds none.
    pub fn speaker() -> Result<Device> {
        let device = cpal::default_host().default_output_device();
        let device = device.context("no default speaker")?;
        let config = device.default_output_config()?;
        let (rate, channels) = (config.sample_rate(), usize::from(config.channels()));
        let shared = Arc::new(Mutex::new(Shared::default()));
        let held = shared.clone();
        let give = move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
            // A queue this side poisoned plays as silence: the next call here reports it.
            let mut shared = held.lock().ok();
            for frame in data.chunks_mut(channels.max(1)) {
                let sample = shared
                    .as_mut()
                    .and_then(|shared| shared.samples.pop_front());
                frame.fill(f32::from(sample.unwrap_or_default()) / 32_768.0);
            }
        };
        let stream = device.build_output_stream(&config.config(), give, failing(&shared), None)?;
        stream.play()?;
        Ok(Device {
            rate,
            shared,
            _stream: stream,
        })
    }
}

/// Without the `devices` feature there is no device to open.
#[cfg(not(feature = "devices"))]
mod devices {
    use std::convert::Infallible;

    use anyhow::{Result, bail};

    pub struct Device {
        pub rate: u32,
        never: Infallible,
    }

    impl Device {
        pub fn take(&self, _: usize) -> Result<Vec<i16>> {
            match self.never {}
        }

        pub fn give(&self, _: Vec<i16>) -> Result<()> {
            match self.never {}
        }

        pub fn drain(&self) -> Result<()> {
            match self.never {}
        }
    }

    pub fn microphone() -> Result<Device> {
        bail!("a device was named: build the examples with `--features devices`")
    }

    pub use microphone as speaker;
}
