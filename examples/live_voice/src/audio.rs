//! Where the examples' audio comes from and goes to: a WAV file each way,
//! or the default microphone and speaker with the `devices` feature.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};

use anyhow::Result;

use crate::wav::Wav;

/// The person's audio, a frame at a time.
pub struct Source {
    frames: VecDeque<Vec<i16>>,
    frame: usize,
}

impl Source {
    /// The clip at `path` as frames of `frame` samples at `rate`.
    pub fn open(path: &Path, rate: u32, frame: usize) -> Result<Self> {
        let speech = Wav::read(path)?.at_rate(rate);
        let seconds = speech.len() as f64 / f64::from(rate);
        println!("speaking {} ({seconds:.1} s)", path.display());
        let frames = speech.chunks(frame.max(1)).map(<[i16]>::to_vec).collect();
        Ok(Self { frames, frame })
    }

    /// The next frame: the clip's, then silence.
    pub fn next(&mut self) -> Vec<i16> {
        let mut frame = self.frames.pop_front().unwrap_or_default();
        frame.resize(self.frame, 0);
        frame
    }
}

/// The replies' audio.
pub struct Sink {
    out: PathBuf,
    rate: u32,
    pcm: Vec<u8>,
}

impl Sink {
    /// A sink of 16-bit PCM at `rate` that writes `out` when it is finished.
    pub fn open(out: &Path, rate: u32) -> Result<Self> {
        Ok(Self {
            out: out.to_owned(),
            rate,
            pcm: Vec::new(),
        })
    }

    /// Play `pcm`.
    pub fn play(&mut self, pcm: &[u8]) {
        self.pcm.extend_from_slice(pcm);
    }

    /// Write what was played.
    pub fn finish(self) -> Result<()> {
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
