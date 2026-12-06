//! Speech as a file: 16-bit mono PCM in a WAV container, read and written
//! with no codec.

use std::path::Path;

use anyhow::{Context, Result, ensure};

/// Mono 16-bit samples and their rate.
pub struct Wav {
    /// Samples a second.
    pub rate: u32,
    /// The samples.
    pub samples: Vec<i16>,
}

impl Wav {
    /// Read `path`: a WAV file of 16-bit mono PCM.
    pub fn read(path: &Path) -> Result<Self> {
        let file = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let word = |at: usize| match file.get(at..at + 2) {
            Some([low, high]) => Some(u16::from_le_bytes([*low, *high])),
            _ => None,
        };
        let long = |at: usize| Some(u32::from(word(at)?) | u32::from(word(at + 2)?) << 16);
        ensure!(
            file.get(..4) == Some(b"RIFF") && file.get(8..12) == Some(b"WAVE"),
            "not a WAV file"
        );
        // Walk the chunks: `fmt ` says what the samples are, `data` holds them.
        let (mut at, mut rate, mut data) = (12, None, None);
        while let (Some(name), Some(size)) = (file.get(at..at + 4), long(at + 4)) {
            let (body, size) = (at + 8, size as usize);
            match name {
                b"fmt " => {
                    let pcm = word(body) == Some(1)
                        && word(body + 2) == Some(1)
                        && word(body + 14) == Some(16);
                    ensure!(pcm, "the samples are not 16-bit mono PCM");
                    rate = long(body + 4);
                }
                b"data" => data = file.get(body..(body + size).min(file.len())),
                _ => {}
            }
            at = body + size + size % 2;
        }
        let (rate, data) = rate
            .zip(data)
            .context("a WAV file with no format or no samples")?;
        let samples = data.chunks_exact(2).filter_map(|pair| match pair {
            [low, high] => Some(i16::from_le_bytes([*low, *high])),
            _ => None,
        });
        Ok(Self {
            rate,
            samples: samples.collect(),
        })
    }

    /// The samples at `rate`, each new one on the line between its neighbours.
    pub fn at_rate(&self, rate: u32) -> Vec<i16> {
        let count = self.samples.len() as u64 * u64::from(rate) / u64::from(self.rate.max(1));
        let sample = |at: u64| {
            let place = at * u64::from(self.rate);
            let (index, part) = (
                (place / u64::from(rate)) as usize,
                (place % u64::from(rate)) as i64,
            );
            let from = i64::from(self.samples.get(index).copied().unwrap_or_default());
            let to = i64::from(self.samples.get(index + 1).copied().unwrap_or(from as i16));
            (from + (to - from) * part / i64::from(rate)) as i16
        };
        (0..count).map(sample).collect()
    }

    /// Write `pcm`, 16-bit mono little-endian samples at `rate`, to `path`.
    pub fn write(path: &Path, rate: u32, pcm: &[u8]) -> Result<()> {
        let size = u32::try_from(pcm.len()).context("more audio than a WAV file holds")?;
        // The header: PCM, one channel, the rate, bytes a second, bytes a sample, bits a sample.
        let (one, two, bits) = (
            1_u16.to_le_bytes(),
            2_u16.to_le_bytes(),
            16_u16.to_le_bytes(),
        );
        let (riff, format, data) = (
            (36 + size).to_le_bytes(),
            16_u32.to_le_bytes(),
            size.to_le_bytes(),
        );
        let (rate, bytes_a_second) = (rate.to_le_bytes(), (rate * 2).to_le_bytes());
        let header: [&[u8]; 12] = [
            b"RIFF",
            &riff,
            b"WAVEfmt ",
            &format,
            &one,
            &one,
            &rate,
            &bytes_a_second,
            &two,
            &bits,
            b"data",
            &data,
        ];
        let file = [header.concat().as_slice(), pcm].concat();
        std::fs::write(path, file).with_context(|| format!("writing {}", path.display()))
    }
}
