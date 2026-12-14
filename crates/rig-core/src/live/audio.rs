//! Audio codec formats and silence detection for live voice sessions.

use std::num::NonZeroU32;
use std::time::Duration;

use bytes::Bytes;

/// Sample amplitude threshold at or below which audio counts as silence.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub struct SilenceLevel(pub u16);

impl SilenceLevel {
    /// Exact zero amplitude (default for event-carried digital audio).
    pub const ZERO: Self = Self(0);
    /// Default silence floor for lossy/codec media tracks (`64`).
    pub const TRACK_DEFAULT: Self = Self(64);
}

/// Wire audio codec and sample rate for a live voice stream.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum AudioFormat {
    /// 16-bit signed little-endian mono PCM at `rate` samples per second.
    Pcm16 {
        /// Sample rate in Hz (always non-zero).
        rate: NonZeroU32,
    },
    /// 8 kHz mono G.711 μ-law (1 byte per sample, silence byte `0xFF`).
    G711Mu,
    /// 8 kHz mono G.711 A-law (1 byte per sample, silence byte `0xD5`).
    G711A,
}

impl AudioFormat {
    /// Signed linear PCM samples indexed by G.711 μ-law code.
    pub const MU_DECODE: [i16; 256] = g711_table(true);
    /// Signed linear PCM samples indexed by G.711 A-law code.
    pub const A_DECODE: [i16; 256] = g711_table(false);

    /// 8 kHz mono 16-bit PCM.
    pub const PCM_8K: Self = Self::Pcm16 {
        rate: NonZeroU32::MIN.saturating_add(7_999),
    };
    /// 16 kHz mono 16-bit PCM.
    pub const PCM_16K: Self = Self::Pcm16 {
        rate: NonZeroU32::MIN.saturating_add(15_999),
    };
    /// 24 kHz mono 16-bit PCM.
    pub const PCM_24K: Self = Self::Pcm16 {
        rate: NonZeroU32::MIN.saturating_add(23_999),
    };
    /// 48 kHz mono 16-bit PCM.
    pub const PCM_48K: Self = Self::Pcm16 {
        rate: NonZeroU32::MIN.saturating_add(47_999),
    };

    /// Construct a 16-bit mono PCM format at `rate` Hz.
    #[must_use]
    pub const fn pcm16(rate: NonZeroU32) -> Self {
        Self::Pcm16 { rate }
    }

    /// Construct a 16-bit mono PCM format from a runtime sample rate, returning
    /// `None` when `rate == 0`.
    #[must_use]
    pub const fn try_pcm16(rate: u32) -> Option<Self> {
        match NonZeroU32::new(rate) {
            Some(rate) => Some(Self::Pcm16 { rate }),
            None => None,
        }
    }

    /// Sample rate in Hz.
    #[must_use]
    pub const fn rate(self) -> u32 {
        match self {
            Self::Pcm16 { rate } => rate.get(),
            Self::G711Mu | Self::G711A => 8_000,
        }
    }

    /// Encoded bytes per mono sample (`2` for PCM16, `1` for G.711).
    #[must_use]
    pub const fn bytes_per_sample(self) -> usize {
        match self {
            Self::Pcm16 { .. } => 2,
            Self::G711Mu | Self::G711A => 1,
        }
    }

    /// Exact playback duration of `bytes` encoded bytes in this format.
    #[must_use]
    pub fn duration(self, bytes: u64) -> Duration {
        self.sample_duration(bytes / self.bytes_per_sample() as u64)
    }

    /// Playback duration of whole mono samples, rounded down to nanoseconds.
    #[must_use]
    #[inline]
    pub fn sample_duration(self, samples: u64) -> Duration {
        let rate = u64::from(self.rate());
        let nanos = (samples % rate).saturating_mul(1_000_000_000) / rate;
        Duration::new(samples / rate, u32::try_from(nanos).unwrap_or(u32::MAX))
    }

    /// Sample-aligned byte count covering `duration` in this format (rounded
    /// down to whole samples).
    #[must_use]
    pub fn bytes_for(self, duration: Duration) -> usize {
        let bps = self.bytes_per_sample();
        let rate = u128::from(self.rate());
        // Even Duration::MAX in nanoseconds times a u32 rate fits in u128.
        let samples = duration.as_nanos() * rate / 1_000_000_000;
        let bytes = samples * bps as u128;
        usize::try_from(bytes).unwrap_or(usize::MAX - usize::MAX % bps)
    }

    /// Default silence floor for event-carried audio in this codec: `0` for
    /// linear PCM16 and μ-law (`0xFF`/`0x7F` decode to `0`), and `8` for
    /// G.711 A-law (whose quietest codes `0xD5`/`0x55` decode to `±8`).
    #[must_use]
    pub const fn event_silence_floor(self) -> SilenceLevel {
        match self {
            Self::Pcm16 { .. } | Self::G711Mu => SilenceLevel::ZERO,
            Self::G711A => SilenceLevel(8),
        }
    }

    /// Codec-native silence frame covering `duration`.
    #[must_use]
    pub fn silence_bytes(self, duration: Duration) -> Bytes {
        let len = self.bytes_for(duration);
        let fill = match self {
            Self::Pcm16 { .. } => 0x00_u8,
            Self::G711Mu => 0xFF_u8,
            Self::G711A => 0xD5_u8,
        };
        Bytes::from(vec![fill; len])
    }

    /// Whether every sample in `data` has linear amplitude `<= level.0`.
    #[must_use]
    pub fn is_silent(self, data: &[u8], level: SilenceLevel) -> bool {
        let table = match self {
            Self::Pcm16 { .. } => {
                return data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .all(|&pair| i16::from_le_bytes(pair).unsigned_abs() <= level.0);
            }
            Self::G711Mu => &Self::MU_DECODE,
            Self::G711A => &Self::A_DECODE,
        };
        data.iter().all(|&byte| {
            table
                .get(usize::from(byte))
                .is_some_and(|s| s.unsigned_abs() <= level.0)
        })
    }

    /// OpenAI Live API wire string for this format (`"pcm16"`, `"g711_ulaw"`, `"g711_alaw"`).
    #[must_use]
    pub const fn openai_wire_name(self) -> &'static str {
        match self {
            Self::Pcm16 { .. } => "pcm16",
            Self::G711Mu => "g711_ulaw",
            Self::G711A => "g711_alaw",
        }
    }
}

#[allow(clippy::indexing_slicing)]
const fn g711_table(mu: bool) -> [i16; 256] {
    let mut table = [0; 256];
    let mut i = 0;
    while i < table.len() {
        let byte = i as u8 ^ if mu { 0xff } else { 0x55 };
        let segment = (byte >> 4) & 7;
        let low = (byte & 0xf) as i16;
        let sample = if mu {
            (((low << 3) + 132) << segment) - 132
        } else if segment == 0 {
            (low << 4) + 8
        } else {
            ((low << 4) + 264) << (segment - 1)
        };
        table[i] = if (byte & 0x80 == 0) == mu {
            sample
        } else {
            -sample
        };
        i += 1;
    }
    table
}
