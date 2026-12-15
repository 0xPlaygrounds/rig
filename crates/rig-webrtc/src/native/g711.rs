//! G.711 by hand: the two companding laws of RTP payload types 0 and 8, at
//! 8 kHz mono, one byte a sample.
//!
//! ```
//! use rig_webrtc::g711::Law;
//!
//! let bytes = Law::Mu.encode(&[0, 1_000, -1_000]);
//! assert_eq!(Law::Mu.decode(&bytes).len(), 3);
//! ```

use rig_core::live::AudioFormat;

use crate::Codec;

/// The segment `magnitude` falls in (`0..=7`), computed in O(1) without
/// scanning a table: segment 0 covers `<= 0x1f`, segment `k` doubles the bound.
#[inline]
const fn segment(magnitude: i32) -> u8 {
    if magnitude <= 0x1f {
        return 0;
    }
    let shifted = (magnitude as u32) >> 5;
    let bit = 32 - shifted.leading_zeros();
    if bit >= 7 { 7 } else { bit as u8 }
}

/// The low byte of `value`: every caller has masked it to fit.
#[inline]
const fn byte(value: i32) -> u8 {
    value.to_le_bytes()[0]
}

/// One of G.711's two laws.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Law {
    /// Mu-law, RTP's PCMU. It keeps the top 14 bits of a sample.
    Mu,
    /// A-law, RTP's PCMA. It keeps the top 13 bits of a sample.
    A,
}

impl Law {
    /// The law of `codec`, when it is G.711.
    pub fn of(codec: Codec) -> Option<Self> {
        match codec {
            Codec::Pcmu => Some(Self::Mu),
            Codec::Pcma => Some(Self::A),
            Codec::Opus => None,
        }
    }

    /// One 16-bit sample as one byte.
    fn compress(self, sample: i16) -> u8 {
        let sample = i32::from(sample);
        match self {
            Self::Mu => {
                // 14 bits, biased by 33 so that every segment starts at a power of two.
                let magnitude = (sample.abs() >> 2).min(8_158) + 33;
                let at = segment(magnitude >> 1);
                let coded = (i32::from(at) << 4) | ((magnitude >> (at + 1)) & 0xf);
                let sign = if sample < 0 { 0x7f } else { 0xff };
                byte(coded) ^ sign
            }
            Self::A => {
                // 13 bits. A negative sample is one below its complement: -1 codes as 0.
                let magnitude = if sample < 0 {
                    !sample >> 3
                } else {
                    sample >> 3
                };
                let at = segment(magnitude);
                let coded = (i32::from(at) << 4) | ((magnitude >> at.max(1)) & 0xf);
                let sign = if sample < 0 { 0x55 } else { 0xd5 };
                byte(coded) ^ sign
            }
        }
    }

    fn table(self) -> &'static [i16; 256] {
        match self {
            Self::Mu => &AudioFormat::MU_DECODE,
            Self::A => &AudioFormat::A_DECODE,
        }
    }

    /// One byte as the 16-bit sample in the middle of its step.
    #[cfg(test)]
    #[inline]
    fn expand(self, byte: u8) -> i16 {
        let table = self.table();
        table.get(usize::from(byte)).copied().unwrap_or(0)
    }

    /// Samples as bytes, one each.
    pub fn encode(self, pcm: &[i16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(pcm.len());
        self.encode_into(pcm, &mut out);
        out
    }

    /// Encodes `pcm` into `out`, clearing `out` first and reusing its capacity.
    pub fn encode_into(self, pcm: &[i16], out: &mut Vec<u8>) {
        out.clear();
        out.reserve(pcm.len());
        match self {
            Self::Mu => out.extend(pcm.iter().map(|&sample| Self::Mu.compress(sample))),
            Self::A => out.extend(pcm.iter().map(|&sample| Self::A.compress(sample))),
        }
    }

    /// Bytes as samples, one each.
    pub fn decode(self, data: &[u8]) -> Vec<i16> {
        let mut out = Vec::with_capacity(data.len());
        self.decode_into(data, &mut out);
        out
    }

    /// Decodes `data` into `out`, clearing `out` first and reusing its capacity.
    pub fn decode_into(self, data: &[u8], out: &mut Vec<i16>) {
        out.clear();
        out.reserve(data.len());
        let table = self.table();
        out.extend(
            data.iter()
                .map(|&b| table.get(usize::from(b)).copied().unwrap_or(0)),
        );
    }
}

#[cfg(test)]
mod tests;
