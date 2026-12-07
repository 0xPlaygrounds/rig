//! G.711 by hand: the two companding laws of RTP payload types 0 and 8, at
//! 8 kHz mono, one byte a sample.
//!
//! ```
//! use rig_webrtc::g711::Law;
//!
//! let bytes = Law::Mu.encode(&[0, 1_000, -1_000]);
//! assert_eq!(Law::Mu.decode(&bytes).len(), 3);
//! ```

use crate::Codec;

/// The largest magnitude of each of the eight segments, on a scale whose
/// first segment ends at 31: a segment is twice as long as the one before.
const SEGMENT_END: [i32; 8] = [0x1f, 0x3f, 0x7f, 0xff, 0x1ff, 0x3ff, 0x7ff, 0xfff];

/// The segment `magnitude` falls in; the last for one past them all.
fn segment(magnitude: i32) -> u8 {
    let found = SEGMENT_END.iter().position(|end| magnitude <= *end);
    found.and_then(|at| u8::try_from(at).ok()).unwrap_or(7)
}

/// The low byte of `value`: every caller has masked it to fit.
fn byte(value: i32) -> u8 {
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

    /// One byte as the 16-bit sample in the middle of its step.
    fn expand(self, byte: u8) -> i16 {
        match self {
            Self::Mu => {
                let byte = !byte;
                let (at, low) = ((byte >> 4) & 7, i16::from(byte & 0xf));
                let magnitude = (((low << 1) + 33) << at) - 33;
                let sample = magnitude << 2;
                if byte & 0x80 == 0 { sample } else { -sample }
            }
            Self::A => {
                let byte = byte ^ 0x55;
                let (at, low) = ((byte >> 4) & 7, i16::from(byte & 0xf));
                let magnitude = match at {
                    0 => (low << 1) + 1,
                    _ => ((low << 1) + 33) << (at - 1),
                };
                let sample = magnitude << 3;
                if byte & 0x80 == 0 { -sample } else { sample }
            }
        }
    }

    /// Samples as bytes, one each.
    pub fn encode(self, pcm: &[i16]) -> Vec<u8> {
        pcm.iter().map(|sample| self.compress(*sample)).collect()
    }

    /// Bytes as samples, one each.
    pub fn decode(self, data: &[u8]) -> Vec<i16> {
        data.iter().map(|byte| self.expand(*byte)).collect()
    }
}

#[cfg(test)]
mod tests;
