//! Opus encoding and decoding, through the pure-Rust `opus-pure`. A track
//! carries Opus without this module; it is here for a caller with no codec
//! of its own.
//!
//! ```
//! use rig_webrtc::opus::{Decoder, Encoder};
//!
//! let (mut encoder, mut decoder) = (Encoder::new(48_000, 1)?, Decoder::new(48_000, 1)?);
//! let packet = encoder.encode(&[0; 960])?;
//! assert_eq!(decoder.decode(&packet)?.len(), 960);
//! # Ok::<(), rig_webrtc::opus::OpusError>(())
//! ```

/// What the codec refused: a rate or a frame length Opus does not have, or
/// a packet that is not Opus.
#[derive(Debug, thiserror::Error)]
#[error("opus: {0}")]
pub struct OpusError(#[from] opus_pure::Error);

fn rate(rate: u32) -> i32 {
    // A rate past the codec's range is one it refuses.
    i32::try_from(rate).unwrap_or(i32::MAX)
}

/// An Opus encoder for speech, at 32 kbit/s a channel.
pub struct Encoder {
    inner: Box<opus_pure::OpusEncoder>,
    scratch: Vec<u8>,
}

impl Encoder {
    /// An encoder of `rate_hz` (8, 12, 16, 24 or 48 kHz) and one or two
    /// channels. Any other is refused.
    pub fn new(rate_hz: u32, channels: usize) -> Result<Self, OpusError> {
        let application = opus_pure::Application::Voip;
        let mut encoder = Box::new(opus_pure::OpusEncoder::new(
            rate(rate_hz),
            channels,
            application,
        )?);
        encoder.bitrate_bps = 32_000_i32.saturating_mul(i32::try_from(channels).unwrap_or(1));
        Ok(Self {
            inner: encoder,
            scratch: vec![0; opus_pure::MAX_PACKET_BYTES],
        })
    }

    /// One frame of interleaved samples as one packet. A frame is 2.5, 5,
    /// 10, 20, 40 or 60 ms long, and one of another length is refused.
    pub fn encode(&mut self, pcm: &[i16]) -> Result<Vec<u8>, OpusError> {
        let mut packet = Vec::new();
        self.encode_into(pcm, &mut packet)?;
        Ok(packet)
    }

    /// Encodes one frame of interleaved samples into `out`, clearing `out`
    /// first and reusing its capacity across frames.
    pub fn encode_into(&mut self, pcm: &[i16], out: &mut Vec<u8>) -> Result<(), OpusError> {
        // A sample with no pair is no frame of two channels: the codec is asked for one too many.
        let frame = pcm.len().div_ceil(self.inner.channels().max(1));
        let length = self.inner.encode_s16(pcm, frame, &mut self.scratch)?;
        out.clear();
        if let Some(encoded) = self.scratch.get(..length) {
            out.extend_from_slice(encoded);
        }
        Ok(())
    }
}

/// An Opus decoder.
pub struct Decoder {
    inner: Box<opus_pure::OpusDecoder>,
    max_frame: usize,
    scratch: Vec<i16>,
}

impl Decoder {
    /// A decoder to `rate_hz` (8, 12, 16, 24 or 48 kHz) and one or two
    /// channels. Any other is refused.
    pub fn new(rate_hz: u32, channels: usize) -> Result<Self, OpusError> {
        let decoder = opus_pure::OpusDecoder::new(rate(rate_hz), channels)?;
        // The longest packet is 120 ms.
        let max_frame = usize::try_from(decoder.sample_rate() / 25 * 3).unwrap_or_default();
        let scratch = vec![0; max_frame.saturating_mul(decoder.channels())];
        Ok(Self {
            inner: Box::new(decoder),
            max_frame,
            scratch,
        })
    }

    /// One packet as interleaved samples. One that is not Opus is refused,
    /// and an empty one is the codec's request to conceal a lost packet.
    pub fn decode(&mut self, packet: &[u8]) -> Result<Vec<i16>, OpusError> {
        let mut pcm = Vec::new();
        self.decode_into(packet, &mut pcm)?;
        Ok(pcm)
    }

    /// Decodes one packet of interleaved samples into `out`, clearing `out`
    /// first and reusing its capacity across frames.
    pub fn decode_into(&mut self, packet: &[u8], out: &mut Vec<i16>) -> Result<(), OpusError> {
        let channels = self.inner.channels();
        let decoded = self
            .inner
            .decode_s16(packet, self.max_frame, &mut self.scratch)?;
        let len = decoded.saturating_mul(channels);
        out.clear();
        if let Some(samples) = self.scratch.get(..len) {
            out.extend_from_slice(samples);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
