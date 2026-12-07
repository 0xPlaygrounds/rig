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
pub struct Encoder(Box<opus_pure::OpusEncoder>);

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
        Ok(Self(encoder))
    }

    /// One frame of interleaved samples as one packet. A frame is 2.5, 5,
    /// 10, 20, 40 or 60 ms long, and one of another length is refused.
    pub fn encode(&mut self, pcm: &[i16]) -> Result<Vec<u8>, OpusError> {
        let mut packet = vec![0; opus_pure::MAX_PACKET_BYTES];
        // A sample with no pair is no frame of two channels: the codec is asked for one too many.
        let frame = pcm.len().div_ceil(self.0.channels().max(1));
        let length = self.0.encode_s16(pcm, frame, &mut packet)?;
        packet.truncate(length);
        Ok(packet)
    }
}

/// An Opus decoder.
pub struct Decoder(Box<opus_pure::OpusDecoder>);

impl Decoder {
    /// A decoder to `rate_hz` (8, 12, 16, 24 or 48 kHz) and one or two
    /// channels. Any other is refused.
    pub fn new(rate_hz: u32, channels: usize) -> Result<Self, OpusError> {
        let decoder = opus_pure::OpusDecoder::new(rate(rate_hz), channels)?;
        Ok(Self(Box::new(decoder)))
    }

    /// One packet as interleaved samples. One that is not Opus is refused,
    /// and an empty one is the codec's request to conceal a lost packet.
    pub fn decode(&mut self, packet: &[u8]) -> Result<Vec<i16>, OpusError> {
        // The longest packet is 120 ms.
        let frame = usize::try_from(self.0.sample_rate() / 25 * 3).unwrap_or_default();
        let channels = self.0.channels();
        let mut pcm = vec![0; frame.saturating_mul(channels)];
        let decoded = self.0.decode_s16(packet, frame, &mut pcm)?;
        pcm.truncate(decoded.saturating_mul(channels));
        Ok(pcm)
    }
}

#[cfg(test)]
mod tests;
