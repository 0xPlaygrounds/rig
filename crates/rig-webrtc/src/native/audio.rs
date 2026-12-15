//! What a track carries: encoded audio frames, and the lanes they go on.

use std::convert::Infallible;

use rig_core::link::{Dir, Lane, Ordered, Protocol};
use rig_core::live::AudioFormat;

/// An audio codec of a track.
#[non_exhaustive]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Codec {
    /// G.711 mu-law: 8 kHz mono, one byte a sample.
    Pcmu,
    /// G.711 A-law: 8 kHz mono, one byte a sample.
    Pcma,
    /// Opus. Its RTP clock is 48 kHz whatever rate was encoded.
    Opus,
}

impl Codec {
    /// The stack's name for a codec, when it is one of these.
    pub(crate) fn of(named: str0m::format::Codec) -> Option<Self> {
        match named {
            str0m::format::Codec::PCMU => Some(Self::Pcmu),
            str0m::format::Codec::PCMA => Some(Self::Pcma),
            str0m::format::Codec::Opus => Some(Self::Opus),
            _ => None,
        }
    }

    /// The ticks a second of [`Audio::time`] for this codec.
    pub fn clock_rate(self) -> u32 {
        match self {
            Self::Pcmu => AudioFormat::G711Mu.rate(),
            Self::Pcma => AudioFormat::G711A.rate(),
            Self::Opus => 48_000,
        }
    }
}

/// One encoded frame of a track: one RTP packet's worth of one codec.
#[non_exhaustive]
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Audio {
    /// The codec of `data`. A frame read can be of any negotiated codec; a
    /// frame sent must be of one.
    pub codec: Codec,
    /// Media time in ticks of [`Codec::clock_rate`], from an origin the
    /// sender chose. Only differences mean anything.
    pub time: u64,
    /// The encoded frame.
    pub data: Vec<u8>,
    /// On a frame read: frames the peer sent between this one and the one
    /// delivered before it are missing, lost on the way or dropped unread at
    /// the edge's cap. A track goes on after a loss, so this is the only
    /// sign of it. Not read on a frame sent.
    pub after_loss: bool,
    /// The first frame of a talk spurt: RTP's marker bit. On a frame read it
    /// is as the peer set it. The edge sets it on the first frame it takes
    /// after a change of lane, and on any frame sent with it set.
    pub spurt: bool,
}

impl Audio {
    /// A frame to send.
    pub fn new(codec: Codec, time: u64, data: impl Into<Vec<u8>>) -> Self {
        let (data, after_loss, spurt) = (data.into(), false, false);
        Self {
            codec,
            time,
            data,
            after_loss,
            spurt,
        }
    }
}

/// A lane of a published track. The machine numbers them: a frame on
/// another lane than the one before starts a talk spurt, which is all the
/// wire says of it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Sent(pub u64);

impl Lane for Sent {
    const MAIN: Self = Self(0);

    fn dir(self) -> Dir {
        Dir::Up
    }
}

/// A lane of a subscribed track. The edge numbers them by the one thing it
/// knows: `Heard(n)` carries what arrived after this side's `n`th stop.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Heard(pub u64);

impl Lane for Heard {
    const MAIN: Self = Self(0);

    fn dir(self) -> Dir {
        Dir::Down
    }
}

/// The protocol of a published track: frames go up on [`Sent`] lanes.
pub enum Published {}

impl Protocol for Published {
    type Dial = Infallible;
    type Up = Audio;
    type Down = Infallible;
    type Lane = Sent;
    type Mode = Ordered;

    fn size(frame: &Audio) -> usize {
        frame.data.len()
    }
}

/// The protocol of a subscribed track: frames come down on [`Heard`] lanes.
pub enum Subscribed {}

impl Protocol for Subscribed {
    type Dial = Infallible;
    type Up = Infallible;
    type Down = Audio;
    type Lane = Heard;
    type Mode = Ordered;
}
