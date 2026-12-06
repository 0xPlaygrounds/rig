//! What a connection can fail with.

use std::io;
use std::sync::Arc;

use rig_core::ProviderError;
use rig_core::http_client;

use crate::Codec;

/// A failure of a peer connection or of one of its links. A failure of the
/// connection reaches every link on it.
#[non_exhaustive]
#[derive(Clone, Debug, thiserror::Error)]
pub enum Error {
    /// The stack refused a call, a description or a packet. It carries what
    /// the stack said.
    #[error("webrtc: {0}")]
    Stack(#[source] Arc<dyn std::error::Error + Send + Sync>),
    /// The socket could not be read.
    #[error("webrtc: the socket failed: {0}")]
    Socket(#[source] Arc<io::Error>),
    /// The caller's offer exchange failed.
    #[error("webrtc: the offer exchange failed: {0}")]
    Exchange(#[source] Box<ProviderError>),
    /// The peer stopped answering connectivity checks, or never answered one.
    #[error("webrtc: the peer does not answer")]
    Lost,
    /// The connection ended: a frame was offered after its end, the end came
    /// before the data channel opened, or a close found that the peer had
    /// ended before the edge could confirm it acknowledged every message.
    /// That last case does not prove a message was lost.
    #[error("webrtc: the connection is closed")]
    Closed,
    /// The offer and the answer do not agree on the connection's shape: an
    /// audio track that goes both ways, with a codec in common, and a data
    /// channel.
    #[error("webrtc: no audio track both ways and data channel were agreed")]
    NoTrack,
    /// A frame of a codec the offer and the answer did not agree on.
    #[error("webrtc: {0:?} was not negotiated")]
    Codec(Codec),
    /// The peer sent a message on the data channel that is not UTF-8.
    #[error("webrtc: a message on the data channel is not text")]
    NotText,
    /// Messages read from the data channel and not taken by its session
    /// passed the cap, in bytes. They are reliable, so none is dropped.
    #[error("webrtc: more than {0} bytes of unread messages")]
    Unread(usize),
    /// A message of this many bytes, larger than the peer takes in one
    /// message or than the data channel's buffer has room for when it is
    /// ready. It fails the data channel's session only; that session owns
    /// the connection, so its end closes it. The tracks end in order, but
    /// for a published one with a frame waiting, which ends as [`Error::Closed`].
    #[error("webrtc: a message of {0} bytes does not fit the data channel")]
    TooLarge(usize),
    /// The peer opened the data channel unordered or partially reliable. A
    /// link's frames are neither, so the connection takes no such channel.
    #[error("webrtc: the peer's data channel is not ordered and reliable")]
    Unreliable,
    /// The clock gave a time the platform cannot represent. The connection
    /// cannot keep time from there on.
    #[error("webrtc: the clock is past the last time the platform can represent")]
    Clock,
    /// The subscribed track was stopped as often as it has lanes. It fails
    /// its own session only.
    #[error("webrtc: the track has no lane left")]
    Lanes,
}

impl Error {
    pub(crate) fn stack(error: str0m::RtcError) -> Self {
        Self::Stack(Arc::new(error))
    }
}

/// A failed exchange is the caller's error, unchanged. Every other failure is
/// a transport failure with this error as its source, one that may pass for
/// a lost peer or a socket and one that will not for the rest.
impl From<Error> for ProviderError {
    fn from(error: Error) -> Self {
        let transport = match error {
            Error::Exchange(error) => return *error,
            Error::Lost | Error::Socket(_) => http_client::Error::Transient(Box::new(error)),
            other => http_client::Error::Permanent(Box::new(other)),
        };
        Self::Http(Arc::new(transport))
    }
}

#[cfg(test)]
mod tests;
