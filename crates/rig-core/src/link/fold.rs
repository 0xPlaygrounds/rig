//! The two sides of a folded link, with no sink and no stream. The sending
//! side is one state, [`Up`], and one function, [`Up::on`], that says what
//! every call of the link does in it. The reading side is [`Down`]: whether
//! the stream may still be polled, and how much one poll of a close may
//! read and discard. The link asks here before it touches its sink or its
//! stream and says here what they did.

#![deny(
    clippy::arithmetic_side_effects,
    clippy::wildcard_enum_match_arm,
    unused_must_use
)]

use super::End;

/// What shut the sink, or is shutting it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum By {
    /// A finish of the main lane: no close status can follow.
    Finish,
    /// The link's close, with no status.
    Close,
    /// The link's close, after the status it sent.
    Status,
}

/// The sending side of a folded link.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Up {
    /// The sink takes frames. `unflushed`: one was handed to it and its flush has not returned.
    Open { unflushed: bool },
    /// This side finished the main lane: the next flush flushes the sink and, once that returned, begins to shut it.
    Finishing,
    /// A close gave a status the sink has not taken yet. Frames still go before it.
    Owed { unflushed: bool },
    /// The sink's shutdown began: its close was polled, or is about to be.
    Shutting(By),
    /// The sink closed.
    Closed(By),
    /// The sink failed: nothing is asked of it again.
    Dropped,
}

/// A call of the link that may take several steps of the sink.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Call {
    /// `poll_ready`: may a frame be offered?
    Offer,
    /// `poll_flush`.
    Flush,
    /// `poll_close`, with a status or without.
    Close { status: bool },
}

/// What the link asks, or reports.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Ask {
    /// A call begins, or goes on in a later poll.
    Call(Call),
    /// `start_send`: a frame is about to go to the sink.
    Frame,
    /// `end` of a lane, the main one or another.
    End { main: bool, how: End },
    /// The sink's flush returned, in this call.
    Flushed(Call),
    /// The sink took the close status.
    StatusTaken,
    /// The sink's close returned, in this call.
    Shut(Call),
    /// The sink returned an error.
    Failed,
}

/// What the link does next.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Do {
    /// Fail the call with [`LinkError::Unsupported`](crate::error::LinkError::Unsupported):
    /// the sink is asked nothing.
    Refuse(&'static str),
    /// Nothing more: the call is done, or may go on.
    Done,
    /// Ask the sink whether it can take a frame: the call's result is the sink's.
    Ready,
    /// Flush the sink, then report [`Ask::Flushed`].
    Flush,
    /// Wait for room in the sink, give it the close status, then report [`Ask::StatusTaken`].
    Status,
    /// Close the sink, then report [`Ask::Shut`].
    Shut,
    /// Poll the sink's close and report [`Ask::Shut`] if it closed. The call
    /// is done while it is pending too: a flush waits for frames, not for a finish's shutdown.
    Push,
    /// The sink is closed: read until the peer's side ends.
    Drain,
}

const CLOSED: &str = "a send on a closed folded link";
const GONE: &str = "a folded link whose sink failed";
const LATE: &str = "a close status after the main lane finished";
const BEGUN: &str = "a close status after the sink began to close";
const UNASKED: &str = "a report of something the sink was not asked for";

impl Up {
    /// What `ask` does in this state, and the state after it. A call that
    /// is refused changes nothing.
    pub(crate) fn on(self, ask: Ask) -> (Self, Do) {
        match ask {
            Ask::Call(Call::Offer) => match self {
                // One frame between the session and the socket: the last one must have left.
                Self::Open { unflushed: true } | Self::Owed { unflushed: true } => {
                    (self, Do::Flush)
                }
                Self::Open { unflushed: false } | Self::Owed { unflushed: false } => {
                    (self, Do::Ready)
                }
                // A sink that a finish or a close shut, or is shutting, takes no frame.
                Self::Finishing | Self::Shutting(_) | Self::Closed(_) => (self, Do::Refuse(CLOSED)),
                Self::Dropped => (self, Do::Refuse(GONE)),
            },
            Ask::Frame => match self {
                Self::Open { .. } => (Self::Open { unflushed: true }, Do::Done),
                Self::Owed { .. } => (Self::Owed { unflushed: true }, Do::Done),
                Self::Finishing | Self::Shutting(_) | Self::Closed(_) => (self, Do::Refuse(CLOSED)),
                Self::Dropped => (self, Do::Refuse(GONE)),
            },
            Ask::Call(Call::Flush) => match self {
                Self::Open { .. } | Self::Owed { .. } | Self::Finishing => (self, Do::Flush),
                // A finish's shutdown is driven by the flush; a close's by the close.
                Self::Shutting(By::Finish) => (self, Do::Push),
                Self::Shutting(By::Close | By::Status) | Self::Closed(_) => (self, Do::Done),
                Self::Dropped => (self, Do::Refuse(GONE)),
            },
            // A status that was asked for goes to the sink or is refused: no state lets it go unsaid.
            Ask::Call(Call::Close { status: true }) => match self {
                Self::Open { unflushed } | Self::Owed { unflushed } => {
                    (Self::Owed { unflushed }, Do::Status)
                }
                Self::Shutting(By::Status) => (self, Do::Shut),
                Self::Closed(By::Status) => (self, Do::Drain),
                Self::Finishing | Self::Shutting(By::Finish) | Self::Closed(By::Finish) => {
                    (self, Do::Refuse(LATE))
                }
                Self::Shutting(By::Close) | Self::Closed(By::Close) => (self, Do::Refuse(BEGUN)),
                Self::Dropped => (self, Do::Refuse(GONE)),
            },
            Ask::Call(Call::Close { status: false }) => match self {
                Self::Open { .. } => (Self::Shutting(By::Close), Do::Shut),
                Self::Finishing => (Self::Shutting(By::Finish), Do::Shut),
                Self::Shutting(_) => (self, Do::Shut),
                Self::Closed(_) => (self, Do::Drain),
                Self::Owed { .. } => (self, Do::Refuse("a close without the status it owes")),
                Self::Dropped => (self, Do::Refuse(GONE)),
            },
            Ask::End { main, how } => match (how, main) {
                (End::Finish, true) => match self {
                    Self::Open { .. } | Self::Owed { .. } | Self::Finishing => {
                        (Self::Finishing, Do::Done)
                    }
                    Self::Shutting(_) | Self::Closed(_) => (self, Do::Done),
                    Self::Dropped => (self, Do::Refuse(GONE)),
                },
                // A socket has no reset to send: a machine aborts by failing its step.
                (End::Reset(_), true) => {
                    (self, Do::Refuse("reset of the main lane on a folded link"))
                }
                (End::Finish, false) => (self, Do::Refuse("finish on a folded lane")),
                (End::Reset(_), false) => (self, Do::Refuse("reset on a folded lane")),
                (End::Stop(_), true | false) => (self, Do::Refuse("stop on a folded lane")),
            },
            Ask::Flushed(call) => {
                let flushed = match self {
                    Self::Open { .. } => (Self::Open { unflushed: false }, Do::Done),
                    Self::Owed { .. } => (Self::Owed { unflushed: false }, Do::Done),
                    // The shutdown begins before the sink's close is polled.
                    Self::Finishing => (Self::Shutting(By::Finish), Do::Push),
                    Self::Shutting(_) | Self::Closed(_) | Self::Dropped => {
                        return (self, Do::Refuse(UNASKED));
                    }
                };
                match call {
                    Call::Flush => flushed,
                    Call::Offer | Call::Close { .. } => flushed.0.on(Ask::Call(call)),
                }
            }
            Ask::StatusTaken => match self {
                Self::Owed { .. } => (Self::Shutting(By::Status), Do::Shut),
                Self::Open { .. }
                | Self::Finishing
                | Self::Shutting(_)
                | Self::Closed(_)
                | Self::Dropped => (self, Do::Refuse(UNASKED)),
            },
            Ask::Shut(call) => match self {
                Self::Shutting(by) => match call {
                    Call::Flush => (Self::Closed(by), Do::Done),
                    Call::Offer | Call::Close { .. } => Self::Closed(by).on(Ask::Call(call)),
                },
                Self::Open { .. }
                | Self::Owed { .. }
                | Self::Finishing
                | Self::Closed(_)
                | Self::Dropped => (self, Do::Refuse(UNASKED)),
            },
            Ask::Failed => (Self::Dropped, Do::Done),
        }
    }
}

/// The inputs one poll of a folded close reads and discards before it wakes
/// itself and is pending.
pub(crate) const DISCARDS: u8 = 64;

/// The reading side of a folded link.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Down {
    /// The stream may have more. `discards`: the inputs the close's poll in
    /// progress read and dropped.
    Open { discards: u8 },
    /// The stream gave its end, the peer's close or an error: it is not polled again.
    Ended,
}

/// What a close's drain of the stream does next.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Drain {
    /// Poll the stream.
    Poll,
    /// The peer's side ended: the close settled.
    Settled,
    /// This poll discarded its share: wake the task and be pending.
    Yield,
}

impl Down {
    /// A stream nothing was read from.
    pub(crate) const OPEN: Self = Self::Open { discards: 0 };

    /// Whether a read may poll the stream. One that ended is never polled.
    pub(crate) fn reads(self) -> Result<(), &'static str> {
        match self {
            Self::Open { .. } => Ok(()),
            Self::Ended => Err("a read on a folded link after its close"),
        }
    }

    /// A poll of a close reached its drain: it counts from nothing.
    pub(crate) fn drain(self) -> (Self, Drain) {
        match self {
            Self::Open { .. } => (Self::OPEN, Drain::Poll),
            Self::Ended => (self, Drain::Settled),
        }
    }

    /// The drain read an input and dropped it.
    pub(crate) fn discarded(self) -> (Self, Drain) {
        match self {
            Self::Open { discards } => {
                let discards = discards.saturating_add(1);
                let next = match discards >= DISCARDS {
                    true => Drain::Yield,
                    false => Drain::Poll,
                };
                (Self::Open { discards }, next)
            }
            Self::Ended => (self, Drain::Settled),
        }
    }

    /// The stream gave its end.
    pub(crate) fn ended(self) -> Self {
        match self {
            Self::Open { .. } | Self::Ended => Self::Ended,
        }
    }
}

#[cfg(test)]
#[allow(clippy::arithmetic_side_effects, clippy::wildcard_enum_match_arm)]
mod tests;
