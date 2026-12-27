//! The two machines of a voice app's tracks: one that sends the frames it
//! is given, and one that emits the frames it reads.

use std::convert::Infallible;
use std::ops::ControlFlow;
use std::time::Duration;

use rig_core::ProviderError;
use rig_core::error::ResponseFault;
use rig_core::link::{Lane, LaneEvent};
use rig_core::live::MIC_STALE;
use rig_core::session::{Input, Machine, Tx};

use crate::{Audio, Heard, Published, Sent, Subscribed};

/// The end of a track's session: the connection's close ends it in order,
/// and a close with a status, which a peer connection cannot carry, fails it.
/// A session that offers a frame to the ended link is not asked: the link
/// refuses the frame first, and the session fails with `Error::Closed`.
fn ended<P: rig_core::link::Protocol, C>(
    input: Input<C, P>,
) -> Result<ControlFlow<()>, ProviderError> {
    match input {
        Input::Closed(None) => Ok(ControlFlow::Break(())),
        Input::Closed(Some(status)) => Err(ProviderError::response(
            ResponseFault::OutOfOrder,
            status.reason,
        )),
        Input::Failed(error) => Err(error),
        _ => Ok(ControlFlow::Continue(())),
    }
}

/// Sends each frame it is given on the published track. A frame still
/// queued in the session when [`MIC_STALE`] has elapsed is dropped.
#[derive(Default)]
pub struct Microphone;

impl Machine for Microphone {
    type Link = Published;
    type Command = Audio;
    type Event = Infallible;

    fn step(
        &mut self,
        now: Duration,
        input: Input<Audio, Published>,
        out: &mut Tx<Published, Infallible>,
    ) -> Result<ControlFlow<()>, ProviderError> {
        match input {
            Input::Command(frame) => {
                out.send_until(Sent::MAIN, frame, now.saturating_add(MIC_STALE))?;
                Ok(ControlFlow::Continue(()))
            }
            other => ended(other),
        }
    }
}

/// A [`Speaker`]'s one request: stop the lane being read, so that the edge
/// drops the frames it holds. What arrives afterwards is read again, as the
/// next lane. A hush before that lane opened stops it when it opens: the
/// edge may hold frames of it that this session has not read, and they and
/// what arrived until then are dropped.
#[derive(Clone, Copy, Debug)]
pub struct Hush;

/// Emits each frame read from the subscribed track.
#[derive(Default)]
pub struct Speaker {
    /// How many lanes were stopped: the next frames come on the lane of that number.
    stopped: u64,
    /// The lane of that number has not opened yet.
    unopened: bool,
    /// A hush came for a lane that had not opened.
    owed: bool,
}

impl Speaker {
    fn stop(&mut self, out: &mut Tx<Subscribed, Audio>) -> Result<(), ProviderError> {
        let next = self.stopped.checked_add(1).ok_or(crate::Error::Lanes)?;
        out.stop(Heard(self.stopped), 0)?;
        self.stopped = next;
        (self.unopened, self.owed) = (true, false);
        Ok(())
    }
}

impl Machine for Speaker {
    type Link = Subscribed;
    type Command = Hush;
    type Event = Audio;

    fn step(
        &mut self,
        _: Duration,
        input: Input<Hush, Subscribed>,
        out: &mut Tx<Subscribed, Audio>,
    ) -> Result<ControlFlow<()>, ProviderError> {
        match input {
            Input::Frame(_, frame) => out.emit(frame)?,
            Input::Lane(_, LaneEvent::Opened) if self.owed => self.stop(out)?,
            Input::Lane(_, LaneEvent::Opened) => self.unopened = false,
            Input::Command(Hush) if self.unopened => self.owed = true,
            Input::Command(Hush) => self.stop(out)?,
            other => return ended(other),
        }
        Ok(ControlFlow::Continue(()))
    }
}

#[cfg(test)]
mod tests;
