//! The two machines of a voice app's tracks: one that sends the frames it
//! is given, and one that emits the frames it reads.

use std::convert::Infallible;
use std::ops::ControlFlow;
use std::time::Duration;

use rig_core::ProviderError;
use rig_core::link::Lane;
use rig_core::live::MIC_STALE;
use rig_core::session::{Input, Machine, Turn, Tx};

use crate::{Audio, Heard, Published, Sent, Subscribed};

/// The end of a track's session: the connection's close ends it in order,
/// and a close with a status, which a peer connection cannot carry, fails it.
fn ended<P: rig_core::link::Protocol, C>(input: Input<C, P>) -> Turn {
    match input {
        Input::Closed(None) => Ok(ControlFlow::Break(())),
        Input::Closed(Some(status)) => Err(ProviderError::Response(status.reason)),
        Input::Failed(error) => Err(error),
        _ => Ok(ControlFlow::Continue(())),
    }
}

/// Sends each frame it is given on the published track. A frame that waits
/// in the session longer than [`MIC_STALE`] is dropped.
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
    ) -> Turn {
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
/// drops the frames it holds. What arrives afterwards is read again. With
/// no frame read since the last one it asks nothing: the edge holds none.
#[derive(Clone, Copy, Debug)]
pub struct Hush;

/// Emits each frame read from the subscribed track.
#[derive(Default)]
pub struct Speaker {
    /// How many lanes were stopped: the next frames come on the lane of that number.
    stopped: u64,
    /// Whether a frame was read since the last stop.
    read: bool,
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
    ) -> Turn {
        match input {
            Input::Frame(_, frame) => {
                self.read = true;
                out.emit(frame)?;
            }
            Input::Command(Hush) if std::mem::take(&mut self.read) => {
                out.stop(Heard(self.stopped), 0)?;
                self.stopped = self.stopped.saturating_add(1);
            }
            Input::Command(Hush) => {}
            other => return ended(other),
        }
        Ok(ControlFlow::Continue(()))
    }
}

#[cfg(test)]
mod tests;
