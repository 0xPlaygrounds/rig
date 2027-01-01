//! Sound between a [`Companion`](crate::Companion) and a loudspeaker that
//! does not always take more.
//!
//! ```
//! use rig_node_companion::Playback;
//!
//! let mut playback = Playback::default();
//! // Give it every effect, and offer what waits whenever the speaker has room.
//! playback.pump(|_epoch, _samples| false);
//! assert_eq!(playback.waiting(), 0);
//! ```

use std::collections::VecDeque;

use crate::{Effect, Epoch};

/// What was not played yet, in order.
#[derive(Debug, Default)]
pub struct Playback {
    queue: VecDeque<(Epoch, Vec<i16>)>,
}

impl Playback {
    /// Follows `effect`: sound waits, and silence drops all that waits. The
    /// caller also empties what the device itself still holds on silence.
    pub fn follow(&mut self, effect: &Effect) {
        match effect {
            Effect::Play { epoch, samples } => self.queue.push_back((*epoch, samples.clone())),
            Effect::Silence(_) => self.queue.clear(),
            _ => {}
        }
    }

    /// Offers what waits to `play`, which says whether it took the whole piece.
    /// A piece that was not taken is offered again next time, and one that was
    /// taken never is.
    pub fn pump(&mut self, mut play: impl FnMut(Epoch, &[i16]) -> bool) {
        while let Some((epoch, samples)) = self.queue.front() {
            if !play(*epoch, samples) {
                return;
            }
            self.queue.pop_front();
        }
    }

    /// How many samples wait. A caller that stops reading from the provider
    /// while there are many keeps this bounded.
    pub fn waiting(&self) -> usize {
        self.queue.iter().map(|(_, samples)| samples.len()).sum()
    }
}
