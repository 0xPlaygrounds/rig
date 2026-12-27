//! One connection: who has the floor, and what its model is known to have read.

use std::time::Duration;

use crate::live::Floor;

/// How long after a result was sent the model may still say what it began before. Measured on
/// Gemini Live: up to 161 ms, 12 calls.
pub(super) const UNDER_WAY: Duration = Duration::from_millis(300);

/// How late a provider may report that the person speaks, with the way there and back.
/// Measured on Gemini Live: up to 282 ms, and nothing sent in that gap was told, 0 of 16.
pub(super) const REPORTED_LATE: Duration = Duration::from_millis(500);

#[derive(Debug, Default)]
pub(super) struct Link {
    /// Counts connections, over restarts too.
    pub(super) number: u32,
    pub(super) ready: bool,
    /// What its model has to know of earlier calls was handed out.
    pub(super) informed: bool,
    pub(super) floor: Floor,
    /// The provider said once that the person stopped.
    pub(super) reports_stops: bool,
    /// Whether the model sounded, and said a word, since the person last began or stopped.
    pub(super) sounds: bool,
    pub(super) words: bool,
    /// Nobody answered the person in time. The next reply may still be the answer to them, and
    /// what was sent before it a part of their question.
    pub(super) gave_up: bool,
    /// The reply in the making.
    pub(super) reply: Option<u64>,
    /// The reply that answers the person.
    pub(super) answers: Option<u64>,
    /// The steps whose end that reply has read.
    pub(super) read: Vec<u64>,
    /// When the person last began to speak.
    pub(super) spoke_at: Duration,
    /// When the model last called a tool.
    pub(super) called_at: Option<Duration>,
}

impl Link {
    pub(super) fn speaks(&mut self, now: Duration, stop_follows: bool) {
        match stop_follows {
            true => self.floor.speaks(now),
            false => self.floor.stopped(now),
        }
        (self.spoke_at, self.answers, self.gave_up) = (now, None, false);
        (self.sounds, self.words) = (false, false);
    }

    pub(super) fn stops(&mut self, now: Duration) {
        self.reports_stops = true;
        (self.sounds, self.words) = (false, false);
        // The stop may be told after what the model made of it: that is no call from before.
        let answers = |called: &Duration| {
            *called > self.spoke_at + REPORTED_LATE && *called + REPORTED_LATE >= now
        };
        match self.called_at.filter(answers) {
            Some(_) => self.floor.clear(),
            None => self.floor.stopped(now),
        }
    }

    /// The model called a tool: it heard all that was said to it.
    pub(super) fn calls(&mut self, now: Duration) {
        (self.called_at, self.gave_up) = (Some(now), false);
        self.floor.calls();
    }

    pub(super) fn begins(&mut self, now: Duration, reply: u64, read: Vec<u64>) {
        self.reply = Some(reply);
        self.read = read;
        if !self.reports_stops && !self.floor.is_free() {
            // Some providers say only that they were interrupted. A reply is the answer.
            self.floor.stopped(now);
        }
    }

    pub(super) fn says(&mut self, reply: u64) {
        // A transcript may still come once its reply is over.
        if self.floor.is_asked() && self.reply == Some(reply) {
            self.floor.answers();
            self.answers = Some(reply);
        }
    }

    /// Only the reply that answers the person leaves them the floor free.
    pub(super) fn ends(&mut self, reply: u64) {
        if self.answers.take_if(|answers| *answers == reply).is_some() {
            self.floor.said();
        }
    }

    /// Whether the model is about to say or do something for the person. One that is connected
    /// again may go on with what they asked for.
    pub(super) fn is_answering(&self) -> bool {
        !self.ready && self.number > 1 || self.reply.is_some() || !self.floor.is_free()
    }
}
