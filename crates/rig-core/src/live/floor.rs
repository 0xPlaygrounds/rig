//! Who has the floor of a call, on a wire that tells when the person speaks.

use std::time::Duration;

/// How long the model may take to answer the person once they stopped. A cough gets
/// no answer. A guess.
const UNANSWERED: Duration = Duration::from_secs(5);

/// How long they may speak, in case their stop is never told. A guess.
const UNSTOPPED: Duration = Duration::from_secs(120);

/// What the person said that the model has not answered yet.
///
/// A tool's result given meanwhile is heard over the person, or taken for a part of
/// what they said and never told: it waits until the floor is free.
#[derive(Debug, Default)]
pub(crate) struct Floor(Option<Turn>);

#[derive(Clone, Copy, Debug)]
enum Turn {
    /// The person speaks. It is taken to be over at this time.
    Spoken(Duration),
    /// They stopped, and nothing answers yet. Nothing will from this time on.
    Asked(Duration),
    /// The model answers.
    Answered,
}

impl Floor {
    /// The person began to speak at `now`.
    pub(crate) fn speaks(&mut self, now: Duration) {
        self.0 = Some(Turn::Spoken(now.saturating_add(UNSTOPPED)));
    }

    /// They stopped at `now`.
    pub(crate) fn stopped(&mut self, now: Duration) {
        self.0 = Some(Turn::Asked(now.saturating_add(UNANSWERED)));
    }

    /// The model began to speak: it answers them, unless they speak on.
    pub(crate) fn answers(&mut self) {
        if matches!(self.0, Some(Turn::Asked(_))) {
            self.0 = Some(Turn::Answered);
        }
    }

    /// The model said what it had to say.
    pub(crate) fn said(&mut self) {
        self.0.take_if(|turn| matches!(turn, Turn::Answered));
    }

    /// What the model said till `now` was not for them: nothing answers yet, unless they
    /// speak on.
    pub(crate) fn unanswered(&mut self, now: Duration) {
        if !matches!(self.0, Some(Turn::Spoken(_))) {
            self.stopped(now);
        }
    }

    /// The model called a tool. It heard all that was said to it, and waits for this side,
    /// unless they speak on.
    pub(crate) fn calls(&mut self) {
        self.0.take_if(|turn| !matches!(turn, Turn::Spoken(_)));
    }

    /// Nobody waits for the model.
    pub(crate) fn clear(&mut self) {
        self.0 = None;
    }

    /// Whether nothing the person said is unanswered.
    pub(crate) fn is_free(&self) -> bool {
        self.0.is_none()
    }

    /// Whether they stopped, and nothing answers yet.
    pub(crate) fn is_asked(&self) -> bool {
        matches!(self.0, Some(Turn::Asked(_)))
    }

    /// When the wait for the person or the model is over, whatever comes.
    pub(crate) fn until(&self) -> Option<Duration> {
        match self.0? {
            Turn::Spoken(until) | Turn::Asked(until) => Some(until),
            Turn::Answered => None,
        }
    }
}
