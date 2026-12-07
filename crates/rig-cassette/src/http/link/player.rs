//! One link's tape on replay, with no socket and no clock: what the session
//! may send next, which entry may be delivered next, and what was played.

use std::sync::Mutex;

use rig_core::ws_client::Frame;
use serde_json::Value;

use super::{Dir, Entry, LinkRules, What, capture};
use crate::http::{LinkEntry, LinkFault};
use crate::scrub::{Scrubber, canonical_json};

#[cfg(test)]
thread_local!(pub(crate) static STEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) });

/// What the tape can deliver next.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Due {
    /// Entry `.0`, recorded at `.1` microseconds.
    At(usize, u64),
    /// Entry `waits` is held until the send recorded at entry `by` is made.
    Blocked { waits: usize, by: usize },
    /// Every `down` entry was released.
    Done,
}

/// The replay of one tape.
pub(crate) struct Player {
    interaction: usize,
    tape: Vec<Entry>,
    /// Each `text` entry as canonical JSON, when it is JSON.
    json: Vec<Option<Value>>,
    /// For each entry, the first `up` entry at or after it that is a cause
    /// of what follows it: a close always is, and a message the rules mark.
    cause: Vec<usize>,
    rules: LinkRules,
    /// What the dial named, and what was sent since.
    scrubber: Mutex<Scrubber>,
    /// The entries before it that are `up` were matched.
    sent: usize,
    /// The `down` entries before it are readable.
    released: usize,
    /// The `down` entries before it were read.
    pub(crate) taken: usize,
    /// Stopped delivering entries (e.g. a timed-out dial).
    cancelled: bool,
}

impl Player {
    pub(crate) fn new(
        interaction: usize,
        tape: Vec<Entry>,
        rules: LinkRules,
        scrubber: Scrubber,
    ) -> Self {
        let json = tape.iter().map(|entry| canonical_json(entry.text()?));
        let json: Vec<Option<Value>> = json.collect();
        let mut next = tape.len();
        let mut cause = Vec::from_iter(tape.iter().zip(&json).enumerate().rev().map(
            |(at, (entry, json))| {
                let json = json.as_ref();
                let marked = json.is_some_and(|json| rules.causes.iter().any(|like| like.is(json)));
                if entry.dir == Dir::Up && (marked || entry.kind() == "close") {
                    next = at;
                }
                next
            },
        ));
        cause.reverse();
        Self {
            json,
            cause,
            interaction,
            tape,
            rules,
            scrubber: scrubber.into(),
            sent: 0,
            released: 0,
            taken: 0,
            cancelled: false,
        }
    }

    pub(crate) fn place(&self, entry: usize) -> LinkEntry {
        let recorded = self.tape.get(entry);
        LinkEntry {
            interaction: self.interaction,
            entry,
            dir: recorded.map_or("up", |entry| entry.dir.name()),
            kind: recorded.map_or("none", Entry::kind),
        }
    }

    /// The first entry at or after `from` that goes `dir`.
    fn next(&self, dir: Dir, from: usize) -> Option<usize> {
        (from..self.tape.len()).find(|index| {
            #[cfg(test)]
            STEPS.set(STEPS.get() + 1);
            self.tape.get(*index).is_some_and(|e| e.dir == dir)
        })
    }

    /// R1 and R6: the session hands over its next message. It is the next
    /// `up` entry, every earlier `down` entry that entry needs was read, and
    /// its content is the recorded one, or the send fails.
    pub(crate) fn send(&mut self, frame: &Frame) -> Result<(), LinkFault> {
        let kind = super::kind(frame);
        let next = self.next(Dir::Up, self.sent);
        let recorded = next.and_then(|next| self.tape.get(next));
        let Some((at, recorded)) = next.zip(recorded).filter(|(_, entry)| entry.kind() == kind)
        else {
            let (interaction, next) = (self.interaction, next.map(|next| self.place(next)));
            return Err(LinkFault::Unexpected {
                interaction,
                sent: kind,
                next,
            });
        };
        let needed = self.json.get(at).and_then(Option::as_ref).and_then(|json| {
            let pairs = self.rules.needs.iter().filter(|(send, _)| send.is(json));
            pairs
                .filter_map(|(_, event)| {
                    let like = |index: &usize| {
                        let json = self.json.get(*index).and_then(Option::as_ref);
                        self.tape
                            .get(*index)
                            .is_some_and(|entry| entry.dir == Dir::Down)
                            && json.is_some_and(|json| event.is(json))
                    };
                    (0..at).rev().find(like)
                })
                .find(|needed| *needed >= self.taken)
        });
        if let Some(needed) = needed {
            let gap_us = recorded
                .us
                .saturating_sub(self.tape.get(needed).map_or(0, |e| e.us));
            let (at, needs) = (self.place(at), self.place(needed));
            return Err(LinkFault::Early { at, needs, gap_us });
        }
        // Held by the recorder's own function, then compared. A send it refuses
        // is held by no tape, and differs from any entry.
        let sent = capture(&self.rules, (&self.scrubber, None), Dir::Up, frame);
        let differs = match (sent, &recorded.what) {
            (
                Ok(Some(What::Text { text, media, .. })),
                What::Text {
                    text: recorded,
                    media: held,
                    ..
                },
            ) => match (self.json.get(at), canonical_json(&text)) {
                (Some(Some(recorded)), Some(sent)) => {
                    let text = difference(recorded, &sent, String::new());
                    // A message's keys have no order: its media are compared by place.
                    let placed = |media: &[super::Media]| -> Vec<super::Media> {
                        let mut placed = media.to_vec();
                        placed.sort_by(|one, other| one.at.cmp(&other.at));
                        placed
                    };
                    let media = placed(held) != placed(&media);
                    text.or_else(|| media.then(|| "/media".to_owned()))
                }
                // Text that is no document equals only the same text.
                (Some(None), None) if *recorded == text => None,
                _ => Some(String::new()),
            },
            (Ok(Some(sent)), recorded) => (sent != *recorded).then(String::new),
            (Ok(None) | Err(_), _) => Some(String::new()),
        };
        if let Some(pointer) = differs {
            let at = self.place(at);
            return Err(LinkFault::Mismatch { at, pointer });
        }
        self.sent = at.saturating_add(1);
        Ok(())
    }

    /// R2 and R3: the next `down` entry in tape order, once every `up` entry
    /// before it that is a cause was matched.
    pub(crate) fn due(&self) -> Due {
        if self.cancelled {
            return Due::Done;
        }
        let Some(waits) = self.next(Dir::Down, self.released) else {
            return Due::Done;
        };
        match self.cause.get(self.sent).filter(|by| **by < waits) {
            Some(by) => Due::Blocked { waits, by: *by },
            None => Due::At(waits, self.tape.get(waits).map_or(0, |entry| entry.us)),
        }
    }

    /// Make the entry that is due readable.
    pub(crate) fn release(&mut self) {
        if let Due::At(entry, _) = self.due() {
            self.released = entry.saturating_add(1);
        }
    }

    /// Stop delivering entries (e.g. a timed-out dial) while keeping all
    /// untaken entries visible to [`Self::unplayed`].
    pub(crate) fn cancel(&mut self) {
        self.cancelled = true;
    }

    /// Read the next readable `down` entry. `Ok(None)` is the stream's end,
    /// after the last one; `Err` is an entry that was not released yet.
    pub(crate) fn take(&mut self) -> Result<Option<Entry>, ()> {
        if self.cancelled {
            return Err(());
        }
        let Some(next) = self.next(Dir::Down, self.taken) else {
            return Ok(None);
        };
        if next >= self.released {
            return Err(());
        }
        self.taken = next.saturating_add(1);
        Ok(self.tape.get(next).cloned())
    }

    /// R4: the entries not played, `up` ones not matched and `down` ones not read.
    pub(crate) fn unplayed(&self) -> Vec<LinkEntry> {
        let played = |index: &usize| match self.tape.get(*index).map(|entry| entry.dir) {
            Some(Dir::Up) => *index < self.sent,
            _ => *index < self.taken,
        };
        let unplayed = (0..self.tape.len()).filter(|index| !played(index));
        unplayed.map(|index| self.place(index)).collect()
    }
}

/// The JSON pointer of the first difference between two values. Its steps
/// are the recording's keys and list indexes only: a key only the session
/// sent is a difference at the object that holds it, and no value is given.
fn difference(recorded: &Value, sent: &Value, at: String) -> Option<String> {
    match (recorded, sent) {
        (Value::Object(left), Value::Object(right)) => {
            let differs = left.iter().find_map(|(key, left)| {
                let at = format!("{at}/{}", key.replace('~', "~0").replace('/', "~1"));
                match right.get(key) {
                    Some(right) => difference(left, right, at),
                    None => Some(at),
                }
            });
            differs.or_else(|| (left.len() != right.len()).then_some(at))
        }
        (Value::Array(left), Value::Array(right)) => {
            let mut both = left.iter().zip(right).enumerate();
            let differs = both.find_map(|(index, (left, right))| {
                difference(left, right, format!("{at}/{index}"))
            });
            differs.or_else(|| (left.len() != right.len()).then_some(at))
        }
        _ => (recorded != sent).then_some(at),
    }
}
