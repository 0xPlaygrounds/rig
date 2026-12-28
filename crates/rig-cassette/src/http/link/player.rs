//! One link's tape on replay, with no socket and no clock: what the session
//! may send next, which entry may be delivered next, and what was played.

use std::sync::Mutex;

use rig_core::ws_client::Frame;
use serde_json::Value;

use super::{Dir, Entry, LinkRules, What, capture};
use crate::http::{LinkEntry, LinkFault};
use crate::scrub::{Scrubber, canonical_json, decode_json};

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

/// Replay facts computed once per entry, in tape order.
struct Cue {
    json: Option<Value>,
    /// First causal send at or after this entry, or the tape's length.
    cause: usize,
}

/// The replay of one tape.
pub(crate) struct Player {
    interaction: usize,
    tape: Vec<Entry>,
    cues: Vec<Cue>,
    rules: LinkRules,
    /// What the dial named, and what was sent since.
    scrubber: Mutex<Scrubber>,
    /// The entries before it that are `up` were matched.
    sent: usize,
    /// The `down` entries before it are readable.
    released: usize,
    /// The `down` entries before it were read.
    taken: usize,
    /// Stopped delivering entries (e.g. a timed-out dial).
    cancelled: bool,
}

impl Player {
    pub(crate) fn new(
        interaction: usize,
        mut tape: Vec<Entry>,
        rules: LinkRules,
        scrubber: Scrubber,
    ) -> Self {
        let mut cause = tape.len();
        let mut cues = Vec::with_capacity(tape.len());
        for (at, entry) in tape.iter_mut().enumerate().rev() {
            // The order of a send's media fields is not part of its identity.
            if entry.dir == Dir::Up
                && let What::Text { media, .. } = &mut entry.what
            {
                media.sort_by(|a, b| a.at.cmp(&b.at));
            }
            let json = entry.text().and_then(canonical_json);
            let marked = json
                .as_ref()
                .is_some_and(|json| rules.causes.iter().any(|like| like.is(json)));
            if entry.dir == Dir::Up && (marked || entry.kind() == "close") {
                cause = at;
            }
            cues.push(Cue { json, cause });
        }
        cues.reverse();
        Self {
            cues,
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
        let json = self.cues.get(at).and_then(|cue| cue.json.as_ref());
        for (send, event) in self.rules.needs {
            if !json.is_some_and(|json| send.is(json)) {
                continue;
            }
            for index in (self.taken..at).rev() {
                if let Some(entry) = self.tape.get(index)
                    && entry.dir == Dir::Down
                    && let Some(value) = self.cues.get(index).and_then(|cue| cue.json.as_ref())
                    && event.is(value)
                {
                    let gap_us = recorded.us.saturating_sub(entry.us);
                    let (at, needs) = (self.place(at), self.place(index));
                    return Err(LinkFault::Early { at, needs, gap_us });
                }
            }
        }
        // Held by the recorder's own function, then compared. A send it refuses
        // is held by no tape, and differs from any entry.
        let sent = capture(&self.rules, (&self.scrubber, None), Dir::Up, frame);
        let differs = match (sent, &recorded.what) {
            (
                Ok(Some(What::Text {
                    text, mut media, ..
                })),
                What::Text {
                    text: recorded,
                    media: held,
                    ..
                },
            ) => match (json, decode_json(&text).ok()) {
                (Some(recorded), Some(sent)) => {
                    difference(recorded, &sent, String::new()).or_else(|| {
                        media.sort_by(|a, b| a.at.cmp(&b.at));
                        (*held != media).then(|| "/media".to_owned())
                    })
                }
                // Text that is no document equals only the same text.
                (None, None) if *recorded == text => None,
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
        match self.cues.get(self.sent).map(|cue| cue.cause) {
            Some(by) if by < waits => Due::Blocked { waits, by },
            _ => Due::At(waits, self.tape.get(waits).map_or(0, |entry| entry.us)),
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
    pub(crate) fn take(&mut self) -> Result<Option<(usize, &What)>, ()> {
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
        Ok(self.tape.get(next).map(|entry| (next, &entry.what)))
    }

    /// R4: the entries not played, `up` ones not matched and `down` ones not read.
    pub(crate) fn unplayed(&self) -> impl Iterator<Item = LinkEntry> {
        let unplayed = self
            .tape
            .iter()
            .enumerate()
            .filter(move |(index, entry)| match entry.dir {
                Dir::Up => *index >= self.sent,
                Dir::Down => *index >= self.taken,
            });
        unplayed.map(move |(index, _)| self.place(index))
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
