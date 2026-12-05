//! One link's tape on replay, with no socket and no clock: what the session
//! may send next, which entry may be delivered next, and what was played.

use std::path::PathBuf;

use serde_json::Value;

use super::{Dir, Entry, LinkRules, Message};
use crate::http::{CassetteError, LinkEntry, body_preview};
use crate::scrub::{Scrubber, canonical_json};

/// What the session handed to the taped socket.
pub(crate) enum Sent {
    Text(String),
    Close(Option<(u16, String)>),
    /// A frame of a kind no tape holds, by that kind.
    Other(&'static str),
}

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
    pub(crate) path: PathBuf,
    pub(crate) interaction: usize,
    tape: Vec<Entry>,
    /// Each `text` entry as canonical JSON, when it is JSON.
    json: Vec<Option<Value>>,
    rules: LinkRules,
    scrubber: Scrubber,
    /// The entries before it that are `up` were matched.
    sent: usize,
    /// The `down` entries before it are readable.
    released: usize,
    /// The `down` entries before it were read.
    taken: usize,
}

impl Player {
    pub(crate) fn new(
        (path, interaction): (PathBuf, usize),
        tape: Vec<Entry>,
        rules: LinkRules,
        scrubber: Scrubber,
    ) -> Self {
        let json = tape
            .iter()
            .map(|entry| canonical_json(entry.text.as_deref()?));
        Self {
            json: json.collect(),
            path,
            interaction,
            tape,
            rules,
            scrubber,
            sent: 0,
            released: 0,
            taken: 0,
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
        (from..self.tape.len()).find(|index| self.tape.get(*index).is_some_and(|e| e.dir == dir))
    }

    /// Whether the `up` entry is a cause of what follows it: a close always
    /// is, and a message when the rules mark it.
    fn causes(&self, entry: usize) -> bool {
        let json = self.json.get(entry).and_then(Option::as_ref);
        let marked = json.is_some_and(|json| self.rules.causes.iter().any(|like| like.is(json)));
        marked
            || self
                .tape
                .get(entry)
                .is_some_and(|entry| entry.close.is_some())
    }

    /// R1 and R6: the session hands over its next message. It is the next
    /// `up` entry, every earlier `down` entry that entry needs was read, and
    /// its content is the recorded one, or the send fails.
    pub(crate) fn send(&mut self, sent: Sent) -> Result<(), CassetteError> {
        let path = self.path.clone();
        let kind = match &sent {
            Sent::Text(_) => "text",
            Sent::Close(_) => "close",
            Sent::Other(kind) => kind,
        };
        let next = self.next(Dir::Up, self.sent);
        let recorded = next.and_then(|next| self.tape.get(next));
        let Some((at, recorded)) = next.zip(recorded).filter(|(_, entry)| entry.kind() == kind)
        else {
            let (interaction, next) = (self.interaction, next.map(|next| self.place(next)));
            return Err(CassetteError::LinkUnexpected {
                path,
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
            return Err(CassetteError::LinkEarly {
                path,
                at,
                needs,
                gap_us,
            });
        }
        let differs = match sent {
            Sent::Other(_) => None,
            Sent::Close(close) => {
                // Held as the recorder held it, by the same rule, then compared.
                let status = close
                    .as_ref()
                    .map(|(code, reason)| (*code, reason.as_str()));
                let held = (self.rules.classify)(Dir::Up, &Message::Close(status))
                    .map(|layout| super::held_close(layout, &mut self.scrubber, status));
                let recorded = recorded.close.as_ref();
                (held.as_ref().ok() != recorded)
                    .then(|| (String::new(), format!("{recorded:?}"), format!("{held:?}")))
            }
            Sent::Text(text) => {
                // Scrubbed as the recording was when written, then compared.
                let sent = super::scrubbed(&mut self.scrubber, &text);
                let recorded = recorded.text.clone().unwrap_or_default();
                // A duplicate key has no canonical form, and is never compared as text.
                // Text that is not JSON is `None`, and equals only the same text.
                let json = |text: &str| match crate::scrub::decode_json(text) {
                    Ok(value) => Ok(Some(rig_core::json_utils::canonical(value))),
                    Err(crate::scrub::JsonFailure::DuplicateKey) => Err(()),
                    Err(crate::scrub::JsonFailure::Invalid) => Ok(None),
                };
                match (json(&recorded), json(&sent)) {
                    (Ok(Some(recorded)), Ok(Some(sent))) => {
                        difference(&recorded, &sent, String::new())
                    }
                    (Ok(None), Ok(None)) if recorded == sent => None,
                    (Ok(_), Ok(_)) => Some((String::new(), recorded, sent)),
                    _ => Some((
                        String::new(),
                        recorded,
                        "a message with a duplicate key".into(),
                    )),
                }
            }
        };
        if let Some((pointer, recorded, sent)) = differs {
            let (at, recorded, sent) =
                (self.place(at), body_preview(&recorded), body_preview(&sent));
            return Err(CassetteError::LinkMismatch {
                path,
                at,
                pointer,
                recorded,
                sent,
            });
        }
        self.sent = at.saturating_add(1);
        Ok(())
    }

    /// R2 and R3: the next `down` entry in tape order, once every `up` entry
    /// before it that is a cause was matched.
    pub(crate) fn due(&self) -> Due {
        let Some(waits) = self.next(Dir::Down, self.released) else {
            return Due::Done;
        };
        let unsent = (self.sent..waits).filter(|index| self.next(Dir::Up, *index) == Some(*index));
        match unsent.into_iter().find(|index| self.causes(*index)) {
            Some(by) => Due::Blocked { waits, by },
            None => Due::At(waits, self.tape.get(waits).map_or(0, |entry| entry.us)),
        }
    }

    /// Make the entry that is due readable.
    pub(crate) fn release(&mut self) {
        if let Due::At(entry, _) = self.due() {
            self.released = entry.saturating_add(1);
        }
    }

    /// Read the next readable `down` entry. `Ok(None)` is the stream's end,
    /// after the last one; `Err` is an entry that was not released yet.
    pub(crate) fn take(&mut self) -> Result<Option<Entry>, ()> {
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

/// The JSON pointer of the first difference between two values, with both sides there.
fn difference(recorded: &Value, sent: &Value, at: String) -> Option<(String, String, String)> {
    match (recorded, sent) {
        (Value::Object(left), Value::Object(right)) => {
            let keys = left
                .keys()
                .chain(right.keys().filter(|key| !left.contains_key(*key)));
            keys.into_iter().find_map(|key| {
                let at = format!("{at}/{}", key.replace('~', "~0").replace('/', "~1"));
                let (left, right) = (left.get(key), right.get(key));
                match (left, right) {
                    (Some(left), Some(right)) => difference(left, right, at),
                    _ => Some((at, absent(left), absent(right))),
                }
            })
        }
        (Value::Array(left), Value::Array(right)) => {
            (0..left.len().max(right.len())).find_map(|index| {
                let at = format!("{at}/{index}");
                match (left.get(index), right.get(index)) {
                    (Some(left), Some(right)) => difference(left, right, at),
                    (left, right) => Some((at, absent(left), absent(right))),
                }
            })
        }
        _ => (recorded != sent).then(|| (at, recorded.to_string(), sent.to_string())),
    }
}

fn absent(value: Option<&Value>) -> String {
    value.map_or_else(|| "<absent>".to_owned(), Value::to_string)
}
