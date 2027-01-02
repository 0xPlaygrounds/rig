//! What a person wrote to agents, and whom they look at. This is the only copy of
//! it. Whoever holds it saves it before telling anybody that something was taken.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::{Message, Sending};
use crate::Cursor;

/// For how long after Enter a message goes out by itself, in milliseconds. Later
/// nobody may be there who still wants it.
pub(super) const MINUTE: u64 = 60_000;

/// All of it, by the key of the agent.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Desk {
    /// The agent in sight.
    pub(super) shown: Option<String>,
    pub(super) all: BTreeMap<String, Letters>,
    /// The page that the person uses, and the last number of it that was taken.
    stream: String,
    last: u64,
}

/// What is for one agent.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub(super) struct Letters {
    /// The name of the agent, for when it is gone.
    pub name: String,
    pub draft: String,
    /// The file tray lives only in the current page.
    #[serde(skip)]
    pub files: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub answer: Option<super::AnswerDraft>,
    /// Where the caret is in it, if it is not at the end.
    pub caret: Option<usize>,
    /// Where the person reads.
    pub place: String,
    /// The messages, in the order of Enter.
    pub out: Vec<Out>,
}

/// A message.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Out {
    pub id: String,
    pub text: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attached: Vec<String>,
    pub queue: bool,
    /// When the person wanted it to go, by the clock on the wall.
    pub entered: u64,
    /// Whether a try may have arrived. It is so from before the first one leaves.
    pub tried: bool,
    pub why: Option<String>,
    /// How it ended, if it did.
    pub end: Option<End>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) enum End {
    /// It did not happen.
    Refused,
    /// The agent has it. Its rows have it from here on.
    Arrived(Cursor),
}

impl Desk {
    /// Whether `number` of the page `stream` is new. It counts as taken then.
    pub(super) fn takes(&mut self, stream: &str, number: u64) -> bool {
        if self.stream != stream {
            for letters in self.all.values_mut() {
                letters.files = 0;
            }
            (self.stream, self.last) = (stream.to_owned(), 0);
        }
        let is_new = number > self.last;
        self.last = self.last.max(number);
        is_new
    }

    /// The one message for the agent `key` that can be on its way: the oldest that
    /// did not end.
    pub(super) fn head(&mut self, key: &str) -> Option<&mut Out> {
        let mut out = self.all.get_mut(key)?.out.iter_mut();
        out.find(|out| out.end.is_none())
    }

    pub(super) fn find(&mut self, key: &str, id: &str) -> Option<&mut Out> {
        let mut out = self.all.get_mut(key)?.out.iter_mut();
        out.find(|out| out.id == id)
    }

    /// Whether a message can go out by itself at `now`.
    pub(super) fn waits(&self, now: u64) -> bool {
        self.all.values().any(|letters| {
            let mut out = letters.out.iter();
            let head = out.find(|out| out.end.is_none());
            head.is_some_and(|out| !out.is_late(now))
        })
    }
}

impl Letters {
    pub fn has_words(&self) -> bool {
        !self.draft.is_empty() || self.answer.is_some() || !self.out.is_empty()
    }

    /// The agent is not there. Nothing of this goes to anybody by itself any more.
    pub fn lose(&mut self) {
        for out in &mut self.out {
            let why = match (&out.end, out.tried) {
                (Some(End::Refused), _) => continue,
                (Some(End::Arrived(_)), _) => "the agent is not there any more",
                (None, true) => {
                    out.entered = 0;
                    "it may have arrived, and the agent is not there now"
                }
                (None, false) => {
                    out.end = Some(End::Refused);
                    "not sent, as the agent is not there"
                }
            };
            out.why = Some(why.to_owned());
        }
    }

    /// What the person is told of the messages at `now`. `under` is the one on its
    /// way, and whether it was tried before. `far` says why the agent cannot be
    /// reached, and `gone` that it will not be.
    pub fn told(
        &self,
        now: u64,
        under: Option<(&str, bool)>,
        far: Option<&str>,
        gone: bool,
    ) -> Vec<Message> {
        let head = self.out.iter().find(|out| out.end.is_none());
        let head = head.map(|out| out.id.as_str());
        let told = self.out.iter().map(|out| {
            let first = head == Some(out.id.as_str());
            let under = under.filter(|(id, _)| *id == out.id);
            let (state, why) = match (&out.end, under) {
                (Some(End::Refused), _) => (Sending::Refused, None),
                (Some(End::Arrived(_)), _) => (Sending::Arrived, None),
                _ if !first => (Sending::Waits, Some("for the one before it")),
                (_, Some((_, false))) if !gone => (Sending::Sending, None),
                _ if out.tried => (Sending::Unknown, Some("it may have arrived")),
                _ if out.is_late(now) => (Sending::Asks, Some("not sent within a minute")),
                _ => (Sending::Waits, far),
            };
            let can = matches!(state, Sending::Unknown | Sending::Asks);
            Message {
                id: out.id.clone(),
                text: out.text.clone(),
                state,
                why: out.why.clone().or_else(|| why.map(str::to_owned)),
                sends: can && under.is_none() && !gone,
            }
        });
        told.collect()
    }
}

impl Out {
    pub fn is_late(&self, now: u64) -> bool {
        now.saturating_sub(self.entered) > MINUTE
    }
}
