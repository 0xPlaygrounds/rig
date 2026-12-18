//! A fuzzy picker over a snapshot. The items and their order are fixed when
//! it opens, so "the second one" means what the user saw; an owner's picker
//! stays bound to the id and revision it showed.

use super::draft::DraftId;
use super::link::SessionId;
use super::panes::Buffer;
use super::prompt::LineInput;

/// What choosing an item means, by stable identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PickKey {
    /// A read-only voice history entry. Never interpreted as a command.
    Utterance(u64),
    /// Focus a session.
    Session(SessionId),
    /// Show an agent.
    Agent {
        /// Its session.
        session: SessionId,
        /// Its id.
        agent: String,
    },
    /// Visit a buffer.
    Buffer(Buffer),
    /// Visit a draft.
    Draft(DraftId),
    /// Run a client operation (`owner: false`) or an owner's command, by name.
    Command {
        /// Its name.
        name: String,
        /// Whether the owner runs it.
        owner: bool,
    },
    /// A typed operation in the catalog as it was when this picker opened.
    Operation {
        binding: super::prompt::Binding,
        address: String,
    },
    /// An owner picker's item, by its position in the owner's list.
    Owner(usize),
}

/// One choice.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PickItem {
    /// Its identity.
    pub key: PickKey,
    /// What it shows.
    pub label: String,
    /// What is shown beside it.
    pub detail: Option<String>,
    /// Whether it is ticked.
    pub checked: bool,
    /// The item (by index in `items`) it sits under.
    pub parent: Option<usize>,
}

/// Where a picker came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PickSource {
    /// The window's own.
    Client,
    /// An owner's, as seen.
    Owner {
        /// The session.
        session: SessionId,
        /// The picker's id.
        picker: String,
        /// The revision shown.
        revision: u64,
    },
}

/// An open picker.
#[derive(Clone, Debug)]
pub struct Picker {
    /// Identifies this opening, even when the same list is reopened.
    pub(crate) instance: u64,
    /// Where it came from.
    pub source: PickSource,
    /// What is picked.
    pub title: String,
    /// More about it.
    pub body: String,
    /// The snapshot.
    pub items: Vec<PickItem>,
    /// The filter typed.
    pub query: LineInput,
    /// Position in [`Picker::shown`] of the highlighted item.
    pub selected: usize,
    /// Whether several may be ticked.
    pub multiple: bool,
    /// Whether the typed text may be the answer.
    pub free_text: bool,
    /// Whether typed text must be hidden.
    pub secret: bool,
    /// Whether it can only be closed.
    pub closed_only: bool,
}

/// What accepting a picker yields.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Accepted {
    /// A client picker's chosen item.
    Client(PickKey),
    /// An owner pick: positions ticked or chosen, and text typed.
    Owner {
        /// The session.
        session: SessionId,
        /// The picker's id.
        picker: String,
        /// The revision shown.
        revision: u64,
        /// The positions.
        items: Vec<usize>,
        /// The text, where the picker takes it.
        text: Option<String>,
    },
    /// Nothing to accept.
    Nothing,
}

/// Fuzzy subsequence score of `query` in `label`, higher is better; `None`
/// when not every char of `query` occurs in order. Case-insensitive.
pub fn score(query: &str, label: &str) -> Option<i64> {
    if query.is_empty() {
        return Some(0);
    }
    let label: Vec<char> = label.chars().flat_map(char::to_lowercase).collect();
    let mut at = 0usize;
    let mut total = 0i64;
    let mut last: Option<usize> = None;
    for q in query.chars().flat_map(char::to_lowercase) {
        let found = label.iter().skip(at).position(|&c| c == q)? + at;
        let start = found == 0 || label.get(found - 1).is_some_and(|c| !c.is_alphanumeric());
        total += 1;
        if start {
            total += 8;
        }
        match last {
            Some(prev) if prev + 1 == found => total += 5,
            Some(prev) => total -= (found - prev) as i64,
            None => total -= found as i64 / 4,
        }
        last = Some(found);
        at = found + 1;
    }
    Some(total)
}

impl Picker {
    /// A client picker over `items`.
    pub fn client(title: impl Into<String>, items: Vec<PickItem>) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self {
            instance: NEXT.fetch_add(1, Ordering::Relaxed),
            source: PickSource::Client,
            title: title.into(),
            body: String::new(),
            items,
            query: LineInput::default(),
            selected: 0,
            multiple: false,
            free_text: false,
            secret: false,
            closed_only: false,
        }
    }

    /// Indices into `items` that match the query, best first, ties in
    /// snapshot order.
    pub fn shown(&self) -> Vec<usize> {
        if self.secret {
            return (0..self.items.len()).collect();
        }
        let query = self.query.text();
        let mut scored: Vec<(i64, usize)> = self
            .items
            .iter()
            .enumerate()
            .filter_map(|(i, item)| score(query, &item.label).map(|s| (s, i)))
            .collect();
        scored.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        scored.into_iter().map(|(_, i)| i).collect()
    }

    /// Moves the highlight by `by`, clamped.
    pub fn step(&mut self, by: isize) {
        let len = self.shown().len();
        if len == 0 {
            self.selected = 0;
            return;
        }
        self.selected = self.selected.saturating_add_signed(by).min(len - 1);
    }

    /// The query changed: highlight the best match.
    pub fn refilter(&mut self) {
        self.selected = 0;
    }

    /// The highlighted item's index in `items`.
    pub fn current(&self) -> Option<usize> {
        self.shown().get(self.selected).copied()
    }

    /// Ticks or unticks the highlighted item; children of an unticked item
    /// cannot be ticked and are unticked with it.
    pub fn toggle(&mut self) {
        if !self.multiple {
            return;
        }
        let Some(index) = self.current() else {
            return;
        };
        let parent_on = |items: &[PickItem], i: usize| {
            items
                .get(i)
                .and_then(|item| item.parent)
                .is_none_or(|p| items.get(p).is_some_and(|p| p.checked))
        };
        if !parent_on(&self.items, index) {
            return;
        }
        let Some(item) = self.items.get_mut(index) else {
            return;
        };
        item.checked = !item.checked;
        if !item.checked {
            // Untick descendants, to a fixed point.
            loop {
                let mut changed = false;
                for i in 0..self.items.len() {
                    if self.items.get(i).is_some_and(|it| it.checked) && !parent_on(&self.items, i)
                    {
                        if let Some(it) = self.items.get_mut(i) {
                            it.checked = false;
                        }
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
        }
    }

    /// What `Enter` yields.
    pub fn accept(&self) -> Accepted {
        let current = self.current();
        match &self.source {
            PickSource::Client => current
                .and_then(|i| self.items.get(i))
                .map_or(Accepted::Nothing, |item| Accepted::Client(item.key.clone())),
            PickSource::Owner { .. } if self.closed_only => Accepted::Nothing,
            PickSource::Owner {
                session,
                picker,
                revision,
            } => {
                let position = |i: usize| match self.items.get(i).map(|item| &item.key) {
                    Some(PickKey::Owner(p)) => Some(*p),
                    _ => None,
                };
                let items: Vec<usize> = if self.multiple {
                    (0..self.items.len())
                        .filter(|&i| self.items.get(i).is_some_and(|it| it.checked))
                        .filter_map(position)
                        .collect()
                } else {
                    current.and_then(position).into_iter().collect()
                };
                let typed = self.query.text();
                let text =
                    (self.free_text && !typed.is_empty() && (items.is_empty() || self.secret))
                        .then(|| typed.to_owned());
                if items.is_empty() && text.is_none() {
                    return Accepted::Nothing;
                }
                Accepted::Owner {
                    session: session.clone(),
                    picker: picker.clone(),
                    revision: *revision,
                    items,
                    text,
                }
            }
        }
    }
}
