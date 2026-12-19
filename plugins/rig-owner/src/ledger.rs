//! What became of each request, so a repeated one is answered and never
//! carried out twice.

use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasher, RandomState};
use std::sync::Arc;

use crate::wire::{Op, Outcome, Status};

/// The most outcomes kept whole. Older final ones keep only that their
/// request was made.
const KEPT: usize = 512;
/// The most requests remembered. Past it new ones are refused, as a repeat
/// of a forgotten one could not be told.
const REMEMBERED: usize = 65_536;

/// A request of a client.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Key {
    pub(crate) client: Arc<str>,
    pub(crate) id: Arc<str>,
}

/// What [`Ledger::admit`] says of a request.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Admission {
    /// It is new, and now accepted: carry it out.
    New,
    /// It was made before, and stands so.
    Known(Box<Outcome>),
    /// Its id was used for another operation.
    Conflict,
    /// No more requests are remembered.
    Full,
}

struct Record {
    /// A hash of the operation, which may hold a secret, so it is not kept.
    op: u64,
    /// `None` once only the request's identity is kept.
    outcome: Option<Outcome>,
    /// The ledger's revision when it last changed.
    changed: u64,
}

#[derive(Default)]
pub(crate) struct Ledger {
    hasher: RandomState,
    records: HashMap<Key, Record>,
    /// The requests whose outcomes are kept, oldest first.
    kept: VecDeque<Key>,
    revision: u64,
}

impl Ledger {
    /// Accepts the request `key` for `op`, unless it was made before.
    pub(crate) fn admit(&mut self, key: &Key, op: &Op) -> Admission {
        let op = self.hasher.hash_one(op);
        if let Some(record) = self.records.get(key) {
            return match record.op == op {
                true => Admission::Known(Box::new(self.outcome(key))),
                false => Admission::Conflict,
            };
        }
        if self.records.len() >= REMEMBERED {
            return Admission::Full;
        }
        self.revision += 1;
        let record = Record {
            op,
            outcome: Some(outcome(key, Status::Accepted, None)),
            changed: self.revision,
        };
        self.records.insert(key.clone(), record);
        self.kept.push_back(key.clone());
        self.trim();
        Admission::New
    }

    /// Edits the outcome of `key`, unless it is final.
    pub(crate) fn update(&mut self, key: &Key, edit: impl FnOnce(&mut Outcome)) {
        let Some(record) = self.records.get_mut(key) else {
            return;
        };
        if let Some(outcome) = &mut record.outcome
            && !outcome.status.is_final()
        {
            edit(outcome);
            self.revision += 1;
            record.changed = self.revision;
        }
    }

    /// Where the request `key` stands.
    pub(crate) fn outcome(&self, key: &Key) -> Outcome {
        let record = self.records.get(key);
        match record.map(|record| &record.outcome) {
            Some(Some(outcome)) => outcome.clone(),
            Some(None) => outcome(key, Status::Unknown, Some("its outcome is no longer kept")),
            None => outcome(key, Status::Unknown, Some("this owner has no such request")),
        }
    }

    /// The outcomes of `client` that changed after `revision`, oldest
    /// request first, and the revision they bring it to.
    pub(crate) fn since(&self, client: &str, revision: u64) -> (u64, Vec<Outcome>) {
        let records = self.kept.iter().filter(|key| *key.client == *client);
        let changed = records
            .filter_map(|key| self.records.get(key))
            .filter(|record| record.changed > revision)
            .filter_map(|record| record.outcome.clone());
        (self.revision, changed.collect())
    }

    /// Forgets the oldest final outcomes past [`KEPT`].
    fn trim(&mut self) {
        while self.kept.len() > KEPT {
            let is_final = |key: &Key| {
                let outcome = self.records.get(key).and_then(|it| it.outcome.as_ref());
                outcome.is_none_or(|outcome| outcome.status.is_final())
            };
            let Some(at) = self.kept.iter().position(is_final) else {
                return;
            };
            if let Some(key) = self.kept.remove(at)
                && let Some(record) = self.records.get_mut(&key)
            {
                record.outcome = None;
            }
        }
    }
}

/// An outcome of `key` that says only `status` and `detail`.
fn outcome(key: &Key, status: Status, detail: Option<&str>) -> Outcome {
    Outcome {
        id: key.id.to_string(),
        status,
        detail: detail.map(str::to_owned),
        turn: None,
        item: None,
        notices: Vec::new(),
        pickers: Vec::new(),
        result: None,
    }
}

#[cfg(test)]
mod tests;
