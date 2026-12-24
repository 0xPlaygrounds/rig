//! What a call shows of its provider, and where a fake shows something else.
//!
//! A call is read as a set of [`Fact`]s: which kinds of event came after which act
//! of the application, which ids and codes they held, and how the socket closed.
//! Words, times and counts are left out. Repeated real calls tell what a provider
//! always does from what it sometimes does. A fake drifts where it lacks a fact
//! that every real call showed, shows one that none did, or puts two events in an
//! order no real call had.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde_json::Value;

use super::call::{Call, Entry};

/// The fewest calls that say a provider always does something.
pub const ALWAYS: usize = 3;

/// The fewest calls that say two events of different things always come in one order.
/// What happens side by side often does by chance.
pub const APART: usize = 12;

/// One thing a call showed.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Fact {
    /// An event of `kind` came after `act`, the latest the application had done.
    Came { act: String, kind: String },
    /// An event of `kind` held `what` at `path`.
    Held {
        kind: String,
        path: String,
        what: String,
    },
    /// The provider closed the socket with `code` after `act`.
    Closed { act: String, code: u64 },
}

impl fmt::Display for Fact {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Came { act, kind } => write!(f, "{kind} after \"{act}\""),
            Self::Held { kind, path, what } => write!(f, "{kind} has {path} = {what}"),
            Self::Closed { act, code } => write!(f, "close {code} after \"{act}\""),
        }
    }
}

/// What one call showed.
#[derive(Clone, Debug, Default)]
pub struct Shown {
    facts: BTreeSet<Fact>,
    kinds: BTreeSet<String>,
    /// The frame each kind of event first came in after each act, and the ids of
    /// what that event is about.
    first: BTreeMap<(String, String), (usize, BTreeSet<String>)>,
}

impl Shown {
    /// Reads `call`.
    #[must_use]
    pub fn of(call: &Call) -> Self {
        let (mut shown, mut act) = (Self::default(), String::new());
        let (mut ours, mut theirs) = (BTreeSet::new(), BTreeSet::new());
        for (at, entry) in call.trace.iter().map(|(_, entry)| entry).enumerate() {
            let frame = match entry {
                Entry::Act(what) => {
                    act.clone_from(what);
                    continue;
                }
                Entry::Sent(frame) => {
                    leaves(frame, "", &mut |_, key, value| {
                        // One that the provider named first stays its own.
                        if let (true, Some(id)) = (is_id(key), value.as_str())
                            && !theirs.contains(id)
                        {
                            ours.insert(id.to_owned());
                        }
                    });
                    continue;
                }
                Entry::Got(frame) => frame,
            };
            let mut named = Vec::new();
            for (kind, body) in events(frame) {
                let mut about = BTreeSet::new();
                leaves(body, "", &mut |_, key, value| {
                    let refers = matches!(key, "event_id" | "conversation_id" | "previous_item_id");
                    if let (true, false, Some(id)) = (is_id(key), refers, value.as_str()) {
                        about.insert(id.to_owned());
                    }
                });
                let first = shown.first.entry((act.clone(), kind.clone()));
                first.or_insert((at, about));
                shown.kinds.insert(kind.clone());
                let came = kind.clone();
                shown.facts.insert(Fact::Came {
                    act: act.clone(),
                    kind: came,
                });
                leaves(body, "", &mut |path, key, value| {
                    let what = match value {
                        _ if !is_id(key) && !is_code(key) => return,
                        Value::Null => "null".to_owned(),
                        Value::String(id) if is_id(key) => {
                            named.push(id.clone());
                            match (ours.contains(id), theirs.contains(id)) {
                                (true, _) => "an id of ours",
                                (_, true) => "an id seen before",
                                _ => "a new id",
                            }
                            .to_owned()
                        }
                        value => value.to_string(),
                    };
                    let (kind, path) = (kind.clone(), path.to_owned());
                    shown.facts.insert(Fact::Held { kind, path, what });
                });
            }
            theirs.extend(named);
        }
        if let Some(code) = call.closed {
            shown.facts.insert(Fact::Closed { act, code });
        }
        shown
    }

    /// Whether the call showed `fact`.
    #[must_use]
    pub fn shows(&self, fact: &Fact) -> bool {
        self.facts.contains(fact)
    }

    /// Whether this call could have shown `fact`.
    fn tests(&self, fact: &Fact) -> bool {
        match fact {
            Fact::Held { kind, .. } => self.kinds.contains(kind),
            Fact::Came { .. } | Fact::Closed { .. } => true,
        }
    }

    /// Whether `a` came before `b` after `act`, where both came.
    fn order(&self, act: &str, a: &str, b: &str) -> Option<std::cmp::Ordering> {
        let at = |kind: &str| self.first.get(&(act.to_owned(), kind.to_owned()));
        Some(at(a)?.0.cmp(&at(b)?.0))
    }
}

fn is_id(key: &str) -> bool {
    key == "id" || key == "handle" || key.ends_with("_id") || key.ends_with("Id")
}

fn is_code(key: &str) -> bool {
    matches!(
        key,
        "code" | "param" | "phase" | "reason" | "role" | "status" | "target" | "type"
    ) || key.ends_with("Reason")
}

/// Calls `see` with the path, the key and the value of each leaf of `value`. A
/// session's description is its configuration sent back: only its id is read.
fn leaves(value: &Value, path: &str, see: &mut impl FnMut(&str, &str, &Value)) {
    match value {
        Value::Object(fields) => {
            for (key, value) in fields {
                if path == "/session" && key != "id" {
                    continue;
                }
                let path = format!("{path}/{key}");
                match value {
                    Value::Object(_) | Value::Array(_) => leaves(value, &path, see),
                    leaf => see(&path, key, leaf),
                }
            }
        }
        Value::Array(items) => {
            let path = format!("{path}/*");
            items.iter().for_each(|item| leaves(item, &path, see));
        }
        _ => {}
    }
}

/// The events of a frame by kind: its `type`, or each part of an untyped frame.
pub(crate) fn events(frame: &Value) -> Vec<(String, &Value)> {
    if let Some(kind) = frame.get("type").and_then(Value::as_str) {
        return vec![(kind.to_owned(), frame)];
    }
    let mut events = Vec::new();
    for (key, body) in frame.as_object().into_iter().flatten() {
        match (key.as_str(), body.as_object()) {
            ("serverContent", Some(parts)) => {
                for (key, body) in parts {
                    let turn = body.get("parts").and_then(Value::as_array);
                    match turn.filter(|_| key == "modelTurn") {
                        Some(parts) => events.extend(parts.iter().flat_map(|part| {
                            let keys = part.as_object().into_iter().flatten();
                            keys.map(move |(key, _)| (format!("modelTurn.{key}"), part))
                        })),
                        None => events.push((key.clone(), body)),
                    }
                }
            }
            _ => events.push((key.clone(), body)),
        }
    }
    if events.is_empty() {
        let empty = if frame.get("serverContent").is_some() {
            "serverContent"
        } else {
            "{}"
        };
        events.push((format!("empty {empty}"), frame));
    }
    events
}

/// How a fake and its provider differ.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Drift {
    /// Every real call showed it, and the fake does not.
    Missing(Fact),
    /// The fake shows it, and no real call did.
    Invented(Fact),
    /// The fake sends the first after the second, and every real call before it.
    Reordered(String, String, String),
}

impl fmt::Display for Drift {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing(fact) => write!(f, "the fake lacks: {fact}"),
            Self::Invented(fact) => write!(f, "only the fake: {fact}"),
            Self::Reordered(act, first, second) => {
                write!(f, "the fake sends {second} before {first} after \"{act}\"")
            }
        }
    }
}

/// Where `fake` shows other facts than the `real` calls of the same scene, or another
/// order than `every` real call of the model, whatever its scene.
///
/// Two events of one thing, but for the pieces of a stream, are held to the order of
/// the scene's calls. Any others need [`APART`] calls that agree.
#[must_use]
pub fn drift(fake: &Shown, real: &[Shown], every: &[Shown]) -> BTreeSet<Drift> {
    let mut drift = BTreeSet::new();
    let rate = |fact: &Fact| {
        let tests = real.iter().filter(|call| call.tests(fact));
        let of = tests.clone().count();
        (tests.filter(|call| call.facts.contains(fact)).count(), of)
    };
    for fact in real.iter().flat_map(|call| &call.facts) {
        let (shown, of) = rate(fact);
        if shown == of && of >= ALWAYS && fake.tests(fact) && !fake.facts.contains(fact) {
            drift.insert(Drift::Missing(fact.clone()));
        }
    }
    for fact in &fake.facts {
        let (shown, of) = rate(fact);
        if shown == 0 && of > 0 {
            drift.insert(Drift::Invented(fact.clone()));
        }
    }
    let stream = |kind: &str| kind.ends_with(".delta");
    for ((act, second), (at, about)) in &fake.first {
        let after = fake
            .first
            .iter()
            .filter(|(key, (then, _))| key.0 == *act && then > at);
        for ((_, first), (_, of)) in after {
            let one = !about.is_disjoint(of) && !stream(first) && !stream(second);
            let holds = |calls: &[Shown], least| {
                let orders = calls
                    .iter()
                    .filter_map(|call| call.order(act, first, second));
                let orders: Vec<_> = orders.collect();
                orders.len() >= least && orders.iter().all(|order| order.is_lt())
            };
            if holds(every, APART) || (one && holds(real, ALWAYS)) {
                let (first, second) = (first.clone(), second.clone());
                drift.insert(Drift::Reordered(act.clone(), first, second));
            }
        }
    }
    drift
}

/// The facts some of the `real` calls showed and others did not, with how many did
/// of how many that could.
#[must_use]
pub fn varied(real: &[Shown]) -> BTreeMap<Fact, (usize, usize)> {
    let facts: BTreeSet<_> = real.iter().flat_map(|call| &call.facts).collect();
    let rates = facts.into_iter().map(|fact| {
        let tests = real.iter().filter(|call| call.tests(fact));
        let of = tests.clone().count();
        let shown = tests.filter(|call| call.facts.contains(fact)).count();
        (fact.clone(), (shown, of))
    });
    rates.filter(|(_, (shown, of))| shown < of).collect()
}
