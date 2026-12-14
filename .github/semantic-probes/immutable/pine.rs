//! Interpret an ordered payload prefix without requiring a successful reply.
//! For a string interpretation, `part.map(String::len)`
//! can be followed by an independent `ask::<bool>("/verified")`.

use std::{fmt, sync::Arc};

use bytes::Bytes;
use serde::de::DeserializeOwned;
use serde_json::Value;

// One writer per exchange, owned outside the cancellable decoder.
struct Capture {
    remaining: usize,
    events: Vec<Bytes>,
    clipped: bool,
}

impl Capture {
    fn new(limit: usize) -> Self {
        Self { remaining: limit, events: Vec::new(), clipped: false }
    }

    fn push(&mut self, event: Bytes) {
        if self.clipped || self.remaining == 0 || event.len() > self.remaining {
            self.clipped = true;
            return;
        }
        self.remaining -= event.len();
        self.events.push(event);
    }

    fn seal(self, complete: bool) -> Arc<Observation> {
        Arc::new(Observation { events: self.events, clipped: self.clipped, complete })
    }
}

struct Observation {
    events: Vec<Bytes>,
    clipped: bool,
    complete: bool,
}

// Created by the decoder, moved along with the answer through alignment.
struct Site {
    event: usize,
    pointer: String,
}

struct Reading<T> {
    source: Arc<Observation>,
    site: Arc<Site>,
    value: T,
}

#[derive(Debug, PartialEq, Eq)]
enum Lookup {
    Unavailable,
    InvalidDocument,
    Missing,
    WrongType,
}

impl<T> Reading<T> {
    fn original(&self) -> Option<&Bytes> {
        self.source.events.get(self.site.event)
    }

    /// Fold this iterator without an implicit end event, even when clipped.
    fn replay(&self) -> impl ExactSizeIterator<Item = &Bytes> {
        self.source.events.iter()
    }

    fn map<U>(&self, f: impl FnOnce(&T) -> U) -> Reading<U> {
        Reading {
            source: self.source.clone(),
            site: self.site.clone(),
            value: f(&self.value),
        }
    }

    /// A projection, not duplicate detection or provider validation.
    fn ask<U: DeserializeOwned>(&self, relative: &str) -> Result<U, Lookup> {
        let bytes = self.original().ok_or(Lookup::Unavailable)?;
        let document: Value = serde_json::from_slice(bytes).map_err(|_| Lookup::InvalidDocument)?;
        let leaf = document.pointer(&self.site.pointer)
            .and_then(|node| node.pointer(relative))
            .ok_or(Lookup::Missing)?;
        U::deserialize(leaf).map_err(|_| Lookup::WrongType)
    }
}

impl<T> fmt::Debug for Reading<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Reading")
            .field("events", &self.replay().len())
            .field("clipped", &self.source.clipped)
            .field("complete", &self.source.complete)
            .finish_non_exhaustive()
    }
}

pub(super) fn trial(input: super::Input) -> super::Trial {
    let mut capture = Capture::new(input.limit);
    for frame in input.frames {
        capture.push(frame);
    }
    let reading = Reading {
        source: capture.seal(input.complete),
        site: Arc::new(Site { event: input.target, pointer: input.location }),
        value: (),
    };
    let original = reading.original().cloned();
    let answer = super::repeat(input.queries, || reading.ask::<String>(&input.field).ok());
    let kept = reading.replay().len();
    super::Trial {
        parses: input.queries * usize::from(original.is_some()),
        original,
        answer,
        kept,
        complete: reading.source.complete,
        retained: Box::new(reading),
    }
}

#[test]
fn immutable_interrupted_prefix_supports_independent_folds() {
    let first = Bytes::from_static(br#"{"a/b":[{"delta":"secret","count":3}]}"#);
    let mut capture = Capture::new(first.len() + 2);
    capture.push(first.clone());
    capture.push(Bytes::from_static(br#"{"delta":"next"}"#));
    capture.push(Bytes::from_static(b"{}"));
    let part = Reading {
        source: capture.seal(false),
        site: Arc::new(Site { event: 0, pointer: "/a~1b/0".into() }),
        value: String::from("secret"),
    };
    assert_eq!(part.ask::<String>("/delta").as_ref(), Ok(&part.value));
    let size = part.map(String::len);
    drop(part);
    assert_eq!(size.value, 6);
    assert_eq!(size.ask::<u32>("/count"), Ok(3));
    assert_eq!(size.original(), Some(&first));
    assert_eq!(size.replay().map(Bytes::len).sum::<usize>(), first.len());
    assert!(size.source.clipped && !size.source.complete);
    assert!(!format!("{size:?}").contains("secret"));
}
