//! A typed interpretation, including a failed one, carries its original source.
//! `route.map(policy).ask::<u64>("/latency")` still addresses the route's source.

use bytes::Bytes;
use serde::de::DeserializeOwned;
use serde_json::Value;
use std::{fmt, sync::Arc};

/// Owned by the reply machine, never by a background reader.
struct Recording {
    left: Option<usize>,
    frames: Vec<Bytes>,
}

impl Recording {
    fn new(limit: usize) -> Self {
        Self {
            left: (limit != 0).then_some(limit),
            frames: Vec::new(),
        }
    }

    fn push(&mut self, frame: Bytes) {
        self.left = self.left.filter(|n| *n > 0).and_then(|n| n.checked_sub(frame.len()));
        if self.left.is_some() {
            self.frames.push(frame);
        }
    }

    fn seal(self, complete: bool) -> Arc<Record> {
        Arc::new(Record {
            frames: self.frames,
            complete,
        })
    }
}

struct Record {
    frames: Vec<Bytes>,
    complete: bool,
}

/// Construct only at the decoder boundary. Sort this unit, not its value.
/// T is a canonical answer or event, not arbitrary deserialized JSON.
struct Located<T> {
    value: T,
    frame: usize,
    pointer: String,
}

impl<T> Located<T> {
    // The fold supplies the canonical validator. No public unchecked conversion.
    fn check<U, E>(
        self,
        validate: impl FnOnce(T) -> Result<U, E>,
    ) -> Result<Located<Checked<U>>, E> {
        Ok(Located {
            value: Checked(validate(self.value)?),
            frame: self.frame,
            pointer: self.pointer,
        })
    }
}

struct Source {
    record: Arc<Record>,
    frame: usize,
    pointer: String,
}

/// Only a successful canonical check can mint this token. It certifies the
/// source association, never the result of an application transformation.
struct Checked<T>(T);

impl<T> Located<Checked<T>> {
    fn attach<E>(self, record: Arc<Record>) -> Observed<T, E> {
        Observed {
            result: Ok(self.value.0),
            source: Arc::new(Source {
                record,
                frame: self.frame,
                pointer: self.pointer,
            }),
        }
    }
}

/// Application errors and lookup errors are values inside the observation.
pub struct Observed<T, E> {
    source: Arc<Source>,
    result: Result<T, E>,
}

impl<T, E> fmt::Debug for Observed<T, E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Observed")
            .field("complete", &self.source.record.complete)
            .field("ok", &self.result.is_ok())
            .finish_non_exhaustive()
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Lookup {
    NotRetained,
    InvalidDocument,
    Missing,
    WrongType,
}

impl<T, E> Observed<T, E> {
    pub fn result(&self) -> &Result<T, E> {
        &self.result
    }

    pub fn complete(&self) -> bool {
        self.source.record.complete
    }

    pub fn frames(&self) -> &[Bytes] {
        &self.source.record.frames
    }

    pub fn original(&self) -> Option<&Bytes> {
        self.source.record.frames.get(self.source.frame)
    }

    pub fn map<U>(self, f: impl FnOnce(T) -> U) -> Observed<U, E> {
        self.and_then(|value| Ok(f(value)))
    }

    pub fn and_then<U>(self, f: impl FnOnce(T) -> Result<U, E>) -> Observed<U, E> {
        Observed {
            source: self.source,
            result: self.result.and_then(f),
        }
    }

    /// Ask relative to the original node, even after an earlier error.
    /// Value semantics (including last duplicate wins), not validation.
    pub fn ask<U: DeserializeOwned>(&self, pointer: &str) -> Observed<U, Lookup> {
        Observed {
            source: self.source.clone(),
            result: self.lookup(pointer),
        }
    }

    fn lookup<U: DeserializeOwned>(&self, pointer: &str) -> Result<U, Lookup> {
        let bytes = self.original().ok_or(Lookup::NotRetained)?;
        let root: Value = serde_json::from_slice(bytes).map_err(|_| Lookup::InvalidDocument)?;
        let node = root
            .pointer(&self.source.pointer)
            .and_then(|node| node.pointer(pointer))
            .ok_or(Lookup::Missing)?;
        U::deserialize(node).map_err(|_| Lookup::WrongType)
    }
}

// Measurement adapter. The host has already validated the selected event.
pub(super) fn trial(input: super::Input) -> super::Trial {
    let mut recording = Recording::new(input.limit);
    for frame in input.frames {
        recording.push(frame);
    }
    let record = recording.seal(input.complete);
    let selected = Located {
        value: (),
        frame: input.target,
        pointer: input.location,
    };
    let checked = match selected.check(Ok::<_, std::convert::Infallible>) {
        Ok(checked) => checked,
        Err(never) => match never {},
    };
    let reading = checked.attach::<Lookup>(record);
    let answer = super::repeat(input.queries, || reading.ask::<String>(&input.field).result.ok());
    let original = reading.original().cloned();
    super::Trial {
        parses: input.queries * usize::from(original.is_some()),
        original,
        answer,
        kept: reading.frames().len(),
        complete: reading.complete(),
        retained: Box::new(reading),
    }
}

#[test]
fn immutable_failure_and_transform_keep_the_wire_position() {
    let frame = Bytes::from_static(
        br#"{"items":[{"v":9},{"v":4,"tag":"private","a/b":[true]}]}"#,
    );
    let mut recording = Recording::new(frame.len());
    recording.push(frame.clone());
    let event = Located {
        value: Checked(4_u32),
        frame: 0,
        pointer: "/items/1".into(),
    };
    let policy = event.attach::<Lookup>(recording.seal(false)).map(|n| n + 1);
    assert_eq!(policy.result(), &Ok(5));
    let label = policy.ask::<String>("/tag");
    assert_eq!(label.result().as_deref(), Ok("private"));
    assert!(!format!("{label:?}").contains("private"));
    let failed = label.ask::<u32>("/tag").and_then(|_| Ok(()));
    assert_eq!(failed.result(), &Err(Lookup::WrongType));
    let flag = failed.ask::<bool>("/a~1b/0");
    assert_eq!(flag.result(), &Ok(true));
    assert_eq!(flag.original(), Some(&frame));
    assert!(!flag.source.record.complete);
}

#[test]
fn immutable_overflow_is_permanent_but_not_interruption() {
    let mut recording = Recording::new(3);
    for frame in ["{}", "[]", "1"] {
        recording.push(Bytes::from_static(frame.as_bytes()));
    }
    let record = recording.seal(true);
    assert!(record.complete);
    assert_eq!(record.frames.len(), 1);
    let omitted = Located {
        value: Checked(()),
        frame: 2,
        pointer: String::new(),
    };
    let question = omitted.attach::<Lookup>(record).ask::<u32>("");
    assert_eq!(question.result(), &Err(Lookup::NotRetained));
}
