//! A sealed document owns exact payloads and the decoder's first reading.
//! `document.view().map(project).ask::<&str>("/label")` still asks the source.

use bytes::Bytes;
use serde::Deserialize;
use serde_json::Value;
use std::{fmt, sync::OnceLock};

struct Frame {
    bytes: Bytes,
    tree: OnceLock<Option<Value>>,
}

struct Capture {
    remaining: Option<usize>,
    frames: Vec<Frame>,
}

impl Capture {
    fn new(limit: usize) -> Self {
        Self { remaining: (limit != 0).then_some(limit), frames: Vec::new() }
    }

    fn observe(&mut self, bytes: Bytes) {
        self.remaining = self.remaining.filter(|n| *n > 0).and_then(|n| n.checked_sub(bytes.len()));
        if self.remaining.is_some() {
            self.frames.push(Frame { bytes, tree: OnceLock::new() });
        }
    }

    fn seal<T>(self, reading: Located<T>, complete: bool) -> Document<T> {
        Document { frames: self.frames, reading, complete }
    }
}

// Constructed by the decoder, moved whole through alignment.
struct Located<T> {
    frame: usize,
    pointer: String,
    value: T,
}

struct Document<T> {
    frames: Vec<Frame>,
    reading: Located<T>,
    complete: bool,
}

impl<T> fmt::Debug for Document<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Document")
            .field("kept", &self.frames.len())
            .field("complete", &self.complete)
            .finish_non_exhaustive()
    }
}

impl<T> Document<T> {
    fn view(&self) -> View<'_, &T> {
        View {
            frame: self.frames.get(self.reading.frame),
            pointer: &self.reading.pointer,
            value: &self.reading.value,
        }
    }

    fn original(&self, index: usize) -> Option<&Bytes> {
        self.frames.get(index).map(|frame| &frame.bytes)
    }
}

struct View<'a, T> {
    frame: Option<&'a Frame>,
    pointer: &'a str,
    value: T,
}

#[derive(Debug, PartialEq, Eq)]
enum Lookup {
    NotRetained,
    Unreadable,
    Missing,
    WrongType,
}

impl<'a, T> View<'a, T> {
    fn map<U>(self, project: impl FnOnce(T) -> U) -> View<'a, U> {
        View { frame: self.frame, pointer: self.pointer, value: project(self.value) }
    }

    // Interpretation only. The tree is not duplicate-aware or lossless.
    fn ask<U: Deserialize<'a>>(&self, relative: &str) -> Result<View<'a, U>, Lookup> {
        let frame = self.frame.ok_or(Lookup::NotRetained)?;
        let root = frame.tree.get_or_init(|| serde_json::from_slice(&frame.bytes).ok());
        let node = root.as_ref().ok_or(Lookup::Unreadable)?
            .pointer(self.pointer)
            .and_then(|source| source.pointer(relative))
            .ok_or(Lookup::Missing)?;
        let value = U::deserialize(node).map_err(|_| Lookup::WrongType)?;
        Ok(View { frame: self.frame, pointer: self.pointer, value })
    }
}

// Measurement adapter. The harness does not supply the canonical value.
pub(super) fn trial(input: super::Input) -> super::Trial {
    let mut capture = Capture::new(input.limit);
    for frame in input.frames {
        capture.observe(frame);
    }
    let reading = Located { frame: input.target, pointer: input.location, value: () };
    let doc = capture.seal(reading, input.complete);
    let answer = super::repeat(input.queries, || doc.view().ask::<String>(&input.field).ok().map(|v| v.value));
    super::Trial {
        original: doc.original(input.target).cloned(),
        answer,
        kept: doc.frames.len(),
        complete: doc.complete,
        parses: doc.frames.iter().filter(|f| f.tree.get().is_some()).count(),
        retained: Box::new(doc),
    }
}

#[test]
fn immutable_borrow_after_projection() {
    let bytes = Bytes::from_static(br#" [{"a/b":{"name":"secret","trace":[8,13]}}] "#);
    let mut capture = Capture::new(bytes.len());
    capture.observe(bytes.clone());
    let doc = capture.seal(Located { frame: 0, pointer: "/0/a~1b".into(), value: 41 }, false);
    let score = doc.view().map(|n| *n + 1);
    assert_eq!(score.value, 42);
    let label = score.ask::<&str>("/name").map(|v| v.map(str::len));
    assert_eq!(label.as_ref().map(|v| v.value), Ok(6));
    let trace = label.and_then(|v| v.ask::<[u32; 2]>("/trace"));
    assert_eq!(trace.map(|v| v.value), Ok([8, 13]));
    assert_eq!(score.ask::<bool>("/name").err(), Some(Lookup::WrongType));
    assert_eq!(doc.original(0), Some(&bytes));
    assert!(!doc.complete);
    assert!(!format!("{doc:?}").contains("secret"));
}

#[test]
fn immutable_no_resuming_after_overflow() {
    let mut capture = Capture::new(2);
    for bytes in ["0", "123", "4"] {
        capture.observe(Bytes::from_static(bytes.as_bytes()));
    }
    let doc = capture.seal(Located { frame: 2, pointer: String::new(), value: 4 }, true);
    assert!(doc.complete);
    assert_eq!(doc.frames.len(), 1);
    assert_eq!(doc.view().ask::<u8>("").err(), Some(Lookup::NotRetained));
}
