//! A question is a function of a cursor, e.g. `|c| c.read::<bool>("/safe")`.
//! Only selected values are materialized. A cursor may lend data to its result.

use bytes::Bytes;
use serde::de::{Deserialize, DeserializeSeed, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use std::{borrow::Cow, fmt, marker::PhantomData, sync::Arc};

struct Prefix {
    frames: Vec<Bytes>,
    complete: bool,
}

impl Prefix {
    fn capture(frames: impl IntoIterator<Item = Bytes>, mut left: usize, complete: bool) -> Arc<Self> {
        let mut kept = Vec::new();
        for frame in frames {
            if left == 0 || frame.len() > left {
                break;
            }
            left -= frame.len();
            kept.push(frame);
        }
        Arc::new(Self { frames: kept, complete })
    }

    // Issued by the decoder before reordering, never derived from normalized output.
    fn focus(self: &Arc<Self>, frame: usize, location: String) -> Focus {
        Focus { source: self.clone(), frame, location }
    }
}

#[derive(Clone)]
struct Focus {
    source: Arc<Prefix>,
    frame: usize,
    location: String,
}

impl fmt::Debug for Focus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Focus").field("complete", &self.source.complete).finish_non_exhaustive()
    }
}

#[derive(Debug, PartialEq)]
enum Failure {
    Unavailable,
    BadPointer,
    Missing,
    Invalid,
}

impl Focus {
    fn original(&self) -> Option<&Bytes> {
        self.source.frames.get(self.frame)
    }

    fn ask<'a, T>(&'a self, question: impl FnOnce(Cursor<'a>) -> Result<T, Failure>) -> Result<T, Failure> {
        let bytes = self.original().ok_or(Failure::Unavailable)?;
        question(Cursor { bytes, base: &self.location })
    }
}

#[derive(Clone, Copy)]
struct Cursor<'a> {
    bytes: &'a [u8],
    base: &'a str,
}

impl<'de> Cursor<'de> {
    fn read<T: Deserialize<'de>>(self, field: &str) -> Result<T, Failure> {
        let mut path = Vec::new();
        for pointer in [self.base, field] {
            if pointer.is_empty() {
                continue;
            }
            let suffix = pointer.strip_prefix('/').ok_or(Failure::BadPointer)?;
            for token in suffix.split('/') {
                path.push(if token.contains('~') {
                    if token.split('~').skip(1).any(|s| !s.starts_with(['0', '1'])) {
                        return Err(Failure::BadPointer);
                    }
                    Cow::Owned(token.replace("~1", "/").replace("~0", "~"))
                } else {
                    Cow::Borrowed(token)
                });
            }
        }
        let mut parser = serde_json::Deserializer::from_slice(self.bytes);
        let demand = Demand(&path, PhantomData::<T>);
        let found = demand.deserialize(&mut parser).map_err(|_| Failure::Invalid)?;
        parser.end().map_err(|_| Failure::Invalid)?;
        found.ok_or(Failure::Missing)
    }
}

struct Demand<'p, T>(&'p [Cow<'p, str>], PhantomData<T>);

impl<'de, T: Deserialize<'de>> DeserializeSeed<'de> for Demand<'_, T> {
    type Value = Option<T>;

    fn deserialize<D: Deserializer<'de>>(self, de: D) -> Result<Self::Value, D::Error> {
        match self.0.split_first() {
            None => T::deserialize(de).map(Some),
            Some((key, tail)) => de.deserialize_any(Step(key, Demand(tail, self.1))),
        }
    }
}

struct Step<'p, T>(&'p str, Demand<'p, T>);

impl<'de, T: Deserialize<'de>> Visitor<'de> for Step<'_, T> {
    type Value = Option<T>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an object or array")
    }

    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
        let mut next = Some(self.1);
        let mut found = None;
        while let Some(matches) = map.next_key_seed(Key(self.0))? {
            if matches {
                let demand = next.take().ok_or_else(|| {
                    <M::Error as serde::de::Error>::custom("ambiguous key")
                })?;
                found = map.next_value_seed(demand)?;
            } else {
                map.next_value::<IgnoredAny>()?;
            }
        }
        Ok(found)
    }

    fn visit_seq<S: SeqAccess<'de>>(self, mut seq: S) -> Result<Self::Value, S::Error> {
        let mut found = None;
        if !self.0.starts_with('+') && (self.0 == "0" || !self.0.starts_with('0'))
            && let Ok(index) = self.0.parse::<usize>()
        {
            for _ in 0..index {
                if seq.next_element::<IgnoredAny>()?.is_none() {
                    return Ok(None);
                }
            }
            found = seq.next_element_seed(self.1)?.flatten();
        }
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(found)
    }
}

struct Key<'a>(&'a str);

impl<'de> DeserializeSeed<'de> for Key<'_> {
    type Value = bool;

    fn deserialize<D: Deserializer<'de>>(self, de: D) -> Result<bool, D::Error> {
        de.deserialize_str(self)
    }
}

impl Visitor<'_> for Key<'_> {
    type Value = bool;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a key")
    }

    fn visit_str<E>(self, s: &str) -> Result<bool, E> {
        Ok(s == self.0)
    }
}

pub(super) fn trial(input: super::Input) -> super::Trial {
    let prefix = Prefix::capture(input.frames, input.limit, input.complete);
    let focus = prefix.focus(input.target, input.location);
    let mut parses = 0;
    let answer = super::repeat(input.queries, || {
        let value = focus.ask(|c| c.read::<String>(&input.field));
        parses += usize::from(!matches!(value, Err(Failure::Unavailable | Failure::BadPointer)));
        value.ok()
    });
    super::Trial {
        original: focus.original().cloned(),
        retained: Box::new(focus),
        answer,
        kept: prefix.frames.len(),
        complete: prefix.complete,
        parses,
    }
}

#[test]
fn immutable_programs_borrow_and_reinterpret() {
    use serde_json::value::RawValue;

    fn verdict(c: Cursor<'_>) -> Result<bool, Failure> {
        Ok(c.read::<&str>("/a~1b")? == "yes" && c.read::<u16>("/~0/0")? > 3)
    }

    let frame = Bytes::from_static(br#"[{"a/b":"no"},{"a/b":"yes","~":[7, 8]}]"#);
    let prefix = Prefix::capture([frame.clone(), frame.clone()], frame.len(), false);
    let selected = prefix.focus(1, String::new());
    assert_eq!(selected.ask(verdict), Err(Failure::Unavailable));
    let selected = prefix.focus(0, "/1".into());
    assert_eq!(selected.ask(verdict).map(u8::from), Ok(1));
    assert_eq!(selected.ask(|c| c.read::<bool>("/a~1b")), Err(Failure::Invalid));
    assert_eq!(selected.ask(|c| c.read::<&RawValue>("/~0")).map(RawValue::get), Ok("[7, 8]"));
    assert_eq!(selected.original(), Some(&frame));
    assert_eq!(prefix.focus(0, "/0".into()).ask(verdict), Ok(false));
}
