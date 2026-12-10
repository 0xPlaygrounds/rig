//! Classifies stream frames as known, unknown, or corrupt before interpretation.
//! Known discriminators require typed decoding; invalid known payloads must not
//! become ignorable unknown events.
//!
//! ```
//! use rig_core::providers::internal::wire::classify_untyped_line;
//! use rig_core::wire::WireEvent;
//! let event = classify_untyped_line::<serde_json::Value>(b"{}");
//! assert!(matches!(event, WireEvent::Known(_)));
//! ```

use std::borrow::Cow;

use serde::de::{DeserializeSeed, IgnoredAny, MapAccess, Visitor};
use serde_json::Value;
use serde_json::value::RawValue;

use crate::wire::WireEvent;

/// Parse `data` as JSON in one pass, rejecting any duplicate top-level key
/// listed in `unique_keys`.
///
/// Non-object JSON values pass through unchanged. A repeated discriminator
/// key returns a `serde_json::Error` matching [`classify_tagged_frame`].
pub fn parse_value_checked(data: &str, unique_keys: &[&str]) -> Result<Value, serde_json::Error> {
    if unique_keys.is_empty()
        || !data
            .trim_start_matches([' ', '\t', '\n', '\r'])
            .starts_with('{')
    {
        return serde_json::from_str(data);
    }
    let mut json = serde_json::Deserializer::from_str(data);
    let (map, duplicate) =
        serde::Deserializer::deserialize_map(&mut json, CheckedMap(unique_keys))?;
    json.end()?;
    if let Some(key) = duplicate {
        return Err(serde::de::Error::custom(format!(
            "duplicate `{key}` discriminator key in stream frame"
        )));
    }
    Ok(Value::Object(map))
}

/// Single-pass [`classify_tagged_frame`] when the decoded event is `Value`.
/// Parses `data` once while enforcing uniqueness of the top-level `tag` key.
pub fn classify_tagged_value(
    data: &str,
    tag: &str,
    is_known_event_type: impl Fn(&str) -> bool,
) -> WireEvent<Value> {
    let value = match parse_value_checked(data, &[tag]) {
        Ok(value) => value,
        Err(error) => return WireEvent::Corrupt(error),
    };
    let Some(map) = value.as_object() else {
        return WireEvent::Unknown {
            event_type: String::new(),
            value: value.into(),
        };
    };
    match map.get(tag).and_then(Value::as_str) {
        Some(event_type) if !is_known_event_type(event_type) => WireEvent::Unknown {
            event_type: event_type.to_owned(),
            value: value.into(),
        },
        _ => WireEvent::Known(value),
    }
}

/// Single-pass [`classify_chat_completions_frame`] when the decoded event is `Value`.
/// Parses `data` once while enforcing uniqueness of `object` and `choices`.
pub fn classify_chat_completions_value(data: &str) -> WireEvent<Value> {
    let value = match parse_value_checked(data, &["object", "choices"]) {
        Ok(value) => value,
        Err(error) => return WireEvent::Corrupt(error),
    };
    let Some(map) = value.as_object() else {
        return WireEvent::Unknown {
            event_type: String::new(),
            value: value.into(),
        };
    };
    let object = map.get("object").and_then(Value::as_str);
    if object == Some("chat.completion.chunk") || map.contains_key("choices") {
        WireEvent::Known(value)
    } else {
        WireEvent::Unknown {
            event_type: object.unwrap_or_default().to_owned(),
            value: value.into(),
        }
    }
}

/// Single-pass [`classify_marker_keyed_frame`] when the decoded event is a
/// JSON object map (`Map<String, Value>`). Duplicate marker keys are allowed.
pub fn classify_marker_keyed_map(
    data: &str,
    marker_keys: &[&str],
) -> WireEvent<serde_json::Map<String, Value>> {
    let value = match serde_json::from_str::<Value>(data) {
        Ok(value) => value,
        Err(error) => return WireEvent::Corrupt(error),
    };
    if let Value::Object(map) = value {
        if marker_keys.iter().any(|key| map.contains_key(*key)) {
            return WireEvent::Known(map);
        }
        let event_type = map.keys().map(String::as_str).collect::<Vec<_>>().join(",");
        return WireEvent::Unknown {
            event_type,
            value: Value::Object(map).into(),
        };
    }
    WireEvent::Unknown {
        event_type: String::new(),
        value: value.into(),
    }
}

/// Single-pass [`classify_or_untagged`] when both tagged events and untagged
/// whole bodies are read as `Value`.
///
/// Parses `data` once while enforcing uniqueness of the top-level `tag` key.
/// A non-string `tag`, or an untagged object carrying none of `whole_markers`,
/// produces `Corrupt` with `missing_tag_error`.
pub fn classify_or_untagged_value<E>(
    data: &str,
    tag: &str,
    is_known_event_type: impl Fn(&str) -> bool,
    whole_markers: &[&str],
    tagged: impl Fn(String, Value) -> E,
    untagged: impl Fn(Value) -> E,
    missing_tag_error: &str,
) -> WireEvent<E> {
    let value = match parse_value_checked(data, &[tag]) {
        Ok(value) => value,
        Err(error) => return WireEvent::Corrupt(error),
    };
    let Some(map) = value.as_object() else {
        return WireEvent::Unknown {
            event_type: String::new(),
            value: value.into(),
        };
    };
    match map.get(tag) {
        Some(Value::String(kind)) if !is_known_event_type(kind) => WireEvent::Unknown {
            event_type: kind.clone(),
            value: value.into(),
        },
        Some(Value::String(kind)) => {
            let kind = kind.clone();
            WireEvent::Known(tagged(kind, value))
        }
        None if whole_markers.iter().any(|key| map.contains_key(*key)) => {
            WireEvent::Known(untagged(value))
        }
        Some(_) | None => WireEvent::Corrupt(<serde_json::Error as serde::de::Error>::custom(
            missing_tag_error,
        )),
    }
}

/// Classify JSON by its top-level `tag` string.
/// Unknown strings and non-object JSON produce `Unknown`. Known, missing, or
/// nonstring tags require typed decoding. Invalid JSON, duplicate tags, and
/// failed typed decoding produce `Corrupt`.
pub fn classify_tagged_frame<T>(
    data: &str,
    tag: &str,
    is_known_event_type: impl Fn(&str) -> bool,
) -> WireEvent<T>
where
    T: serde::de::DeserializeOwned,
{
    match scan(data, &[tag], true) {
        Err(error) => WireEvent::Corrupt(error),
        // Non-object keep-alives must not become fatal typed-decode failures.
        Ok(None) => unknown(data, String::new()),
        Ok(Some(found)) => match text_cow(found.get(0)) {
            Some(event_type) if !is_known_event_type(&event_type) => {
                unknown(data, event_type.into_owned())
            }
            _ => classify_untyped_line(data.as_bytes()),
        },
    }
}

/// A frame classified as unknown, its payload kept for raw passthrough.
fn unknown<T>(data: &str, event_type: String) -> WireEvent<T> {
    match serde_json::from_str::<Value>(data) {
        Ok(value) => WireEvent::Unknown {
            event_type,
            value: value.into(),
        },
        Err(error) => WireEvent::Corrupt(error),
    }
}

/// Classify one chat-completions SSE frame (OpenAI-compatible chat wire).
///
/// The chat wire has no `type` discriminator, so recognizability substitutes:
/// a frame saying `"object": "chat.completion.chunk"` or carrying `choices`
/// is a chunk and must pass the full typed decode (failure is `Corrupt`);
/// valid JSON that is neither is `Unknown`. A frame carrying `object` or
/// `choices` more than once is `Corrupt` outright (same duplicate-key policy
/// as [`classify_tagged_frame`]).
pub fn classify_chat_completions_frame<T>(data: &str) -> WireEvent<T>
where
    T: serde::de::DeserializeOwned,
{
    let found = match scan(data, &["object", "choices"], true) {
        Ok(Some(found)) => found,
        // Non-object JSON is unrecognized rather than corrupt.
        Ok(None) => return unknown(data, String::new()),
        Err(error) => return WireEvent::Corrupt(error),
    };
    let object = text_cow(found.get(0));
    let has_choices = found.get(1).is_some();
    if object.as_deref() == Some("chat.completion.chunk") || has_choices {
        classify_untyped_line(data.as_bytes())
    } else {
        unknown(data, object.map(Cow::into_owned).unwrap_or_default())
    }
}

/// Classify JSON by the presence of any top-level `marker_keys`.
/// Recognized frames require typed decoding; failures produce `Corrupt`.
/// Valid JSON without markers produces `Unknown`, named by its top-level
/// keys so the driver's warn log stays diagnosable. Duplicate markers are
/// allowed.
pub fn classify_marker_keyed_frame<T>(data: &str, marker_keys: &[&str]) -> WireEvent<T>
where
    T: serde::de::DeserializeOwned,
{
    match scan(data, marker_keys, false) {
        Err(error) => WireEvent::Corrupt(error),
        Ok(Some(found)) if found.any_present() => classify_untyped_line(data.as_bytes()),
        Ok(_) => match serde_json::from_str::<Value>(data) {
            Ok(value) => WireEvent::Unknown {
                event_type: value
                    .as_object()
                    .map(|object| {
                        object
                            .keys()
                            .map(String::as_str)
                            .collect::<Vec<_>>()
                            .join(",")
                    })
                    .unwrap_or_default(),
                value: value.into(),
            },
            Err(error) => WireEvent::Corrupt(error),
        },
    }
}

/// Classify one line of an undiscriminated JSON wire.
///
/// The wire has no discriminator at all: a line either decodes as the
/// response shape (`Known`) or is `Corrupt`. This family never produces
/// `Unknown`.
pub fn classify_untyped_line<T>(line: &[u8]) -> WireEvent<T>
where
    T: serde::de::DeserializeOwned,
{
    match serde_json::from_slice::<T>(line) {
        Ok(event) => WireEvent::Known(event),
        Err(error) => WireEvent::Corrupt(error),
    }
}

/// Try `then` only when `first` returns `Corrupt`.
/// Return `then`'s known event or corrupt error. If `then` returns `Unknown`,
/// preserve `first`'s error. Initial `Known` and `Unknown` results pass through.
pub fn classify_or<T>(
    data: &str,
    first: impl Fn(&str) -> WireEvent<T>,
    then: impl Fn(&str) -> WireEvent<T>,
) -> WireEvent<T> {
    match first(data) {
        WireEvent::Corrupt(first_error) => match then(data) {
            WireEvent::Known(event) => WireEvent::Known(event),
            WireEvent::Corrupt(error) => WireEvent::Corrupt(error),
            WireEvent::Unknown { .. } => WireEvent::Corrupt(first_error),
        },
        event => event,
    }
}

/// The `{ "message": ... }` error envelope some APIs answer with HTTP 200.
#[derive(serde::Deserialize)]
struct MessageEnvelope {
    #[allow(dead_code)]
    message: String,
}

/// Classify a whole reply recognized by its `reply_marker` key, or the
/// `{ "message": ... }` error envelope its API can send with HTTP 200 instead.
/// The envelope yields its body verbatim as `Err`, so the decoder reports it
/// and the driver adds the HTTP status. When neither shape decodes, the
/// reply's diagnostic stands.
pub fn classify_reply_or_message_envelope<T>(
    data: &str,
    reply_marker: &str,
) -> WireEvent<Result<T, String>>
where
    T: serde::de::DeserializeOwned,
{
    classify_or(
        data,
        |data| classify_marker_keyed_frame::<T>(data, &[reply_marker, "message"]).map(Ok),
        |data| {
            classify_marker_keyed_frame::<MessageEnvelope>(data, &["message"])
                .map(|_| Err(data.to_owned()))
        },
    )
}

/// [`classify_tagged_frame`] for a wire whose events carry `tag`, mapped by
/// `tagged`, falling back to `untagged` for an object without the tag (a
/// unary body), which is never parsed as an event first. A tagged frame that
/// fails its typed decode stays corrupt rather than passing for the
/// fallback's shape; an untagged object the fallback does not recognize
/// takes the typed decode, so its error is the event's.
pub fn classify_or_untagged<T, E>(
    data: &str,
    tag: &str,
    is_known_event_type: impl Fn(&str) -> bool,
    tagged: impl Fn(T) -> E,
    untagged: impl Fn(&str) -> WireEvent<E>,
) -> WireEvent<E>
where
    T: serde::de::DeserializeOwned,
{
    match scan(data, &[tag], true) {
        Err(error) => WireEvent::Corrupt(error),
        Ok(None) => unknown(data, String::new()),
        Ok(Some(found)) => match found.get(0) {
            None => match untagged(data) {
                WireEvent::Unknown { .. } => classify_untyped_line(data.as_bytes()).map(tagged),
                event => event,
            },
            Some(value) => match text_cow(Some(value)) {
                Some(event_type) if !is_known_event_type(&event_type) => {
                    unknown(data, event_type.into_owned())
                }
                _ => classify_untyped_line(data.as_bytes()).map(tagged),
            },
        },
    }
}

/// Reads an object into a `Map`, recording the first key in `self.0` that
/// occurs more than once.
struct CheckedMap<'k>(&'k [&'k str]);

impl<'de, 'k> Visitor<'de> for CheckedMap<'k> {
    type Value = (serde_json::Map<String, Value>, Option<&'k str>);

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut out = serde_json::Map::new();
        let mut seen = 0u64;
        let mut duplicate = None;
        while let Some((key, value)) = map.next_entry::<String, Value>()? {
            if let Some(index) = self.0.iter().position(|candidate| *candidate == key) {
                let already_seen = if index < u64::BITS as usize {
                    let bit = 1u64 << index;
                    let was = seen & bit != 0;
                    seen |= bit;
                    was
                } else {
                    out.contains_key(&key)
                };
                if already_seen {
                    duplicate = duplicate.or_else(|| self.0.get(index).copied());
                }
            }
            out.insert(key, value);
        }
        Ok((out, duplicate))
    }
}

/// The first value of each scanned key, in key order, stored inline for up to
/// four keys to avoid a heap allocation per scanned frame.
#[derive(Debug)]
enum Found<'a> {
    Inline {
        slots: [Option<&'a RawValue>; 4],
        len: usize,
    },
    Heap(Vec<Option<&'a RawValue>>),
}

impl<'a> Found<'a> {
    fn new(len: usize) -> Self {
        if len <= 4 {
            Self::Inline {
                slots: [None; 4],
                len,
            }
        } else {
            Self::Heap(vec![None; len])
        }
    }

    fn as_slice(&self) -> &[Option<&'a RawValue>] {
        match self {
            Self::Inline { slots, len } => slots.get(..*len).unwrap_or_default(),
            Self::Heap(slots) => slots,
        }
    }

    fn as_mut_slice(&mut self) -> &mut [Option<&'a RawValue>] {
        match self {
            Self::Inline { slots, len } => slots.get_mut(..*len).unwrap_or_default(),
            Self::Heap(slots) => slots,
        }
    }

    fn get(&self, index: usize) -> Option<&'a RawValue> {
        self.as_slice().get(index).copied().flatten()
    }

    fn any_present(&self) -> bool {
        self.as_slice().iter().any(Option::is_some)
    }
}

/// `value` when it is a JSON string, borrowing directly when unescaped.
fn text_cow(value: Option<&RawValue>) -> Option<Cow<'_, str>> {
    let raw = value?.get();
    if let Some(inner) = raw.strip_prefix('"').and_then(|s| s.strip_suffix('"'))
        && !inner.as_bytes().contains(&b'\\')
    {
        return Some(Cow::Borrowed(inner));
    }
    serde_json::from_str::<String>(raw).ok().map(Cow::Owned)
}

/// When `data` is a JSON object, what it holds of each of `keys`, in one
/// pass that reads every other value without keeping it; `None` for any
/// other JSON. A second occurrence of one of `keys` is an error when
/// `unique`.
fn scan<'a>(
    data: &'a str,
    keys: &[&str],
    unique: bool,
) -> Result<Option<Found<'a>>, serde_json::Error> {
    let mut json = serde_json::Deserializer::from_str(data);
    let scanned = if data
        .trim_start_matches([' ', '\t', '\n', '\r'])
        .starts_with('{')
    {
        Some(serde::Deserializer::deserialize_map(&mut json, Scan(keys))?)
    } else {
        <IgnoredAny as serde::Deserialize>::deserialize(&mut json)?;
        None
    };
    json.end()?;
    match scanned {
        Some((_, Some(key))) if unique => Err(serde::de::Error::custom(format!(
            "duplicate `{key}` discriminator key in stream frame"
        ))),
        scanned => Ok(scanned.map(|(found, _)| found)),
    }
}

/// Reads an object's `keys`, and the first of them that occurs twice.
struct Scan<'k>(&'k [&'k str]);

impl<'de, 'k> Visitor<'de> for Scan<'k> {
    type Value = (Found<'de>, Option<&'k str>);

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut found = Found::new(self.0.len());
        let mut duplicate = None;
        while let Some(index) = map.next_key_seed(Key(self.0))? {
            match index.and_then(|index| found.as_mut_slice().get_mut(index).zip(self.0.get(index)))
            {
                Some((slot @ None, _)) => *slot = Some(map.next_value()?),
                Some((Some(_), key)) => {
                    duplicate = duplicate.or(Some(*key));
                    map.next_value::<IgnoredAny>()?;
                }
                None => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }
        Ok((found, duplicate))
    }
}

/// An object key's position in a key list, read without allocating.
struct Key<'k>(&'k [&'k str]);

impl<'de> DeserializeSeed<'de> for Key<'_> {
    type Value = Option<usize>;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_str(self)
    }
}

impl<'de> Visitor<'de> for Key<'_> {
    type Value = Option<usize>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("an object key")
    }

    fn visit_str<E>(self, key: &str) -> Result<Self::Value, E> {
        Ok(self.0.iter().position(|candidate| *candidate == key))
    }
}

#[cfg(test)]
mod tests;
