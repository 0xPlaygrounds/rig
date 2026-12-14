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

use serde::de::{DeserializeSeed, IgnoredAny, MapAccess, Visitor};
use serde_json::value::RawValue;
use serde_json::{Map, Value};

use crate::wire::WireEvent;

/// Visit an object through either the borrowed discriminator scan or the
/// full map reader. Report duplicate keys only after validating the frame.
fn read_object<'de, 'k, T>(
    data: &'de str,
    unique: bool,
    visitor: impl Visitor<'de, Value = (T, Option<&'k str>)>,
) -> serde_json::Result<Option<T>> {
    if !data
        .trim_start_matches([' ', '\t', '\n', '\r'])
        .starts_with('{')
    {
        // The caller parses the unknown payload as a Value, including non-objects.
        return Ok(None);
    }
    let mut json = serde_json::Deserializer::from_str(data);
    let (value, duplicate) = serde::Deserializer::deserialize_map(&mut json, visitor)?;
    json.end()?;
    if let Some(key) = duplicate.filter(|_| unique) {
        return Err(serde::de::Error::custom(format!(
            "duplicate `{key}` discriminator key in stream frame"
        )));
    }
    Ok(Some(value))
}

struct FrameMapVisitor<'k> {
    unique: &'k [&'k str],
    initial_cap: usize,
}

impl<'de, 'k> Visitor<'de> for FrameMapVisitor<'k> {
    type Value = (Map<String, Value>, Option<&'k str>);

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut access: A) -> Result<Self::Value, A::Error> {
        let mut map = Map::with_capacity(self.initial_cap);
        let mut duplicate = None;
        while let Some((key, value)) = access.next_entry::<String, Value>()? {
            let discriminator = self
                .unique
                .iter()
                .copied()
                .find(|candidate| *candidate == key);
            if map.insert(key, value).is_some() {
                duplicate = duplicate.or(discriminator);
            }
        }
        Ok((map, duplicate))
    }
}

fn classify_object<T>(
    data: &str,
    unique: &[&str],
    initial_cap: usize,
    classify: impl FnOnce(Map<String, Value>) -> WireEvent<T>,
) -> WireEvent<T> {
    match read_object(
        data,
        true,
        FrameMapVisitor {
            unique,
            initial_cap,
        },
    ) {
        Err(error) => WireEvent::Corrupt(error),
        Ok(None) => unknown(data, String::new()),
        Ok(Some(map)) => classify(map),
    }
}

/// Single-pass [`classify_tagged_frame`] into a [`Value`].
pub(crate) fn classify_tagged_value(
    data: &str,
    tag: &str,
    is_known_event_type: impl Fn(&str) -> bool,
    initial_cap: usize,
) -> WireEvent<Value> {
    classify_tagged_or_markers_value(data, tag, is_known_event_type, &[], false, initial_cap)
}

/// Single-pass [`classify_chat_completions_frame`] into a [`Value`].
pub(crate) fn classify_chat_completions_value(data: &str) -> WireEvent<Value> {
    classify_object(data, &["object", "choices"], 8, |map| {
        let object = map.get("object").and_then(Value::as_str);
        let has_choices = map.contains_key("choices");
        if object == Some("chat.completion.chunk") || has_choices {
            WireEvent::Known(Value::Object(map))
        } else {
            let event_type = object.unwrap_or_default().to_owned();
            WireEvent::Unknown {
                event_type,
                value: Value::Object(map).into(),
            }
        }
    })
}

/// Single-pass [`classify_marker_keyed_frame`] into a JSON object map.
pub(crate) fn classify_marker_keyed_map(
    data: &str,
    marker_keys: &[&str],
    initial_cap: usize,
) -> WireEvent<Map<String, Value>> {
    classify_object(data, &[], initial_cap, |map| {
        if marker_keys.iter().any(|key| map.contains_key(*key)) {
            WireEvent::Known(map)
        } else {
            let event_type = map.keys().cloned().collect::<Vec<_>>().join(",");
            WireEvent::Unknown {
                event_type,
                value: Value::Object(map).into(),
            }
        }
    })
}

/// Single-pass [`classify_or_untagged`] into a [`Value`]: tagged frames check
/// `is_known_event_type`; untagged objects fall back to `fallback_markers`.
pub(crate) fn classify_tagged_or_markers_value(
    data: &str,
    tag: &str,
    is_known_event_type: impl Fn(&str) -> bool,
    fallback_markers: &[&str],
    require_string_tag: bool,
    initial_cap: usize,
) -> WireEvent<Value> {
    classify_object(data, &[tag], initial_cap, |map| {
        match map.get(tag) {
            Some(Value::String(event_type)) if !is_known_event_type(event_type) => {
                return WireEvent::Unknown {
                    event_type: event_type.clone(),
                    value: Value::Object(map).into(),
                };
            }
            Some(Value::String(_)) => {}
            None if fallback_markers.iter().any(|key| map.contains_key(*key)) => {}
            _ if require_string_tag => {
                return WireEvent::Corrupt(serde::de::Error::custom("the payload names no `type`"));
            }
            _ => {}
        }
        WireEvent::Known(Value::Object(map))
    })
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
    classify_or_untagged(
        data,
        tag,
        is_known_event_type,
        std::convert::identity,
        |data| classify_untyped_line(data.as_bytes()),
    )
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
    let found = match read_object(data, true, Scan(&["object", "choices"])) {
        Ok(Some(found)) => found,
        // Non-object JSON is unrecognized rather than corrupt.
        Ok(None) => return unknown(data, String::new()),
        Err(error) => return WireEvent::Corrupt(error),
    };
    let object = text(found.first().copied().flatten());
    let has_choices = found.get(1).is_some_and(Option::is_some);
    if object.as_deref() == Some("chat.completion.chunk") || has_choices {
        classify_untyped_line(data.as_bytes())
    } else {
        unknown(data, object.unwrap_or_default())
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
    match read_object(data, false, Scan(marker_keys)) {
        Err(error) => WireEvent::Corrupt(error),
        Ok(Some(found)) if found.iter().any(Option::is_some) => {
            classify_untyped_line(data.as_bytes())
        }
        Ok(_) => match serde_json::from_str::<Value>(data) {
            Ok(value) => WireEvent::Unknown {
                event_type: value
                    .as_object()
                    .map(|object| object.keys().cloned().collect::<Vec<_>>().join(","))
                    .unwrap_or_default(),
                value: value.into(),
            },
            Err(error) => WireEvent::Corrupt(error),
        },
    }
}

/// Decode a known envelope from its original bytes so typed fields retain
/// serde's duplicate-key checks. A decoding error is fatal to the reader.
pub(crate) fn decode_known<'de, T: serde::Deserialize<'de>>(
    data: &'de [u8],
) -> serde_json::Result<T> {
    serde_json::from_slice(data)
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
    match decode_known(line) {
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
    match read_object(data, true, Scan(&[tag])) {
        Err(error) => WireEvent::Corrupt(error),
        Ok(None) => unknown(data, String::new()),
        Ok(Some(found)) => match found.first().copied().flatten() {
            None => match untagged(data) {
                WireEvent::Unknown { .. } => classify_untyped_line(data.as_bytes()).map(tagged),
                event => event,
            },
            Some(value) => match text(Some(value)) {
                Some(event_type) if !is_known_event_type(&event_type) => unknown(data, event_type),
                _ => classify_untyped_line(data.as_bytes()).map(tagged),
            },
        },
    }
}

/// `value` when it is a JSON string.
fn text(value: Option<&RawValue>) -> Option<String> {
    serde_json::from_str(value?.get()).ok()
}

/// Reads an object's `keys`, and the first of them that occurs twice.
struct Scan<'k>(&'k [&'k str]);

impl<'de, 'k> Visitor<'de> for Scan<'k> {
    type Value = (Vec<Option<&'de RawValue>>, Option<&'k str>);

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut found = vec![None; self.0.len()];
        let mut duplicate = None;
        while let Some(index) = map.next_key_seed(Key(self.0))? {
            match index.and_then(|index| found.get_mut(index).zip(self.0.get(index))) {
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
