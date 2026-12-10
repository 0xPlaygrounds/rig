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

use std::marker::PhantomData;

use serde::de::{DeserializeSeed, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde_json::value::RawValue;
use serde_json::{Map, Number, Value};

use crate::wire::WireEvent;

/// Deserializes any JSON value into [`serde_json::Value`], pre-sizing small
/// objects and arrays to avoid repeated `IndexMap`/`Vec` growth during stream
/// decoding.
struct PreSizedValue;

impl<'de> DeserializeSeed<'de> for PreSizedValue {
    type Value = Value;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for PreSizedValue {
    type Value = Value;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("any valid JSON value")
    }

    fn visit_bool<E>(self, v: bool) -> Result<Value, E> {
        Ok(Value::Bool(v))
    }

    fn visit_i64<E>(self, v: i64) -> Result<Value, E> {
        Ok(Value::Number(v.into()))
    }

    fn visit_u64<E>(self, v: u64) -> Result<Value, E> {
        Ok(Value::Number(v.into()))
    }

    fn visit_f64<E>(self, v: f64) -> Result<Value, E> {
        Ok(Number::from_f64(v).map_or(Value::Null, Value::Number))
    }

    fn visit_str<E>(self, v: &str) -> Result<Value, E> {
        Ok(Value::String(v.to_owned()))
    }

    fn visit_string<E>(self, v: String) -> Result<Value, E> {
        Ok(Value::String(v))
    }

    fn visit_none<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_some<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<Value, D::Error> {
        deserializer.deserialize_any(self)
    }

    fn visit_unit<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
        let Some(first) = seq.next_element_seed(PreSizedValue)? else {
            return Ok(Value::Array(Vec::new()));
        };
        let Some(second) = seq.next_element_seed(PreSizedValue)? else {
            return Ok(Value::Array(vec![first]));
        };
        let mut vec = Vec::with_capacity(4);
        vec.push(first);
        vec.push(second);
        while let Some(elem) = seq.next_element_seed(PreSizedValue)? {
            vec.push(elem);
        }
        Ok(Value::Array(vec))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut access: A) -> Result<Value, A::Error> {
        let Some(first_key) = access.next_key::<String>()? else {
            return Ok(Value::Object(Map::new()));
        };
        let first_val = access.next_value_seed(PreSizedValue)?;
        if first_key == "$serde_json::private::Number"
            && let Value::String(ref raw) = first_val
            && let Ok(num) = serde_json::from_str::<Number>(raw)
        {
            return Ok(Value::Number(num));
        }
        let Some(second_key) = access.next_key::<String>()? else {
            let mut map = Map::with_capacity(1);
            map.insert(first_key, first_val);
            return Ok(Value::Object(map));
        };
        let second_val = access.next_value_seed(PreSizedValue)?;
        let mut map = Map::with_capacity(4);
        map.insert(first_key, first_val);
        map.insert(second_key, second_val);
        while let Some((key, value)) =
            access.next_entry_seed(PhantomData::<String>, PreSizedValue)?
        {
            map.insert(key, value);
        }
        Ok(Value::Object(map))
    }
}

enum ParsedFrame {
    Other(Value),
    Object { map: Map<String, Value>, seen: u32 },
}

struct FrameMapVisitor<'k> {
    keys: &'k [&'k str],
    unique: bool,
    initial_cap: usize,
}

impl<'de, 'k> Visitor<'de> for FrameMapVisitor<'k> {
    type Value = (Map<String, Value>, u32, Option<&'k str>);

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut access: A) -> Result<Self::Value, A::Error> {
        let mut map = Map::with_capacity(self.initial_cap);
        let mut seen: u32 = 0;
        let mut duplicate = None;
        while let Some((key, value)) =
            access.next_entry_seed(PhantomData::<String>, PreSizedValue)?
        {
            if let Some(index) = self.keys.iter().position(|candidate| *candidate == key) {
                let bit = 1u32 << index;
                if self.unique && (seen & bit) != 0 {
                    duplicate = duplicate.or(self.keys.get(index).copied());
                }
                seen |= bit;
            }
            map.insert(key, value);
        }
        Ok((map, seen, duplicate))
    }
}

fn parse_frame_value(
    data: &str,
    keys: &[&str],
    unique: bool,
    initial_cap: usize,
) -> Result<ParsedFrame, serde_json::Error> {
    let mut json = serde_json::Deserializer::from_str(data);
    let parsed = if data
        .trim_start_matches([' ', '\t', '\n', '\r'])
        .starts_with('{')
    {
        let (map, seen, duplicate) = serde::Deserializer::deserialize_map(
            &mut json,
            FrameMapVisitor {
                keys,
                unique,
                initial_cap,
            },
        )?;
        json.end()?;
        if let Some(key) = duplicate {
            return Err(serde::de::Error::custom(format!(
                "duplicate `{key}` discriminator key in stream frame"
            )));
        }
        ParsedFrame::Object { map, seen }
    } else {
        let value = serde::Deserializer::deserialize_any(&mut json, PreSizedValue)?;
        json.end()?;
        ParsedFrame::Other(value)
    };
    Ok(parsed)
}

/// Single-pass [`classify_tagged_frame`] into a [`Value`].
pub(crate) fn classify_tagged_value(
    data: &str,
    tag: &str,
    is_known_event_type: impl Fn(&str) -> bool,
    initial_cap: usize,
) -> WireEvent<Value> {
    match parse_frame_value(data, &[tag], true, initial_cap) {
        Err(error) => WireEvent::Corrupt(error),
        Ok(ParsedFrame::Other(value)) => WireEvent::Unknown {
            event_type: String::new(),
            value: value.into(),
        },
        Ok(ParsedFrame::Object { map, .. }) => {
            if let Some(event_type) = map.get(tag).and_then(Value::as_str)
                && !is_known_event_type(event_type)
            {
                let event_type = event_type.to_owned();
                return WireEvent::Unknown {
                    event_type,
                    value: Value::Object(map).into(),
                };
            }
            WireEvent::Known(Value::Object(map))
        }
    }
}

/// Single-pass [`classify_chat_completions_frame`] into a [`Value`].
pub(crate) fn classify_chat_completions_value(data: &str) -> WireEvent<Value> {
    match parse_frame_value(data, &["object", "choices"], true, 8) {
        Err(error) => WireEvent::Corrupt(error),
        Ok(ParsedFrame::Other(value)) => WireEvent::Unknown {
            event_type: String::new(),
            value: value.into(),
        },
        Ok(ParsedFrame::Object { map, seen }) => {
            let object = map.get("object").and_then(Value::as_str);
            let has_choices = (seen & 2) != 0;
            if object == Some("chat.completion.chunk") || has_choices {
                WireEvent::Known(Value::Object(map))
            } else {
                let event_type = object.unwrap_or_default().to_owned();
                WireEvent::Unknown {
                    event_type,
                    value: Value::Object(map).into(),
                }
            }
        }
    }
}

/// Single-pass [`classify_marker_keyed_frame`] into a JSON object map.
pub(crate) fn classify_marker_keyed_map(
    data: &str,
    marker_keys: &[&str],
    initial_cap: usize,
) -> WireEvent<Map<String, Value>> {
    match parse_frame_value(data, marker_keys, false, initial_cap) {
        Err(error) => WireEvent::Corrupt(error),
        Ok(ParsedFrame::Other(value)) => WireEvent::Unknown {
            event_type: String::new(),
            value: value.into(),
        },
        Ok(ParsedFrame::Object { map, seen }) => {
            if seen != 0 {
                WireEvent::Known(map)
            } else {
                let event_type = map.keys().cloned().collect::<Vec<_>>().join(",");
                WireEvent::Unknown {
                    event_type,
                    value: Value::Object(map).into(),
                }
            }
        }
    }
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
    match parse_frame_value(data, &[tag], true, initial_cap) {
        Err(error) => WireEvent::Corrupt(error),
        Ok(ParsedFrame::Other(value)) => WireEvent::Unknown {
            event_type: String::new(),
            value: value.into(),
        },
        Ok(ParsedFrame::Object { map, seen }) => {
            let has_tag = (seen & 1) != 0;
            if has_tag {
                match map.get(tag).and_then(Value::as_str) {
                    Some(event_type) if !is_known_event_type(event_type) => {
                        let event_type = event_type.to_owned();
                        WireEvent::Unknown {
                            event_type,
                            value: Value::Object(map).into(),
                        }
                    }
                    Some(_) => WireEvent::Known(Value::Object(map)),
                    None if require_string_tag => {
                        WireEvent::Corrupt(serde::de::Error::custom("the payload names no `type`"))
                    }
                    None => WireEvent::Known(Value::Object(map)),
                }
            } else if fallback_markers.iter().any(|key| map.contains_key(*key))
                || !require_string_tag
            {
                WireEvent::Known(Value::Object(map))
            } else {
                WireEvent::Corrupt(serde::de::Error::custom("the payload names no `type`"))
            }
        }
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
        Ok(Some(found)) => match text(found.first().copied().flatten()) {
            Some(event_type) if !is_known_event_type(&event_type) => unknown(data, event_type),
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
    match scan(data, marker_keys, false) {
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

/// The first value of each scanned key, in key order, as the frame's text;
/// `None` when the object lacks the key.
type Found<'a> = Vec<Option<&'a RawValue>>;

/// `value` when it is a JSON string.
fn text(value: Option<&RawValue>) -> Option<String> {
    serde_json::from_str(value?.get()).ok()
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
