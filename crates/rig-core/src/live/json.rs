//! Lenient zero-copy JSON frame decoding helpers for live voice wires.

use std::borrow::Cow;
use std::marker::PhantomData;

use serde::de::{self, Deserialize, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};

use crate::error::ProviderError;

/// Parse a live JSON frame directly into a borrowed typed object `T` without
/// building a `serde_json::Value` DOM tree. Valid non-object JSON (such as
/// `null` or `[]`) returns `Ok(None)` without allocating; invalid JSON fails
/// with the live JSON parse error.
pub(crate) fn parse_object<'a, T: Deserialize<'a>>(
    frame: &'a str,
) -> Result<Option<T>, ProviderError> {
    let err = |error: serde_json::Error| {
        let category = match error.classify() {
            serde_json::error::Category::Io => "io",
            serde_json::error::Category::Syntax => "syntax",
            serde_json::error::Category::Data => "data",
            serde_json::error::Category::Eof => "eof",
        };
        ProviderError::Response(format!(
            "a live event that is not JSON ({category} at line {} column {})",
            error.line(),
            error.column()
        ))
    };
    if frame.trim_start().as_bytes().first() == Some(&b'{') {
        serde_json::from_str::<T>(frame).map(Some).map_err(err)
    } else {
        serde_json::from_str::<IgnoredAny>(frame)
            .map(|_| None)
            .map_err(err)
    }
}

/// A field accepts one JSON shape. Consume other shapes and return the default,
/// but propagate errors within a matching object or array.
trait Field<'de>: Default {
    fn read<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(FieldVisitor::<Self>(PhantomData))
    }

    fn from_bool(_: bool) -> Self {
        Self::default()
    }
    fn from_u64(_: u64) -> Self {
        Self::default()
    }
    // Defer copying a transient string until the field accepts it.
    fn from_text(_: impl FnOnce() -> Cow<'de, str>) -> Self {
        Self::default()
    }
    fn from_seq<A: SeqAccess<'de>>(seq: A) -> Result<Self, A::Error> {
        IgnoredAny.visit_seq(seq)?;
        Ok(Self::default())
    }
    fn from_map<A: MapAccess<'de>>(map: A) -> Result<Self, A::Error> {
        IgnoredAny.visit_map(map)?;
        Ok(Self::default())
    }
}

struct FieldVisitor<T>(PhantomData<T>);

impl<'de, T: Field<'de>> Visitor<'de> for FieldVisitor<T> {
    type Value = T;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("any JSON value")
    }
    fn visit_bool<E: de::Error>(self, v: bool) -> Result<T, E> {
        Ok(T::from_bool(v))
    }
    fn visit_i64<E: de::Error>(self, v: i64) -> Result<T, E> {
        Ok(u64::try_from(v).map(T::from_u64).unwrap_or_default())
    }
    fn visit_u64<E: de::Error>(self, v: u64) -> Result<T, E> {
        Ok(T::from_u64(v))
    }
    fn visit_f64<E: de::Error>(self, _: f64) -> Result<T, E> {
        Ok(T::default())
    }
    fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<T, E> {
        Ok(T::from_text(|| Cow::Borrowed(v)))
    }
    fn visit_str<E: de::Error>(self, v: &str) -> Result<T, E> {
        Ok(T::from_text(|| Cow::Owned(v.to_owned())))
    }
    fn visit_string<E: de::Error>(self, v: String) -> Result<T, E> {
        Ok(T::from_text(|| Cow::Owned(v)))
    }
    fn visit_unit<E: de::Error>(self) -> Result<T, E> {
        Ok(T::default())
    }
    fn visit_none<E: de::Error>(self) -> Result<T, E> {
        Ok(T::default())
    }
    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<T, A::Error> {
        T::from_seq(seq)
    }
    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<T, A::Error> {
        T::from_map(map)
    }
}

/// Zero-copy borrowed JSON string field that ignores non-string JSON values
/// without allocating (matching `Value::as_str`).
#[derive(Default)]
pub(crate) struct OptStr<'a>(pub(crate) Option<Cow<'a, str>>);

impl<'a> OptStr<'a> {
    pub(crate) fn as_str(&self) -> &str {
        self.0.as_deref().unwrap_or_default()
    }

    pub(crate) fn as_option(&self) -> Option<&str> {
        self.0.as_deref()
    }

    pub(crate) fn into_owned(self) -> String {
        self.0.map(Cow::into_owned).unwrap_or_default()
    }
}

impl<'de: 'a, 'a> Field<'de> for OptStr<'a> {
    fn from_text(text: impl FnOnce() -> Cow<'de, str>) -> Self {
        Self(Some(text()))
    }
}

impl<'de: 'a, 'a> Deserialize<'de> for OptStr<'a> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::read(deserializer)
    }
}

/// Optional `u64` JSON field that ignores non-unsigned-integer values without
/// allocating (matching `Value::as_u64`).
#[derive(Default)]
pub(crate) struct OptU64(pub(crate) Option<u64>);

impl<'de> Field<'de> for OptU64 {
    fn from_u64(v: u64) -> Self {
        Self(Some(v))
    }
}

impl<'de> Deserialize<'de> for OptU64 {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::read(deserializer)
    }
}

/// Optional `bool` JSON field that ignores non-boolean values without
/// allocating (matching `Value::as_bool`).
#[derive(Default)]
pub(crate) struct OptBool(pub(crate) bool);

impl<'de> Field<'de> for OptBool {
    fn from_bool(v: bool) -> Self {
        Self(v)
    }
}

impl<'de> Deserialize<'de> for OptBool {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::read(deserializer)
    }
}

/// Optional nested JSON object that ignores non-object values without
/// allocating (matching `Value::pointer` through sub-objects).
pub(crate) struct OptObj<T>(pub(crate) Option<T>);

impl<T> Default for OptObj<T> {
    fn default() -> Self {
        Self(None)
    }
}

impl<'de, T: Deserialize<'de>> Field<'de> for OptObj<T> {
    fn from_map<A: MapAccess<'de>>(map: A) -> Result<Self, A::Error> {
        T::deserialize(de::value::MapAccessDeserializer::new(map)).map(|v| Self(Some(v)))
    }
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for OptObj<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::read(deserializer)
    }
}

/// Optional JSON array storing 0 or 1 element inline on the stack (zero heap
/// allocation for single-element arrays such as Gemini `modelTurn.parts`),
/// ignoring non-array JSON values.
#[derive(Default)]
pub(crate) enum InlineList<T> {
    #[default]
    Empty,
    One(T),
    Many(Vec<T>),
}

impl<T> InlineList<T> {
    pub(crate) fn as_slice(&self) -> &[T] {
        match self {
            Self::Empty => &[],
            Self::One(item) => std::slice::from_ref(item),
            Self::Many(items) => items.as_slice(),
        }
    }
}

impl<'de, T: Deserialize<'de>> Field<'de> for InlineList<T> {
    fn from_seq<A: SeqAccess<'de>>(mut seq: A) -> Result<Self, A::Error> {
        let Some(first) = seq.next_element::<T>()? else {
            return Ok(Self::Empty);
        };
        let Some(second) = seq.next_element::<T>()? else {
            return Ok(Self::One(first));
        };
        let mut items = Vec::with_capacity(seq.size_hint().unwrap_or(0).saturating_add(2));
        items.push(first);
        items.push(second);
        while let Some(item) = seq.next_element::<T>()? {
            items.push(item);
        }
        Ok(Self::Many(items))
    }
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for InlineList<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::read(deserializer)
    }
}
