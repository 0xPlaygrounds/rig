//! Lenient zero-copy JSON frame decoding helpers for live voice wires.

use std::borrow::Cow;

use serde::de::{self, Deserialize, Deserializer, IgnoredAny, MapAccess, SeqAccess};

use crate::error::ProviderError;
use crate::json_utils::Field;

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
