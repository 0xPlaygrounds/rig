//! Lenient zero-copy JSON frame decoding helpers for live voice wires.

use std::borrow::Cow;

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

/// Serde visitor helper that skips any JSON token not overridden, yielding
/// `Self::Value::default()` without allocating.
trait Lenient<'de>: Sized {
    type Value: Default;

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Ok(Self::Value::default())
    }
    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Ok(Self::Value::default())
    }
    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Ok(Self::Value::default())
    }
    fn visit_borrowed_str<E: de::Error>(self, _: &'de str) -> Result<Self::Value, E> {
        Ok(Self::Value::default())
    }
    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Ok(Self::Value::default())
    }
    fn visit_string<E: de::Error>(self, _: String) -> Result<Self::Value, E> {
        Ok(Self::Value::default())
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(Self::Value::default())
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(Self::Value::default())
    }
}

struct LenientVisitor<L>(L);

impl<'de, L: Lenient<'de>> Visitor<'de> for LenientVisitor<L> {
    type Value = L::Value;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("any JSON value")
    }
    fn visit_bool<E: de::Error>(self, v: bool) -> Result<Self::Value, E> {
        self.0.visit_bool(v)
    }
    fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
        self.0.visit_i64(v)
    }
    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
        self.0.visit_u64(v)
    }
    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Ok(Self::Value::default())
    }
    fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
        self.0.visit_borrowed_str(v)
    }
    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        self.0.visit_str(v)
    }
    fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
        self.0.visit_string(v)
    }
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(Self::Value::default())
    }
    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(Self::Value::default())
    }
    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
        self.0.visit_seq(seq)
    }
    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
        self.0.visit_map(map)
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

impl<'de: 'a, 'a> Deserialize<'de> for OptStr<'a> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct StrOrIgnore;
        impl<'de> Lenient<'de> for StrOrIgnore {
            type Value = OptStr<'de>;

            fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
                Ok(OptStr(Some(Cow::Borrowed(v))))
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(OptStr(Some(Cow::Owned(v.to_owned()))))
            }
            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(OptStr(Some(Cow::Owned(v))))
            }
        }
        deserializer.deserialize_any(LenientVisitor(StrOrIgnore))
    }
}

/// Optional `u64` JSON field that ignores non-unsigned-integer values without
/// allocating (matching `Value::as_u64`).
#[derive(Default)]
pub(crate) struct OptU64(pub(crate) Option<u64>);

impl<'de> Deserialize<'de> for OptU64 {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct U64OrIgnore;
        impl<'de> Lenient<'de> for U64OrIgnore {
            type Value = OptU64;

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(OptU64(Some(v)))
            }
            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                Ok(OptU64(u64::try_from(v).ok()))
            }
        }
        deserializer.deserialize_any(LenientVisitor(U64OrIgnore))
    }
}

/// Optional `bool` JSON field that ignores non-boolean values without
/// allocating (matching `Value::as_bool`).
#[derive(Default)]
pub(crate) struct OptBool(pub(crate) bool);

impl<'de> Deserialize<'de> for OptBool {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct BoolOrIgnore;
        impl<'de> Lenient<'de> for BoolOrIgnore {
            type Value = OptBool;

            fn visit_bool<E: de::Error>(self, v: bool) -> Result<Self::Value, E> {
                Ok(OptBool(v))
            }
        }
        deserializer.deserialize_any(LenientVisitor(BoolOrIgnore))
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

impl<'de, T: Deserialize<'de>> Deserialize<'de> for OptObj<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ObjOrIgnore<T>(std::marker::PhantomData<T>);
        impl<'de, T: Deserialize<'de>> Lenient<'de> for ObjOrIgnore<T> {
            type Value = OptObj<T>;

            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                T::deserialize(de::value::MapAccessDeserializer::new(map)).map(|v| OptObj(Some(v)))
            }
        }
        deserializer.deserialize_any(LenientVisitor(ObjOrIgnore(std::marker::PhantomData)))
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

impl<'de, T: Deserialize<'de>> Deserialize<'de> for InlineList<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ListOrIgnore<T>(std::marker::PhantomData<T>);
        impl<'de, T: Deserialize<'de>> Lenient<'de> for ListOrIgnore<T> {
            type Value = InlineList<T>;

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let Some(first) = seq.next_element::<T>()? else {
                    return Ok(InlineList::Empty);
                };
                let Some(second) = seq.next_element::<T>()? else {
                    return Ok(InlineList::One(first));
                };
                let mut items = Vec::with_capacity(seq.size_hint().unwrap_or(0).saturating_add(2));
                items.push(first);
                items.push(second);
                while let Some(item) = seq.next_element::<T>()? {
                    items.push(item);
                }
                Ok(InlineList::Many(items))
            }
        }
        deserializer.deserialize_any(LenientVisitor(ListOrIgnore(std::marker::PhantomData)))
    }
}
