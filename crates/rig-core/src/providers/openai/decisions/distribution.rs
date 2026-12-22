//! Typed distribution fields for Decisions answers. Keep repeated members until
//! the answer kind determines how to compare keys and whether to ignore errors.

use std::collections::BTreeMap;

use serde::Deserialize;
use serde::de::{IgnoredAny, MapAccess, Visitor};
use serde_json::Value;
use serde_json::value::RawValue;

use crate::error::ProviderError;

use super::{decode_error, decode_known, number, scrubbed_json_error};

#[derive(Deserialize)]
#[serde(untagged)]
enum Distribution {
    Rows(Vec<Members>),
    Object(Members),
    Null,
    Invalid(IgnoredAny),
}

// A JSON map would discard repeated members before the typed key check.
pub(in crate::providers::openai) struct Members<T = Value>(
    pub(in crate::providers::openai) Vec<(String, T)>,
);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Members<T> {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Collect<T>(std::marker::PhantomData<T>);
        impl<'de, T: Deserialize<'de>> Visitor<'de> for Collect<T> {
            type Value = Members<T>;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a JSON object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut entries = Vec::new();
                while let Some(entry) = map.next_entry()? {
                    entries.push(entry);
                }
                Ok(Members(entries))
            }
        }
        d.deserialize_map(Collect(std::marker::PhantomData))
    }
}

pub(super) fn decode_distribution<K: Ord, const N: usize>(
    distribution: Option<(bool, &RawValue)>,
    index: usize,
    aliases: [&str; N],
    label: impl Fn(String) -> Option<K>,
    value: impl Fn(Value) -> Option<K>,
) -> Result<Option<BTreeMap<K, f64>>, ProviderError> {
    let Some((ordered, raw)) = distribution else {
        return Ok(None);
    };
    let field = if ordered {
        "probabilities"
    } else {
        "distribution"
    };
    let error = |category| decode_error(format_args!("answers[{index}].{field}"), category);
    let mut out = BTreeMap::new();
    let mut insert = |key: Option<K>, probability: Value| {
        let key = key.ok_or_else(|| error("invalid_key"))?;
        let p = number(&probability).ok_or_else(|| error("expected_number"))?;
        if out.insert(key, p).is_some() {
            return Err(error("duplicate_key"));
        }
        Ok(())
    };
    match decode_known(raw.get().as_bytes()).map_err(scrubbed_json_error)? {
        Distribution::Null => return Ok(None),
        Distribution::Object(_) | Distribution::Invalid(_) if ordered => {
            return Err(error("expected_array"));
        }
        Distribution::Object(Members(entries)) => {
            for (key, p) in entries {
                insert(label(key), p)?;
            }
        }
        Distribution::Rows(rows) => {
            for Members(fields) in rows {
                let mut keys = aliases.map(|name| (name, None));
                let mut probability = None;
                let mut foreign = Vec::new();
                for (key, v) in fields {
                    let slot = if key == "probability" {
                        &mut probability
                    } else if let Some((_, slot)) = keys.iter_mut().find(|(name, _)| key == *name) {
                        slot
                    } else {
                        if ordered && matches!(key.as_str(), "choice" | "score" | "level") {
                            foreign.push(v);
                        }
                        continue;
                    };
                    if slot.replace(v).is_some() {
                        return Err(error("duplicate_key"));
                    }
                }
                let missing = || error("missing_field");
                // Readers of the retained rows see only `value`, the last alias of
                // every kind. No alias of any kind may name a different key.
                if ordered && let Some((_, value)) = keys.last() {
                    let value = value.as_ref().ok_or_else(|| error("missing_value"))?;
                    let own = keys.iter().filter_map(|(_, v)| v.as_ref());
                    if own.chain(&foreign).any(|v| v != value) {
                        return Err(error("conflicting_value"));
                    }
                }
                let key = keys.into_iter().find_map(|(_, v)| v).ok_or_else(missing)?;
                let p = probability.ok_or_else(missing)?;
                insert(value(key), p)?;
            }
        }
        Distribution::Invalid(_) => return Err(error("expected_object_or_array")),
    }
    Ok(Some(out))
}
