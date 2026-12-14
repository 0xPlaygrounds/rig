//! Typed distribution fields for Decisions answers. Keep repeated members until
//! the answer kind determines how to compare keys and whether to ignore errors.

use std::collections::BTreeMap;

use serde::Deserialize;
use serde::de::{IgnoredAny, MapAccess, Visitor};
use serde_json::Value;

use crate::error::ProviderError;

use super::{decode_error, number};

#[derive(Deserialize)]
#[serde(untagged)]
pub(super) enum Distribution {
    Rows(Vec<Members>),
    Object(Members),
    Null,
    // A refusal can follow even a malformed or repeated distribution.
    Invalid(IgnoredAny),
    #[serde(skip)]
    Duplicate,
}

// A JSON map would discard repeated members before the typed key check.
pub(super) struct Members(Vec<(String, Value)>);

impl<'de> Deserialize<'de> for Members {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Collect;
        impl<'de> Visitor<'de> for Collect {
            type Value = Members;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a distribution object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Members, A::Error> {
                let mut entries = Vec::new();
                while let Some(entry) = map.next_entry()? {
                    entries.push(entry);
                }
                Ok(Members(entries))
            }
        }
        d.deserialize_map(Collect)
    }
}

pub(super) fn decode_distribution<K: Ord>(
    distribution: Option<&Distribution>,
    index: usize,
    aliases: &[&str],
    label: impl Fn(&str) -> Option<K>,
    value: impl Fn(&Value) -> Option<K>,
) -> Result<Option<BTreeMap<K, f64>>, ProviderError> {
    let error = |category| decode_error(&format!("answers[{index}].distribution"), category);
    let mut out = BTreeMap::new();
    let mut insert = |key: Option<K>, probability: &Value| {
        let key = key.ok_or_else(|| error("invalid_key"))?;
        let p = number(probability).ok_or_else(|| error("expected_number"))?;
        if out.insert(key, p).is_some() {
            return Err(error("duplicate_key"));
        }
        Ok(())
    };
    match distribution {
        None | Some(Distribution::Null) => return Ok(None),
        Some(Distribution::Duplicate) => return Err(error("duplicate_key")),
        Some(Distribution::Object(Members(entries))) => {
            for (key, p) in entries {
                insert(label(key), p)?;
            }
        }
        Some(Distribution::Rows(rows)) => {
            for Members(fields) in rows {
                let mut row = BTreeMap::new();
                for (key, v) in fields {
                    if (key == "probability" || aliases.contains(&key.as_str()))
                        && row.insert(key.as_str(), v).is_some()
                    {
                        return Err(error("duplicate_key"));
                    }
                }
                let key = aliases
                    .iter()
                    .find_map(|&alias| row.get(alias).copied())
                    .ok_or_else(|| error("missing_field"))?;
                let p = row
                    .get("probability")
                    .ok_or_else(|| error("missing_field"))?;
                insert(value(key), p)?;
            }
        }
        Some(Distribution::Invalid(_)) => return Err(error("expected_object_or_array")),
    }
    Ok(Some(out))
}
