//! The two readers of catalog data: a strict one for a user's override file,
//! which reports every mistake with its path, and a lenient one for
//! models.dev's `api.json`, which skips what it cannot use and says so.

use std::borrow::Cow;
use std::fmt;
use std::sync::Arc;

use serde::de::{DeserializeSeed, Deserializer, IgnoredAny, MapAccess, Visitor};
use serde_json::value::RawValue;

use super::lookup::{self, closest_name};
use super::row::{Row, known_fields};
use super::{Catalog, CatalogError, Entry, KEYS, vendor_of};
use crate::providers::registry::{Format, ProviderId};

/// Object entries in file order, borrowing each value's JSON text.
type Entries<'a> = indexmap::IndexMap<String, &'a RawValue>;

/// The row keys a model the base catalog does not list must set, since an
/// absent one reads as "the model does not": reason, call tools, or read
/// any input.
const NEW_MODEL_NEEDS: [&str; 3] = ["reasoning", "tool_call", "modalities"];

/// Every mistake [`Catalog::from_overrides`] found, in file order.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub struct OverrideErrors(pub Vec<OverrideError>);

impl fmt::Display for OverrideErrors {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "the catalog override file has ")?;
        match self.0.as_slice() {
            [one] => write!(f, "an error: {one}"),
            errors => {
                write!(f, "{} errors:", errors.len())?;
                errors.iter().try_for_each(|error| write!(f, "\n  {error}"))
            }
        }
    }
}

/// One mistake in an override file.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OverrideError {
    /// Where it is: the keys leading to it, joined by `.`
    /// (`antropic`, `anthropic.models.claude-opus-5-5.limits`). Empty for
    /// the file as a whole.
    pub path: String,
    /// What is wrong there.
    pub kind: OverrideErrorKind,
}

/// What is wrong at an [`OverrideError`]'s path.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OverrideErrorKind {
    /// A provider key that is neither a rig vendor nor a models.dev key for
    /// one, with the closest that is.
    UnknownVendor {
        /// The closest known key, if any is close.
        suggestion: Option<&'static str>,
    },
    /// A key rig does not read at that place, with the closest that it does.
    UnknownField {
        /// The closest known key, if any is close.
        suggestion: Option<&'static str>,
    },
    /// A model the catalog the file is laid over does not list, whose row
    /// leaves out keys that would otherwise read as "the model does not".
    /// Most often the id is misspelt.
    NewModel {
        /// The keys the row must set to add the model.
        missing: Vec<&'static str>,
        /// The closest id the catalog lists for that vendor, if any is
        /// close: for a dated snapshot, the model it is a snapshot of.
        suggestion: Option<String>,
    },
    /// A value of the wrong type or form, or text that is not JSON.
    InvalidValue(String),
}

impl fmt::Display for OverrideError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let at = if self.path.is_empty() {
            String::new()
        } else {
            format!("`{}`: ", self.path)
        };
        let hint = |suggestion: Option<&str>| {
            suggestion.map_or_else(String::new, |close| format!("; did you mean `{close}`?"))
        };
        match &self.kind {
            OverrideErrorKind::UnknownVendor { suggestion } => {
                write!(f, "{at}unknown vendor{}", hint(*suggestion))
            }
            OverrideErrorKind::UnknownField { suggestion } => {
                write!(f, "{at}unknown field{}", hint(*suggestion))
            }
            OverrideErrorKind::NewModel {
                missing,
                suggestion,
            } => write!(
                f,
                "{at}not a listed model{}; to add it, set {}",
                hint(suggestion.as_deref()),
                missing
                    .iter()
                    .map(|key| format!("`{key}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            OverrideErrorKind::InvalidValue(message) => write!(f, "{at}{message}"),
        }
    }
}

/// A part of a models.dev file [`Catalog::from_models_dev`] did not read.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Skipped {
    /// The provider key, or `vendor.models.id` for one row.
    pub path: String,
    /// Why it was skipped.
    pub reason: SkipReason,
}

/// Why [`Catalog::from_models_dev`] skipped part of its input.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SkipReason {
    /// The provider is not one rig knows.
    UnknownVendor,
    /// The provider's section, or one model's row, does not read.
    Invalid(String),
}

impl Catalog {
    /// Read a user's override file, laid over `base` afterwards with
    /// [`Self::with_overrides`]. The file is in the shape of
    /// [`Self::from_models_dev`]'s, with each section holding only
    /// `models`, and each row only the keys rig reads plus its hand-entered
    /// facts under `rig`.
    ///
    /// `base` is the catalog the file will be laid over. A row for a model
    /// `base` does not list exactly adds that model, so it must set
    /// `reasoning`, `tool_call` and `modalities`, which an absent key would
    /// otherwise turn into "the model does not". That catches a misspelt
    /// model id, and a dated snapshot id whose row would hide its base
    /// model's facts.
    ///
    /// # Errors
    ///
    /// [`OverrideErrors`] holding every mistake found, each with its path:
    /// an unknown vendor key or field, with the closest known one; a new
    /// model that leaves out a needed key, with the closest listed id; and
    /// a value of the wrong type. Text that is not a JSON object is one
    /// error with an empty path.
    pub fn from_overrides(json: &str, base: &Catalog) -> Result<Catalog, OverrideErrors> {
        let whole = |message: String| {
            OverrideErrors(vec![OverrideError {
                path: String::new(),
                kind: OverrideErrorKind::InvalidValue(message),
            }])
        };
        let sections: Entries<'_> =
            serde_json::from_str(json).map_err(|error| whole(error.to_string()))?;
        let mut errors = Vec::new();
        let mut error = |path: String, kind| errors.push(OverrideError { path, kind });
        let mut catalog = Catalog::default();
        for (key, section) in &sections {
            let Some(provider) = ProviderId::catalog(vendor_of(key)) else {
                let suggestion = closest_name(key, vendor_keys());
                error(key.clone(), OverrideErrorKind::UnknownVendor { suggestion });
                continue;
            };
            let Ok(section) = serde_json::from_str::<Entries<'_>>(section.get()) else {
                error(key.clone(), invalid("expected an object with `models`"));
                continue;
            };
            for field in section.keys().filter(|field| *field != "models") {
                let suggestion = closest_name(field, ["models"]);
                error(
                    format!("{key}.{field}"),
                    OverrideErrorKind::UnknownField { suggestion },
                );
            }
            let Some(models) = section.get("models") else {
                continue;
            };
            let Ok(models) = serde_json::from_str::<Entries<'_>>(models.get()) else {
                error(
                    format!("{key}.models"),
                    invalid("expected an object of model ids"),
                );
                continue;
            };
            for (id, value) in &models {
                let path = format!("{key}.models.{id}");
                let Ok(fields) = serde_json::from_str::<Entries<'_>>(value.get()) else {
                    error(path, invalid("expected an object"));
                    continue;
                };
                let mut problems = Vec::new();
                let row = unknown_fields(&fields, &[], &mut |at, suggestion| {
                    problems.push((
                        format!("{path}.{at}"),
                        OverrideErrorKind::UnknownField { suggestion },
                    ));
                })
                .and_then(|()| {
                    serde_path_to_error::deserialize::<_, Row>(
                        &mut serde_json::Deserializer::from_str(value.get()),
                    )
                    .map_err(|failed| OverrideError {
                        path: failed.path().to_string(),
                        kind: invalid(&failed.into_inner().to_string()),
                    })
                });
                let row = match row {
                    Ok(row) => Some(row),
                    Err(failed) => {
                        let at = failed.path;
                        let at = if at == "." {
                            path.clone()
                        } else {
                            format!("{path}.{at}")
                        };
                        problems.push((at, failed.kind));
                        None
                    }
                };
                if let Some((key, why)) = row.as_ref().and_then(|row| unserved(provider, row)) {
                    problems.push((format!("{path}.{key}"), invalid(&why)));
                }
                if base.exact(provider.vendor(), id).is_none() {
                    let missing: Vec<&'static str> = NEW_MODEL_NEEDS
                        .into_iter()
                        .filter(|needed| !fields.contains_key(*needed))
                        .collect();
                    if !missing.is_empty() {
                        let suggestion = closest_model(base, provider, id);
                        problems.push((
                            path.clone(),
                            OverrideErrorKind::NewModel {
                                missing,
                                suggestion,
                            },
                        ));
                    }
                }
                match (row, problems.is_empty()) {
                    (Some(row), true) => catalog.put(provider, id, row, Row::overlay),
                    _ => problems
                        .into_iter()
                        .for_each(|(path, kind)| error(path, kind)),
                }
            }
        }
        match errors.is_empty() {
            true => Ok(catalog),
            false => Err(OverrideErrors(errors)),
        }
    }

    /// Read models.dev's `api.json`, or a file in its shape: an object of
    /// provider keys, each with a `models` object keyed by model id. A
    /// provider key is a models.dev key (`google`, `amazon-bedrock`) or a
    /// rig vendor name (`gcp.gemini`). Keys rig does not read are ignored,
    /// and a provider rig does not know, or a section or row that does not
    /// read, is skipped and listed, so the rest of the file still loads.
    ///
    /// A row may carry rig's hand-entered facts under `rig`, among them
    /// `format`, the protocol family the model is reached by when that is
    /// not its vendor's own (see [`ProviderId::catalog`]).
    ///
    /// # Errors
    ///
    /// [`CatalogError::Json`] when the text is not a JSON object.
    pub fn from_models_dev(json: &str) -> Result<(Catalog, Vec<Skipped>), CatalogError> {
        struct ModelsSeed<'a> {
            key: &'a str,
            provider: ProviderId,
            entries: &'a mut Vec<Entry>,
            skipped: &'a mut Vec<Skipped>,
        }

        impl<'de> DeserializeSeed<'de> for ModelsSeed<'_> {
            type Value = bool;

            fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<bool, D::Error> {
                deserializer.deserialize_any(self)
            }
        }

        impl<'de> Visitor<'de> for ModelsSeed<'_> {
            type Value = bool;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a map of model ids to model rows")
            }

            fn visit_bool<E>(self, _: bool) -> Result<bool, E> {
                Ok(false)
            }
            fn visit_i64<E>(self, _: i64) -> Result<bool, E> {
                Ok(false)
            }
            fn visit_u64<E>(self, _: u64) -> Result<bool, E> {
                Ok(false)
            }
            fn visit_f64<E>(self, _: f64) -> Result<bool, E> {
                Ok(false)
            }
            fn visit_str<E>(self, _: &str) -> Result<bool, E> {
                Ok(false)
            }
            fn visit_unit<E>(self) -> Result<bool, E> {
                Ok(false)
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<bool, A::Error> {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(false)
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<bool, A::Error> {
                while let Some((id, raw)) = map.next_entry::<Cow<'de, str>, &'de RawValue>()? {
                    let row = match serde_json::from_str::<Row>(raw.get()) {
                        Ok(row) => row,
                        Err(error) => {
                            self.skipped.push(Skipped {
                                path: format!("{}.models.{id}", self.key),
                                reason: SkipReason::Invalid(error.to_string()),
                            });
                            continue;
                        }
                    };
                    if let Some((field, why)) = unserved(self.provider, &row) {
                        self.skipped.push(Skipped {
                            path: format!("{}.models.{id}", self.key),
                            reason: SkipReason::Invalid(format!("`{field}`: {why}")),
                        });
                        continue;
                    }
                    let (spec, entry_row) = row.into_entry(self.provider, id.into_owned());
                    self.entries.push(Entry {
                        row: entry_row,
                        spec: Arc::new(spec),
                    });
                }
                Ok(true)
            }
        }

        struct SectionSeed<'a> {
            key: &'a str,
            provider: ProviderId,
            entries: &'a mut Vec<Entry>,
            skipped: &'a mut Vec<Skipped>,
        }

        impl<'de> DeserializeSeed<'de> for SectionSeed<'_> {
            type Value = bool;

            fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<bool, D::Error> {
                deserializer.deserialize_any(self)
            }
        }

        impl<'de> Visitor<'de> for SectionSeed<'_> {
            type Value = bool;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a provider section object")
            }

            fn visit_bool<E>(self, _: bool) -> Result<bool, E> {
                Ok(false)
            }
            fn visit_i64<E>(self, _: i64) -> Result<bool, E> {
                Ok(false)
            }
            fn visit_u64<E>(self, _: u64) -> Result<bool, E> {
                Ok(false)
            }
            fn visit_f64<E>(self, _: f64) -> Result<bool, E> {
                Ok(false)
            }
            fn visit_str<E>(self, _: &str) -> Result<bool, E> {
                Ok(false)
            }
            fn visit_unit<E>(self) -> Result<bool, E> {
                Ok(false)
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<bool, A::Error> {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(false)
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<bool, A::Error> {
                let mut found_models = false;
                let before_entries = self.entries.len();
                let before_skipped = self.skipped.len();
                while let Some(field) = map.next_key::<Cow<'de, str>>()? {
                    if field == "models" {
                        self.entries.truncate(before_entries);
                        self.skipped.truncate(before_skipped);
                        found_models = map.next_value_seed(ModelsSeed {
                            key: self.key,
                            provider: self.provider,
                            entries: self.entries,
                            skipped: self.skipped,
                        })?;
                    } else {
                        let _ = map.next_value::<IgnoredAny>()?;
                    }
                }
                Ok(found_models)
            }
        }

        struct RootSeed {
            entries: Vec<Entry>,
            skipped: Vec<Skipped>,
        }

        impl<'de> DeserializeSeed<'de> for &mut RootSeed {
            type Value = ();

            fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
                deserializer.deserialize_map(self)
            }
        }

        impl<'de> Visitor<'de> for &mut RootSeed {
            type Value = ();

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a models.dev catalog JSON object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
                while let Some(key) = map.next_key::<Cow<'de, str>>()? {
                    let Some(provider) = ProviderId::catalog(vendor_of(&key)) else {
                        let _ = map.next_value::<IgnoredAny>()?;
                        self.skipped.push(Skipped {
                            path: key.into_owned(),
                            reason: SkipReason::UnknownVendor,
                        });
                        continue;
                    };
                    let before = self.entries.len();
                    let ok = map.next_value_seed(SectionSeed {
                        key: &key,
                        provider,
                        entries: &mut self.entries,
                        skipped: &mut self.skipped,
                    })?;
                    if !ok {
                        self.entries.truncate(before);
                        self.skipped.push(Skipped {
                            path: key.into_owned(),
                            reason: SkipReason::Invalid("no `models` object".to_owned()),
                        });
                    }
                }
                Ok(())
            }
        }

        let mut root = RootSeed {
            entries: Vec::with_capacity((json.len() / 640).min(4096)),
            skipped: Vec::new(),
        };
        let mut de = serde_json::Deserializer::from_str(json);
        root.deserialize(&mut de)?;
        de.end()?;
        Ok((Catalog::from_entries(root.entries), root.skipped))
    }
}

/// The row key that names a protocol family `provider`'s vendor has no
/// endpoint for in this build, and why it does not.
fn unserved(provider: ProviderId, row: &Row) -> Option<(&'static str, String)> {
    let vendor = provider.vendor();
    if let Some(format) = row.format()
        && ProviderId::new(vendor, format).is_none()
    {
        let why = format!("`{vendor}` speaks no {format} endpoint in this build");
        return Some(("rig.format", why));
    }
    // The rule `cargo xtask catalog sync` applies through its `OWN_APIS`,
    // here by registration.
    let google = row.sdk_format() == Some(Format::Gemini)
        && ProviderId::new(vendor, Format::Gemini).is_none();
    google.then(|| {
        let why = format!(
            "`{vendor}` serves the model on Google's API, which this build reaches only at \
             Gemini itself"
        );
        ("provider.npm", why)
    })
}

fn invalid(message: &str) -> OverrideErrorKind {
    OverrideErrorKind::InvalidValue(message.to_owned())
}

/// Report each key of `object`, the object at `path` inside a row, that rig
/// does not read there, then the same for each object below it. An object
/// whose keys are free is not checked, but the objects below it are.
fn unknown_fields(
    object: &Entries<'_>,
    path: &[String],
    report: &mut dyn FnMut(String, Option<&'static str>),
) -> Result<(), OverrideError> {
    // RawValue scans below each object without serde_json's recursion limit.
    if path.len() >= 128 {
        return Err(OverrideError {
            path: path.join("."),
            kind: invalid("catalog override nesting limit exceeded"),
        });
    }
    let keys: Vec<&str> = path.iter().map(String::as_str).collect();
    let known = known_fields(&keys);
    for (key, value) in object {
        let mut at = path.to_vec();
        at.push(key.clone());
        if let Some(known) = &known
            && !known.contains(&key.as_str())
        {
            report(at.join("."), closest_name(key, known.iter().copied()));
            continue;
        }
        if let Ok(inner) = serde_json::from_str::<Entries<'_>>(value.get()) {
            unknown_fields(&inner, &at, report)?;
        } else if let Ok(items) = serde_json::from_str::<Vec<&RawValue>>(value.get()) {
            for (index, item) in items.iter().enumerate() {
                if let Ok(inner) = serde_json::from_str::<Entries<'_>>(item.get()) {
                    let mut at = at.clone();
                    at.push(index.to_string());
                    unknown_fields(&inner, &at, report)?;
                }
            }
        }
    }
    Ok(())
}

/// Every provider key a catalog file may use: rig's vendor names and the
/// models.dev keys that name one.
fn vendor_keys() -> impl Iterator<Item = &'static str> {
    ProviderId::catalog_vendors().chain(KEYS.iter().map(|(models_dev, _)| *models_dev))
}

/// The id `base` lists for `provider`'s vendor that `id` most likely means:
/// the model a dated snapshot id extends, else the closest listed id.
fn closest_model(base: &Catalog, provider: ProviderId, id: &str) -> Option<String> {
    if let Some(found) = base.get_vendor(provider.vendor(), id) {
        return Some(found.spec.id.clone());
    }
    let vendor = provider.vendor();
    let reference = format!("{vendor}/{id}");
    lookup::suggestions(
        &reference,
        base.iter().filter(|spec| spec.provider.vendor() == vendor),
    )
    .into_iter()
    .next()
    .and_then(|close| close.strip_prefix(&format!("{vendor}/")).map(str::to_owned))
}

#[cfg(test)]
mod tests;
