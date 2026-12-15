//! The two readers of catalog data: a strict one for a user's override file,
//! which reports every mistake with its path, and a lenient one for
//! models.dev's `api.json`, which skips what it cannot use and says so.

use std::fmt;

use indexmap::IndexMap;
use serde::Deserialize;
use serde_json::value::RawValue;

use super::lookup::{self, closest_name};
use super::row::{Row, known_fields};
use super::{Catalog, CatalogError, KEYS, vendor_of};
use crate::providers::registry::{Format, ProviderId};

/// The row keys a model the base catalog does not list must set, since an
/// absent one reads as "the model does not": reason, call tools, or read
/// any input.
const NEW_MODEL_NEEDS: [&str; 3] = ["reasoning", "tool_call", "modalities"];

/// Every mistake [`Catalog::from_overrides`] found, in file order.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub struct OverrideErrors(pub Vec<OverrideError>);

impl OverrideErrors {
    fn push(&mut self, path: String, kind: OverrideErrorKind) {
        self.0.push(OverrideError { path, kind });
    }
}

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
        if !self.path.is_empty() {
            write!(f, "`{}`: ", self.path)?;
        }
        let (issue, suggestion) = match &self.kind {
            OverrideErrorKind::UnknownVendor { suggestion } => ("unknown vendor", *suggestion),
            OverrideErrorKind::UnknownField { suggestion } => ("unknown field", *suggestion),
            OverrideErrorKind::NewModel { suggestion, .. } => {
                ("not a listed model", suggestion.as_deref())
            }
            OverrideErrorKind::InvalidValue(message) => return f.write_str(message),
        };
        f.write_str(issue)?;
        if let Some(close) = suggestion {
            write!(f, "; did you mean `{close}`?")?;
        }
        if let OverrideErrorKind::NewModel { missing, .. } = &self.kind {
            f.write_str("; to add it, set ")?;
            if !missing.is_empty() {
                write!(f, "`{}`", missing.join("`, `"))?;
            }
        }
        Ok(())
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
        let sections: IndexMap<String, &RawValue> =
            serde_json::from_str(json).map_err(|error| {
                OverrideErrors(vec![OverrideError {
                    path: String::new(),
                    kind: invalid(error.to_string()),
                }])
            })?;
        let mut errors = OverrideErrors(Vec::new());
        let mut catalog = Catalog::default();
        for (key, section) in &sections {
            let Some(provider) = ProviderId::catalog(vendor_of(key)) else {
                let suggestion = closest_name(key, vendor_keys());
                errors.push(key.clone(), OverrideErrorKind::UnknownVendor { suggestion });
                continue;
            };
            let Some(section) = object(section) else {
                errors.push(key.clone(), invalid("expected an object with `models`"));
                continue;
            };
            for field in section.keys().filter(|field| *field != "models") {
                let suggestion = closest_name(field, ["models"]);
                errors.push(
                    format!("{key}.{field}"),
                    OverrideErrorKind::UnknownField { suggestion },
                );
            }
            let Some(models) = section.get("models") else {
                continue;
            };
            let Some(models) = object(models) else {
                errors.push(
                    format!("{key}.models"),
                    invalid("expected an object of model ids"),
                );
                continue;
            };
            for (id, value) in &models {
                let path = format!("{key}.models.{id}");
                let Some(fields) = object(value) else {
                    errors.push(path, invalid("expected an object"));
                    continue;
                };
                let row = unknown_fields(&fields, &[], &path, &mut errors).and_then(|()| {
                    serde_path_to_error::deserialize::<_, Row>(
                        &mut serde_json::Deserializer::from_str(value.get()),
                    )
                    .inspect_err(|failed| {
                        let at = match failed.path().to_string().as_str() {
                            "." => path.clone(),
                            at => format!("{path}.{at}"),
                        };
                        errors.push(at, invalid(failed.inner().to_string()));
                    })
                    .ok()
                });
                if let Some(row) = &row
                    && let Some((key, why)) = unserved(provider, row)
                {
                    errors.push(format!("{path}.{key}"), invalid(why));
                }
                if base.get_exact(provider, id).is_none() {
                    let missing: Vec<&'static str> = NEW_MODEL_NEEDS
                        .into_iter()
                        .filter(|needed| !fields.contains_key(*needed))
                        .collect();
                    if !missing.is_empty() {
                        let suggestion = closest_model(base, provider, id);
                        errors.push(
                            path,
                            OverrideErrorKind::NewModel {
                                missing,
                                suggestion,
                            },
                        );
                    }
                }
                if let Some(row) = row
                    && errors.0.is_empty()
                {
                    catalog.put(provider, id, row, Row::overlay);
                }
            }
        }
        match errors.0.is_empty() {
            true => Ok(catalog),
            false => Err(errors),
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
        #[derive(Deserialize)]
        struct Section<'a> {
            #[serde(borrow)]
            models: Option<IndexMap<String, &'a RawValue>>,
        }
        let sections: IndexMap<String, &RawValue> = serde_json::from_str(json)?;
        let mut skipped = Vec::new();
        let mut skip = |path: String, reason| skipped.push(Skipped { path, reason });
        let mut catalog = Catalog::default();
        for (key, section) in sections {
            let Some(provider) = ProviderId::catalog(vendor_of(&key)) else {
                skip(key, SkipReason::UnknownVendor);
                continue;
            };
            let section = serde_json::from_str::<Section<'_>>(section.get());
            let Some(models) = section.ok().and_then(|section| section.models) else {
                skip(key, SkipReason::Invalid("no `models` object".to_owned()));
                continue;
            };
            for (id, text) in models {
                let reason = match serde_json::from_str::<Row>(text.get()) {
                    Err(error) => error.to_string(),
                    Ok(row) => match unserved(provider, &row) {
                        Some((field, why)) => format!("`{field}`: {why}"),
                        None => {
                            catalog.put(provider, &id, row, Row::overlay);
                            continue;
                        }
                    },
                };
                skip(format!("{key}.models.{id}"), SkipReason::Invalid(reason));
            }
        }
        Ok((catalog, skipped))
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

fn invalid(message: impl Into<String>) -> OverrideErrorKind {
    OverrideErrorKind::InvalidValue(message.into())
}

/// Read an object's fields in file order without decoding their values.
fn object(raw: &RawValue) -> Option<IndexMap<String, &RawValue>> {
    let text = raw.get();
    if !text.starts_with('{') {
        return None;
    }
    serde_json::from_str(text).ok()
}

/// Report each key of `fields`, the object at `path` inside a row, that rig
/// does not read there, then the same for each object below it. An object
/// whose keys are free is not checked, but the objects below it are. Stop
/// before decoding a row that exceeds the nesting limit.
fn unknown_fields(
    fields: &IndexMap<String, &RawValue>,
    path: &[&str],
    row: &str,
    errors: &mut OverrideErrors,
) -> Option<()> {
    // RawValue scans below each object without serde_json's recursion limit.
    if path.len() >= 128 {
        errors.push(
            format!("{row}.{}", path.join(".")),
            invalid("catalog override nesting limit exceeded"),
        );
        return None;
    }
    let known = known_fields(path);
    for (key, value) in fields {
        let at = || [path, &[key.as_str()]].concat();
        if let Some(known) = known
            && !known.contains(&key.as_str())
        {
            let suggestion = closest_name(key, known.iter().copied());
            errors.push(
                format!("{row}.{}", at().join(".")),
                OverrideErrorKind::UnknownField { suggestion },
            );
            continue;
        }
        if let Some(inner) = object(value) {
            unknown_fields(&inner, &at(), row, errors)?;
        } else if value.get().starts_with('[')
            && let Ok(items) = serde_json::from_str::<Vec<&RawValue>>(value.get())
        {
            for (index, item) in items.iter().enumerate() {
                if let Some(inner) = object(item) {
                    let index = index.to_string();
                    let mut item_path = at();
                    item_path.push(&index);
                    unknown_fields(&inner, &item_path, row, errors)?;
                }
            }
        }
    }
    Some(())
}

/// Every provider key a catalog file may use: rig's vendor names and the
/// models.dev keys that name one.
fn vendor_keys() -> impl Iterator<Item = &'static str> {
    ProviderId::catalog_vendors().chain(KEYS.iter().map(|(models_dev, _)| *models_dev))
}

/// The id `base` lists for `provider`'s vendor that `id` most likely means:
/// the model a dated snapshot id extends, else the closest listed id.
fn closest_model(base: &Catalog, provider: ProviderId, id: &str) -> Option<String> {
    let vendor = provider.vendor();
    if let Some(found) = base.matching_entry(vendor, id) {
        return Some(found.id.clone());
    }
    let candidates = base.iter().filter(|spec| spec.provider.vendor() == vendor);
    lookup::suggestions(&format!("{vendor}/{id}"), candidates, false)
        .next()
        .map(|(_, spec)| spec.id.clone())
}

#[cfg(test)]
mod tests;
