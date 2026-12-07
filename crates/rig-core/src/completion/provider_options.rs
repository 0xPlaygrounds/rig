//! Typed per-provider request options and reply extras. A provider's
//! [`ProviderExtension`] marker names its key, its serialize-only `Options`
//! and its `Extras` view of a reply. [`ProviderOptions`] holds entries for
//! several providers at once, and each wire reads only the entry named by
//! its own provider.
//!
//! An entry is an object of sections: [`SHARED`] (`"*"`) for fields every
//! route of the provider spells the same, and one section per route, named
//! by its API (`"openai.chat"`, `"openai.responses"`). A wire merges `"*"`,
//! then the section of the route it encodes, at the top level of the body,
//! above the mapped generation options and below `additional_params`. A
//! section for another route is skipped.
//!
//! A caller names the provider by its marker and edits that provider's
//! default options in a closure, so [`ProviderOptions::set`] and
//! `CompletionRequest::provider_option` need no other import and no `?`.
//! Each section the options write replaces that section of the provider's
//! entry and keeps its other sections. Options that do not serialize fail
//! the request's encode.
//!
//! The entries are plain data: what a wire cannot send is the wire's own
//! answer ([`ReplayTarget::refused_fields`](crate::completion::ReplayTarget::refused_fields)),
//! so a request refuses the same fields before and after serialization.
//!
//! ```
//! use rig_core::completion::CompletionRequest;
//! use rig_core::providers::openrouter::extension::OpenRouterExt;
//!
//! let request =
//!     CompletionRequest::new("hi").provider_option::<OpenRouterExt>(|o| o.session_id("s-1"));
//! assert!(request.provider_options.contains::<OpenRouterExt>());
//! ```

use std::collections::BTreeMap;
use std::fmt;
use std::panic::{RefUnwindSafe, UnwindSafe};
use std::sync::Arc;

use serde::ser::SerializeStruct;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

use crate::json_utils::remove_preserving_order;
use crate::message::Api;

/// The section every route of a provider reads.
pub const SHARED: &str = "*";

/// A provider's typed request options and reply extras.
pub trait ProviderExtension {
    /// The provider's key: the name its wires report as
    /// [`ReplayTarget::provider`](crate::completion::ReplayTarget::provider) and stamp on a reply's `Origin`.
    ///
    /// Stable API from 0.44: requests store provider options under this
    /// key, and the model catalog files the provider's models under it, so
    /// rig does not rename a provider's key in a minor release.
    const PROVIDER: &'static str;
    /// The request options: an object of sections, [`SHARED`] and route API
    /// names, each an object of body keys. Serialize-only: the body keys
    /// they write are their only output. Several providers may name the
    /// same type.
    type Options: Default + Serialize;
    /// The typed view of a reply's `raw` document.
    type Extras: ReplyExtras;
}

/// The request options of a provider that has no typed request option.
/// They serialize to an object with no section, so storing them leaves no
/// entry.
///
/// ```
/// use rig_core::completion::{NoOptions, ProviderOptions};
/// use rig_core::providers::deepseek::extension::DeepSeekExt;
///
/// let options = ProviderOptions::new().with::<DeepSeekExt>(&NoOptions)?;
/// assert!(options.is_empty());
/// # Ok::<(), rig_core::completion::OptionsError>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NoOptions;

impl Serialize for NoOptions {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_struct("NoOptions", 0)?.end()
    }
}

/// A typed view of a reply's provider document.
pub trait ReplyExtras: Sized {
    /// Read the view from `raw`, the reply's document on `api`.
    ///
    /// # Errors
    ///
    /// When `raw` does not hold the view's shape.
    fn from_reply(api: &Api, raw: &Value) -> Result<Self, serde_json::Error>;
}

/// The value at `pointer` in a reply document, read as `T`: `None` when it
/// is absent, `null` or an empty list, which a unary body may state where
/// the document a stream rebuilds omits it. Every `Extras` type's
/// `from_reply` reads its fields this way.
///
/// # Errors
///
/// When the value is present but is not a `T`.
pub(crate) fn reply_field<T: serde::de::DeserializeOwned>(
    raw: &Value,
    pointer: &str,
) -> Result<Option<T>, serde_json::Error> {
    match raw.pointer(pointer) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(items)) if items.is_empty() => Ok(None),
        Some(value) => crate::json_utils::from_value(value).map(Some),
    }
}

/// Why a provider's options cannot be stored.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum OptionsError {
    /// The options failed to serialize.
    #[error("{provider} options do not serialize: {source}")]
    Serialize {
        /// The provider key.
        provider: &'static str,
        /// The serializer's error.
        #[source]
        source: serde_json::Error,
    },
    /// The options are not an object whose every value is an object.
    #[error("{provider} options must serialize to an object of sections, each an object")]
    NotSections {
        /// The provider key.
        provider: &'static str,
    },
}

/// One provider's entry: its sections, never empty, or the error its
/// options failed to serialize with.
#[derive(Clone, PartialEq)]
enum Entry {
    Sections(Map<String, Value>),
    Failed(Failure),
}

/// The error of options that did not serialize. It is never mutated once
/// made, so a request holding it stays unwind safe although
/// `serde_json::Error` is not. Two are equal when they read the same.
#[derive(Clone)]
struct Failure(Arc<OptionsError>);

impl UnwindSafe for Failure {}
impl RefUnwindSafe for Failure {}

impl PartialEq for Failure {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_string() == other.0.to_string()
    }
}

impl Entry {
    /// The sections, when the options serialized.
    fn sections(&self) -> Option<&Map<String, Value>> {
        match self {
            Self::Sections(sections) => Some(sections),
            Self::Failed(_) => None,
        }
    }
}

/// `P`'s `options` as sections, empty when they write no field.
fn sections_of<P: ProviderExtension>(
    options: &P::Options,
) -> Result<Map<String, Value>, OptionsError> {
    let provider = P::PROVIDER;
    let value = serde_json::to_value(options)
        .map_err(|source| OptionsError::Serialize { provider, source })?;
    let Value::Object(sections) = value else {
        return Err(OptionsError::NotSections { provider });
    };
    non_empty_sections(sections).ok_or(OptionsError::NotSections { provider })
}

/// Typed options for several providers, one entry per provider key, each
/// an object of non-empty sections. Each wire reads only the entry named by
/// its own provider. The entries are plain data: equality and the
/// serialized form are the sections, and two equal values are refused the
/// same fields by the same wire.
///
/// An entry [`Self::set`] stores from options that do not serialize holds
/// the [`OptionsError`] instead of sections. It fails the encode of every
/// request that carries it, whichever provider the request goes to, and it
/// fails serializing this value, so the error is never dropped. It stays
/// under [`Self::overlay`], and goes when [`Self::remove`] takes it out or
/// when [`Self::set`], [`Self::insert`] or [`Self::with`] stores options
/// that serialize for the same provider. Two failed entries are equal when
/// their errors read the same.
#[derive(Clone, Default, PartialEq)]
pub struct ProviderOptions(BTreeMap<String, Entry>);

impl ProviderOptions {
    /// No entry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Store each section `options` write in `P`'s entry, in place of the
    /// section of that name and beside every other. Options that write no
    /// field change no section. A failed entry of `P` is replaced by the
    /// sections, and removed when `options` write no field, so `Ok` never
    /// leaves a failed entry of `P` behind.
    ///
    /// # Errors
    ///
    /// When `options` does not serialize to an object of object sections.
    /// The entry is then left as it was.
    pub fn insert<P: ProviderExtension>(
        &mut self,
        options: &P::Options,
    ) -> Result<&mut Self, OptionsError> {
        let sections = sections_of::<P>(options)?;
        self.store(P::PROVIDER, sections);
        Ok(self)
    }

    /// `self` with each section the options `edit` returns stored in `P`'s
    /// entry, as [`Self::insert`] stores them. `edit` receives `P`'s default
    /// options, so the caller names only the provider's marker.
    ///
    /// It cannot fail: options that do not serialize to an object of object
    /// sections are stored as a failed entry in place of `P`'s entry, which
    /// fails the encode of a request that carries it with the
    /// [`OptionsError`] as the source. [`Self::with`] reports the same error
    /// at once.
    ///
    /// ```
    /// use rig_core::completion::ProviderOptions;
    /// use rig_core::providers::openrouter::extension::OpenRouterExt;
    ///
    /// let options = ProviderOptions::new().set::<OpenRouterExt>(|o| o.session_id("s-1"));
    /// assert!(options.contains::<OpenRouterExt>());
    /// ```
    pub fn set<P: ProviderExtension>(
        mut self,
        edit: impl FnOnce(P::Options) -> P::Options,
    ) -> Self {
        match sections_of::<P>(&edit(P::Options::default())) {
            Ok(sections) => self.store(P::PROVIDER, sections),
            Err(error) => {
                let failed = Entry::Failed(Failure(Arc::new(error)));
                self.0.insert(P::PROVIDER.to_owned(), failed);
            }
        }
        self
    }

    /// `self` with the sections of `options` stored in `P`'s entry. See
    /// [`Self::insert`].
    ///
    /// # Errors
    ///
    /// As [`Self::insert`].
    pub fn with<P: ProviderExtension>(
        mut self,
        options: &P::Options,
    ) -> Result<Self, OptionsError> {
        self.insert::<P>(options)?;
        Ok(self)
    }

    /// Store `sections` in `provider`'s entry: each replaces the section of
    /// that name. They take the place of a failed entry, which is removed
    /// when there are none.
    fn store(&mut self, provider: &str, sections: Map<String, Value>) {
        match self.0.get_mut(provider) {
            Some(Entry::Sections(under)) => under.extend(sections),
            _ if sections.is_empty() => {
                self.0.remove(provider);
            }
            _ => {
                self.0
                    .insert(provider.to_owned(), Entry::Sections(sections));
            }
        }
    }

    /// `P`'s sections as the wire receives them, when it has an entry.
    /// `None` for a failed entry ([`Self::set`]).
    pub fn get<P: ProviderExtension>(&self) -> Option<&Map<String, Value>> {
        self.sections(P::PROVIDER)
    }

    /// Remove `P`'s entry.
    pub fn remove<P: ProviderExtension>(&mut self) {
        self.0.remove(P::PROVIDER);
    }

    /// Whether `P` has an entry.
    pub fn contains<P: ProviderExtension>(&self) -> bool {
        self.0.contains_key(P::PROVIDER)
    }

    /// Whether no provider has an entry.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// `self` with each section of `over` in place of its own of the same
    /// provider and name, and every other section kept. An agent's options
    /// overlaid with a run's give the run's section wherever the run names
    /// one. A failed entry on either side stays failed, the earlier one when
    /// both are, so overlaying is associative.
    pub fn overlay(mut self, over: &ProviderOptions) -> ProviderOptions {
        for (provider, entry) in &over.0 {
            match (self.0.get(provider), entry) {
                (Some(Entry::Failed(_)), _) => {}
                (_, Entry::Sections(sections)) => self.store(provider, sections.clone()),
                (_, Entry::Failed(_)) => {
                    self.0.insert(provider.clone(), entry.clone());
                }
            }
        }
        self
    }

    /// Whether `other` is equal and lists every object's keys in the same
    /// order. Equality alone ignores key order, which a wire's refusals can
    /// follow when `serde_json` keeps insertion order.
    pub(crate) fn eq_with_order(&self, other: &Self) -> bool {
        self == other
            && self.0.values().zip(other.0.values()).all(|entries| {
                let (Entry::Sections(a), Entry::Sections(b)) = entries else {
                    return true;
                };
                same_key_order(a, b)
            })
    }

    /// The sections of `provider`'s entry.
    pub(crate) fn sections(&self, provider: &str) -> Option<&Map<String, Value>> {
        self.0.get(provider).and_then(Entry::sections)
    }

    /// The error of the first entry whose options did not serialize.
    pub(crate) fn failure(&self) -> Option<&Arc<OptionsError>> {
        self.0.values().find_map(|entry| match entry {
            Entry::Failed(Failure(error)) => Some(error),
            Entry::Sections(_) => None,
        })
    }

    /// Remove `field` from the `sections` of `provider`'s entry, then each
    /// section left empty, then the entry when no section is left, as
    /// deserializing does.
    pub(crate) fn remove_field(&mut self, provider: &str, sections: &[&str], field: &str) {
        let Some(Entry::Sections(entry)) = self.0.get_mut(provider) else {
            return;
        };
        for section in sections {
            if let Some(Value::Object(fields)) = entry.get_mut(*section) {
                remove_preserving_order(fields, field);
                if fields.is_empty() {
                    remove_preserving_order(entry, section);
                }
            }
        }
        if entry.is_empty() {
            self.0.remove(provider);
        }
    }
}

/// `sections` without its empty sections, or `None` when one is not an
/// object.
fn non_empty_sections(sections: Map<String, Value>) -> Option<Map<String, Value>> {
    sections
        .into_iter()
        .filter(|(_, section)| !section.as_object().is_some_and(Map::is_empty))
        .map(|(name, section)| section.is_object().then_some((name, section)))
        .collect()
}

/// Whether two equal objects list their keys in the same order, at every
/// depth.
fn same_key_order(a: &Map<String, Value>, b: &Map<String, Value>) -> bool {
    a.iter()
        .zip(b)
        .all(|((a_key, a), (b_key, b))| a_key == b_key && same_value_order(a, b))
}

/// [`same_key_order`] for each object two equal values hold.
fn same_value_order(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Object(a), Value::Object(b)) => same_key_order(a, b),
        (Value::Array(a), Value::Array(b)) => a.iter().zip(b).all(|(a, b)| same_value_order(a, b)),
        _ => true,
    }
}

impl fmt::Debug for Entry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sections(sections) => sections.fmt(f),
            Self::Failed(Failure(error)) => {
                f.debug_tuple("Failed").field(&error.to_string()).finish()
            }
        }
    }
}

impl fmt::Debug for ProviderOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(&self.0).finish()
    }
}

impl Serialize for ProviderOptions {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if let Some(error) = self.failure() {
            return Err(serde::ser::Error::custom(error));
        }
        serializer.collect_map(
            self.0
                .iter()
                .filter_map(|(provider, entry)| Some((provider, entry.sections()?))),
        )
    }
}

impl<'de> Deserialize<'de> for ProviderOptions {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let entries = BTreeMap::<String, Map<String, Value>>::deserialize(deserializer)?;
        let mut options = BTreeMap::new();
        for (provider, sections) in entries {
            let sections = non_empty_sections(sections).ok_or_else(|| {
                serde::de::Error::custom(format!(
                    "{provider} options must be an object of sections, each an object"
                ))
            })?;
            if !sections.is_empty() {
                options.insert(provider, Entry::Sections(sections));
            }
        }
        Ok(Self(options))
    }
}

#[cfg(test)]
mod tests;
