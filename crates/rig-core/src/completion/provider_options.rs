//! Typed per-provider request options and reply extras. A provider's
//! [`ProviderExtension`] marker names its key and its `Extras` view of a
//! reply. Its request options are typed keys: [`Opt`] for one value,
//! [`MapOpt`] for a string-keyed map, each declared once as a `pub const`
//! of a schema marker. A provider accepts a schema's keys by implementing
//! [`Supports`], which names the section it reads them from, so a gateway or
//! a companion crate reuses another provider's keys without copying them.
//!
//! [`ProviderOptions`] holds entries for several providers at once. An
//! entry is a set of sections: [`SHARED`] (`"*"`) for fields every route of
//! the provider spells the same, and one per route, named by its API
//! (`"openai.chat"`, `"openai.responses"`). Each section maps an RFC 6901
//! JSON pointer (`/reasoning/summary`) to the value set there. A wire reads
//! only its own provider's entry: `"*"`, then the section of the route it
//! encodes, expanded into body objects at the top level of the body, above
//! the mapped generation options and below `additional_params`.
//!
//! Overlaying replaces values pointer by pointer, so an agent's
//! `reasoning.summary` survives a run that sets `top_logprobs` in the same
//! section. A list or a whole value is one pointer and is replaced whole.
//! The entries are plain data: what a wire cannot send is the wire's own
//! answer ([`ReplayTarget::refused_fields`](crate::completion::ReplayTarget::refused_fields)),
//! so a request refuses the same fields before and after serialization.
//!
//! ```
//! use rig_core::completion::CompletionRequest;
//! use rig_core::providers::openai::extension::{self as openai, ReasoningSummary};
//!
//! let request = CompletionRequest::new("hi")
//!     .opt(openai::STORE, false)
//!     .opt(openai::REASONING_SUMMARY, ReasoningSummary::Auto)
//!     .opt(openai::TOP_LOGPROBS, 5);
//! assert!(request.provider_options.contains::<openai::OpenAiExt>());
//! ```

use std::collections::BTreeMap;
use std::fmt;
use std::marker::PhantomData;
use std::panic::{RefUnwindSafe, UnwindSafe};
use std::sync::Arc;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

use crate::message::Api;

/// The section every route of a provider reads.
pub const SHARED: &str = "*";

/// A provider's key and reply extras.
pub trait ProviderExtension {
    /// The provider's key: the name its wires report as
    /// [`ReplayTarget::provider`](crate::completion::ReplayTarget::provider) and stamp on a reply's `Origin`.
    ///
    /// Stable API from 0.44: requests store provider options under this
    /// key, and the model catalog files the provider's models under it, so
    /// rig does not rename a provider's key in a minor release.
    const PROVIDER: &'static str;
    /// The typed view of a reply's `raw` document.
    type Extras: ReplyExtras;
}

/// Provider `Self` accepts the keys of schema `S`, and reads them from
/// section [`Self::SECTION`]. A crate may implement it for its own marker
/// and a foreign schema.
pub trait Supports<S>: ProviderExtension {
    /// The API name of the one route that sends the keys, or [`SHARED`],
    /// the default, for every route.
    const SECTION: &'static str = SHARED;
}

/// A schema of typed keys, with the provider an unbound key sets.
pub trait OptionSchema: Sized {
    /// The provider [`Opt`] and [`MapOpt`] keys of this schema set unless
    /// bound to another with `.on::<P>()`.
    type Provider: Supports<Self>;
}

/// A value a key of value type `V` takes. Only the identity converts a
/// number, so an unsuffixed literal infers as the key's own type.
pub trait IntoOpt<V> {
    /// The value.
    fn into_opt(self) -> V;
}

impl<T> IntoOpt<T> for T {
    fn into_opt(self) -> T {
        self
    }
}

impl IntoOpt<String> for &str {
    fn into_opt(self) -> String {
        self.to_owned()
    }
}

impl<T, const N: usize> IntoOpt<Vec<T>> for [T; N] {
    fn into_opt(self) -> Vec<T> {
        self.into()
    }
}

impl<T: Clone> IntoOpt<Vec<T>> for &[T] {
    fn into_opt(self) -> Vec<T> {
        self.to_vec()
    }
}

/// How a key writes its value as JSON.
type Encoder<V> = fn(&V) -> Result<Value, serde_json::Error>;

fn encode_serde<V: Serialize>(value: &V) -> Result<Value, serde_json::Error> {
    serde_json::to_value(value)
}

/// A typed key of schema `S`: the value of type `V` at `path` in the
/// section the provider reads `S` from.
pub struct Opt<S, V> {
    path: &'static [&'static str],
    encode: Encoder<V>,
    schema: PhantomData<fn() -> S>,
}

impl<S, V: Serialize> Opt<S, V> {
    /// The key at `path`, each element one body object key
    /// (`&["reasoning", "summary"]`), written as `V` serializes.
    pub const fn new(path: &'static [&'static str]) -> Self {
        Self::with_encoder(path, encode_serde::<V>)
    }
}

impl<S, V> Opt<S, V> {
    /// The key at `path`, written by `encode`.
    pub const fn with_encoder(path: &'static [&'static str], encode: Encoder<V>) -> Self {
        Self {
            path,
            encode,
            schema: PhantomData,
        }
    }

    /// This key for provider `P`.
    pub const fn on<P: Supports<S>>(self) -> BoundOpt<P, V> {
        BoundOpt {
            section: P::SECTION,
            path: self.path,
            encode: self.encode,
            provider: PhantomData,
        }
    }
}

/// A typed key bound to provider `P`, from [`Opt::on`].
pub struct BoundOpt<P, V> {
    section: &'static str,
    path: &'static [&'static str],
    encode: Encoder<V>,
    provider: PhantomData<fn() -> P>,
}

/// A typed map key of schema `S`: the object at `path` whose entries are
/// set one key at a time, each a value of type `V`.
pub struct MapOpt<S, K, V> {
    path: &'static [&'static str],
    marker: PhantomData<fn() -> (S, K, V)>,
}

impl<S, K, V> MapOpt<S, K, V> {
    /// The map at `path`.
    pub const fn new(path: &'static [&'static str]) -> Self {
        Self {
            path,
            marker: PhantomData,
        }
    }

    /// This key for provider `P`.
    pub const fn on<P: Supports<S>>(self) -> BoundMapOpt<P, K, V> {
        BoundMapOpt {
            section: P::SECTION,
            path: self.path,
            marker: PhantomData,
        }
    }
}

/// A typed map key bound to provider `P`, from [`MapOpt::on`].
pub struct BoundMapOpt<P, K, V> {
    section: &'static str,
    path: &'static [&'static str],
    marker: PhantomData<fn() -> (P, K, V)>,
}

// Written out: a derive would bound the markers by `Clone`.
impl<S, V> Clone for Opt<S, V> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<S, V> Copy for Opt<S, V> {}
impl<P, V> Clone for BoundOpt<P, V> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<P, V> Copy for BoundOpt<P, V> {}
impl<S, K, V> Clone for MapOpt<S, K, V> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<S, K, V> Copy for MapOpt<S, K, V> {}
impl<P, K, V> Clone for BoundMapOpt<P, K, V> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<P, K, V> Copy for BoundMapOpt<P, K, V> {}

impl<S, V> fmt::Debug for Opt<S, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Opt").field(&self.path).finish()
    }
}

/// Where a key writes: the provider's entry, its section, and the path in
/// it. Only [`Opt`], [`MapOpt`] and their bound forms make one.
#[derive(Clone, Copy, Debug)]
pub struct Slot {
    provider: &'static str,
    section: &'static str,
    path: &'static [&'static str],
}

/// An [`Opt`] or a [`BoundOpt`].
pub trait OptionKey: Copy {
    /// The value type.
    type Value;
    /// Where the key writes.
    fn slot(self) -> Slot;
    /// `value` as JSON.
    ///
    /// # Errors
    ///
    /// When `value` does not serialize.
    fn encode(self, value: &Self::Value) -> Result<Value, serde_json::Error>;
}

impl<S: OptionSchema, V> OptionKey for Opt<S, V> {
    type Value = V;
    fn slot(self) -> Slot {
        self.on::<S::Provider>().slot()
    }
    fn encode(self, value: &V) -> Result<Value, serde_json::Error> {
        (self.encode)(value)
    }
}

impl<P: ProviderExtension, V> OptionKey for BoundOpt<P, V> {
    type Value = V;
    fn slot(self) -> Slot {
        Slot {
            provider: P::PROVIDER,
            section: self.section,
            path: self.path,
        }
    }
    fn encode(self, value: &V) -> Result<Value, serde_json::Error> {
        (self.encode)(value)
    }
}

/// A [`MapOpt`] or a [`BoundMapOpt`].
pub trait MapOptionKey: Copy {
    /// The entry key type.
    type Key: ToString;
    /// The entry value type.
    type Value: Serialize;
    /// Where the map is.
    fn slot(self) -> Slot;
}

impl<S: OptionSchema, K: ToString, V: Serialize> MapOptionKey for MapOpt<S, K, V> {
    type Key = K;
    type Value = V;
    fn slot(self) -> Slot {
        self.on::<S::Provider>().slot()
    }
}

impl<P: ProviderExtension, K: ToString, V: Serialize> MapOptionKey for BoundMapOpt<P, K, V> {
    type Key = K;
    type Value = V;
    fn slot(self) -> Slot {
        Slot {
            provider: P::PROVIDER,
            section: self.section,
            path: self.path,
        }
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

/// Why a provider option cannot be stored.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum OptionsError {
    /// A value failed to serialize.
    #[error("{provider} option `{pointer}` does not serialize: {source}")]
    Serialize {
        /// The provider key.
        provider: &'static str,
        /// The JSON pointer the value was set at.
        pointer: String,
        /// The serializer's error.
        #[source]
        source: serde_json::Error,
    },
    /// Shell options that are not an object whose every value is an object.
    #[doc(hidden)]
    #[error("{provider} options must serialize to an object of sections, each an object")]
    NotSections {
        /// The provider key.
        provider: &'static str,
    },
}

/// One section: each JSON pointer set and its value.
type Leaves = BTreeMap<String, Value>;

/// One provider's entry: its sections, none empty, or the error a value
/// failed to serialize with.
#[derive(Clone, PartialEq)]
enum Entry {
    Sections(BTreeMap<String, Leaves>),
    Failed(Failure),
}

/// The error of a value that did not serialize. It is never mutated once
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

/// Typed options for several providers, one entry per provider key. Each
/// wire reads only the entry named by its own provider. Equality and the
/// serialized form are the pointers and values set, by provider and
/// section, so two equal values are refused the same fields by the same
/// wire and encode the same body.
///
/// A value that does not serialize leaves its provider's entry failed. It
/// fails the encode of every request that carries it, whichever provider
/// the request goes to, and it fails serializing this value, so the error
/// is never dropped. It stays under [`Self::overlay`] and later writes, and
/// goes when [`Self::remove`] takes it out. Two failed entries are equal
/// when their errors read the same.
#[derive(Clone, Default, PartialEq)]
pub struct ProviderOptions(BTreeMap<String, Entry>);

impl ProviderOptions {
    /// No entry.
    pub fn new() -> Self {
        Self::default()
    }

    /// `self` with `key` set to `value`, in place of the value at its
    /// pointer and beside every other.
    ///
    /// ```
    /// use rig_core::completion::ProviderOptions;
    /// use rig_core::providers::azure::extension::AzureExt;
    /// use rig_core::providers::openai::extension as openai;
    ///
    /// let options = ProviderOptions::new()
    ///     .set(openai::STORE, false)
    ///     .set(openai::LOGPROBS.on::<AzureExt>(), true);
    /// assert!(options.contains::<AzureExt>());
    /// ```
    pub fn set<K: OptionKey>(mut self, key: K, value: impl IntoOpt<K::Value>) -> Self {
        let slot = key.slot();
        let pointer = pointer(slot.path, None);
        match key.encode(&value.into_opt()) {
            Ok(value) => self.put(slot.provider, slot.section, pointer, value),
            Err(source) => self.fail(slot.provider, pointer, source),
        }
        self
    }

    /// `self` with `item` appended to the list `key` sets. Unset, the list
    /// is not sent; each push adds one item, in order. An overlay replaces
    /// the list whole.
    pub fn push<K, T>(mut self, key: K, item: impl IntoOpt<T>) -> Self
    where
        K: OptionKey<Value = Vec<T>>,
    {
        let slot = key.slot();
        let pointer = pointer(slot.path, None);
        match key.encode(&vec![item.into_opt()]) {
            Ok(Value::Array(items)) => match self.leaf_mut(slot, &pointer) {
                Some(Value::Array(list)) => list.extend(items),
                _ => self.put(slot.provider, slot.section, pointer, Value::Array(items)),
            },
            Ok(value) => self.put(slot.provider, slot.section, pointer, value),
            Err(source) => self.fail(slot.provider, pointer, source),
        }
        self
    }

    /// `self` with entry `name` of the map `key` set to `value`, beside the
    /// map's other entries. Unset, the map is not sent; an overlay replaces
    /// entry by entry.
    pub fn insert<M: MapOptionKey>(
        mut self,
        key: M,
        name: impl IntoOpt<M::Key>,
        value: impl IntoOpt<M::Value>,
    ) -> Self {
        let slot = key.slot();
        let pointer = pointer(slot.path, Some(&name.into_opt().to_string()));
        match serde_json::to_value(value.into_opt()) {
            Ok(value) => self.put(slot.provider, slot.section, pointer, value),
            Err(source) => self.fail(slot.provider, pointer, source),
        }
        self
    }

    /// `P`'s sections as the wire receives them, each an object of body
    /// keys, when it has an entry. `None` for a failed entry.
    pub fn get<P: ProviderExtension>(&self) -> Option<Map<String, Value>> {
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

    /// `self` with each value of `over` in place of its own at the same
    /// provider, section and pointer, and every other value kept. A failed
    /// entry on either side stays failed, the earlier one when both are.
    /// Overlaying is associative, with [`Self::new`] as identity.
    pub fn overlay(mut self, over: &ProviderOptions) -> ProviderOptions {
        for (provider, entry) in &over.0 {
            match (self.0.get_mut(provider), entry) {
                (Some(Entry::Failed(_)), _) => {}
                (Some(Entry::Sections(under)), Entry::Sections(sections)) => {
                    for (name, leaves) in sections {
                        under
                            .entry(name.clone())
                            .or_default()
                            .extend(leaves.iter().map(|(at, value)| (at.clone(), value.clone())));
                    }
                }
                (_, entry) => {
                    self.0.insert(provider.clone(), entry.clone());
                }
            }
        }
        self
    }

    /// The sections of `provider`'s entry, each expanded into an object of
    /// body keys.
    pub(crate) fn sections(&self, provider: &str) -> Option<Map<String, Value>> {
        let Some(Entry::Sections(sections)) = self.0.get(provider) else {
            return None;
        };
        Some(
            sections
                .iter()
                .map(|(name, leaves)| (name.clone(), Value::Object(expand(leaves))))
                .collect(),
        )
    }

    /// The value set at `pointer` in `section` of `provider`'s entry.
    pub(crate) fn leaf(&self, provider: &str, section: &str, pointer: &str) -> Option<&Value> {
        match self.0.get(provider)? {
            Entry::Sections(sections) => sections.get(section)?.get(pointer),
            Entry::Failed(_) => None,
        }
    }

    /// The error of the first entry a value of which did not serialize.
    pub(crate) fn failure(&self) -> Option<&Arc<OptionsError>> {
        self.0.values().find_map(|entry| match entry {
            Entry::Failed(Failure(error)) => Some(error),
            Entry::Sections(_) => None,
        })
    }

    /// Remove every value under body key `field` from the `sections` of
    /// `provider`'s entry, then each section left empty, then the entry
    /// when no section is left.
    pub(crate) fn remove_field(&mut self, provider: &str, sections: &[&str], field: &str) {
        let Some(Entry::Sections(entry)) = self.0.get_mut(provider) else {
            return;
        };
        for section in sections {
            if let Some(leaves) = entry.get_mut(*section) {
                leaves.retain(|at, _| head(at) != field);
                if leaves.is_empty() {
                    entry.remove(*section);
                }
            }
        }
        if entry.is_empty() {
            self.0.remove(provider);
        }
    }

    /// The value at `pointer` of `slot`, when the entry holds one.
    fn leaf_mut(&mut self, slot: Slot, pointer: &str) -> Option<&mut Value> {
        match self.0.get_mut(slot.provider)? {
            Entry::Sections(sections) => sections.get_mut(slot.section)?.get_mut(pointer),
            Entry::Failed(_) => None,
        }
    }

    /// Set `value` at `pointer` of `section` in `provider`'s entry, unless
    /// the entry failed.
    fn put(&mut self, provider: &str, section: &str, pointer: String, value: Value) {
        let entry = self
            .0
            .entry(provider.to_owned())
            .or_insert_with(|| Entry::Sections(BTreeMap::new()));
        if let Entry::Sections(sections) = entry {
            sections
                .entry(section.to_owned())
                .or_default()
                .insert(pointer, value);
        }
    }

    /// Fail `provider`'s entry, unless it failed already.
    fn fail(&mut self, provider: &'static str, pointer: String, source: serde_json::Error) {
        if !matches!(self.0.get(provider), Some(Entry::Failed(_))) {
            let error = OptionsError::Serialize {
                provider,
                pointer,
                source,
            };
            self.0
                .insert(provider.to_owned(), Entry::Failed(Failure(Arc::new(error))));
        }
    }
}

/// The RFC 6901 pointer of `path`, then `last`.
fn pointer(path: &[&str], last: Option<&str>) -> String {
    path.iter()
        .copied()
        .chain(last)
        .map(|segment| format!("/{}", segment.replace('~', "~0").replace('/', "~1")))
        .collect()
}

/// The unescaped segments of `pointer`.
fn segments(pointer: &str) -> impl Iterator<Item = String> + '_ {
    pointer
        .split('/')
        .skip(1)
        .map(|segment| segment.replace("~1", "/").replace("~0", "~"))
}

/// The body key `pointer` writes under.
fn head(pointer: &str) -> String {
    segments(pointer).next().unwrap_or_default()
}

/// `leaves` as nested body objects. A pointer below a value that is not an
/// object replaces it with one.
fn expand(leaves: &Leaves) -> Map<String, Value> {
    let mut root = Map::new();
    for (at, value) in leaves {
        let mut cursor = &mut root;
        let mut keys = segments(at).peekable();
        while let Some(key) = keys.next() {
            if keys.peek().is_none() {
                cursor.insert(key, value.clone());
                break;
            }
            let slot = cursor
                .entry(key)
                .or_insert_with(|| Value::Object(Map::new()));
            if !slot.is_object() {
                *slot = Value::Object(Map::new());
            }
            let Value::Object(next) = slot else { break };
            cursor = next;
        }
    }
    root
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
        serializer.collect_map(self.0.iter().filter_map(|(provider, entry)| match entry {
            Entry::Sections(sections) => Some((provider, sections)),
            Entry::Failed(_) => None,
        }))
    }
}

impl<'de> Deserialize<'de> for ProviderOptions {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let entries = BTreeMap::<String, BTreeMap<String, Leaves>>::deserialize(deserializer)?;
        let mut options = BTreeMap::new();
        for (provider, mut sections) in entries {
            if let Some(at) = sections
                .values()
                .flat_map(Leaves::keys)
                .find(|at| !at.starts_with('/') || at.len() < 2)
            {
                return Err(serde::de::Error::custom(format!(
                    "{provider} option `{at}` is not a JSON pointer to a body key"
                )));
            }
            sections.retain(|_, leaves| !leaves.is_empty());
            if !sections.is_empty() {
                options.insert(provider, Entry::Sections(sections));
            }
        }
        Ok(Self(options))
    }
}

// --- Temporary bridge for the providers not yet on typed keys. ---
// Deleted once every provider declares `Opt` keys: `ShellOptions`, the
// `shell`/`with` setters and `CompletionRequest::provider_option`.

/// A provider whose options are still a serialize-only shell of sections.
#[doc(hidden)]
pub trait ShellOptions: ProviderExtension {
    /// The shell: an object of sections, each an object of body keys.
    type Options: Default + Serialize;
}

impl ProviderOptions {
    /// `self` with each body key of `P`'s shell options as `edit` leaves
    /// them set at its own pointer. Shells that do not serialize to an
    /// object of object sections fail `P`'s entry.
    #[doc(hidden)]
    pub fn shell<P: ShellOptions>(mut self, edit: impl FnOnce(P::Options) -> P::Options) -> Self {
        match shell_leaves::<P>(&edit(P::Options::default())) {
            Ok(leaves) => {
                for (section, at, value) in leaves {
                    self.put(P::PROVIDER, &section, at, value);
                }
            }
            Err(error) => {
                let failed = Entry::Failed(Failure(Arc::new(error)));
                self.0.insert(P::PROVIDER.to_owned(), failed);
            }
        }
        self
    }

    /// `self` with each body key of `options` set at its own pointer.
    ///
    /// # Errors
    ///
    /// When `options` does not serialize to an object of object sections.
    #[doc(hidden)]
    pub fn with<P: ShellOptions>(mut self, options: &P::Options) -> Result<Self, OptionsError> {
        for (section, at, value) in shell_leaves::<P>(options)? {
            self.put(P::PROVIDER, &section, at, value);
        }
        Ok(self)
    }
}

/// Each `(section, pointer, value)` of a body key `options` write.
fn shell_leaves<P: ShellOptions>(
    options: &P::Options,
) -> Result<Vec<(String, String, Value)>, OptionsError> {
    let provider = P::PROVIDER;
    let value = serde_json::to_value(options).map_err(|source| OptionsError::Serialize {
        provider,
        pointer: String::new(),
        source,
    })?;
    let Value::Object(sections) = value else {
        return Err(OptionsError::NotSections { provider });
    };
    let mut leaves = Vec::new();
    for (section, fields) in sections {
        let Value::Object(fields) = fields else {
            return Err(OptionsError::NotSections { provider });
        };
        for (field, value) in fields {
            leaves.push((section.clone(), pointer(&[&field], None), value));
        }
    }
    Ok(leaves)
}

#[cfg(test)]
mod tests;
