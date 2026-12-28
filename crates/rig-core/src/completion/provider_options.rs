//! Typed per-provider request options and reply keys. A provider's
//! [`ProviderExtension`] marker names its key. Its request options are
//! typed keys: [`OptionKey`] for one value, [`MapOptionKey`] for a string-keyed map,
//! and its reply fields [`ExtraKey`] keys, each declared once as a `pub const`
//! of a schema marker. A provider accepts a schema's keys by implementing
//! [`Supports`], which names the section it reads them from, so a gateway or
//! a companion crate reuses another provider's keys without copying them.
//! A provider's reply keys live in its extension's `reply` submodule
//! (`openai::extension::reply::SERVICE_TIER`), beside request keys that may share a
//! name, and are read with
//! [`CompletionResponse::extra`](crate::completion::CompletionResponse::extra).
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
//!     .opt(openai::responses::TOP_LOGPROBS, 5);
//! assert!(request.provider_options.contains::<openai::OpenAiExt>());
//! ```

use std::collections::BTreeMap;
use std::fmt;
use std::marker::PhantomData;
use std::panic::{RefUnwindSafe, UnwindSafe};
use std::sync::Arc;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

use crate::message::Api;

/// The section every route of a provider reads.
pub const SHARED: &str = "*";

/// A provider's key, which its request options and reply keys name.
pub trait ProviderExtension {
    /// The provider's key: the name its wires report as
    /// [`ReplayTarget::provider`](crate::completion::ReplayTarget::provider) and stamp on a reply's `Origin`.
    ///
    /// Stable API from 0.44: requests store provider options under this
    /// key, and the model catalog files the provider's models under it, so
    /// rig does not rename a provider's key in a minor release.
    const PROVIDER: &'static str;
}

/// Provider `Self` accepts the keys of schema `S`, and reads them from
/// section [`Self::SECTION`]. A crate may implement it for its own marker
/// and a foreign schema.
pub trait Supports<S>: ProviderExtension {
    /// The API name of the one route that sends the keys, or [`SHARED`]
    /// for every route. It has no default, so each impl names its routes.
    const SECTION: &'static str;
}

/// A schema of typed keys, with the provider an unbound key sets.
pub trait OptionSchema: Sized {
    /// The provider [`OptionKey`] and [`MapOptionKey`] keys of this schema set unless
    /// bound to another with `.on::<P>()`.
    type Provider: Supports<Self>;
}

/// Declare a provider and its own schemas. Each factory stays private to
/// the extension. Support for other providers' schemas is a separate impl.
macro_rules! provider_extension {
    (
        $(#[$provider_doc:meta])* $provider:ident = $name:expr;
        $($(#[$doc:meta])* $factory:ident: $schema:ident = $section:expr;)+
    ) => {
        $(#[$provider_doc])*
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub struct $provider;

        impl ProviderExtension for $provider {
            const PROVIDER: &'static str = $name;
        }

        $(
            $(#[$doc])*
            #[derive(Clone, Copy, Debug)]
            pub struct $schema(());
            const $factory: $crate::completion::Schema<$schema> =
                $crate::completion::Schema::new($schema(()));

            impl $crate::completion::Supports<$schema> for $provider {
                const SECTION: &'static str = $section;
            }

            impl $crate::completion::OptionSchema for $schema {
                type Provider = $provider;
            }
        )+
    };
}

pub(crate) use provider_extension;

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

/// The provider and section selected by a schema or an explicit binding.
/// Use `impl KeyTarget` to accept both forms of a key. Only a key's
/// constructor or `.on::<P>()` can choose its target.
pub trait KeyTarget: Copy + fmt::Debug {
    /// The provider and section this key addresses.
    fn destination(self) -> (&'static str, &'static str);
}

/// The authority to declare keys of `S` and the target of its unbound keys.
/// A key does not expose its schema.
///
/// ```compile_fail,E0616
/// use rig_core::providers::openai::extension::STORE;
/// let _ = STORE.target.option::<bool>(&["forged"]);
/// ```
pub struct Schema<S>(PhantomData<fn() -> S>);

impl<S> Copy for Schema<S> {}

impl<S> Clone for Schema<S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S> fmt::Debug for Schema<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(std::any::type_name::<Self>())
    }
}

impl<S: Copy> Schema<S> {
    /// Create a key factory with a witness of `S`. Keep it private and
    /// publish only the keys to prevent other crates from declaring more.
    pub const fn new(_witness: S) -> Self {
        Self(PhantomData)
    }

    /// A request key at `path`, each element one body object key. An empty
    /// path or one deeper than 32 segments fails the entry it is set on.
    pub const fn option<V: Serialize>(self, path: &'static [&'static str]) -> OptionKey<Self, V> {
        self.option_with(path, |value: &V| {
            value.serialize(serde_json::value::Serializer)
        })
    }

    /// A map whose entries are set one key at a time under `path`.
    pub const fn map<K, V>(self, path: &'static [&'static str]) -> MapOptionKey<Self, K, V> {
        MapOptionKey {
            target: self,
            path,
            entries: PhantomData,
        }
    }

    /// A reply key at `path`, each element one object key or list index.
    /// An absent value, `null` or an empty list reads `None`.
    pub const fn extra<V: DeserializeOwned>(
        self,
        path: &'static [&'static str],
    ) -> ExtraKey<Self, V> {
        self.extra_with(path, |value| crate::json_utils::from_value(value).map(Some))
    }

    /// A list encoder must encode one item as an array of that one item.
    /// [`ProviderOptions::push`] checks the array but trusts its length.
    pub(crate) const fn option_with<V>(
        self,
        path: &'static [&'static str],
        encode: fn(&V) -> Result<Value, serde_json::Error>,
    ) -> OptionKey<Self, V> {
        OptionKey {
            target: self,
            path,
            encode,
        }
    }

    /// A decoder only receives present values other than `null` and empty arrays.
    pub(crate) const fn extra_with<V>(
        self,
        path: &'static [&'static str],
        decode: fn(&Value) -> Result<Option<V>, serde_json::Error>,
    ) -> ExtraKey<Self, V> {
        ExtraKey {
            target: self,
            path,
            decode,
        }
    }
}

/// The target of a key explicitly bound to `P` by `.on::<P>()`.
/// The section stays with the key even when the schema is erased.
/// Only a provider that supports the original schema can bind a key.
///
/// ```compile_fail,E0277
/// use rig_core::providers::{azure::extension::AzureExt, openai::extension::STORE};
/// let _ = STORE.on::<AzureExt>();
/// ```
pub struct On<P> {
    section: &'static str,
    provider: PhantomData<fn() -> P>,
}

impl<P> Copy for On<P> {}

impl<P> Clone for On<P> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<P> fmt::Debug for On<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple(std::any::type_name::<Self>())
            .field(&self.section)
            .finish()
    }
}

impl<S: OptionSchema> KeyTarget for Schema<S> {
    fn destination(self) -> (&'static str, &'static str) {
        (S::Provider::PROVIDER, <S::Provider as Supports<S>>::SECTION)
    }
}

impl<P: ProviderExtension> KeyTarget for On<P> {
    fn destination(self) -> (&'static str, &'static str) {
        (P::PROVIDER, self.section)
    }
}

// A key copies its target, path and codec, never the values it addresses.
macro_rules! key_impls {
    ($key:ident<$($value:ident),+>, $codec:ident) => {
        impl<T: Copy, $($value),+> Copy for $key<T, $($value),+> {}

        impl<T: Copy, $($value),+> Clone for $key<T, $($value),+> {
            fn clone(&self) -> Self {
                *self
            }
        }

        impl<T: fmt::Debug, $($value),+> fmt::Debug for $key<T, $($value),+> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_tuple(stringify!($key))
                    .field(&self.target)
                    .field(&self.path)
                    .finish()
            }
        }

        impl<S, $($value),+> $key<Schema<S>, $($value),+> {
            /// Bind to `P`'s section for `S`. The key keeps its path and codec.
            pub const fn on<P: Supports<S>>(self) -> $key<On<P>, $($value),+> {
                $key {
                    target: On {
                        section: P::SECTION,
                        provider: PhantomData,
                    },
                    path: self.path,
                    $codec: self.$codec,
                }
            }
        }
    };
}

/// A typed key of schema `S`: the value of type `V` at `path` in the
/// section the provider reads `S` from.
///
/// A key is declared with a value of its schema, so only the crate that can
/// make one declares keys of it. A schema with a private field, such as
/// `struct MySchema(());`, takes keys from its own crate alone; another
/// crate reuses them with `.on::<P>()` instead of forging its own.
///
/// ```
/// use rig_core::completion::{
///     OptionKey, OptionSchema, ProviderExtension, SHARED, Schema, Supports,
/// };
/// use rig_core::providers::openai::extension as openai;
///
/// pub struct Gateway;
/// impl ProviderExtension for Gateway {
///     const PROVIDER: &'static str = "gateway";
/// }
///
/// #[derive(Clone, Copy, Debug)]
/// pub struct GatewayKeys(());
/// impl Supports<GatewayKeys> for Gateway {
///     const SECTION: &'static str = SHARED;
/// }
/// impl Supports<openai::OpenAiShared> for Gateway {
///     const SECTION: &'static str = SHARED;
/// }
/// impl OptionSchema for GatewayKeys {
///     type Provider = Gateway;
/// }
///
/// const KEYS: Schema<GatewayKeys> = Schema::new(GatewayKeys(()));
/// const ROUTE: OptionKey<Schema<GatewayKeys>, String> = KEYS.option(&["route"]);
/// let options = rig_core::completion::ProviderOptions::new()
///     .set(ROUTE, "eu")
///     .set(openai::STORE.on::<Gateway>(), false);
/// assert!(options.contains::<Gateway>());
/// ```
///
/// Another crate cannot make a value of a built-in schema:
///
/// ```compile_fail,E0423
/// use rig_core::completion::{OptionKey, Schema};
/// use rig_core::providers::openai::extension::OpenAiShared;
///
/// const FORGED: OptionKey<Schema<OpenAiShared>, bool> =
///     Schema::new(OpenAiShared(())).option(&["forged"]);
/// ```
///
/// Nor can it use the built-in schema's private factory:
///
/// ```compile_fail,E0603
/// use rig_core::providers::openai::extension::KEYS;
/// let _ = KEYS.option::<bool>(&["forged"]);
/// ```
///
/// An arbitrary target cannot be used to construct a key:
///
/// ```compile_fail,E0451
/// use rig_core::completion::OptionKey;
/// fn forge<T>(target: T) -> OptionKey<T, bool> {
///     OptionKey {
///         target,
///         path: &["forged"],
///         encode: |value| Ok((*value).into()),
///     }
/// }
/// ```
pub struct OptionKey<T, V> {
    target: T,
    path: &'static [&'static str],
    encode: fn(&V) -> Result<Value, serde_json::Error>,
}

key_impls!(OptionKey<V>, encode);

/// A map of schema `S` whose entries are set one key at a time.
pub struct MapOptionKey<T, K, V> {
    target: T,
    path: &'static [&'static str],
    entries: PhantomData<fn() -> (K, V)>,
}

key_impls!(MapOptionKey<K, V>, entries);

/// A typed reply key of schema `S`: the value of type `V` at `path` in a
/// reply's `raw` document, read on the routes the provider reads `S` from.
/// It is the read-side twin of [`OptionKey`], declared and bound the same way.
///
/// ```
/// use rig_core::providers::azure::extension as azure;
/// use rig_core::providers::openai::extension as openai;
///
/// # fn run(reply: &rig_core::completion::CompletionResponse) -> Result<(), serde_json::Error> {
/// let tier: Option<String> = reply.extra(openai::reply::SERVICE_TIER)?;
/// let azure_tier = reply.extra(azure::reply::SERVICE_TIER)?;
/// # let _ = (tier, azure_tier);
/// # Ok(())
/// # }
/// ```
///
/// Another crate cannot declare a reply key of a built-in schema:
///
/// ```compile_fail,E0423
/// use rig_core::completion::{ExtraKey, Schema};
/// use rig_core::providers::openai::extension::OpenAiReply;
///
/// const FORGED: ExtraKey<Schema<OpenAiReply>, String> =
///     Schema::new(OpenAiReply(())).extra(&["forged"]);
/// ```
pub struct ExtraKey<T, V> {
    target: T,
    path: &'static [&'static str],
    decode: fn(&Value) -> Result<Option<V>, serde_json::Error>,
}

key_impls!(ExtraKey<V>, decode);

/// The value `key` reads from `raw`, a reply of `provider` on route `api`:
/// `None` when the key belongs to another provider or another route, or
/// when the value is absent, `null` or an empty list, which a unary body
/// may state where the document a stream rebuilds omits it. A segment
/// indexes a list only as an RFC 6901 array index: `0`, or digits with no
/// leading zero or sign.
///
/// # Errors
///
/// When the value is present but `key` cannot read it.
pub(crate) fn read_extra<V>(
    key: ExtraKey<impl KeyTarget, V>,
    provider: &str,
    api: &Api,
    raw: &Value,
) -> Result<Option<V>, serde_json::Error> {
    let (owner, section) = key.target.destination();
    if owner != provider || (section != SHARED && section != api.as_str()) {
        return Ok(None);
    }
    let found = key
        .path
        .iter()
        .try_fold(raw, |value, key| crate::json_utils::member(value, key));
    match found {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(items)) if items.is_empty() => Ok(None),
        Some(found) => (key.decode)(found),
    }
}

/// What is wrong with a provider option's pointer or value.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum OptionFault {
    /// The pointer names no place in a body.
    #[error("is not a JSON pointer of 1 to 32 body keys")]
    Pointer,
    /// The value nests too deep.
    #[error("nests deeper than 64 levels")]
    TooDeep,
    /// A list key's encoder did not write a list for a list of one item.
    #[error("did not encode to a list")]
    NotAList,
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
    /// A key's pointer, or the value set there, is not one a body takes.
    #[error("{provider} option `{pointer}` {fault}")]
    Unusable {
        /// The provider key.
        provider: String,
        /// The JSON pointer the value was set at.
        pointer: String,
        /// What is wrong with it.
        fault: OptionFault,
    },
}

/// One provider's entry: its sections, none empty, or the error a value
/// failed to be stored with. Cloned requests share a provider's sections until a write.
#[derive(Clone, PartialEq)]
enum Entry {
    Sections(Arc<BTreeMap<String, BTreeMap<String, Value>>>),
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

/// Declare the typed provider-option setters that `CompletionRequest` and
/// rig-agent's `AgentBuilder` share. `__provider_option_setters!(self => place)`
/// writes to the `ProviderOptions` at `place`. The caller passes `self`, as a
/// macro cannot name its caller's, and its crate depends on `serde`. Not part
/// of rig-core's stable public API.
#[doc(hidden)]
#[macro_export]
macro_rules! __provider_option_setters {
    ($this:ident => $options:expr) => {
        /// Set the typed provider option `key` to `value`, replacing the value
        /// there and keeping the others (`ProviderOptions::set`). An unbound
        /// key sets its schema's own provider; `key.on::<P>()` sets provider
        /// `P`. A value that does not serialize fails each request's encode.
        pub fn opt<V>(
            mut $this,
            key: $crate::completion::OptionKey<impl $crate::completion::KeyTarget, V>,
            value: impl $crate::completion::IntoOpt<V>,
        ) -> Self {
            let options = &mut $options;
            *options = ::std::mem::take(options).set(key, value);
            $this
        }

        /// Append `item` to the typed list option `key`, after the items
        /// already there (`ProviderOptions::push`).
        pub fn push_opt<T>(
            mut $this,
            key: $crate::completion::OptionKey<impl $crate::completion::KeyTarget, Vec<T>>,
            item: impl $crate::completion::IntoOpt<T>,
        ) -> Self {
            let options = &mut $options;
            *options = ::std::mem::take(options).push(key, item);
            $this
        }

        /// Set entry `name` of the typed map option `key` to `value`, beside
        /// the entries already there (`ProviderOptions::insert`).
        pub fn insert_opt<K: ToString, V: ::serde::Serialize>(
            mut $this,
            key: $crate::completion::MapOptionKey<impl $crate::completion::KeyTarget, K, V>,
            name: impl $crate::completion::IntoOpt<K>,
            value: impl $crate::completion::IntoOpt<V>,
        ) -> Self {
            let options = &mut $options;
            *options = ::std::mem::take(options).insert(key, name, value);
            $this
        }
    };
}

/// Typed options for several providers, one entry per provider key. Each
/// wire reads only the entry named by its own provider. Equality and the
/// serialized form are the pointers and values set, by provider and
/// section, so two equal values are refused the same fields by the same
/// wire and encode the same body.
///
/// A value that does not serialize, or a key whose pointer or nesting a
/// body does not take, leaves its provider's entry failed. It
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
    pub fn set<V>(self, key: OptionKey<impl KeyTarget, V>, value: impl IntoOpt<V>) -> Self {
        self.write(
            key.target.destination(),
            pointer(key.path, None),
            (key.encode)(&value.into_opt()),
            false,
        )
    }

    /// `self` with `item` appended to the list `key` sets. Unset, the list
    /// is not sent; each push adds one item, in order. An overlay replaces
    /// the list whole.
    pub fn push<T>(self, key: OptionKey<impl KeyTarget, Vec<T>>, item: impl IntoOpt<T>) -> Self {
        self.write(
            key.target.destination(),
            pointer(key.path, None),
            (key.encode)(&vec![item.into_opt()]),
            true,
        )
    }

    /// `self` with entry `name` of the map `key` set to `value`, beside the
    /// map's other entries. Unset, the map is not sent; an overlay replaces
    /// entry by entry.
    pub fn insert<K: ToString, V: Serialize>(
        self,
        key: MapOptionKey<impl KeyTarget, K, V>,
        name: impl IntoOpt<K>,
        value: impl IntoOpt<V>,
    ) -> Self {
        self.write(
            key.target.destination(),
            pointer(key.path, Some(&name.into_opt().to_string())),
            serde_json::to_value(value.into_opt()),
            false,
        )
    }

    fn write(
        mut self,
        (provider, section): (&'static str, &'static str),
        pointer: String,
        encoded: Result<Value, serde_json::Error>,
        append: bool,
    ) -> Self {
        let entry = self
            .0
            .entry(provider.to_owned())
            .or_insert_with(|| Entry::Sections(Arc::default()));
        let Entry::Sections(sections) = entry else {
            return self;
        };
        let error = match encoded {
            Err(source) => OptionsError::Serialize {
                provider,
                pointer,
                source,
            },
            Ok(value) => match check_leaf(&pointer, &value, append) {
                Err(fault) => OptionsError::Unusable {
                    provider: provider.to_owned(),
                    pointer,
                    fault,
                },
                Ok(()) => {
                    let leaves = Arc::make_mut(sections)
                        .entry(section.to_owned())
                        .or_default();
                    if append
                        && let Some(Value::Array(list)) = leaves.get_mut(&pointer)
                        && let Value::Array(items) = value
                    {
                        list.extend(items);
                    } else {
                        leaves.insert(pointer, value);
                    }
                    return self;
                }
            },
        };
        *entry = Entry::Failed(Failure(Arc::new(error)));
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
                    let under = Arc::make_mut(under);
                    for (name, leaves) in sections.iter() {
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

    pub(super) fn routes(
        &self,
        provider: &str,
    ) -> Option<&BTreeMap<String, BTreeMap<String, Value>>> {
        match self.0.get(provider)? {
            Entry::Sections(sections) => Some(sections),
            Entry::Failed(_) => None,
        }
    }

    /// The sections of `provider`'s entry, each expanded into an object of
    /// body keys.
    pub(crate) fn sections(&self, provider: &str) -> Option<Map<String, Value>> {
        Some(
            self.routes(provider)?
                .iter()
                .map(|(name, leaves)| (name.clone(), Value::Object(expand(leaves))))
                .collect(),
        )
    }

    /// The value set at `pointer` in `section` of `provider`'s entry.
    pub(crate) fn leaf(&self, provider: &str, section: &str, pointer: &str) -> Option<&Value> {
        self.routes(provider)?.get(section)?.get(pointer)
    }

    /// The error of the first entry that failed.
    pub(crate) fn failure(&self) -> Option<&Arc<OptionsError>> {
        self.0.values().find_map(|entry| match entry {
            Entry::Failed(Failure(error)) => Some(error),
            Entry::Sections(_) => None,
        })
    }

    /// Whether any pointer in `section` writes under the body key `field`.
    pub(crate) fn has_field(&self, provider: &str, section: &str, field: &str) -> bool {
        self.routes(provider)
            .and_then(|entry| entry.get(section))
            .is_some_and(|leaves| leaves.keys().any(|at| head(at) == field))
    }

    /// Remove every value under body key `field` from the `sections` of
    /// `provider`'s entry, then each section left empty, then the entry
    /// when no section is left.
    pub(crate) fn remove_field(&mut self, provider: &str, sections: &[&str], field: &str) {
        let Some(Entry::Sections(entry)) = self.0.get_mut(provider) else {
            return;
        };
        let entry = Arc::make_mut(entry);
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
}

/// The most segments a pointer has.
const MAX_POINTER_DEPTH: usize = 32;

/// The most levels of objects and lists a value set at a pointer reaches in
/// the body, counting one per pointer segment.
const MAX_EXPANDED_DEPTH: usize = 64;

/// Check depth with a bounded walk. A wide list does not need a second list of references.
fn fits(value: &Value, remaining: usize) -> bool {
    match value {
        Value::Array(items) => remaining > 0 && items.iter().all(|item| fits(item, remaining - 1)),
        Value::Object(map) => remaining > 0 && map.values().all(|item| fits(item, remaining - 1)),
        _ => true,
    }
}

fn check_leaf(at: &str, value: &Value, append: bool) -> Result<(), OptionFault> {
    if append && !value.is_array() {
        return Err(OptionFault::NotAList);
    }
    let depth = at.bytes().filter(|&byte| byte == b'/').count();
    if !at.starts_with('/')
        || depth > MAX_POINTER_DEPTH
        || at
            .split('~')
            .skip(1)
            .any(|suffix| !suffix.starts_with(['0', '1']))
    {
        return Err(OptionFault::Pointer);
    }
    if !fits(value, MAX_EXPANDED_DEPTH - depth) {
        return Err(OptionFault::TooDeep);
    }
    Ok(())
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
fn segments(pointer: &str) -> impl Iterator<Item = std::borrow::Cow<'_, str>> {
    crate::json_utils::pointer_tokens(pointer)
        .into_iter()
        .flatten()
}

/// The body key `pointer` writes under.
fn head(pointer: &str) -> std::borrow::Cow<'_, str> {
    segments(pointer).next().unwrap_or_default()
}

/// `leaves` as nested body objects. A pointer below a value that is not an
/// object replaces it with one.
pub(super) fn expand(leaves: &BTreeMap<String, Value>) -> Map<String, Value> {
    let mut root = Map::new();
    for (at, value) in leaves {
        let mut keys = segments(at).map(std::borrow::Cow::into_owned);
        let Some(first) = keys.next() else { continue };
        let mut slot = root.entry(first).or_insert(Value::Null);
        for key in keys {
            if !slot.is_object() {
                *slot = Value::Object(Map::new());
            }
            let Value::Object(children) = slot else { break };
            slot = children.entry(key).or_insert(Value::Null);
        }
        *slot = value.clone();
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
        let entries: BTreeMap<String, BTreeMap<String, BTreeMap<String, Value>>> =
            Deserialize::deserialize(deserializer)?;
        let mut options = BTreeMap::new();
        for (provider, mut sections) in entries {
            for (at, value) in sections.values().flat_map(|leaves| leaves.iter()) {
                if let Err(fault) = check_leaf(at, value, false) {
                    return Err(serde::de::Error::custom(OptionsError::Unusable {
                        provider,
                        pointer: at.clone(),
                        fault,
                    }));
                }
            }
            sections.retain(|_, leaves| !leaves.is_empty());
            if !sections.is_empty() {
                options.insert(provider, Entry::Sections(Arc::new(sections)));
            }
        }
        Ok(Self(options))
    }
}

#[cfg(test)]
mod tests;
