//! Typed per-provider request options and reply extras. A provider's
//! [`ProviderExtension`] marker names its key. Its request options are
//! typed keys: [`Opt`] for one value, [`MapOpt`] for a string-keyed map,
//! and its reply fields [`Extra`] keys, each declared once as a `pub const`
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
    /// The API name of the one route that sends the keys, or [`SHARED`]
    /// for every route. It has no default, so each impl names its routes.
    const SECTION: &'static str;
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
///
/// A key is declared with a value of its schema, so only the crate that can
/// make one declares keys of it. A schema with a private field, such as
/// `struct MySchema(());`, takes keys from its own crate alone; another
/// crate reuses them with `.on::<P>()` instead of forging its own.
///
/// ```
/// use rig_core::completion::{Opt, OptionSchema, ProviderExtension, ReplyExtras, SHARED, Supports};
/// use rig_core::message::Api;
/// use rig_core::providers::openai::extension as openai;
///
/// pub struct Gateway;
/// impl ProviderExtension for Gateway {
///     const PROVIDER: &'static str = "gateway";
///     type Extras = NoExtras;
/// }
/// pub struct NoExtras;
/// impl ReplyExtras for NoExtras {
///     fn from_reply(_: &Api, _: &serde_json::Value) -> Result<Self, serde_json::Error> {
///         Ok(Self)
///     }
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
/// const ROUTE: Opt<GatewayKeys, String> = Opt::new(GatewayKeys(()), &["route"]);
/// let options = rig_core::completion::ProviderOptions::new()
///     .set(ROUTE, "eu")
///     .set(openai::STORE.on::<Gateway>(), false);
/// assert!(options.contains::<Gateway>());
/// ```
///
/// Another crate cannot make a value of a built-in schema:
///
/// ```compile_fail,E0423
/// use rig_core::completion::Opt;
/// use rig_core::providers::openai::extension::OpenAiShared;
///
/// const FORGED: Opt<OpenAiShared, bool> = Opt::new(OpenAiShared(()), &["forged"]);
/// ```
pub struct Opt<S, V> {
    path: &'static [&'static str],
    encode: Encoder<V>,
    schema: PhantomData<fn() -> S>,
}

impl<S: Copy, V: Serialize> Opt<S, V> {
    /// The key of `schema` at `path`, each element one body object key
    /// (`&["reasoning", "summary"]`), written as `V` serializes. A key
    /// whose path is empty or deeper than 32 segments fails the entry it
    /// is set on.
    pub const fn new(schema: S, path: &'static [&'static str]) -> Self {
        Self::with_encoder(schema, path, encode_serde::<V>)
    }
}

impl<S: Copy, V> Opt<S, V> {
    /// The key of `schema` at `path`, written by `encode`. A list key's
    /// encoder must write a list of one item for a list of one item, which
    /// [`ProviderOptions::push`] appends.
    pub(crate) const fn with_encoder(
        _schema: S,
        path: &'static [&'static str],
        encode: Encoder<V>,
    ) -> Self {
        Self {
            path,
            encode,
            schema: PhantomData,
        }
    }
}

impl<S, V> Opt<S, V> {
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

impl<S: Copy, K, V> MapOpt<S, K, V> {
    /// The map of `schema` at `path`.
    pub const fn new(_schema: S, path: &'static [&'static str]) -> Self {
        Self {
            path,
            marker: PhantomData,
        }
    }
}

impl<S, K, V> MapOpt<S, K, V> {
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

impl<P, V> fmt::Debug for BoundOpt<P, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("BoundOpt")
            .field(&self.section)
            .field(&self.path)
            .finish()
    }
}

impl<S, K, V> fmt::Debug for MapOpt<S, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("MapOpt").field(&self.path).finish()
    }
}

impl<P, K, V> fmt::Debug for BoundMapOpt<P, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("BoundMapOpt")
            .field(&self.section)
            .field(&self.path)
            .finish()
    }
}

/// How a reply key reads the value found at its path.
type Decoder<V> = fn(&Value) -> Result<Option<V>, serde_json::Error>;

/// `value` as a `V`: `None` for an empty list, which a unary body may state
/// where the document a stream rebuilds omits it.
fn decode_serde<V: DeserializeOwned>(value: &Value) -> Result<Option<V>, serde_json::Error> {
    match value {
        Value::Array(items) if items.is_empty() => Ok(None),
        value => crate::json_utils::from_value(value).map(Some),
    }
}

/// A typed reply key of schema `S`: the value of type `V` at `path` in a
/// reply's `raw` document, read on the routes the provider reads `S` from.
/// It is the read-side twin of [`Opt`], declared and bound the same way.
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
pub struct Extra<S, V> {
    path: &'static [&'static str],
    decode: Decoder<V>,
    schema: PhantomData<fn() -> S>,
}

impl<S: Copy, V: DeserializeOwned> Extra<S, V> {
    /// The reply key of `schema` at `path`, each element one object key or
    /// list index (`&["choices", "0", "message"]`), read as `V`
    /// deserializes. An absent value, `null` or an empty list reads `None`.
    pub const fn new(schema: S, path: &'static [&'static str]) -> Self {
        Self::with_decoder(schema, path, decode_serde::<V>)
    }
}

impl<S: Copy, V> Extra<S, V> {
    /// The reply key of `schema` at `path`, whose present, non-`null` value
    /// `decode` reads. For a value derived from what is at `path`.
    pub(crate) const fn with_decoder(
        _schema: S,
        path: &'static [&'static str],
        decode: Decoder<V>,
    ) -> Self {
        Self {
            path,
            decode,
            schema: PhantomData,
        }
    }
}

impl<S, V> Extra<S, V> {
    /// This reply key for provider `P`.
    pub const fn on<P: Supports<S>>(self) -> BoundExtra<P, V> {
        BoundExtra {
            section: P::SECTION,
            path: self.path,
            decode: self.decode,
            provider: PhantomData,
        }
    }
}

/// A typed reply key bound to provider `P`, from [`Extra::on`].
pub struct BoundExtra<P, V> {
    section: &'static str,
    path: &'static [&'static str],
    decode: Decoder<V>,
    provider: PhantomData<fn() -> P>,
}

impl<S, V> Clone for Extra<S, V> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<S, V> Copy for Extra<S, V> {}
impl<P, V> Clone for BoundExtra<P, V> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<P, V> Copy for BoundExtra<P, V> {}

impl<S, V> fmt::Debug for Extra<S, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Extra").field(&self.path).finish()
    }
}

impl<P, V> fmt::Debug for BoundExtra<P, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("BoundExtra")
            .field(&self.section)
            .field(&self.path)
            .finish()
    }
}

/// The key traits' internals, unnameable outside this crate.
mod sealed {
    use serde::Serialize;
    use serde_json::Value;

    /// Where a key writes: the provider's entry, its section, and the path
    /// in it.
    #[derive(Clone, Copy, Debug)]
    pub struct Slot {
        pub(super) provider: &'static str,
        pub(super) section: &'static str,
        pub(super) path: &'static [&'static str],
    }

    /// What [`OptionKey`](super::OptionKey) needs of a key.
    pub trait Sealed: Copy {
        /// The value type.
        type Value;
        /// Where the key writes.
        fn slot(self) -> Slot;
        /// `value` as JSON.
        fn encode(self, value: &Self::Value) -> Result<Value, serde_json::Error>;
    }

    /// What [`MapOptionKey`](super::MapOptionKey) needs of a map key.
    pub trait SealedMap: Copy {
        /// The entry key type.
        type Key: ToString;
        /// The entry value type.
        type Value: Serialize;
        /// Where the map is.
        fn slot(self) -> Slot;
    }

    /// What [`ExtraKey`](super::ExtraKey) needs of a reply key.
    pub trait SealedExtra: Copy {
        /// The value type.
        type Value;
        /// Where the key reads.
        fn slot(self) -> Slot;
        /// The value `found` at the key's path.
        fn decode(self, found: &Value) -> Result<Option<Self::Value>, serde_json::Error>;
    }
}

use sealed::Slot;

/// An [`Opt`] or a [`BoundOpt`], whose values are of type `Value`. Only
/// this crate implements it.
pub trait OptionKey: sealed::Sealed {}

impl<K: sealed::Sealed> OptionKey for K {}

/// A [`MapOpt`] or a [`BoundMapOpt`], whose entries map a `Key` to a
/// `Value`. Only this crate implements it.
pub trait MapOptionKey: sealed::SealedMap {}

impl<M: sealed::SealedMap> MapOptionKey for M {}

impl<S: OptionSchema, V> sealed::Sealed for Opt<S, V> {
    type Value = V;
    fn slot(self) -> Slot {
        self.on::<S::Provider>().slot()
    }
    fn encode(self, value: &V) -> Result<Value, serde_json::Error> {
        (self.encode)(value)
    }
}

impl<P: ProviderExtension, V> sealed::Sealed for BoundOpt<P, V> {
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

/// An [`Extra`] or a [`BoundExtra`], whose values are of type `Value`.
/// Only this crate implements it.
pub trait ExtraKey: sealed::SealedExtra {}

impl<K: sealed::SealedExtra> ExtraKey for K {}

impl<S: OptionSchema, V> sealed::SealedExtra for Extra<S, V> {
    type Value = V;
    fn slot(self) -> Slot {
        self.on::<S::Provider>().slot()
    }
    fn decode(self, found: &Value) -> Result<Option<V>, serde_json::Error> {
        (self.decode)(found)
    }
}

impl<P: ProviderExtension, V> sealed::SealedExtra for BoundExtra<P, V> {
    type Value = V;
    fn slot(self) -> Slot {
        Slot {
            provider: P::PROVIDER,
            section: self.section,
            path: self.path,
        }
    }
    fn decode(self, found: &Value) -> Result<Option<V>, serde_json::Error> {
        (self.decode)(found)
    }
}

/// The value `key` reads from `raw`, a reply of `provider` on route `api`:
/// `None` when the key belongs to another provider or another route, or
/// when the value is absent or `null`.
///
/// # Errors
///
/// When the value is present but `key` cannot read it.
pub(crate) fn read_extra<K: ExtraKey>(
    key: K,
    provider: &str,
    api: &Api,
    raw: &Value,
) -> Result<Option<K::Value>, serde_json::Error> {
    let slot = key.slot();
    if slot.provider != provider || (slot.section != SHARED && slot.section != api.as_str()) {
        return Ok(None);
    }
    let found = slot
        .path
        .iter()
        .try_fold(raw, |value, segment| match value {
            Value::Object(map) => map.get(*segment),
            Value::Array(items) => segment.parse::<usize>().ok().and_then(|at| items.get(at)),
            _ => None,
        });
    match found {
        None | Some(Value::Null) => Ok(None),
        Some(found) => key.decode(found),
    }
}

impl<S: OptionSchema, K: ToString, V: Serialize> sealed::SealedMap for MapOpt<S, K, V> {
    type Key = K;
    type Value = V;
    fn slot(self) -> Slot {
        self.on::<S::Provider>().slot()
    }
}

impl<P: ProviderExtension, K: ToString, V: Serialize> sealed::SealedMap for BoundMapOpt<P, K, V> {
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

/// The empty view, of a provider whose reply fields are [`Extra`] keys.
impl ReplyExtras for () {
    fn from_reply(_: &Api, _: &Value) -> Result<Self, serde_json::Error> {
        Ok(())
    }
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
    /// A key's pointer, or the value set there, is not one a body takes.
    #[error("{provider} option `{pointer}` {reason}")]
    InvalidPointer {
        /// The provider key.
        provider: &'static str,
        /// The JSON pointer the value was set at.
        pointer: String,
        /// What is wrong with it.
        reason: &'static str,
    },
    /// A list key's encoder did not write a list for a list of one item.
    #[error("{provider} list option `{pointer}` did not encode to a list")]
    NotAList {
        /// The provider key.
        provider: &'static str,
        /// The JSON pointer of the list.
        pointer: String,
    },
}

/// One section: each JSON pointer set and its value.
type Leaves = BTreeMap<String, Value>;

/// One provider's entry: its sections, none empty, or the error a value
/// failed to be stored with.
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
    pub fn set<K: OptionKey>(mut self, key: K, value: impl IntoOpt<K::Value>) -> Self {
        let slot = key.slot();
        let pointer = pointer(slot.path, None);
        match key.encode(&value.into_opt()) {
            Ok(value) => self.put(slot, pointer, value),
            Err(source) => self.fail_serialize(slot.provider, pointer, source),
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
            Ok(encoded @ Value::Array(_)) => {
                if let Err(reason) = check_leaf(&pointer, &encoded) {
                    let error = OptionsError::InvalidPointer {
                        provider: slot.provider,
                        pointer,
                        reason,
                    };
                    self.fail(slot.provider, error);
                } else if let Value::Array(items) = encoded {
                    match self.leaf_mut(slot, &pointer) {
                        Some(Value::Array(list)) => list.extend(items),
                        _ => self.put(slot, pointer, Value::Array(items)),
                    }
                }
            }
            Ok(_) => self.fail(
                slot.provider,
                OptionsError::NotAList {
                    provider: slot.provider,
                    pointer,
                },
            ),
            Err(source) => self.fail_serialize(slot.provider, pointer, source),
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
            Ok(value) => self.put(slot, pointer, value),
            Err(source) => self.fail_serialize(slot.provider, pointer, source),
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

    /// The error of the first entry that failed.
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

    /// Set `value` at `pointer` of `slot`, unless the entry failed. A
    /// pointer or value a body does not take fails the entry instead.
    fn put(&mut self, slot: Slot, pointer: String, value: Value) {
        if let Err(reason) = check_leaf(&pointer, &value) {
            let error = OptionsError::InvalidPointer {
                provider: slot.provider,
                pointer,
                reason,
            };
            return self.fail(slot.provider, error);
        }
        let entry = self
            .0
            .entry(slot.provider.to_owned())
            .or_insert_with(|| Entry::Sections(BTreeMap::new()));
        if let Entry::Sections(sections) = entry {
            sections
                .entry(slot.section.to_owned())
                .or_default()
                .insert(pointer, value);
        }
    }

    /// Fail `provider`'s entry with the error `source` serializing the
    /// value at `pointer`.
    fn fail_serialize(
        &mut self,
        provider: &'static str,
        pointer: String,
        source: serde_json::Error,
    ) {
        let error = OptionsError::Serialize {
            provider,
            pointer,
            source,
        };
        self.fail(provider, error);
    }

    /// Fail `provider`'s entry with `error`, unless it failed already.
    fn fail(&mut self, provider: &'static str, error: OptionsError) {
        if !matches!(self.0.get(provider), Some(Entry::Failed(_))) {
            self.0
                .insert(provider.to_owned(), Entry::Failed(Failure(Arc::new(error))));
        }
    }
}

/// The most segments a pointer has.
const MAX_POINTER_DEPTH: usize = 32;

/// The most levels of objects and lists a value set at a pointer reaches in
/// the body, counting one per pointer segment.
const MAX_EXPANDED_DEPTH: usize = 64;

/// Whether `at` is an RFC 6901 pointer to a body key: it starts with `/`,
/// each `~` begins `~0` or `~1`, and it has at most [`MAX_POINTER_DEPTH`]
/// segments. `/` points at the empty key.
fn valid_pointer(at: &str) -> bool {
    let Some(rest) = at.strip_prefix('/') else {
        return false;
    };
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        if c == '~' && !matches!(chars.next(), Some('0' | '1')) {
            return false;
        }
    }
    rest.split('/').count() <= MAX_POINTER_DEPTH
}

/// The levels of objects and lists in `value`: 0 for a scalar.
fn value_depth(value: &Value) -> usize {
    let mut deepest = 0;
    let mut stack = vec![(value, 0_usize)];
    while let Some((value, depth)) = stack.pop() {
        let depth = depth.saturating_add(1);
        match value {
            Value::Array(items) => stack.extend(items.iter().map(|child| (child, depth))),
            Value::Object(map) => stack.extend(map.values().map(|child| (child, depth))),
            _ => continue,
        }
        deepest = deepest.max(depth);
    }
    deepest
}

/// Why `value` cannot be set at `at`, when it cannot.
fn check_leaf(at: &str, value: &Value) -> Result<(), &'static str> {
    if !valid_pointer(at) {
        return Err("is not a JSON pointer of 1 to 32 body keys");
    }
    let segments = at.split('/').count().saturating_sub(1);
    if segments.saturating_add(value_depth(value)) > MAX_EXPANDED_DEPTH {
        return Err("nests deeper than 64 levels");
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
            for (at, value) in sections.values().flat_map(|leaves| leaves.iter()) {
                if let Err(reason) = check_leaf(at, value) {
                    return Err(serde::de::Error::custom(format!(
                        "{provider} option `{at}` {reason}"
                    )));
                }
            }
            sections.retain(|_, leaves| !leaves.is_empty());
            if !sections.is_empty() {
                options.insert(provider, Entry::Sections(sections));
            }
        }
        Ok(Self(options))
    }
}

#[cfg(test)]
mod tests;
