//! The one merge of a completion request body: the wire's own encoding of
//! the request, then the mapped options, then the provider options, then
//! `additional_params`, then the closed list of [`Rewrite`]s.
//! [`request_params`] is the only function that builds a [`FinalBody`], and
//! [`check`] reports every refused option before a wire encodes.

use std::borrow::Cow;
use std::sync::OnceLock;

use serde::de::DeserializeOwned;
use serde::ser::SerializeMap;
use serde::{Serialize, Serializer};
use serde_json::{Map, Value};

use super::mapping::{Mapping, OptionName};
use super::{CacheRetention, OnUnsupported, UnsupportedOption};
use crate::completion::provider_options::SHARED;
use crate::completion::{CompletionRequest, ReplayTarget};
use crate::error::EncodeError;
use crate::json_utils::{deep_merge, remove_preserving_order};
use crate::providers::openai::wire::BodyRewrite;
use crate::wire::Body;

/// A pre-serialized top-level JSON field whose bytes are spliced verbatim into
/// [`FinalBody::into_body`] and parsed into a [`Value`] only on demand (e.g.
/// when a caller inspects it through [`FinalBody::get`]).
struct RawSlot {
    key: &'static str,
    bytes: Vec<u8>,
    parsed: OnceLock<Value>,
}

impl RawSlot {
    fn new(key: &'static str, bytes: Vec<u8>) -> Self {
        Self {
            key,
            bytes,
            parsed: OnceLock::new(),
        }
    }

    fn value(&self) -> &Value {
        self.parsed
            .get_or_init(|| serde_json::from_slice(&self.bytes).unwrap_or(Value::Null))
    }
}

impl Clone for RawSlot {
    fn clone(&self) -> Self {
        let parsed = OnceLock::new();
        if let Some(value) = self.parsed.get() {
            let _ = parsed.set(value.clone());
        }
        Self {
            key: self.key,
            bytes: self.bytes.clone(),
            parsed,
        }
    }
}

impl std::fmt::Debug for RawSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RawSlot")
            .field("key", &self.key)
            .field("value", self.value())
            .finish()
    }
}

/// The merged request body. Only [`request_params`] builds one.
/// Serialization writes fields named by [`Rewrite::MoveLast`] after the
/// other fields, in rewrite order.
#[derive(Clone, Debug)]
pub struct FinalBody {
    fields: Map<String, Value>,
    raw: Vec<RawSlot>,
    last: Vec<&'static str>,
}

impl PartialEq for FinalBody {
    fn eq(&self, other: &Self) -> bool {
        if self.last != other.last
            || self.fields.len() + self.raw.len() != other.fields.len() + other.raw.len()
        {
            return false;
        }
        for (key, value) in &self.fields {
            if other.get(key) != Some(value) {
                return false;
            }
        }
        for entry in &self.raw {
            if let Some(other_raw) = other.raw.iter().find(|item| item.key == entry.key) {
                if entry.bytes == other_raw.bytes || entry.value() == other_raw.value() {
                    continue;
                }
                return false;
            }
            if other.fields.get(entry.key) != Some(entry.value()) {
                return false;
            }
        }
        true
    }
}

impl Serialize for FinalBody {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.fields.len() + self.raw.len()))?;
        for (key, value) in &self.fields {
            if !self.last.contains(&key.as_str()) {
                map.serialize_entry(key, value)?;
            }
        }
        for entry in &self.raw {
            if !self.last.contains(&entry.key) {
                map.serialize_entry(entry.key, entry.value())?;
            }
        }
        for key in &self.last {
            if let Some(value) = self.fields.get(*key) {
                map.serialize_entry(key, value)?;
            } else if let Some(entry) = self.raw.iter().find(|entry| entry.key == *key) {
                map.serialize_entry(entry.key, entry.value())?;
            }
        }
        map.end()
    }
}

impl FinalBody {
    /// Whether the body has no key.
    pub fn is_empty(&self) -> bool {
        self.fields.is_empty() && self.raw.is_empty()
    }

    /// The top-level value of `key`.
    pub fn get(&self, key: &str) -> Option<&Value> {
        if let Some(value) = self.fields.get(key) {
            return Some(value);
        }
        self.raw
            .iter()
            .find(|entry| entry.key == key)
            .map(RawSlot::value)
    }

    /// Whether `key` is stored as a pre-serialized raw JSON field.
    pub(crate) fn has_raw(&self, key: &str) -> bool {
        self.raw.iter().any(|entry| entry.key == key)
    }

    /// The value at the JSON pointer `pointer`.
    pub fn pointer(&self, pointer: &str) -> Option<&Value> {
        let path = pointer.strip_prefix('/')?;
        let (head, rest) = path.split_once('/').unwrap_or((path, ""));
        let key = head.replace("~1", "/").replace("~0", "~");
        let value = self.get(&key)?;
        if rest.is_empty() {
            Some(value)
        } else {
            value.pointer(&format!("/{rest}"))
        }
    }

    /// The request bytes of an HTTP completion wire: the body as compact
    /// JSON.
    pub fn into_body(mut self) -> Body {
        if self.raw.is_empty() {
            let mut bytes = Vec::with_capacity(512);
            // JSON values and string keys serialize infallibly into a byte vector.
            let _ = serde_json::to_writer(&mut bytes, &self);
            return Body::Bytes(bytes);
        }
        let write_field = |out: &mut Vec<u8>, first: &mut bool, key: &str, value: &Value| {
            if !*first {
                out.push(b',');
            }
            *first = false;
            let _ = serde_json::to_writer(&mut *out, key);
            out.push(b':');
            let _ = serde_json::to_writer(&mut *out, value);
        };
        // Fast path for the common single pre-serialized field (messages,
        // contents, or input): splice the small JSON envelope directly around
        // the already-allocated byte buffer to avoid a second multi-MB
        // allocation and copy.
        if self.raw.len() == 1
            && let Some(mut entry) = self.raw.pop()
        {
            let is_last = self.last.contains(&entry.key);
            let mut prefix = Vec::with_capacity(4096);
            let mut suffix = Vec::with_capacity(1024);
            prefix.push(b'{');
            let mut first = true;
            let mut saw_raw = false;
            for (key, value) in &self.fields {
                if self.last.contains(&key.as_str()) {
                    continue;
                }
                if !is_last && !saw_raw && entry.key < key.as_str() {
                    if !first {
                        prefix.push(b',');
                    }
                    first = false;
                    let _ = serde_json::to_writer(&mut prefix, entry.key);
                    prefix.push(b':');
                    saw_raw = true;
                }
                let target = if saw_raw { &mut suffix } else { &mut prefix };
                write_field(target, &mut first, key, value);
            }
            if !is_last && !saw_raw {
                if !first {
                    prefix.push(b',');
                }
                first = false;
                let _ = serde_json::to_writer(&mut prefix, entry.key);
                prefix.push(b':');
                saw_raw = true;
            }
            for key in &self.last {
                if *key == entry.key {
                    if !first {
                        prefix.push(b',');
                    }
                    first = false;
                    let _ = serde_json::to_writer(&mut prefix, entry.key);
                    prefix.push(b':');
                    saw_raw = true;
                } else if let Some(value) = self.fields.get(*key) {
                    let target = if saw_raw { &mut suffix } else { &mut prefix };
                    write_field(target, &mut first, key, value);
                }
            }
            suffix.push(b'}');
            let raw_len = entry.bytes.len();
            let prefix_len = prefix.len();
            entry.bytes.reserve(prefix_len + suffix.len());
            entry.bytes.resize(raw_len + prefix_len, 0);
            entry.bytes.copy_within(0..raw_len, prefix_len);
            if let Some(head) = entry.bytes.get_mut(..prefix_len) {
                head.copy_from_slice(&prefix);
            }
            entry.bytes.extend_from_slice(&suffix);
            return Body::Bytes(entry.bytes);
        }
        let raw_bytes: usize = self
            .raw
            .iter()
            .map(|entry| entry.bytes.len() + entry.key.len() + 4)
            .sum();
        let mut out = Vec::with_capacity(raw_bytes.saturating_add(4096));
        out.push(b'{');
        let mut first = true;
        let write_raw = |out: &mut Vec<u8>, first: &mut bool, entry: &RawSlot| {
            if !*first {
                out.push(b',');
            }
            *first = false;
            let _ = serde_json::to_writer(&mut *out, entry.key);
            out.push(b':');
            out.extend_from_slice(&entry.bytes);
        };
        // Emit non-`last` entries from `fields` and `raw` merged in key order
        // so the output matches `BTreeMap` serialization byte-for-byte.
        let mut raw_pending: Vec<&RawSlot> = self
            .raw
            .iter()
            .filter(|entry| !self.last.contains(&entry.key))
            .collect();
        raw_pending.sort_unstable_by_key(|entry| entry.key);
        let mut raw_idx = 0usize;
        for (key, value) in &self.fields {
            if self.last.contains(&key.as_str()) {
                continue;
            }
            while let Some(&entry) = raw_pending.get(raw_idx) {
                if entry.key < key.as_str() {
                    write_raw(&mut out, &mut first, entry);
                    raw_idx += 1;
                } else {
                    break;
                }
            }
            write_field(&mut out, &mut first, key, value);
        }
        while let Some(&entry) = raw_pending.get(raw_idx) {
            write_raw(&mut out, &mut first, entry);
            raw_idx += 1;
        }
        for key in &self.last {
            if let Some(value) = self.fields.get(*key) {
                write_field(&mut out, &mut first, key, value);
            } else if let Some(entry) = self.raw.iter().find(|entry| entry.key == *key) {
                write_raw(&mut out, &mut first, entry);
            }
        }
        out.push(b'}');
        Body::Bytes(out)
    }

    /// The body read as `T`: an SDK-backed wire's request type, or a local
    /// runtime's generation settings.
    ///
    /// # Errors
    ///
    /// When the body is not a `T`.
    pub fn deserialize<T: DeserializeOwned>(&self) -> Result<T, serde_json::Error> {
        // Read in place: a `Value` of the body would copy the whole history.
        // A body holding an integer beyond u64 or i64 is read as
        // `json_utils::from_value` reads it.
        if self
            .fields
            .values()
            .chain(self.raw.iter().map(RawSlot::value))
            .any(crate::json_utils::holds_wide_integer)
        {
            let mut fields = self.fields.clone();
            for entry in &self.raw {
                fields.insert(entry.key.to_owned(), entry.value().clone());
            }
            return crate::json_utils::from_value(&Value::Object(fields));
        }
        let fields = self
            .fields
            .iter()
            .map(|(key, value)| (key.as_str(), value))
            .chain(self.raw.iter().map(|entry| (entry.key, entry.value())));
        T::deserialize(serde::de::value::MapDeserializer::new(fields))
    }
}

/// Where the raw layer, `additional_params`, merges. Data, not code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RawAt {
    /// At the top level of the body.
    Top,
    /// Under the object at this JSON pointer (Bedrock's
    /// `/additionalModelRequestFields`).
    Under(&'static str),
    /// The keys in `top`, and the key `rest` names, at the top level; every
    /// other key under `rest` (Ollama's native `options`).
    Split {
        /// The keys the wire reads at the top level.
        top: &'static [&'static str],
        /// The object every other key goes under.
        rest: &'static str,
    },
    /// Not merged: the provider rejects pass-through parameters, so a
    /// non-empty raw layer is skipped with this warning.
    ///
    /// For rig's own crates; not covered by semver.
    #[doc(hidden)]
    Ignored(&'static str),
}

/// The writes [`request_params`] makes after the merge, each one a write a
/// wire made after merging `additional_params` before. Each reads the merged
/// body, raw keys included. A third-party wire uses the stream ones; the
/// provider-specific ones are rig's own and hidden.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Rewrite {
    /// Chat Completions: `max_tokens` as `max_completion_tokens` for an
    /// OpenAI reasoning model.
    ///
    /// For rig's own crates; not covered by semver.
    #[doc(hidden)]
    OutputCapRename,
    /// Anthropic: ask to drop thinking bound to another context, when the
    /// body's thinking is adaptive or unset.
    ///
    /// For rig's own crates; not covered by semver.
    #[doc(hidden)]
    DropUnboundThinking,
    /// Anthropic on a platform whose URL names the model: `model` removed
    /// and `anthropic_version` set to this value.
    ///
    /// For rig's own crates; not covered by semver.
    #[doc(hidden)]
    AnthropicVersionInBody(String),
    /// Anthropic streams: a default `tool_choice` beside tools, none without
    /// them.
    ///
    /// For rig's own crates; not covered by semver.
    #[doc(hidden)]
    ToolChoiceNeedsTools,
    /// `stream` set to this value.
    Stream(bool),
    /// `stream` removed.
    NoStream,
    /// OpenAI Responses over a WebSocket session: `background` removed,
    /// which the session ignores.
    ///
    /// For rig's own crates; not covered by semver.
    #[doc(hidden)]
    NoBackground,
    /// Chat Completions streams: `stream_options.include_usage: true`
    /// unless the body states it.
    StreamUsage,
    /// OpenAI Responses: ask for the reasoning ciphertext when the body
    /// reasons or stores nothing, or always when `true`.
    ///
    /// For rig's own crates; not covered by semver.
    #[doc(hidden)]
    ReasoningCiphertext(bool),
    /// OpenAI Responses on ChatGPT: `store: false`.
    ///
    /// For rig's own crates; not covered by semver.
    #[doc(hidden)]
    CodexStore,
    /// The Chat Completions dialect's own rewrite.
    ///
    /// For rig's own crates; not covered by semver.
    #[doc(hidden)]
    ChatDialect(BodyRewrite),
    /// The Hugging Face router: `model` suffixed with the sub-provider it
    /// selects.
    ///
    /// For rig's own crates; not covered by semver.
    #[doc(hidden)]
    RouterProvider(crate::providers::openai::wire::SubRoute),
    /// Gemini `cachedContent`: each raw `cachedContent`/`cached_content`
    /// handle, then the wire's own, checked against the body. The
    /// GenerateContent wires that name it also read a raw
    /// `generationConfig: null` as absent, as they always have.
    ///
    /// For rig's own crates; not covered by semver.
    #[doc(hidden)]
    GeminiCachedContent(Option<String>),
    /// The top-level `key` moved to the end of the body, so a request that
    /// only appended to it starts with the previous request's bytes.
    ///
    /// For rig's own crates; not covered by semver.
    #[doc(hidden)]
    MoveLast(&'static str),
}

/// The base builder's view of the options and the layers above it. It
/// cannot write them.
pub struct BaseInput<'a> {
    target: &'a dyn ReplayTarget,
    request: &'a CompletionRequest,
    cache: Option<CacheRetention>,
    upper: &'a Map<String, Value>,
    provider: &'a Map<String, Value>,
    claimed: Vec<&'static str>,
    raw_tools: Option<Value>,
    raw_fields: Vec<RawSlot>,
}

impl BaseInput<'_> {
    /// Register a pre-serialized top-level JSON field that no upper layer or
    /// rewrite modifies.
    pub(crate) fn set_raw(&mut self, key: &'static str, bytes: Vec<u8>) {
        self.raw_fields.push(RawSlot::new(key, bytes));
    }
    /// The cache retention the mapping honoured through `Send` or `Place`,
    /// for markers inside the body's arrays.
    pub fn cache(&self) -> Option<CacheRetention> {
        self.cache
    }

    /// Report a cache marker the base cannot place, under the name `cache`:
    /// an error under [`OnUnsupported::Error`], a warning under
    /// [`OnUnsupported::Ignore`].
    ///
    /// # Errors
    ///
    /// Under [`OnUnsupported::Error`].
    pub fn refuse_cache(&mut self, reason: impl Into<String>) -> Result<(), EncodeError> {
        refuse(self.target, self.request, "cache", reason.into())
    }

    /// The value top-level `key` gets from the layers above the base: the
    /// mapped options, then the provider options, then `additional_params`,
    /// merged as the body merges them. Read only, so it cannot rank
    /// anything.
    pub fn param(&self, key: &str) -> Option<&Value> {
        self.upper.get(key)
    }

    /// The provider options' top-level `key`, which the base places itself.
    /// The merge then leaves it out of the provider layer, so it does not
    /// replace that placement; `additional_params` still merges over it.
    pub fn claim(&mut self, key: &'static str) -> Option<Value> {
        self.claimed.push(key);
        self.provider.get(key).cloned()
    }

    /// `additional_params.tools`, taken out of the raw layer for the base to
    /// append after the request's own tools, so the merge never replaces
    /// them. Empty when it is unset.
    ///
    /// # Errors
    ///
    /// When it is not an array.
    pub fn raw_tools(&mut self) -> Result<Vec<Value>, EncodeError> {
        match self.raw_tools.take() {
            None | Some(Value::Null) => Ok(Vec::new()),
            Some(Value::Array(tools)) => Ok(tools),
            Some(other) => Err(EncodeError::request(format!(
                "`additional_params.tools` must be an array, got {other}"
            ))),
        }
    }
}

/// The answers of a wire for a request's options, after the policy.
#[derive(Default)]
struct Settled {
    /// Each `Send` object, in option order.
    sends: Vec<Value>,
    /// The retention honoured by `Send` or `Place`.
    cache: Option<CacheRetention>,
    /// The options skipped under `Ignore`.
    ignored: Vec<OptionName>,
}

/// The model the request resolves to on `target`.
fn model_of<'a>(target: &'a dyn ReplayTarget, request: &'a CompletionRequest) -> &'a str {
    request
        .model
        .as_deref()
        .filter(|model| !model.is_empty())
        .unwrap_or_else(|| target.model())
}

/// Report `option` as unsupported for `reason` under the request's policy.
fn refuse(
    target: &dyn ReplayTarget,
    request: &CompletionRequest,
    option: impl Into<Cow<'static, str>>,
    reason: String,
) -> Result<(), EncodeError> {
    let option = option.into();
    let provider = target.provider();
    let model = model_of(target, request);
    if collected(|| UnsupportedOption::new(option.clone(), provider, model, reason.clone())) {
        return Ok(());
    }
    match request.options.unsupported_policy() {
        OnUnsupported::Error => Err(EncodeError::unsupported(UnsupportedOption::new(
            option, provider, model, reason,
        ))),
        OnUnsupported::Ignore => {
            tracing::warn!(
                option = option.as_ref(),
                provider,
                model,
                reason = reason.as_str(),
                "option skipped: the provider cannot honour it"
            );
            Ok(())
        }
    }
}

/// `target`'s answer for every option of `request`, with each refusal
/// reported under the request's policy.
fn settle(target: &dyn ReplayTarget, request: &CompletionRequest) -> Result<Settled, EncodeError> {
    let fields = request.options.fields();
    let map = target.map_options(request, fields);
    let provider = target.provider();
    let mut settled = Settled::default();
    for (option, mapping) in map.into_slots() {
        let set = fields.is_set(option);
        let name = option.as_str();
        let fail = |what: String| Err(EncodeError::request(format!("{provider} {what}")));
        match (mapping, set) {
            (Mapping::Nothing, false) => {}
            (Mapping::Nothing, true) => {
                return fail(format!(
                    "answered `Mapping::Nothing` for the option `{name}`, which the request sets"
                ));
            }
            (_, false) => {
                return fail(format!(
                    "answered the option `{name}`, which the request does not set; \
                     an unset option answers `Mapping::Nothing` (see `Mapping::of`)"
                ));
            }
            (Mapping::Send(value), true) => {
                if !value.is_object() {
                    return fail(format!(
                        "sent a value that is not a JSON object for the option `{name}`"
                    ));
                }
                settled.sends.push(value);
                if option == OptionName::Cache {
                    settled.cache = request.options.cache;
                }
            }
            (Mapping::Omit(reason), true) => {
                tracing::debug!(
                    option = name,
                    provider,
                    reason,
                    "option honoured by sending nothing"
                );
            }
            (Mapping::Place, true) if option == OptionName::Cache => {
                settled.cache = request.options.cache
            }
            (Mapping::Place, true) => {
                return fail(format!(
                    "answered `Mapping::Place` for the option `{name}`; only `cache` places markers"
                ));
            }
            (Mapping::Unsupported(reason), true) => {
                refuse(target, request, name, reason)?;
                settled.ignored.push(option);
            }
        }
    }
    Ok(settled)
}

/// Report each option `target` cannot honour for `request` under its
/// policy: an error under [`OnUnsupported::Error`]; under
/// [`OnUnsupported::Ignore`] a warning, and the option is cleared on
/// `request`, so it is reported once. A set option the wire answers
/// [`Mapping::Nothing`] is an error. `Completion::prepare` calls it on the
/// routed target before every completion encode.
///
/// # Errors
///
/// When an option is refused under [`OnUnsupported::Error`], the wire
/// answers an option wrongly, or the request carries provider options that
/// did not serialize.
pub fn check(
    target: &dyn ReplayTarget,
    request: &mut CompletionRequest,
) -> Result<(), EncodeError> {
    unserialized(request)?;
    let settled = settle(target, request)?;
    for option in settled.ignored {
        option.clear(request);
    }
    model_rules(target, request)?;
    let layer = provider_layer(target, request);
    for refusal in &layer.refused {
        refuse(
            target,
            request,
            refusal.name(target),
            refusal.reason.clone(),
        )?;
    }
    let api = target.api();
    for refusal in layer.refused {
        request.provider_options.remove_field(
            target.provider(),
            &[SHARED, api.as_str()],
            refusal.field,
        );
    }
    Ok(())
}

/// Report each option of `request` the catalog entry of its model on
/// `target` refuses by [`ModelSpec::refusals`](crate::catalog::ModelSpec::refusals),
/// under the request's policy, and clear it under
/// [`OnUnsupported::Ignore`]. The wire's own answers come first, so an
/// option it already refused is not reported twice.
fn model_rules(
    target: &dyn ReplayTarget,
    request: &mut CompletionRequest,
) -> Result<(), EncodeError> {
    let facts = target
        .facts()
        .unwrap_or_else(|| crate::catalog::ModelFacts::builtin());
    let Some(spec) = facts.for_model(target.provider(), model_of(target, request)) else {
        return Ok(());
    };
    for CatalogRefusal { option, reason } in spec.request_rules(request) {
        refuse(target, request, option.as_str(), reason)?;
        option.clear(request);
    }
    Ok(())
}

thread_local! {
    /// The refusals collected by [`collect_refusals`] on this thread, while
    /// it runs.
    static COLLECTED: std::cell::RefCell<Option<Vec<UnsupportedOption>>> =
        const { std::cell::RefCell::new(None) };
}

/// Run `encode` with every refusal collected instead of reported: each
/// refused option is skipped as under [`OnUnsupported::Ignore`], without a
/// warning, and the refusals come back in the order they were made. Encoding
/// is synchronous and pure, so a thread-local scope sees every refusal it
/// makes. `DynModel::check` dry-runs a request under it.
pub(crate) fn collect_refusals<T>(encode: impl FnOnce() -> T) -> (T, Vec<UnsupportedOption>) {
    /// Restores the enclosing scope's collection, also on unwind.
    struct Scope(Option<Vec<UnsupportedOption>>);
    impl Drop for Scope {
        fn drop(&mut self) {
            let outer = self.0.take();
            COLLECTED.with(|collected| collected.replace(outer));
        }
    }
    let outer = COLLECTED.with(|collected| collected.replace(Some(Vec::new())));
    let scope = Scope(outer);
    let value = encode();
    let refusals = COLLECTED
        .with(|collected| collected.borrow_mut().take())
        .unwrap_or_default();
    drop(scope);
    (value, refusals)
}

/// Whether a [`collect_refusals`] scope is open, after adding the refusal
/// `make` builds to it.
fn collected(make: impl FnOnce() -> UnsupportedOption) -> bool {
    COLLECTED.with(|collected| match collected.borrow_mut().as_mut() {
        Some(refusals) => {
            refusals.push(make());
            true
        }
        None => false,
    })
}

/// An option a model's catalog entry refuses, and why.
pub(crate) struct CatalogRefusal {
    pub(crate) option: OptionName,
    pub(crate) reason: String,
}

/// A part of a final body that a model's catalog entry says the API
/// rejects: a top-level body key, or `tools` for the request's tools, and
/// why. Found on the final body, because `additional_params` can set the
/// same keys.
pub(crate) struct BodyRefusal {
    pub(crate) field: &'static str,
    pub(crate) reason: String,
}

/// `body` after the refusals `target`'s catalog entry for the model makes
/// of it. A request that sets no [`GenerationOptions`] is sent as built,
/// and the provider decides. Otherwise each refusal goes through the
/// request's policy under the name of its body key: an error under
/// [`OnUnsupported::Error`]; under [`OnUnsupported::Ignore`] a warning, and
/// a field rig wrote from a typed source (a request field such as
/// `temperature`, a generation option, a provider option) is left out of
/// the body. A key whose value `additional_params` sets, and the request's
/// `tools`, are sent as written.
///
/// Inside [`collect_refusals`], every refusal is collected and handled as
/// under [`OnUnsupported::Ignore`], so a dry run lists them all.
///
/// # Errors
///
/// Under [`OnUnsupported::Error`], for the first refusal.
///
/// [`GenerationOptions`]: super::GenerationOptions
pub(crate) fn catalog_refusals(
    target: &dyn ReplayTarget,
    request: &CompletionRequest,
    body: FinalBody,
    refusals: Vec<BodyRefusal>,
) -> Result<FinalBody, EncodeError> {
    let provider = target.provider();
    let model = model_of(target, request);
    if request.options.is_default() {
        for refusal in &refusals {
            tracing::debug!(
                option = refusal.field,
                provider,
                model,
                reason = refusal.reason.as_str(),
                "catalog refusal not applied: the request sets no generation options"
            );
        }
        return Ok(body);
    }
    let mut body = body;
    for BodyRefusal { field, reason } in refusals {
        let collecting =
            collected(|| UnsupportedOption::new(field, provider, model, reason.clone()));
        if !collecting && request.options.unsupported_policy() == OnUnsupported::Error {
            return Err(EncodeError::unsupported(UnsupportedOption::new(
                field, provider, model, reason,
            )));
        }
        let raw = request
            .additional_params
            .as_ref()
            .and_then(|params| params.get(field));
        let typed = field != "tools" && raw.is_none_or(|raw| body.get(field) != Some(raw));
        if typed {
            remove_preserving_order(&mut body.fields, field);
        }
        if collecting {
            continue;
        }
        tracing::warn!(
            option = field,
            provider,
            model,
            reason = reason.as_str(),
            "{}",
            match typed {
                true => "option skipped: the model's catalog entry refuses it",
                false => "catalog refusal ignored: sent as written",
            }
        );
    }
    Ok(body)
}

/// A provider field the target cannot send: its body key, the section it
/// came from and why.
struct Refused {
    field: &'static str,
    section: String,
    reason: String,
}

impl Refused {
    /// The field's name, `"<provider>.<section>.<field>"`.
    fn name(&self, target: &dyn ReplayTarget) -> String {
        format!("{}.{}.{}", target.provider(), self.section, self.field)
    }
}

/// The provider options `target` reads from `request`, with the fields it
/// cannot send taken out.
struct ProviderLayer {
    fields: Map<String, Value>,
    refused: Vec<Refused>,
}

/// The entry of `request`'s provider options named by `target`'s provider:
/// its [`SHARED`] section, then the section named by `target`'s API, merged.
/// A section for another route is skipped. Each set field `target` refuses
/// ([`ReplayTarget::refused_fields`]) is taken out and listed.
fn provider_layer(target: &dyn ReplayTarget, request: &CompletionRequest) -> ProviderLayer {
    let provider = target.provider();
    let api = target.api();
    let mut layer = ProviderLayer {
        fields: Map::new(),
        refused: Vec::new(),
    };
    let Some(sections) = request.provider_options.sections(provider) else {
        return layer;
    };
    let mut route = None;
    for (name, section) in sections {
        let Value::Object(section) = section else {
            continue;
        };
        if name == SHARED {
            deep_merge(&mut layer.fields, section);
        } else if name == api.as_str() {
            route = Some(section);
        } else {
            tracing::debug!(
                provider,
                section = name.as_str(),
                api = api.as_str(),
                "provider options section skipped: the request takes another route"
            );
        }
    }
    if let Some(route) = route {
        deep_merge(&mut layer.fields, route);
    }
    for (field, reason) in target.refused_fields(request, &layer.fields) {
        layer.refuse(target, request, field, reason);
    }
    layer
}

impl ProviderLayer {
    /// Take `field` out and list it as refused for `reason`, when the layer
    /// sets it. It is named by the section it came from: the route's when
    /// that section sets it, [`SHARED`] otherwise.
    fn refuse(
        &mut self,
        target: &dyn ReplayTarget,
        request: &CompletionRequest,
        field: &'static str,
        reason: String,
    ) {
        if remove_preserving_order(&mut self.fields, field).is_none() {
            return;
        }
        let api = target.api();
        let in_route = request
            .provider_options
            .sections(target.provider())
            .is_some_and(|sections| {
                let route = sections.get(api.as_str());
                route.and_then(|route| route.get(field)).is_some()
            });
        let section = if in_route { api.as_str() } else { SHARED };
        self.refused.push(Refused {
            field,
            section: section.to_owned(),
            reason,
        });
    }
}

/// The error of a provider option that did not serialize, as an encode
/// error.
fn unserialized(request: &CompletionRequest) -> Result<(), EncodeError> {
    match request.provider_options.failure() {
        Some(error) => Err(EncodeError::request(error.clone())),
        None => Ok(()),
    }
}

/// `additional_params` as an object, or empty.
fn raw_layer(request: &CompletionRequest) -> Result<Map<String, Value>, EncodeError> {
    match &request.additional_params {
        None | Some(Value::Null) => Ok(Map::new()),
        Some(Value::Object(params)) => Ok(params.clone()),
        Some(_) => Err(EncodeError::request(
            "`additional_params` must be a JSON object",
        )),
    }
}

/// `raw` placed in the body as `raw_at` says.
fn placed(raw: Map<String, Value>, raw_at: RawAt) -> Map<String, Value> {
    match raw_at {
        RawAt::Top => raw,
        RawAt::Under(_) if raw.is_empty() => Map::new(),
        RawAt::Under(pointer) => {
            let mut value = Value::Object(raw);
            for key in pointer.rsplit('/').filter(|key| !key.is_empty()) {
                value = Value::Object(Map::from_iter([(key.to_owned(), value)]));
            }
            match value {
                Value::Object(map) => map,
                _ => Map::new(),
            }
        }
        RawAt::Split { top, rest } => {
            let mut body = Map::new();
            let mut under = Map::new();
            for (key, value) in raw {
                if key == rest || top.contains(&key.as_str()) {
                    deep_merge(&mut body, Map::from_iter([(key, value)]));
                } else {
                    under.insert(key, value);
                }
            }
            if !under.is_empty() {
                deep_merge(
                    &mut body,
                    Map::from_iter([(rest.to_owned(), Value::Object(under))]),
                );
            }
            body
        }
        RawAt::Ignored(warning) => {
            if !raw.is_empty() {
                tracing::warn!("{warning}");
            }
            Map::new()
        }
    }
}

/// The layers above the base, merged: the mapped options, then the
/// provider options, then the raw layer as placed.
fn upper_layers(
    sends: &[Value],
    provider: &Map<String, Value>,
    raw: &Map<String, Value>,
) -> Map<String, Value> {
    let mut upper = Map::new();
    for send in sends {
        if let Value::Object(send) = send {
            deep_merge(&mut upper, send.clone());
        }
    }
    deep_merge(&mut upper, provider.clone());
    deep_merge(&mut upper, raw.clone());
    upper
}

/// The value top-level `key` gets from the mapped options, the provider
/// options and `additional_params`, merged as [`request_params`] merges
/// them, with no base. For a reader that runs before encoding and must
/// agree with the body. Read only, so it cannot rank anything, and it
/// reports nothing: a refused option adds nothing here. The one sanctioned
/// reader of these layers on the completion path outside the merge. A
/// wire's `map_options` must not call it, since it calls `map_options`.
pub fn param(target: &dyn ReplayTarget, request: &CompletionRequest, key: &str) -> Option<Value> {
    let map = target.map_options(request, request.options.fields());
    let mut upper = Map::new();
    for (_, mapping) in map.into_slots() {
        if let Mapping::Send(Value::Object(send)) = mapping {
            deep_merge(&mut upper, send);
        }
    }
    deep_merge(&mut upper, provider_layer(target, request).fields);
    if let Some(Value::Object(raw)) = &request.additional_params {
        deep_merge(&mut upper, raw.clone());
    }
    remove_preserving_order(&mut upper, key)
}

/// The body `target` sends for `request`. Reports each refused option
/// (after `Completion::prepare` none is left), then calls `base` for the
/// wire's own encoding of the request, merges the mapped options, then the
/// provider options at the top level, then `additional_params` as `raw_at`
/// places them, and applies `rewrites` in order. The only reader of the
/// request's options, provider options and `additional_params` on the
/// completion path.
///
/// # Errors
///
/// When an option or a provider field is refused under
/// [`OnUnsupported::Error`], the request carries provider options that did
/// not serialize,
/// `additional_params` is not an object or holds a malformed `tools` or
/// cached-content handle, `base` fails, or a rewrite refuses the body.
pub fn request_params(
    target: &dyn ReplayTarget,
    request: &CompletionRequest,
    base: impl FnOnce(&mut BaseInput<'_>) -> Result<Map<String, Value>, EncodeError>,
    raw_at: RawAt,
    rewrites: &[Rewrite],
) -> Result<FinalBody, EncodeError> {
    unserialized(request)?;
    let settled = settle(target, request)?;
    let mut provider = provider_layer(target, request);
    // The rewrite drops a raw `background` as it always has; a typed one is
    // refused rather than dropped unseen.
    if rewrites.contains(&Rewrite::NoBackground) {
        provider.refuse(
            target,
            request,
            "background",
            "a WebSocket session takes no `background`".to_owned(),
        );
    }
    for refusal in provider.refused {
        refuse(target, request, refusal.name(target), refusal.reason)?;
    }
    let mut provider = provider.fields;
    let mut raw = raw_layer(request)?;
    let raw_tools = match raw_at {
        RawAt::Top | RawAt::Split { .. } => remove_preserving_order(&mut raw, "tools"),
        RawAt::Under(_) | RawAt::Ignored(_) => None,
    };
    let mut handles = Vec::new();
    if rewrites
        .iter()
        .any(|rewrite| matches!(rewrite, Rewrite::GeminiCachedContent(_)))
    {
        for spelling in ["cachedContent", "cached_content"] {
            match remove_preserving_order(&mut raw, spelling) {
                None => {}
                Some(Value::String(name)) => handles.push(name),
                Some(other) => {
                    return Err(EncodeError::request(format!(
                        "Gemini `additional_params.{spelling}` should be a string, got {other}"
                    )));
                }
            }
        }
        // GenerateContent has always read a raw `generationConfig: null` as
        // absent, so the typed and mapped fields under it are still sent.
        if raw.get("generationConfig").is_some_and(Value::is_null) {
            remove_preserving_order(&mut raw, "generationConfig");
        }
    }
    let raw = placed(raw, raw_at);
    let upper = upper_layers(&settled.sends, &provider, &raw);
    let mut input = BaseInput {
        target,
        request,
        cache: settled.cache,
        upper: &upper,
        provider: &provider,
        claimed: Vec::new(),
        raw_tools,
        raw_fields: Vec::new(),
    };
    let mut body = base(&mut input)?;
    let claimed = input.claimed;
    let mut raw_fields = input.raw_fields;
    for key in claimed {
        remove_preserving_order(&mut provider, key);
    }
    for send in settled.sends {
        if let Value::Object(send) = send {
            deep_merge(&mut body, send);
        }
    }
    deep_merge(&mut body, provider);
    deep_merge(&mut body, raw);
    raw_fields.retain(|entry| !body.contains_key(entry.key));
    let mut body = FinalBody {
        fields: body,
        raw: raw_fields,
        last: Vec::new(),
    };
    for rewrite in rewrites {
        apply(target, rewrite, &mut body, &handles)?;
    }
    Ok(body)
}

/// Apply one post-merge write to `body`.
fn apply(
    target: &dyn ReplayTarget,
    rewrite: &Rewrite,
    body: &mut FinalBody,
    handles: &[String],
) -> Result<(), EncodeError> {
    let FinalBody {
        fields: body,
        raw,
        last,
    } = body;
    match rewrite {
        Rewrite::OutputCapRename => {
            // Read on the full id: a `vendor/model` id (a LiteLLM-style
            // proxy behind `OPENAI_BASE_URL`) keeps `max_tokens`.
            let reasoning = body
                .get("model")
                .and_then(Value::as_str)
                .is_some_and(|model| {
                    let facts = target
                        .facts()
                        .unwrap_or_else(|| crate::catalog::ModelFacts::builtin());
                    !model.contains('/')
                        && crate::providers::openai::options::reasons(facts, model) == Some(true)
                });
            if reasoning && let Some(max_tokens) = remove_preserving_order(body, "max_tokens") {
                body.entry("max_completion_tokens").or_insert(max_tokens);
            }
        }
        Rewrite::DropUnboundThinking => {
            let adaptive = body.get("thinking").is_none_or(|thinking| {
                thinking.get("type").and_then(Value::as_str) == Some("adaptive")
            });
            if adaptive {
                crate::providers::anthropic::completion::drop_unbound_thinking(body);
            }
        }
        Rewrite::AnthropicVersionInBody(version) => {
            remove_preserving_order(body, "model");
            body.insert("anthropic_version".to_owned(), version.as_str().into());
        }
        Rewrite::ToolChoiceNeedsTools => {
            let has_tools = body
                .get("tools")
                .and_then(Value::as_array)
                .is_some_and(|tools| !tools.is_empty());
            if has_tools {
                body.entry("tool_choice")
                    .or_insert_with(|| serde_json::json!({ "type": "auto" }));
            } else {
                remove_preserving_order(body, "tool_choice");
            }
        }
        Rewrite::Stream(stream) => {
            body.insert("stream".to_owned(), Value::Bool(*stream));
        }
        Rewrite::NoStream => {
            remove_preserving_order(body, "stream");
        }
        Rewrite::NoBackground => {
            remove_preserving_order(body, "background");
        }
        Rewrite::StreamUsage => {
            if let Some(options) = body
                .entry("stream_options")
                .or_insert_with(|| Value::Object(Map::new()))
                .as_object_mut()
            {
                options.entry("include_usage").or_insert(Value::Bool(true));
            }
        }
        Rewrite::ReasoningCiphertext(always) => {
            let wanted = *always
                || body.get("reasoning").is_some()
                || body.get("store") == Some(&Value::Bool(false));
            if wanted {
                crate::providers::openai::responses_api::include_ciphertext(body);
            }
        }
        Rewrite::CodexStore => {
            body.insert("store".to_owned(), Value::Bool(false));
        }
        Rewrite::ChatDialect(kind) => {
            crate::providers::openai::wire::chat::rewrite_body(*kind, body)?;
        }
        Rewrite::RouterProvider(route) => {
            crate::providers::openai::wire::chat::select_router_provider(route, body)?;
        }
        Rewrite::GeminiCachedContent(handle) => {
            for name in handles.iter().chain(handle) {
                crate::providers::gemini::completion::with_cached_content(body, name)?;
            }
        }
        Rewrite::MoveLast(key) => {
            if body.contains_key(*key) || raw.iter().any(|entry| entry.key == *key) {
                last.retain(|previous| previous != key);
                last.push(*key);
            }
        }
    }
    Ok(())
}
