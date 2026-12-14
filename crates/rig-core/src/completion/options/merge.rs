//! The one merge of a completion request body: the wire's own encoding of
//! the request, then the mapped options, then the provider options, then
//! `additional_params`, then the closed list of [`Rewrite`]s.
//! [`request_params`] is the only function that builds a [`FinalBody`], and
//! [`check`] reports every refused option before a wire encodes.

use std::borrow::Cow;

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

/// The merged request body. Only [`request_params`] builds one.
/// Serialization writes fields named by [`Rewrite::MoveLast`] after the
/// other fields, in rewrite order.
#[derive(Clone, Debug, PartialEq)]
pub struct FinalBody {
    fields: Map<String, Value>,
    last: Vec<&'static str>,
}

impl Serialize for FinalBody {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.fields.len()))?;
        for (key, value) in &self.fields {
            if !self.last.contains(&key.as_str()) {
                map.serialize_entry(key, value)?;
            }
        }
        for key in &self.last {
            if let Some(value) = self.fields.get(*key) {
                map.serialize_entry(key, value)?;
            }
        }
        map.end()
    }
}

impl FinalBody {
    /// Whether the body has no key.
    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }

    /// The top-level value of `key`.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.fields.get(key)
    }

    /// The value at the JSON pointer `pointer`.
    pub fn pointer(&self, pointer: &str) -> Option<&Value> {
        let mut keys = crate::json_utils::pointer_tokens(pointer)?;
        let first = self.get(&keys.next()?)?;
        keys.try_fold(first, |value, key| crate::json_utils::member(value, &key))
    }

    /// Feed a reflection decoder the merged fields without copying their values.
    /// With insertion-ordered maps, apply `MoveLast` just as serialization does.
    pub fn into_deserializer(
        mut self,
    ) -> impl serde::Deserializer<'static, Error = serde_json::Error> {
        for key in self.last {
            if let Some(value) = remove_preserving_order(&mut self.fields, key) {
                self.fields.insert(key.to_owned(), value);
            }
        }
        Value::Object(self.fields)
    }

    /// The request bytes of an HTTP completion wire: the body as compact
    /// JSON.
    pub fn into_body(self) -> Body {
        let mut bytes = Vec::new();
        // JSON values and string keys serialize infallibly into a byte vector.
        let _ = serde_json::to_writer(&mut bytes, &self);
        Body::Bytes(bytes)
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
            .any(crate::json_utils::holds_wide_integer)
        {
            return crate::json_utils::from_value(&Value::Object(self.fields.clone()));
        }
        let fields = self.fields.iter().map(|(key, value)| (key.as_str(), value));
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
}

impl BaseInput<'_> {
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
        report(self.target, self.request, "cache", reason.into(), SKIPPED)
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
    sends: Vec<Map<String, Value>>,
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

const SKIPPED: &str = "option skipped: the provider cannot honour it";

/// Collect a refusal during a dry run, otherwise apply the request policy.
fn report(
    target: &dyn ReplayTarget,
    request: &CompletionRequest,
    option: impl Into<Cow<'static, str>>,
    reason: String,
    warning: &'static str,
) -> Result<(), EncodeError> {
    let provider = target.provider();
    let model = model_of(target, request);
    let refusal = UnsupportedOption::new(option, provider, model, reason);
    COLLECTED.with(|slot| {
        if let Some(refusals) = slot.borrow_mut().as_mut() {
            refusals.push(refusal);
            return Ok(());
        }
        if request.options.unsupported_policy() == OnUnsupported::Error {
            return Err(EncodeError::unsupported(refusal));
        }
        tracing::warn!(
            option = refusal.option.as_ref(),
            provider,
            model,
            reason = refusal.reason.as_str(),
            "{warning}"
        );
        Ok(())
    })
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
                let Value::Object(send) = value else {
                    return fail(format!(
                        "sent a value that is not a JSON object for the option `{name}`"
                    ));
                };
                settled.sends.push(send);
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
                report(target, request, name, reason, SKIPPED)?;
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
    let layer = provider_layer(target, request, &[]);
    let ignored = report_fields(target, request, layer.refused)?;
    let api = target.api();
    for field in ignored {
        request
            .provider_options
            .remove_field(target.provider(), &[SHARED, api.as_str()], field);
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
        report(target, request, option.as_str(), reason, SKIPPED)?;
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
    if request.options.is_default() {
        let provider = target.provider();
        let model = model_of(target, request);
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
        let raw = request
            .additional_params
            .as_ref()
            .and_then(|params| params.get(field));
        let typed = field != "tools" && raw.is_none_or(|raw| body.get(field) != Some(raw));
        let warning = if typed {
            "option skipped: the model's catalog entry refuses it"
        } else {
            "catalog refusal ignored: sent as written"
        };
        report(target, request, field, reason, warning)?;
        if typed {
            remove_preserving_order(&mut body.fields, field);
        }
    }
    Ok(body)
}

/// The provider fields a wire can send, and the ones it cannot.
#[derive(Default)]
struct ProviderLayer {
    fields: Map<String, Value>,
    refused: Vec<(&'static str, String)>,
}

/// Name each refusal by the winning section. Return the keys to clear
/// only after reporting them all against the original request.
fn report_fields(
    target: &dyn ReplayTarget,
    request: &CompletionRequest,
    refused: Vec<(&'static str, String)>,
) -> Result<Vec<&'static str>, EncodeError> {
    let mut ignored = Vec::new();
    for (field, reason) in refused {
        let provider = target.provider();
        let api = target.api();
        let section = if request
            .provider_options
            .has_field(provider, api.as_str(), field)
        {
            api.as_str()
        } else {
            SHARED
        };
        let name = format!("{provider}.{section}.{field}");
        report(target, request, name, reason, SKIPPED)?;
        ignored.push(field);
    }
    Ok(ignored)
}

/// Merge the route over [`SHARED`] and remove refused fields in wire order.
fn provider_layer(
    target: &dyn ReplayTarget,
    request: &CompletionRequest,
    rewrites: &[Rewrite],
) -> ProviderLayer {
    let provider = target.provider();
    let api = target.api();
    let Some(sections) = request.provider_options.sections(provider) else {
        return ProviderLayer::default();
    };
    let mut layer = ProviderLayer::default();
    let mut route = Map::new();
    for (name, section) in sections {
        let Value::Object(section) = section else {
            continue;
        };
        if name == SHARED {
            layer.fields = section;
        } else if name == api.as_str() {
            route = section;
        } else {
            tracing::debug!(
                provider,
                section = name.as_str(),
                api = api.as_str(),
                "provider options section skipped: the request takes another route"
            );
        }
    }
    deep_merge(&mut layer.fields, route);
    let mut refused = target.refused_fields(request, &layer.fields);
    // The rewrite drops raw `background`, but a typed one must be reported.
    if rewrites.contains(&Rewrite::NoBackground) && layer.fields.contains_key("background") {
        refused.push((
            "background",
            "a WebSocket session takes no `background`".to_owned(),
        ));
    }
    refused.retain(|(field, _)| remove_preserving_order(&mut layer.fields, field).is_some());
    layer.refused = refused;
    layer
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
            let mut fields = raw;
            for key in pointer.rsplit('/').filter(|key| !key.is_empty()) {
                fields = Map::from_iter([(key.to_owned(), Value::Object(fields))]);
            }
            fields
        }
        RawAt::Split { top, rest } => {
            let mut body = Map::new();
            let mut under = Map::new();
            for (key, value) in raw {
                if key == rest || top.contains(&key.as_str()) {
                    body.insert(key, value);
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

/// Replay each layer over the base in order. Pre-merging them would lose
/// scalar replacements between two objects at the same key.
fn merge_layers(
    mut base: Map<String, Value>,
    sends: impl IntoIterator<Item = Map<String, Value>>,
    provider: Map<String, Value>,
    raw: Map<String, Value>,
) -> Map<String, Value> {
    for send in sends {
        deep_merge(&mut base, send);
    }
    deep_merge(&mut base, provider);
    deep_merge(&mut base, raw);
    base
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
    let sends = map
        .into_slots()
        .into_iter()
        .filter_map(|(_, mapping)| match mapping {
            Mapping::Send(Value::Object(send)) => Some(send),
            _ => None,
        });
    let provider = provider_layer(target, request, &[]).fields;
    let raw = raw_layer(request).unwrap_or_default();
    let mut upper = merge_layers(Map::new(), sends, provider, raw);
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
    let provider = provider_layer(target, request, rewrites);
    report_fields(target, request, provider.refused)?;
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
    let upper = merge_layers(
        Map::new(),
        settled.sends.iter().cloned(),
        provider.clone(),
        raw.clone(),
    );
    let mut input = BaseInput {
        target,
        request,
        cache: settled.cache,
        upper: &upper,
        provider: &provider,
        claimed: Vec::new(),
        raw_tools,
    };
    let body = base(&mut input)?;
    for key in input.claimed {
        remove_preserving_order(&mut provider, key);
    }
    let mut body = FinalBody {
        fields: merge_layers(body, settled.sends, provider, raw),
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
    let FinalBody { fields: body, last } = body;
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
            if body.contains_key(*key) {
                last.retain(|previous| previous != key);
                last.push(*key);
            }
        }
    }
    Ok(())
}
