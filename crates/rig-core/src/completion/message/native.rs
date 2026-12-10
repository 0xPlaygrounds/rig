//! Where an assistant turn came from and the provider items it was decoded
//! from. An [`Origin`] names the wire, provider and requested model of a
//! turn; a [`Native`] holds one provider item verbatim beside the canonical
//! block it decoded to. Its baseline or [`Fingerprint`] detects edits so
//! an edited block stops replaying its stale item.
//!
//! ```
//! use rig_core::message::{AssistantContent, Text};
//!
//! let block = AssistantContent::Text(Text::new("hi"))
//!     .with_native(serde_json::json!({"type": "text", "text": "hi", "citations": []}));
//! assert!(block.native_item().is_some());
//! ```

use std::borrow::Cow;

use serde::{Deserialize, Serialize};

/// The wire format a turn was produced by, for example
/// `"anthropic.messages"`, `"openai.responses"` or `"openai.chat"`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Api(Cow<'static, str>);

impl Api {
    /// The API named `name`, in a const context.
    pub const fn from_static(name: &'static str) -> Self {
        Self(Cow::Borrowed(name))
    }

    /// The API's name.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<&'static str> for Api {
    fn from(name: &'static str) -> Self {
        Self::from_static(name)
    }
}

impl From<String> for Api {
    fn from(name: String) -> Self {
        Self(Cow::Owned(name))
    }
}

impl std::fmt::Display for Api {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// Which wire, provider and model produced an assistant turn.
///
/// `model` is the model the request named. Replay compares it, with `api`
/// and `provider`, against the target: only an exact match replays the
/// turn's provider items.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Origin {
    /// The wire format.
    pub api: Api,
    /// The provider descriptor name (`"anthropic"`).
    pub provider: String,
    /// The model the request named.
    pub model: String,
    /// The model the provider reported, when it reported one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_model: Option<String>,
    /// The provider's response id, when it sent one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_id: Option<String>,
    /// The fingerprint of the request's tools and system prompt. A wire
    /// that binds its items to them ([`ReplayTarget::binds_context`])
    /// replays a turn made under another context as if from another model.
    ///
    /// [`ReplayTarget::binds_context`]: crate::completion::ReplayTarget::binds_context
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<Fingerprint>,
}

impl Origin {
    /// A turn from `model` on `provider` over `api`, with no response
    /// metadata.
    pub fn new(api: impl Into<Api>, provider: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            api: api.into(),
            provider: provider.into(),
            model: model.into(),
            response_model: None,
            response_id: None,
            context: None,
        }
    }

    /// Whether this turn came from exactly the wire, provider and model
    /// `target` names. The one sameness rule replay uses.
    pub fn same_model(&self, api: &Api, provider: &str, model: &str) -> bool {
        &self.api == api && self.provider == provider && self.model == model
    }
}

/// How an assistant turn ended.
///
/// A turn that ended in [`Self::Error`] or [`Self::Aborted`] is kept in
/// history as no answer. An errored turn is never replayed to a model; an
/// aborted one is replayed as the text it had sent.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum StopReason {
    /// The model finished.
    Stop,
    /// The output-token limit cut the turn.
    Length,
    /// The model stopped to call tools.
    ToolUse,
    /// The provider failed the turn or refused it, with its explanation.
    Error(String),
    /// The caller cancelled the turn.
    Aborted(String),
}

impl StopReason {
    /// Whether the turn is incomplete, so it answers nothing.
    pub fn is_failure(&self) -> bool {
        matches!(self, Self::Error(_) | Self::Aborted(_))
    }
}

mod fnv_json;

/// A 64-bit FNV-1a hash of a value's JSON serialization with every object's
/// keys in sorted order and every whole number written as an integer, so a
/// store that reorders keys (Postgres `jsonb`, sorted-key dumps) or writes
/// `20.0` as `20` never changes it. It is stored as 16 hex digits, since a
/// store that reads JSON numbers as doubles would round a 64-bit number.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Fingerprint(u64);

impl Serialize for Fingerprint {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut buf = [b'0'; 16];
        for (idx, slot) in buf.iter_mut().enumerate() {
            let shift = (15 - idx) * 4;
            let nibble = ((self.0 >> shift) & 0x0f) as usize;
            *slot = HEX.get(nibble).copied().unwrap_or(b'0');
        }
        let text = std::str::from_utf8(&buf).unwrap_or("0000000000000000");
        serializer.serialize_str(text)
    }
}

impl<'de> Deserialize<'de> for Fingerprint {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = std::borrow::Cow::<'de, str>::deserialize(deserializer)?;
        u64::from_str_radix(&text, 16)
            .map(Self)
            .map_err(|_| serde::de::Error::custom("a fingerprint is 16 hex digits"))
    }
}

impl Fingerprint {
    /// The fingerprint of `value`'s JSON bytes, keys sorted and whole
    /// numbers as integers.
    pub fn of(value: &impl Serialize) -> Self {
        // Message types always serialize; a failure would only leave a
        // fingerprint no native item matches, which replays canonically.
        serde_json::to_value(value).map_or(Self(fnv_json::FNV_OFFSET), |v| {
            Self::of_canonical(&Canonical(&v))
        })
    }

    /// The fingerprint of `value` hashed exactly as it serializes: every
    /// JSON object inside must already be canonical (wrapped in
    /// [`Canonical`], or with sorted keys and no floats).
    pub(crate) fn of_canonical(value: &impl Serialize) -> Self {
        Self(fnv_json::hash_json(value))
    }
}

/// A JSON value (or object) that serializes canonically: object keys
/// sorted, and whole floats as integers (through `format!("{float:.0}")`
/// parsed back, so `1e20` and `-0.0` come out as that parse writes them).
pub(crate) struct Canonical<'a, T: ?Sized>(pub(crate) &'a T);

impl Serialize for Canonical<'_, serde_json::Map<String, serde_json::Value>> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let len = self.0.len();
        if len <= 1
            || self
                .0
                .keys()
                .zip(self.0.keys().skip(1))
                .all(|(left, right)| left <= right)
        {
            return serializer
                .collect_map(self.0.iter().map(|(key, value)| (key, Canonical(value))));
        }
        if len <= 4 {
            let mut stack = [("", &serde_json::Value::Null); 4];
            for (slot, (key, value)) in stack.iter_mut().zip(self.0.iter()) {
                *slot = (key.as_str(), value);
            }
            if let Some(fields) = stack.get_mut(..len) {
                fields.sort_unstable_by_key(|(left, _)| *left);
                return serializer
                    .collect_map(fields.iter().map(|(key, value)| (*key, Canonical(*value))));
            }
        }
        if len <= 16 {
            let mut stack = [("", &serde_json::Value::Null); 16];
            for (slot, (key, value)) in stack.iter_mut().zip(self.0.iter()) {
                *slot = (key.as_str(), value);
            }
            if let Some(fields) = stack.get_mut(..len) {
                fields.sort_unstable_by_key(|(left, _)| *left);
                return serializer
                    .collect_map(fields.iter().map(|(key, value)| (*key, Canonical(*value))));
            }
        }
        let mut fields: Vec<_> = self.0.iter().collect();
        fields.sort_unstable_by_key(|(left, _)| *left);
        serializer.collect_map(
            fields
                .into_iter()
                .map(|(key, value)| (key, Canonical(value))),
        )
    }
}

impl Serialize for Canonical<'_, serde_json::Value> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            serde_json::Value::Object(fields) => Canonical(fields).serialize(serializer),
            serde_json::Value::Array(values) => {
                serializer.collect_seq(values.iter().map(Canonical))
            }
            serde_json::Value::Number(number) => {
                if number.is_f64()
                    && let Some(float) = number.as_f64()
                    && float.fract() == 0.0
                {
                    if float.is_sign_positive()
                        && (0.0..18_446_744_073_709_551_616.0).contains(&float)
                    {
                        return serializer.serialize_u64(float as u64);
                    }
                    if (-9_223_372_036_854_775_808.0..0.0).contains(&float) {
                        return serializer.serialize_i64(float as i64);
                    }
                    if let Ok(whole) = format!("{float:.0}").parse::<serde_json::Number>() {
                        return whole.serialize(serializer);
                    }
                }
                number.serialize(serializer)
            }
            value => value.serialize(serializer),
        }
    }
}

/// One provider item, verbatim in its API's JSON shape, beside the
/// canonical block (or message) it was decoded to.
///
/// `baseline` compares calls after storage; other blocks and older records
/// use `fingerprint`. An edited block keeps its item for identity, but
/// encoders rebuild it from canonical fields.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Native {
    /// The provider item.
    pub item: serde_json::Value,
    /// The fingerprint of the canonical form the item was decoded to.
    pub fingerprint: Fingerprint,
    /// The original projection of a call containing floats. Floats stay
    /// numeric; integers and strings carry text markers to preserve their type
    /// and exact value. Other blocks and older records use fingerprint-only
    /// validation. Construct this with [`super::AssistantContent::with_native`].
    /// Keep it unchanged when editing the call.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline: Option<serde_json::Value>,
    /// Whether an edit was detected before serialization. A stored edit
    /// stays stale even if JSON parsing makes its numbers equal again.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub edited: bool,
    /// Where the item keeps its reasoning blob, as a JSON pointer such as
    /// `/signature`, when it holds one. The reply fold sets it from the
    /// wire's [`ReplayTarget::blob_slots`].
    ///
    /// [`ReplayTarget::blob_slots`]: crate::completion::ReplayTarget::blob_slots
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blob_slot: Option<Cow<'static, str>>,
}

/// The opaque part of a provider's reasoning item ([`Native::reasoning_blob`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Blob<'a> {
    /// Where it sits in the item, as a JSON pointer such as `/signature`.
    pub key: &'a str,
    /// The blob, as the provider sent it.
    pub value: &'a str,
}

impl Native {
    /// The opaque part of this item, when it holds one: a reasoning
    /// signature or encrypted reasoning, which only the provider that made
    /// it can read and which it may refuse once anything around it changed.
    ///
    /// ```
    /// use rig_core::message::{Fingerprint, Native};
    ///
    /// let native = Native {
    ///     item: serde_json::json!({"type": "thinking", "thinking": "plan", "signature": "c2ln"}),
    ///     fingerprint: Fingerprint::of(&"plan"),
    ///     baseline: None,
    ///     edited: false,
    ///     blob_slot: Some("/signature".into()),
    /// };
    /// assert_eq!(native.reasoning_blob().map(|blob| blob.value), Some("c2ln"));
    /// ```
    pub fn reasoning_blob(&self) -> Option<Blob<'_>> {
        let key = self.blob_slot.as_deref()?;
        let value = self.item.pointer(key)?.as_str()?;
        (!value.is_empty()).then_some(Blob { key, value })
    }

    /// Records the first of `slots` that holds a non-empty string in the
    /// item as its blob, or none. A slot's `*` step stands for each index
    /// of an array in turn, and the index that holds one is recorded.
    pub(crate) fn find_blob(&mut self, slots: &[&'static str]) {
        self.blob_slot = slots.iter().find_map(|slot| blob_in(&self.item, slot));
    }
}

/// Where `slot` finds a non-empty string in `item`, its `*` step, if any,
/// expanded to the first index that holds one.
fn blob_in(item: &serde_json::Value, slot: &'static str) -> Option<Cow<'static, str>> {
    let holds = |pointer: &str| {
        item.pointer(pointer)
            .and_then(serde_json::Value::as_str)
            .is_some_and(|value| !value.is_empty())
    };
    let Some((array, rest)) = slot.split_once("/*/") else {
        return holds(slot).then_some(Cow::Borrowed(slot));
    };
    let entries = item.pointer(array)?.as_array()?.len();
    (0..entries)
        .map(|index| format!("{array}/{index}/{rest}"))
        .find(|pointer| holds(pointer))
        .map(Cow::Owned)
}

pub(super) fn baseline(value: serde_json::Value) -> serde_json::Value {
    use serde_json::Value;
    match value {
        Value::Number(number) if !number.is_f64() => Value::String(format!("i:{number}")),
        Value::String(text) => Value::String(format!("s:{text}")),
        Value::Array(values) => Value::Array(values.into_iter().map(baseline).collect()),
        Value::Object(fields) => Value::Object(
            fields
                .into_iter()
                .map(|(key, value)| (key, baseline(value)))
                .collect(),
        ),
        value => value,
    }
}

pub(super) fn matches_baseline(saved: &serde_json::Value, current: &serde_json::Value) -> bool {
    use serde_json::Value;
    match (saved, current) {
        (Value::String(saved), Value::Number(number)) => {
            let Some(integer) = saved.strip_prefix("i:") else {
                return false;
            };
            if number.is_f64() {
                number
                    .as_f64()
                    .filter(|value| value.fract() == 0.0)
                    .is_some_and(|value| {
                        if value.is_sign_positive()
                            && (0.0..18_446_744_073_709_551_616.0).contains(&value)
                        {
                            let mut buf = [0u8; 20];
                            fnv_json::format_u64(value as u64, &mut buf) == integer.as_bytes()
                        } else if (-9_223_372_036_854_775_808.0..0.0).contains(&value) {
                            let mut buf = [0u8; 21];
                            fnv_json::format_i64(value as i64, &mut buf) == integer.as_bytes()
                        } else {
                            format!("{value:.0}") == integer
                        }
                    })
            } else if let Some(u) = number.as_u64() {
                let mut buf = [0u8; 20];
                fnv_json::format_u64(u, &mut buf) == integer.as_bytes()
            } else if let Some(i) = number.as_i64() {
                let mut buf = [0u8; 21];
                fnv_json::format_i64(i, &mut buf) == integer.as_bytes()
            } else {
                number.to_string() == integer
            }
        }
        (Value::String(saved), Value::String(current)) => {
            saved.strip_prefix("s:") == Some(current.as_str())
        }
        (Value::Array(saved), Value::Array(current)) => {
            saved.len() == current.len()
                && saved
                    .iter()
                    .zip(current)
                    .all(|(saved, current)| matches_baseline(saved, current))
        }
        (Value::Object(saved), Value::Object(current)) => {
            saved.len() == current.len()
                && saved.iter().all(|(key, saved)| {
                    current
                        .get(key)
                        .is_some_and(|current| matches_baseline(saved, current))
                })
        }
        (Value::Number(_), Value::Number(_))
        | (Value::Bool(_), Value::Bool(_))
        | (Value::Null, Value::Null) => saved == current,
        _ => false,
    }
}

/// A provider item with no canonical meaning, such as a hosted-tool step or
/// a compaction record. Only the API that produced it reads it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Opaque {
    /// The provider item.
    pub item: serde_json::Value,
    /// Whether the item goes back to the model that produced it. A
    /// client-executed call nothing answers is kept but never sent.
    pub replay: bool,
}

impl Opaque {
    /// The item's `type` field, when it is an object that has one.
    pub fn kind(&self) -> Option<&str> {
        self.item.get("type").and_then(serde_json::Value::as_str)
    }
}

#[cfg(test)]
mod tests;
