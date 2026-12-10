//! The `chat.completion` document a stream of `chat.completion.chunk`s adds
//! up to, for every Chat dialect.
//!
//! Each choice's `delta` folds into its `message`: text fields append, tool
//! calls merge by `index` with their `arguments` appended, `reasoning_details`
//! and `thinking_blocks` merge as the decoder merges them, and list fields
//! append. Every other field keeps its last non-null value, and a field that
//! only ever arrived as `null` stays `null`, as the unary body states it.

use std::borrow::Cow;

use serde_json::{Map, Value};

use super::{CallKind, ChatEvent, REASONING_DETAIL_KEYS, merge_details};
use crate::json_utils::{ObjectCompleteness, remove_preserving_order};
use crate::wire::document::{Reassemble, keep};

/// The unary document's tag.
const OBJECT: &str = "chat.completion";
/// Top-level chunk fields that pad a stream and are no part of a reply.
const STREAM_PADDING: [&str; 2] = ["obfuscation", "p"];
/// Message fields whose streamed fragments append.
const APPENDED_TEXT: [&str; 4] = ["content", "refusal", "reasoning", "reasoning_content"];
/// Message fields whose streamed entries append.
const APPENDED_LISTS: [&str; 2] = ["annotations", "images"];

/// A `chat.completion` being rebuilt from the frames of one reply.
///
/// Chunks fold into the document, and a whole `chat.completion` frame
/// replaces its choices' messages. The `[DONE]` sentinel and the in-band
/// error envelope add nothing. A bare-string reply
/// has no document, so it finishes `null`, as does a reply no frame added to.
#[derive(Default)]
pub struct ChatCompletion {
    /// Top-level fields, in arrival order. `choices` holds its place and is
    /// filled at the finish.
    envelope: Map<String, Value>,
    /// Each choice in arrival order.
    choices: Vec<Choice>,
    /// Whether a bare string answered.
    bare: bool,
}

/// One choice being rebuilt.
struct Choice {
    /// Its `index` in the reply.
    index: u64,
    fields: Map<String, Value>,
    /// Whether its last frame carried the whole message, so the choice is
    /// kept as sent.
    whole: bool,
    /// Incremental JSON-object completeness per `message.tool_calls` entry.
    call_completeness: Vec<ObjectCompleteness>,
}

impl ChatCompletion {
    /// Fold one `chat.completion` or `chat.completion.chunk` object.
    fn frame(&mut self, frame: &Value) {
        for (key, value) in frame.as_object().into_iter().flatten() {
            match key.as_str() {
                "choices" => {
                    if !self.envelope.contains_key("choices") {
                        self.envelope
                            .insert("choices".to_owned(), Value::Array(Vec::new()));
                    }
                    for choice in value.as_array().into_iter().flatten() {
                        self.choice(choice);
                    }
                }
                // Per-chunk padding against size side channels (OpenAI's
                // `obfuscation`, Mistral's `p`); a unary body has none.
                key if STREAM_PADDING.contains(&key) => {}
                "object" if value.is_string() => {
                    if self.envelope.get("object").and_then(Value::as_str) != Some(OBJECT) {
                        self.envelope
                            .insert("object".to_owned(), Value::from(OBJECT));
                    }
                }
                _ => keep(&mut self.envelope, key, value),
            }
        }
    }

    /// One choice of a frame: its `delta` into the message, or its whole
    /// `message` in place of it, and its other fields kept.
    fn choice(&mut self, chunk: &Value) {
        let index = chunk.get("index").and_then(Value::as_u64).unwrap_or(0);
        let position = self.choices.iter().position(|choice| choice.index == index);
        let choice = match position.and_then(|position| self.choices.get_mut(position)) {
            Some(choice) => choice,
            None => {
                self.choices.push(Choice {
                    index,
                    fields: Map::new(),
                    whole: false,
                    call_completeness: Vec::new(),
                });
                match self.choices.last_mut() {
                    Some(choice) => choice,
                    None => return,
                }
            }
        };
        // A choice that carries its whole message (a whole reply, or a
        // dialect that streams the message so far beside each delta) is
        // kept as sent.
        choice.whole = chunk.get("message").is_some();
        let fields = &mut choice.fields;
        for (key, value) in chunk.as_object().into_iter().flatten() {
            match (key.as_str(), value) {
                ("message", _) => {
                    fields.insert(key.clone(), value.clone());
                }
                ("delta", Value::Object(delta)) if !choice.whole => {
                    if !fields.contains_key("message") {
                        fields.insert("message".to_owned(), Value::Object(Map::new()));
                    }
                    if let Some(Value::Object(message)) = fields.get_mut("message") {
                        merge_delta(message, delta, &mut choice.call_completeness);
                    }
                }
                ("delta", _) if !choice.whole => {}
                ("logprobs", _) if !choice.whole => merge_logprobs(fields, value),
                _ => keep(fields, key, value),
            }
        }
    }
}

impl crate::wire::document::Serves<crate::operation::Completion> for ChatCompletion {}

impl Reassemble<ChatEvent> for ChatCompletion {
    fn absorb(&mut self, event: &ChatEvent) {
        match event {
            ChatEvent::Chunk(frame) | ChatEvent::Whole(frame) => self.frame(frame),
            ChatEvent::BareText(_) => self.bare = true,
            // The sentinel and the error envelope are not part of the
            // document.
            ChatEvent::Done | ChatEvent::Failure(_) => {}
        }
    }

    fn finish(self) -> Value {
        let Self {
            mut envelope,
            mut choices,
            bare,
            ..
        } = self;
        if bare || envelope.is_empty() {
            return Value::Null;
        }
        if envelope.contains_key("choices") {
            // A unary body lists its choices in `index` order; a stream
            // interleaves them.
            choices.sort_by_key(|choice| choice.index);
            let choices = choices
                .into_iter()
                .map(|mut choice| {
                    if let (false, Some(Value::Object(message))) =
                        (choice.whole, choice.fields.get_mut("message"))
                    {
                        finish_message(message);
                    }
                    Value::Object(choice.fields)
                })
                .collect();
            envelope.insert("choices".to_owned(), Value::Array(choices));
        }
        Value::Object(envelope)
    }
}

/// Append `fragment` to the text at `key`; a `null` there starts it.
fn append_text(map: &mut Map<String, Value>, key: &str, fragment: &str) {
    match map.get_mut(key) {
        Some(Value::String(text)) => text.push_str(fragment),
        _ => {
            map.insert(key.to_owned(), Value::from(fragment));
        }
    }
}

/// Fold `part` into `map`: the strings at `appended` keys append, and the
/// other fields are kept.
fn merge_appending(map: &mut Map<String, Value>, part: &Map<String, Value>, appended: &[&str]) {
    for (key, value) in part {
        match value {
            Value::String(fragment) if appended.contains(&key.as_str()) => {
                append_text(map, key, fragment);
            }
            _ => keep(map, key, value),
        }
    }
}

/// Fold one `delta` into the message it continues.
fn merge_delta(
    message: &mut Map<String, Value>,
    delta: &Map<String, Value>,
    call_completeness: &mut Vec<ObjectCompleteness>,
) {
    for (key, value) in delta {
        match (key.as_str(), value) {
            (text, Value::String(fragment)) if APPENDED_TEXT.contains(&text) => {
                append_text(message, key, fragment);
            }
            ("tool_calls", Value::Array(calls)) => {
                for call in calls {
                    merge_call(message, call, call_completeness);
                }
            }
            (reasoning, Value::Array(details)) if REASONING_DETAIL_KEYS.contains(&reasoning) => {
                merge_details(message, reasoning, details.clone());
            }
            (list, Value::Array(entries)) if APPENDED_LISTS.contains(&list) => {
                match message.get_mut(key) {
                    Some(Value::Array(merged)) => merged.extend(entries.iter().cloned()),
                    _ => {
                        message.insert(key.clone(), value.clone());
                    }
                }
            }
            ("audio", Value::Object(audio)) => {
                if !message.contains_key("audio") {
                    message.insert("audio".to_owned(), Value::Object(Map::new()));
                }
                if let Some(Value::Object(merged)) = message.get_mut("audio") {
                    merge_appending(merged, audio, &["data", "transcript"]);
                }
            }
            _ => keep(message, key, value),
        }
    }
}

/// Fold one tool-call fragment into the call it continues, told apart as
/// the decoder tells calls apart. A fragment with an `index` goes to the
/// latest call holding that index, unless it states a new id and that call
/// already has whole arguments or the fragment names a tool: then it starts
/// a new call. A fragment without one goes to the call that states its id,
/// or, stating none, continues the latest call while that call is opaque,
/// its arguments are not yet a whole object, or the fragment brings nothing
/// new; otherwise it starts a new call.
fn merge_call(
    message: &mut Map<String, Value>,
    fragment: &Value,
    call_completeness: &mut Vec<ObjectCompleteness>,
) {
    let Value::Object(fragment) = fragment else {
        return;
    };
    if !matches!(message.get("tool_calls"), Some(Value::Array(_))) {
        message.insert("tool_calls".to_owned(), Value::Array(Vec::new()));
        call_completeness.clear();
    }
    let Some(Value::Array(calls)) = message.get_mut("tool_calls") else {
        return;
    };
    if call_completeness.len() < calls.len() {
        call_completeness.resize(calls.len(), ObjectCompleteness::default());
    }
    let index = fragment.get("index").and_then(Value::as_u64);
    let id = stated_id(fragment);
    let named = |part: &str| {
        fragment
            .get(part)
            .and_then(|part| part.get("name"))
            .and_then(Value::as_str)
            .is_some_and(|name| !name.is_empty())
    };
    let names = named("function") || named("custom");
    let position = match index {
        Some(index) => calls
            .iter()
            .rposition(|call| call.get("index").and_then(Value::as_u64) == Some(index))
            .filter(|&position| {
                calls.get(position).is_none_or(|held| {
                    let replaced = id.as_deref().is_some_and(|id| {
                        held.as_object()
                            .and_then(stated_id)
                            .is_some_and(|held| held.as_ref() != id)
                    });
                    !(replaced
                        && (arguments_complete(held, call_completeness.get(position)) || names))
                })
            }),
        None => match id.as_deref() {
            Some(id) => calls.iter().rposition(|call| {
                call.as_object()
                    .and_then(stated_id)
                    .as_deref()
                    == Some(id)
            }),
            None => {
                let starts = names
                    || fragment
                        .get("function")
                        .and_then(|function| function.get("arguments"))
                        .map(crate::json_utils::value_to_json_cow)
                        .is_some_and(|arguments| !arguments.is_empty());
                calls.len().checked_sub(1).filter(|&last| {
                    calls.get(last).is_some_and(|latest| {
                        CallKind::of(latest) == CallKind::Unknown
                            || !arguments_complete(latest, call_completeness.get(last))
                            || !starts
                    })
                })
            }
        },
    };
    let position = position.unwrap_or_else(|| {
        let mut call = Map::new();
        if let Some(index) = index {
            call.insert("index".to_owned(), Value::from(index));
        }
        calls.push(Value::Object(call));
        call_completeness.push(ObjectCompleteness::default());
        calls.len() - 1
    });
    let Some(Value::Object(call)) = calls.get_mut(position) else {
        return;
    };
    for (key, value) in fragment {
        match (key.as_str(), value) {
            ("index", _) => {}
            ("function" | "custom", Value::Object(function)) => {
                if !call.contains_key(key.as_str()) {
                    call.insert(key.clone(), Value::Object(Map::new()));
                }
                if let Some(Value::Object(merged)) = call.get_mut(key.as_str()) {
                    merge_appending(merged, function, &["arguments", "input"]);
                }
                if key == "function"
                    && let Some(tracker) = call_completeness.get_mut(position)
                    && let Some(arg_val) = function.get("arguments")
                {
                    match arg_val {
                        Value::String(more) => tracker.push(more),
                        _ => {
                            let full = call
                                .get("function")
                                .and_then(|f| f.get("arguments"))
                                .and_then(Value::as_str)
                                .unwrap_or_default();
                            tracker.reset(full);
                        }
                    }
                }
            }
            _ => keep(call, key, value),
        }
    }
}

/// The id a fragment or a rebuilt call states, as the decoder reads it:
/// some providers send `""` or `"null"` for a call they gave no id.
pub(super) fn stated_id(call: &Map<String, Value>) -> Option<Cow<'_, str>> {
    match call.get("id") {
        Some(Value::String(id)) if !id.is_empty() && id != "null" => Some(Cow::Borrowed(id)),
        Some(id @ Value::Number(_)) => Some(Cow::Owned(id.to_string())),
        _ => None,
    }
}

/// Whether a rebuilt call's arguments are already a whole JSON object.
fn arguments_complete(call: &Value, completeness: Option<&ObjectCompleteness>) -> bool {
    if completeness.is_some_and(|tracker| !tracker.is_candidate()) {
        return false;
    }
    call.get("function")
        .and_then(|function| function.get("arguments"))
        .and_then(Value::as_str)
        .is_some_and(crate::json_utils::is_whole_object)
}

/// Append a chunk's token log probabilities to the choice's.
fn merge_logprobs(choice: &mut Map<String, Value>, logprobs: &Value) {
    let (Some(Value::Object(merged)), Value::Object(logprobs)) =
        (choice.get_mut("logprobs"), logprobs)
    else {
        keep(choice, "logprobs", logprobs);
        return;
    };
    for (key, value) in logprobs {
        match (merged.get_mut(key), value) {
            (Some(Value::Array(tokens)), Value::Array(more)) => tokens.extend(more.iter().cloned()),
            _ => keep(merged, key, value),
        }
    }
}

/// Close a rebuilt message as the unary body states it: calls without
/// their stream `index`, and an empty `content` beside calls or a refusal
/// is `null`.
fn finish_message(message: &mut Map<String, Value>) {
    let mut called = false;
    if let Some(Value::Array(calls)) = message.get_mut("tool_calls") {
        for call in calls.iter_mut().filter_map(Value::as_object_mut) {
            remove_preserving_order(call, "index");
        }
        called = !calls.is_empty();
    }
    let refused = message
        .get("refusal")
        .and_then(Value::as_str)
        .is_some_and(|refusal| !refusal.is_empty());
    if (called || refused) && message.get("content").and_then(Value::as_str) == Some("") {
        message.insert("content".to_owned(), Value::Null);
    }
}

#[cfg(test)]
mod tests;
