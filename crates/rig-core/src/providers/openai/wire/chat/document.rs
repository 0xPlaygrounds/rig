//! The `chat.completion` document a stream of `chat.completion.chunk`s adds
//! up to, for every Chat dialect.
//!
//! Each choice's `delta` folds into its `message`: text fields append, tool
//! calls merge by `index` with their `arguments` appended, `reasoning_details`
//! and `thinking_blocks` merge as the decoder merges them, and list fields
//! append. Every other field keeps its last non-null value, and a field that
//! only ever arrived as `null` stays `null`, as the unary body states it.

use std::collections::BTreeMap;

use serde_json::{Map, Value};

use super::{
    CallDelta, ChatEvent, REASONING_DETAIL_KEYS, complete, merge_details, opaque_call, stated_id,
    wire_index,
};
use crate::json_utils::{Lenient, ObjectCompleteness, remove_preserving_order};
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
    /// Interleaved choices in unary order, even for sparse indices.
    choices: BTreeMap<u64, Choice>,
    /// Whether a bare string answered.
    bare: bool,
}

/// One choice being rebuilt.
#[derive(Default)]
struct Choice {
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
                    for chunk in value.as_array().into_iter().flatten() {
                        let index = wire_index(chunk).unwrap_or_default();
                        self.choices.entry(index).or_default().absorb(chunk);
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
}

impl Choice {
    fn absorb(&mut self, chunk: &Value) {
        // A choice that carries its whole message (a whole reply, or a
        // dialect that streams the message so far beside each delta) is
        // kept as sent.
        self.whole = chunk.get("message").is_some();
        let fields = &mut self.fields;
        for (key, value) in chunk.as_object().into_iter().flatten() {
            match (key.as_str(), value) {
                ("message", _) => {
                    fields.insert(key.clone(), value.clone());
                }
                ("delta", Value::Object(delta)) if !self.whole => {
                    if let Some(message) = object_field(fields, "message") {
                        merge_delta(message, delta, &mut self.call_completeness);
                    }
                }
                ("delta", _) if !self.whole => {}
                ("logprobs", _) if !self.whole => merge_logprobs(fields, value),
                _ => keep(fields, key, value),
            }
        }
    }

    fn finish(mut self) -> Value {
        if !self.whole
            && let Some(Value::Object(message)) = self.fields.get_mut("message")
        {
            finish_message(message);
        }
        Value::Object(self.fields)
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
        let mut envelope = self.envelope;
        if self.bare || envelope.is_empty() {
            return Value::Null;
        }
        if let Some(choices) = envelope.get_mut("choices") {
            *choices = Value::Array(self.choices.into_values().map(Choice::finish).collect());
        }
        Value::Object(envelope)
    }
}

/// Initialize absent objects without displacing a previously stated non-object.
fn object_field<'a>(
    map: &'a mut Map<String, Value>,
    key: &str,
) -> Option<&'a mut Map<String, Value>> {
    if !map.contains_key(key) {
        map.insert(key.to_owned(), Value::Object(Map::new()));
    }
    map.get_mut(key)?.as_object_mut()
}

fn append_text(map: &mut Map<String, Value>, key: &str, fragment: &str) {
    match map.get_mut(key) {
        Some(Value::String(text)) => text.push_str(fragment),
        _ => {
            map.insert(key.to_owned(), Value::from(fragment));
        }
    }
}

fn merge_appending(
    map: &mut Map<String, Value>,
    key: &str,
    part: &Map<String, Value>,
    appended: &[&str],
) {
    let Some(merged) = object_field(map, key) else {
        return;
    };
    for (key, value) in part {
        match value {
            Value::String(fragment) if appended.contains(&key.as_str()) => {
                append_text(merged, key, fragment)
            }
            _ => keep(merged, key, value),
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
                merge_details(message, reasoning, details);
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
                merge_appending(message, key, audio, &["data", "transcript"]);
            }
            _ => keep(message, key, value),
        }
    }
}

fn arguments(call: &Value) -> Option<&str> {
    call.at("/function/arguments").and_then(Value::as_str)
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
    let Some(fields) = fragment.as_object() else {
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
    let index = wire_index(fragment);
    let delta = CallDelta::read(fragment);
    let id = delta.id.as_deref();
    let position = match (index, id) {
        (Some(index), _) => calls
            .iter()
            .rposition(|call| wire_index(call) == Some(index))
            .filter(|&pos| {
                calls.get(pos).is_some_and(|held| {
                    let replaced =
                        id.is_some_and(|id| stated_id(held).is_some_and(|held| held != id));
                    !(replaced
                        && (delta.named || complete(call_completeness.get(pos), arguments(held))))
                })
            }),
        (None, Some(id)) => calls
            .iter()
            .rposition(|call| stated_id(call).as_deref() == Some(id)),
        (None, None) => calls.len().checked_sub(1).filter(|&pos| {
            calls.get(pos).is_some_and(|held| {
                delta.continues(
                    opaque_call(held),
                    call_completeness.get(pos),
                    arguments(held),
                )
            })
        }),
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
    for (key, value) in fields {
        match (key.as_str(), value) {
            ("index", _) => {}
            ("function" | "custom", Value::Object(function)) => {
                merge_appending(call, key, function, &["arguments", "input"]);
                if key == "function"
                    && let Some(tracker) = call_completeness.get_mut(position)
                    && let Some(arg_val) = delta.arguments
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
