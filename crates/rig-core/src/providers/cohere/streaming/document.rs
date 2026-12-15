//! The native Chat reassembler: a stream of events rebuilds the chat
//! response a unary call returns.

use std::collections::BTreeMap;

use serde_json::{Map, Value};

use super::{ChatEvent, PLAN};
use crate::json_utils::Lenient;
use crate::providers::internal::chat;
use crate::wire::document::{Reassemble, keep};

/// The native chat response a stream of events adds up to.
///
/// `message-start` gives `id` and the message's skeleton, less an empty
/// `tool_plan`, which a unary reply without a plan leaves out. `content-start`
/// places a content part at its index and `content-delta` appends to its
/// text fields. `tool-plan-delta` appends to `message.tool_plan`.
/// `tool-call-start` places a call at its index and `tool-call-delta`
/// appends to its `function.arguments`. `citation-start` places a citation
/// at its index in `message.citations`. A delta's `logprobs` join the
/// reply's. `message-end` gives `finish_reason`, `usage` and, on a failed
/// reply, `error`. A whole reply is its own document.
#[derive(Debug, Default)]
pub struct ChatResponse {
    /// The top-level fields: `id`, then what `message-end` states.
    top: Map<String, Value>,
    /// The message fields `message-start` states.
    message: Map<String, Value>,
    content: BTreeMap<u64, Map<String, Value>>,
    tool_plan: String,
    tool_calls: BTreeMap<u64, Map<String, Value>>,
    citations: BTreeMap<u64, Value>,
    logprobs: Vec<Value>,
    /// A whole reply, which is the document as sent.
    whole: Option<Value>,
}

/// Fold `fields` into `into`: a string appends to a string, an object folds
/// into an object, any other non-null value replaces, and `null` only fills
/// an absent key.
fn append<'a>(
    into: &mut Map<String, Value>,
    fields: impl IntoIterator<Item = (&'a String, &'a Value)>,
) {
    for (key, value) in fields {
        match (into.get_mut(key), value) {
            (Some(Value::String(text)), Value::String(more)) => text.push_str(more),
            (Some(Value::Object(inner)), Value::Object(more)) => append(inner, more),
            _ => keep(into, key, value),
        }
    }
}

/// The entries of `slots` in index order, as a list.
fn listed<T: Into<Value>>(slots: BTreeMap<u64, T>) -> Option<Value> {
    chat::nonempty(slots.into_values().map(Into::into).collect())
}

impl crate::wire::document::Serves<crate::operation::Completion> for ChatResponse {}

impl Reassemble<ChatEvent> for ChatResponse {
    fn absorb(&mut self, event: &ChatEvent) {
        let fields = &event.fields;
        let index = fields.u64("index").unwrap_or(0);
        let message = event.message();
        let update = |key: &str, slots: &mut BTreeMap<u64, Map<String, Value>>, start: bool| {
            if let Some(fields) = message.obj(key) {
                if start {
                    slots.insert(index, fields.clone());
                } else {
                    append(slots.entry(index).or_default(), fields);
                }
            }
        };
        match event.kind() {
            "" => self.whole = Some(fields.clone()),
            "message-start" => {
                if let Some(id) = fields.get("id") {
                    self.top.insert("id".to_owned(), id.clone());
                }
                if let Value::Object(fields) = message {
                    // The skeleton's empty plan is absent from a unary reply.
                    append(
                        &mut self.message,
                        fields.iter().filter(|(key, _)| *key != PLAN),
                    );
                }
                self.tool_plan
                    .push_str(message.str(PLAN).unwrap_or_default());
            }
            "content-start" => update("content", &mut self.content, true),
            "content-delta" => update("content", &mut self.content, false),
            "tool-call-start" => update("tool_calls", &mut self.tool_calls, true),
            "tool-call-delta" => update("tool_calls", &mut self.tool_calls, false),
            "tool-plan-delta" => self
                .tool_plan
                .push_str(message.str(PLAN).unwrap_or_default()),
            "citation-start" => {
                if let Some(citation) = message.get("citations").filter(|value| !value.is_null()) {
                    self.citations.insert(index, citation.clone());
                }
            }
            "message-end" => {
                if let Some(Value::Object(end)) = fields.get("delta") {
                    append(&mut self.top, end);
                }
            }
            _ => {}
        }
        match fields.get("logprobs") {
            None | Some(Value::Null) => {}
            Some(Value::Array(logprobs)) => self.logprobs.extend(logprobs.iter().cloned()),
            Some(logprobs) => self.logprobs.push(logprobs.clone()),
        }
    }

    fn finish(self) -> Value {
        if let Some(whole) = self.whole {
            return whole;
        }
        let mut message = self.message;
        let lists = [
            ("content", listed(self.content)),
            ("tool_calls", listed(self.tool_calls)),
            ("citations", listed(self.citations)),
        ];
        for (key, list) in lists {
            if let Some(list) = list {
                message.insert(key.to_owned(), list);
            }
        }
        if !self.tool_plan.is_empty() {
            message.insert(PLAN.to_owned(), Value::String(self.tool_plan));
        }
        let mut document = self.top;
        if !message.is_empty() {
            document.insert("message".to_owned(), Value::Object(message));
        }
        if !self.logprobs.is_empty() {
            document.insert("logprobs".to_owned(), Value::Array(self.logprobs));
        }
        if document.is_empty() {
            Value::Null
        } else {
            Value::Object(document)
        }
    }
}
