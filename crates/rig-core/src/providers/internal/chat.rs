//! Shared native chat conversions for history, tool calls and usage.

use serde_json::{Map, Value, json};

use super::wire_ids::WireIds;
use crate::completion::{CompletionRequest, ReplayTarget, ToolDefinition, Usage, token_sum};
use crate::error::{EncodeError, ProviderError};
use crate::json_utils::Lenient;
use crate::message::{AssistantMessage, Message, ToolCall, ToolName, ToolResult, UserContent};
use crate::operation::{Block, CallFragment, Completion};
use crate::wire::Out;
use crate::wire::document::slot;

/// Optional lists are omitted rather than sent empty.
pub(crate) fn nonempty(items: Vec<Value>) -> Option<Value> {
    (!items.is_empty()).then_some(Value::Array(items))
}

/// A tagged text part. Move serialized tool output directly into the block.
pub(crate) fn text(text: impl Into<String>) -> Value {
    super::object! {"type": "text", "text": Value::String(text.into())}
}

/// Spell calls and results together. Each result splits its user turn at
/// that position, never emitting an empty user message on either side.
pub(crate) fn conversation(
    request: &CompletionRequest,
    target: &dyn ReplayTarget,
    provider: &str,
    user: impl Fn(&[UserContent]) -> Result<Value, EncodeError>,
    tool: impl Fn(&ToolResult, &WireIds) -> Result<Value, EncodeError>,
    assistant: impl Fn(&AssistantMessage, &WireIds) -> Option<Value>,
) -> Result<(String, Vec<Value>), EncodeError> {
    let history = &request.chat_history;
    let model = target.model();
    let ids = WireIds::for_target(history, target, model);
    let mut messages = Vec::new();
    for message in history {
        match &**message {
            Message::System { content } => {
                messages.push(json!({"role": "system", "content": content}))
            }
            Message::Assistant(turn) => messages.extend(assistant(turn, &ids)),
            Message::User { content } => {
                for group in content.split_inclusive(|part| part.as_tool_result().is_some()) {
                    if let [parts @ .., UserContent::ToolResult(result)] = group {
                        if !parts.is_empty() {
                            messages.push(user(parts)?);
                        }
                        messages.push(tool(result, &ids)?);
                    } else {
                        messages.push(user(group)?);
                    }
                }
            }
        }
    }
    if messages.is_empty() {
        return Err(EncodeError::request(format!(
            "{provider} chat request has no messages after conversion"
        )));
    }
    Ok((model.to_owned(), messages))
}

pub(crate) fn function(tool: &ToolDefinition) -> Value {
    json!({"type": "function", "function": {
        "name": tool.name,
        "description": tool.description,
        "parameters": tool.parameters,
    }})
}

/// Update only the canonical call fields of a replayed item.
pub(crate) fn call_item(
    mut item: Map<String, Value>,
    call: &ToolCall,
    ids: &WireIds,
    arguments: Value,
) -> Value {
    item.insert("id".to_owned(), Value::String(ids.spell(&call.id)));
    if let Some(Value::Object(function)) = slot(&mut item, "function", Value::Object) {
        function.insert("name".to_owned(), Value::from(call.function.name.as_str()));
        function.insert("arguments".to_owned(), arguments);
    }
    Value::Object(item)
}

pub(crate) fn wire_index(event: &Value) -> Option<usize> {
    event.u64("index")?.try_into().ok()
}

/// Take a string from a consumed reply, treating ill-typed fields as absent.
pub(crate) fn take_string(value: &mut Value, key: &str) -> Option<String> {
    match value.get_mut(key)? {
        Value::String(text) => Some(std::mem::take(text)),
        _ => None,
    }
}

/// Move a reply's blocks into the decoder without cloning their replay items.
pub(crate) fn take_array(message: &mut Value, key: &str) -> std::vec::IntoIter<Value> {
    match message.get_mut(key) {
        Some(Value::Array(items)) => std::mem::take(items).into_iter(),
        _ => Default::default(),
    }
}

/// A named call keeps its complete item. Leave a nameless fragment for
/// the writer to drop with a warning, without allocating a call id.
pub(crate) fn open_call(
    out: &mut Out<'_, Completion>,
    index: usize,
    item: Value,
    name: impl FnOnce(&Value) -> Option<&str>,
) -> Result<(), ProviderError> {
    let id = item.str("id").unwrap_or_default();
    match ToolName::new(name(&item).unwrap_or_default()) {
        Ok(name) => {
            let id = out.call_id(id);
            out.open(index, Block::Call { id, name }, item)
        }
        Err(_) => out.fragment(
            Some(index),
            CallFragment {
                id: Some(id),
                ..CallFragment::default()
            },
        ),
    }
}

/// A derived total exists only when both inclusive counts are known.
pub(crate) fn with_total(mut usage: Usage) -> Result<Usage, ProviderError> {
    usage.total_tokens = match (usage.input_tokens, usage.output_tokens) {
        (Some(input), Some(output)) => Some(token_sum([input, output])?),
        _ => None,
    };
    Ok(usage)
}
