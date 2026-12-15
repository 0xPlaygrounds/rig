//! Native chat requests with separate tool messages and nested function calls.

use serde_json::{Map, Value, json};

use super::wire_ids::WireIds;
use crate::completion::{CompletionRequest, ReplayTarget, ToolDefinition};
use crate::error::EncodeError;
use crate::message::{AssistantMessage, Message, ToolCall, ToolResult, UserContent};
use crate::wire::document::slot;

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
    let model = request.model.as_deref().unwrap_or_else(|| target.model());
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
