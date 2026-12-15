//! Explicit conversation renderers and generated-output parsers.

use std::collections::HashSet;
use std::sync::Arc;

use rig_core::completion::{AssistantContent, CompletionRequest, ToolDefinition};
use rig_core::message::{
    CallId, Message, Reasoning, ToolCall, ToolChoice, ToolFunction, ToolName, ToolResultContent,
    UserContent,
};
use serde::{Deserialize, Serialize};

use crate::profile::{
    BEGIN_OF_TEXT, END_OF_TURN, IM_END, IM_START, SMOLLM2_DEFAULT_SYSTEM_PROMPT, START_HEADER,
};
use crate::{CandleError, ConversationProtocol};

const TOOL_CALL_START: &str = "<tool_call>";
const TOOL_CALL_END: &str = "</tool_call>";
const TOOL_RESPONSE_START: &str = "<tool_response>";
const TOOL_RESPONSE_END: &str = "</tool_response>";
const THINK_START: &str = "<think>";
const THINK_END: &str = "</think>";

const QWEN_TOOLS_PREAMBLE: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>";
const QWEN_TOOLS_SUFFIX: &str = "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>";
const QWEN_REQUIRED_INSTRUCTION: &str =
    "\n\nYou must call at least one of the functions provided above before answering.";

#[derive(Debug)]
pub(crate) struct ParsedAssistant {
    pub(crate) items: Vec<AssistantContent>,
    pub(crate) visible_text: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct QwenToolCallEnvelope {
    #[serde(default)]
    id: Option<String>,
    name: String,
    arguments: serde_json::Value,
}

pub(crate) fn render_prompt(
    request: &CompletionRequest,
    protocol: ConversationProtocol,
) -> Result<String, CandleError> {
    if request.output_schema.is_some() {
        return Err(CandleError::UnsupportedFeature(
            "direct output_schema requires constrained decoding; use Rig's tool output mode"
                .to_string(),
        ));
    }
    validate_protocol_inputs(request, protocol)?;
    if !protocol.accepts_tools() {
        if !request.tools.is_empty() {
            return Err(CandleError::UnsupportedFeature(
                "tools require the Qwen3 conversation protocol".to_string(),
            ));
        }
        if request.tool_choice.is_some() {
            return Err(CandleError::UnsupportedFeature(
                "tool_choice requires the Qwen3 conversation protocol".to_string(),
            ));
        }
    }
    let messages = &request.chat_history;
    let (turn_start, role_suffix, turn_end, mut rendered): (&str, &str, &str, String) =
        match protocol {
            ConversationProtocol::Llama3 => (
                START_HEADER,
                "<|end_header_id|>\n\n",
                END_OF_TURN,
                String::from(BEGIN_OF_TEXT),
            ),
            ConversationProtocol::SmolLm2 => (
                IM_START,
                "\n",
                "<|im_end|>\n",
                if matches!(messages.first().map(|m| &**m), Some(Message::System { .. })) {
                    String::new()
                } else {
                    format!("{IM_START}system\n{SMOLLM2_DEFAULT_SYSTEM_PROMPT}{IM_END}\n")
                },
            ),
            ConversationProtocol::Qwen3 => return render_qwen3(request),
        };
    for message in messages {
        let role = match &**message {
            Message::System { .. } => "system",
            Message::User { .. } => "user",
            Message::Assistant(_) => "assistant",
        };
        rendered.push_str(turn_start);
        rendered.push_str(role);
        rendered.push_str(role_suffix);
        write_plain_message_content(message, &mut rendered)?;
        rendered.push_str(turn_end);
    }
    rendered.push_str(turn_start);
    rendered.push_str("assistant");
    rendered.push_str(role_suffix);
    Ok(rendered)
}

fn reserved_markers(protocol: ConversationProtocol) -> &'static [&'static str] {
    match protocol {
        ConversationProtocol::Llama3 | ConversationProtocol::SmolLm2 => {
            protocol.definition().tokenizer_tokens
        }
        ConversationProtocol::Qwen3 => &[
            IM_START,
            IM_END,
            "<tools>",
            "</tools>",
            TOOL_CALL_START,
            TOOL_CALL_END,
            TOOL_RESPONSE_START,
            TOOL_RESPONSE_END,
            THINK_START,
            THINK_END,
        ],
    }
}

fn validate_protocol_inputs(
    request: &CompletionRequest,
    protocol: ConversationProtocol,
) -> Result<(), CandleError> {
    let markers = reserved_markers(protocol);
    let check = |value: &str, field: &'static str| {
        if let Some(&marker) = markers.iter().find(|marker| value.contains(**marker)) {
            return Err(CandleError::ReservedProtocolMarker { field, marker });
        }
        Ok(())
    };
    for tool in &request.tools {
        check(&tool.description, "tool description")?;
        check(
            &serde_json::to_string(&tool.parameters).map_err(|error| {
                CandleError::InvalidToolDefinition {
                    tool: tool.name.to_string(),
                    reason: format!("parameters cannot be serialized: {error}"),
                }
            })?,
            "tool schema",
        )?;
    }
    for message in request.chat_history.iter() {
        match &**message {
            Message::System { content } => {
                check(content, "system message")?;
            }
            Message::Assistant(turn) => {
                for item in turn.content.iter() {
                    match item {
                        AssistantContent::Text(text) => {
                            check(&text.text, "assistant text")?;
                        }
                        AssistantContent::Reasoning(reasoning) => {
                            check(&reasoning.text, "assistant reasoning")?
                        }
                        AssistantContent::ToolCall(call) => {
                            check(&call.function.name, "historical tool name")?;
                            check(
                                &serde_json::to_string(&call.function.arguments).map_err(
                                    |error| {
                                        CandleError::MalformedToolCall(format!(
                                            "historical arguments cannot be serialized: {error}"
                                        ))
                                    },
                                )?,
                                "historical tool arguments",
                            )?;
                        }
                        _ => {}
                    }
                }
            }
            Message::User { content } => {
                for item in content.iter() {
                    match item {
                        UserContent::Text(text) => {
                            check(&text.text, "user text")?;
                        }
                        UserContent::ToolResult(result) => {
                            for item in result.content.iter() {
                                match item {
                                    ToolResultContent::Text(text) => {
                                        check(&text.text, "tool result")?;
                                    }
                                    ToolResultContent::Json { value } => check(
                                        &serde_json::to_string(value).map_err(|_| {
                                            CandleError::UnsupportedPromptContent(
                                                "unserializable JSON tool result",
                                            )
                                        })?,
                                        "JSON tool result",
                                    )?,
                                    ToolResultContent::Image(_) => {}
                                }
                            }
                        }
                        UserContent::Image(_)
                        | UserContent::Audio(_)
                        | UserContent::Video(_)
                        | UserContent::Document(_) => {}
                    }
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn parse_assistant(
    raw: impl Into<String>,
    request: &CompletionRequest,
    protocol: ConversationProtocol,
) -> Result<ParsedAssistant, CandleError> {
    let raw = raw.into();
    match protocol {
        ConversationProtocol::Llama3 | ConversationProtocol::SmolLm2 => Ok(ParsedAssistant {
            items: vec![AssistantContent::text(raw.clone())],
            visible_text: raw,
        }),
        ConversationProtocol::Qwen3 => parse_qwen3_assistant(&raw, request),
    }
}

fn selected_tools(
    request: &CompletionRequest,
) -> Result<(impl Iterator<Item = &ToolDefinition>, bool), CandleError> {
    for tool in &request.tools {
        validate_tool_definition(tool)?;
    }
    let choice = request.tool_choice.as_ref().unwrap_or(&ToolChoice::Auto);
    let (required, selected) = match choice {
        ToolChoice::None | ToolChoice::Auto => (false, None),
        ToolChoice::Required => {
            if request.tools.is_empty() {
                return Err(CandleError::ToolChoiceViolation(
                    "required tool choice was requested without any tools".to_string(),
                ));
            }
            (true, None)
        }
        ToolChoice::Specific { function_names } => {
            if function_names.is_empty() {
                return Err(CandleError::ToolChoiceViolation(
                    "specific tool choice must contain at least one function name".to_string(),
                ));
            }
            let mut requested = HashSet::new();
            for name in function_names {
                if !requested.insert(name.as_str()) {
                    return Err(CandleError::ToolChoiceViolation(format!(
                        "specific tool choice contains duplicate function `{name}`"
                    )));
                }
                if !request.tools.iter().any(|tool| tool.name == *name) {
                    return Err(CandleError::ToolChoiceViolation(format!(
                        "specific tool `{name}` is not present in the request"
                    )));
                }
            }
            (true, Some(requested))
        }
    };
    let tools: &[Arc<ToolDefinition>] = if matches!(choice, ToolChoice::None) {
        &[]
    } else {
        &request.tools
    };
    let tools = tools.iter().map(Arc::as_ref).filter(move |tool| {
        selected
            .as_ref()
            .is_none_or(|names| names.contains(tool.name.as_str()))
    });
    Ok((tools, required))
}

fn validate_tool_definition(tool: &ToolDefinition) -> Result<(), CandleError> {
    let valid_name = tool.name.len() <= 64
        && tool
            .name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'));
    if !valid_name {
        return Err(CandleError::InvalidToolDefinition {
            tool: tool.name.to_string(),
            reason: "name must contain 1-64 ASCII letters, digits, underscores, or hyphens"
                .to_string(),
        });
    }
    let parameters =
        tool.parameters
            .as_object()
            .ok_or_else(|| CandleError::InvalidToolDefinition {
                tool: tool.name.to_string(),
                reason: "parameters must be a JSON Schema object".to_string(),
            })?;
    if parameters
        .get("type")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|kind| kind != "object")
    {
        return Err(CandleError::InvalidToolDefinition {
            tool: tool.name.to_string(),
            reason: "the root parameter schema type must be `object` when present".to_string(),
        });
    }
    Ok(())
}

fn unsupported_user_content(item: &UserContent) -> CandleError {
    CandleError::UnsupportedPromptContent(match item {
        UserContent::Text(_) => "text content",
        UserContent::ToolResult(_) => "tool results",
        UserContent::Image(_) => "image content",
        UserContent::Audio(_) => "audio content",
        UserContent::Video(_) => "video content",
        UserContent::Document(_) => "message document content",
    })
}

fn write_plain_message_content(message: &Message, out: &mut String) -> Result<(), CandleError> {
    match message {
        Message::System { content } => {
            out.push_str(content);
            Ok(())
        }
        Message::User { content } => {
            for (index, item) in content.iter().enumerate() {
                match item {
                    UserContent::Text(text) => {
                        if index > 0 {
                            out.push('\n');
                        }
                        out.push_str(&text.text);
                    }
                    unsupported => return Err(unsupported_user_content(unsupported)),
                }
            }
            Ok(())
        }
        Message::Assistant(turn) => {
            for (index, item) in turn.content.iter().enumerate() {
                match item {
                    AssistantContent::Text(text) => {
                        if index > 0 {
                            out.push('\n');
                        }
                        out.push_str(&text.text);
                    }
                    AssistantContent::ToolCall(_) => {
                        return Err(CandleError::UnsupportedPromptContent("tool calls"));
                    }
                    AssistantContent::Reasoning(_) => {
                        return Err(CandleError::UnsupportedPromptContent(
                            "structured reasoning",
                        ));
                    }
                    AssistantContent::Image(_) => {
                        return Err(CandleError::UnsupportedPromptContent("image content"));
                    }
                    AssistantContent::Opaque(_) => {
                        return Err(CandleError::UnsupportedPromptContent("provider items"));
                    }
                    _ => {
                        return Err(CandleError::UnsupportedPromptContent("assistant content"));
                    }
                }
            }
            Ok(())
        }
    }
}

#[derive(Serialize)]
struct QwenToolWrapper<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    function: QwenFunctionDef<'a>,
}

#[derive(Serialize)]
struct QwenFunctionDef<'a> {
    name: &'a str,
    description: &'a str,
    parameters: &'a serde_json::Value,
}

#[derive(Serialize)]
struct QwenToolCallWire<'a> {
    name: &'a str,
    arguments: &'a serde_json::Map<String, serde_json::Value>,
}

fn render_qwen3(request: &CompletionRequest) -> Result<String, CandleError> {
    let (tools, require_call) = selected_tools(request)?;
    let mut tools = tools.peekable();
    let messages = &request.chat_history;
    let mut rendered = String::new();
    let mut first_message = 0;

    if tools.peek().is_some() {
        rendered.push_str(IM_START);
        rendered.push_str("system\n");
        if let Some(Message::System { content }) = messages.first().map(|m| &**m) {
            rendered.push_str(content);
            rendered.push_str("\n\n");
            first_message = 1;
        }
        rendered.push_str(QWEN_TOOLS_PREAMBLE);
        for tool in tools {
            rendered.push('\n');
            let definition = QwenToolWrapper {
                kind: "function",
                function: QwenFunctionDef {
                    name: &tool.name,
                    description: &tool.description,
                    parameters: &tool.parameters,
                },
            };
            rendered.push_str(&serde_json::to_string(&definition).map_err(|error| {
                CandleError::InvalidToolDefinition {
                    tool: tool.name.to_string(),
                    reason: format!("definition cannot be serialized: {error}"),
                }
            })?);
        }
        rendered.push_str(QWEN_TOOLS_SUFFIX);
        if require_call {
            rendered.push_str(QWEN_REQUIRED_INSTRUCTION);
        }
        rendered.push_str(IM_END);
        rendered.push('\n');
    }

    // A provider handle is the CallId itself. Only outstanding calls can be
    // answered, and a completed ID may be reused by a later turn.
    let mut unresolved = HashSet::<&CallId>::new();
    let mut turn_open = false;
    let mut begin = |out: &mut String, role: &str| {
        if turn_open {
            out.push_str(IM_END);
            out.push('\n');
        }
        out.push_str(IM_START);
        out.push_str(role);
        out.push('\n');
        turn_open = true;
    };
    let mut in_results = false;
    for message in messages.iter().skip(first_message) {
        match &**message {
            Message::System { content } => {
                begin(&mut rendered, "system");
                in_results = false;
                rendered.push_str(content);
            }
            Message::Assistant(turn) => {
                begin(&mut rendered, "assistant");
                in_results = false;
                let content_start = rendered.len();
                for item in turn.content.iter() {
                    match item {
                        AssistantContent::Text(text) => rendered.push_str(&text.text),
                        AssistantContent::Reasoning(_) => {
                            // Official Qwen guidance omits historical thinking. The
                            // final answer and tool calls remain in history.
                        }
                        AssistantContent::ToolCall(call) => {
                            if !unresolved.insert(&call.id) {
                                return Err(CandleError::MalformedToolCall(format!(
                                    "duplicate historical tool-call ID `{}`",
                                    call.id
                                )));
                            }
                            if rendered.len() > content_start {
                                rendered.push('\n');
                            }
                            let envelope = QwenToolCallWire {
                                name: &call.function.name,
                                arguments: &call.function.arguments,
                            };
                            rendered.push_str(TOOL_CALL_START);
                            rendered.push('\n');
                            rendered.push_str(&serde_json::to_string(&envelope).map_err(
                                |error| {
                                    CandleError::MalformedToolCall(format!(
                                        "historical tool call cannot be serialized: {error}"
                                    ))
                                },
                            )?);
                            rendered.push('\n');
                            rendered.push_str(TOOL_CALL_END);
                        }
                        AssistantContent::Image(_) => {
                            return Err(CandleError::UnsupportedPromptContent(
                                "assistant image content",
                            ));
                        }
                        AssistantContent::Opaque(_) => {
                            return Err(CandleError::UnsupportedPromptContent("provider items"));
                        }
                        _ => {
                            return Err(CandleError::UnsupportedPromptContent("assistant content"));
                        }
                    }
                }
            }
            Message::User { content } => {
                // Only consecutive results share a turn across message boundaries.
                if content.is_empty() {
                    begin(&mut rendered, "user");
                    in_results = false;
                }
                for (index, item) in content.iter().enumerate() {
                    match item {
                        UserContent::Text(value) => {
                            if index == 0 || in_results {
                                begin(&mut rendered, "user");
                            } else {
                                rendered.push('\n');
                            }
                            in_results = false;
                            rendered.push_str(&value.text);
                        }
                        UserContent::ToolResult(result) => {
                            if !unresolved.remove(&result.call) {
                                return Err(CandleError::UnmatchedToolResult {
                                    result_id: result.call.to_string(),
                                });
                            }
                            if in_results {
                                rendered.push('\n');
                            } else {
                                begin(&mut rendered, "user");
                            }
                            in_results = true;
                            write_tool_response(&mut rendered, &result.content)?;
                        }
                        unsupported => return Err(unsupported_user_content(unsupported)),
                    }
                }
            }
        }
    }
    if let Some(call_id) = unresolved.iter().next() {
        return Err(CandleError::MalformedToolCall(format!(
            "historical tool call `{call_id}` has no correlated tool result"
        )));
    }
    begin(&mut rendered, "assistant");
    // Request no-thinking mode but still accept a leading reasoning block.
    rendered.push_str("<think>\n\n</think>\n\n");
    Ok(rendered)
}

fn write_tool_response(
    rendered: &mut String,
    content: &[ToolResultContent],
) -> Result<(), CandleError> {
    rendered.push_str(TOOL_RESPONSE_START);
    rendered.push('\n');
    for (index, item) in content.iter().enumerate() {
        if index > 0 {
            rendered.push('\n');
        }
        match item {
            ToolResultContent::Text(value) => rendered.push_str(&value.text),
            ToolResultContent::Json { value } => {
                rendered.push_str(&serde_json::to_string(value).map_err(|error| {
                    CandleError::UnsupportedPromptContent(if error.is_io() {
                        "unserializable JSON tool result"
                    } else {
                        "invalid JSON tool result"
                    })
                })?);
            }
            ToolResultContent::Image(_) => {
                return Err(CandleError::UnsupportedPromptContent("image tool results"));
            }
        }
    }
    rendered.push('\n');
    rendered.push_str(TOOL_RESPONSE_END);
    Ok(())
}

fn parse_qwen3_assistant(
    raw: &str,
    request: &CompletionRequest,
) -> Result<ParsedAssistant, CandleError> {
    let (_, require_call) = selected_tools(request)?;
    let mut remaining = raw.trim();
    let mut items = Vec::new();

    if remaining.starts_with(THINK_START) {
        let end = remaining.find(THINK_END).ok_or_else(|| {
            CandleError::MalformedToolCall("unterminated `<think>` reasoning block".to_string())
        })?;
        let reasoning = remaining[THINK_START.len()..end].trim();
        if !reasoning.is_empty() {
            items.push(AssistantContent::Reasoning(Reasoning::new(reasoning)));
        }
        remaining = remaining[end + THINK_END.len()..].trim_start();
    } else if remaining.contains(THINK_END) {
        return Err(CandleError::MalformedToolCall(
            "encountered `</think>` without a leading `<think>` block".to_string(),
        ));
    }
    if remaining.contains("<tool-call") || remaining.contains("</tool-call") {
        return Err(CandleError::MalformedToolCall(
            "encountered unsupported `<tool-call>` delimiter; expected `<tool_call>`".to_string(),
        ));
    }
    if remaining.contains(THINK_START) || remaining.contains(THINK_END) {
        return Err(CandleError::MalformedToolCall(
            "reasoning blocks are only valid once at the beginning of a Qwen3 turn".to_string(),
        ));
    }

    let mut seen_ids = HashSet::new();
    let mut tool_calls = 0usize;
    while let Some(start) = remaining.find(TOOL_CALL_START) {
        if remaining[..start].contains(TOOL_CALL_END) {
            return Err(CandleError::MalformedToolCall(
                "encountered `</tool_call>` before `<tool_call>`".to_string(),
            ));
        }
        push_text(&mut items, &remaining[..start])?;
        let body_start = start + TOOL_CALL_START.len();
        let after_start = &remaining[body_start..];
        let end = after_start.find(TOOL_CALL_END).ok_or_else(|| {
            CandleError::MalformedToolCall("unterminated `<tool_call>` block".to_string())
        })?;
        let body = after_start[..end].trim();
        if body.contains(TOOL_CALL_START) {
            return Err(CandleError::MalformedToolCall(
                "nested `<tool_call>` blocks are invalid".to_string(),
            ));
        }
        let envelope: QwenToolCallEnvelope = serde_json::from_str(body).map_err(|error| {
            CandleError::MalformedToolCall(format!("invalid JSON envelope: {error}"))
        })?;
        if envelope.name.is_empty() {
            return Err(CandleError::MalformedToolCall(
                "tool name must not be empty".to_string(),
            ));
        }
        if !envelope.arguments.is_object() {
            return Err(CandleError::MalformedToolCall(
                "tool arguments must be a JSON object".to_string(),
            ));
        }
        if let Some(id) = &envelope.id
            && (id.is_empty() || !seen_ids.insert(id.clone()))
        {
            return Err(CandleError::MalformedToolCall(format!(
                "duplicate or empty tool-call ID `{id}`"
            )));
        }
        let name = ToolName::new(envelope.name)
            .map_err(|error| CandleError::MalformedToolCall(error.to_string()))?;
        // Rig issues an id for an id-less envelope.
        items.push(AssistantContent::ToolCall(ToolCall::from_wire(
            envelope.id.unwrap_or_default(),
            ToolFunction::new(name, envelope.arguments),
        )));
        tool_calls += 1;
        remaining = after_start[end + TOOL_CALL_END.len()..].trim_start();
    }
    if remaining.contains(TOOL_CALL_END) {
        return Err(CandleError::MalformedToolCall(
            "encountered `</tool_call>` without `<tool_call>`".to_string(),
        ));
    }
    push_text(&mut items, remaining)?;

    if require_call && tool_calls == 0 {
        return Err(CandleError::ToolChoiceViolation(
            "the model returned no tool call for a required/specific choice".to_string(),
        ));
    }
    // Duplicate visible text only after validation. Each separator belongs to
    // the emitted block as well as the final response.
    let mut visible_text = String::new();
    for item in &mut items {
        if let AssistantContent::Text(text) = item {
            if !visible_text.is_empty() {
                text.text.insert(0, ' ');
            }
            visible_text.push_str(&text.text);
        }
    }
    Ok(ParsedAssistant {
        items,
        visible_text,
    })
}

fn push_text(items: &mut Vec<AssistantContent>, text: &str) -> Result<(), CandleError> {
    for marker in [
        IM_START,
        IM_END,
        "<tools>",
        "</tools>",
        TOOL_RESPONSE_START,
        TOOL_RESPONSE_END,
    ] {
        if text.contains(marker) {
            return Err(CandleError::MalformedToolCall(format!(
                "generated visible text contains reserved protocol marker `{marker}`"
            )));
        }
    }
    let text = text.trim();
    if !text.is_empty() {
        items.push(AssistantContent::text(text));
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::indexing_slicing, clippy::panic)]
mod tests;
