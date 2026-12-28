//! Anthropic Messages requests: model identifiers, the request body built
//! as JSON from a prepared request, prompt-cache breakpoints, and the strict
//! tool schemas Anthropic's constrained decoding takes.
//!
//! Cache markers are validated after raw request overrides: at most four,
//! with one-hour markers before five-minute markers. Native thinking replay
//! omits response-only token estimates without changing stored signed text,
//! signatures, or raw responses.
//!
//! ```
//! use rig_core::providers::anthropic::completion::{CLAUDE_SONNET_4_6, CacheTtl};
//!
//! let ttl = CacheTtl::OneHour;
//! # let _ = (ttl, CLAUDE_SONNET_4_6);
//! ```

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::borrow::{Borrow, Cow};
use std::collections::BTreeSet;
use std::sync::Arc;

#[doc(hidden)]
use super::wire::Messages;
use crate::catalog::{ModelFacts, ModelSpec};
use crate::completion::options::{BaseInput, FinalBody, RawAt, Rewrite, request_params};
use crate::completion::{self, CompletionRequest, Replay, ReplayTarget};
use crate::error::EncodeError;
use crate::json_utils::Lenient;
use crate::json_utils::remove_preserving_order;
#[cfg(test)]
use crate::message::DocumentMediaType;
use crate::message::{
    self, AssistantContent, Attachment, DocumentSourceKind, ImageMediaType, MediaLink, Message,
    ToolResultContent, UserContent,
};
use crate::providers::internal::chat::{nonempty, text};
use crate::providers::internal::wire_ids::WireIds;
use crate::providers::internal::{object, set_fields};
use crate::wire::Mode;

/// Claude Fable 5.2, API ID `claude-fable-5-2`: 128K default `max_tokens`,
/// mid-conversation system messages kept in `messages`. It rejects a forced
/// tool choice, so the extractor uses native structured output instead of
/// forcing its `submit` tool.
pub const CLAUDE_FABLE_5_2: &str = "claude-fable-5-2";
/// Claude Fable 5.1, API ID `claude-fable-5-1`: 128K default `max_tokens`,
/// mid-conversation system messages kept in `messages`. It rejects a forced
/// tool choice, so the extractor uses native structured output instead of
/// forcing its `submit` tool.
pub const CLAUDE_FABLE_5_1: &str = "claude-fable-5-1";
/// Claude Opus 5.6, API ID `claude-opus-5-6`: takes the same requests as
/// [`CLAUDE_OPUS_5_5`].
pub const CLAUDE_OPUS_5_6: &str = "claude-opus-5-6";
/// Claude Sonnet 5.6, API ID `claude-sonnet-5-6`: takes the same requests as
/// [`CLAUDE_OPUS_5_6`]. Unlike on Claude Sonnet 5.5, thinking cannot be turned
/// off, and the default effort is medium.
pub const CLAUDE_SONNET_5_6: &str = "claude-sonnet-5-6";
/// Claude Opus 5.5, API ID `claude-opus-5-5`: 128K default `max_tokens`,
/// mid-conversation system messages kept in `messages`. It rejects a forced
/// tool choice, so the extractor uses native structured output instead of
/// forcing its `submit` tool.
pub const CLAUDE_OPUS_5_5: &str = "claude-opus-5-5";
/// Claude Sonnet 5.5, API ID `claude-sonnet-5-5`: 128K default `max_tokens`,
/// mid-conversation system messages kept in `messages` (unlike Claude
/// Sonnet 5). It rejects a forced tool choice, so the extractor uses native
/// structured output instead of forcing its `submit` tool.
pub const CLAUDE_SONNET_5_5: &str = "claude-sonnet-5-5";
/// `claude-fable-5` completion model
pub const CLAUDE_FABLE_5: &str = "claude-fable-5";
/// `claude-opus-5` completion model
pub const CLAUDE_OPUS_5: &str = "claude-opus-5";
/// `claude-sonnet-5` completion model
pub const CLAUDE_SONNET_5: &str = "claude-sonnet-5";
/// `claude-opus-4-6` completion model
pub const CLAUDE_OPUS_4_6: &str = "claude-opus-4-6";
/// `claude-opus-4-7` completion model
pub const CLAUDE_OPUS_4_7: &str = "claude-opus-4-7";
/// `claude-opus-4-8` completion model
pub const CLAUDE_OPUS_4_8: &str = "claude-opus-4-8";
/// `claude-sonnet-4-6` completion model
pub const CLAUDE_SONNET_4_6: &str = "claude-sonnet-4-6";
/// `claude-haiku-4-5` completion model
pub const CLAUDE_HAIKU_4_5: &str = "claude-haiku-4-5";

/// An `anthropic-version` header value.
pub const ANTHROPIC_VERSION_2023_06_01: &str = "2023-06-01";
/// The `anthropic-version` header value rig sends.
pub const ANTHROPIC_VERSION_LATEST: &str = ANTHROPIC_VERSION_2023_06_01;

/// Cache-breakpoint lifetime: five minutes by default, or one hour.
#[derive(Debug, Deserialize, Serialize, Clone, PartialEq, Default)]
pub enum CacheTtl {
    /// 5-minute TTL (default).
    #[default]
    #[serde(rename = "5m")]
    FiveMinutes,
    /// 1-hour TTL.
    #[serde(rename = "1h")]
    OneHour,
}

/// The facts of Anthropic's `model`: the spec the wire was connected to,
/// else its catalog's entry by the one lookup rule (an id as listed, or a
/// dated snapshot of one). A gateway's `anthropic/` spelling of an id names
/// that id. `None` for a model the catalog does not list, which gets the
/// newest models' behaviour.
pub(super) fn spec<'f>(facts: &'f ModelFacts, model: &str) -> Option<&'f ModelSpec> {
    let vendor = super::ANTHROPIC.name;
    facts.for_model(vendor, model).or_else(|| {
        let id = model.strip_prefix(vendor)?.strip_prefix('/')?;
        facts.for_model(vendor, id)
    })
}

/// The published synchronous output limit of a listed model. A model the
/// catalog does not list under the `claude-opus-4`, `claude-sonnet-4` or
/// `claude-haiku-4-5` prefixes takes 64000; any other requires an explicit
/// `max_tokens` value.
pub(super) fn default_max_tokens_for_model(facts: &ModelFacts, model: &str) -> Option<u64> {
    match spec(facts, model) {
        Some(spec) => spec.max_output_tokens.map(u64::from),
        None => ["claude-opus-4", "claude-sonnet-4", "claude-haiku-4-5"]
            .iter()
            .any(|prefix| model.starts_with(prefix))
            .then_some(64_000),
    }
}

/// Whether `model` rejects a forced tool choice.
pub(super) fn rejects_forced_tool_choice(facts: &ModelFacts, model: &str) -> bool {
    spec(facts, model).is_some_and(|spec| spec.compat.rejects_forced_tool_choice)
}

/// Whether `model` takes `role: "system"` inside `messages` (the
/// mid-conversation system messages page). A model the catalog does not
/// list takes system text only in the request's `system`.
pub(super) fn takes_mid_conversation_system(facts: &ModelFacts, model: &str) -> bool {
    spec(facts, model).is_some_and(|spec| spec.compat.mid_conversation_system)
}

/// Whether the Claude `model` binds its thinking blocks to the request's
/// tools and system prompt.
pub(super) fn binds_context(facts: &ModelFacts, model: &str) -> bool {
    spec(facts, model).is_some_and(|spec| spec.compat.binds_context)
}

/// The beta that lets a request ask Anthropic to drop a thinking block bound
/// to another context instead of rejecting the request.
pub(super) const THINKING_BINDING_BETA: &str = "thinking-binding-controls-2026-08-01";

/// The beta flag that streams tool input as it is written, for a provider
/// that rejects the per-tool `eager_input_streaming` field.
pub(super) const FINE_GRAINED_TOOL_STREAMING_BETA: &str = "fine-grained-tool-streaming-2025-05-14";
/// The `anthropic-beta` flag fast mode needs.
pub(super) const FAST_MODE_BETA: &str = "fast-mode-2026-02-01";

/// Whether a request to `model` on `wire`, with `thinking` as the caller
/// sets it, asks Anthropic to drop thinking bound to another context:
/// Anthropic's own API, for a model whose thinking binds, in
/// adaptive thinking (the default when the caller names none), the only
/// mode that takes the binding. Its turns then replay verbatim whatever the
/// context. In another mode (`disabled`, `between_tools`) a turn made under
/// another context replays as another model's.
pub(super) fn drops_unbound_thinking(
    wire: &Messages,
    model: &str,
    thinking: Option<&Value>,
) -> bool {
    let adaptive = thinking.is_none_or(|thinking| thinking.str("type") == Some("adaptive"));
    wire.binds_context(model) && adaptive
}

/// `body`'s `thinking` with `drop_block` set: the caller's adaptive
/// settings, or the model's default adaptive thinking when it names none.
pub(crate) fn drop_unbound_thinking(body: &mut Map<String, Value>) {
    let binding = || json!({ "prefix_mismatch_behavior": "drop_block" });
    match body.get_mut("thinking") {
        Some(Value::Object(thinking)) => {
            thinking.entry("block_binding").or_insert_with(binding);
        }
        Some(_) => {}
        None => {
            let thinking = object! { "type": "adaptive", "block_binding": binding() };
            body.insert("thinking".into(), thinking);
        }
    }
}

/// The Messages request body for `request`, already prepared, on `wire`:
/// the wire's encoding of the request, then the mapped options, then
/// `additional_params`, merged by [`request_params`].
///
/// # Errors
///
/// When no `max_tokens` applies, an option is refused, `additional_params`
/// is not an object or carries malformed `tools` or `cache_control`, the
/// caching settings conflict, or a part has a form the wire's `encodes`
/// refuses.
pub(super) fn body(
    wire: &Messages,
    request: &CompletionRequest,
    mode: Mode,
) -> Result<FinalBody, EncodeError> {
    let model = &wire.model;
    let max_tokens = wire
        .max_tokens(request, model)
        .ok_or_else(|| EncodeError::request("`max_tokens` must be set for Anthropic"))?;
    let mut rewrites = Vec::new();
    if wire.binds_context(model) {
        rewrites.push(Rewrite::DropUnboundThinking);
    }
    if wire.provider.addressing == super::wire::Addressing::Url {
        rewrites.push(Rewrite::AnthropicVersionInBody(
            wire.provider.version.clone(),
        ));
    }
    if mode == Mode::Streaming {
        rewrites.push(Rewrite::Stream(true));
        // Anthropic rejects tool_choice without tools.
        rewrites.push(Rewrite::ToolChoiceNeedsTools);
    }
    let body = request_params(
        wire,
        request,
        |input| base(wire, request, model, max_tokens, input),
        RawAt::Top,
        &rewrites,
    )?;
    validate_cache_control(&body)?;
    Ok(body)
}

/// The wire's own encoding of `request`: messages, tools, the typed fields
/// and the cache markers placed inside them.
fn base(
    wire: &Messages,
    request: &CompletionRequest,
    model: &str,
    max_tokens: u64,
    input: &mut BaseInput<'_>,
) -> Result<Map<String, Value>, EncodeError> {
    let top = input
        .param("cache_control")
        .filter(|marker| !marker.is_null())
        .map(marker_ttl)
        .transpose()?;
    let supports_strict = wire.provider.dialect.quirks.strict_tool_schemas;
    let default_strict = wire.strict_tools && supports_strict;
    let eager = wire.tool_input_streaming == super::wire::ToolInputStreaming::Eager;
    let mut tools = tools(
        &request.tools,
        input.raw_tools()?,
        supports_strict,
        default_strict,
        eager,
    );
    let (mut system, leading_system_blocks, history) = split_system(
        &request.chat_history,
        takes_mid_conversation_system(&wire.facts, model),
    );
    let ids = WireIds::for_target(&history, wire, model);
    let mut messages: Vec<Value> = Vec::new();
    // A turn's wire position and the end of its prefix differ when the
    // turn is empty or a system block intervenes.
    let mut turns = Vec::new();
    for message in &history {
        let at = messages.len();
        messages.extend(message_json(message, wire, &ids)?);
        if !request.cache_points.is_empty() && !matches!(&**message, Message::System { .. }) {
            turns.push((at, messages.len(), message.as_ref()));
        }
    }
    let ending = |count: usize| match count {
        0 => Some(Spot::System),
        n => turns
            .get(n - 1)
            .map(|(_, end, _)| end.checked_sub(1).map_or(Spot::System, Spot::last)),
    };
    let mut points = Vec::with_capacity(request.cache_points.len());
    for point in &request.cache_points {
        let spot = match *point {
            completion::CachePoint::Tools => Some(Spot::Tools),
            completion::CachePoint::System => Some(Spot::System),
            completion::CachePoint::SystemPrefix(count) => {
                (count >= 1 && count <= leading_system_blocks).then_some(Spot::SystemBlock(count))
            }
            completion::CachePoint::Messages(turns) => ending(turns),
            completion::CachePoint::Within { message, items } => {
                let Some(&(at, _, turn)) = turns.get(message) else {
                    continue;
                };
                let blocks = match turn {
                    Message::User { content } => content
                        .iter()
                        .take(items)
                        .filter(|part| sends_user(part))
                        .count(),
                    Message::Assistant(turn) => turn
                        .content
                        .iter()
                        .take(items)
                        .filter(|block| wire.sends_alone(block))
                        .count(),
                    Message::System { .. } => 0,
                };
                if blocks == 0 {
                    ending(message)
                } else {
                    Some(Spot::Message(at, blocks))
                }
            }
        };
        points.extend(spot);
    }
    // MiniMax honours a cache through block markers the manual placement
    // writes.
    let placed = input.cache().is_some() && wire.provider.dialect.name == super::wire::MINIMAX.name;
    apply_cache_control(
        wire,
        Markers {
            placed,
            top,
            points,
        },
        &mut system,
        &mut messages,
        &mut tools,
    )?;
    let output_format = wire.provider.dialect.quirks.supports_output_format;
    if request.output_schema.is_some() && !output_format {
        tracing::warn!(
            "Structured outputs are not supported by this provider; ignoring output_schema"
        );
    }
    let output_config = request
        .output_schema
        .as_ref()
        .filter(|_| output_format)
        .map(|output| {
            let mut schema = output.to_value();
            if output.sanitize {
                sanitize_schema(&mut schema);
            }
            object! { "format": object! { "type": "json_schema", "schema": schema } }
        });
    let container = input
        .param("container")
        .is_none()
        .then(|| container(&history))
        .flatten();
    Ok(set_fields([
        ("model", Some(json!(model))),
        ("messages", Some(Value::Array(messages))),
        ("max_tokens", Some(json!(max_tokens))),
        ("system", nonempty(system)),
        ("temperature", request.temperature.map(Value::from)),
        (
            "tool_choice",
            request.tool_choice.as_ref().map(tool_choice).transpose()?,
        ),
        ("tools", nonempty(tools)),
        ("output_config", output_config),
        ("container", container.map(Value::String)),
    ]))
}

/// `message` on the wire, its tool ids spelled by `ids`. `None` when no
/// block is left to send.
fn message_json(
    message: &Message,
    target: &Messages,
    ids: &WireIds,
) -> Result<Option<Value>, EncodeError> {
    let (role, content): (&str, Vec<Value>) = match message {
        Message::System { content } => ("system", vec![text(content)]),
        Message::User { content } => {
            let mut parts = Vec::with_capacity(content.len());
            let mut images = Vec::new();
            for part in content.iter().filter(|part| sends_user(part)) {
                parts.push(user_part(part, ids, &mut images)?);
            }
            // Error results accept text only; keep their images after the result run.
            parts.extend(images);
            ("user", parts)
        }
        Message::Assistant(turn) => (
            "assistant",
            turn.content
                .iter()
                .filter(|block| target.sends_alone(block))
                .map(|block| assistant_part(block, target, ids))
                .collect(),
        ),
    };
    Ok((!content.is_empty()).then(|| object! {"role": role, "content": content}))
}

/// Blank text has no position on the wire.
fn sends_user(part: &UserContent) -> bool {
    !matches!(part, UserContent::Text(part) if part.text.trim().is_empty())
}

fn user_part(
    part: &UserContent,
    ids: &WireIds,
    images: &mut Vec<Value>,
) -> Result<Value, EncodeError> {
    Ok(match part {
        UserContent::Text(part) => text(&part.text),
        UserContent::ToolResult(result) => {
            let mut content = Vec::with_capacity(result.content.len());
            for part in &result.content {
                content.push(match part {
                    ToolResultContent::Text(part) if part.text.trim().is_empty() => continue,
                    ToolResultContent::Text(part) => text(&part.text),
                    ToolResultContent::Json { value } => text(value.to_string()),
                    ToolResultContent::Image(image) if result.is_error => {
                        images.push(image_part(image)?);
                        continue;
                    }
                    ToolResultContent::Image(part) => image_part(part)?,
                });
            }
            let content = nonempty(content).unwrap_or_else(|| {
                Value::from(if result.is_error {
                    "Tool failed with no output."
                } else {
                    ""
                })
            });
            Value::Object(set_fields([
                ("type", Some(json!("tool_result"))),
                ("tool_use_id", Some(Value::from(ids.spell(&result.call)))),
                ("content", Some(content)),
                ("is_error", result.is_error.then_some(Value::Bool(true))),
            ]))
        }
        UserContent::Image(part) => image_part(part)?,
        UserContent::Document(document) => document_part(document)?,
        UserContent::Audio(_) | UserContent::Video(_) => return Err(unsendable()),
    })
}

fn image_part(image: &message::Image) -> Result<Value, EncodeError> {
    Ok(object! { "type": "image", "source": source(image_source(image))? })
}

/// A document block: its source, and the `title`, `context` and
/// `citations` its `additional_params` name.
fn document_part(document: &message::DocumentContent) -> Result<Value, EncodeError> {
    let params = document.additional_params.as_ref();
    let param = |key: &str| params.and_then(|params| params.get(key));
    let text = |key: &str| param(key).filter(|value| value.is_string()).cloned();
    let citations = match param("citations") {
        None => None,
        Some(citations) => Some(json!({ "enabled": citations.bool("enabled").ok_or_else(|| {
            EncodeError::request("Document `additional_params.citations` must be `{\"enabled\": bool}`")
        })? })),
    };
    Ok(Value::Object(set_fields([
        ("type", Some(json!("document"))),
        ("source", Some(source(document_source(document))?)),
        ("title", text("title")),
        ("context", text("context")),
        ("citations", citations),
    ])))
}

/// One assistant block on the wire: the current provider item without
/// response-only thinking token estimates, else its canonical fields with the
/// identity keys of an edited item. Only called for blocks `sends_alone` accepts.
fn assistant_part(block: &AssistantContent, target: &Messages, ids: &WireIds) -> Value {
    let identity = match block.replay(target, ids) {
        Replay::Item(item) => {
            let mut item = item.into_owned();
            if item.get("type").and_then(Value::as_str) == Some("thinking")
                && let Some(fields) = item.as_object_mut()
            {
                // Token estimates are response metadata, not accepted thinking inputs.
                // Keep the signed text and signature unchanged, including in saved history.
                remove_preserving_order(fields, "estimated_tokens");
            }
            return item;
        }
        Replay::Identity(identity) => identity,
        Replay::Rebuild => Map::new(),
    };
    match block {
        AssistantContent::Text(part) => text(&part.text),
        AssistantContent::Reasoning(reasoning) => text(&reasoning.text),
        AssistantContent::ToolCall(call) => {
            let mut part = Map::from_iter([
                ("type".to_owned(), Value::from("tool_use")),
                ("id".to_owned(), Value::String(ids.spell(&call.id))),
                ("name".to_owned(), Value::from(call.function.name.as_str())),
                (
                    "input".to_owned(),
                    Value::Object(call.function.arguments.clone()),
                ),
            ]);
            part.extend(identity);
            Value::Object(part)
        }
        // Assistant turns take no images; `adapt` downgrades every one, so
        // only a turn sent without it reaches here.
        AssistantContent::Image(_) => text(completion::history::IMAGE_OMITTED),
        AssistantContent::Opaque(opaque) => opaque.item.clone(),
    }
}

/// The error for media [`Messages`]'s `encodes` refuses, which `adapt`
/// replaces before a prepared request reaches the encoder.
fn unsendable() -> EncodeError {
    EncodeError::request("Anthropic cannot receive this media in its form")
}

/// Resolve the source without constructing its JSON during history checks.
pub(super) fn image_source(image: &message::Image) -> Option<Attachment<'_>> {
    use ImageMediaType::{GIF, JPEG, PNG, WEBP};
    if let DocumentSourceKind::FileId(id) = &image.data {
        return Some(Attachment::Id(id));
    }
    let mime = image
        .media_type
        .as_ref()
        .filter(|kind| matches!(kind, JPEG | PNG | GIF | WEBP));
    image.data.link(mime).map(Attachment::Link)
}

/// A URL source names a PDF even without a declared media type.
pub(super) fn document_source(document: &message::DocumentContent) -> Option<Attachment<'_>> {
    document
        .attachment(document.media_type.is_none())
        .or_else(|| document.text().map(Attachment::Text))
}

fn source(attachment: Option<Attachment<'_>>) -> Result<Value, EncodeError> {
    Ok(match attachment.ok_or_else(unsendable)? {
        Attachment::Id(id) => object! { "type": "file", "file_id": id },
        Attachment::Link(MediaLink::Url(url)) => object! { "type": "url", "url": url },
        Attachment::Link(MediaLink::Inline(data, mime)) => {
            object! { "type": "base64", "media_type": mime, "data": data }
        }
        Attachment::Text(text) => {
            object! { "type": "text", "media_type": "text/plain", "data": text.into_owned() }
        }
    })
}

/// A `tool_choice` on the wire.
fn tool_choice(choice: impl Borrow<message::ToolChoice>) -> Result<Value, EncodeError> {
    Ok(match choice.borrow() {
        message::ToolChoice::Auto => json!({ "type": "auto" }),
        message::ToolChoice::None => json!({ "type": "none" }),
        message::ToolChoice::Required => json!({ "type": "any" }),
        message::ToolChoice::Specific { function_names } => match function_names.as_slice() {
            [name] => json!({ "type": "tool", "name": name.as_str() }),
            _ => {
                return Err(EncodeError::request(
                    "Only one tool may be specified to be used by Claude",
                ));
            }
        },
    })
}

/// The request's tools: Rig's, strict when `strict` (otherwise with their
/// root combinators nested) and asking for their input as it is written
/// when `eager`, then `extra`, the tools `additional_params` names,
/// verbatim.
fn tools(
    tools: &[Arc<completion::ToolDefinition>],
    extra: Vec<Value>,
    supports_strict: bool,
    default_strict: bool,
    eager: bool,
) -> Vec<Value> {
    let rig = tools.iter().map(|tool| {
        use completion::Strictness;
        let strict_wire = match (supports_strict, tool.strict) {
            (false, _) | (_, Some(Strictness::ProviderDefault)) => None,
            (_, Some(Strictness::Off)) => Some(false),
            (_, Some(Strictness::On)) => Some(true),
            (_, None) => default_strict.then_some(true),
        };
        let mut schema = tool.parameters.clone();
        if strict_wire == Some(true) {
            sanitize_strict_tool_schema(&mut schema);
        } else {
            nest_root_combinators(&mut schema);
        }
        Value::Object(set_fields([
            ("name", Some(Value::from(tool.name.as_str()))),
            ("description", Some(Value::from(tool.description.as_str()))),
            ("input_schema", Some(schema)),
            ("strict", strict_wire.map(Value::Bool)),
            ("eager_input_streaming", eager.then_some(Value::Bool(true))),
        ]))
    });
    rig.chain(extra).collect()
}

/// The keywords Anthropic refuses at the root of a tool's input schema.
const ROOT_COMBINATORS: [&str; 3] = ["allOf", "anyOf", "oneOf"];

/// The root keywords that read what the root's other keywords evaluate.
const ROOT_UNEVALUATED: [&str; 2] = ["unevaluatedProperties", "unevaluatedItems"];

/// The root keywords that stay at the root when every keyword that
/// validates moves: its type, what names it or holds its definitions, and
/// its annotations.
const ROOT_KEPT: [&str; 9] = [
    "type",
    "$schema",
    "$id",
    "$anchor",
    "$dynamicAnchor",
    "$defs",
    "definitions",
    "title",
    "description",
];

/// Nest root `allOf`, `anyOf`, `oneOf` and any root `not` under `not: {not: ...}`
/// for non-strict Claude tools, adding `type: "object"` if absent. Schemas without
/// a root combinator are unchanged. Messages wires apply this automatically;
/// callers using another wire format must apply it before encoding Claude tools.
///
/// With root `unevaluatedProperties` or `unevaluatedItems`, move all validation
/// keywords except `type` together so they still see the same evaluated inputs.
/// Local `#/...` references into moved keywords follow them; percent-encoded
/// pointers and references through the root's `$id` are left as written.
/// Do not use this for native OpenAI tools, which reject root `not`.
///
/// ```
/// use rig_core::providers::anthropic::completion::nest_root_combinators;
/// use serde_json::json;
///
/// let mut schema = json!({"oneOf": [{"required": ["a"]}, {"required": ["b"]}]});
/// nest_root_combinators(&mut schema);
/// assert_eq!(schema, json!({"type": "object", "not": {"not": {
///     "oneOf": [{"required": ["a"]}, {"required": ["b"]}]
/// }}}));
/// ```
pub fn nest_root_combinators(schema: &mut Value) {
    let Value::Object(root) = schema else {
        return;
    };
    if !ROOT_COMBINATORS.iter().any(|key| root.contains_key(*key)) {
        return;
    }
    let unevaluated = ROOT_UNEVALUATED.iter().any(|key| root.contains_key(*key));
    let mut nested = Map::new();
    let mut moved = BTreeSet::new();
    for (key, value) in std::mem::take(root) {
        let move_key = if unevaluated {
            !ROOT_KEPT.contains(&key.as_str())
        } else {
            ROOT_COMBINATORS.contains(&key.as_str()) || key == "not"
        };
        if move_key {
            let token = if key.contains(['~', '/']) {
                key.replace('~', "~0").replace('/', "~1")
            } else {
                key.clone()
            };
            moved.insert(token);
            nested.insert(key, value);
        } else {
            root.insert(key, value);
        }
    }
    repoint_moved_references(root, &moved);
    repoint_moved_references(&mut nested, &moved);
    root.entry("type").or_insert_with(|| json!("object"));
    root.insert("not".to_owned(), object! { "not": nested });
}

/// The keywords whose value is a subschema or an array of them.
const SUBSCHEMA_KEYWORDS: [&str; 16] = [
    "allOf",
    "anyOf",
    "oneOf",
    "not",
    "if",
    "then",
    "else",
    "items",
    "prefixItems",
    "additionalItems",
    "contains",
    "additionalProperties",
    "unevaluatedProperties",
    "unevaluatedItems",
    "propertyNames",
    "contentSchema",
];

/// The keywords whose value maps names to subschemas; draft-07
/// `dependencies` may map a name to a list of names instead.
const SUBSCHEMA_MAP_KEYWORDS: [&str; 6] = [
    "properties",
    "patternProperties",
    "dependentSchemas",
    "dependencies",
    "$defs",
    "definitions",
];

/// Point each `#/<key>/...` reference in `schema`, the root or a subschema
/// of it, whose `key` is in `moved` at `#/not/not/<key>/...`, where the key
/// moves. A subschema with its own `$id` is a resource of its own, which
/// its pointers resolve against, so it is left as written.
fn repoint_moved_references(schema: &mut Map<String, Value>, moved: &BTreeSet<String>) {
    for keyword in ["$ref", "$dynamicRef"] {
        if let Some(Value::String(reference)) = schema.get_mut(keyword)
            && let Some(pointer) = reference.strip_prefix("#/")
            && let Some(token) = pointer.split('/').next()
            && moved.contains(token)
        {
            *reference = format!("#/not/not/{pointer}");
        }
    }
    let visit = |value: &mut Value| {
        if let Value::Object(subschema) = value
            && !subschema.contains_key("$id")
        {
            repoint_moved_references(subschema, moved);
        }
    };
    for (key, value) in schema {
        if SUBSCHEMA_KEYWORDS.contains(&key.as_str()) {
            match value {
                Value::Array(items) => items.iter_mut().for_each(visit),
                value => visit(value),
            }
        } else if SUBSCHEMA_MAP_KEYWORDS.contains(&key.as_str())
            && let Value::Object(subschemas) = value
        {
            subschemas.values_mut().for_each(visit);
        }
    }
}

/// Split `history` into the top-level `system` blocks and the messages.
///
/// On a model that takes mid-conversation system messages, one in a position
/// Anthropic rejects (after an assistant turn, or before a user turn) moves to
/// the next valid slot: right after the next user turn that ends the array or
/// precedes an assistant turn. Hoisting it into `system` instead would change
/// the prompt prefix, which misses the cache from the first token and, on
/// models that bind thinking blocks to their conversation, turns every earlier
/// thinking block into a 400. It is hoisted only when no such slot exists.
pub(super) fn split_system(
    history: &[Arc<Message>],
    mid: bool,
) -> (Vec<Value>, usize, Vec<Cow<'_, Message>>) {
    let mut system = Vec::new();
    let mut remaining = Vec::new();
    let mut deferred = Vec::new();
    let mut runs = history
        .chunk_by(|_, next| matches!(&**next, Message::System { .. }))
        .peekable();
    let mut leading = 0;
    // Each turn and the system messages following it share one slot.
    while let Some(run @ [turn, following @ ..]) = runs.next() {
        let prompt = matches!(&**turn, Message::System { .. });
        let systems = if prompt {
            run
        } else {
            remaining.push(Cow::Borrowed(&**turn));
            following
        };
        let before_user =
            matches!(runs.peek(), Some([next, ..]) if matches!(&**next, Message::User { .. }));
        let allowed = mid
            && !before_user
            && match &**turn {
                Message::User { .. } => true,
                Message::Assistant(turn) if !following.is_empty() => matches!(
                    turn.content.iter().rev().find(|block| !matches!(block,
                        AssistantContent::Opaque(opaque) if opaque.kind() == Some("container")
                    )), Some(AssistantContent::Opaque(opaque))
                        if opaque.kind().is_some_and(|kind| kind.ends_with("_tool_result"))
                ),
                _ => false,
            };
        if allowed && matches!(&**turn, Message::User { .. }) && !deferred.is_empty() {
            remaining.push(Cow::Owned(Message::System {
                content: deferred.join("\n\n"),
            }));
            deferred.clear();
        }
        for message in systems.iter().map(Arc::as_ref) {
            let Message::System { content } = message else {
                continue;
            };
            if content.is_empty() {
                continue;
            }
            if prompt || !mid {
                system.push(text(content));
                leading += usize::from(prompt);
            } else if allowed {
                remaining.push(Cow::Borrowed(message));
            } else {
                deferred.push(content.as_str());
            }
        }
    }
    // Only messages with no later user slot remain. Hoist them separately.
    system.extend(deferred.into_iter().map(text));
    (system, leading, remaining)
}

/// The id of the container the last turn holding one ran in. Anthropic
/// requires it on a request that answers a programmatic tool call, and it
/// keeps a code-execution session's state. The decoder keeps it as an
/// opaque `container` block, which `adapt` leaves only on turns of the
/// same model.
fn container(history: &[Cow<'_, Message>]) -> Option<String> {
    history
        .iter()
        .rev()
        .filter_map(|message| match &**message {
            Message::Assistant(turn) => Some(turn),
            Message::User { .. } | Message::System { .. } => None,
        })
        .flat_map(|turn| turn.content.iter().rev())
        .find_map(|block| match block {
            AssistantContent::Opaque(opaque) if opaque.kind() == Some("container") => {
                opaque.item.at("/container/id")?.as_str().map(str::to_owned)
            }
            _ => None,
        })
}

/// A `cache_control` marker.
fn ephemeral(ttl: Option<&CacheTtl>) -> Value {
    match ttl {
        Some(ttl) => json!({ "type": "ephemeral", "ttl": ttl }),
        None => json!({ "type": "ephemeral" }),
    }
}

/// The most `cache_control` markers Anthropic takes in one request.
const MAX_CACHE_CONTROL_MARKERS: usize = 4;

/// A present marker with no TTL defaults to five minutes. Keep that omission
/// distinct from an explicit `5m` when copying the TTL to block markers.
fn marker_ttl(marker: &Value) -> Result<Option<CacheTtl>, EncodeError> {
    match Option::<CacheTtl>::deserialize(marker.get("ttl").unwrap_or(&Value::Null)) {
        Ok(ttl) if marker.str("type") == Some("ephemeral") => Ok(ttl),
        _ => Err(EncodeError::request(format!(
            "Invalid Anthropic `additional_params.cache_control` payload: {marker}"
        ))),
    }
}

/// Validate the sent markers after raw overrides and request rewrites.
fn validate_cache_control(body: &FinalBody) -> Result<(), EncodeError> {
    let array = |key| {
        body.get(key)
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
    };
    let markers = array("tools")
        .chain(array("system"))
        .chain(array("messages").flat_map(|message| message.arr("content")))
        .filter_map(|block| block.get("cache_control"))
        .chain(body.get("cache_control"))
        .filter(|marker| !marker.is_null());
    let mut short_seen = false;
    for (index, marker) in markers.enumerate() {
        let ttl = marker_ttl(marker)?;
        if index >= MAX_CACHE_CONTROL_MARKERS {
            return Err(EncodeError::request(
                "Too many Anthropic `cache_control` markers: the final request exceeds the budget of four",
            ));
        }
        if ttl != Some(CacheTtl::OneHour) {
            short_seen = true;
        } else if short_seen {
            return Err(EncodeError::request(
                "Anthropic cache_control markers with ttl `1h` must appear before markers with the default 5-minute TTL",
            ));
        }
    }
    Ok(())
}

/// What asks for cache markers besides the wire's own settings.
struct Markers {
    /// Whether the option mapping asked for block markers.
    placed: bool,
    /// The request's top-level marker, if any.
    top: Option<Option<CacheTtl>>,
    /// Where the request's cache points land.
    points: Vec<Spot>,
}

/// Where a cache point lands, in the order the request is sent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Spot {
    /// The final non-deferred tool.
    Tools,
    /// The last block of the first `n` system blocks (1-based).
    SystemBlock(usize),
    /// The last system block.
    System,
    /// The last markable block among the first blocks, as many as the
    /// second number, of the wire message at the first.
    Message(usize, usize),
}

impl Spot {
    /// The last markable block of the wire message at `at`.
    fn last(at: usize) -> Self {
        Self::Message(at, usize::MAX)
    }
}

/// The block a cache point at `spot` marks, if the request has one there.
fn spot_block<'a>(
    spot: Spot,
    system: &'a mut [Value],
    messages: &'a mut [Value],
    tools: &'a mut [Value],
) -> Option<&'a mut Map<String, Value>> {
    let block = match spot {
        Spot::Tools => tools
            .iter_mut()
            .rfind(|tool| tool.get("defer_loading") != Some(&Value::Bool(true))),
        Spot::SystemBlock(count) => count.checked_sub(1).and_then(|idx| system.get_mut(idx)),
        Spot::System => system.last_mut(),
        Spot::Message(at, blocks) => messages
            .get_mut(at)?
            .get_mut("content")?
            .as_array_mut()?
            .iter_mut()
            .take(blocks)
            .rev()
            .find(|block| takes_marker(block)),
    };
    block?.as_object_mut()
}

/// Place the request's cache markers within Anthropic's budget of four,
/// one fewer with a top-level marker. Manual prompt caching, or a cache the
/// mapping `placed`, marks the final non-deferred tool, the system prompt
/// and the last block of the last user or system message; a static-prefix
/// TTL alone marks only the first two. The request's cache points then
/// take the markers left, ahead of manual caching's last-message marker:
/// when too few are left, the points furthest into the request win, and a
/// block already marked takes no second one. Markers a tool already
/// carries are kept and count toward the budget. `validate_cache_control`
/// checks the order of the markers the final body sends.
fn apply_cache_control(
    wire: &Messages,
    Markers {
        placed,
        top,
        mut points,
    }: Markers,
    system: &mut [Value],
    messages: &mut [Value],
    tools: &mut [Value],
) -> Result<(), EncodeError> {
    let mut marked = 0;
    for tool in tools.iter_mut().filter_map(Value::as_object_mut) {
        match tool.get("cache_control") {
            Some(Value::Null) => {
                remove_preserving_order(tool, "cache_control");
            }
            Some(_) => marked += 1,
            None => {}
        }
    }
    let budget = MAX_CACHE_CONTROL_MARKERS - usize::from(top.is_some());
    let Some(mut remaining) = budget.checked_sub(marked) else {
        return Err(EncodeError::request(format!(
            "Too many Anthropic tool `cache_control` markers: {marked} exceeds the available \
             prompt caching budget of {budget}"
        )));
    };
    let top_ttl = top.as_ref().and_then(Option::as_ref);
    if wire.static_prefix_cache_ttl == Some(CacheTtl::FiveMinutes)
        && top_ttl == Some(&CacheTtl::OneHour)
    {
        return Err(EncodeError::request(
            "`with_static_prefix_cache_ttl(CacheTtl::FiveMinutes)` conflicts with the 1-hour \
             top-level cache TTL (`CacheRetention::Long` or a raw top-level `cache_control`): \
             Anthropic requires 1h markers to precede 5-minute ones, and the static prefix \
             precedes the conversation tail",
        ));
    }
    let manual = wire.prompt_caching || placed;
    if manual || wire.static_prefix_cache_ttl.is_some() {
        let ttl = wire.static_prefix_cache_ttl.as_ref().or(top_ttl);
        let last_tool = tools
            .iter_mut()
            .filter_map(Value::as_object_mut)
            .rfind(|tool| tool.get("defer_loading") != Some(&Value::Bool(true)));
        if let Some(tool) = last_tool
            && !tool.contains_key("cache_control")
        {
            if remaining == 0 {
                return Err(EncodeError::request(
                    "Anthropic manual prompt caching requires a cache_control marker on the \
                     final non-deferred tool, but explicit tool markers exhaust the available \
                     cache point budget",
                ));
            }
            tool.insert("cache_control".into(), ephemeral(ttl));
            remaining -= 1;
        }
        if remaining > 0
            && let Some(Value::Object(block)) = system.last_mut()
            && !block.contains_key("cache_control")
        {
            block.insert("cache_control".into(), ephemeral(ttl));
            remaining -= 1;
        }
    }
    // Furthest into the request first. Distinct spots are distinct blocks,
    // so a repeated spot finds its block already marked.
    points.sort_unstable();
    for spot in points.into_iter().rev() {
        if remaining == 0 {
            break;
        }
        if let Some(block) = spot_block(spot, system, messages, tools)
            && !block.contains_key("cache_control")
        {
            block.insert("cache_control".into(), ephemeral(top_ttl));
            remaining -= 1;
        }
    }
    if manual && top.is_none() && remaining > 0 {
        let block = messages
            .last_mut()
            .filter(|message| message.str("role") != Some("assistant"))
            .and_then(|message| message.get_mut("content")?.as_array_mut()?.last_mut())
            .and_then(Value::as_object_mut);
        if let Some(block) = block {
            block.insert("cache_control".into(), ephemeral(None));
        }
    }
    Ok(())
}

/// Whether a content block can carry a cache marker: any but a thinking
/// block.
fn takes_marker(block: &Value) -> bool {
    !matches!(block.str("type"), Some("thinking" | "redacted_thinking"))
}

/// Require all object properties, disallow additional properties, and remove
/// numeric constraints for Anthropic structured output.
fn sanitize_schema(schema: &mut Value) {
    crate::providers::internal::schema::sanitize_schema(
        schema,
        crate::providers::internal::schema::SanitizeOptions {
            strip_ref_siblings: false,
            inject_empty_properties: false,
            strip_numeric_constraints: true,
        },
    );
}

/// Adapt a strict tool schema using Anthropic's SDK transformation policy.
///
/// Strict tools support optional parameters, so declared `required` lists are
/// preserved. Unsupported validation keywords are moved into descriptions as
/// model guidance instead of reaching the constrained-decoding compiler. A
/// local root `$ref` is inlined and a root `allOf` flattened, since Anthropic
/// rejects both at the top of a tool input, which must be `type: object`.
pub(super) fn sanitize_strict_tool_schema(schema: &mut Value) {
    let mut original = std::mem::take(schema);
    inline_local_root_reference(&mut original);
    if let Value::Object(root) = &mut original {
        if let Some(all_of) = remove_preserving_order(root, "allOf") {
            let mut conflicts = Map::new();
            merge_all_of(root, all_of, &mut conflicts);
            if !conflicts.is_empty() {
                root.insert("rootAllOfConstraints".into(), Value::Object(conflicts));
            }
        }
        if !root.contains_key("type")
            && (root.contains_key("properties") || root.contains_key("$ref"))
        {
            root.insert("type".into(), json!("object"));
        }
    }
    *schema = strict_schema(original);
}

/// The keywords that hold a schema's definitions.
const DEFINITIONS: [&str; 2] = ["$defs", "definitions"];

/// The string formats Anthropic's strict schemas take.
const STRICT_FORMATS: [&str; 10] = [
    "date-time",
    "time",
    "date",
    "duration",
    "email",
    "hostname",
    "uri",
    "ipv4",
    "ipv6",
    "uuid",
];

/// Resolve a local root `$ref` into the root, keeping the definitions nested
/// references need and the root's sibling keywords, which JSON Schema
/// applies conjunctively.
fn inline_local_root_reference(schema: &mut Value) {
    let mut seen = BTreeSet::new();
    while let Some(reference) = schema.str("$ref") {
        let Some(Value::Object(mut referenced)) = reference
            .strip_prefix('#')
            .and_then(|pointer| schema.pointer(pointer))
            .cloned()
        else {
            return;
        };
        if !seen.insert(reference.to_owned()) {
            return;
        }
        let Value::Object(root) = schema else { return };
        remove_preserving_order(root, "$ref");
        inherit_definitions(&mut referenced, |keyword| {
            remove_preserving_order(root, keyword)
        });
        merge_siblings(&mut referenced, std::mem::take(root));
        *root = referenced;
    }
}

/// Absolute pointers resolve from the document root, so its definitions win.
fn inherit_definitions(
    schema: &mut Map<String, Value>,
    mut root: impl FnMut(&str) -> Option<Value>,
) {
    for keyword in DEFINITIONS {
        if let Some(definitions) = root(keyword) {
            let merged = match (definitions, remove_preserving_order(schema, keyword)) {
                (Value::Object(root), Some(Value::Object(mut local))) => {
                    local.extend(root);
                    Value::Object(local)
                }
                (root, _) => root,
            };
            schema.insert(keyword.into(), merged);
        }
    }
}

/// Merge keywords beside a root `$ref` into its resolved object. Unions and
/// conflicting constraints, which a root cannot hold, stay as guidance.
fn merge_siblings(referenced: &mut Map<String, Value>, siblings: Map<String, Value>) {
    let mut conflicts = Map::new();
    for (keyword, sibling) in siblings {
        match keyword.as_str() {
            "properties" => merge_properties(referenced, sibling),
            "required" => merge_required(referenced, sibling),
            "allOf" => merge_all_of(referenced, sibling, &mut conflicts),
            "anyOf" | "oneOf" => {
                conflicts.insert(keyword, sibling);
            }
            // Annotations of the root document: the root's wins.
            "description" | "title" | "$schema" | "$id" | "$comment" | "default" | "examples"
            | "deprecated" | "readOnly" | "writeOnly" => {
                referenced.insert(keyword, sibling);
            }
            _ => match referenced.get(&keyword) {
                None => {
                    referenced.insert(keyword, sibling);
                }
                Some(existing) if *existing == sibling => {}
                Some(_) => {
                    conflicts.insert(keyword, sibling);
                }
            },
        }
    }
    if !conflicts.is_empty() {
        referenced.insert("rootRefSiblingConstraints".into(), Value::Object(conflicts));
    }
}

/// Merge each object branch of a root `allOf` into `schema`; branches that
/// are not objects stay as guidance.
fn merge_all_of(
    schema: &mut Map<String, Value>,
    sibling: Value,
    conflicts: &mut Map<String, Value>,
) {
    let Value::Array(branches) = sibling else {
        conflicts.insert("allOf".into(), sibling);
        return;
    };
    let mut unsupported = Vec::new();
    for mut branch in branches {
        if let Value::Object(fields) = &mut branch
            && fields.contains_key("$ref")
        {
            inherit_definitions(fields, |keyword| schema.get(keyword).cloned());
            inline_local_root_reference(&mut branch);
        }
        match branch {
            Value::Object(fields) => merge_siblings(schema, fields),
            other => unsupported.push(other),
        }
    }
    if !unsupported.is_empty() {
        conflicts.insert("allOf".into(), Value::Array(unsupported));
    }
}

/// Merge sibling properties; a property both define must meet both.
fn merge_properties(schema: &mut Map<String, Value>, sibling: Value) {
    let Value::Object(siblings) = sibling else {
        schema.entry("properties").or_insert(sibling);
        return;
    };
    let Value::Object(properties) = schema.entry("properties").or_insert_with(|| json!({})) else {
        return;
    };
    for (name, sibling) in siblings {
        let merged = match remove_preserving_order(properties, &name) {
            None => sibling,
            Some(existing) if existing == sibling => existing,
            Some(existing) => object! { "allOf": vec![existing, sibling] },
        };
        properties.insert(name, merged);
    }
}

/// Merge sibling `required` names, each once.
fn merge_required(schema: &mut Map<String, Value>, sibling: Value) {
    let Value::Array(names) = sibling else {
        schema.entry("required").or_insert(sibling);
        return;
    };
    let Value::Array(required) = schema.entry("required").or_insert_with(|| json!([])) else {
        return;
    };
    for name in names {
        if !required.contains(&name) {
            required.push(name);
        }
    }
}

/// `schema` in the subset strict tool use compiles: objects closed, the
/// supported keywords kept, and every other one appended to the
/// description as `{keyword: value, ...}`.
fn strict_schema(schema: Value) -> Value {
    let Value::Object(mut source) = schema else {
        return schema;
    };
    let each = |mut schemas: Map<String, Value>| {
        for schema in schemas.values_mut() {
            *schema = strict_schema(schema.take());
        }
        Value::Object(schemas)
    };
    let mut strict = Map::new();
    for keyword in DEFINITIONS {
        match remove_preserving_order(&mut source, keyword) {
            Some(Value::Object(definitions)) => {
                strict.insert(keyword.into(), each(definitions));
            }
            Some(definitions) => {
                source.insert(keyword.into(), definitions);
            }
            None => {}
        }
    }
    if let Some(reference) = remove_preserving_order(&mut source, "$ref") {
        strict.insert("$ref".into(), reference);
        return Value::Object(strict);
    }
    let kind = remove_preserving_order(&mut source, "type");
    let is = |expected: &str| match &kind {
        Some(Value::String(kind)) => kind == expected,
        Some(Value::Array(kinds)) => kinds.iter().any(|kind| kind.as_str() == Some(expected)),
        _ => false,
    };
    // Consume every combinator, even when a higher-priority one wins.
    let alternatives = ["anyOf", "oneOf", "allOf"]
        .map(|key| (key, remove_preserving_order(&mut source, key)))
        .into_iter()
        .find_map(|(key, value)| match value {
            Some(Value::Array(variants)) => Some((key, variants)),
            _ => None,
        });
    let object = is("object") || source.contains_key("properties");
    let string = is("string");
    let array = is("array");
    let inferred = object && kind.is_none();
    if let Some((keyword, variants)) = alternatives {
        let keyword = if keyword == "oneOf" { "anyOf" } else { keyword };
        let variants = variants.into_iter().map(strict_schema).collect();
        strict.insert(keyword.into(), Value::Array(variants));
    } else if let Some(kind) = kind {
        strict.insert("type".into(), kind);
    }
    if let Some(Value::Array(values)) = remove_preserving_order(&mut source, "enum") {
        strict.insert("enum".into(), Value::Array(values));
    }
    if let Some(constant) = remove_preserving_order(&mut source, "const") {
        strict.insert("const".into(), constant);
    }
    for keyword in ["description", "title"] {
        if let Some(Value::String(value)) = remove_preserving_order(&mut source, keyword) {
            strict.insert(keyword.into(), Value::String(value));
        }
    }
    if inferred {
        strict.insert("type".into(), json!("object"));
    }
    if object {
        let properties = match remove_preserving_order(&mut source, "properties") {
            Some(Value::Object(properties)) => each(properties),
            _ => json!({}),
        };
        strict.insert("properties".into(), properties);
        remove_preserving_order(&mut source, "additionalProperties");
        strict.insert("additionalProperties".into(), Value::Bool(false));
        if let Some(Value::Array(required)) = remove_preserving_order(&mut source, "required") {
            strict.insert("required".into(), Value::Array(required));
        }
    }
    if string && let Some(format) = remove_preserving_order(&mut source, "format") {
        if format
            .as_str()
            .is_some_and(|format| STRICT_FORMATS.contains(&format))
        {
            strict.insert("format".into(), format);
        } else {
            source.insert("format".into(), format);
        }
    }
    if array {
        if let Some(items) = remove_preserving_order(&mut source, "items") {
            strict.insert("items".into(), strict_schema(items));
        }
        if let Some(min_items) = remove_preserving_order(&mut source, "minItems") {
            if matches!(min_items.as_u64(), Some(0 | 1)) {
                strict.insert("minItems".into(), min_items);
            } else {
                source.insert("minItems".into(), min_items);
            }
        }
    }
    if !source.is_empty() {
        let existing = strict.contains_key("description");
        let description = strict
            .entry("description")
            .or_insert_with(|| Value::String(String::new()));
        if let Value::String(description) = description {
            if existing {
                description.push_str("\n\n");
            }
            description.push('{');
            for (i, (keyword, value)) in source.into_iter().enumerate() {
                if i != 0 {
                    description.push_str(", ");
                }
                description.push_str(&keyword);
                description.push_str(": ");
                match value {
                    Value::String(text) => description.push_str(&text),
                    value => description.push_str(&value.to_string()),
                }
            }
            description.push('}');
        }
    }
    Value::Object(strict)
}

#[cfg(test)]
mod tests;
