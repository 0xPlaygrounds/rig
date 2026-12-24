//! The Converse request body, built as JSON from a prepared request. An
//! assistant block goes back through [`AssistantContent::replay`]: a current
//! provider item as it came, anything else from its canonical fields for
//! the target model's family. Every call id is spelled by one [`WireIds`].

use std::borrow::Cow;
use std::collections::HashMap;

use base64::Engine as _;
use base64::alphabet::STANDARD;
use base64::engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig};
use base64::prelude::BASE64_STANDARD;
use rig_core::completion::options::{BaseInput, FinalBody, RawAt, request_params};
use rig_core::completion::{CacheRetention, CompletionRequest, Media, Message, Place, Replay};
use rig_core::error::EncodeError;
use rig_core::message::{
    AssistantContent, DocumentData, DocumentMediaType, DocumentSourceKind, ImageMediaType,
    ToolChoice, ToolResultContent, UserContent, VideoMediaType,
};
use rig_core::providers::internal::wire_ids::WireIds;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::completion::{Converse, Family};

/// Standard base64, padded or not.
const BASE64: GeneralPurpose = GeneralPurpose::new(
    &STANDARD,
    GeneralPurposeConfig::new().with_decode_padding_mode(DecodePaddingMode::Indifferent),
);

/// What stands in for a user message left empty once blank text is skipped:
/// Converse rejects blank text and empty content.
const EMPTY_TEXT: &str = "<empty>";

/// The Converse body of `request` for `model` on `wire`: the wire's encoding
/// of the request, then the mapped options, then the provider options, then
/// `additional_params`, which merge under `additionalModelRequestFields`.
pub(crate) fn body(
    wire: &Converse,
    request: &CompletionRequest,
    model: &str,
) -> Result<FinalBody, EncodeError> {
    request_params(
        wire,
        request,
        |input| base(wire, request, model, input),
        RawAt::Under("/additionalModelRequestFields"),
        &[],
    )
}

/// A cache checkpoint with the TTL `cache` asks for.
fn checkpoint(cache: CacheRetention) -> Value {
    match cache {
        CacheRetention::Long => json!({ "cachePoint": { "type": "default", "ttl": "1h" } }),
        CacheRetention::For(duration) if duration == std::time::Duration::from_secs(3600) => {
            json!({ "cachePoint": { "type": "default", "ttl": "1h" } })
        }
        _ => json!({ "cachePoint": { "type": "default" } }),
    }
}

/// The wire's own encoding of `request`, with the cache checkpoints the
/// mapped `cache` places.
fn base(
    wire: &Converse,
    request: &CompletionRequest,
    model: &str,
    input: &mut BaseInput<'_>,
) -> Result<Map<String, Value>, EncodeError> {
    let family = wire.family(model);
    let cache = input.cache().filter(|cache| *cache != CacheRetention::None);
    // The system messages that lead the history are the system prompt. A
    // later one stays where the history puts it, as user text, so adding
    // one never changes the cached prefix before it.
    let mut history = request.chat_history.as_slice();
    let mut system = Vec::new();
    while let Some((message, rest)) = history.split_first()
        && let Message::System { content } = &**message
    {
        if !content.is_empty() {
            system.push(json!({ "text": content }));
        }
        history = rest;
    }
    if let Some(cache) = cache
        && !system.is_empty()
    {
        system.push(checkpoint(cache));
    }
    let ids = WireIds::for_target(history, wire, model);
    let mut messages = Vec::with_capacity(history.len());
    let mut seen = HashMap::<String, usize>::new();
    let mut reasoning = false;
    for (index, message) in history.iter().enumerate() {
        let mut content = Vec::new();
        let role = match &**message {
            // `adapt` sends a later system message as user text.
            Message::System { content: text } => {
                content.push(json!({ "text": text }));
                "user"
            }
            Message::User { content: parts } => {
                for part in parts {
                    user(part, family, &ids, &mut content)?;
                }
                if content.is_empty() {
                    content.push(json!({ "text": EMPTY_TEXT }));
                }
                "user"
            }
            Message::Assistant(turn) => {
                for block in &turn.content {
                    content.extend(assistant(block, wire, family, &ids)?);
                }
                "assistant"
            }
        };
        // Replayed items also count toward document uniqueness and cache eligibility.
        for block in &mut content {
            reasoning |= block.get("reasoningContent").is_some();
            if let Some(Value::String(name)) = block.pointer_mut("/document/name") {
                let count = seen.entry(name.clone()).or_default();
                *count += 1;
                if *count > 1 {
                    *name = format!("{name}-{count}");
                }
            }
        }
        if let Some(cache) = cache
            && index + 1 == history.len()
        {
            if reasoning && !wire.listed_claude(model) {
                input.refuse_cache(
                    "this model is not known to take a message cache checkpoint after a reasoning turn",
                )?;
            } else {
                content.push(checkpoint(cache));
            }
        }
        messages.push(object([
            ("role", role.into()),
            ("content", Value::Array(content)),
        ]));
    }
    let output = match &request.output_schema {
        Some(schema) => Some(
            json!({ "textFormat": { "type": "json_schema", "structure": { "jsonSchema": {
            "schema": serde_json::to_string(schema.as_value())?,
            "name": request.output_schema_name(),
        } } } }),
        ),
        None => None,
    };
    let max_tokens = request
        .max_tokens
        .map(i32::try_from)
        .transpose()
        .map_err(|_| EncodeError::request("Converse's maxTokens takes at most i32::MAX"))?;
    let temperature = request.temperature.map(|t| f64::from(t as f32));
    let inference = object([
        ("temperature", temperature.into()),
        ("maxTokens", max_tokens.into()),
    ]);
    Ok(fields([
        (
            "system",
            (!system.is_empty()).then_some(Value::Array(system)).into(),
        ),
        ("inferenceConfig", inference),
        ("toolConfig", tool_config(request)?.into()),
        ("outputConfig", output.into()),
        ("messages", Value::Array(messages)),
    ]))
}

/// Move owned blocks into the request. Converse reads absent fields, not nulls.
fn fields<const N: usize>(items: [(&str, Value); N]) -> Map<String, Value> {
    items
        .into_iter()
        .filter(|(_, value)| !value.is_null())
        .map(|(key, value)| (key.to_owned(), value))
        .collect()
}

pub(crate) fn object<const N: usize>(items: [(&str, Value); N]) -> Value {
    Value::Object(fields(items))
}

/// The `toolConfig` of `request`: none without tools or with
/// `ToolChoice::None`, when the adapter sends calls and results as text.
/// Errors on a `ToolChoice::Specific` that does not name exactly one tool,
/// since Converse forces at most one.
fn tool_config(request: &CompletionRequest) -> Result<Option<Value>, EncodeError> {
    let choice = match &request.tool_choice {
        Some(ToolChoice::None) => return Ok(None),
        Some(ToolChoice::Auto) => Some(json!({ "auto": {} })),
        Some(ToolChoice::Required) => Some(json!({ "any": {} })),
        Some(ToolChoice::Specific { function_names }) => {
            let [name] = function_names.as_slice() else {
                return Err(EncodeError::request(
                    "Bedrock only supports forcing exactly one specific tool",
                ));
            };
            Some(json!({ "tool": { "name": name.as_str() } }))
        }
        None => None,
    };
    let tools: Vec<Value> = request
        .tools
        .iter()
        .map(|tool| {
            json!({ "toolSpec": {
                "name": tool.name.as_str(),
                "description": tool.description,
                "inputSchema": { "json": tool.parameters },
            } })
        })
        .collect();
    Ok((!tools.is_empty()).then(|| {
        object([
            ("tools", Value::Array(tools)),
            ("toolChoice", choice.into()),
        ])
    }))
}

/// The Converse block for one assistant block, or `None` when there is
/// nothing to send ([`sends`] states which).
fn assistant(
    block: &AssistantContent,
    wire: &Converse,
    family: Family,
    ids: &WireIds,
) -> Result<Option<Value>, EncodeError> {
    if let AssistantContent::Opaque(opaque) = block {
        return Ok(opaque.replay.then(|| whole_numbers(opaque.item.clone())));
    }
    if let Replay::Item(item) = block.replay(wire, ids) {
        return Ok(Some(whole_numbers(item.into_owned())));
    }
    Ok(match block {
        AssistantContent::Text(text) => Some(json!({ "text": text.text })),
        AssistantContent::ToolCall(call) => Some(json!({ "toolUse": {
            "toolUseId": ids.spell(&call.id),
            "name": call.function.name.as_str(),
            "input": call.function.arguments,
        } })),
        // Redacted reasoning is nothing without its bytes.
        AssistantContent::Reasoning(reasoning)
            if reasoning.redacted || reasoning.text.trim().is_empty() =>
        {
            None
        }
        // Claude rejects unsigned reasoning: it goes back as text.
        AssistantContent::Reasoning(reasoning) if family == Family::Claude => {
            Some(json!({ "text": reasoning.text }))
        }
        AssistantContent::Reasoning(reasoning) => {
            Some(json!({ "reasoningContent": { "reasoningText": { "text": reasoning.text } } }))
        }
        AssistantContent::Image(image) => Some(media(Media::Image(image, Place::Assistant))?),
        AssistantContent::Opaque(_) => None,
        _ => {
            return Err(EncodeError::request(
                "Converse has no form for this assistant block",
            ));
        }
    })
}

/// Whether [`assistant`] sends `block` on `wire`, read from the encoder
/// itself so the two never disagree.
pub(crate) fn sends(block: &AssistantContent, wire: &Converse) -> bool {
    let family = wire.family(&wire.model);
    assistant(block, wire, family, &WireIds::default()).is_ok_and(|block| block.is_some())
}

/// `value` with each whole number written as an integer: a store may write
/// one as a float, and Converse's integer fields take integers.
fn whole_numbers(mut value: Value) -> Value {
    fn normalize(value: &mut Value) {
        match value {
            Value::Array(values) => values.iter_mut().for_each(normalize),
            Value::Object(fields) => fields.values_mut().for_each(normalize),
            Value::Number(number)
                if number.is_f64()
                    && let Some(float) = number.as_f64()
                    && float.fract() == 0.0
                    && float.abs() < 1e15 =>
            {
                *number = (float as i64).into()
            }
            _ => {}
        }
    }
    normalize(&mut value);
    value
}

/// The Converse blocks for one piece of user content. Converse rejects
/// blank text, so it has none.
fn user(
    content: &UserContent,
    family: Family,
    ids: &WireIds,
    out: &mut Vec<Value>,
) -> Result<(), EncodeError> {
    let text = |text: &str| (!text.trim().is_empty()).then(|| json!({ "text": text }));
    match content {
        UserContent::Text(part) => out.extend(text(&part.text)),
        UserContent::ToolResult(result) => {
            let mut parts = Vec::new();
            for part in &result.content {
                parts.extend(match part {
                    ToolResultContent::Text(part) => text(&part.text),
                    ToolResultContent::Image(part) => {
                        Some(media(Media::Image(part, Place::ToolResult))?)
                    }
                    // Converse takes an object as a result's JSON.
                    ToolResultContent::Json { value } if value.is_object() => {
                        Some(json!({ "json": value }))
                    }
                    ToolResultContent::Json { value } => {
                        Some(json!({ "json": { "result": value } }))
                    }
                });
            }
            // Converse reads a result with no status as a success, and
            // documents the field for Nova and Claude only.
            let failed = result.is_error && family != Family::Other;
            let block = object([
                ("toolUseId", ids.spell(&result.call).into()),
                ("content", Value::Array(parts)),
                ("status", failed.then_some("error").into()),
            ]);
            out.push(object([("toolResult", block)]));
        }
        UserContent::Image(part) => out.push(media(Media::Image(part, Place::User))?),
        UserContent::Document(part) => {
            // Converse requires accompanying prompt text for document blocks.
            out.push(json!({ "text": "Use provided document" }));
            out.push(media(Media::Document(part))?);
        }
        UserContent::Video(part) => out.push(media(Media::Video(part))?),
        UserContent::Audio(part) => out.push(media(Media::Audio(part))?),
    }
    Ok(())
}

/// Converse has the same image formats on requests and replies.
pub(crate) const IMAGE_FORMATS: [(&str, ImageMediaType); 4] = [
    ("jpeg", ImageMediaType::JPEG),
    ("png", ImageMediaType::PNG),
    ("gif", ImageMediaType::GIF),
    ("webp", ImageMediaType::WEBP),
];

/// Resolve the format and validate the source without building a JSON block
/// or computing a document digest during history adaptation.
pub(crate) fn source(
    media: Media<'_>,
) -> Result<(&'static str, &'static str, Source<'_>), EncodeError> {
    let unsupported = || EncodeError::request("Converse takes no media in this format");
    let (kind, format, data) = match media {
        Media::Image(image, _) => {
            let (format, _) = IMAGE_FORMATS
                .into_iter()
                .find(|(_, kind)| Some(kind) == image.media_type.as_ref())
                .ok_or_else(unsupported)?;
            ("image", format, &image.data)
        }
        Media::Video(video) => {
            let format = match video.media_type {
                Some(VideoMediaType::MP4) => "mp4",
                Some(VideoMediaType::MPEG) => "mpeg",
                Some(VideoMediaType::MOV) => "mov",
                Some(VideoMediaType::WEBM) => "webm",
                _ => return Err(unsupported()),
            };
            ("video", format, &video.data)
        }
        Media::Document(document) => {
            let DocumentData::File(data) = &document.data else {
                return Err(EncodeError::request("a text document goes as text"));
            };
            let format = match document.media_type.as_ref().ok_or_else(unsupported)? {
                DocumentMediaType::PDF => "pdf",
                DocumentMediaType::HTML => "html",
                DocumentMediaType::CSV => "csv",
                DocumentMediaType::MARKDOWN => "md",
                _ => "txt",
            };
            ("document", format, data)
        }
        Media::Audio(_) => return Err(EncodeError::request("Converse takes no audio")),
    };
    let source = match data {
        DocumentSourceKind::Base64(data) => Source::Inline(Cow::Owned(
            BASE64.decode(data).map_err(EncodeError::request)?,
        )),
        DocumentSourceKind::Raw(bytes) => Source::Inline(Cow::Borrowed(bytes)),
        DocumentSourceKind::Url(uri) if uri.starts_with("s3://") => Source::S3(uri),
        data => {
            return Err(EncodeError::request(format!(
                "Converse takes base64 data or an s3:// URL, not {data}"
            )));
        }
    };
    Ok((kind, format, source))
}

pub(crate) enum Source<'a> {
    Inline(Cow<'a, [u8]>),
    S3(&'a str),
}

fn media(part: Media<'_>) -> Result<Value, EncodeError> {
    let (kind, format, source) = source(part)?;
    let (source, bytes) = match &source {
        Source::Inline(data) => (
            object([("bytes", BASE64_STANDARD.encode(data).into())]),
            data.as_ref(),
        ),
        Source::S3(uri) => (json!({ "s3Location": { "uri": uri } }), uri.as_bytes()),
    };
    // The name must be stable across turns for prompt caching and replay.
    let name = matches!(part, Media::Document(_)).then(|| {
        let digest: String = Sha256::digest(bytes)
            .iter()
            .take(8)
            .map(|byte| format!("{byte:02x}"))
            .collect();
        format!("document-{digest}")
    });
    let block = object([
        ("format", format.into()),
        ("source", source),
        ("name", name.into()),
    ]);
    Ok(object([(kind, block)]))
}

#[cfg(test)]
mod tests;
