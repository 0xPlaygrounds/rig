//! Chat Completions: the request built as JSON, and one lenient decoder for
//! a whole reply and a stream of chunks.
//!
//! ```
//! use rig_core::providers::openai::OpenAI;
//! let wire = OpenAI::new("key").chat("gpt-5.2");
//! ```

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::borrow::Cow;
use std::sync::Arc;

use crate::catalog::ModelFacts;
use crate::completion::options::{BaseInput, RawAt, Rewrite, request_params};
use crate::completion::{CompletionRequest, FinishReason, ProviderCapabilities, Replay};
use crate::error::{EncodeError, ProviderError};
use crate::json_utils::Lenient;
use crate::json_utils::remove_preserving_order;
use crate::message::{
    AssistantContent, AssistantMessage, DocumentData, DocumentMediaType,
    DocumentSourceKind as Source, Message, MimeType, ToolCall, ToolResult, ToolResultContent,
    UserContent,
};
use crate::operation::{Block, CallFragment, Completion, Finish};
use crate::providers::internal::json_stream::{
    DataUrl, JoinedCows, JoinedStrs, JsonArrayWriter, MediaUrl, estimate_history_json_bytes,
};
use crate::providers::internal::object;
use crate::providers::internal::wire::classify_chat_completions_value;
use crate::providers::internal::wire_ids::WireIds;
use crate::wire::reply::Note;
use crate::wire::{
    Capabilities, Decoder, Descriptor, Encoded, Flow, Framing, Mode, Out, Wire, WireEvent,
    WireFrame,
};
use finish::{envelope_message, finish_reason, native_finish_reason, provider_error_envelope};

use super::dto::{merge_fields, merge_fields_excluding};
use super::{BodyRewrite, OpenAIConfig, OutputCap, Quirks};

/// The chat-completions wire: a provider configuration, a model, and the
/// per-turn options the endpoint takes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Chat {
    /// Which provider, and how to reach it.
    pub provider: OpenAIConfig,
    /// The model this wire addresses.
    pub model: String,
    /// Whether tool schemas are sanitized for OpenAI's strict mode:
    /// `additionalProperties: false` on every object, every property
    /// required, and `strict: true` on each function definition.
    pub strict_tools: bool,
    /// Whether tool-result messages serialize their content as arrays.
    pub tool_result_array_content: bool,
    /// The model facts the encoder reads and replies are priced by.
    #[serde(skip)]
    pub facts: ModelFacts,
}

/// The error for media in a form Chat Completions cannot carry, which the
/// adapter replaces before a request is encoded
/// ([`ReplayTarget::encodes`](crate::completion::ReplayTarget::encodes)).
fn unsendable(what: &str) -> EncodeError {
    EncodeError::request(format!("Chat Completions cannot carry {what} in this form"))
}

/// `data` as a URL a content part names: a URL, or typed base64 data as a
/// data URI.
fn media_url(data: &Source, mime: Option<&str>) -> Option<String> {
    match (data, mime) {
        (Source::Url(url), _) => Some(url.clone()),
        (Source::Base64(data), Some(mime)) => Some(format!("data:{mime};base64,{data}")),
        _ => None,
    }
}

/// The `image_url` part an image is sent as; a user image always names a
/// detail level, `auto` by default.
fn image_url(image: &crate::message::Image, user: bool) -> Result<Value, EncodeError> {
    let mime = image.media_type.as_ref().map(MimeType::to_mime_type);
    let url = media_url(&image.data, mime).ok_or_else(|| unsendable("an image"))?;
    let mut part = Map::from_iter([("url".to_owned(), Value::String(url))]);
    let detail = match &image.detail {
        Some(detail) => Some(detail.clone()),
        None => user.then(Default::default),
    };
    if let Some(detail) = detail {
        part.insert("detail".to_owned(), serde_json::to_value(detail)?);
    }
    Ok(object! {"type": "image_url", "image_url": part})
}

/// One user content part as Chat Completions carries it.
fn user_part(part: &UserContent) -> Result<Value, EncodeError> {
    let file = |file: Value| object! {"type": "file", "file": file};
    Ok(match part {
        UserContent::Text(text) => json!({"type": "text", "text": text.text}),
        UserContent::Image(image) => image_url(image, true)?,
        UserContent::Document(document) => {
            let pdf = document.media_type == Some(DocumentMediaType::PDF);
            match &document.data {
                DocumentData::Text(text) => json!({"type": "text", "text": text}),
                DocumentData::File(Source::FileId(id)) => file(json!({ "file_id": id })),
                DocumentData::File(Source::Base64(data)) if pdf => file(object! {
                    "file_data": format!("data:application/pdf;base64,{data}"),
                    "filename": "document.pdf",
                }),
                // OpenRouter and Mistral fetch a PDF a URL names.
                DocumentData::File(Source::Url(url)) if pdf => {
                    file(json!({"file_data": url, "filename": "document.pdf"}))
                }
                DocumentData::File(_) => return Err(unsendable("a document")),
            }
        }
        UserContent::Audio(audio) => match &audio.data {
            Source::Base64(data) => json!({"type": "input_audio", "input_audio": {
                "data": data,
                "format": audio.media_type.clone().unwrap_or(crate::message::AudioMediaType::MP3),
            }}),
            _ => return Err(unsendable("audio")),
        },
        UserContent::Video(video) => {
            let mime = video.media_type.as_ref().map(MimeType::to_mime_type);
            let url = media_url(&video.data, mime).ok_or_else(|| unsendable("a video"))?;
            object! {"type": "video_url", "video_url": object! {"url": url}}
        }
        UserContent::ToolResult(_) => return Err(unsendable("a tool result as a content part")),
    })
}

/// A result as the `tool` message that answers its call: its text joined
/// into one string, or its parts as an array when the wire asks for one or
/// it holds an image, which has no string form.
fn tool_message(result: &ToolResult, ids: &WireIds, array: bool) -> Result<Value, EncodeError> {
    fn text(part: &ToolResultContent) -> Option<Cow<'_, str>> {
        match part {
            ToolResultContent::Text(text) => Some(Cow::Borrowed(&text.text)),
            ToolResultContent::Json { value } => Some(Cow::Owned(value.to_string())),
            ToolResultContent::Image(_) => None,
        }
    }
    let image = |part: &ToolResultContent| matches!(part, ToolResultContent::Image(_));
    let content = if array || result.content.iter().any(image) {
        let parts = result.content.iter().map(|part| match part {
            ToolResultContent::Image(image) => image_url(image, false),
            _ => Ok(object! {"type": "text", "text": text(part).unwrap_or_default()}),
        });
        Value::Array(parts.collect::<Result<_, EncodeError>>()?)
    } else {
        let texts: Vec<Cow<'_, str>> = result.content.iter().filter_map(text).collect();
        Value::String(texts.join("\n"))
    };
    let id = ids.spell(&result.call);
    Ok(object! {"role": "tool", "tool_call_id": id, "content": content})
}

/// Push the user parts gathered so far as one message: a lone text part as
/// a plain string.
fn user_message(messages: &mut Vec<Value>, parts: &mut Vec<Value>) {
    let content = match parts.as_mut_slice() {
        [] => return,
        [part] if part.str("type") == Some("text") => {
            part.get_mut("text").map(Value::take).unwrap_or_default()
        }
        _ => Value::Array(std::mem::take(parts)),
    };
    parts.clear();
    messages.push(object! {"role": "user", "content": content});
}

#[derive(Serialize)]
struct ChatImageUrl<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    detail: Option<crate::message::ImageDetail>,
    url: MediaUrl<'a>,
}

enum ChatFile<'a> {
    Id {
        file_id: &'a str,
    },
    Data {
        file_data: DataUrl<'a>,
        filename: &'static str,
    },
    Url {
        file_data: &'a str,
        filename: &'static str,
    },
}

impl Serialize for ChatFile<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        match self {
            Self::Id { file_id } => {
                let mut map = serializer.serialize_map(Some(1))?;
                map.serialize_entry("file_id", file_id)?;
                map.end()
            }
            Self::Data {
                file_data,
                filename,
            } => {
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("file_data", file_data)?;
                map.serialize_entry("filename", filename)?;
                map.end()
            }
            Self::Url {
                file_data,
                filename,
            } => {
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("file_data", file_data)?;
                map.serialize_entry("filename", filename)?;
                map.end()
            }
        }
    }
}

#[derive(Serialize)]
struct ChatAudio<'a> {
    data: &'a str,
    format: crate::message::AudioMediaType,
}

#[derive(Serialize)]
struct ChatVideoUrl<'a> {
    url: MediaUrl<'a>,
}

#[derive(Serialize)]
#[serde(tag = "type")]
enum ChatUserPart<'a> {
    #[serde(rename = "text")]
    Text { text: Cow<'a, str> },
    #[serde(rename = "image_url")]
    ImageUrl { image_url: ChatImageUrl<'a> },
    #[serde(rename = "file")]
    File { file: ChatFile<'a> },
    #[serde(rename = "input_audio")]
    InputAudio { input_audio: ChatAudio<'a> },
    #[serde(rename = "video_url")]
    VideoUrl { video_url: ChatVideoUrl<'a> },
}

fn borrowed_media_url<'a>(data: &'a Source, mime: Option<&'a str>) -> Option<MediaUrl<'a>> {
    match (data, mime) {
        (Source::Url(url), _) => Some(MediaUrl::Url(url.as_str())),
        (Source::Base64(data), Some(mime)) => Some(MediaUrl::Data {
            mime,
            data: data.as_str(),
        }),
        _ => None,
    }
}

fn chat_image_part<'a>(
    image: &'a crate::message::Image,
    user: bool,
) -> Result<ChatUserPart<'a>, EncodeError> {
    let mime = image.media_type.as_ref().map(MimeType::to_mime_type);
    let url = borrowed_media_url(&image.data, mime).ok_or_else(|| unsendable("an image"))?;
    let detail = match &image.detail {
        Some(detail) => Some(detail.clone()),
        None => user.then(Default::default),
    };
    Ok(ChatUserPart::ImageUrl {
        image_url: ChatImageUrl { url, detail },
    })
}

fn chat_user_part(part: &UserContent) -> Result<ChatUserPart<'_>, EncodeError> {
    Ok(match part {
        UserContent::Text(text) => ChatUserPart::Text {
            text: Cow::Borrowed(text.text.as_str()),
        },
        UserContent::Image(image) => chat_image_part(image, true)?,
        UserContent::Document(document) => {
            let pdf = document.media_type == Some(DocumentMediaType::PDF);
            match &document.data {
                DocumentData::Text(text) => ChatUserPart::Text {
                    text: Cow::Borrowed(text.as_str()),
                },
                DocumentData::File(Source::FileId(id)) => ChatUserPart::File {
                    file: ChatFile::Id {
                        file_id: id.as_str(),
                    },
                },
                DocumentData::File(Source::Base64(data)) if pdf => ChatUserPart::File {
                    file: ChatFile::Data {
                        file_data: DataUrl {
                            mime: "application/pdf",
                            data: data.as_str(),
                        },
                        filename: "document.pdf",
                    },
                },
                DocumentData::File(Source::Url(url)) if pdf => ChatUserPart::File {
                    file: ChatFile::Url {
                        file_data: url.as_str(),
                        filename: "document.pdf",
                    },
                },
                DocumentData::File(_) => return Err(unsendable("a document")),
            }
        }
        UserContent::Audio(audio) => match &audio.data {
            Source::Base64(data) => ChatUserPart::InputAudio {
                input_audio: ChatAudio {
                    data: data.as_str(),
                    format: audio
                        .media_type
                        .clone()
                        .unwrap_or(crate::message::AudioMediaType::MP3),
                },
            },
            _ => return Err(unsendable("audio")),
        },
        UserContent::Video(video) => {
            let mime = video.media_type.as_ref().map(MimeType::to_mime_type);
            let url = borrowed_media_url(&video.data, mime).ok_or_else(|| unsendable("a video"))?;
            ChatUserPart::VideoUrl {
                video_url: ChatVideoUrl { url },
            }
        }
        UserContent::ToolResult(_) => return Err(unsendable("a tool result as a content part")),
    })
}

fn flush_chat_user(
    out: &mut JsonArrayWriter,
    parts: &mut Vec<ChatUserPart<'_>>,
) -> Result<(), EncodeError> {
    #[derive(Serialize)]
    struct UserMsg<C: Serialize> {
        content: C,
        role: &'static str,
    }

    match parts.as_slice() {
        [] => return Ok(()),
        [ChatUserPart::Text { text }] => {
            out.push(&UserMsg {
                role: "user",
                content: text.as_ref(),
            })?;
        }
        slice => {
            out.push(&UserMsg {
                role: "user",
                content: slice,
            })?;
        }
    }
    parts.clear();
    Ok(())
}

fn write_chat_tool_message(
    out: &mut JsonArrayWriter,
    result: &ToolResult,
    ids: &WireIds<'_>,
    array: bool,
) -> Result<(), EncodeError> {
    #[derive(Serialize)]
    struct ToolMsg<'a, C: Serialize> {
        content: C,
        role: &'static str,
        tool_call_id: Cow<'a, str>,
    }

    let id = ids.spell_cow(&result.call);
    let has_image = result
        .content
        .iter()
        .any(|part| matches!(part, ToolResultContent::Image(_)));
    if array || has_image {
        let mut parts = Vec::with_capacity(result.content.len());
        for part in &result.content {
            parts.push(match part {
                ToolResultContent::Image(image) => chat_image_part(image, false)?,
                ToolResultContent::Text(text) => ChatUserPart::Text {
                    text: Cow::Borrowed(text.text.as_str()),
                },
                ToolResultContent::Json { value } => ChatUserPart::Text {
                    text: Cow::Owned(value.to_string()),
                },
            });
        }
        return out.push(&ToolMsg {
            role: "tool",
            tool_call_id: id,
            content: parts.as_slice(),
        });
    }
    if let [ToolResultContent::Text(text)] = result.content.as_slice() {
        return out.push(&ToolMsg {
            role: "tool",
            tool_call_id: id,
            content: text.text.as_str(),
        });
    }
    let texts: Vec<Cow<'_, str>> = result
        .content
        .iter()
        .filter_map(|part| match part {
            ToolResultContent::Text(text) => Some(Cow::Borrowed(text.text.as_str())),
            ToolResultContent::Json { value } => Some(Cow::Owned(value.to_string())),
            ToolResultContent::Image(_) => None,
        })
        .collect();
    out.push(&ToolMsg {
        role: "tool",
        tool_call_id: id,
        content: JoinedCows {
            parts: &texts,
            sep: "\n",
        },
    })
}

impl Chat {
    /// The field every assistant message carries its reasoning under,
    /// empty when the turn has none: the dialect's own,
    /// `reasoning_content` for DeepSeek at any base URL, and the field a
    /// catalog entry names for the model on this dialect, on Moonshot's own
    /// API under its last path segment (Kimi K3 behind any gateway), or on
    /// OpenRouter under its full id (`moonshotai/kimi-k2.6` behind any
    /// gateway). Each lookup is asked for the field, not just the entry, so a
    /// gateway's own row without one does not hide the vendor's.
    fn reasoning_field<'a>(&'a self, model: &str) -> Option<&'a str> {
        use crate::providers::openai::wire::{MOONSHOT, OPENROUTER};
        let deepseek = self
            .provider
            .base_url
            .to_ascii_lowercase()
            .contains("deepseek.com");
        let name = model.rsplit('/').next().unwrap_or(model);
        let field = |vendor: &str, id: &str| {
            self.facts
                .for_model(vendor, id)
                .and_then(|spec| spec.compat.reasoning_field.as_deref())
        };
        let listed = field(self.provider.dialect.name, model)
            .or_else(|| field(MOONSHOT.name, name))
            .or_else(|| field(OPENROUTER.name, model));
        self.provider
            .dialect
            .quirks
            .reasoning_field
            .or(deepseek.then_some("reasoning_content"))
            .or(listed)
    }

    /// The wire for `model` on `provider`, with every option off.
    pub fn new(provider: OpenAIConfig, model: impl Into<String>) -> Self {
        Self {
            provider,
            model: model.into(),
            strict_tools: false,
            tool_result_array_content: false,
            facts: ModelFacts::default(),
        }
    }

    /// The same wire, encoding with `facts` and pricing its replies by
    /// them.
    pub fn with_facts(mut self, facts: ModelFacts) -> Self {
        self.facts = facts;
        self
    }

    /// Sanitize tool schemas for the dialect's strict mode
    /// ([`Quirks::strict_schema`]), so the provider can guarantee a tool
    /// call matches its schema exactly. A dialect that
    /// serves strict mode under a path prefix of its own
    /// ([`Quirks::strict_tools_prefix`]) is sent there.
    pub fn with_strict_tools(mut self) -> Self {
        self.strict_tools = true;
        self
    }

    /// Serialize tool-result content as arrays.
    pub fn with_tool_result_array_content(mut self) -> Self {
        self.tool_result_array_content = true;
        self
    }

    /// The wire's own encoding of `request`: messages, tools and the typed
    /// fields. The mapped options and `additional_params` merge over it.
    fn base(
        &self,
        request: &CompletionRequest,
        input: &mut BaseInput<'_>,
    ) -> Result<Map<String, Value>, EncodeError> {
        let quirks = &self.provider.dialect.quirks;
        let model = request.model.clone().unwrap_or_else(|| self.model.clone());
        let passthrough = input.raw_tools()?;
        // A call to a custom tool the request declares is a custom call (pi).
        let custom: Vec<String> = passthrough
            .iter()
            .filter(|tool| tool.str("type") == Some("custom"))
            .filter_map(|tool| tool.at("/custom/name").and_then(Value::as_str))
            .map(str::to_owned)
            .collect();
        let rewrites_messages = matches!(
            quirks.rewrite,
            BodyRewrite::Moonshot
                | BodyRewrite::Perplexity
                | BodyRewrite::Mira
                | BodyRewrite::Mistral
        );
        let (messages_value, answered) = if rewrites_messages {
            let messages = self.messages(&request.chat_history, &model, &custom)?;
            let answered = messages
                .iter()
                .any(|message| message.str("role") == Some("tool"));
            (Some(Value::Array(messages)), answered)
        } else {
            let (messages_json, answered) =
                self.messages_json(&request.chat_history, &model, &custom)?;
            input.set_raw("messages", messages_json);
            (None, answered)
        };

        let mut tools: Vec<Value> = Vec::new();
        let mut tool_choice = None;
        if quirks.supports_tools {
            for tool in &request.tools {
                let mut parameters = tool.parameters.clone();
                let mut function = json!({"name": tool.name, "description": tool.description});
                let mut strict = self.strict_tools;
                if strict {
                    let mut sanitized = parameters.clone();
                    match crate::providers::openai::sanitize_tool_schema(&mut sanitized, quirks) {
                        Ok(()) => parameters = sanitized,
                        Err(reason) => {
                            tracing::warn!(
                                tool = %tool.name,
                                "sending the tool without strict mode: its schema holds {reason}, \
                                 which this provider's strict mode cannot express"
                            );
                            strict = false;
                        }
                    }
                }
                if let Some(function) = function.as_object_mut() {
                    function.insert("parameters".to_owned(), parameters);
                    if strict {
                        function.insert("strict".to_owned(), Value::Bool(true));
                    }
                }
                tools.push(object! {"type": "function", "function": function});
            }
            // Passthrough tools, function or native (Groq's `browser_search`),
            // join the typed ones in one array.
            tools.extend(passthrough);
            tool_choice = request
                .tool_choice
                .clone()
                .map(tool_choice_value)
                .transpose()?
                .filter(|_| !tools.is_empty());
        } else {
            if !request.tools.is_empty() {
                tracing::warn!("Tool use is not supported by this provider; tools will be ignored");
            }
            if request.tool_choice.is_some() {
                tracing::warn!("Tool choice is not supported by this provider and will be ignored");
            }
            // The caller's own tools still reach a dialect that takes none,
            // as `additional_params` always did.
            tools.extend(passthrough);
        }

        if request.output_schema.is_some() && !quirks.supports_response_format {
            tracing::warn!(
                "Structured outputs are not supported by this provider; ignoring output_schema"
            );
        }
        // Defer schemas until a tool result exists unless the dialect supports both at once.
        let response_format = match request.output_schema.clone() {
            Some(schema)
                if quirks.supports_response_format
                    && (quirks.response_format_with_tools || tools.is_empty() || answered) =>
            {
                let (name, schema) = crate::providers::openai::structured_output_schema(schema);
                Some(json!({"type": "json_schema",
                    "json_schema": {"name": name, "strict": true, "schema": schema}}))
            }
            _ => None,
        };

        Ok(crate::providers::internal::set_fields([
            ("model", Some(Value::String(model))),
            ("messages", messages_value),
            ("tools", (!tools.is_empty()).then_some(Value::Array(tools))),
            ("tool_choice", tool_choice),
            ("temperature", request.temperature.map(Value::from)),
            ("max_tokens", request.max_tokens.map(Value::from)),
            ("response_format", response_format),
        ]))
    }

    /// Stream the history directly as Chat Completions JSON messages without
    /// building an intermediate `Vec<Value>`. Returns the array bytes and
    /// whether any tool message was emitted.
    fn messages_json(
        &self,
        history: &[Arc<Message>],
        model: &str,
        custom: &[String],
    ) -> Result<(Vec<u8>, bool), EncodeError> {
        #[derive(Serialize)]
        struct SystemText<'a> {
            text: &'a str,
            #[serde(rename = "type")]
            kind: &'static str,
        }
        #[derive(Serialize)]
        struct SystemMsg<'a> {
            content: [SystemText<'a>; 1],
            role: &'static str,
        }
        #[derive(Serialize)]
        struct UserTextMsg<'a> {
            content: &'a str,
            role: &'static str,
        }

        let ids = WireIds::for_target(history, self, model);
        let reasoning_field = self.reasoning_field(model);
        let mut out = JsonArrayWriter::with_capacity(estimate_history_json_bytes(history));
        let mut answered = false;
        let mut parts: Vec<ChatUserPart<'_>> = Vec::new();
        for message in history {
            match &**message {
                Message::System { content } => {
                    out.push(&SystemMsg {
                        role: "system",
                        content: [SystemText {
                            kind: "text",
                            text: content,
                        }],
                    })?;
                }
                Message::User { content } => {
                    if let [UserContent::Text(text)] = content.as_slice() {
                        out.push(&UserTextMsg {
                            role: "user",
                            content: text.text.as_str(),
                        })?;
                        continue;
                    }
                    parts.clear();
                    for part in content {
                        if let UserContent::ToolResult(result) = part {
                            flush_chat_user(&mut out, &mut parts)?;
                            answered = true;
                            write_chat_tool_message(
                                &mut out,
                                result,
                                &ids,
                                self.tool_result_array_content,
                            )?;
                        } else {
                            parts.push(chat_user_part(part)?);
                        }
                    }
                    flush_chat_user(&mut out, &mut parts)?;
                }
                Message::Assistant(turn) => {
                    self.write_assistant_json(&mut out, turn, &ids, custom, reasoning_field)?;
                }
            }
        }
        if out.is_empty() {
            return Err(EncodeError::request(
                "OpenAI Chat Completions request has no provider-compatible messages after \
                 conversion",
            ));
        }
        Ok((out.finish(), answered))
    }

    /// Stream one assistant turn directly to JSON when it uses no native
    /// provider items, falling back to [`Self::assistant`] otherwise.
    fn write_assistant_json(
        &self,
        out: &mut JsonArrayWriter,
        turn: &AssistantMessage,
        ids: &WireIds<'_>,
        custom: &[String],
        reasoning_field: Option<&str>,
    ) -> Result<(), EncodeError> {
        let simple = turn.content.iter().all(|block| match block {
            AssistantContent::Text(_)
            | AssistantContent::Reasoning(_)
            | AssistantContent::ToolCall(_) => matches!(block.replay(self, ids), Replay::Rebuild),
            AssistantContent::Opaque(opaque) => !opaque.replay,
            AssistantContent::Image(_) => true,
        });
        if !simple {
            if let Some(value) = self.assistant(turn, ids, custom, reasoning_field) {
                out.push(&value)?;
            }
            return Ok(());
        }

        #[derive(Serialize)]
        struct FunctionCall<'a> {
            arguments: String,
            name: &'a str,
        }
        #[derive(Serialize)]
        struct CustomCall<'a> {
            input: Cow<'a, str>,
            name: &'a str,
        }
        enum SimpleCall<'a> {
            Function {
                function: FunctionCall<'a>,
                id: Cow<'a, str>,
                kind: &'static str,
            },
            Custom {
                custom: CustomCall<'a>,
                id: Cow<'a, str>,
                kind: &'static str,
            },
        }
        impl Serialize for SimpleCall<'_> {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                use serde::ser::SerializeMap;
                let mut map = serializer.serialize_map(Some(3))?;
                match self {
                    Self::Function { function, id, kind } => {
                        map.serialize_entry("function", function)?;
                        map.serialize_entry("id", id)?;
                        map.serialize_entry("type", kind)?;
                    }
                    Self::Custom { custom, id, kind } => {
                        map.serialize_entry("custom", custom)?;
                        map.serialize_entry("id", id)?;
                        map.serialize_entry("type", kind)?;
                    }
                }
                map.end()
            }
        }
        struct SimpleAssistant<'a> {
            texts: &'a [&'a str],
            reasoning: Option<(&'a str, &'a [&'a str])>,
            calls: &'a [SimpleCall<'a>],
        }
        impl Serialize for SimpleAssistant<'_> {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                use serde::ser::SerializeMap;
                let mut map = serializer.serialize_map(None)?;
                map.serialize_entry("role", "assistant")?;
                if !self.texts.is_empty() {
                    map.serialize_entry(
                        "content",
                        &JoinedStrs {
                            parts: self.texts,
                            sep: "",
                        },
                    )?;
                }
                if let Some((field, parts)) = self.reasoning {
                    map.serialize_entry(field, &JoinedStrs { parts, sep: "\n" })?;
                }
                if !self.calls.is_empty() {
                    map.serialize_entry("tool_calls", self.calls)?;
                }
                map.end()
            }
        }

        let mut texts: Vec<&str> = Vec::new();
        let mut reasoning: Vec<&str> = Vec::new();
        let mut calls: Vec<SimpleCall<'_>> = Vec::new();
        for block in &turn.content {
            match block {
                AssistantContent::Text(block) if !block.text.is_empty() => {
                    texts.push(block.text.as_str());
                }
                AssistantContent::Reasoning(block) if reasoning_field.is_some() => {
                    reasoning.push(block.text.as_str());
                }
                AssistantContent::ToolCall(call) => {
                    let name = call.function.name.as_str();
                    let id = ids.spell_cow(&call.id);
                    if custom.iter().any(|tool| tool == name) {
                        let input = match call.function.arguments.get("input") {
                            Some(Value::String(input)) => Cow::Borrowed(input.as_str()),
                            Some(input) => Cow::Owned(input.to_string()),
                            None => Cow::Borrowed(""),
                        };
                        calls.push(SimpleCall::Custom {
                            kind: "custom",
                            id,
                            custom: CustomCall { name, input },
                        });
                    } else {
                        let arguments =
                            serde_json::to_string(&call.function.arguments).unwrap_or_default();
                        calls.push(SimpleCall::Function {
                            kind: "function",
                            id,
                            function: FunctionCall { name, arguments },
                        });
                    }
                }
                _ => {}
            }
        }
        if texts.is_empty() && calls.is_empty() {
            return Ok(());
        }
        out.push(&SimpleAssistant {
            texts: &texts,
            reasoning: reasoning_field.map(|field| (field, reasoning.as_slice())),
            calls: &calls,
        })
    }

    /// The history as Chat messages, each call and result spelled by one
    /// [`WireIds`].
    fn messages(
        &self,
        history: &[Arc<Message>],
        model: &str,
        custom: &[String],
    ) -> Result<Vec<Value>, EncodeError> {
        let ids = WireIds::for_target(history, self, model);
        let reasoning_field = self.reasoning_field(model);
        let mut messages = Vec::new();
        for message in history {
            match &**message {
                Message::System { content } => messages.push(json!({"role": "system",
                    "content": [{"type": "text", "text": content}]})),
                Message::User { content } => {
                    let mut parts = Vec::new();
                    for part in content {
                        if let UserContent::ToolResult(result) = part {
                            user_message(&mut messages, &mut parts);
                            let array = self.tool_result_array_content;
                            messages.push(tool_message(result, &ids, array)?);
                        } else {
                            parts.push(user_part(part)?);
                        }
                    }
                    user_message(&mut messages, &mut parts);
                }
                Message::Assistant(turn) => {
                    messages.extend(self.assistant(turn, &ids, custom, reasoning_field));
                }
            }
        }
        if messages.is_empty() {
            return Err(EncodeError::request(
                "OpenAI Chat Completions request has no provider-compatible messages after \
                 conversion",
            ));
        }
        Ok(messages)
    }

    /// One assistant turn rebuilt for the wire: text joined into a `content`
    /// string, or a part array when a block is a content part (Mistral's
    /// thinking); reasoning under the field it arrived in, or the dialect's;
    /// an item's other fields beside it; and each call with its canonical
    /// name and arguments. A message with neither content nor calls is
    /// `None`.
    fn assistant(
        &self,
        turn: &AssistantMessage,
        ids: &WireIds,
        custom: &[String],
        reasoning_field: Option<&str>,
    ) -> Option<Value> {
        let (mut text, mut parts, mut has_parts) = (String::new(), Vec::new(), false);
        let mut reasoning: Vec<(String, String)> = Vec::new();
        let (mut fields, mut calls) = (Map::new(), Vec::new());
        for block in &turn.content {
            let replay = block.replay(self, ids);
            match block {
                AssistantContent::Text(block) => {
                    text.push_str(&block.text);
                    parts.push(json!({"type": "text", "text": block.text}));
                    // A text item is message fields: an answer's audio.
                    if let Replay::Item(item) = replay
                        && let Value::Object(item) = item.into_owned()
                    {
                        fields.extend(item);
                    }
                }
                AssistantContent::Reasoning(block) => {
                    let field = match replay {
                        Replay::Item(item) if item.get("type").is_some() => {
                            has_parts = true;
                            parts.push(item.into_owned());
                            None
                        }
                        Replay::Item(item) => {
                            let mut field = None;
                            for (key, value) in item.as_object().into_iter().flatten() {
                                if value.is_string() {
                                    field.get_or_insert_with(|| key.clone());
                                } else {
                                    let detail = Map::from_iter([(key.clone(), value.clone())]);
                                    merge_fields(&mut fields, &detail);
                                }
                            }
                            field
                        }
                        Replay::Identity(identity)
                            if identity.get("type").and_then(Value::as_str) == Some("thinking") =>
                        {
                            has_parts = true;
                            parts.push(json!({"type": "thinking",
                                "thinking": [{"type": "text", "text": block.text}]}));
                            None
                        }
                        Replay::Identity(identity) => identity.keys().next().cloned(),
                        Replay::Rebuild => reasoning_field.map(str::to_owned),
                    };
                    if let Some(field) = field {
                        match reasoning.iter_mut().find(|(name, _)| *name == field) {
                            Some((_, joined)) => {
                                joined.push('\n');
                                joined.push_str(&block.text);
                            }
                            None => reasoning.push((field, block.text.clone())),
                        }
                    }
                }
                AssistantContent::ToolCall(call) => {
                    calls.push(call_item(call, replay, ids, custom));
                }
                // An opaque is a content part; one with no `type` is not
                // sent, so its keys never land on the message.
                AssistantContent::Opaque(opaque) if opaque.replay => {
                    if opaque.item.get("type").is_some() {
                        has_parts = true;
                        parts.push(opaque.item.clone());
                    }
                }
                AssistantContent::Opaque(_) | AssistantContent::Image(_) => {}
            }
        }
        let mut message = Map::from_iter([("role".to_owned(), Value::from("assistant"))]);
        if has_parts {
            message.insert("content".to_owned(), Value::Array(parts));
        } else if !text.is_empty() {
            message.insert("content".to_owned(), Value::String(text));
        }
        for (field, text) in reasoning {
            message.insert(field, Value::String(text));
        }
        message.extend(fields);
        if !calls.is_empty() {
            message.insert("tool_calls".to_owned(), Value::Array(calls));
        }
        let has_content = message.contains_key("audio")
            || message.contains_key("tool_calls")
            || match message.get("content") {
                Some(Value::String(text)) => !text.is_empty(),
                Some(Value::Array(parts)) => !parts.is_empty(),
                _ => false,
            };
        if let Some(field) = reasoning_field {
            message
                .entry(field)
                .or_insert_with(|| Value::String(String::new()));
        }
        has_content.then_some(Value::Object(message))
    }
}

/// The dialect's rewrite of the finished body ([`BodyRewrite`]): a refusal
/// where the provider would answer with an error or silently do something
/// else, Moonshot's steering for `required`, and each dialect's spellings and
/// content shapes. It runs after the merge and reads the merged body.
pub(crate) fn rewrite_body(
    kind: BodyRewrite,
    map: &mut Map<String, Value>,
) -> Result<(), EncodeError> {
    let forced = map
        .get("tool_choice")
        .and_then(|choice| choice.at("/function/name"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    match kind {
        BodyRewrite::LlamaCpp => {
            if let Some(name) = forced {
                return Err(EncodeError::request(format!(
                    "llama.cpp cannot force a specific tool: `llama-server` accepts only \
                     `auto`, `none` or `required` for tool_choice and silently treats \
                     anything else as `auto`, so requesting `{name}` would return whichever \
                     tool the model picked. Use `ToolChoice::Required` to force a call, or \
                     advertise only `{name}` in `tools`."
                )));
            }
        }
        BodyRewrite::Moonshot => {
            if forced.is_some() {
                return Err(EncodeError::request(
                    "Moonshot does not support forcing a specific tool",
                ));
            }
            if map.get("tool_choice").and_then(Value::as_str) == Some("required") {
                tracing::warn!(
                    "Moonshot does not support tool_choice=required; coercing to auto with an \
                     additional steering message"
                );
                map.insert("tool_choice".to_owned(), Value::from("auto"));
                if let Some(Value::Array(messages)) = map.get_mut("messages") {
                    messages.push(json!({"role": "user",
                        "content": "Please select a tool to handle the current issue."}));
                }
            }
        }
        // The gateway takes every message's content as one string.
        // Perplexity spends output budget on a text-part array (a short
        // `max_tokens` comes back empty at `length`, checked live), so
        // text-only arrays go as one string; the gateway takes every
        // content as one string.
        BodyRewrite::Perplexity | BodyRewrite::Mira => {
            let all = kind == BodyRewrite::Mira;
            for content in messages_mut(map).filter_map(|message| message.get_mut("content")) {
                if let Value::Array(parts) = content
                    && (all || parts.iter().all(|part| part.str("type") == Some("text")))
                {
                    let texts: Vec<&str> =
                        parts.iter().filter_map(|part| part.str("text")).collect();
                    *content = Value::String(texts.join("\n"));
                }
            }
        }
        BodyRewrite::DeepSeek => finalize_deepseek(map),
        BodyRewrite::Mistral => finalize_mistral(map),
        BodyRewrite::Ollama => finalize_ollama(map)?,
        BodyRewrite::None | BodyRewrite::OpenRouter | BodyRewrite::HuggingFaceRouter => {}
    }
    Ok(())
}

/// Select `route` on the Hugging Face router by suffixing the merged body's
/// `model` with `:slug`. A model already selecting another provider or
/// policy is an error rather than a model with two suffixes.
pub(crate) fn select_router_provider(
    route: &super::SubRoute,
    map: &mut Map<String, Value>,
) -> Result<(), EncodeError> {
    let Some(Value::String(model)) = map.get_mut("model") else {
        return Ok(());
    };
    if let Some((_, selected)) = model.rsplit_once(':')
        && selected != route.slug()
    {
        return Err(EncodeError::request(format!(
            "the model `{model}` already selects `{selected}` on the Hugging Face router, \
             which conflicts with the configured sub-provider `{route}`"
        )));
    }
    *model = route.model_identifier(model);
    Ok(())
}

/// `call` as the item the wire sends, from what replay hands the encoder:
/// the current item, an edited one's kind, or nothing. A call is `custom`
/// when its item or kept kind says so, or when it is rebuilt and the request
/// declares a custom tool by its name; its arguments' `input` is then
/// its input. Any other is a function call with its arguments as JSON text.
fn call_item(call: &ToolCall, replay: Replay<'_>, ids: &WireIds, custom: &[String]) -> Value {
    let mut item = match replay {
        Replay::Item(item) => match item.into_owned() {
            Value::Object(item) => item,
            _ => Map::new(),
        },
        Replay::Identity(identity) => identity,
        Replay::Rebuild => Map::new(),
    };
    let name = call.function.name.as_str();
    let custom = match item.get("type").and_then(Value::as_str) {
        Some(kind) => kind == "custom",
        None => {
            let declared = custom.iter().any(|tool| tool == name);
            let kind = if declared { "custom" } else { "function" };
            item.insert("type".to_owned(), Value::from(kind));
            declared
        }
    };
    let id = ids.spell(&call.id);
    item.insert("id".to_owned(), Value::String(id));
    let (slot, key, value) = if custom {
        let input = match call.function.arguments.get("input") {
            Some(Value::String(input)) => input.clone(),
            Some(input) => input.to_string(),
            None => String::new(),
        };
        ("custom", "input", input)
    } else {
        let arguments = serde_json::to_string(&call.function.arguments).unwrap_or_default();
        ("function", "arguments", arguments)
    };
    let slot = item
        .entry(slot)
        .or_insert_with(|| Value::Object(Map::new()));
    if !slot.is_object() {
        *slot = Value::Object(Map::new());
    }
    if let Value::Object(fields) = slot {
        fields.insert("name".to_owned(), Value::from(name));
        fields.insert(key.to_owned(), Value::String(value));
    }
    Value::Object(item)
}

/// The Chat `tool_choice` for a canonical one.
fn tool_choice_value(choice: crate::message::ToolChoice) -> Result<Value, EncodeError> {
    use crate::message::ToolChoice;
    Ok(match choice {
        ToolChoice::Auto => Value::from("auto"),
        ToolChoice::None => Value::from("none"),
        ToolChoice::Required => Value::from("required"),
        ToolChoice::Specific { function_names } => {
            let [name] = function_names.as_slice() else {
                return Err(EncodeError::request(
                    "Provider only supports forcing exactly one specific tool",
                ));
            };
            json!({"type": "function", "function": {"name": name}})
        }
    })
}

/// Ollama's OpenAI-compatible body: `num_ctx` and `options` are refused,
/// because this API ignores them and only the native route sends them.
fn finalize_ollama(map: &mut Map<String, Value>) -> Result<(), EncodeError> {
    if let Some(key) = ["num_ctx", "options"]
        .into_iter()
        .find(|key| map.contains_key(*key))
    {
        return Err(EncodeError::request(format!(
            "Ollama's OpenAI-compatible API ignores `{key}`; send it through the native \
             route (`Ollama::native_completion`)"
        )));
    }
    Ok(())
}

/// The body's messages, each as its object.
fn messages_mut(map: &mut Map<String, Value>) -> impl Iterator<Item = &mut Map<String, Value>> {
    let messages = map.get_mut("messages").and_then(Value::as_array_mut);
    messages
        .into_iter()
        .flatten()
        .filter_map(Value::as_object_mut)
}

/// DeepSeek rejects a forced tool choice while thinking, and every model
/// but `deepseek-chat` thinks unless `thinking` says `disabled` (checked
/// live), so the choice is relaxed to the default there.
fn finalize_deepseek(map: &mut Map<String, Value>) {
    let thinking = match map
        .get("thinking")
        .and_then(|thinking| thinking.str("type"))
    {
        Some(mode) => !mode.eq_ignore_ascii_case("disabled"),
        None => map.get("model").and_then(Value::as_str) != Some("deepseek-chat"),
    };
    let forced = map
        .get("tool_choice")
        .is_some_and(|choice| choice.is_object() || choice.as_str() == Some("required"));
    if thinking && forced {
        tracing::debug!(
            "dropping tool_choice: DeepSeek rejects a forced tool choice while thinking"
        );
        remove_preserving_order(map, "tool_choice");
    }
}

/// Mistral's wire-level differences: a forced tool choice relaxed beside a
/// structured format, and its content chunks.
fn finalize_mistral(map: &mut Map<String, Value>) {
    // Mistral rejects forced tool calls beside JSON response formats: the
    // choice is relaxed rather than the schema discarded.
    let forces_a_tool_call = map
        .get("tool_choice")
        .is_some_and(|choice| !matches!(choice.as_str(), Some("auto" | "none")));
    let has_tools = map
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|tools| !tools.is_empty());
    let structured = map
        .get("response_format")
        .and_then(|format| format.str("type"))
        .is_some_and(|kind| matches!(kind, "json_schema" | "json_object"));
    if forces_a_tool_call && has_tools && structured {
        tracing::debug!(
            "relaxing tool_choice to `auto`: Mistral rejects a forced tool choice \
             alongside a response format"
        );
        map.insert("tool_choice".to_owned(), Value::from("auto"));
    }
    for content in messages_mut(map).filter_map(|message| message.get_mut("content")) {
        for part in content.as_array_mut().into_iter().flatten() {
            *part = mistral_chunk(part);
        }
    }
}

/// One content part as the Mistral chunk that carries it, by its `type`:
/// text and refusal parts are `text` chunks, a file's data is a
/// `document_url` and its id a `file` chunk, audio is its base64 string,
/// and an image keeps only its `image_url`, for every chunk forbids unknown
/// keys. A part the conversion does not emit stays as it is.
fn mistral_chunk(part: &Value) -> Value {
    let field = |pointer: &str| part.at(pointer).and_then(Value::as_str);
    match part.str("type") {
        Some("image_url") => {
            json!({"type": "image_url", "image_url": part.get("image_url")})
        }
        Some("input_audio") => json!({"type": "input_audio",
            "input_audio": field("/input_audio/data")}),
        Some("file") => match field("/file/file_data") {
            Some(data) => json!({"type": "document_url", "document_url": data,
                "document_name": field("/file/filename")}),
            None => json!({"type": "file", "file_id": field("/file/file_id")}),
        },
        _ => part.clone(),
    }
}

impl Wire for Chat {
    type Op = crate::operation::Completion;
    type Payload = crate::wire::Encoded;
    type Frame = crate::wire::WireFrame;
    type Event = ChatEvent;
    type Decoder = ChatDecoder;
    type Reassembler = document::ChatCompletion;

    /// Format deferral permits tool composition; dialects without schema
    /// support require the agent's tool-mode enforcement instead.
    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new(self.provider.dialect.name)
            .model(self.model.as_str())
            .facts(&self.facts)
            .capabilities(Capabilities::completion(
                ProviderCapabilities::default().with_native_output_tool_composition(
                    self.provider.dialect.quirks.supports_response_format,
                ),
            ))
            .replay(self)
    }

    fn encode(&self, request: CompletionRequest, mode: Mode) -> Result<Encoded, EncodeError> {
        let quirks = &self.provider.dialect.quirks;
        let base = self.provider.base_url.trim_end_matches('/');
        let prefix = quirks
            .strict_tools_prefix
            .filter(|prefix| self.strict_tools && !base.ends_with(prefix))
            .unwrap_or_default();
        let path = format!("{prefix}{}", quirks.completion_path);
        // Azure's deployment URL remains pinned to the handle, not a request override.
        let uri = self
            .provider
            .uri(&path, self.provider.deployment(&self.model));
        let builder = self.provider.completion_headers(
            &request,
            http::Request::post(uri).header("Content-Type", "application/json"),
        );
        let mut rewrites = Vec::new();
        if quirks.output_cap == OutputCap::OpenAiReasoningFamilies {
            rewrites.push(Rewrite::OutputCapRename);
        }
        if mode == Mode::Streaming {
            // A caller's own stream options, `include_usage` among them, stand.
            if quirks.stream_include_usage {
                rewrites.push(Rewrite::StreamUsage);
            }
            rewrites.push(Rewrite::Stream(true));
        }
        rewrites.push(Rewrite::ChatDialect(quirks.rewrite));
        if quirks.rewrite == BodyRewrite::HuggingFaceRouter
            && let Some(route) = &self.provider.sub_route
        {
            rewrites.push(Rewrite::RouterProvider(route.clone()));
        }
        let raw_at = match quirks.rewrite {
            BodyRewrite::Mira => RawAt::Ignored(
                "Additional parameters are not supported by Mira and will be ignored",
            ),
            _ => RawAt::Top,
        };
        let body = request_params(
            self,
            &request,
            |input| self.base(&request, input),
            raw_at,
            &rewrites,
        )?;
        let body = crate::providers::openai::options::check_body(
            self,
            &self.facts,
            &request,
            body,
            crate::providers::openai::options::Endpoint::ChatCompletions,
        )?;
        crate::providers::internal::trace_json(
            crate::providers::internal::LogTarget::Completions,
            "OpenAI Chat Completions request",
            &body,
        );
        let request = builder.body(body.into_body())?;
        let framing = match mode {
            Mode::Streaming => Framing::Sse,
            Mode::Unary => Framing::Whole,
        };
        Ok(Encoded::new(request, framing)
            .with_request_id_header(self.provider.dialect.request_id_header))
    }

    fn decoder(&self) -> Self::Decoder {
        ChatDecoder::new(self.provider.dialect.quirks)
    }
}

impl crate::completion::ReplayTarget for Chat {
    /// Whether the catalog prices this dialect's replies
    /// ([`Quirks::catalog_priced`]).
    fn catalog_priced(&self) -> bool {
        self.provider.dialect.quirks.catalog_priced
    }

    /// The dialect's [`Quirks::option_policy`](super::Quirks::option_policy).
    fn map_options(
        &self,
        request: &CompletionRequest,
        fields: crate::completion::options::OptionFields<'_>,
    ) -> crate::completion::options::OptionMap {
        (self.provider.dialect.quirks.option_policy.0)(self, request, fields)
    }

    /// Groq refuses `include_reasoning` beside `reasoning_format`, so the
    /// format is sent and `include_reasoning` refused.
    fn refused_fields(
        &self,
        _request: &CompletionRequest,
        fields: &Map<String, Value>,
    ) -> Vec<(&'static str, String)> {
        let groq = self.provider.dialect.name == crate::providers::groq::PROVIDER_NAME;
        match groq
            && fields.contains_key("reasoning_format")
            && fields.contains_key("include_reasoning")
        {
            true => vec![(
                "include_reasoning",
                "Groq rejects `include_reasoning` together with `reasoning_format`".to_owned(),
            )],
            false => Vec::new(),
        }
    }

    fn facts(&self) -> Option<&ModelFacts> {
        Some(&self.facts)
    }

    fn api(&self) -> crate::message::Api {
        crate::message::Api::from_static("openai.chat")
    }

    fn provider(&self) -> &str {
        self.provider.dialect.name
    }

    fn model(&self) -> &str {
        &self.model
    }

    /// Chat reads no images in assistant messages, images in tool results
    /// only on a dialect that says so, and tools where the dialect takes
    /// them. Which models read user images follows each provider's
    /// documented model rules (`reads_images`). Another model's reasoning
    /// goes under the model's reasoning field, when it has one.
    fn accepts(&self, model: &str) -> crate::completion::Accepts {
        let quirks = &self.provider.dialect.quirks;
        let user_images = reads_images(&self.facts, &self.provider.dialect, model);
        crate::completion::Accepts {
            user_images,
            assistant_images: false,
            tool_result_images: user_images && quirks.supports_image_tool_results,
            tools: quirks.supports_tools,
            foreign_reasoning: self.reasoning_field(model).is_some(),
        }
    }

    /// What the Chat encoder carries, by dialect: an image as a URL or
    /// typed data; audio as data; video as a URL or typed data, except to
    /// OpenAI, Azure and Mistral; a PDF as data, or as a URL OpenRouter or
    /// Mistral fetches; a file id where the dialect takes one; and a text
    /// document as text. Mira takes text only; DeepSeek, Perplexity and
    /// Cohere take no media but images, and Ollama only images as data.
    fn encodes(&self, _model: &str, media: crate::completion::Media<'_>) -> bool {
        use crate::completion::Media;
        let dialect = &self.provider.dialect;
        let rewrite = dialect.quirks.rewrite;
        let parts = rewrite != BodyRewrite::Mira;
        // DeepSeek, Cohere and Ollama read images and text, and no other media.
        let files = parts
            && !matches!(rewrite, BodyRewrite::Perplexity | BodyRewrite::DeepSeek)
            && ![super::dialects::COHERE.name, super::dialects::OLLAMA.name]
                .contains(&dialect.name);
        let linked = |source: &Source, typed: bool| match source {
            Source::Url(_) => true,
            Source::Base64(_) => typed,
            Source::Raw(_) | Source::FileId(_) | Source::Unknown => false,
        };
        match media {
            Media::Image(image, place) => {
                parts
                    && place != crate::completion::Place::Assistant
                    && linked(&image.data, image.media_type.is_some())
                    // Ollama reads an image as data and never fetches a URL.
                    && !(dialect.name == super::dialects::OLLAMA.name
                        && matches!(image.data, Source::Url(_)))
            }
            Media::Audio(audio) => files && matches!(audio.data, Source::Base64(_)),
            Media::Video(video) => {
                files
                    && rewrite != BodyRewrite::Mistral
                    && ![super::dialects::OPENAI.name, super::dialects::AZURE.name]
                        .contains(&dialect.name)
                    && linked(&video.data, video.media_type.is_some())
            }
            Media::Document(document) => {
                let pdf = document.media_type == Some(DocumentMediaType::PDF);
                match &document.data {
                    DocumentData::Text(_) => true,
                    DocumentData::File(Source::FileId(_)) => {
                        files && dialect.quirks.accepts_file_ids
                    }
                    DocumentData::File(Source::Base64(_)) => files && pdf,
                    DocumentData::File(Source::Url(_)) => {
                        pdf && matches!(rewrite, BodyRewrite::OpenRouter | BodyRewrite::Mistral)
                    }
                    DocumentData::File(Source::Raw(_) | Source::Unknown) => false,
                }
            }
        }
    }

    /// A `call|item` id joins its sanitized halves with `_`, ending a result
    /// over 40 characters in a hash of the whole id; OpenAI's own ids are
    /// cut to 40; any other id is kept. Mistral takes any such id (checked
    /// live on eight models).
    fn normalize_tool_call_id(
        &self,
        id: &str,
        _model: &str,
        _: Option<&crate::message::Origin>,
    ) -> String {
        let sanitized =
            |part: &str| crate::providers::internal::wire_ids::legal_call_id(part, usize::MAX);
        if let Some((call, item)) = id.split_once('|') {
            let call = sanitized(call);
            let item = sanitized(item);
            let combined = if item.is_empty() {
                call.clone()
            } else {
                format!("{call}_{item}")
            };
            if combined.len() <= 40 {
                return combined;
            }
            let hash: String = crate::providers::internal::wire_ids::short_hash(id)
                .chars()
                .take(8)
                .collect();
            let prefix: String = call.chars().take((40 - hash.len() - 1).max(1)).collect();
            return format!("{prefix}_{hash}");
        }
        if self.provider.dialect.name == super::dialects::OPENAI.name {
            return id.chars().take(40).collect();
        }
        id.to_owned()
    }

    /// What an edited block keeps of its item: a custom call's kind and
    /// Mistral's thinking part (`type`), or the field reasoning arrived in.
    /// Signed data such as `reasoning_details` or `thinking_blocks` never
    /// survives an edit.
    fn identity(&self, item: &Value) -> Map<String, Value> {
        if let Some(kind @ ("custom" | "thinking")) = item.str("type") {
            return Map::from_iter([("type".to_owned(), Value::from(kind))]);
        }
        REASONING_TEXT_KEYS
            .iter()
            .find(|key| item.get(**key).is_some_and(Value::is_string))
            .map(|key| Map::from_iter([((*key).to_owned(), Value::String(String::new()))]))
            .unwrap_or_default()
    }

    fn call_id_slot(&self) -> Option<&'static str> {
        Some("/id")
    }

    /// A `thinking_blocks` entry's signature, or a redacted entry's data.
    fn blob_slots(&self) -> &'static [&'static str] {
        &["/thinking_blocks/*/signature", "/thinking_blocks/*/data"]
    }

    fn later_system(&self, _model: &str) -> crate::completion::LaterSystem {
        self.provider.dialect.quirks.later_system
    }

    /// In array mode a result's parts go as an array.
    fn result_parts(&self, _model: &str) -> bool {
        self.tool_result_array_content
    }

    /// A Chat message needs content or calls: text
    /// only when it is not empty or its item carries audio, reasoning only
    /// as a content part (Mistral's thinking), an opaque item only as a
    /// typed part, and never an image.
    fn sends_alone(&self, block: &AssistantContent) -> bool {
        let replay = || block.replay(self, &WireIds::default());
        match block {
            AssistantContent::ToolCall(_) => true,
            AssistantContent::Text(text) => {
                !text.text.is_empty()
                    || matches!(replay(), Replay::Item(item) if item.get("audio").is_some())
            }
            AssistantContent::Reasoning(_) => match replay() {
                Replay::Item(item) => item.get("type").is_some(),
                Replay::Identity(identity) => {
                    identity.get("type").and_then(Value::as_str) == Some("thinking")
                }
                Replay::Rebuild => false,
            },
            AssistantContent::Opaque(opaque) => opaque.item.get("type").is_some(),
            AssistantContent::Image(_) => false,
        }
    }
}

/// The catalog vendor whose entries say which models `vendor` serves read
/// images, and the naming rule for an id the catalog does not list:
/// `vendor` is a dialect's name or the vendor an OpenRouter model id starts
/// with. Groq reads images on its Llama 4 models; Mistral's Codestral and
/// Devstral are text models; OpenAI (on Azure too), xAI, Cohere, Z.AI,
/// Moonshot, MiniMax and MiMo apply the rules their other wires share;
/// DeepSeek's unlisted models do not read them, since its text models take
/// an image part and ignore it; any other vendor's unlisted model reads
/// them. `None` for Mira's gateway, which takes text, whatever the model.
fn image_rule(vendor: &str) -> Option<(&str, fn(&str) -> bool)> {
    use crate::providers::{minimax, moonshot, xiaomimimo, zai};
    Some(match vendor {
        "mira" => return None,
        "deepseek" => ("deepseek", |_| false),
        "groq" => ("groq", |model| model.contains("llama-4")),
        "mistral" | "mistralai" => ("mistral", |model| {
            !(model.starts_with("codestral") || model.starts_with("devstral"))
        }),
        "openai" | "azure.openai" => ("openai", crate::providers::openai::reads_images),
        "xai" | "x-ai" => ("xai", crate::providers::xai::reads_images),
        "cohere" => ("cohere", crate::providers::cohere::reads_images),
        "zai" | "z-ai" => ("zai", zai::reads_images),
        "moonshot" | "moonshotai" => ("moonshot", moonshot::reads_images),
        "minimax" => ("minimax", minimax::reads_images),
        "xiaomimimo" | "xiaomi" => ("xiaomimimo", xiaomimimo::reads_images),
        vendor => (vendor, |_| true),
    })
}

/// Whether `model` reads user images on `dialect`, as the model catalog
/// lists it, or by the naming rule of [`image_rule`] for a model it does not
/// list. OpenRouter names a model `vendor/model`: its own catalog entry
/// decides, or failing that the vendor's naming rule.
fn reads_images(facts: &ModelFacts, dialect: &super::Dialect, model: &str) -> bool {
    match model.split_once('/') {
        Some((vendor, upstream)) if dialect.quirks.rewrite == BodyRewrite::OpenRouter => facts
            .reads_images_or(dialect.name, model, |_| {
                image_rule(vendor).is_some_and(|(_, rule)| rule(upstream))
            }),
        _ => image_rule(dialect.name)
            .is_some_and(|(vendor, rule)| facts.reads_images_or(vendor, model, rule)),
    }
}

/// Classified Chat Completions frame, including whole replies and terminal signals.
pub enum ChatEvent {
    /// A `chat.completion.chunk`: one step of a streamed turn.
    Chunk(Value),
    /// A `chat.completion`: the whole turn in one frame.
    Whole(Value),
    /// The `[DONE]` sentinel: the provider ended the stream.
    Done,
    /// The wire's in-band error envelope, delivered with a 200 status.
    Failure(ProviderError),
    /// A bare JSON string where an envelope belongs: the whole answer, with
    /// no metadata and no terminal reason. Mira's gateway sends this.
    BareText(String),
}

/// The keys an assistant message carries reasoning under, in the order
/// their text is read: compatible servers that send several send the same
/// text under each, so the first that carries text is the one replayed.
const REASONING_TEXT_KEYS: [&str; 3] = ["reasoning_content", "reasoning", "reasoning_text"];

/// The keys an assistant message carries structured reasoning under, each
/// kept verbatim with the reasoning text: `reasoning_details`, and the
/// signed `thinking_blocks` a LiteLLM proxy returns for Claude.
const REASONING_DETAIL_KEYS: [&str; 2] = ["reasoning_details", "thinking_blocks"];

/// What one content part of a Chat message is. Every part becomes a block.
#[derive(Debug, PartialEq)]
pub(crate) enum Part {
    /// Answer text: a `text` part, or a `refusal` part's text.
    Text(String),
    /// Mistral and Magistral reasoning: a `thinking` part's text.
    Thinking(String),
    /// An image the model produced.
    Image,
    /// A part rig has no canonical meaning for, kept as it came.
    Unknown,
}

impl Part {
    /// The part `part` is, by its `type`. A part with no `type` and a
    /// string `text` is text.
    pub(crate) fn of(part: &Value) -> Self {
        let text = |key: &str| part.str(key).unwrap_or_default().to_owned();
        match part.str("type") {
            Some("text") => Self::Text(text("text")),
            None if part.str("text").is_some() => Self::Text(text("text")),
            Some("refusal") => Self::Text(text("refusal")),
            Some("thinking") => Self::Thinking(match part.get("thinking") {
                Some(Value::Array(chunks)) => chunks
                    .iter()
                    .filter_map(|chunk| chunk.str("text"))
                    .collect(),
                _ => text("thinking"),
            }),
            Some("image_url") => Self::Image,
            _ => Self::Unknown,
        }
    }
}

/// What one tool call of a Chat message is.
#[derive(Debug, PartialEq)]
pub(crate) enum CallKind {
    /// A function call: its arguments are JSON text.
    Function,
    /// A custom tool call: its input is free text, the call's `{"input"}`.
    Custom,
    /// A call kind rig cannot answer, kept but never sent back.
    Unknown,
}

impl CallKind {
    /// The kind of `call`, by its `type`; a call without one is a function
    /// call.
    pub(crate) fn of(call: &Value) -> Self {
        match call.str("type") {
            None | Some("function") => Self::Function,
            Some("custom") => Self::Custom,
            Some(_) => Self::Unknown,
        }
    }
}

/// The kind of run a decoder is writing: answer text, or Mistral's
/// thinking parts, kept apart.
#[derive(Clone, Copy, PartialEq)]
enum Writing {
    Text,
    Thinking,
}

/// A tool call the reply has open: its writer index, the id it states,
/// whether its kind is one rig cannot answer (an opaque item), and the
/// function arguments streamed so far with an incremental completeness tracker.
struct OpenCall {
    at: usize,
    id: Option<String>,
    opaque: bool,
    arguments: String,
    completeness: crate::json_utils::ObjectCompleteness,
}

/// The chat-completions decoder: one state machine for a whole reply and a
/// stream of chunks, reading every frame leniently as JSON. A whole reply
/// is the one chunk carrying its message. All of a message's reasoning is
/// one block, open until the message
/// ends; the turn holds it first however late it arrived, while its events
/// keep their arrival order. A run of text is a block, as is a run of
/// Mistral thinking parts, and each tool call, image and unknown content
/// part is a block of its own; a run closes when another block starts. An
/// answer's audio transcript is its text when it has no other, and its
/// first text block holds the audio's id.
#[derive(Default)]
pub struct ChatDecoder {
    quirks: Quirks,
    /// The run being written, its writer index, and a thinking run's text.
    writing: Option<(Writing, usize)>,
    thinking_text: String,
    /// The writer index of the message's reasoning block while it is open,
    /// and its item as it will hold it: the field its text arrived in, its
    /// text, and every structured reasoning entry in order, by key.
    reasoning: Option<usize>,
    reasoning_field: Option<&'static str>,
    reasoning_text: String,
    reasoning_details: Map<String, Value>,
    /// The id of the answer's audio.
    audio_id: Option<Value>,
    /// The calls still open, in the order they opened.
    calls: Vec<OpenCall>,
    usage: Option<Value>,
    /// The top-level [`reported::REPLY_FIELDS`] as last stated.
    reply_fields: Map<String, Value>,
    /// The writer index of the message's first text block, which the
    /// message-level citations cite.
    first_text: Option<usize>,
    /// The writer index of the latest text block, which a Mistral
    /// `reference` chunk after it cites.
    last_text: Option<usize>,
    /// Citations of the turn's first text block held until it opens:
    /// message annotations, and references that came before any text.
    turn_citations: Vec<crate::wire::WireCitation>,
    finish: Option<FinishReason>,
    response_id: Option<String>,
    response_model: Option<String>,
    /// Whether a finish reason or a whole reply ended the turn.
    ended: bool,
    /// Whether a stream chunk arrived.
    chunked: bool,
}

impl ChatDecoder {
    fn new(quirks: Quirks) -> Self {
        Self {
            quirks,
            ..Self::default()
        }
    }

    /// Absorb the metadata every frame carries, and take its primary choice.
    /// Usage is the frame's, or its choice's where Moonshot reports it.
    fn absorb<'f>(&mut self, frame: &'f Value) -> Option<&'f Value> {
        // Every chunk restates these; each is stored only when it changes.
        keep_text(&mut self.response_id, frame.str("id"));
        keep_text(&mut self.response_model, frame.str("model"));
        // `n > 1` streams interleave candidates told apart only by
        // `choices[].index`; candidate 0 is the turn, as in a whole reply.
        let choice = frame.arr("choices").iter().find(|choice| {
            let index = choice.get("index").and_then(Value::as_u64);
            index.is_none_or(|index| index == 0)
        });
        if let Some(usage) = frame
            .at("/usage")
            .or_else(|| choice.and_then(|choice| choice.at("/usage")))
            && self.usage.as_ref() != Some(usage)
        {
            self.usage = Some(usage.clone());
        }
        for key in reported::REPLY_FIELDS {
            if let Some(value) = frame.get(key).filter(|value| !value.is_null())
                && self.reply_fields.get(key) != Some(value)
            {
                self.reply_fields.insert(key.to_owned(), value.clone());
            }
        }
        let choice = choice?;
        // A gateway's upstream-native reason is consulted only when the
        // normalized field is absent or empty (OpenRouter's precedence).
        let reason = match choice
            .str("finish_reason")
            .filter(|reason| !reason.is_empty())
        {
            Some(reason) => Some(finish_reason(reason, &self.quirks)),
            None => choice
                .str("native_finish_reason")
                .filter(|reason| self.quirks.native_finish_reason && !reason.is_empty())
                .map(native_finish_reason),
        };
        if let Some(reason) = reason {
            self.finish = Some(reason);
            self.ended = true;
        }
        Some(choice)
    }

    /// One delta of the assistant message: its reasoning text and
    /// structured reasoning into the reasoning block, then the content,
    /// images and calls.
    fn delta(
        &mut self,
        delta: &Map<String, Value>,
        out: &mut Out<'_, Completion>,
    ) -> Result<(), ProviderError> {
        let reasoning = REASONING_TEXT_KEYS.iter().find_map(|key| {
            delta
                .get(*key)
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
                .map(|text| (*key, text))
        });
        if let Some((key, text)) = reasoning {
            self.reason(text, out)?;
            self.reasoning_field.get_or_insert(key);
        }
        for key in REASONING_DETAIL_KEYS {
            if let Some(Value::Array(details)) = delta.get(key)
                && !details.is_empty()
            {
                self.reason("", out)?;
                merge_details(&mut self.reasoning_details, key, details.clone());
            }
        }
        let audio = delta.get("audio");
        if let Some(id) = audio.and_then(|audio| audio.at("/id")) {
            self.audio_id = Some(id.clone());
        }
        match delta.get("content") {
            Some(Value::Array(parts)) => {
                for part in parts {
                    self.part(part, out)?;
                }
            }
            Some(part @ Value::Object(_)) => self.part(part, out)?,
            _ => {
                let text = ["content", "refusal"]
                    .iter()
                    .find_map(|key| {
                        delta
                            .get(*key)
                            .and_then(Value::as_str)
                            .filter(|text| !text.is_empty())
                    })
                    .or_else(|| audio.and_then(|audio| audio.str("transcript")))
                    .filter(|text| !text.is_empty());
                if let Some(text) = text {
                    self.write(Writing::Text, text, out)?;
                }
            }
        }
        for image in delta
            .get("images")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            self.image(image, out)?;
        }
        for call in delta
            .get("tool_calls")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            self.call(call, out)?;
        }
        self.turn_citations.extend(
            delta
                .get("annotations")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(reported::annotation),
        );
        self.cite_turn(out);
        Ok(())
    }

    /// Cite the turn's first text block with the citations held for it, as
    /// soon as it exists, so a reply cut off before its end keeps them.
    fn cite_turn(&mut self, out: &mut Out<'_, Completion>) {
        if let Some(text) = self.first_text {
            for citation in self.turn_citations.drain(..) {
                out.cite(text, citation);
            }
        }
    }

    /// Append `text` to the message's reasoning block, opening it first.
    fn reason(&mut self, text: &str, out: &mut Out<'_, Completion>) -> Result<(), ProviderError> {
        let at = match self.reasoning {
            Some(at) => at,
            None => {
                let at = out.fresh_index();
                out.open(at, Block::Reasoning { redacted: false }, Value::Null)?;
                out.lead(at)?;
                self.reasoning = Some(at);
                at
            }
        };
        self.reasoning_text.push_str(text);
        out.push(at, text)
    }

    /// Close the message's reasoning block, holding its item: the field its
    /// text arrived in and its details.
    fn close_reasoning(&mut self, out: &mut Out<'_, Completion>) -> Result<(), ProviderError> {
        let Some(at) = self.reasoning.take() else {
            return Ok(());
        };
        let text = std::mem::take(&mut self.reasoning_text);
        let mut item = Map::new();
        if let Some(field) = self.reasoning_field.take() {
            item.insert(field.to_owned(), text.into());
        }
        item.append(&mut self.reasoning_details);
        out.edit(at, |slot| *slot = Value::Object(item))?;
        out.finish(at)
    }

    /// Append `text` to a block of kind `writing`, first closing the block
    /// being written and opening a new one when that is of another kind.
    fn write(
        &mut self,
        writing: Writing,
        text: &str,
        out: &mut Out<'_, Completion>,
    ) -> Result<(), ProviderError> {
        let index = match self.writing {
            Some((current, index)) if current == writing => index,
            _ => {
                self.close_writing(out)?;
                let index = out.fresh_index();
                let block = match writing {
                    Writing::Thinking => Block::Reasoning { redacted: false },
                    Writing::Text => {
                        self.first_text.get_or_insert(index);
                        self.last_text = Some(index);
                        Block::Text
                    }
                };
                out.open(index, block, Value::Null)?;
                self.writing = Some((writing, index));
                index
            }
        };
        if writing == Writing::Thinking {
            self.thinking_text.push_str(text);
        }
        out.push(index, text)
    }

    /// Close the run being written, holding its item: the thinking part,
    /// or the audio's id.
    fn close_writing(&mut self, out: &mut Out<'_, Completion>) -> Result<(), ProviderError> {
        let (index, item) = match self.writing.take() {
            None => return Ok(()),
            Some((Writing::Text, index)) => (
                index,
                self.audio_id
                    .take()
                    .map(|id| json!({ "audio": { "id": id } })),
            ),
            Some((Writing::Thinking, index)) => {
                let text = std::mem::take(&mut self.thinking_text);
                (
                    index,
                    Some(json!({"type": "thinking", "thinking": [{"type": "text", "text": text}]})),
                )
            }
        };
        if let Some(item) = item {
            out.edit(index, |slot| *slot = item)?;
        }
        out.finish(index)
    }

    /// One content part, through [`Part::of`].
    #[deny(clippy::wildcard_enum_match_arm)]
    fn part(&mut self, part: &Value, out: &mut Out<'_, Completion>) -> Result<(), ProviderError> {
        match Part::of(part) {
            Part::Text(text) => self.write(Writing::Text, &text, out),
            Part::Thinking(text) => self.write(Writing::Thinking, &text, out),
            Part::Image => self.image(part, out),
            Part::Unknown => {
                self.close_writing(out)?;
                if let Some(citation) = reported::reference(part) {
                    match self.last_text {
                        Some(text) => out.cite(text, citation),
                        None => self.turn_citations.push(citation),
                    }
                }
                let index = out.fresh_index();
                out.whole(index, Block::Opaque { replay: true }, part.clone(), "")
            }
        }
    }

    /// One image the model produced, an `image_url` part, whole: a data URL
    /// becomes base64 data, any other URL stays a URL.
    fn image(&mut self, part: &Value, out: &mut Out<'_, Completion>) -> Result<(), ProviderError> {
        use crate::message::{Image, ImageMediaType};
        let url = part
            .at("/image_url/url")
            .or_else(|| part.get("image_url"))
            .and_then(Value::as_str)
            .unwrap_or_default();
        let inline = url
            .strip_prefix("data:")
            .and_then(|rest| rest.split_once(";base64,"));
        let mut image = Image::default();
        let data = match inline {
            Some((mime, data)) => {
                image.data = Source::Base64(String::new());
                image.media_type = ImageMediaType::from_mime_type(mime);
                data
            }
            None => {
                image.data = Source::Url(url.to_owned());
                ""
            }
        };
        self.close_writing(out)?;
        let index = out.fresh_index();
        out.whole(index, Block::Image(image), part.clone(), data)
    }

    /// One tool-call fragment. It goes to the call at its wire index, where
    /// the writer tells a new id under it from the call it held. Without an
    /// index (or with `null`) it goes to the open call that states its id;
    /// one that states no id continues the latest call while that call's
    /// arguments are not yet a whole object, and otherwise opens a new call
    /// when it brings a name or arguments. Its fields merge into the call's
    /// item.
    fn call(&mut self, call: &Value, out: &mut Out<'_, Completion>) -> Result<(), ProviderError> {
        self.close_writing(out)?;
        let id = call.as_object().and_then(document::stated_id);
        let index = call
            .get("index")
            .and_then(Value::as_u64)
            .and_then(|index| usize::try_from(index).ok());
        let arguments = call
            .at("/function/arguments")
            .map(crate::json_utils::value_to_json_cow);
        let name = call
            .at("/function/name")
            .or_else(|| call.at("/custom/name"))
            .and_then(Value::as_str);
        let starts = name.is_some_and(|name| !name.is_empty())
            || arguments.as_deref().is_some_and(|text| !text.is_empty());
        let at = match index {
            Some(index) => index,
            None => match id.as_deref() {
                Some(id) => self
                    .calls
                    .iter()
                    .find(|open| open.id.as_deref() == Some(id)),
                None => self.calls.last().filter(|open| {
                    open.opaque
                        || !open.completeness.is_candidate()
                        || !crate::json_utils::is_whole_object(&open.arguments)
                        || !starts
                }),
            }
            .map_or_else(|| out.fresh_index(), |open| open.at),
        };
        let opaque = match self.calls.iter_mut().find(|open| open.at == at) {
            Some(open) => {
                if let Some(new_id) = id.as_deref()
                    && open.id.as_deref() != Some(new_id)
                {
                    open.id = Some(new_id.to_owned());
                }
                if let Some(fragment) = arguments.as_deref() {
                    open.arguments.push_str(fragment);
                    open.completeness.push(fragment);
                }
                open.opaque
            }
            None => {
                let opaque = CallKind::of(call) == CallKind::Unknown;
                if opaque {
                    out.open(at, Block::Opaque { replay: false }, Value::Null)?;
                }
                let args = arguments.as_deref().unwrap_or_default();
                let mut completeness = crate::json_utils::ObjectCompleteness::default();
                completeness.push(args);
                self.calls.push(OpenCall {
                    at,
                    id: id.as_deref().map(str::to_owned),
                    opaque,
                    arguments: args.to_owned(),
                    completeness,
                });
                opaque
            }
        };
        if !opaque {
            out.fragment(
                Some(at),
                CallFragment {
                    id: id.as_deref(),
                    name,
                    arguments: arguments.as_deref(),
                },
            )?;
        }
        out.edit(at, |item| {
            if !item.is_object() {
                *item = Value::Object(Map::new());
            }
            if let (Value::Object(item), Some(fields)) = (item, call.as_object()) {
                // The index orders the stream; the call it assembles has none.
                merge_fields_excluding(item, fields, "index");
            }
        })
    }

    /// Close the open calls, with their items as natives: every one at the
    /// end (`all`), only those whose arguments are whole at a finish chunk,
    /// since a provider may still send fragments after it. A custom call's
    /// arguments are its `{"input"}`. A call the output budget cut before
    /// its arguments were a whole object, or before any came, closes with
    /// no native: the provider never stated it complete.
    fn close_calls(
        &mut self,
        out: &mut Out<'_, Completion>,
        all: bool,
    ) -> Result<(), ProviderError> {
        let cut = self.finish == Some(FinishReason::Length);
        let mut waiting = Vec::new();
        for call in std::mem::take(&mut self.calls) {
            if call.opaque {
                out.finish(call.at)?;
                continue;
            }
            let (mut input, mut complete) = (None, false);
            out.edit(call.at, |item| {
                if CallKind::of(item) == CallKind::Custom {
                    let custom = item.at("/custom/input").cloned();
                    input = Some(custom.unwrap_or_else(|| Value::from("")));
                }
                complete = match item.at("/function/arguments") {
                    // Blank text reads as `{}`, but under the limit it is a
                    // call cut before its arguments.
                    Some(Value::String(text)) if cut && text.trim().is_empty() => false,
                    Some(Value::String(text)) => matches!(
                        crate::json_utils::parse_tool_arguments(text),
                        Ok(Value::Object(_))
                    ),
                    Some(arguments) => arguments.is_object(),
                    None => input.is_some(),
                };
            })?;
            if !all && !complete {
                waiting.push(call);
                continue;
            }
            if let Some(input) = input {
                out.announce(call.at, json!({ "input": input }))?;
            }
            if cut && !complete {
                out.close(call.at)?;
            } else {
                out.finish(call.at)?;
            }
        }
        self.calls = waiting;
        Ok(())
    }

    /// One `chat.completion.chunk`.
    fn chunk(&mut self, frame: &Value, out: &mut Out<'_, Completion>) -> Result<(), ProviderError> {
        let choice = self.absorb(frame);
        if let Some(usage) = self.usage.as_ref() {
            out.usage(
                normalized_usage(usage, &self.quirks)
                    .cost(reported::cost(self.usage.as_ref(), &self.reply_fields)),
            );
        }
        let Some(choice) = choice else {
            return Ok(());
        };
        if let Some(delta) = choice.obj("delta") {
            self.delta(delta, out)?;
        }
        // Text and reasoning stay open until the stream ends, as pi closes
        // its blocks (`openai-completions.ts` around 680): a provider may
        // still send either after the finish chunk.
        if self.finish == Some(FinishReason::ToolCalls) {
            self.close_calls(out, false)?;
        }
        Ok(())
    }

    /// The `chat.completion` body: the one chunk whose delta is its whole
    /// message, each call at its position in the list, then the end.
    fn whole(
        &mut self,
        frame: &Value,
        mut out: Out<'_, Completion>,
    ) -> Result<Flow, ProviderError> {
        let Some(choice) = self.absorb(frame) else {
            return Err(ProviderError::Response(
                "Response contained no choices".to_owned(),
            ));
        };
        let Some(mut message) = choice.obj("message").cloned() else {
            return Err(ProviderError::Response(
                "Response did not contain a valid message or tool call".to_owned(),
            ));
        };
        self.ended = true;
        if let Some(Value::Array(calls)) = message.get_mut("tool_calls") {
            for (index, call) in calls.iter_mut().enumerate() {
                if let Some(call) = call.as_object_mut() {
                    call.insert("index".to_owned(), index.into());
                }
            }
        }
        self.delta(&message, &mut out)?;
        self.close_calls(&mut out, true)?;
        self.end(out)
    }

    /// Write the provider's end of the reply. Its `raw` is the wire's
    /// reassembler's.
    fn end(&mut self, mut out: Out<'_, Completion>) -> Result<Flow, ProviderError> {
        self.close_writing(&mut out)?;
        self.close_reasoning(&mut out)?;
        self.cite_turn(&mut out);
        if let Some(text) = self.first_text {
            for citation in reported::listed(&self.reply_fields) {
                out.cite(text, citation);
            }
        }
        let cost = reported::cost(self.usage.as_ref(), &self.reply_fields);
        let usage = self
            .usage
            .as_ref()
            .map(|usage| normalized_usage(usage, &self.quirks))
            .unwrap_or_default()
            .cost(cost);
        Ok(out.end(Finish {
            usage,
            reason: self.finish.take(),
            response_id: self.response_id.take(),
            model: self.response_model.take(),
            ..Finish::default()
        }))
    }

    /// The stream ended: flush the calls the provider delivered, then end
    /// the reply. A stream no finish reason ended was cut short.
    fn finish(&mut self, mut out: Out<'_, Completion>) -> Result<Flow, ProviderError> {
        if !self.ended {
            return Err(ProviderError::Truncated);
        }
        self.close_calls(&mut out, true)?;
        self.end(out)
    }

    /// The `[DONE]` sentinel. A dialect whose streams omit the finish reason
    /// ends a turn that streamed a chunk as a tool call when it holds one,
    /// else a stop.
    fn done(&mut self, out: Out<'_, Completion>) -> Result<Flow, ProviderError> {
        if !self.ended && self.chunked && self.quirks.done_without_finish_reason {
            self.finish = Some(if self.calls.is_empty() {
                FinishReason::Stop
            } else {
                FinishReason::ToolCalls
            });
            self.ended = true;
        }
        self.finish(out)
    }
}

/// `slot` holding `text` when it is given, allocating only when it changed.
fn keep_text(slot: &mut Option<String>, text: Option<&str>) {
    if let Some(text) = text
        && slot.as_deref() != Some(text)
    {
        *slot = Some(text.to_owned());
    }
}

/// Append streamed structured reasoning under `key` to the block's. A text
/// or summary fragment continues the last entry of its type and index, and
/// a `thinking` fragment the last `thinking` entry not yet signed, so a
/// signature closes its block; either appends its text and fills the
/// fields that entry lacks. Any other entry, encrypted or redacted, stays
/// whole.
fn merge_details(block: &mut Map<String, Value>, key: &str, details: Vec<Value>) {
    let Value::Array(merged) = block.entry(key).or_insert_with(|| Value::Array(Vec::new())) else {
        return;
    };
    for detail in details {
        let kind = detail.str("type");
        let continues = merged.last().is_some_and(|last| {
            last.str("type") == kind
                && match kind {
                    Some("reasoning.text" | "reasoning.summary") => {
                        last.get("index") == detail.get("index")
                    }
                    Some("thinking") => last.str("signature").is_none_or(str::is_empty),
                    _ => false,
                }
        });
        match (continues, merged.last_mut(), detail) {
            (true, Some(Value::Object(last)), Value::Object(fields)) => {
                for (field, value) in fields {
                    let missing = last
                        .get(&field)
                        .is_none_or(|existing| existing.is_null() || existing.as_str() == Some(""));
                    match (last.get_mut(&field), value) {
                        (Some(Value::String(text)), Value::String(more))
                            if matches!(field.as_str(), "text" | "summary" | "thinking") =>
                        {
                            text.push_str(&more);
                        }
                        (_, value) if missing => {
                            last.insert(field, value);
                        }
                        _ => {}
                    }
                }
            }
            (_, _, detail) => merged.push(detail),
        }
    }
}

#[deny(clippy::wildcard_enum_match_arm)]
impl Decoder<Completion> for ChatDecoder {
    type Event = ChatEvent;

    fn classify(&self, frame: WireFrame) -> WireEvent<ChatEvent> {
        let data = frame.as_str();
        // `[DONE]` is the wire's terminal sentinel, not JSON.
        if data.trim() == "[DONE]" {
            return WireEvent::Known(ChatEvent::Done);
        }
        // The in-band error envelope arrives with a 200 status and is this
        // wire's own terminal failure, whatever else the frame is.
        let envelope = |value: &Value| provider_error_envelope(value, &data);
        match classify_chat_completions_value(&data) {
            WireEvent::Known(frame) => WireEvent::Known(match envelope(&frame) {
                Some(error) => ChatEvent::Failure(error),
                None => Self::chunk_or_whole(frame),
            }),
            WireEvent::Unknown { event_type, value } => {
                if let Some(error) = envelope(value.value()) {
                    WireEvent::Known(ChatEvent::Failure(error))
                } else if let (true, Some(text)) = (
                    self.quirks.accepts_bare_string_reply,
                    value.value().as_str(),
                ) {
                    WireEvent::Known(ChatEvent::BareText(text.to_owned()))
                } else {
                    WireEvent::Unknown { event_type, value }
                }
            }
            // A frame with a duplicate `object` or `choices` is still JSON.
            WireEvent::Corrupt(error) => match serde_json::from_str::<Value>(&data)
                .ok()
                .and_then(|value| envelope(&value))
            {
                Some(error) => WireEvent::Known(ChatEvent::Failure(error)),
                None => WireEvent::Corrupt(error),
            },
        }
    }

    fn decode(
        &mut self,
        event: ChatEvent,
        mut out: Out<'_, Completion>,
    ) -> Result<Flow, ProviderError> {
        match event {
            ChatEvent::Chunk(frame) => {
                self.chunked = true;
                self.chunk(&frame, &mut out)?;
                Ok(Flow::More)
            }
            ChatEvent::Whole(frame) => self.whole(&frame, out),
            ChatEvent::Done => self.done(out),
            // A bare string is the whole answer, ended: pi's stop for a
            // reply that names no reason.
            ChatEvent::BareText(text) => {
                self.ended = true;
                self.finish = Some(FinishReason::Stop);
                self.write(Writing::Text, &text, &mut out)?;
                self.end(out)
            }
            ChatEvent::Failure(error) => {
                if let Some(message) = envelope_message(&error) {
                    out.note(Note::Failure(message));
                }
                Err(error)
            }
        }
    }

    /// A stream that stops after a finish reason without `[DONE]` still
    /// ended: some dialects (Perplexity) never send the sentinel.
    fn eof(&mut self, out: Out<'_, Completion>) -> Result<Flow, ProviderError> {
        self.finish(out)
    }
}

/// A Chat usage object, normalized for a dialect with `quirks` and read
/// leniently, so no usage shape fails a reply: a counter that is absent,
/// `null` or not a non-negative integer is unreported, and one inside a
/// details object the usage has is zero. Cached input falls back to
/// Mistral's `num_cached_tokens` and then DeepSeek's
/// `prompt_cache_hit_tokens`; audio input counts as input when the total
/// says it sits beside the prompt; output is the remainder of the total when
/// unreported; and the reasoning count is left out where the dialect's
/// cannot be trusted ([`Quirks::reliable_reasoning_count`]).
fn normalized_usage(usage: &Value, quirks: &Quirks) -> crate::completion::Usage {
    let count = |key: &str| usage.get(key).and_then(Value::as_u64);
    let detail = |object: &str, key: &str| {
        usage
            .obj(object)
            .map(|details| details.get(key).and_then(Value::as_u64).unwrap_or(0))
    };
    let (prompt, completion, total) = (
        count("prompt_tokens"),
        count("completion_tokens"),
        count("total_tokens"),
    );
    let audio = usage
        .obj("prompt_tokens_details")
        .and_then(|details| details.get("audio_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let input = prompt.map(|prompt| {
        let beside = prompt.saturating_add(audio);
        let accounted = beside.saturating_add(completion.unwrap_or(0));
        if audio != 0 && Some(accounted) == total {
            beside
        } else {
            prompt
        }
    });
    crate::completion::Usage {
        input_tokens: input,
        output_tokens: completion
            .or_else(|| total.map(|total| total.saturating_sub(input.unwrap_or(0)))),
        total_tokens: total,
        cached_input_tokens: detail("prompt_tokens_details", "cached_tokens")
            .or(count("num_cached_tokens"))
            .or(count("prompt_cache_hit_tokens")),
        cache_creation_input_tokens: usage
            .obj("prompt_tokens_details")
            .and_then(|details| details.get("cache_write_tokens"))
            .and_then(Value::as_u64),
        reasoning_tokens: detail("completion_tokens_details", "reasoning_tokens")
            .filter(|_| quirks.reliable_reasoning_count),
        ..Default::default()
    }
}

impl ChatDecoder {
    /// A classified frame as the chunk or whole reply it is. The `object`
    /// tag decides when the dialect sends one: stream chunks may carry whole
    /// messages. Several gateways omit it.
    fn chunk_or_whole(frame: Value) -> ChatEvent {
        let whole = match frame.str("object") {
            Some(object) => object == "chat.completion",
            None => frame
                .arr("choices")
                .iter()
                .any(|choice| choice.obj("message").is_some()),
        };
        if whole {
            ChatEvent::Whole(frame)
        } else {
            ChatEvent::Chunk(frame)
        }
    }
}

mod document;
pub(crate) mod finish;
pub(in crate::providers::openai) mod reported;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod hard_case_tests;

#[cfg(test)]
mod history_tests;

#[cfg(test)]
mod request_tests;
