//! The native Ollama chat wire: `POST /api/chat`, a whole reply or a stream
//! of NDJSON records, both read by [`ChatDecoder`].
//!
//! The request carries the daemon's own fields: `think` and `keep_alive` at
//! the top level, model parameters such as `num_ctx` in `options`, and the
//! output schema as `format`.
//!
//! ```
//! use rig_core::providers::ollama::OllamaConfig;
//!
//! let wire = OllamaConfig::new().client().native_completion("qwen3:4b").wire;
//! assert_eq!(wire.model, "qwen3:4b");
//! ```

use serde::Serialize;
use serde_json::{Map, Value, json};
use std::borrow::Cow;
use std::sync::Arc;

use crate::completion::options::{BaseInput, FinalBody, RawAt, request_params};
use crate::completion::{
    Accepts, CompletionRequest, Media, Place, ProviderCapabilities, Replay, ReplayTarget,
};
use crate::error::EncodeError;
use crate::message::{
    AssistantContent, AssistantMessage, DocumentData, DocumentSourceKind as Source, Message,
    ToolCall, ToolResult, ToolResultContent, UserContent,
};
use crate::operation::Completion;
use crate::providers::internal::json_stream::{
    JoinedCows, JoinedStrs, JsonArrayWriter, estimate_history_json_bytes,
};
use crate::providers::internal::wire_ids::WireIds;
use crate::wire::document::slot;
use crate::wire::{Capabilities, Descriptor, Encoded, Framing, Mode, Wire};

use super::streaming::ChatDecoder;
use super::{OllamaConfig, PROVIDER_NAME};

/// The chat endpoint, relative to the daemon's address.
const CHAT_PATH: &str = "/api/chat";

/// The `additional_params` keys `/api/chat` reads at the top level of its
/// request. Every other key is a model parameter and goes in `options`.
const TOP_LEVEL: &[&str] = &[
    "think",
    "format",
    "keep_alive",
    "logprobs",
    "top_logprobs",
    "truncate",
    "shift",
];

/// The native chat wire of an Ollama daemon.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Chat {
    /// The daemon's address and credential.
    pub provider: OllamaConfig,
    /// The model to address, e.g. [`QWEN3`](super::QWEN3).
    pub model: String,
    /// The model facts the wire describes its model by.
    #[serde(skip)]
    pub facts: crate::catalog::ModelFacts,
}

impl Chat {
    /// The wire for `model` on `provider`.
    pub fn new(provider: OllamaConfig, model: impl Into<String>) -> Self {
        Self {
            provider,
            model: model.into(),
            facts: crate::catalog::ModelFacts::default(),
        }
    }

    /// The same wire, describing its model by `facts`.
    pub fn with_facts(mut self, facts: crate::catalog::ModelFacts) -> Self {
        self.facts = facts;
        self
    }

    /// The `/api/chat` body `request` sends in `mode`: the wire's encoding,
    /// then the mapped options, then `additional_params`, split by where the
    /// daemon reads each key. `think` and the keys in [`TOP_LEVEL`] go at the
    /// top level, `tools` join the request's tools, an `options` object
    /// merges into `options`, and every other key is an `options` entry.
    /// `temperature` and `max_tokens` (as `num_predict`) go in `options`,
    /// where a caller's own entries win.
    fn body(&self, request: &CompletionRequest, mode: Mode) -> Result<FinalBody, EncodeError> {
        request_params(
            self,
            request,
            |input| self.base(request, mode, input),
            RawAt::Split {
                top: TOP_LEVEL,
                rest: "options",
            },
            &[],
        )
    }

    /// The wire's own encoding of `request`.
    fn base(
        &self,
        request: &CompletionRequest,
        mode: Mode,
        input: &mut BaseInput<'_>,
    ) -> Result<Map<String, Value>, EncodeError> {
        let model = request.model.clone().unwrap_or_else(|| self.model.clone());
        if input
            .param("keep_alive")
            .is_some_and(|value| !(value.is_string() || value.is_number()))
        {
            return Err(EncodeError::request(
                "Ollama `keep_alive` must be a duration string or a number of seconds",
            ));
        }
        if input
            .param("options")
            .is_some_and(|value| !value.is_object())
        {
            return Err(EncodeError::request(
                "Ollama `additional_params.options` must be an object",
            ));
        }
        let (messages_json, answered) = self.messages_json(&request.chat_history, &model)?;
        input.set_raw("messages", messages_json);

        let mut tools: Vec<Value> = request
            .tools
            .iter()
            .map(|tool| {
                json!({"type": "function", "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                }})
            })
            .collect();
        tools.extend(input.raw_tools()?);
        if request.tool_choice.is_some() {
            tracing::warn!("Ollama has no tool choice; `tool_choice` is ignored");
        }

        let mut options = Map::new();
        if let Some(temperature) = request.temperature {
            options.insert("temperature".to_owned(), Value::from(temperature));
        }
        if let Some(max_tokens) = request.max_tokens {
            options.insert("num_predict".to_owned(), Value::from(max_tokens));
        }

        // Defer the schema until a tool result exists: a constrained reply
        // cannot call a tool.
        let format = request
            .output_schema
            .clone()
            .filter(|_| tools.is_empty() || answered)
            .map(|schema| schema.to_value());

        Ok(crate::providers::internal::set_fields([
            ("model", Some(Value::String(model))),
            ("tools", (!tools.is_empty()).then_some(Value::Array(tools))),
            ("format", format),
            (
                "options",
                (!options.is_empty()).then_some(Value::Object(options)),
            ),
            ("stream", Some(Value::Bool(mode == Mode::Streaming))),
        ]))
    }

    /// Stream the history directly as `/api/chat` JSON messages, returning
    /// the encoded array bytes and whether any tool result was emitted.
    fn messages_json(
        &self,
        history: &[Arc<Message>],
        model: &str,
    ) -> Result<(Vec<u8>, bool), EncodeError> {
        #[derive(Serialize)]
        struct SystemMsg<'a> {
            content: &'a str,
            role: &'static str,
        }

        let ids = WireIds::for_target(history, self, model);
        let mut out = JsonArrayWriter::with_capacity(estimate_history_json_bytes(history));
        let mut answered = false;
        let mut user = UserParts::default();
        let mut texts: Vec<&str> = Vec::new();
        let mut thinking: Vec<&str> = Vec::new();
        let mut calls: Vec<OllamaCall<'_>> = Vec::new();
        for message in history {
            match &**message {
                Message::System { content } => {
                    out.push(&SystemMsg {
                        role: "system",
                        content,
                    })?;
                }
                Message::User { content } => {
                    user.clear();
                    for part in content {
                        match part {
                            UserContent::ToolResult(result) => {
                                user.push_to(&mut out)?;
                                answered = true;
                                write_tool_message(&mut out, result, &ids)?;
                            }
                            part => user.add(part)?,
                        }
                    }
                    user.push_to(&mut out)?;
                }
                Message::Assistant(turn) => {
                    self.write_assistant(
                        &mut out,
                        turn,
                        &ids,
                        &mut texts,
                        &mut thinking,
                        &mut calls,
                    )?;
                }
            }
        }
        if out.is_empty() {
            return Err(EncodeError::request(
                "Ollama chat request has no messages after conversion",
            ));
        }
        Ok((out.finish(), answered))
    }

    /// One assistant turn: its text joined as `content`, its reasoning as
    /// `thinking`, and its calls. Skipped when none of them is present.
    fn write_assistant<'a>(
        &self,
        out: &mut JsonArrayWriter,
        turn: &'a AssistantMessage,
        ids: &'a WireIds<'a>,
        texts: &mut Vec<&'a str>,
        thinking: &mut Vec<&'a str>,
        calls: &mut Vec<OllamaCall<'a>>,
    ) -> Result<(), EncodeError> {
        #[derive(Serialize)]
        struct AssistantMsg<'a> {
            content: JoinedStrs<'a>,
            role: &'static str,
            #[serde(skip_serializing_if = "Option::is_none")]
            thinking: Option<JoinedStrs<'a>>,
            #[serde(skip_serializing_if = "Option::is_none")]
            tool_calls: Option<&'a [OllamaCall<'a>]>,
        }

        texts.clear();
        thinking.clear();
        calls.clear();
        let mut has_text = false;
        for block in &turn.content {
            match block {
                AssistantContent::Text(block) => {
                    if !block.text.is_empty() {
                        has_text = true;
                        texts.push(&block.text);
                    }
                }
                AssistantContent::Reasoning(block) if !block.text.is_empty() => {
                    thinking.push(block.text.as_str());
                }
                AssistantContent::ToolCall(call) => {
                    calls.push(ollama_call(call, block.replay(self, ids), ids));
                }
                AssistantContent::Reasoning(_)
                | AssistantContent::Image(_)
                | AssistantContent::Opaque(_) => {}
            }
        }
        if !has_text && thinking.is_empty() && calls.is_empty() {
            return Ok(());
        }
        out.push(&AssistantMsg {
            role: "assistant",
            content: JoinedStrs {
                parts: texts,
                sep: "",
            },
            thinking: (!thinking.is_empty()).then_some(JoinedStrs {
                parts: thinking,
                sep: "\n",
            }),
            tool_calls: (!calls.is_empty()).then_some(calls.as_slice()),
        })
    }
}

/// The text and images of one user message as they gather.
#[derive(Default)]
struct UserParts<'a> {
    texts: Vec<&'a str>,
    images: Vec<&'a str>,
}

impl<'a> UserParts<'a> {
    fn clear(&mut self) {
        self.texts.clear();
        self.images.clear();
    }

    /// Add a part: text, or an image as base64 data. The adapter has
    /// replaced every other part ([`ReplayTarget::encodes`]).
    fn add(&mut self, part: &'a UserContent) -> Result<(), EncodeError> {
        match part {
            UserContent::Text(text) => self.texts.push(&text.text),
            UserContent::Image(image) => match &image.data {
                Source::Base64(data) => self.images.push(data.as_str()),
                _ => return Err(unsendable("an image that is not base64 data")),
            },
            UserContent::Document(document) => match &document.data {
                DocumentData::Text(text) => self.texts.push(text),
                DocumentData::File(_) => return Err(unsendable("a document")),
            },
            UserContent::Audio(_) => return Err(unsendable("audio")),
            UserContent::Video(_) => return Err(unsendable("video")),
            UserContent::ToolResult(_) => return Err(unsendable("a tool result as user content")),
        }
        Ok(())
    }

    /// Push the parts gathered so far as one user message, if there are any.
    fn push_to(&mut self, out: &mut JsonArrayWriter) -> Result<(), EncodeError> {
        #[derive(Serialize)]
        struct UserMsg<'a> {
            content: JoinedStrs<'a>,
            #[serde(skip_serializing_if = "Option::is_none")]
            images: Option<&'a [&'a str]>,
            role: &'static str,
        }

        if self.texts.is_empty() && self.images.is_empty() {
            return Ok(());
        }
        out.push(&UserMsg {
            role: "user",
            content: JoinedStrs {
                parts: &self.texts,
                sep: "\n",
            },
            images: (!self.images.is_empty()).then_some(self.images.as_slice()),
        })?;
        self.clear();
        Ok(())
    }
}

/// The error for content `/api/chat` cannot carry, which the adapter
/// replaces before a request is encoded.
fn unsendable(what: &str) -> EncodeError {
    EncodeError::request(format!("Ollama chat cannot carry {what}"))
}

/// A result as the `tool` message answering its call: its text joined into
/// one string, with the tool's name and the call's id.
fn write_tool_message(
    out: &mut JsonArrayWriter,
    result: &ToolResult,
    ids: &WireIds<'_>,
) -> Result<(), EncodeError> {
    #[derive(Serialize)]
    struct ToolMsg<'a, C: Serialize> {
        content: C,
        role: &'static str,
        tool_call_id: Cow<'a, str>,
        tool_name: &'a str,
    }

    let call_id = ids.spell_cow(&result.call);
    if let [ToolResultContent::Text(text)] = result.content.as_slice() {
        return out.push(&ToolMsg {
            role: "tool",
            content: text.text.as_str(),
            tool_name: result.name.as_str(),
            tool_call_id: call_id,
        });
    }
    let texts = result
        .content
        .iter()
        .map(|part| match part {
            ToolResultContent::Text(text) => Ok(Cow::Borrowed(text.text.as_str())),
            ToolResultContent::Json { value } => Ok(Cow::Owned(value.to_string())),
            ToolResultContent::Image(_) => Err(unsendable("an image in a tool result")),
        })
        .collect::<Result<Vec<_>, _>>()?;
    out.push(&ToolMsg {
        role: "tool",
        content: JoinedCows {
            parts: &texts,
            sep: "\n",
        },
        tool_name: result.name.as_str(),
        tool_call_id: call_id,
    })
}

#[derive(Serialize)]
#[serde(untagged)]
enum OllamaCall<'a> {
    Borrowed {
        function: OllamaFunction<'a>,
        id: Cow<'a, str>,
    },
    Owned(Value),
}

#[derive(Serialize)]
struct OllamaFunction<'a> {
    arguments: &'a Map<String, Value>,
    name: &'a str,
}

/// `call` as a `tool_calls` entry: its item as the daemon sent it when it is
/// current, with the canonical name and arguments and the call's spelled id.
fn ollama_call<'a>(call: &'a ToolCall, replay: Replay<'_>, ids: &'a WireIds<'a>) -> OllamaCall<'a> {
    if matches!(replay, Replay::Rebuild) {
        return OllamaCall::Borrowed {
            id: ids.spell_cow(&call.id),
            function: OllamaFunction {
                name: call.function.name.as_str(),
                arguments: &call.function.arguments,
            },
        };
    }
    let mut item = match replay {
        Replay::Item(item) => match item.into_owned() {
            Value::Object(item) => item,
            _ => Map::new(),
        },
        Replay::Identity(identity) => identity,
        Replay::Rebuild => Map::new(),
    };
    item.insert("id".to_owned(), Value::String(ids.spell(&call.id)));
    if let Some(Value::Object(function)) = slot(&mut item, "function", Value::Object) {
        function.insert("name".to_owned(), Value::from(call.function.name.as_str()));
        function.insert(
            "arguments".to_owned(),
            Value::Object(call.function.arguments.clone()),
        );
    }
    OllamaCall::Owned(Value::Object(item))
}

impl Wire for Chat {
    type Op = Completion;
    type Payload = Encoded;
    type Frame = crate::wire::WireFrame;
    type Event = super::streaming::ChatRecord;
    type Decoder = ChatDecoder;
    type Reassembler = super::streaming::document::ChatResponse;

    /// The output schema is deferred while tools are unanswered, so it
    /// composes with tools.
    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new(PROVIDER_NAME)
            .model(self.model.as_str())
            .facts(&self.facts)
            .capabilities(Capabilities::completion(
                ProviderCapabilities::default().with_native_output_tool_composition(true),
            ))
            .replay(self)
    }

    fn encode(&self, request: CompletionRequest, mode: Mode) -> Result<Encoded, EncodeError> {
        let body = self.body(&request, mode)?;
        let target = match mode {
            Mode::Unary => crate::providers::internal::LogTarget::Completions,
            Mode::Streaming => crate::providers::internal::LogTarget::Streaming,
        };
        crate::providers::internal::trace_json(target, "Ollama chat request", &body);
        let request = self
            .provider
            .request(http::Method::POST, CHAT_PATH)
            .body(body.into_body())?;
        let framing = match mode {
            Mode::Unary => Framing::Whole,
            Mode::Streaming => Framing::Ndjson,
        };
        Ok(Encoded::new(request, framing))
    }

    fn decoder(&self) -> Self::Decoder {
        ChatDecoder::default()
    }
}

impl ReplayTarget for Chat {
    /// An Ollama server is usually local, while the catalog's `ollama`
    /// prices are Ollama Cloud's, and the reply does not say which served it.
    fn catalog_priced(&self) -> bool {
        false
    }

    /// Section 6.5 of the typed-options design, for `/api/chat`.
    fn map_options(
        &self,
        _request: &CompletionRequest,
        fields: crate::completion::options::OptionFields<'_>,
    ) -> crate::completion::options::OptionMap {
        use crate::completion::options::{Mapping, OptionMap};
        use crate::completion::{CacheRetention, Effort, Reasoning};
        const NO_FIELD: &str = "Ollama's `/api/chat` has no such field";
        OptionMap {
            reasoning: Mapping::of(fields.reasoning, |reasoning| match reasoning {
                Reasoning::Off => Mapping::Send(json!({"think": false})),
                Reasoning::Effort(
                    effort @ (Effort::Low | Effort::Medium | Effort::High | Effort::Max),
                ) => Mapping::Send(json!({"think": effort.as_str()})),
                Reasoning::Effort(effort) => Mapping::unsupported(format!(
                    "Ollama has no `{}` thinking level",
                    effort.as_str()
                )),
                Reasoning::Budget { .. } => {
                    Mapping::unsupported("Ollama takes a thinking level, not a budget")
                }
            }),
            cache: Mapping::of(fields.cache, |cache| match cache {
                CacheRetention::None => Mapping::Omit("Ollama keeps no prompt cache to stop"),
                CacheRetention::Short | CacheRetention::Long => Mapping::unsupported(
                    "Ollama has no prompt cache retention; `keep_alive` keeps the model loaded",
                ),
            }),
            service_tier: Mapping::of(fields.service_tier, |_| Mapping::unsupported(NO_FIELD)),
            verbosity: Mapping::of(fields.verbosity, |_| Mapping::unsupported(NO_FIELD)),
            parallel_tool_calls: Mapping::of(fields.parallel_tool_calls, |_| {
                Mapping::unsupported(NO_FIELD)
            }),
            top_p: Mapping::of(fields.top_p, |top_p| {
                Mapping::Send(json!({"options": {"top_p": top_p}}))
            }),
            seed: Mapping::of(fields.seed, |seed| {
                Mapping::Send(json!({"options": {"seed": seed}}))
            }),
            stop: Mapping::of_stop(fields.stop, |stop| {
                Mapping::Send(json!({"options": {"stop": stop}}))
            }),
            cache_key: Mapping::unrouted(fields.cache_key),
        }
    }

    fn facts(&self) -> Option<&crate::catalog::ModelFacts> {
        Some(&self.facts)
    }

    fn api(&self) -> crate::message::Api {
        crate::message::Api::from_static("ollama.chat")
    }

    fn provider(&self) -> &str {
        PROVIDER_NAME
    }

    fn model(&self) -> &str {
        &self.model
    }

    /// Images in user messages, and none in assistant turns or tool results,
    /// which the adapter moves to a user message. Another model's reasoning
    /// goes in `thinking`, as the model's own does.
    fn accepts(&self, _model: &str) -> Accepts {
        Accepts {
            assistant_images: false,
            tool_result_images: false,
            foreign_reasoning: true,
            ..Accepts::ALL
        }
    }

    /// An image as base64 data in a user message. The daemon never fetches a
    /// URL, and reads no audio, video or document; a text document's text
    /// is sent by the adapter.
    fn encodes(&self, _model: &str, media: Media<'_>) -> bool {
        matches!(
            media,
            Media::Image(image, Place::User) if matches!(image.data, Source::Base64(_))
        )
    }

    fn call_id_slot(&self) -> Option<&'static str> {
        Some("/id")
    }

    /// A message needs content, thinking or calls.
    fn sends_alone(&self, block: &AssistantContent) -> bool {
        match block {
            AssistantContent::ToolCall(_) => true,
            AssistantContent::Text(text) => !text.text.is_empty(),
            AssistantContent::Reasoning(reasoning) => !reasoning.text.is_empty(),
            AssistantContent::Image(_) | AssistantContent::Opaque(_) => false,
        }
    }
}

#[cfg(test)]
mod tests;
