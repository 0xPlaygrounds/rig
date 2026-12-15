//! Dispatches completion requests to Chat Completions or Responses wires.
//! Explicit configuration routes override the model's catalog row where the
//! dialect routes by it, which overrides model-specific hooks, which
//! override the dialect default.
//!
//! ```
//! use rig_core::providers::openai::{OpenAI, OpenAIConfig, Route};
//! let provider: OpenAI = OpenAIConfig::new("key").with_route(Route::Chat).client();
//! let model = provider.completion("gpt-5.2");
//! ```

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::catalog::ModelFacts;
use crate::completion::options::FinalBody;
use crate::completion::{CompletionRequest, ProviderCapabilities, ReplayTarget, Strictness};
use crate::error::{EncodeError, ProviderError};
use crate::message::{
    Attachment, DocumentContent, DocumentSourceKind as Source, Image, ImageDetail, MediaLink,
    ToolChoice, ToolResultContent,
};
use crate::operation::Completion;
use crate::providers::internal::object;
use crate::providers::openai::responses_api::streaming::{ResponsesDecoder, ResponsesEvent};
use crate::providers::openai::responses_api::wire::Responses;
use crate::providers::openai::responses_api::{
    ResponsesToolDefinition, SystemInstructionsPlacement,
};
use crate::wire::document::Reassemble;
use crate::wire::{
    Capabilities, Decoder, Descriptor, Encoded, Flow, Framing, Mode, Out, Wire, WireEvent,
    WireFrame,
};

use super::chat::{Chat, ChatDecoder, ChatEvent};
use super::{BodyRewrite, Dialect, OpenAIConfig, ResponsesContract, dialects};

/// Dispatch a shared expression to the selected route.
macro_rules! on_route {
    ($chosen:expr, $wire:ident => $ask:expr) => {
        match $chosen {
            Self::Chat($wire) => $ask,
            Self::Responses($wire) => $ask,
        }
    };
}

/// Which completion endpoint a configuration serves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Route {
    /// `POST /chat/completions`: the one endpoint every dialect serves.
    Chat,
    /// `POST /responses`: the flagship of OpenAI, xAI and ChatGPT.
    Responses,
}

impl Route {
    pub(in crate::providers::openai) fn tool_choice(
        self,
        choice: &ToolChoice,
    ) -> Result<Value, EncodeError> {
        Ok(match choice {
            ToolChoice::Auto => Value::from("auto"),
            ToolChoice::None => Value::from("none"),
            ToolChoice::Required => Value::from("required"),
            ToolChoice::Specific { function_names } => {
                let function = |name: &crate::message::ToolName| object! {"type": "function", "name": name.as_str()};
                match (self, function_names.as_slice()) {
                    (Self::Chat, [name]) => {
                        object! {"type": "function", "function": object! {"name": name.as_str()}}
                    }
                    (Self::Chat, _) => {
                        return Err(EncodeError::request(
                            "Provider only supports forcing exactly one specific tool",
                        ));
                    }
                    (Self::Responses, []) => {
                        return Err(EncodeError::request(
                            "ToolChoice::Specific requires at least one function name",
                        ));
                    }
                    (Self::Responses, [name]) => function(name),
                    (Self::Responses, names) => object! {
                        "type": "allowed_tools",
                        "mode": "required",
                        "tools": names.iter().map(function).collect::<Vec<_>>(),
                    },
                }
            }
        })
    }

    /// Test the same links and attachments the encoder will use, without
    /// materializing data URLs. Dialect restrictions apply before encoding.
    pub(in crate::providers::openai) fn encodes(
        self,
        dialect: &Dialect,
        media: crate::completion::Media<'_>,
    ) -> bool {
        use crate::completion::{Media, Place};
        let responses = self == Self::Responses;
        let quirks = &dialect.quirks;
        let rewrite = quirks.rewrite;
        let chat_files = !responses
            && !matches!(
                rewrite,
                BodyRewrite::Mira | BodyRewrite::Perplexity | BodyRewrite::DeepSeek
            )
            && ![dialects::COHERE.name, dialects::OLLAMA.name].contains(&dialect.name);
        match media {
            Media::Image(_, Place::Assistant) => false,
            Media::Image(image, _) => match image.data {
                Source::FileId(_) => {
                    responses
                        && quirks.accepts_file_ids
                        && quirks.responses.contract != ResponsesContract::Xai
                }
                Source::Url(_) if !responses && dialect.name == dialects::OLLAMA.name => false,
                _ => (responses || rewrite != BodyRewrite::Mira) && image.link().is_some(),
            },
            Media::Audio(audio) => chat_files && matches!(audio.data, Source::Base64(_)),
            Media::Video(video) => {
                chat_files
                    && rewrite != BodyRewrite::Mistral
                    && ![dialects::OPENAI.name, dialects::AZURE.name].contains(&dialect.name)
                    && video.data.link(video.media_type.as_ref()).is_some()
            }
            Media::Document(document) => match document.attachment(responses) {
                Some(Attachment::Text(_)) => true,
                Some(Attachment::Id(_)) => (responses || chat_files) && quirks.accepts_file_ids,
                Some(Attachment::Link(MediaLink::Inline(..))) => responses || chat_files,
                Some(Attachment::Link(MediaLink::Url(_))) => {
                    responses || matches!(rewrite, BodyRewrite::OpenRouter | BodyRewrite::Mistral)
                }
                None => false,
            },
        }
    }

    pub(in crate::providers::openai) fn image(self, image: &Image, user: bool) -> Option<Value> {
        let default = ImageDetail::default();
        let detail = image.detail.as_ref().unwrap_or(&default).as_str();
        let link = || image.link().map(MediaLink::url);
        Some(match self {
            Self::Chat => {
                let fields = if user || image.detail.is_some() {
                    object! {"url": link()?, "detail": detail}
                } else {
                    object! {"url": link()?}
                };
                object! {"type": "image_url", "image_url": fields}
            }
            Self::Responses => match &image.data {
                Source::FileId(id) => {
                    object! {"type": "input_image", "detail": detail, "file_id": id.as_str()}
                }
                _ => object! {"type": "input_image", "detail": detail, "image_url": link()?},
            },
        })
    }

    pub(in crate::providers::openai) fn document_part(
        self,
        document: &DocumentContent,
    ) -> Option<Value> {
        let mut fields = serde_json::Map::new();
        if self == Self::Responses {
            fields.insert("type".to_owned(), Value::from("input_file"));
        }
        match document.attachment(self == Self::Responses)? {
            Attachment::Text(text) => return Some(self.text_part(text.into_owned())),
            Attachment::Id(id) => {
                fields.insert("file_id".to_owned(), Value::from(id));
            }
            Attachment::Link(MediaLink::Url(url)) if self == Self::Responses => {
                fields.insert("file_url".to_owned(), Value::from(url));
            }
            Attachment::Link(link) => {
                fields.insert("file_data".to_owned(), Value::String(link.url()));
                fields.insert("filename".to_owned(), Value::from("document.pdf"));
            }
        }
        Some(match self {
            Self::Chat => object! {"type": "file", "file": fields},
            Self::Responses => Value::Object(fields),
        })
    }

    pub(in crate::providers::openai) fn text_part(self, text: String) -> Value {
        let kind = match self {
            Self::Chat => "text",
            Self::Responses => "input_text",
        };
        object! {"type": kind, "text": text}
    }

    /// Chat joins plain results unless arrays were requested. Responses
    /// sends a single text as a string and keeps all other part boundaries.
    pub(in crate::providers::openai) fn result_output(
        self,
        content: &[ToolResultContent],
        array: bool,
    ) -> Option<Value> {
        if !array
            && !content
                .iter()
                .any(|part| matches!(part, ToolResultContent::Image(_)))
        {
            if let [only] = content {
                return Some(Value::String(only.to_text("")));
            }
            if self == Self::Chat {
                use std::borrow::Cow;
                let texts: Vec<Cow<'_, str>> = content
                    .iter()
                    .map(|part| match part.as_text() {
                        Some(text) => Cow::Borrowed(text),
                        None => Cow::Owned(part.to_text("")),
                    })
                    .collect();
                return Some(Value::String(texts.join("\n")));
            }
        }
        content
            .iter()
            .map(|part| match part {
                ToolResultContent::Image(image) => self.image(image, false),
                _ => Some(self.text_part(part.to_text(""))),
            })
            .collect::<Option<_>>()
            .map(Value::Array)
    }
}

/// Both APIs omit the strictness field for provider policy.
pub(in crate::providers::openai) fn strict_flag(strictness: Strictness) -> Option<bool> {
    match strictness {
        Strictness::ProviderDefault => None,
        Strictness::Off => Some(false),
        Strictness::On => Some(true),
    }
}

/// Keep telemetry, pricing and history adaptation on the same target.
pub(in crate::providers::openai) fn completion_descriptor(
    target: &dyn ReplayTarget,
    composes: bool,
) -> Descriptor<'_> {
    Descriptor {
        facts: target.facts(),
        ..Descriptor::new(target.provider())
            .model(target.model())
            .capabilities(Capabilities::completion(
                ProviderCapabilities::default().with_native_output_tool_composition(composes),
            ))
            .replay(target)
    }
}

impl OpenAIConfig {
    pub(in crate::providers::openai) fn completion_post(
        &self,
        builder: http::request::Builder,
        body: FinalBody,
        mode: Mode,
    ) -> Result<Encoded, EncodeError> {
        let framing = match mode {
            Mode::Streaming => Framing::Sse,
            Mode::Unary => Framing::Whole,
        };
        Ok(Encoded::new(builder.body(body.into_body())?, framing)
            .with_request_id_header(self.dialect.request_id_header))
    }
}

/// The API a catalog row says serves its model, as models.dev names it: the
/// AI SDK package, or the API shape.
fn catalog_route(spec: &crate::catalog::ModelSpec) -> Option<Route> {
    let provider = spec.details.provider.as_ref()?;
    match (provider.npm.as_deref(), provider.shape.as_deref()) {
        (_, Some("responses")) | (Some("@ai-sdk/openai"), None) => Some(Route::Responses),
        (_, Some("completions")) | (Some("@ai-sdk/openai-compatible"), None) => Some(Route::Chat),
        _ => None,
    }
}

/// A completion wire selected by configuration, catalog row, model hook, or
/// dialect default.
/// Route-specific options are no-ops on the other route.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum OpenAiWire {
    /// The chat-completions wire.
    Chat(Chat),
    /// The Responses wire.
    Responses(Responses),
}

impl OpenAiWire {
    /// The wire for `model` on `provider`: the route
    /// [`with_route`](OpenAIConfig::with_route) configured, else, for a
    /// dialect that [routes by catalog](super::Quirks::routes_by_catalog),
    /// the API the built-in catalog lists for the model, else the dialect's
    /// model hook's, else the dialect's
    /// [`completion_route`](OpenAIConfig::completion_route).
    pub fn new(provider: OpenAIConfig, model: impl Into<String>) -> Self {
        Self::routed(provider, model, ModelFacts::builtin())
    }

    /// [`Self::new`], reading the model's API from `facts`.
    pub(crate) fn routed(
        provider: OpenAIConfig,
        model: impl Into<String>,
        facts: &ModelFacts,
    ) -> Self {
        let model = model.into();
        let hook = provider
            .dialect
            .quirks
            .hooks
            .and_then(|hooks| hooks.model_route);
        let route = provider
            .route
            .or_else(|| match provider.dialect.quirks.routes_by_catalog {
                true => catalog_route(facts.for_model(provider.dialect.name, &model)?),
                false => None,
            })
            .or_else(|| hook.map(|route| route(&model)))
            .unwrap_or_else(|| provider.completion_route());
        match route {
            Route::Chat => Self::Chat(Chat::new(provider, model)),
            Route::Responses => Self::Responses(Responses::new(provider, model)),
        }
    }

    /// The configuration this wire speaks to.
    pub fn provider(&self) -> &OpenAIConfig {
        on_route!(self, wire => &wire.provider)
    }

    /// Sanitize tool schemas for OpenAI's strict mode on whichever route
    /// this is.
    pub fn with_strict_tools(self) -> Self {
        self.on_chat(Chat::with_strict_tools)
            .on_responses(Responses::with_strict_tools)
    }

    /// Serialize tool-result content as arrays: a chat-completions shape,
    /// so a no-op on the Responses route, whose request has one content
    /// encoding.
    pub fn with_tool_result_array_content(self) -> Self {
        self.on_chat(Chat::with_tool_result_array_content)
    }

    /// Add a provider-side tool to every request: a Responses shape, so a
    /// no-op on the chat route, which carries no wire-level tools.
    pub fn with_tool(self, tool: impl Into<ResponsesToolDefinition>) -> Self {
        self.on_responses(|wire| wire.with_tool(tool))
    }

    /// Add provider-side tools to every request: a no-op on the chat
    /// route, which carries no wire-level tools.
    pub fn with_tools<I, Tool>(self, tools: I) -> Self
    where
        I: IntoIterator<Item = Tool>,
        Tool: Into<ResponsesToolDefinition>,
    {
        self.on_responses(|wire| wire.with_tools(tools))
    }

    /// Put Rig's system instructions somewhere other than the dialect's
    /// default placement: a no-op on the chat route, where a system message
    /// has one place to go.
    pub fn with_system_instructions_placement(
        self,
        placement: SystemInstructionsPlacement,
    ) -> Self {
        self.on_responses(|wire| wire.with_system_instructions_placement(placement))
    }

    /// Send Rig's system instructions as `system` messages in `input`: a
    /// no-op on the chat route, which sends them that way already.
    pub fn with_system_instructions_as_messages(self) -> Self {
        self.on_responses(Responses::with_system_instructions_as_messages)
    }

    /// The same wire, encoding with `facts` and pricing its replies by
    /// them, on whichever route this is.
    pub fn with_facts(self, facts: ModelFacts) -> Self {
        match self {
            Self::Chat(wire) => Self::Chat(wire.with_facts(facts)),
            Self::Responses(wire) => Self::Responses(wire.with_facts(facts)),
        }
    }

    /// Apply a chat-route option; the Responses route is left as it is.
    fn on_chat(self, option: impl FnOnce(Chat) -> Chat) -> Self {
        match self {
            Self::Chat(wire) => Self::Chat(option(wire)),
            responses => responses,
        }
    }

    /// Apply a Responses-route option; the chat route is left as it is.
    fn on_responses(self, option: impl FnOnce(Responses) -> Responses) -> Self {
        match self {
            Self::Responses(wire) => Self::Responses(option(wire)),
            chat => chat,
        }
    }
}

impl From<Chat> for OpenAiWire {
    fn from(wire: Chat) -> Self {
        Self::Chat(wire)
    }
}

impl From<Responses> for OpenAiWire {
    fn from(wire: Responses) -> Self {
        Self::Responses(wire)
    }
}

impl Wire for OpenAiWire {
    type Op = Completion;
    type Payload = crate::wire::Encoded;
    type Frame = crate::wire::WireFrame;
    type Decoder = OpenAiDecoder;
    type Reassembler = OpenAiReassembler;

    fn describe(&self) -> Descriptor<'_> {
        on_route!(self, wire => wire.describe())
    }

    fn encode(&self, request: CompletionRequest, mode: Mode) -> Result<Encoded, EncodeError> {
        on_route!(self, wire => wire.encode(request, mode))
    }

    fn decoder(&self) -> Self::Decoder {
        match self {
            Self::Chat(wire) => OpenAiDecoder::Chat(wire.decoder()),
            Self::Responses(wire) => OpenAiDecoder::Responses(wire.decoder()),
        }
    }

    fn reassembler(&self) -> Self::Reassembler {
        match self {
            Self::Chat(wire) => OpenAiReassembler::Chat(wire.reassembler()),
            Self::Responses(wire) => OpenAiReassembler::Responses(wire.reassembler()),
        }
    }
}

/// The chosen route's reassembler.
pub enum OpenAiReassembler {
    /// The chat-completions reply document.
    Chat(<Chat as Wire>::Reassembler),
    /// The Responses reply document.
    Responses(<Responses as Wire>::Reassembler),
}

/// The chat route's, as [`OpenAiWire`]'s default route is.
impl Default for OpenAiReassembler {
    fn default() -> Self {
        Self::Chat(Default::default())
    }
}

impl crate::wire::document::Serves<crate::operation::Completion> for OpenAiReassembler {}

impl Reassemble<OpenAiEvent> for OpenAiReassembler {
    fn absorb(&mut self, event: &OpenAiEvent) {
        match (self, event) {
            (Self::Chat(document), OpenAiEvent::Chat(event)) => document.absorb(event),
            (Self::Responses(document), OpenAiEvent::Responses(event)) => document.absorb(event),
            // The route's decoder classifies only its own events.
            _ => {}
        }
    }

    fn finish(self) -> serde_json::Value {
        on_route!(self, document => document.finish())
    }
}

/// One classified frame of whichever route is answering.
pub enum OpenAiEvent {
    /// A chat-completions frame.
    Chat(ChatEvent),
    /// A Responses frame.
    Responses(ResponsesEvent),
}

/// The chosen route's decoder.
pub enum OpenAiDecoder {
    /// The chat-completions state machine.
    Chat(ChatDecoder),
    /// The Responses state machine.
    Responses(ResponsesDecoder),
}

impl Decoder<Completion> for OpenAiDecoder {
    type Event = OpenAiEvent;

    fn classify(&self, frame: WireFrame) -> WireEvent<OpenAiEvent> {
        match self {
            Self::Chat(decoder) => decoder.classify(frame).map(OpenAiEvent::Chat),
            Self::Responses(decoder) => decoder.classify(frame).map(OpenAiEvent::Responses),
        }
    }

    fn decode(
        &mut self,
        event: OpenAiEvent,
        out: Out<'_, Completion>,
    ) -> Result<Flow, ProviderError> {
        match (self, event) {
            (Self::Chat(decoder), OpenAiEvent::Chat(event)) => decoder.decode(event, out),
            (Self::Responses(decoder), OpenAiEvent::Responses(event)) => decoder.decode(event, out),
            // The driver feeds each decoder only events from its own
            // classifier.
            (Self::Chat(_), OpenAiEvent::Responses(_))
            | (Self::Responses(_), OpenAiEvent::Chat(_)) => Ok(Flow::More),
        }
    }

    fn eof(&mut self, out: Out<'_, Completion>) -> Result<Flow, ProviderError> {
        on_route!(self, decoder => decoder.eof(out))
    }
}

#[cfg(test)]
mod tests;
