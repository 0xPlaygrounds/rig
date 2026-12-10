//! The [Gemini GenerateContent API](https://ai.google.dev/api/generate-content)
//! completion wire. Its request is built as REST JSON by [`request_body`],
//! which the Vertex AI and gRPC wires transcode, and its replies are read by
//! [`GenerateContentDecoder`](super::streaming::GenerateContentDecoder).
//!
//! ```no_run
//! use rig_core::providers::gemini::{Gemini, completion::GEMINI_2_5_FLASH};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let wire = Gemini::from_env()?.completion(GEMINI_2_5_FLASH);
//! # Ok(())
//! # }
//! ```

/// `gemini-3.8-flash` completion model
pub const GEMINI_3_8_FLASH: &str = "gemini-3.8-flash";
/// `gemini-3.1-flash-lite-preview` completion model
pub const GEMINI_3_1_FLASH_LITE_PREVIEW: &str = "gemini-3.1-flash-lite-preview";
/// `gemini-3-flash-preview` completion model
pub const GEMINI_3_FLASH_PREVIEW: &str = "gemini-3-flash-preview";
/// `gemini-2.5-pro-preview-06-05` completion model
pub const GEMINI_2_5_PRO_PREVIEW_06_05: &str = "gemini-2.5-pro-preview-06-05";
/// `gemini-2.5-pro-exp-03-25` experimental completion model
pub const GEMINI_2_5_PRO_EXP_03_25: &str = "gemini-2.5-pro-exp-03-25";
/// `gemini-2.5-flash` completion model
pub const GEMINI_2_5_FLASH: &str = "gemini-2.5-flash";
/// `gemini-2.0-flash` completion model
pub const GEMINI_2_0_FLASH: &str = "gemini-2.0-flash";

use std::borrow::Cow;

use serde::Serialize;
use serde::ser::SerializeMap;
use serde_json::{Map, Value, json};

pub use super::cached_content::with_cached_content;
#[doc(hidden)]
pub use super::options::Route;
use super::options::generate_content_options;
use crate::completion::options::{BaseInput, FinalBody, RawAt, Rewrite, request_params};
use crate::completion::{Accepts, CompletionRequest, Media, Place, Replay, ReplayTarget};
use crate::error::{EncodeError, ProviderError};
use crate::json_utils::Lenient;
use crate::json_utils::remove_preserving_order;
use crate::message::{
    AssistantContent, DocumentData, DocumentMediaType, DocumentSourceKind as Source, Message,
    MimeType, ToolChoice, ToolResultContent, UserContent,
};
use crate::operation::Completion;
use crate::providers::internal::json_stream::{
    JsonArrayWriter, MapWithout, estimate_history_json_bytes, is_valid_standard_base64,
};
use crate::providers::internal::set_fields;
use crate::providers::internal::wire_ids::WireIds;
use crate::telemetry::GenAiOperation;
use crate::wire::{Descriptor, Encoded, Framing, Mode, Wire};

/// Provider name used in normalized responses, streams, and telemetry.
pub const PROVIDER_NAME: &str = "gcp.gemini";

/// Completion wire for unary `generateContent` and SSE `streamGenerateContent`.
/// Both modes use [`GenerateContentDecoder`](super::streaming::GenerateContentDecoder).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GenerateContent {
    /// The key and the API root.
    pub provider: super::GeminiConfig,
    /// The model to address, e.g. [`GEMINI_2_5_FLASH`].
    pub model: String,
    /// Handle of a `cachedContents` resource every request reads its prefix
    /// from. See [`Self::with_cached_content`].
    pub cached_content: Option<String>,
    /// Which thought signatures requests re-send. See [`ThoughtReplay`].
    #[serde(default)]
    pub thought_replay: ThoughtReplay,
    /// The model facts the encoder reads and replies are priced by.
    #[serde(skip)]
    pub facts: crate::catalog::ModelFacts,
}

/// Which earlier thought signatures a request re-sends.
///
/// On Gemini 3, every thought signature a request carries is expanded back
/// into the reasoning it came from, and that reasoning is billed again as
/// input on every later call. No explicit cache holds it. Measured on
/// gemini-3.8-flash: a history whose earlier turns carried their signatures
/// cost 6,708 prompt tokens; the same history without them cost 2,681, and
/// Gemini answered normally. Over a 30-turn chat, dropping them cut input by
/// 42%, and by 83% together with automatic caching.
///
/// Google's thinking guide says to send thought signatures back exactly as
/// received. [`ThoughtReplay::CurrentTurn`] departs from that for turns the
/// model has finished; its effect on answer quality is unmeasured. Hence
/// [`ThoughtReplay::All`] is the default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ThoughtReplay {
    /// Re-send every signature, as Google's guidance asks.
    #[default]
    All,
    /// Re-send only the signatures at or after the newest user message: the
    /// current turn, whose function calls Gemini validates. Parts before it
    /// go out without their signature. The history itself is unchanged.
    CurrentTurn,
}

impl GenerateContent {
    /// The wire for `model`.
    pub fn new(provider: super::GeminiConfig, model: impl Into<String>) -> Self {
        Self {
            provider,
            model: model.into(),
            cached_content: None,
            thought_replay: ThoughtReplay::All,
            facts: crate::catalog::ModelFacts::default(),
        }
    }

    /// The same wire, encoding with `facts` and pricing its replies by
    /// them.
    pub fn with_facts(mut self, facts: crate::catalog::ModelFacts) -> Self {
        self.facts = facts;
        self
    }

    /// Re-send thought signatures as `replay` says. See [`ThoughtReplay`].
    pub fn thought_replay(mut self, replay: ThoughtReplay) -> Self {
        self.thought_replay = replay;
        self
    }

    /// Use an explicit `cachedContents/<id>` handle as every request's prefix.
    /// Encoding rejects requests with their own system instruction, tools, or
    /// tool choice. See [`crate::providers::gemini::cached_content`] for cache ownership.
    pub fn with_cached_content(mut self, name: impl Into<String>) -> Self {
        self.cached_content = Some(name.into());
        self
    }
}

impl<T> crate::driver::Model<GenerateContent, T> {
    /// This model, re-sending thought signatures as `replay` says. See
    /// [`ThoughtReplay`]. Call it before [`caching`](Self::caching), which
    /// reads it.
    pub fn thought_replay(mut self, replay: ThoughtReplay) -> Self {
        self.wire.thought_replay = replay;
        self
    }
}

/// Remove thought signatures from every part before the newest user text
/// content: the turns the model has finished. Only the signature keys go;
/// every other field is unchanged.
fn drop_finished_signatures(contents: &mut [Value]) {
    let current = contents.iter().rposition(|content| {
        let parts = content.arr("parts");
        content.str("role") == Some("user")
            && parts.iter().any(|part| part.get("text").is_some())
            && !parts
                .iter()
                .any(|part| part.get("functionResponse").is_some())
    });
    for content in contents.iter_mut().take(current.unwrap_or(0)) {
        let parts = content.get_mut("parts").and_then(Value::as_array_mut);
        for part in parts.into_iter().flatten().filter_map(Value::as_object_mut) {
            remove_preserving_order(part, "thoughtSignature");
        }
    }
}

impl Wire for GenerateContent {
    type Op = Completion;
    type Payload = Encoded;
    type Frame = crate::wire::WireFrame;
    type Event = super::streaming::GenerateContentChunk;
    type Decoder = super::streaming::GenerateContentDecoder;
    type Reassembler = super::streaming::document::GenerateContentResponse;

    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new(PROVIDER_NAME)
            .model(self.model.as_str())
            .facts(&self.facts)
            .telemetry(|_| GenAiOperation::GenerateContent)
            .replay(self)
    }

    fn encode(&self, request: CompletionRequest, mode: Mode) -> Result<Encoded, EncodeError> {
        // The request may name a model of its own; the wire's is the default.
        let model = request.model.clone().unwrap_or_else(|| self.model.clone());
        let replay = self.thought_replay;
        let body = if replay == ThoughtReplay::All {
            request_body_streamed(&request, self, &model, self.cached_content.as_deref())?
        } else {
            request_body(
                &request,
                self,
                &model,
                self.cached_content.as_deref(),
                |body| {
                    if let Some(Value::Array(contents)) = body.get_mut("contents") {
                        drop_finished_signatures(contents);
                    }
                },
            )?
        };
        use crate::providers::internal::LogTarget;
        // `alt=sse` is what makes the streamed reply an event stream rather
        // than a JSON array of the same chunks.
        let (verb, framing, target) = match mode {
            Mode::Unary => ("generateContent", Framing::Whole, LogTarget::Completions),
            Mode::Streaming => (
                "streamGenerateContent?alt=sse",
                Framing::Sse,
                LogTarget::Streaming,
            ),
        };
        crate::providers::internal::trace_json(target, "Gemini completion request", &body);
        let request = self
            .provider
            .post_json(&format!("/v1beta/models/{model}:{verb}"), body.into_body())?;
        // Gemini supplies no transport request-id response header.
        Ok(Encoded::new(request, framing))
    }

    fn decoder(&self) -> Self::Decoder {
        super::streaming::GenerateContentDecoder::default()
    }
}

impl GenerateContentWire for GenerateContent {
    const ROUTE: Route = Route::Rest;

    fn provider_name(&self) -> &'static str {
        PROVIDER_NAME
    }

    fn wire_model(&self) -> &str {
        &self.model
    }

    fn wire_facts(&self) -> &crate::catalog::ModelFacts {
        &self.facts
    }

    fn cache_handle(&self) -> Option<&str> {
        self.cached_content.as_deref()
    }
}

/// A wire that speaks GenerateContent: the REST wire here, and the Vertex AI
/// and gRPC wires in their crates. Each is a [`ReplayTarget`] through it.
///
/// For rig's own crates; not covered by semver.
#[doc(hidden)]
pub trait GenerateContentWire: std::fmt::Debug + crate::wasm_compat::WasmCompatSync {
    /// The route, which decides the API name, whether a function response
    /// takes file URLs, and the service tiers.
    const ROUTE: Route;

    /// The descriptor name of the provider the wire speaks to.
    fn provider_name(&self) -> &'static str;

    /// The model the wire addresses.
    fn wire_model(&self) -> &str;

    /// The model facts the encoder reads and replies are priced by.
    fn wire_facts(&self) -> &crate::catalog::ModelFacts;

    /// The `cachedContents` handle every request reads its prefix from.
    fn cache_handle(&self) -> Option<&str> {
        None
    }

    /// The provider fields of `fields` the wire cannot send on `request`,
    /// as [`ReplayTarget::refused_fields`] answers them. By default every
    /// field is sent.
    fn refused_fields(
        &self,
        request: &CompletionRequest,
        fields: &Map<String, Value>,
    ) -> Vec<(&'static str, String)> {
        let _ = (request, fields);
        Vec::new()
    }
}

impl<W: GenerateContentWire> ReplayTarget for W {
    fn refused_fields(
        &self,
        request: &CompletionRequest,
        fields: &Map<String, Value>,
    ) -> Vec<(&'static str, String)> {
        GenerateContentWire::refused_fields(self, request, fields)
    }

    fn facts(&self) -> Option<&crate::catalog::ModelFacts> {
        Some(self.wire_facts())
    }

    fn api(&self) -> crate::message::Api {
        crate::message::Api::from_static(match W::ROUTE {
            Route::Vertex => "vertexai.generate_content",
            Route::Rest | Route::Grpc => "gemini.generate_content",
        })
    }

    fn provider(&self) -> &str {
        self.provider_name()
    }

    fn model(&self) -> &str {
        self.wire_model()
    }

    fn accepts(&self, model: &str) -> Accepts {
        accepts(model)
    }

    /// Vertex AI declares `fileData` in a function response; the Gemini API
    /// does not.
    fn encodes(&self, _model: &str, media: Media<'_>) -> bool {
        encodes(media, W::ROUTE == Route::Vertex)
    }

    fn normalize_tool_call_id(
        &self,
        id: &str,
        model: &str,
        _source: Option<&crate::message::Origin>,
    ) -> String {
        normalize_tool_call_id(model, id)
    }

    /// Gemini takes system text only in `systemInstruction`: later system
    /// messages fold into the leading one, as pi's `collapseSystemMessages`.
    fn later_system(&self, _model: &str) -> crate::completion::LaterSystem {
        crate::completion::LaterSystem::Leading
    }

    fn call_id_slot(&self) -> Option<&'static str> {
        Some("/functionCall/id")
    }

    fn blob_slots(&self) -> &'static [&'static str] {
        &["/thoughtSignature"]
    }

    /// Tools in `tools`, in the `tools` of `additional_params`, or through a
    /// `cachedContent` handle, since a cache holds its function
    /// declarations.
    fn declares_tools(&self, request: &CompletionRequest) -> bool {
        let param = |key: &str| crate::completion::options::param(self, request, key);
        self.cache_handle().is_some()
            || !request.tools.is_empty()
            || param("tools").is_some_and(|tools| !tools.as_array().is_none_or(Vec::is_empty))
            || CACHED_CONTENT
                .iter()
                .any(|spelling| param(spelling).is_some_and(|value| !value.is_null()))
    }

    /// Section 6.4 of the typed-options design, for the route's tiers.
    fn map_options(
        &self,
        request: &CompletionRequest,
        fields: crate::completion::options::OptionFields<'_>,
    ) -> crate::completion::options::OptionMap {
        let model = request.model.as_deref().unwrap_or(self.wire_model());
        generate_content_options(self.wire_facts(), model, W::ROUTE, fields)
    }
}

/// The major version of a Gemini model id, read past a `models/` prefix:
/// `gemini-<major>…` or `gemini-live-<major>…`, or `None` for an id that is
/// not Gemini's. A Gemini id that names no version, such as the alias
/// `gemini-flash-latest`, is the current generation (`u32::MAX`), so every
/// rule reads an alias as the newest model.
pub(super) fn gemini_major(model: &str) -> Option<u32> {
    let model = model.to_ascii_lowercase();
    let model = model.strip_prefix("models/").unwrap_or(&model);
    let rest = model.strip_prefix("gemini-")?;
    let rest = rest.strip_prefix("live-").unwrap_or(rest);
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    Some(
        rest.get(..end)
            .and_then(|major| major.parse().ok())
            .unwrap_or(u32::MAX),
    )
}

/// Whether `model` is Gemini 3 or later, which validates the thought
/// signatures of function calls. A Gemini alias counts as current.
pub(super) fn gemini_3_or_later(model: &str) -> bool {
    gemini_major(model).is_some_and(|major| major >= 3)
}

/// Whether `model` takes function-call ids on its calls and their
/// responses: Claude, gpt-oss, and Gemini 3 or later (pi's rule).
pub fn requires_tool_call_id(model: &str) -> bool {
    let model = model.to_ascii_lowercase();
    model.starts_with("claude-") || model.starts_with("gpt-oss-") || gemini_3_or_later(&model)
}

/// What `model` reads on every Gemini wire (REST, Vertex AI, gRPC and
/// Interactions): images in every role, and images inside function
/// responses only from Gemini 3 on. A Gemini alias reads them as the
/// current generation, and a model that is not Gemini (Claude behind
/// Vertex AI) is assumed to read them, as pi assumes.
pub(crate) fn accepts(model: &str) -> Accepts {
    Accepts {
        tool_result_images: gemini_major(model).is_none_or(|major| major >= 3),
        ..Accepts::ALL
    }
}

/// Whether a GenerateContent wire takes `media`: data or a URL of a media
/// type Gemini reads, or a text document, which goes as text. A YouTube video
/// needs no media type and a file id is never taken. A function response
/// takes image data, and a URL only when `response_files`: Vertex AI declares
/// `fileData` there and the Gemini API does not.
fn encodes(media: Media<'_>, response_files: bool) -> bool {
    match media {
        Media::Image(image, place) => {
            reads_image(image.media_type.as_ref(), place)
                && match image.data {
                    Source::Base64(_) => true,
                    Source::Url(_) => place != Place::ToolResult || response_files,
                    _ => false,
                }
        }
        Media::Audio(audio) => {
            audio.media_type.is_some() && matches!(audio.data, Source::Url(_) | Source::Base64(_))
        }
        Media::Video(video) => match &video.data {
            Source::Url(url) if url.starts_with("https://www.youtube.com") => true,
            data => {
                video.media_type.is_some() && matches!(data, Source::Url(_) | Source::Base64(_))
            }
        },
        Media::Document(document) => match (&document.media_type, &document.data) {
            (_, DocumentData::Text(_)) => true,
            (Some(_), DocumentData::File(Source::Url(_))) => true,
            (Some(media_type), DocumentData::File(Source::Base64(_))) => {
                *media_type == DocumentMediaType::PDF
            }
            _ => false,
        },
    }
}

/// Whether Gemini reads an image of `media_type` at `place`: JPEG, PNG,
/// WEBP, HEIC or HEIF, and only the first three in a function response.
pub(crate) fn reads_image(
    media_type: Option<&crate::message::ImageMediaType>,
    place: Place,
) -> bool {
    use crate::message::ImageMediaType::{HEIC, HEIF, JPEG, PNG, WEBP};
    match place {
        Place::ToolResult => matches!(media_type, Some(JPEG | PNG | WEBP)),
        _ => matches!(media_type, Some(JPEG | PNG | WEBP | HEIC | HEIF)),
    }
}

/// `id` as `model` takes another model's call id: when the model takes ids
/// at all, characters outside `[a-zA-Z0-9_-]` become `_` and it keeps at
/// most 64 of them.
fn normalize_tool_call_id(model: &str, id: &str) -> String {
    if !requires_tool_call_id(model) {
        return id.to_owned();
    }
    crate::providers::internal::wire_ids::legal_call_id(id, 64)
}

/// The REST `GenerateContentRequest` body `request` sends to `model` on
/// `target`, a GenerateContent wire. The REST wire sends it; the Vertex AI
/// and gRPC wires read it into their SDK and protobuf requests.
///
/// System messages become the system instruction, and the rest the
/// contents. `adjust` finishes the wire's own encoding (a transport's
/// spellings of `contents`, a `model` key) before [`request_params`] merges
/// the mapped options and then `additional_params` over it: its `tools`
/// add to the request's, its `generationConfig` merges over the typed
/// fields key by key, and a `cachedContent` handle, like `cached_content`,
/// is checked as [`GenerateContent::with_cached_content`] checks one. The
/// fields Gemini's request shape leaves unset are sent as `null`, as
/// recorded requests spell them.
///
/// # Errors
///
/// When an option is refused, `additional_params` is malformed, a tool's
/// parameters are no schema Gemini reads, or a field is set two ways.
pub fn request_body(
    request: &CompletionRequest,
    target: &dyn ReplayTarget,
    model: &str,
    cached_content: Option<&str>,
    adjust: impl FnOnce(&mut Map<String, Value>),
) -> Result<FinalBody, EncodeError> {
    request_params(
        target,
        request,
        |input| {
            let mut body = base(request, target, model, input)?;
            adjust(&mut body);
            Ok(body)
        },
        RawAt::Top,
        &[Rewrite::GeminiCachedContent(
            cached_content.map(str::to_owned),
        )],
    )
}

/// Streamed variant of [`request_body`] for REST `ThoughtReplay::All`,
/// encoding `contents` straight to JSON bytes without cloning history values.
fn request_body_streamed(
    request: &CompletionRequest,
    target: &dyn ReplayTarget,
    model: &str,
    cached_content: Option<&str>,
) -> Result<FinalBody, EncodeError> {
    request_params(
        target,
        request,
        |input| base_with_contents(request, target, model, input, true),
        RawAt::Top,
        &[Rewrite::GeminiCachedContent(
            cached_content.map(str::to_owned),
        )],
    )
}

/// The wire's own encoding of `request`: contents, system instruction,
/// tools, tool choice and the typed fields in `generationConfig`.
fn base(
    request: &CompletionRequest,
    target: &dyn ReplayTarget,
    model: &str,
    input: &mut BaseInput<'_>,
) -> Result<Map<String, Value>, EncodeError> {
    base_with_contents(request, target, model, input, false)
}

fn base_with_contents(
    request: &CompletionRequest,
    target: &dyn ReplayTarget,
    model: &str,
    input: &mut BaseInput<'_>,
    stream_contents: bool,
) -> Result<Map<String, Value>, EncodeError> {
    let extra_tools = input.raw_tools()?;
    let schema = request
        .output_schema
        .clone()
        .map(|schema| schema.to_value());
    let mime = schema.as_ref().map(|_| json!("application/json"));
    let (temperature, max_tokens) = (
        request.temperature.map(Value::from),
        request.max_tokens.map(Value::from),
    );
    let config = set_fields([
        ("responseMimeType", mime),
        ("responseJsonSchema", schema),
        ("temperature", temperature),
        ("maxOutputTokens", max_tokens),
    ]);
    let (mut system, mut history) = (Vec::new(), Vec::new());
    for message in &request.chat_history {
        match &**message {
            Message::System { content } if content.is_empty() => {}
            Message::System { content } => system.push(text_part(content)),
            message => history.push(message),
        }
    }
    // Gemini rejects a field set twice, and merges a tool choice set twice,
    // which unions the allowed functions.
    let preamble = "system instruction twice: as a preamble or system message";
    let choice = "tool choice twice: as `tool_choice`, which Gemini merges,";
    let twice = [
        (!system.is_empty(), &SYSTEM_INSTRUCTION, preamble),
        (request.tool_choice.is_some(), &TOOL_CONFIG, choice),
    ];
    for (set, spellings, what) in twice {
        let raw = spellings
            .iter()
            .find(|spelling| input.param(spelling).is_some_and(|value| !value.is_null()));
        if let (true, Some(spelling)) = (set, raw) {
            return Err(EncodeError::request(format!(
                "a Gemini request set the {what} and as `additional_params.{spelling}`. Set it \
                 one way or the other"
            )));
        }
    }
    let declared: Vec<Value> = request.tools.iter().map(|tool| declaration(tool)).collect();
    let declared = (!declared.is_empty()).then(|| {
        Value::Object(set_fields([
            ("functionDeclarations", Some(Value::Array(declared))),
            ("codeExecution", Some(Value::Null)),
        ]))
    });
    let tools: Vec<Value> = declared.into_iter().chain(extra_tools).collect();
    let contents_value = if stream_contents {
        let bytes = contents_json(&history, target, model)?;
        input.set_raw("contents", bytes);
        None
    } else {
        Some(Value::Array(contents(&history, target, model)?))
    };
    let system = (!system.is_empty()).then(|| content(system, "model"));
    let tool_config = request
        .tool_choice
        .clone()
        .map_or(Value::Null, calling_config);
    Ok(set_fields([
        ("contents", contents_value),
        (
            "generationConfig",
            Some(if config.is_empty() {
                Value::Null
            } else {
                Value::Object(config)
            }),
        ),
        ("safetySettings", Some(Value::Null)),
        ("toolConfig", Some(tool_config)),
        ("systemInstruction", Some(system.unwrap_or(Value::Null))),
        ("tools", (!tools.is_empty()).then_some(Value::Array(tools))),
    ]))
}

/// A tool as its function declaration: its JSON Schema goes as
/// `parametersJsonSchema`, which reads full JSON Schema, as pi sends it. A
/// tool with no schema declares none.
fn declaration(tool: &crate::completion::ToolDefinition) -> Value {
    let parameters = (!tool.parameters.is_null()).then(|| tool.parameters.clone());
    Value::Object(set_fields([
        ("name", Some(Value::from(tool.name.as_str()))),
        ("description", Some(Value::from(tool.description.as_str()))),
        ("parametersJsonSchema", parameters),
    ]))
}

/// Proto3 JSON accepts both lowerCamelCase and original proto field names.
pub(super) const SYSTEM_INSTRUCTION: [&str; 2] = ["systemInstruction", "system_instruction"];
pub(super) const TOOL_CONFIG: [&str; 2] = ["toolConfig", "tool_config"];
pub(super) const CACHED_CONTENT: [&str; 2] = ["cachedContent", "cached_content"];

/// The first of `spellings` set to a value other than `null` in `body`.
pub(super) fn present<'a>(body: &Map<String, Value>, spellings: &[&'a str]) -> Option<&'a str> {
    let set = |spelling: &&&str| body.get(**spelling).is_some_and(|value| !value.is_null());
    spellings.iter().find(set).copied()
}

/// The `functionCallingConfig` of `choice`.
fn calling_config(choice: ToolChoice) -> Value {
    let (mode, names) = match choice {
        ToolChoice::Auto => ("AUTO", None),
        ToolChoice::None => ("NONE", None),
        ToolChoice::Required => ("ANY", None),
        ToolChoice::Specific { function_names } => ("ANY", Some(json!(function_names))),
    };
    let config = set_fields([
        ("mode", Some(json!(mode))),
        ("allowed_function_names", names),
    ]);
    json!({ "functionCallingConfig": config })
}

/// The Gemini contents for `history`, a history without system messages,
/// sent to `model` on `target`. A user message's function responses and
/// its other parts go in contents of their own, in order, as pi sends
/// them: Gemini answers text that shares a content with function responses
/// poorly. Calls and their responses carry the ids [`WireIds`] spells when
/// `model` takes ids.
fn contents(
    history: &[&Message],
    target: &dyn ReplayTarget,
    model: &str,
) -> Result<Vec<Value>, EncodeError> {
    let ids = WireIds::for_target(history, target, model);
    let (with_ids, gemini3) = (requires_tool_call_id(model), gemini_3_or_later(model));
    let mut contents = Vec::with_capacity(history.len());
    let mut push = |role: &str, parts: Vec<Value>| {
        // Gemini rejects a content with no parts, as pi skips one.
        if !parts.is_empty() {
            contents.push(content(parts, role));
        }
    };
    for message in history {
        match message {
            Message::System { content } => push("user", vec![text_part(content)]),
            Message::User { content } => {
                let mut run = Vec::new();
                let mut responses = false;
                for part in content {
                    let id = match part {
                        UserContent::ToolResult(result) => {
                            Some(ids.of(&result.call).filter(|_| with_ids))
                        }
                        _ => None,
                    };
                    if id.is_some() != responses {
                        push("user", std::mem::take(&mut run));
                    }
                    responses = id.is_some();
                    run.push(user_part(part, id.flatten())?);
                }
                push("user", run);
            }
            Message::Assistant(turn) => {
                let parts = turn
                    .content
                    .iter()
                    .map(|block| assistant_part(block, target, &ids, with_ids, gemini3));
                push(
                    "model",
                    parts
                        .collect::<Result<Vec<_>, _>>()?
                        .into_iter()
                        .flatten()
                        .collect(),
                );
            }
        }
    }
    Ok(contents)
}

/// Zero-copy streaming version of [`contents`]: serializes every Gemini
/// content entry straight into a pre-sized JSON byte buffer.
fn contents_json(
    history: &[&Message],
    target: &dyn ReplayTarget,
    model: &str,
) -> Result<Vec<u8>, EncodeError> {
    #[derive(Serialize)]
    struct TextPart<'a> {
        text: &'a str,
        thought: bool,
    }
    #[derive(Serialize)]
    struct FileData<'a> {
        #[serde(rename = "fileUri")]
        file_uri: &'a str,
        #[serde(rename = "mimeType")]
        mime_type: Option<&'a str>,
    }
    #[derive(Serialize)]
    struct InlineData<'a> {
        data: &'a str,
        #[serde(rename = "mimeType")]
        mime_type: &'a str,
    }
    enum MediaPart<'a> {
        File {
            file_data: FileData<'a>,
            thought: Option<bool>,
        },
        Inline {
            inline_data: InlineData<'a>,
            thought: Option<bool>,
        },
    }
    impl Serialize for MediaPart<'_> {
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let mut map = serializer.serialize_map(None)?;
            match self {
                Self::File { file_data, thought } => {
                    map.serialize_entry("fileData", file_data)?;
                    if let Some(thought) = thought {
                        map.serialize_entry("thought", thought)?;
                    }
                }
                Self::Inline {
                    inline_data,
                    thought,
                } => {
                    map.serialize_entry("inlineData", inline_data)?;
                    if let Some(thought) = thought {
                        map.serialize_entry("thought", thought)?;
                    }
                }
            }
            map.end()
        }
    }
    enum ResponseVal<'a> {
        Text(&'a str),
        Json(&'a Value),
    }
    impl Serialize for ResponseVal<'_> {
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            match self {
                Self::Text(text) => serializer.serialize_str(text),
                Self::Json(value) => value.serialize(serializer),
            }
        }
    }
    struct SingleKeyObj<'a, V: Serialize> {
        key: &'static str,
        value: V,
        _phantom: std::marker::PhantomData<&'a ()>,
    }
    impl<V: Serialize> Serialize for SingleKeyObj<'_, V> {
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let mut map = serializer.serialize_map(Some(1))?;
            map.serialize_entry(self.key, &self.value)?;
            map.end()
        }
    }
    enum ResponsePayload<'a> {
        One(ResponseVal<'a>),
        Many(Vec<ResponseVal<'a>>),
    }
    impl Serialize for ResponsePayload<'_> {
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            match self {
                Self::One(value) => value.serialize(serializer),
                Self::Many(values) => values.serialize(serializer),
            }
        }
    }
    #[derive(Serialize)]
    struct FunctionResponseBody<'a> {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<&'a str>,
        name: &'a str,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        parts: Vec<MediaPart<'a>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        response: Option<SingleKeyObj<'a, ResponsePayload<'a>>>,
    }
    enum GeminiUserPart<'a> {
        Text(TextPart<'a>),
        Media(MediaPart<'a>),
        FunctionResponse {
            function_response: FunctionResponseBody<'a>,
            thought: bool,
        },
        Owned(Value),
    }
    impl Serialize for GeminiUserPart<'_> {
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            match self {
                Self::Text(text) => text.serialize(serializer),
                Self::Media(media) => media.serialize(serializer),
                Self::FunctionResponse {
                    function_response,
                    thought,
                } => {
                    let mut map = serializer.serialize_map(Some(2))?;
                    map.serialize_entry("functionResponse", function_response)?;
                    map.serialize_entry("thought", thought)?;
                    map.end()
                }
                Self::Owned(value) => value.serialize(serializer),
            }
        }
    }
    #[derive(Serialize)]
    struct FunctionCallBody<'a> {
        args: &'a Map<String, Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<&'a str>,
        name: &'a str,
    }
    struct FilteredPart<'a> {
        map: &'a Map<String, Value>,
        strip_call_id: bool,
        strip_sig: bool,
    }
    impl Serialize for FilteredPart<'_> {
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let mut map = serializer.serialize_map(None)?;
            for (key, value) in self.map {
                if self.strip_sig && key == "thoughtSignature" {
                    continue;
                }
                if self.strip_call_id
                    && key == "functionCall"
                    && let Some(call) = value.as_object()
                {
                    map.serialize_entry(
                        key,
                        &MapWithout {
                            map: call,
                            skip: "id",
                        },
                    )?;
                    continue;
                }
                map.serialize_entry(key, value)?;
            }
            map.end()
        }
    }
    enum GeminiModelPart<'a> {
        BorrowedValue(&'a Value),
        OwnedValue(Value),
        Filtered(FilteredPart<'a>),
        Text {
            text: &'a str,
        },
        Thought {
            text: &'a str,
            thought: bool,
        },
        FunctionCall {
            function_call: FunctionCallBody<'a>,
            thought_signature: Option<&'static str>,
        },
        Media(MediaPart<'a>),
    }
    impl Serialize for GeminiModelPart<'_> {
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            match self {
                Self::BorrowedValue(value) => value.serialize(serializer),
                Self::OwnedValue(value) => value.serialize(serializer),
                Self::Filtered(filtered) => filtered.serialize(serializer),
                Self::Text { text } => {
                    let mut map = serializer.serialize_map(Some(1))?;
                    map.serialize_entry("text", text)?;
                    map.end()
                }
                Self::Thought { text, thought } => {
                    let mut map = serializer.serialize_map(Some(2))?;
                    map.serialize_entry("text", text)?;
                    map.serialize_entry("thought", thought)?;
                    map.end()
                }
                Self::FunctionCall {
                    function_call,
                    thought_signature,
                } => {
                    let mut map = serializer.serialize_map(None)?;
                    map.serialize_entry("functionCall", function_call)?;
                    if let Some(sig) = thought_signature {
                        map.serialize_entry("thoughtSignature", sig)?;
                    }
                    map.end()
                }
                Self::Media(media) => media.serialize(serializer),
            }
        }
    }
    #[derive(Serialize)]
    struct ContentEntry<P: Serialize> {
        parts: P,
        role: &'static str,
    }

    fn media_part<'a>(
        mime_type: Option<&'a str>,
        source: &'a Source,
        part: bool,
    ) -> Result<MediaPart<'a>, EncodeError> {
        let (uri, data) = carried(source)?;
        let thought = part.then_some(false);
        match (uri, mime_type) {
            (true, mime_type) => Ok(MediaPart::File {
                file_data: FileData {
                    mime_type,
                    file_uri: data,
                },
                thought,
            }),
            (false, Some(mime_type)) => Ok(MediaPart::Inline {
                inline_data: InlineData { mime_type, data },
                thought,
            }),
            (false, None) => Err(EncodeError::request(
                "Gemini cannot receive media without its type",
            )),
        }
    }

    let ids = WireIds::for_target(history, target, model);
    let (with_ids, gemini3) = (requires_tool_call_id(model), gemini_3_or_later(model));
    let mut out = JsonArrayWriter::with_capacity(estimate_history_json_bytes(history));
    let mut user_run: Vec<GeminiUserPart<'_>> = Vec::new();
    let mut model_parts: Vec<GeminiModelPart<'_>> = Vec::new();
    for message in history {
        match message {
            Message::System { content } => {
                out.push(&ContentEntry {
                    parts: [TextPart {
                        text: content.as_str(),
                        thought: false,
                    }],
                    role: "user",
                })?;
            }
            Message::User { content } => {
                user_run.clear();
                let mut responses = false;
                for part in content {
                    let id = match part {
                        UserContent::ToolResult(result) => {
                            Some(ids.of(&result.call).filter(|_| with_ids))
                        }
                        _ => None,
                    };
                    if id.is_some() != responses && !user_run.is_empty() {
                        out.push(&ContentEntry {
                            parts: user_run.as_slice(),
                            role: "user",
                        })?;
                        user_run.clear();
                    }
                    responses = id.is_some();
                    let encoded = match part {
                        UserContent::Text(text) => GeminiUserPart::Text(TextPart {
                            text: text.text.as_str(),
                            thought: false,
                        }),
                        UserContent::ToolResult(result) => {
                            let key = if result.is_error { "error" } else { "result" };
                            let (response, parts) = if let [ToolResultContent::Text(text)] =
                                result.content.as_slice()
                            {
                                (
                                    Some(SingleKeyObj {
                                        key,
                                        value: ResponsePayload::One(ResponseVal::Text(
                                            text.text.as_str(),
                                        )),
                                        _phantom: std::marker::PhantomData,
                                    }),
                                    Vec::new(),
                                )
                            } else {
                                let mut values = Vec::new();
                                let mut parts = Vec::new();
                                for item in &result.content {
                                    match item {
                                        ToolResultContent::Text(text) => {
                                            values.push(ResponseVal::Text(text.text.as_str()));
                                        }
                                        ToolResultContent::Json { value } => {
                                            values.push(ResponseVal::Json(value));
                                        }
                                        ToolResultContent::Image(image) => {
                                            parts.push(media_part(
                                                image
                                                    .media_type
                                                    .as_ref()
                                                    .map(MimeType::to_mime_type),
                                                &image.data,
                                                false,
                                            )?);
                                        }
                                    }
                                }
                                let payload = match values.len() {
                                    0 => None,
                                    1 => values.pop().map(ResponsePayload::One),
                                    _ => Some(ResponsePayload::Many(values)),
                                };
                                (
                                    payload.map(|value| SingleKeyObj {
                                        key,
                                        value,
                                        _phantom: std::marker::PhantomData,
                                    }),
                                    parts,
                                )
                            };
                            GeminiUserPart::FunctionResponse {
                                function_response: FunctionResponseBody {
                                    name: result.name.as_str(),
                                    id: id.flatten(),
                                    response,
                                    parts,
                                },
                                thought: false,
                            }
                        }
                        UserContent::Image(image) => GeminiUserPart::Media(media_part(
                            image.media_type.as_ref().map(MimeType::to_mime_type),
                            &image.data,
                            true,
                        )?),
                        UserContent::Document(document) => match &document.data {
                            DocumentData::Text(text) => GeminiUserPart::Text(TextPart {
                                text: text.as_str(),
                                thought: false,
                            }),
                            DocumentData::File(data) => GeminiUserPart::Media(media_part(
                                document.media_type.as_ref().map(MimeType::to_mime_type),
                                data,
                                true,
                            )?),
                        },
                        UserContent::Audio(audio) => GeminiUserPart::Media(media_part(
                            audio.media_type.as_ref().map(MimeType::to_mime_type),
                            &audio.data,
                            true,
                        )?),
                        UserContent::Video(video) => {
                            if video.additional_params.is_some() {
                                GeminiUserPart::Owned(user_part(part, id.flatten())?)
                            } else {
                                GeminiUserPart::Media(media_part(
                                    video.media_type.as_ref().map(MimeType::to_mime_type),
                                    &video.data,
                                    true,
                                )?)
                            }
                        }
                    };
                    user_run.push(encoded);
                }
                if !user_run.is_empty() {
                    out.push(&ContentEntry {
                        parts: user_run.as_slice(),
                        role: "user",
                    })?;
                    user_run.clear();
                }
            }
            Message::Assistant(turn) => {
                model_parts.clear();
                for block in &turn.content {
                    // When `!with_ids`, Gemini strips `functionCall.id`, so read
                    // the native item directly without cloning it just to inject
                    // and then remove an id.
                    let replayed = if !with_ids {
                        block.replay_without_ids(target)
                    } else {
                        block.replay(target, &ids)
                    };
                    if let Replay::Item(item) = replayed {
                        match item {
                            Cow::Borrowed(val) => {
                                let (strip_call_id, strip_sig) = if let Some(part) = val.as_object()
                                {
                                    let strip_call_id = !with_ids
                                        && part
                                            .get("functionCall")
                                            .and_then(Value::as_object)
                                            .is_some_and(|c| c.contains_key("id"));
                                    let strip_sig = part
                                        .get("thoughtSignature")
                                        .and_then(Value::as_str)
                                        .is_some_and(|sig| {
                                            sig.is_empty() || !is_valid_standard_base64(sig)
                                        });
                                    (strip_call_id, strip_sig)
                                } else {
                                    (false, false)
                                };
                                if !strip_call_id && !strip_sig {
                                    model_parts.push(GeminiModelPart::BorrowedValue(val));
                                } else if let Some(map) = val.as_object() {
                                    model_parts.push(GeminiModelPart::Filtered(FilteredPart {
                                        map,
                                        strip_call_id,
                                        strip_sig,
                                    }));
                                }
                            }
                            Cow::Owned(mut val) => {
                                if let Some(part) = val.as_object_mut() {
                                    if let (false, Some(Value::Object(call))) =
                                        (with_ids, part.get_mut("functionCall"))
                                    {
                                        remove_preserving_order(call, "id");
                                    }
                                    if part
                                        .get("thoughtSignature")
                                        .and_then(Value::as_str)
                                        .is_some_and(|sig| {
                                            sig.is_empty() || !is_valid_standard_base64(sig)
                                        })
                                    {
                                        remove_preserving_order(part, "thoughtSignature");
                                    }
                                }
                                model_parts.push(GeminiModelPart::OwnedValue(val));
                            }
                        }
                        continue;
                    }
                    match block {
                        AssistantContent::Text(text) => {
                            model_parts.push(GeminiModelPart::Text {
                                text: text.text.as_str(),
                            });
                        }
                        AssistantContent::Reasoning(reasoning)
                            if reasoning.redacted || reasoning.text.trim().is_empty() => {}
                        AssistantContent::Reasoning(reasoning) => {
                            model_parts.push(GeminiModelPart::Thought {
                                thought: true,
                                text: reasoning.text.as_str(),
                            });
                        }
                        AssistantContent::ToolCall(call) => {
                            model_parts.push(GeminiModelPart::FunctionCall {
                                function_call: FunctionCallBody {
                                    name: call.function.name.as_str(),
                                    args: &call.function.arguments,
                                    id: ids.of(&call.id).filter(|_| with_ids),
                                },
                                thought_signature: gemini3
                                    .then_some("skip_thought_signature_validator"),
                            });
                        }
                        AssistantContent::Image(image) => {
                            model_parts.push(GeminiModelPart::Media(media_part(
                                image.media_type.as_ref().map(MimeType::to_mime_type),
                                &image.data,
                                true,
                            )?));
                        }
                        AssistantContent::Opaque(opaque) => {
                            model_parts.push(GeminiModelPart::BorrowedValue(&opaque.item));
                        }
                    }
                }
                if !model_parts.is_empty() {
                    out.push(&ContentEntry {
                        parts: model_parts.as_slice(),
                        role: "model",
                    })?;
                    model_parts.clear();
                }
            }
        }
    }
    Ok(out.finish())
}

/// A content of `parts` in `role`.
fn content(parts: Vec<Value>, role: &str) -> Value {
    Value::Object(set_fields([
        ("parts", Some(Value::Array(parts))),
        ("role", Some(Value::from(role))),
    ]))
}

fn text_part(text: &str) -> Value {
    json!({ "text": text, "thought": false })
}

pub(super) fn mime<M: MimeType>(media_type: Option<M>) -> Option<String> {
    media_type.map(|media_type| media_type.to_mime_type().to_owned())
}

/// Where `source` puts media on every Gemini wire, REST and Interactions
/// alike: a URL by reference (`true`) and base64 data inline. Each wire's
/// `encodes` refuses every other form, so the adapter passes none.
pub(super) fn carried(source: &Source) -> Result<(bool, &str), EncodeError> {
    match source {
        Source::Url(uri) => Ok((true, uri)),
        Source::Base64(data) => Ok((false, data)),
        _ => Err(EncodeError::request(
            "Gemini cannot receive this media in its form",
        )),
    }
}

/// `source` of `mime_type` as GenerateContent part data, file data by URI
/// or inline data, which needs a media type; a whole `part` is marked as no
/// thought.
pub(super) fn media(
    mime_type: Option<String>,
    source: &Source,
    part: bool,
) -> Result<Value, EncodeError> {
    let (uri, data) = carried(source)?;
    let data = match (uri, mime_type) {
        (true, mime) => ("fileData", json!({ "mimeType": mime, "fileUri": data })),
        (false, Some(mime)) => ("inlineData", json!({ "mimeType": mime, "data": data })),
        (false, None) => {
            return Err(EncodeError::request(
                "Gemini cannot receive media without its type",
            ));
        }
    };
    Ok(Value::Object(set_fields([
        (data.0, Some(data.1)),
        ("thought", part.then_some(Value::Bool(false))),
    ])))
}

/// A user part as Gemini takes it. A function response carries `id`, its
/// call's wire spelling, when the model takes ids, and the error key when
/// the tool failed, as the Gemini SDKs spell a function's failure. Images
/// the adapter leaves in a result (a model that reads them) go in its
/// `parts`, in order.
fn user_part(part: &UserContent, id: Option<&str>) -> Result<Value, EncodeError> {
    Ok(match part {
        UserContent::Text(text) => text_part(&text.text),
        UserContent::ToolResult(result) => {
            let (mut values, mut parts) = (Vec::new(), Vec::new());
            for item in &result.content {
                match item {
                    ToolResultContent::Text(text) => values.push(Value::from(text.text.as_str())),
                    ToolResultContent::Json { value } => values.push(value.clone()),
                    ToolResultContent::Image(image) => {
                        parts.push(media(mime(image.media_type.clone()), &image.data, false)?);
                    }
                }
            }
            let key = if result.is_error { "error" } else { "result" };
            let value = match values.len() {
                0 => None,
                1 => values.pop(),
                _ => Some(Value::Array(values)),
            };
            let response = set_fields([
                ("name", Some(json!(result.name))),
                ("id", id.map(Value::from)),
                (
                    "response",
                    value.map(|value| Value::Object(Map::from_iter([(key.into(), value)]))),
                ),
                ("parts", (!parts.is_empty()).then_some(Value::Array(parts))),
            ]);
            Value::Object(set_fields([
                ("functionResponse", Some(Value::Object(response))),
                ("thought", Some(Value::Bool(false))),
            ]))
        }
        UserContent::Image(image) => media(mime(image.media_type.clone()), &image.data, true)?,
        // A text document goes as text, so that RAG context reads as prose.
        UserContent::Document(document) => match &document.data {
            DocumentData::Text(text) => text_part(text),
            DocumentData::File(data) => media(mime(document.media_type.clone()), data, true)?,
        },
        UserContent::Audio(audio) => media(mime(audio.media_type.clone()), &audio.data, true)?,
        UserContent::Video(video) => {
            let mut part = media(mime(video.media_type.clone()), &video.data, true)?;
            if let (Some(Value::Object(extra)), Some(part)) =
                (&video.additional_params, part.as_object_mut())
            {
                part.extend(extra.clone());
            }
            part
        }
    })
}

/// One assistant block as a Gemini part: its provider item while that is
/// current, else a part rebuilt from its canonical fields, or `None` when
/// it has nothing to send. Calls carry ids only `with_ids`. A rebuilt call
/// on Gemini 3 (`gemini3`) carries Google's placeholder signature, since
/// Gemini 3 rejects a call it did not sign without one ("Function call is
/// missing a thought_signature in functionCall parts").
fn assistant_part(
    block: &AssistantContent,
    target: &dyn ReplayTarget,
    ids: &WireIds,
    with_ids: bool,
    gemini3: bool,
) -> Result<Option<Value>, EncodeError> {
    if let Replay::Item(item) = block.replay(target, ids) {
        let mut item = item.into_owned();
        if let Some(part) = item.as_object_mut() {
            if let (false, Some(Value::Object(call))) = (with_ids, part.get_mut("functionCall")) {
                remove_preserving_order(call, "id");
            }
            // Gemini rejects the whole request over a signature that is
            // not base64 ("Base64 decoding failed").
            if part
                .get("thoughtSignature")
                .and_then(Value::as_str)
                .is_some_and(|signature| {
                    signature.is_empty() || !is_valid_standard_base64(signature)
                })
            {
                remove_preserving_order(part, "thoughtSignature");
            }
        }
        return Ok(Some(item));
    }
    Ok(Some(match block {
        AssistantContent::Text(text) => json!({ "text": text.text }),
        AssistantContent::Reasoning(reasoning)
            if reasoning.redacted || reasoning.text.trim().is_empty() =>
        {
            return Ok(None);
        }
        AssistantContent::Reasoning(reasoning) => {
            json!({ "thought": true, "text": reasoning.text })
        }
        AssistantContent::ToolCall(call) => {
            let id = ids.of(&call.id).filter(|_| with_ids).map(Value::from);
            let name = Some(json!(call.function.name));
            let args = Some(json!(call.function.arguments));
            let signature = gemini3.then(|| json!("skip_thought_signature_validator"));
            let call = Value::Object(set_fields([("name", name), ("args", args), ("id", id)]));
            Value::Object(set_fields([
                ("functionCall", Some(call)),
                ("thoughtSignature", signature),
            ]))
        }
        AssistantContent::Image(image) => media(mime(image.media_type.clone()), &image.data, true)?,
        AssistantContent::Opaque(opaque) => opaque.item.clone(),
    }))
}

/// Convert a specified prompt block reason into a provider error with its
/// safety ratings. `feedback` is the reply's `promptFeedback` JSON, read
/// leniently. Content refusals are final; `OTHER` and unknown reasons are
/// transient. The zero value names no block: Gemini spells it
/// `BLOCK_REASON_`, Vertex AI `BLOCKED_REASON_`.
pub(crate) fn blocked_prompt_error(feedback: &Value) -> Option<ProviderError> {
    let reason = match feedback.get("blockReason")? {
        Value::String(reason) => reason.clone(),
        Value::Number(number) => format!("BLOCK_REASON_{number}"),
        _ => return None,
    };
    if matches!(
        reason.as_str(),
        "BLOCK_REASON_UNSPECIFIED" | "BLOCKED_REASON_UNSPECIFIED"
    ) {
        return None;
    }
    let spelled = |value: Option<&Value>| match value {
        Some(Value::String(name)) => name.clone(),
        Some(other) => other.to_string(),
        None => "<unset>".to_owned(),
    };
    let ratings = feedback.arr("safetyRatings").iter();
    let ratings = ratings.map(|rating| {
        format!(
            "{}={}",
            spelled(rating.get("category")),
            spelled(rating.get("probability"))
        )
    });
    let ratings: Vec<String> = ratings.collect();
    let ratings = match ratings.is_empty() {
        true => String::new(),
        false => format!(", safety_ratings=[{}]", ratings.join(", ")),
    };
    let message = format!("Gemini blocked the prompt: block_reason={reason}{ratings}");
    let error = crate::provider_response::ProviderResponseError::without_status(message)
        .with_code(Some(reason.clone()));
    Some(ProviderError::ProviderResponse(match reason.as_str() {
        "SAFETY" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "IMAGE_SAFETY" | "MODEL_ARMOR"
        | "JAILBREAK" => error.with_refusal(true),
        _ => error.with_transient(Some(true)),
    }))
}

/// Map a Google `finishReason` in its SCREAMING_SNAKE_CASE wire spelling.
/// `STOP` is a stop (a tool use when the turn holds calls) and `MAX_TOKENS`
/// a length stop. Every other reason, documented or not, is a failure: the
/// content filters as
/// [`ContentFilter`](crate::completion::FinishReason::ContentFilter), the
/// rest as [`Other`](crate::completion::FinishReason::Other) with the
/// reason's name.
pub fn map_google_finish_reason(wire_name: &str) -> crate::completion::FinishReason {
    use crate::completion::FinishReason;
    match wire_name {
        "STOP" => FinishReason::Stop,
        "MAX_TOKENS" => FinishReason::Length,
        "SAFETY"
        | "BLOCKLIST"
        | "PROHIBITED_CONTENT"
        | "SPII"
        | "IMAGE_SAFETY"
        | "IMAGE_PROHIBITED_CONTENT"
        | "MODEL_ARMOR" => FinishReason::ContentFilter,
        other => FinishReason::Other(other.to_owned()),
    }
}

/// A whole `generateContent` reply, as the image and transcription wires
/// read one.
pub(crate) fn classify_reply(body: &str) -> crate::wire::WireEvent<Value> {
    crate::providers::internal::wire::classify_marker_keyed_frame(
        body,
        &["candidates", "promptFeedback", "usageMetadata"],
    )
}

/// Rig's usage for a `usageMetadata` document, read leniently: a count that
/// is absent or not a non-negative integer is unreported, and no other field
/// is read, so usage never fails a reply. Rig's input is the prompt plus the
/// tool-use prompt, its output the candidates plus the thoughts, and its
/// total their sum. A count Gemini leaves out is zero in those sums, as its
/// JSON omits zeros, while one that is present but malformed leaves its sum
/// and the total unreported. The REST, Vertex AI and gRPC wires all read
/// usage here.
pub fn usage_of(usage: &Value) -> crate::completion::Usage {
    if !usage.is_object() {
        return crate::completion::Usage::default();
    }
    let count = |key: &str| usage.get(key).and_then(Value::as_u64);
    let operand = |key: &str| match usage.get(key) {
        None => Some(0),
        Some(value) => value.as_u64(),
    };
    let sum = |a: &str, b: &str| Some(operand(a)?.saturating_add(operand(b)?));
    let input = sum("promptTokenCount", "toolUsePromptTokenCount");
    let output = sum("candidatesTokenCount", "thoughtsTokenCount");
    crate::completion::Usage {
        input_tokens: input,
        output_tokens: output,
        cached_input_tokens: count("cachedContentTokenCount"),
        reasoning_tokens: count("thoughtsTokenCount"),
        tool_use_prompt_tokens: count("toolUsePromptTokenCount"),
        total_tokens: input
            .zip(output)
            .map(|(input, output)| input.saturating_add(output)),
        cache_creation_input_tokens: None,
        ..Default::default()
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod cached_content_conflict_matrix;
#[cfg(test)]
mod cached_content_request_tests;
