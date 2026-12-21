//! Wire payload builders, pre-connect validation, and borrowed frame types for
//! OpenAI GPT Live.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json, value::RawValue};

use super::types::{
    ClientPermissions, ContextChannel, DecisionItem, DecisionItemPart, DecisionItemRole,
    DecisionSource, Delegation, Patch, Permissions, ResponsesBackend, SessionPatch,
    SessionSnapshot, TransportEvent,
};
use crate::completion::{Reasoning, ToolDefinition};
use crate::decision::{DecisionResponse, DecisionSources, Question};
use crate::live::{
    AudioFormat, AudioRoute, ContextFill, HistoryItem, LiveError, LiveSetup, LiveUsage, LiveWire,
    OptObj, OptStr, OptU64, SetupError, VoiceId, contains_token, extra_overrides, merged,
    validate_extra_object, validate_named_voice, validate_tool_object_schema,
};
use crate::message::{ToolChoice, ToolName};
use crate::providers::internal::{object, set_fields};
use crate::providers::openai::decisions::{
    Members, decode_response, encode_question, validate_questions,
};
use crate::providers::openai::encode_audio_format;
use crate::providers::openai::realtime::{ParsedProviderError, ResponseItem, parse_provider_error};
use crate::providers::openai::responses_api::ResponsesToolDefinition;
use crate::providers::openai::wire::Route;

/// Internal GPT Live–specific session configuration attached to [`super::GptLive`].
#[derive(Clone, Debug, Default)]
pub(super) struct GptConfig {
    pub(super) delegation: Arc<Delegation>,
    pub(super) decision_source_limit: usize,
    pub(super) legacy: bool,
    pub(super) client: Option<ClientPermissions>,
    pub(super) store: Option<bool>,
}

impl GptConfig {
    /// Keep the outgoing id spelling separate from the server's `client_event_id` echo.
    pub(super) fn command<'a, T: Serialize>(
        &self,
        id: &'a str,
        body: T,
    ) -> impl Serialize + use<'a, T> {
        #[derive(Serialize)]
        struct Command<'a, T> {
            #[serde(skip_serializing_if = "Option::is_none")]
            event_id: Option<&'a str>,
            #[serde(skip_serializing_if = "Option::is_none")]
            client_event_id: Option<&'a str>,
            #[serde(flatten)]
            body: T,
        }
        Command {
            event_id: (!self.legacy).then_some(id),
            client_event_id: self.legacy.then_some(id),
            body,
        }
    }

    fn responses(&self, settings: Value) -> Value {
        if self.legacy {
            merged(object! {"type":"responses"}, Some(settings))
        } else {
            object! {"type":"responses", "responses":settings}
        }
    }
}

/// Maximum startup history items allowed in one GPT Live setup.
pub(super) const MAX_HISTORY_ITEMS: usize = 128;

/// GPT Live instruction token budget exposed on `LiveLimits`.
pub(super) const MAX_INSTRUCTION_TOKENS: u32 = 16_384;

/// GPT Live single context-append token budget exposed on `LiveLimits`.
pub(super) const MAX_APPEND_TOKENS: u32 = 500;

fn validate_voice(voice: &VoiceId) -> Result<(), SetupError> {
    match voice {
        VoiceId::Named(name) => validate_named_voice(name),
        VoiceId::Custom { id } => validate_custom_voice(id),
    }
}

fn session_audio(voice: Option<&VoiceId>, format: Option<AudioFormat>) -> Option<Value> {
    let output = voice.map(|voice| {
        let voice = match voice {
            VoiceId::Named(name) => Value::String(name.clone()),
            VoiceId::Custom { id } => json!({"id": id}),
        };
        object! {"voice": voice}
    });
    let audio = set_fields([
        ("format", format.map(encode_audio_format)),
        ("output", output),
    ]);
    (!audio.is_empty()).then_some(Value::Object(audio))
}

fn permissions_json(permissions: &Permissions) -> Value {
    match permissions {
        Permissions::All => Value::String("all".to_owned()),
        Permissions::Only(events) => json!(events),
    }
}

fn validate_permissions(field: &'static str, permissions: &Permissions) -> Result<(), SetupError> {
    if let Permissions::Only(events) = permissions {
        for event in events {
            if event.trim().is_empty() || event.bytes().any(|b| b.is_ascii_whitespace()) {
                return Err(SetupError::new(
                    field,
                    event,
                    "event permission name must be a non-empty identifier without whitespace",
                ));
            }
        }
    }
    Ok(())
}

fn validate_custom_voice(id: &str) -> Result<(), SetupError> {
    let valid_suffix = id.strip_prefix("voice_").is_some_and(|suffix| {
        !suffix.is_empty()
            && suffix
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    });
    if !valid_suffix {
        return Err(SetupError::new(
            "voice",
            id,
            "custom voice id must start with `voice_` followed by identifier characters",
        ));
    }
    Ok(())
}

/// Validate `setup` and GPT Live config against OpenAI GPT Live's pre-connect rules.
pub(super) fn validate_setup(setup: &LiveSetup, config: &GptConfig) -> Result<(), SetupError> {
    if setup.model.trim().is_empty() {
        return Err(SetupError::new(
            "model",
            &setup.model,
            "model must not be empty",
        ));
    }
    if let Some(voice) = &setup.voice {
        validate_voice(voice)?;
    }
    if let Some(language) = &setup.input_language {
        return Err(SetupError::new(
            "input_language",
            language.as_str(),
            "GPT Live sets no input transcription language at startup",
        ));
    }
    if !setup.tools.is_empty()
        && !matches!(
            config.delegation.as_ref(),
            Delegation::Auto | Delegation::Client
        )
    {
        return Err(SetupError::new(
            "tools",
            setup.tools.len().to_string(),
            "top-level tools require Delegation::Auto or Delegation::Client; place backend tools on ResponsesBackend",
        ));
    }
    for tool in &setup.tools {
        validate_tool_object_schema(tool, "tools", false)?;
    }

    if setup.history.len() > MAX_HISTORY_ITEMS {
        return Err(SetupError::new(
            "history",
            setup.history.len().to_string(),
            format!("at most {MAX_HISTORY_ITEMS} startup history items are supported"),
        ));
    }
    let responses = matches!(config.delegation.as_ref(), Delegation::Responses(_));
    for item in &setup.history {
        match item {
            HistoryItem::Person(_) | HistoryItem::Assistant(_) => {}
            HistoryItem::ToolCall { .. } | HistoryItem::ToolResult { .. } => {
                let invalid = |why| SetupError::new("history", "tool_history", why);
                if !responses {
                    return Err(invalid(
                        "tool call/result history items on GPT Live require Delegation::Responses",
                    ));
                }
                item.validate_tool()?;
            }
            HistoryItem::Backend(value) => {
                let invalid = |why| SetupError::new("history", "backend", why);
                if !responses {
                    return Err(invalid(
                        "backend history items require Delegation::Responses",
                    ));
                }
                let kind = value.get("type").and_then(Value::as_str);
                if kind.is_none_or(|kind| kind.trim().is_empty()) {
                    return Err(invalid(
                        "backend history item must be a JSON object with a non-empty string `type`",
                    ));
                }
            }
        }
    }

    match config.delegation.as_ref() {
        Delegation::Auto | Delegation::None | Delegation::Client => {}
        Delegation::Decisions { model, questions } => {
            if model.trim().is_empty() {
                return Err(SetupError::new(
                    "delegation.model",
                    model,
                    "Decisions delegation model must not be empty",
                ));
            }
            validate_questions(questions).map_err(|(label, err)| {
                SetupError::new("delegation.questions", label, err.to_string())
            })?;
        }
        Delegation::Responses(backend) => validate_responses_backend(backend)?,
    }

    if let Some(ClientPermissions { send, receive }) = &config.client {
        validate_permissions("client.send", send)?;
        validate_permissions("client.receive", receive)?;
    }
    let Some(extra) = validate_extra_object(&setup.extra, "extra")? else {
        return Ok(());
    };
    let why = "must be set through the typed GptLive / LiveSetup field, not `extra`";
    let explicit = !matches!(config.delegation.as_ref(), Delegation::Auto);
    let rules: &[(&[&str], bool)] = &[
        (&["store"], true),
        (&["input"], true),
        (&["client"], true),
        (&["model"], true),
        (&["delegation"], explicit),
        (&["audio", "output", "voice"], setup.voice.is_some()),
    ];
    if let Some(field) = overridden_field(extra, rules) {
        return Err(SetupError::new("extra", &field, format!("`{field}` {why}")));
    }
    Ok(())
}

fn overridden_field(extra: &Map<String, Value>, rules: &[(&[&str], bool)]) -> Option<String> {
    rules.iter().find_map(|&(path, protected)| {
        (protected && extra_overrides(extra, path)).then(|| path.join("."))
    })
}

/// Validate `setup` together with wire-specific transport constraints (`W` and
/// `input_format`).
pub(super) fn validate_setup_for_wire<W: LiveWire>(
    setup: &LiveSetup,
    config: &GptConfig,
    input_format: AudioFormat,
) -> Result<(), SetupError> {
    validate_setup(setup, config)?;
    if W::AUDIO == AudioRoute::Events
        && !super::GptLive::SUPPORTED_INPUT_FORMATS.contains(&input_format)
    {
        return Err(SetupError::new(
            "audio.format",
            format!("{input_format:?}"),
            "GPT Live socket supports PCM 24 kHz, PCM 16 kHz, G.711 mu-law, and G.711 A-law",
        ));
    }
    if config.client.is_some() && W::AUDIO != AudioRoute::Track {
        return Err(SetupError::new(
            "client",
            "data_channel",
            "client data-channel permissions require a WebRTC session",
        ));
    }
    if W::AUDIO == AudioRoute::Events
        && let Some(Value::Object(extra)) = &setup.extra
        && extra_overrides(extra, &["audio", "format"])
    {
        return Err(SetupError::new(
            "extra",
            "audio.format",
            "`audio.format` must be configured through InputTrack, not `extra`",
        ));
    }
    Ok(())
}

fn validate_responses_backend(backend: &ResponsesBackend) -> Result<(), SetupError> {
    if backend.model.trim().is_empty() {
        return Err(SetupError::new(
            "delegation.model",
            &backend.model,
            "Responses delegation model must not be empty",
        ));
    }
    for tool in &backend.tools {
        validate_tool_object_schema(tool, "delegation.tools", false)?;
    }
    if let Some(choice @ ToolChoice::Specific { function_names }) = &backend.tool_choice {
        // Only the empty list can fail encoding. Don't build valid choices during preflight.
        if function_names.is_empty() {
            encode_backend_choice(choice)?;
        }
        if let Some(name) = missing_tool(function_names, &backend.tools) {
            return Err(SetupError::new(
                "delegation.tool_choice",
                name,
                "specific tool_choice names a tool not present in delegation.tools",
            ));
        }
    }
    if let Some(reasoning) = &backend.reasoning {
        backend_effort(reasoning)?;
    }
    if let Some(summary) = &backend.reasoning_summary {
        validate_summary(summary, "delegation.reasoning_summary")?;
    }
    if let Some(extra) = validate_extra_object(&backend.extra, "delegation.extra")? {
        for &protected in ["type", "model"].iter().chain(RESPONSES_FIELDS) {
            if extra.contains_key(protected) {
                return Err(SetupError::new(
                    "delegation.extra",
                    protected,
                    format!(
                        "`{protected}` must be set through the typed ResponsesBackend field, not `extra`"
                    ),
                ));
            }
        }
    }
    Ok(())
}

fn missing_tool<'a>(names: &'a [ToolName], tools: &[ToolDefinition]) -> Option<&'a str> {
    names
        .iter()
        .find(|name| !tools.iter().any(|tool| tool.name == **name))
        .map(ToolName::as_str)
}

fn encode_backend_choice(choice: &ToolChoice) -> Result<Value, SetupError> {
    Route::Responses
        .tool_choice(choice)
        .map_err(|err| SetupError::new("delegation.tool_choice", "invalid", err.to_string()))
}

fn validate_summary(summary: &str, field: &'static str) -> Result<(), SetupError> {
    match summary {
        "auto" | "concise" | "detailed" => Ok(()),
        _ => Err(SetupError::new(
            field,
            summary,
            "reasoning summary must be `auto`, `concise`, or `detailed`",
        )),
    }
}

fn backend_effort(reasoning: &Reasoning) -> Result<&'static str, SetupError> {
    encode_reasoning_effort(reasoning)
        .map_err(|msg| SetupError::new("delegation.reasoning", "budget", msg))
}

fn encode_reasoning_effort(reasoning: &Reasoning) -> Result<&'static str, &'static str> {
    match reasoning {
        Reasoning::Off => Ok("none"),
        Reasoning::Effort(effort) => Ok(effort.as_str()),
        Reasoning::Budget { .. } => {
            Err("Responses backend takes a reasoning effort level, not a token budget")
        }
    }
}

fn encode_backend_tools(
    tools: &[ToolDefinition],
    field: &'static str,
) -> Result<Vec<Value>, SetupError> {
    tools
        .iter()
        .map(|tool| {
            serde_json::to_value(ResponsesToolDefinition::from(tool.clone()))
                .map_err(|err| SetupError::new(field, tool.name.as_str(), err.to_string()))
        })
        .collect()
}

fn reasoning(effort: Option<Value>, summary: Option<Value>) -> Option<Value> {
    match (effort, summary) {
        (None, None) => None,
        (Some(Value::Null), Some(Value::Null)) => Some(Value::Null),
        (effort, summary) => Some(Value::Object(set_fields([
            ("effort", effort),
            ("summary", summary),
        ]))),
    }
}

fn delegation_fields(
    [
        instructions,
        tools,
        tool_choice,
        parallel_tool_calls,
        max_output_tokens,
        service_tier,
        effort,
        summary,
        verbosity,
    ]: [Option<Value>; 9],
) -> Map<String, Value> {
    set_fields([
        ("instructions", instructions),
        ("tools", tools),
        ("tool_choice", tool_choice),
        ("parallel_tool_calls", parallel_tool_calls),
        ("max_output_tokens", max_output_tokens),
        ("service_tier", service_tier),
        ("reasoning", reasoning(effort, summary)),
        ("text", verbosity.map(|v| object! {"verbosity": v})),
    ])
}

fn encode_responses_backend(backend: &ResponsesBackend) -> Result<Value, SetupError> {
    let mut fields = set_fields([("model", Some(backend.model.clone().into()))]);
    fields.extend(delegation_fields([
        backend.instructions.clone().map(Value::String),
        (!backend.tools.is_empty())
            .then(|| encode_backend_tools(&backend.tools, "delegation.tools"))
            .transpose()?
            .map(Value::Array),
        backend
            .tool_choice
            .as_ref()
            .map(encode_backend_choice)
            .transpose()?,
        backend.parallel_tool_calls.map(Value::Bool),
        backend.max_output_tokens.map(|n| n.get().into()),
        backend.service_tier.map(|tier| tier.as_str().into()),
        backend
            .reasoning
            .as_ref()
            .map(backend_effort)
            .transpose()?
            .map(Value::from),
        backend.reasoning_summary.clone().map(Value::String),
        backend.verbosity.map(|v| v.as_str().into()),
    ]));
    Ok(merged(Value::Object(fields), backend.extra.clone()))
}

fn encode_delegation(setup: &LiveSetup, config: &GptConfig) -> Result<Option<Value>, SetupError> {
    match config.delegation.as_ref() {
        Delegation::Auto => Ok((!setup.tools.is_empty()).then(|| json!({"type": "client"}))),
        Delegation::None => Ok(None),
        Delegation::Client => Ok(Some(json!({"type": "client"}))),
        Delegation::Decisions { model, questions } => {
            let mut encoded = Vec::with_capacity(questions.len());
            for question in questions {
                let q = encode_question(question.clone()).map_err(|err| {
                    SetupError::new("delegation.questions", "invalid", err.to_string())
                })?;
                encoded.push(q);
            }
            let settings = object! {"model": model.as_str(), "questions": Value::Array(encoded)};
            Ok(Some(if config.legacy {
                merged(object! {"type":"decisions"}, Some(settings))
            } else {
                object! {"type":"decisions", "decisions":settings}
            }))
        }
        Delegation::Responses(backend) => {
            Ok(Some(config.responses(encode_responses_backend(backend)?)))
        }
    }
}

/// Build the pure startup `session` payload for `setup` on wire `W` without
/// conversation history.
///
/// Used identically by [`super::GptLive::startup`], [`super::GptLive::into_call`],
/// and [`start_with_history`].
pub(super) fn startup_session<W: LiveWire>(
    setup: &LiveSetup,
    config: &GptConfig,
    input_format: AudioFormat,
) -> Result<Value, SetupError> {
    validate_setup_for_wire::<W>(setup, config, input_format)?;
    // A track's codec is its offer's: the format is named only where audio is in the events.
    let format = (W::AUDIO == AudioRoute::Events).then_some(input_format);
    let session = set_fields([
        ("model", Some(setup.model.clone().into())),
        ("instructions", Some(setup.instructions.clone().into())),
        ("store", Some(config.store.unwrap_or(false).into())),
        ("audio", session_audio(setup.voice.as_ref(), format)),
        ("delegation", encode_delegation(setup, config)?),
        (
            "client",
            config.client.as_ref().map(|perms| {
                object! {
                    "data_channel": object! {
                        "allowed_client_events": permissions_json(&perms.send),
                        "allowed_server_events": permissions_json(&perms.receive),
                    }
                }
            }),
        ),
    ]);
    Ok(merged(Value::Object(session), setup.extra.clone()))
}

/// Build the startup `session` payload with frontend `history` placed in
/// `session.input`, plus any backend history items to queue via
/// `response.item.create` once the session starts.
pub(super) fn start_with_history<W: LiveWire>(
    setup: LiveSetup,
    config: &GptConfig,
    input_format: AudioFormat,
) -> Result<(Value, Vec<Value>), SetupError> {
    let mut session = startup_session::<W>(&setup, config, input_format)?;
    let encode = |v: &Value| serde_json::to_string(v).unwrap_or_else(|_| "{}".to_owned());
    let mut frontend = Vec::new();
    let mut backend = Vec::new();
    for item in setup.history {
        match item {
            HistoryItem::Person(text) => frontend.push(message(DecisionItemRole::User, text)),
            HistoryItem::Assistant(text) => {
                frontend.push(message(DecisionItemRole::Assistant, text))
            }
            HistoryItem::ToolCall {
                id,
                name,
                arguments,
            } => backend.push(object! {
                "type": "function_call",
                "call_id": id,
                "name": name,
                "arguments": encode(&arguments),
            }),
            HistoryItem::ToolResult { id, output, .. } => backend.push(object! {
                "type": "function_call_output",
                "call_id": id,
                "output": match output {
                    Value::String(s) => s,
                    other => encode(&other),
                },
            }),
            HistoryItem::Backend(value) => backend.push(value),
        }
    }
    if !frontend.is_empty()
        && let Some(obj) = session.as_object_mut()
    {
        obj.insert("input".to_owned(), Value::Array(frontend));
    }
    Ok((session, backend))
}

fn text_part(role: DecisionItemRole, text: String) -> Value {
    match role {
        DecisionItemRole::System | DecisionItemRole::User => Route::Responses.text_part(text),
        DecisionItemRole::Assistant => object! {"type": "output_text", "text": text},
    }
}

fn message(role: DecisionItemRole, text: String) -> Value {
    object! {"type": "message", "role": role.as_str(), "content": vec![text_part(role, text)]}
}

// An invalid outer echo must not look absent and allow a nested id to win.
fn present_echo<'de, D: serde::Deserializer<'de>>(d: D) -> Result<OptStr<'de>, D::Error> {
    let id = OptStr::deserialize(d)?;
    Ok(OptStr(Some(id.0.unwrap_or_default())))
}

#[derive(Default, Deserialize)]
#[serde(default)]
pub(super) struct GptLiveFrame<'a> {
    #[serde(rename = "type", borrow)]
    pub(super) kind: OptStr<'a>,
    pub(super) event_id: OptStr<'a>,
    #[serde(deserialize_with = "present_echo")]
    pub(super) client_event_id: OptStr<'a>,
    pub(super) delta: OptStr<'a>,
    pub(super) reason: OptStr<'a>,
    pub(super) item_id: OptStr<'a>,
    pub(super) response_id: OptStr<'a>,
    pub(super) delegation_id: OptStr<'a>,
    pub(super) call_id: OptStr<'a>,
    pub(super) digit: OptStr<'a>,
    pub(super) digits: OptStr<'a>,
    pub(super) duration_ms: OptU64,
    pub(super) code: OptStr<'a>,
    pub(super) message: OptStr<'a>,
    pub(super) start_ms: OptU64,
    pub(super) end_ms: OptU64,
    pub(super) session: Option<&'a RawValue>,
    pub(super) delegation: OptObj<GptLiveDelegation<'a>>,
    pub(super) item: OptObj<GptLiveId<'a>>,
    pub(super) response: OptObj<GptLiveId<'a>>,
    pub(super) event: Option<&'a RawValue>,
    pub(super) usage: Option<&'a RawValue>,
    pub(super) context_window: Option<&'a RawValue>,
    pub(super) error: Option<&'a RawValue>,
}

impl GptLiveFrame<'_> {
    pub(super) fn error_echo<'a>(
        &'a self,
        nested: Option<&'a str>,
        legacy_id: Option<&'a str>,
    ) -> Option<&'a str> {
        if let Some(raw) = self.error {
            let error = serde_json::from_str::<Members<&RawValue>>(raw.get()).ok()?;
            if repeated(&error, &["client_event_id", "event_id"])
                || (nested.is_none() && field(&error, "client_event_id").is_some())
            {
                return None;
            }
        }
        let mut ids = [self.client_event_id.as_option(), nested, legacy_id]
            .into_iter()
            .flatten();
        let first = ids.next()?;
        ids.all(|id| id == first).then_some(first)
    }
}

#[derive(Default, Deserialize)]
#[serde(default)]
pub(super) struct GptLiveSession<'a> {
    #[serde(borrow)]
    pub(super) id: OptStr<'a>,
    pub(super) model: OptStr<'a>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
pub(super) struct GptLiveDelegation<'a> {
    #[serde(borrow)]
    pub(super) id: OptStr<'a>,
    pub(super) target: OptStr<'a>,
    pub(super) response_id: OptStr<'a>,
}

#[derive(Deserialize)]
pub(super) struct GptLiveId<'a> {
    #[serde(default, borrow)]
    pub(super) id: OptStr<'a>,
}

#[derive(Serialize)]
#[serde(tag = "type", rename = "response.item.create")]
pub(super) struct ItemCreate<'a> {
    pub(super) item: ResponseItem<'a>,
}

#[derive(Serialize)]
pub(super) struct ContextAppend<'a> {
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    // Legacy routes omit this field for unaddressed non-commentary appends.
    pub(super) delegation_id: Option<Option<&'a str>>,
    pub(super) content: &'a str,
}

#[derive(Serialize)]
#[serde(tag = "type", rename = "decision.item.delete")]
pub(super) struct DecisionItemDelete<'a> {
    pub(super) item_id: &'a str,
}

/// Decode a `transport.*` event from a [`GptLiveFrame`].
pub(super) fn decode_transport_event(event: &GptLiveFrame<'_>) -> Option<TransportEvent> {
    let call_id = || super::nonempty(event.call_id.as_option());
    let digit = || {
        event
            .digit
            .as_option()
            .unwrap_or(event.digits.as_str())
            .to_owned()
    };
    let duration_ms = event.duration_ms.0;
    match event.kind.as_str() {
        "transport.ringing" => Some(TransportEvent::Ringing { call_id: call_id() }),
        "transport.answered" => Some(TransportEvent::Answered { call_id: call_id() }),
        "transport.dtmf.received" => Some(TransportEvent::DtmfReceived {
            digit: digit(),
            duration_ms,
        }),
        "transport.dtmf.send" => Some(TransportEvent::DtmfSend {
            digit: digit(),
            duration_ms,
        }),
        "transport.failed" => {
            let nested = parse_provider_error(event.error);
            let code = nested
                .code
                .or_else(|| super::nonempty(event.code.as_option()));
            let message = if nested.message.is_empty() {
                event.message.as_str().to_owned()
            } else {
                nested.message
            };
            Some(TransportEvent::Failed { code, message })
        }
        _ => None,
    }
}

#[derive(Serialize)]
pub(super) struct SimpleCommand {
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
}

/// Wire event type name for a [`ContextChannel`] append on GPT Live.
pub(super) const fn context_channel_event(channel: ContextChannel) -> &'static str {
    match channel {
        ContextChannel::Instructions => "session.instructions.append",
        ContextChannel::Thinking => "session.thinking.append",
        ContextChannel::Commentary => "session.commentary.append",
    }
}

/// Encode a [`DecisionItem`] as a `decision.item.create` wire payload.
pub(super) fn encode_decision_item(item: DecisionItem) -> Result<Value, LiveError> {
    let invalid =
        |value, why| LiveError::Invalid(SetupError::new("decision_item.content", value, why));
    if item.content.is_empty() {
        return Err(invalid(
            "[]",
            "decision item must contain at least one content part",
        ));
    }
    let mut parts = Vec::with_capacity(item.content.len());
    for part in item.content {
        parts.push(match part {
            DecisionItemPart::Text(text) => text_part(item.role, text),
            DecisionItemPart::Image { url, detail } => {
                if item.role == DecisionItemRole::Assistant {
                    return Err(invalid(
                        "assistant+image",
                        "assistant decision items support text parts only",
                    ));
                }
                if url.trim().is_empty() {
                    return Err(SetupError::new(
                        "decision_item.image_url",
                        "<empty>",
                        "decision item image url must not be empty",
                    )
                    .into());
                }
                Value::Object(set_fields([
                    ("type", Some("input_image".into())),
                    ("image_url", Some(url.into())),
                    ("detail", detail.map(|d| d.as_str().into())),
                ]))
            }
        });
    }
    Ok(object! {
        "type": "decision.item.create",
        "item": object! {
            "type": "message",
            "role": item.role.as_str(),
            "content": Value::Array(parts),
        },
    })
}

const RESPONSES_FIELDS: &[&str] = &[
    "instructions",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "max_output_tokens",
    "service_tier",
    "reasoning",
    "text",
];

pub(super) fn json_value_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "bool",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn patch_object<'a>(
    value: &'a Value,
    field: &'static str,
    why: &str,
) -> Result<&'a Map<String, Value>, SetupError> {
    value
        .as_object()
        .ok_or_else(|| SetupError::new(field, json_value_kind(value), why))
}

impl<T> Patch<T> {
    fn encode(
        &self,
        set: impl FnOnce(&T) -> Result<Value, LiveError>,
    ) -> Result<Option<Value>, LiveError> {
        match self {
            Self::Set(value) => set(value).map(Some),
            Self::Clear => Ok(Some(Value::Null)),
            Self::Keep => Ok(None),
        }
    }
}

// Explicit settings, the type tag and both possible payloads must agree.
// An attachment need not know the delegation chosen by another connection.
fn validate_update_mode(
    config: &GptConfig,
    patch: &SessionPatch,
    typed: bool,
) -> Result<(), LiveError> {
    let known = match config.delegation.as_ref() {
        Delegation::Client => Some("client"),
        Delegation::Responses(_) => Some("responses"),
        Delegation::Decisions { .. } => Some("decisions"),
        Delegation::Auto | Delegation::None => None,
    };
    let extra = patch.extra.as_ref().and_then(|v| v.get("delegation"));
    let get = |key: &str| extra.and_then(|d| d.get(key));
    let mut modes = [
        known,
        get("type").map(|v| v.as_str().unwrap_or_default()),
        (typed || get("responses").is_some()).then_some("responses"),
        get("decisions").map(|_| "decisions"),
    ]
    .into_iter()
    .flatten();
    if let Some(first) = modes.next()
        && (first.trim().is_empty() || modes.any(|mode| mode != first))
    {
        return Err(SetupError::new(
            "session_update.delegation",
            "type",
            "an update cannot change or mix delegation modes",
        )
        .into());
    }
    Ok(())
}

/// Encode a [`SessionPatch`] into the `session` object of a `session.update`
/// frame, preserving the tri-state distinction between `Patch::Keep` (omitted),
/// `Patch::Clear` (`null`), and `Patch::Set` (encoded value).
pub(super) fn encode_session_patch(
    config: &GptConfig,
    patch: &SessionPatch,
) -> Result<Value, LiveError> {
    if let Some(voice) = &patch.voice {
        validate_voice(voice)?;
    }
    if let Some(extra) = &patch.extra {
        let field = "session_update.extra";
        let extra = patch_object(extra, field, "session update extra must be a JSON object")?;
        let rules: &[(&[&str], bool)] = &[
            (&["instructions"], patch.session_instructions.is_some()),
            (&["audio", "output", "voice"], patch.voice.is_some()),
        ];
        if let Some(path) = overridden_field(extra, rules) {
            let why = "session update extra cannot set or replace a typed session patch field";
            return Err(SetupError::new(field, path, why).into());
        }
        if !config.legacy
            && [
                "model",
                "instructions",
                "input",
                "audio",
                "store",
                "speech_eagerness",
                "client",
            ]
            .iter()
            .any(|key| extra.contains_key(*key))
        {
            return Err(LiveError::Unsupported(
                "GPT Live frontend settings are immutable",
            ));
        }
        if let Some(delegation) = extra.get("delegation") {
            let field = "session_update.extra.delegation";
            let why = "session update extra.delegation must be a JSON object";
            let obj = patch_object(delegation, field, why)?;
            if let Some(decisions) = obj.get("decisions") {
                patch_object(
                    decisions,
                    "session_update.extra.delegation.decisions",
                    "Decisions settings must be a JSON object",
                )?;
            }
            let responses = obj
                .get("responses")
                .map(|v| {
                    patch_object(
                        v,
                        "session_update.extra.delegation.responses",
                        "Responses settings must be a JSON object",
                    )
                })
                .transpose()?;
            for &key in RESPONSES_FIELDS {
                if obj.contains_key(key) || responses.is_some_and(|r| r.contains_key(key)) {
                    let why = "session update extra cannot override typed delegation patch fields";
                    return Err(SetupError::new(field, key, why).into());
                }
            }
        }
    }
    if !config.legacy && (patch.voice.is_some() || patch.session_instructions.is_some()) {
        return Err(LiveError::Unsupported(
            "GPT Live frontend settings are immutable",
        ));
    }

    let tools = patch.tools.encode(|tools| {
        for tool in tools {
            validate_tool_object_schema(tool, "tools", false)?;
        }
        let tools = encode_backend_tools(tools, "session_update.tools")?;
        Ok(Value::Array(tools))
    })?;
    let choice = patch.tool_choice.encode(|choice| {
        let field = "session_update.tool_choice";
        if let ToolChoice::Specific { function_names } = choice {
            match &patch.tools {
                Patch::Keep => {}
                Patch::Clear => {
                    let why = "specific tool_choice cannot be set when tools are cleared";
                    return Err(SetupError::new(field, "specific", why).into());
                }
                Patch::Set(tools) => {
                    if let Some(name) = missing_tool(function_names, tools) {
                        let why =
                            "specific tool_choice names a tool absent from session update tools";
                        return Err(SetupError::new(field, name, why).into());
                    }
                }
            }
        }
        Route::Responses
            .tool_choice(choice)
            .map_err(|err| SetupError::new(field, format!("{choice:?}"), err.to_string()).into())
    })?;
    if !config.legacy
        && (matches!(patch.tools, Patch::Clear) || matches!(patch.tool_choice, Patch::Clear))
    {
        return Err(LiveError::Unsupported(
            "GPT Live tools and tool_choice cannot be null; set an explicit list or choice",
        ));
    }
    let obj = delegation_fields([
        patch.instructions.encode(|s| Ok(s.clone().into()))?,
        tools,
        choice,
        patch.parallel_tool_calls.encode(|&p| Ok(p.into()))?,
        patch.max_output_tokens.encode(|n| Ok(n.get().into()))?,
        patch.service_tier.encode(|t| Ok(t.as_str().into()))?,
        patch.reasoning.encode(|r| {
            encode_reasoning_effort(r)
                .map(Value::from)
                .map_err(LiveError::Unsupported)
        })?,
        patch.reasoning_summary.encode(|s| {
            validate_summary(s, "session_update.reasoning_summary")?;
            Ok(s.clone().into())
        })?,
        patch.verbosity.encode(|v| Ok(v.as_str().into()))?,
    ]);
    if !config.legacy {
        validate_update_mode(config, patch, !obj.is_empty())?;
    }
    let delegation = if obj.is_empty() {
        None
    } else if config.legacy {
        Some(Value::Object(obj))
    } else {
        Some(config.responses(Value::Object(obj)))
    };
    let session = set_fields([
        ("delegation", delegation),
        (
            "instructions",
            patch.session_instructions.clone().map(Value::String),
        ),
        ("audio", session_audio(patch.voice.as_ref(), None)),
    ]);
    Ok(merged(Value::Object(session), patch.extra.clone()))
}

fn raw_object(raw: &RawValue) -> Option<Map<String, Value>> {
    match serde_json::from_str(raw.get()).ok()? {
        Value::Object(obj) => Some(obj),
        _ => None,
    }
}

/// Decode a `session` raw JSON object into a [`SessionSnapshot`], preserving
/// any unmapped fields in `extra`.
pub(super) fn decode_session_snapshot(raw: &RawValue) -> Option<SessionSnapshot> {
    let obj = raw_object(raw)?;
    let mut snapshot = SessionSnapshot::default();
    // The canonical spelling wins. Keep the shadowed or malformed value in extra.
    let muted = if obj.get("muted").is_some_and(Value::is_boolean) {
        "muted"
    } else {
        "input_audio_muted"
    };
    for (key, value) in obj {
        match (key.as_str(), value) {
            ("id", Value::String(s)) => snapshot.id = Some(s),
            ("model", Value::String(s)) => snapshot.model = Some(s),
            ("instructions", Value::String(s)) => snapshot.instructions = Some(s),
            ("status", Value::String(s)) => snapshot.status = Some(s),
            (k, Value::Bool(b)) if k == muted => snapshot.muted = Some(b),
            (_, other) => {
                snapshot.extra.insert(key, other);
            }
        }
    }
    snapshot.voice = snapshot
        .extra
        .get("audio")
        .and_then(|audio| audio.pointer("/output/voice"))
        .and_then(|voice| match voice {
            Value::String(name) => Some(VoiceId::Named(name.clone())),
            Value::Object(custom) => custom
                .get("id")
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty())
                .map(VoiceId::custom),
            _ => None,
        });
    Some(snapshot)
}

/// Decode `session.usage.updated` fields into [`LiveUsage`] and optional
/// [`ContextFill`], keeping absent counters as `None` and enforcing `0.0..=1.0`
/// on context ratios without dropping valid counters on malformed siblings.
pub(super) fn decode_usage_event(
    raw_usage: Option<&RawValue>,
    raw_context: Option<&RawValue>,
) -> Option<(LiveUsage, Option<ContextFill>)> {
    let usage = raw_usage.and_then(|raw| {
        let obj = raw_object(raw)?;
        let flat = |key: &str| obj.get(key).and_then(Value::as_u64);
        let count = |details: Option<&Map<String, Value>>, key: &str, fallback: &str| {
            let detail = details.and_then(|d| d.get(key)).and_then(Value::as_u64);
            detail.or_else(|| flat(fallback))
        };
        let details = |key: &str, alias: &str| {
            obj.get(key)
                .or_else(|| obj.get(alias))
                .and_then(Value::as_object)
        };
        let input = details("input_token_details", "input_tokens_details");
        let output = details("output_token_details", "output_tokens_details");
        Some(LiveUsage {
            input_tokens: flat("input_tokens"),
            output_tokens: flat("output_tokens"),
            input_text_tokens: count(input, "text_tokens", "input_text_tokens"),
            input_audio_tokens: count(input, "audio_tokens", "input_audio_tokens"),
            input_cached_tokens: count(input, "cached_tokens", "cached_input_tokens")
                .or_else(|| flat("input_cached_tokens")),
            output_text_tokens: count(output, "text_tokens", "output_text_tokens"),
            output_audio_tokens: count(output, "audio_tokens", "output_audio_tokens"),
        })
    });

    let context = raw_context.and_then(|raw| {
        let obj = raw_object(raw)?;
        let ratio = obj
            .get("usage_ratio")
            .or_else(|| obj.get("ratio"))
            .and_then(Value::as_f64)
            .filter(|r| r.is_finite() && (0.0..=1.0).contains(r))?;
        Some(ContextFill { ratio })
    });

    (usage.is_some() || context.is_some()).then(|| (usage.unwrap_or_default(), context))
}

/// A trigger describes why a decision ran, not which evaluation finished.
#[derive(Default)]
pub(super) struct DecisionId {
    pub(super) delegation: Option<String>,
    pub(super) event: Option<String>,
}

/// Decoded outcome of a `decision.event` or `decision.completed` frame.
pub(super) enum DecodedDecision {
    Completed {
        id: DecisionId,
        trigger: Option<String>,
        source: Option<DecisionSource>,
        decision: DecisionResponse,
    },
    Failed {
        id: DecisionId,
        // Only local decode failures lack a provider code.
        error: ParsedProviderError,
    },
    Ignore,
}

// A generic frame can reject an unused backend field such as a shadowed
// `response`. Only a unique decision tag may defer to the decision decoder.
pub(super) fn decision_route(frame: &str) -> Option<GptLiveFrame<'_>> {
    #[derive(Deserialize)]
    struct Tag<'a> {
        #[serde(rename = "type", borrow)]
        kind: OptStr<'a>,
    }
    let Tag { kind } = serde_json::from_str(frame).ok()?;
    match kind.as_str() {
        "decision.event" | "decision.completed" | "decision.failed" => Some(GptLiveFrame {
            kind,
            ..Default::default()
        }),
        _ => None,
    }
}

// Keep all members until the event kind determines which keys matter. Raw
// payloads preserve repeated distribution members for the Decisions decoder.
fn repeated(obj: &Members<&RawValue>, keys: &[&str]) -> bool {
    keys.iter().any(|&key| {
        let mut matches = obj.0.iter().filter(|(name, _)| name == key);
        matches.nth(1).is_some()
    })
}

fn field<'a>(obj: &Members<&'a RawValue>, key: &str) -> Option<&'a RawValue> {
    obj.0
        .iter()
        .rev()
        .find_map(|(k, v)| (k == key).then_some(*v))
}

fn raw_string(value: &RawValue) -> Option<String> {
    serde_json::from_str(value.get()).ok()
}

fn non_empty_str(obj: &Members<&RawValue>, key: &str) -> Option<String> {
    raw_string(field(obj, key)?).filter(|s| !s.is_empty())
}

const SOURCE_FIELDS: &[&str] = &[
    "source",
    "source_type",
    "source_event",
    "source_event_type",
    "source_event_id",
];

fn decode_decision_source(
    outer: &Members<&RawValue>,
    inner: Option<&Members<&RawValue>>,
) -> Option<DecisionSource> {
    if repeated(outer, SOURCE_FIELDS) || inner.is_some_and(|obj| repeated(obj, SOURCE_FIELDS)) {
        return None;
    }
    let lookup = |key: &str| field(outer, key).or_else(|| field(inner?, key));
    let source = lookup("source");
    if let Some(src) = source.and_then(|s| serde_json::from_str::<Members<&RawValue>>(s.get()).ok())
    {
        if repeated(&src, &["type", "event", "event_id"]) {
            return None;
        }
        let kind = non_empty_str(&src, "type")?;
        let event = non_empty_str(&src, "event").or_else(|| non_empty_str(&src, "event_id"));
        return classify_decision_source(kind, event);
    }
    let kind = lookup("source_event_type")
        .or_else(|| lookup("source_type"))
        .or(source)
        .and_then(raw_string)?;
    let event = lookup("source_event_id")
        .or_else(|| lookup("source_event"))
        .or_else(|| lookup("event_id"))
        .and_then(raw_string)
        .filter(|s| !s.is_empty());
    classify_decision_source(kind, event)
}

fn classify_decision_source(kind: String, event: Option<String>) -> Option<DecisionSource> {
    let lower = kind.to_ascii_lowercase();
    let event = event.unwrap_or(kind);
    if lower == "input" || lower.starts_with("input_") || lower.contains("input_transcript") {
        Some(DecisionSource::InputTranscript { event })
    } else if lower == "output"
        || lower.starts_with("output_")
        || lower.contains("output_transcript")
    {
        Some(DecisionSource::OutputTranscript { event })
    } else {
        None
    }
}

fn decode_decision_failure(id: DecisionId, obj: &Members<&RawValue>) -> DecodedDecision {
    let invalid = |id| DecodedDecision::decode_error(id, "ambiguous decision failure");
    if repeated(obj, &["error"]) {
        return invalid(id);
    }
    let error =
        field(obj, "error").and_then(|e| serde_json::from_str::<Members<&RawValue>>(e.get()).ok());
    let diagnostic = |key| {
        for level in error.iter().chain(std::iter::once(obj)) {
            if repeated(level, &[key]) {
                return Err(());
            }
            if let Some(value) = non_empty_str(level, key) {
                return Ok(Some(value));
            }
        }
        Ok(None)
    };
    let [Ok(code), Ok(message), Ok(param)] = ["code", "message", "param"].map(diagnostic) else {
        return invalid(id);
    };
    DecodedDecision::Failed {
        id,
        error: ParsedProviderError {
            code: code.or_else(|| Some("decision_failed".to_owned())),
            message: message.unwrap_or_else(|| "decision failed".to_owned()),
            param,
            ..Default::default()
        },
    }
}

impl DecodedDecision {
    fn decode_error(id: DecisionId, error: impl ToString) -> Self {
        Self::Failed {
            id,
            error: ParsedProviderError {
                message: error.to_string(),
                ..Default::default()
            },
        }
    }
}

/// Decode a `decision.event`, `decision.completed`, or `decision.failed` frame
/// into a [`DecodedDecision`], reusing OpenAI's HTTP [`decode_response`] parser.
///
/// Total: a malformed terminal decision payload yields [`DecodedDecision::Failed`]
/// instead of returning an error that would terminate the live session, and
/// explicit non-terminal sub-events (such as `decision.created`) are ignored.
pub(super) fn decode_decision_frame<'a>(
    kind: &str,
    frame: &str,
    limit: usize,
    questions: impl FnOnce(&str) -> Option<&'a [Question]>,
) -> DecodedDecision {
    let invalid = || DecodedDecision::decode_error(DecisionId::default(), "invalid decision event");
    let Ok(outer) = serde_json::from_str::<Members<&RawValue>>(frame) else {
        return invalid();
    };
    if repeated(&outer, &["event", "type", "delegation_id", "event_id"]) {
        return invalid();
    }
    let event = field(&outer, "event")
        .map(RawValue::get)
        .filter(|s| s.starts_with('{'));
    let Ok(inner) = event
        .map(serde_json::from_str::<Members<&RawValue>>)
        .transpose()
    else {
        return invalid();
    };
    let inner = inner.as_ref();
    let delegation = non_empty_str(&outer, "delegation_id");
    // An explicit outer refusal can stand alone without an inner replay key.
    let ambiguous_event = inner.is_some_and(|obj| repeated(obj, &["event_id"]));
    if inner.is_some_and(|obj| repeated(obj, &["delegation_id"]))
        || (ambiguous_event && (kind != "decision.failed" || delegation.is_none()))
    {
        return invalid();
    }
    let nested = |key| non_empty_str(inner?, key);
    let name = nested("delegation_id");
    if delegation.is_some() && name.is_some() && delegation != name {
        return DecodedDecision::Ignore;
    }
    let id = DecisionId {
        delegation: delegation.or(name),
        event: if ambiguous_event {
            non_empty_str(&outer, "event_id")
        } else {
            nested("event_id").or_else(|| non_empty_str(&outer, "event_id"))
        },
    };
    if kind == "decision.failed" {
        return decode_decision_failure(id, &outer);
    }
    let (body, raw, completed) = if let Some((event, inner)) = event.zip(inner) {
        if repeated(inner, &["type"]) {
            return invalid();
        }
        let kind = field(inner, "type").map_or(Some(String::new()), raw_string);
        match kind.as_deref() {
            Some("decision.failed" | "error") => return decode_decision_failure(id, inner),
            Some("decision.completed") => (inner, event, true),
            Some("") => (inner, event, false),
            // Explicitly typed non-terminal sub-events are ignored even with placeholder fields.
            _ => return DecodedDecision::Ignore,
        }
    } else {
        (&outer, frame, kind == "decision.completed")
    };
    let wrapper = if field(body, "decision").is_some() {
        "decision"
    } else {
        "response"
    };
    if repeated(body, &[wrapper]) {
        return DecodedDecision::decode_error(id, "ambiguous decision payload");
    }
    let payload = field(body, wrapper)
        .map(RawValue::get)
        .filter(|s| s.starts_with('{'));
    if payload.is_none() && field(body, "answers").is_none() && !completed {
        return DecodedDecision::Ignore;
    }
    let selected = payload.unwrap_or(raw).as_bytes();
    match decode_response(selected).and_then(|reply| {
        reply.checked(
            id.delegation.as_deref().and_then(questions),
            DecisionSources::live(selected, limit),
        )
    }) {
        Ok(mut decision) => {
            if payload.is_none() {
                strip_decision_envelope(&mut decision.extra);
            }
            DecodedDecision::Completed {
                id,
                trigger: non_empty_str(&outer, "trigger_id")
                    .or_else(|| non_empty_str(&outer, "trigger"))
                    .or_else(|| nested("trigger_id"))
                    .or_else(|| nested("trigger")),
                source: decode_decision_source(&outer, inner),
                decision,
            }
        }
        Err(err) => DecodedDecision::decode_error(id, err),
    }
}

fn strip_decision_envelope(obj: &mut BTreeMap<String, Value>) {
    for key in [
        "decision",
        "response",
        "type",
        "event",
        "event_id",
        "client_event_id",
        "delegation_id",
        "trigger_id",
        "trigger",
    ]
    .into_iter()
    .chain(SOURCE_FIELDS.iter().copied())
    {
        obj.remove(key);
    }
}

pub(super) const SIZE_CODES: [&str; 2] = ["context_length_exceeded", "string_above_max_length"];

/// Only explicit size evidence justifies replacing the provider's diagnostic.
pub(super) fn is_size_refusal(code: Option<&str>, message: &str) -> bool {
    if code != Some("invalid_value") {
        return code.is_some_and(|code| SIZE_CODES.contains(&code));
    }
    let lower = message.to_ascii_lowercase();
    let mentions = |phrase: &str| contains_token(&lower, phrase);
    // Throughput and minimums can also name a token limit.
    let other_limits = [
        "rate limit",
        "rate-limit",
        "rate_limit",
        "per second",
        "per minute",
        "per hour",
        "per day",
        "minimum length",
    ];
    if other_limits.into_iter().any(mentions) {
        return false;
    }
    let phrases = [
        "too long",
        "max length",
        "max_length",
        "token limit",
        "length limit",
        "character limit",
        "byte limit",
    ];
    if phrases.into_iter().any(mentions) {
        return true;
    }
    let mut words = lower.split_whitespace();
    while let Some(word) = words.next() {
        if !matches!(word, "maximum" | "max" | "limit") {
            continue;
        }
        // Look ahead without consuming another possible start of a bound.
        let mut rest = words.clone();
        if matches!(rest.next(), Some("of" | "is"))
            && rest
                .next()
                .is_some_and(|n| n.parse::<u32>().is_ok_and(|n| n > 0))
            && let Some(unit) = rest.next()
            && matches!(
                unit.trim_end_matches(['.', ',', ';', ':', ')']),
                "token" | "tokens" | "character" | "characters" | "byte" | "bytes"
            )
        {
            return true;
        }
    }
    false
}

fn clean_alpha(word: &str) -> String {
    word.trim_matches(|c: char| !c.is_ascii_alphabetic())
        .to_ascii_lowercase()
}

/// Extract a numeric token/size limit from a provider size-refusal message,
/// matching only explicit bound phrases (for example `"exceeds maximum of 500
/// tokens"`, `"limit is 500"`, `"max 500 tokens"`, `"at most 500"`, `"<= 500"`).
///
/// Returns `None` when no explicit bound phrase is present or when multiple
/// distinct bound numbers disagree, so observed input sizes (such as `"got 620
/// tokens, limit is 500"`) are never mistaken for the limit.
pub(super) fn parse_size_limit(message: &str) -> Option<u32> {
    let mut candidate = None;
    let (mut before, mut previous) = ("", "");
    for word in message.split_whitespace() {
        let (first, last) = (before, previous);
        (before, previous) = (previous, word);
        let digits = word
            .trim_start_matches("<=")
            .trim_start_matches('<')
            .trim_matches([',', '.', ';', ':', ')', '(', '"', '\'']);
        // `parse` also accepts a leading '+', which isn't a bound token.
        if !digits.starts_with(|c: char| c.is_ascii_digit()) {
            continue;
        }
        let Ok(value) = digits.parse::<u32>() else {
            continue;
        };
        let bound = word.starts_with('<')
            || matches!(last, "<=" | "<")
            || matches!(
                (clean_alpha(first).as_str(), clean_alpha(last).as_str()),
                (_, "max" | "maximum" | "limit" | "exceeds" | "exceeded")
                    | ("max" | "maximum" | "limit", "of" | "is" | "was")
                    | ("at", "most")
                    | ("up", "to")
                    | ("less", "than")
                    | ("no", "more")
            );
        if value != 0 && bound {
            if candidate.is_some_and(|old| old != value) {
                return None;
            }
            candidate = Some(value);
        }
    }
    candidate
}

#[cfg(test)]
mod tests;
