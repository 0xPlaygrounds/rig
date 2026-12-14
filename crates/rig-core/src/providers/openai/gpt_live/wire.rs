//! Wire payload builders, pre-connect validation, and borrowed frame types for
//! OpenAI GPT Live.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json, value::RawValue};

use super::types::{
    ClientPermissions, ContextChannel, DecisionItem, DecisionItemPart, DecisionItemRole,
    DecisionSource, Delegation, Patch, Permissions, ResponsesBackend, SessionPatch,
    SessionSnapshot, TransportEvent,
};
use crate::completion::{Reasoning, ToolDefinition};
use crate::decision::{DecisionResponse, Question};
use crate::json_utils::remove_preserving_order;
use crate::live::{
    AudioFormat, AudioRoute, ContextFill, HistoryItem, LiveError, LiveSetup, LiveUsage, LiveWire,
    OptObj, OptStr, OptU64, SetupError, VoiceId, contains_token, extra_overrides, merged,
    validate_extra_object, validate_named_voice, validate_tool_object_schema,
};
use crate::message::{ToolChoice, ToolName};
use crate::providers::openai::decisions::{
    Members, decode_response, encode_question, validate_questions,
};
use crate::providers::openai::encode_audio_format;
use crate::providers::openai::realtime::parse_provider_error;
use crate::providers::openai::responses_api::{ResponsesToolDefinition, tool_choice};

/// Internal GPT Live–specific session configuration attached to [`super::GptLive`].
#[derive(Clone, Debug, Default)]
pub(super) struct GptConfig {
    pub(super) delegation: Delegation,
    pub(super) client: Option<ClientPermissions>,
    pub(super) store: Option<bool>,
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

fn voice_json(voice: &VoiceId) -> Value {
    match voice {
        VoiceId::Named(name) => Value::String(name.clone()),
        VoiceId::Custom { id } => json!({"id": id}),
    }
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
        && !matches!(config.delegation, Delegation::Auto | Delegation::Client)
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
    for item in &setup.history {
        match item {
            HistoryItem::Person(_) | HistoryItem::Assistant(_) => {}
            HistoryItem::ToolCall { id, name, .. } | HistoryItem::ToolResult { id, name, .. } => {
                if !matches!(config.delegation, Delegation::Responses(_)) {
                    return Err(SetupError::new(
                        "history",
                        "tool_history",
                        "tool call/result history items on GPT Live require Delegation::Responses",
                    ));
                }
                if id.trim().is_empty() || name.trim().is_empty() {
                    return Err(SetupError::new(
                        "history",
                        "tool_history",
                        "tool history items require non-empty id and name",
                    ));
                }
                if let HistoryItem::ToolCall { arguments, .. } = item
                    && !arguments.is_object()
                {
                    return Err(SetupError::new(
                        "history",
                        "tool_history",
                        "tool call history arguments must be a JSON object",
                    ));
                }
            }
            HistoryItem::Backend(value) => {
                if !matches!(config.delegation, Delegation::Responses(_)) {
                    return Err(SetupError::new(
                        "history",
                        "backend",
                        "backend history items require Delegation::Responses",
                    ));
                }
                let valid_item = value
                    .as_object()
                    .and_then(|obj| obj.get("type"))
                    .and_then(Value::as_str)
                    .is_some_and(|kind| !kind.trim().is_empty());
                if !valid_item {
                    return Err(SetupError::new(
                        "history",
                        "backend",
                        "backend history item must be a JSON object with a non-empty string `type`",
                    ));
                }
            }
        }
    }

    match &config.delegation {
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
    let explicit = config.delegation != Delegation::Auto;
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
        for protected in [
            "type",
            "model",
            "tools",
            "tool_choice",
            "max_output_tokens",
            "reasoning",
        ] {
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
    tool_choice(choice.clone())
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

fn encode_responses_backend(backend: &ResponsesBackend) -> Result<Value, SetupError> {
    let mut obj = Map::new();
    obj.insert("type".to_owned(), Value::String("responses".to_owned()));
    obj.insert("model".to_owned(), Value::String(backend.model.clone()));
    if let Some(instructions) = &backend.instructions {
        obj.insert(
            "instructions".to_owned(),
            Value::from(instructions.as_str()),
        );
    }
    if !backend.tools.is_empty() {
        obj.insert(
            "tools".to_owned(),
            Value::Array(encode_backend_tools(&backend.tools, "delegation.tools")?),
        );
    }
    if let Some(choice) = &backend.tool_choice {
        obj.insert("tool_choice".to_owned(), encode_backend_choice(choice)?);
    }
    if let Some(parallel) = backend.parallel_tool_calls {
        obj.insert("parallel_tool_calls".to_owned(), Value::Bool(parallel));
    }
    if let Some(max_tokens) = backend.max_output_tokens {
        obj.insert("max_output_tokens".to_owned(), json!(max_tokens.get()));
    }
    if let Some(tier) = backend.service_tier {
        obj.insert("service_tier".to_owned(), Value::from(tier.as_str()));
    }
    if backend.reasoning.is_some() || backend.reasoning_summary.is_some() {
        let mut reasoning = Map::new();
        if let Some(r) = &backend.reasoning {
            reasoning.insert("effort".to_owned(), Value::from(backend_effort(r)?));
        }
        if let Some(summary) = &backend.reasoning_summary {
            reasoning.insert("summary".to_owned(), Value::String(summary.clone()));
        }
        obj.insert("reasoning".to_owned(), Value::Object(reasoning));
    }
    if let Some(verbosity) = backend.verbosity {
        obj.insert("text".to_owned(), json!({"verbosity": verbosity.as_str()}));
    }
    Ok(merged(Value::Object(obj), backend.extra.clone()))
}

fn encode_delegation(setup: &LiveSetup, config: &GptConfig) -> Result<Option<Value>, SetupError> {
    match &config.delegation {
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
            Ok(Some(json!({
                "type": "decisions",
                "model": model,
                "questions": encoded,
            })))
        }
        Delegation::Responses(backend) => encode_responses_backend(backend).map(Some),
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
    // A track's codec is its offer's: the format is named only where audio is in the events.
    let format = json!({"format": encode_audio_format(input_format)});
    let audio = (W::AUDIO == AudioRoute::Events).then_some(format);
    let voice = setup
        .voice
        .as_ref()
        .map(|voice| json!({"output": {"voice": voice_json(voice)}}));
    let audio = merged(merged(json!({}), audio), voice);
    let audio = Some(json!({"audio": audio})).filter(|audio| audio != &json!({"audio": {}}));

    let session = json!({
        "model": setup.model,
        "instructions": setup.instructions,
        "store": config.store.unwrap_or(false),
    });
    let delegation =
        encode_delegation(setup, config)?.map(|delegation| json!({"delegation": delegation}));
    let client = config.client.as_ref().map(|perms| {
        json!({
            "client": {
                "data_channel": {
                    "allowed_client_events": permissions_json(&perms.send),
                    "allowed_server_events": permissions_json(&perms.receive),
                }
            }
        })
    });
    let built = merged(
        merged(merged(merged(session, audio), delegation), client),
        setup.extra.clone(),
    );
    Ok(built)
}

/// Build the startup `session` payload with frontend `history` placed in
/// `session.input`, plus any backend history items to queue via
/// `response.item.create` once the session starts.
pub(super) fn start_with_history<W: LiveWire>(
    setup: &LiveSetup,
    config: &GptConfig,
    input_format: AudioFormat,
) -> Result<(Value, Vec<Value>), SetupError> {
    let mut session = startup_session::<W>(setup, config, input_format)?;
    let mut frontend = Vec::new();
    let mut backend = Vec::new();
    for item in &setup.history {
        match item {
            HistoryItem::Person(text) => frontend.push(json!({
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": text}],
            })),
            HistoryItem::Assistant(text) => frontend.push(json!({
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text}],
            })),
            HistoryItem::ToolCall {
                id,
                name,
                arguments,
            } => {
                let args = serde_json::to_string(arguments).unwrap_or_else(|_| "{}".to_owned());
                backend.push(json!({
                    "type": "function_call",
                    "call_id": id,
                    "name": name,
                    "arguments": args,
                }));
            }
            HistoryItem::ToolResult { id, output, .. } => {
                let out_str = match output {
                    Value::String(s) => s.clone(),
                    other => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_owned()),
                };
                backend.push(json!({
                    "type": "function_call_output",
                    "call_id": id,
                    "output": out_str,
                }));
            }
            HistoryItem::Backend(value) => backend.push(value.clone()),
        }
    }
    if !frontend.is_empty()
        && let Some(obj) = session.as_object_mut()
    {
        obj.insert("input".to_owned(), Value::Array(frontend));
    }
    Ok((session, backend))
}

#[derive(Default, Deserialize)]
pub(super) struct GptLiveFrame<'a> {
    #[serde(rename = "type", default, borrow)]
    pub(super) kind: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) event_id: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) client_event_id: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) delta: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) reason: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) item_id: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) response_id: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) delegation_id: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) call_id: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) digit: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) digits: OptStr<'a>,
    #[serde(default)]
    pub(super) duration_ms: OptU64,
    #[serde(default, borrow)]
    pub(super) code: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) message: OptStr<'a>,
    #[serde(default)]
    pub(super) start_ms: OptU64,
    #[serde(default)]
    pub(super) end_ms: OptU64,
    #[serde(default, borrow)]
    pub(super) session: Option<&'a RawValue>,
    #[serde(default, borrow)]
    pub(super) delegation: OptObj<GptLiveDelegation<'a>>,
    #[serde(default, borrow)]
    pub(super) item: OptObj<GptLiveId<'a>>,
    #[serde(default, borrow)]
    pub(super) response: OptObj<GptLiveId<'a>>,
    #[serde(default, borrow)]
    pub(super) event: Option<&'a RawValue>,
    #[serde(default, borrow)]
    pub(super) usage: Option<&'a RawValue>,
    #[serde(default, borrow)]
    pub(super) context_window: Option<&'a RawValue>,
    #[serde(default, borrow)]
    pub(super) error: Option<&'a RawValue>,
}

#[derive(Deserialize)]
pub(super) struct GptLiveSession<'a> {
    #[serde(default, borrow)]
    pub(super) id: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) model: OptStr<'a>,
}

#[derive(Deserialize)]
pub(super) struct GptLiveDelegation<'a> {
    #[serde(default, borrow)]
    pub(super) id: OptStr<'a>,
    #[serde(default, borrow)]
    pub(super) target: OptStr<'a>,
    #[serde(default, borrow)]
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
    pub(super) client_event_id: &'a str,
    pub(super) item: ResponseItem<'a>,
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum ResponseItem<'a> {
    Message {
        role: &'static str,
        content: [TextPart<'a>; 1],
    },
    FunctionCallOutput {
        call_id: &'a str,
        output: &'a str,
    },
    #[serde(untagged)]
    Backend(&'a Value),
}

#[derive(Serialize)]
#[serde(tag = "type", rename = "input_text")]
pub(super) struct TextPart<'a> {
    pub(super) text: &'a str,
}

#[derive(Serialize)]
pub(super) struct ContextAppend<'a> {
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
    pub(super) client_event_id: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    // An unaddressed commentary sends null. Other channels omit the field.
    pub(super) delegation_id: Option<Option<&'a str>>,
    pub(super) content: &'a str,
}

#[derive(Serialize)]
pub(super) struct DecisionItemDelete<'a> {
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
    pub(super) client_event_id: &'a str,
    pub(super) item_id: &'a str,
}

/// Decode a `transport.*` event from a [`GptLiveFrame`].
pub(super) fn decode_transport_event(event: &GptLiveFrame<'_>) -> Option<TransportEvent> {
    let call_id = event
        .call_id
        .as_option()
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let digit = event
        .digit
        .as_option()
        .or_else(|| event.digits.as_option())
        .unwrap_or_default()
        .to_owned();
    match event.kind.as_str() {
        "transport.ringing" => Some(TransportEvent::Ringing { call_id }),
        "transport.answered" => Some(TransportEvent::Answered { call_id }),
        "transport.dtmf.received" => Some(TransportEvent::DtmfReceived {
            digit,
            duration_ms: event.duration_ms.0,
        }),
        "transport.dtmf.send" => Some(TransportEvent::DtmfSend {
            digit,
            duration_ms: event.duration_ms.0,
        }),
        "transport.failed" => {
            let nested = parse_provider_error(event.error);
            let code = nested.code.or_else(|| {
                let outer = event.code.as_option().filter(|s| !s.is_empty());
                outer.map(str::to_owned)
            });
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
pub(super) struct SimpleCommand<'a> {
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
    pub(super) client_event_id: &'a str,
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
pub(super) fn encode_decision_item(wire_id: &str, item: &DecisionItem) -> Result<Value, LiveError> {
    if item.content.is_empty() {
        return Err(LiveError::Invalid(SetupError::new(
            "decision_item.content",
            "[]",
            "decision item must contain at least one content part",
        )));
    }
    let text_part_type = match item.role {
        DecisionItemRole::System | DecisionItemRole::User => "input_text",
        DecisionItemRole::Assistant => "output_text",
    };
    let mut parts = Vec::with_capacity(item.content.len());
    for part in &item.content {
        match part {
            DecisionItemPart::Text(text) => {
                parts.push(json!({"type": text_part_type, "text": text}));
            }
            DecisionItemPart::Image { url, detail } => {
                if item.role == DecisionItemRole::Assistant {
                    return Err(LiveError::Invalid(SetupError::new(
                        "decision_item.content",
                        "assistant+image",
                        "assistant decision items support text parts only",
                    )));
                }
                if url.trim().is_empty() {
                    return Err(LiveError::Invalid(SetupError::new(
                        "decision_item.image_url",
                        "<empty>",
                        "decision item image url must not be empty",
                    )));
                }
                let mut obj = Map::new();
                obj.insert("type".to_owned(), Value::String("input_image".to_owned()));
                obj.insert("image_url".to_owned(), Value::String(url.clone()));
                if let Some(detail) = detail {
                    obj.insert(
                        "detail".to_owned(),
                        Value::String(detail.as_str().to_owned()),
                    );
                }
                parts.push(Value::Object(obj));
            }
        }
    }
    Ok(json!({
        "type": "decision.item.create",
        "client_event_id": wire_id,
        "item": {
            "type": "message",
            "role": item.role.as_str(),
            "content": parts,
        },
    }))
}

const TYPED_PATCH_DELEGATION_KEYS: &[&str] = &[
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

fn apply_patch<T>(
    obj: &mut Map<String, Value>,
    key: &str,
    patch: &Patch<T>,
    encode: impl FnOnce(&T) -> Result<Value, LiveError>,
) -> Result<(), LiveError> {
    let encoded = match patch {
        Patch::Keep => return Ok(()),
        Patch::Clear => Value::Null,
        Patch::Set(value) => encode(value)?,
    };
    obj.insert(key.to_owned(), encoded);
    Ok(())
}

/// Encode a [`SessionPatch`] into the `session` object of a `session.update`
/// frame, preserving the tri-state distinction between `Patch::Keep` (omitted),
/// `Patch::Clear` (`null`), and `Patch::Set` (encoded value).
pub(super) fn encode_session_patch(patch: &SessionPatch) -> Result<Value, LiveError> {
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
        if let Some(delegation) = extra.get("delegation") {
            let field = "session_update.extra.delegation";
            let why = "session update extra.delegation must be a JSON object";
            let obj = patch_object(delegation, field, why)?;
            for &key in TYPED_PATCH_DELEGATION_KEYS {
                if obj.contains_key(key) {
                    let why = "session update extra cannot override typed delegation patch fields";
                    return Err(SetupError::new(field, key, why).into());
                }
            }
        }
    }

    let mut obj = Map::new();
    apply_patch(&mut obj, "instructions", &patch.instructions, |s| {
        Ok(Value::String(s.clone()))
    })?;
    apply_patch(&mut obj, "tools", &patch.tools, |tools| {
        for tool in tools {
            validate_tool_object_schema(tool, "tools", false)?;
        }
        let tools = encode_backend_tools(tools, "session_update.tools")?;
        Ok(Value::Array(tools))
    })?;
    apply_patch(&mut obj, "tool_choice", &patch.tool_choice, |choice| {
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
        tool_choice(choice.clone())
            .map_err(|err| SetupError::new(field, format!("{choice:?}"), err.to_string()).into())
    })?;
    apply_patch(
        &mut obj,
        "parallel_tool_calls",
        &patch.parallel_tool_calls,
        |&parallel| Ok(Value::Bool(parallel)),
    )?;
    apply_patch(
        &mut obj,
        "max_output_tokens",
        &patch.max_output_tokens,
        |n| Ok(json!(n.get())),
    )?;
    apply_patch(&mut obj, "service_tier", &patch.service_tier, |tier| {
        Ok(Value::from(tier.as_str()))
    })?;
    match (&patch.reasoning, &patch.reasoning_summary) {
        (Patch::Keep, Patch::Keep) => {}
        (Patch::Clear, Patch::Clear) => {
            obj.insert("reasoning".to_owned(), Value::Null);
        }
        (reasoning_patch, summary_patch) => {
            let mut reasoning = Map::new();
            apply_patch(&mut reasoning, "effort", reasoning_patch, |r| {
                encode_reasoning_effort(r)
                    .map(Value::from)
                    .map_err(LiveError::Unsupported)
            })?;
            apply_patch(&mut reasoning, "summary", summary_patch, |summary| {
                validate_summary(summary, "session_update.reasoning_summary")?;
                Ok(Value::String(summary.clone()))
            })?;
            obj.insert("reasoning".to_owned(), Value::Object(reasoning));
        }
    }
    match patch.verbosity {
        Patch::Keep => {}
        Patch::Clear => {
            obj.insert("text".to_owned(), json!({"verbosity": null}));
        }
        Patch::Set(verbosity) => {
            obj.insert("text".to_owned(), json!({"verbosity": verbosity.as_str()}));
        }
    }

    let mut session = Map::new();
    if !obj.is_empty() {
        session.insert("delegation".to_owned(), Value::Object(obj));
    }
    if let Some(instructions) = &patch.session_instructions {
        session.insert(
            "instructions".to_owned(),
            Value::from(instructions.as_str()),
        );
    }
    if let Some(voice) = &patch.voice {
        session.insert(
            "audio".to_owned(),
            json!({"output": {"voice": voice_json(voice)}}),
        );
    }
    Ok(merged(Value::Object(session), patch.extra.clone()))
}

/// Decode a `session` raw JSON object into a [`SessionSnapshot`], preserving
/// any unmapped fields in `extra`.
pub(super) fn decode_session_snapshot(raw: &RawValue) -> Option<SessionSnapshot> {
    let Value::Object(mut obj) = serde_json::from_str::<Value>(raw.get()).ok()? else {
        return None;
    };
    let take_str = |map: &mut Map<String, Value>, key: &str| match map.get(key) {
        Some(Value::String(_)) => remove_preserving_order(map, key).and_then(|v| match v {
            Value::String(s) => Some(s),
            _ => None,
        }),
        _ => None,
    };
    let take_bool = |map: &mut Map<String, Value>, key: &str| match map.get(key) {
        Some(Value::Bool(_)) => remove_preserving_order(map, key).and_then(|v| v.as_bool()),
        _ => None,
    };

    let id = take_str(&mut obj, "id");
    let model = take_str(&mut obj, "model");
    let instructions = take_str(&mut obj, "instructions");
    let voice = obj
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
    let status = take_str(&mut obj, "status");
    let muted = take_bool(&mut obj, "muted").or_else(|| take_bool(&mut obj, "input_audio_muted"));
    let extra: BTreeMap<String, Value> = obj.into_iter().collect();

    Some(SessionSnapshot {
        id,
        model,
        instructions,
        voice,
        status,
        muted,
        extra,
    })
}

/// Decode `session.usage.updated` fields into [`LiveUsage`] and optional
/// [`ContextFill`], keeping absent counters as `None` and enforcing `0.0..=1.0`
/// on context ratios without dropping valid counters on malformed siblings.
pub(super) fn decode_usage_event(
    raw_usage: Option<&RawValue>,
    raw_context: Option<&RawValue>,
) -> Option<(LiveUsage, Option<ContextFill>)> {
    let usage = raw_usage.and_then(|raw| {
        let Value::Object(obj) = serde_json::from_str::<Value>(raw.get()).ok()? else {
            return None;
        };
        let flat = |key: &str| obj.get(key).and_then(Value::as_u64);
        let count = |details: Option<&Map<String, Value>>, key: &str, fallback: &str| {
            let detail = details.and_then(|d| d.get(key)).and_then(Value::as_u64);
            detail.or_else(|| flat(fallback))
        };
        let input = obj
            .get("input_token_details")
            .or_else(|| obj.get("input_tokens_details"))
            .and_then(Value::as_object);
        let output = obj
            .get("output_token_details")
            .or_else(|| obj.get("output_tokens_details"))
            .and_then(Value::as_object);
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
        let Value::Object(obj) = serde_json::from_str::<Value>(raw.get()).ok()? else {
            return None;
        };
        let ratio = obj
            .get("usage_ratio")
            .or_else(|| obj.get("ratio"))
            .and_then(Value::as_f64)
            .filter(|r| r.is_finite() && (0.0..=1.0).contains(r))?;
        Some(ContextFill { ratio })
    });

    if usage.is_none() && context.is_none() {
        return None;
    }
    Some((usage.unwrap_or_default(), context))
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
        code: Option<String>,
        message: String,
        param: Option<String>,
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
type Envelope<'a> = Members<&'a RawValue>;

fn repeated(obj: &Envelope<'_>, keys: &[&str]) -> bool {
    keys.iter().any(|&key| {
        let mut matches = obj.0.iter().filter(|(name, _)| name == key);
        matches.nth(1).is_some()
    })
}

fn field<'a>(obj: &Envelope<'a>, key: &str) -> Option<&'a RawValue> {
    obj.0
        .iter()
        .rev()
        .find_map(|(k, v)| (k == key).then_some(*v))
}

fn raw_string(value: &RawValue) -> Option<String> {
    serde_json::from_str(value.get()).ok()
}

fn non_empty_str(obj: &Envelope<'_>, key: &str) -> Option<String> {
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
    outer: &Envelope<'_>,
    inner: Option<&Envelope<'_>>,
) -> Option<DecisionSource> {
    if repeated(outer, SOURCE_FIELDS) || inner.is_some_and(|obj| repeated(obj, SOURCE_FIELDS)) {
        return None;
    }
    let lookup = |key: &str| field(outer, key).or_else(|| field(inner?, key));
    if let Some(src) = lookup("source").and_then(|s| serde_json::from_str::<Envelope>(s.get()).ok())
    {
        if repeated(&src, &["type", "event", "event_id"]) {
            return None;
        }
        let kind = non_empty_str(&src, "type")?;
        let event = non_empty_str(&src, "event")
            .or_else(|| non_empty_str(&src, "event_id"))
            .unwrap_or_else(|| kind.clone());
        return classify_decision_source(&kind, event);
    }
    let kind = lookup("source_event_type")
        .or_else(|| lookup("source_type"))
        .or_else(|| lookup("source"))
        .and_then(raw_string)?;
    let event = lookup("source_event_id")
        .or_else(|| lookup("source_event"))
        .or_else(|| lookup("event_id"))
        .and_then(raw_string)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| kind.clone());
    classify_decision_source(&kind, event)
}

fn classify_decision_source(kind: &str, event: String) -> Option<DecisionSource> {
    let lower = kind.to_ascii_lowercase();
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

fn decode_decision_failure(id: DecisionId, obj: &Envelope<'_>) -> DecodedDecision {
    let invalid = |id| DecodedDecision::decode_error(id, "ambiguous decision failure");
    if repeated(obj, &["error"]) {
        return invalid(id);
    }
    let error = field(obj, "error").and_then(|e| serde_json::from_str::<Envelope>(e.get()).ok());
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
        code: code.or_else(|| Some("decision_failed".to_owned())),
        message: message.unwrap_or_else(|| "decision failed".to_owned()),
        param,
    }
}

impl DecodedDecision {
    fn decode_error(id: DecisionId, error: impl ToString) -> Self {
        Self::Failed {
            id,
            code: None,
            message: error.to_string(),
            param: None,
        }
    }

    pub(super) fn checked<'a>(
        self,
        questions: impl FnOnce(&str) -> Option<&'a [Question]>,
    ) -> Self {
        let Self::Completed {
            id,
            trigger,
            source,
            decision,
        } = self
        else {
            return self;
        };
        match decision.checked(id.delegation.as_deref().and_then(questions)) {
            Ok(decision) => Self::Completed {
                id,
                trigger,
                source,
                decision,
            },
            Err(err) => Self::decode_error(id, err),
        }
    }
}

/// Decode a `decision.event`, `decision.completed`, or `decision.failed` frame
/// into a [`DecodedDecision`], reusing OpenAI's HTTP [`decode_response`] parser.
///
/// Total: a malformed terminal decision payload yields [`DecodedDecision::Failed`]
/// instead of returning an error that would terminate the live session, and
/// explicit non-terminal sub-events (such as `decision.created`) are ignored.
pub(super) fn decode_decision_frame(kind: &str, frame: &str) -> DecodedDecision {
    let invalid = || DecodedDecision::decode_error(DecisionId::default(), "invalid decision event");
    let Ok(outer) = serde_json::from_str::<Envelope>(frame) else {
        return invalid();
    };
    if repeated(&outer, &["event", "type", "delegation_id", "event_id"]) {
        return invalid();
    }
    let event = field(&outer, "event")
        .map(RawValue::get)
        .filter(|s| s.starts_with('{'));
    let Ok(inner) = event.map(serde_json::from_str::<Envelope>).transpose() else {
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
    match decode_response(payload.unwrap_or(raw).as_bytes()) {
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
    let words: Vec<_> = lower.split_whitespace().collect();
    words.windows(4).any(|words| {
        let ["maximum" | "max" | "limit", "of" | "is", number, unit] = words else {
            return false;
        };
        number.parse::<u32>().is_ok_and(|n| n > 0)
            && matches!(
                unit.trim_end_matches(['.', ',', ';', ':', ')']),
                "token" | "tokens" | "character" | "characters" | "byte" | "bytes"
            )
    })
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
    let tokens: Vec<&str> = message.split_whitespace().collect();
    let mut candidate: Option<u32> = None;

    for (idx, word) in tokens.iter().enumerate() {
        let cleaned = word.trim_matches(|c: char| !c.is_ascii_digit());
        if cleaned.is_empty() {
            continue;
        }
        // Require the token itself to represent a number (optional leading `<=`/`<`
        // and optional trailing punctuation like `,`/`.`/`)`), not an identifier
        // like `c-1` or `item_2`.
        let stripped = word
            .trim_start_matches("<=")
            .trim_start_matches('<')
            .trim_matches(|c: char| matches!(c, ',' | '.' | ';' | ':' | ')' | '(' | '"' | '\''));
        if stripped != cleaned {
            continue;
        }
        let Ok(value) = cleaned.parse::<u32>() else {
            continue;
        };
        if value == 0 {
            continue;
        }

        let has_inline_cmp = word.starts_with("<=") || word.starts_with('<');
        let prev1 = idx.checked_sub(1).and_then(|i| tokens.get(i));
        let prev2 = idx.checked_sub(2).and_then(|i| tokens.get(i));
        let p1 = prev1.map(|w| clean_alpha(w));
        let p2 = prev2.map(|w| clean_alpha(w));

        let direct_bound = has_inline_cmp
            || prev1.is_some_and(|w| matches!(*w, "<=" | "<"))
            || matches!(
                p1.as_deref(),
                Some("max" | "maximum" | "limit" | "exceeds" | "exceeded")
            );
        let two_word_bound = matches!(
            (p2.as_deref(), p1.as_deref()),
            (Some("max" | "maximum" | "limit"), Some("of" | "is" | "was"))
                | (Some("at"), Some("most"))
                | (Some("up"), Some("to"))
                | (Some("less"), Some("than"))
                | (Some("no"), Some("more"))
        );
        if !(direct_bound || two_word_bound) {
            continue;
        }

        match candidate {
            None => candidate = Some(value),
            Some(existing) if existing == value => {}
            Some(_) => return None,
        }
    }

    candidate
}

#[cfg(test)]
mod tests;
