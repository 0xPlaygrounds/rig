//! Wire payload builders, pre-connect validation, and borrowed frame types for
//! OpenAI GPT Live.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json, value::RawValue};

use crate::completion::{Reasoning, ServiceTier};
use crate::decision::validate_question;
use crate::live::{
    AudioFormat, AudioRoute, ClientPermissions, Delegation, HistoryItem, LiveSetup, LiveWire,
    OptObj, OptStr, OptU64, Permissions, ResponsesBackend, SetupError, VoiceId, merged,
    validate_named_voice, validate_tool_object_schema,
};
use crate::providers::openai::decisions::encode_question;
use crate::providers::openai::responses_api::{ResponsesToolDefinition, tool_choice};

/// Maximum frontend history items allowed in one GPT Live `session.start` payload.
pub(super) const MAX_HISTORY_ITEMS: usize = 128;

/// Documented GPT Live instruction token budget (exposed on `LiveLimits`).
pub(super) const MAX_INSTRUCTION_TOKENS: u32 = 16_384;

/// Documented GPT Live single context-append token budget (exposed on `LiveLimits`).
pub(super) const MAX_APPEND_TOKENS: u32 = 4_096;

fn audio_format_json(format: AudioFormat) -> Value {
    match format {
        AudioFormat::Pcm16 { rate } => json!({"type": "audio/pcm", "rate": rate.get()}),
        AudioFormat::G711Mu => json!({"type": "audio/pcmu"}),
        AudioFormat::G711A => json!({"type": "audio/pcma"}),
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

/// Validate `setup` against OpenAI GPT Live's pre-connect rules (`L26`).
pub(super) fn validate_setup(setup: &LiveSetup) -> Result<(), SetupError> {
    if setup.model.trim().is_empty() {
        return Err(SetupError::new(
            "model",
            &setup.model,
            "model must not be empty",
        ));
    }
    if let Some(voice) = &setup.voice {
        match voice {
            VoiceId::Named(name) => validate_named_voice(name)?,
            VoiceId::Custom { id } => validate_custom_voice(id)?,
        }
    }
    for tool in &setup.tools {
        validate_tool_object_schema(tool, "tools", false)?;
    }

    let mut frontend_history = 0usize;
    let mut has_backend_history = false;
    for item in &setup.history {
        match item {
            HistoryItem::Person(_) | HistoryItem::Assistant(_) => {
                frontend_history = frontend_history.saturating_add(1);
            }
            HistoryItem::Backend(_) => has_backend_history = true,
        }
    }
    if frontend_history > MAX_HISTORY_ITEMS {
        return Err(SetupError::new(
            "history",
            frontend_history.to_string(),
            format!("at most {MAX_HISTORY_ITEMS} startup history items are supported"),
        ));
    }
    if has_backend_history && !matches!(setup.delegation, Delegation::Responses(_)) {
        return Err(SetupError::new(
            "history",
            "backend",
            "backend history items require Delegation::Responses",
        ));
    }

    match &setup.delegation {
        Delegation::Auto | Delegation::None | Delegation::Client => {}
        Delegation::Decisions { model, questions } => {
            if model.trim().is_empty() {
                return Err(SetupError::new(
                    "delegation.model",
                    model,
                    "Decisions delegation model must not be empty",
                ));
            }
            if questions.is_empty() {
                return Err(SetupError::new(
                    "delegation.questions",
                    "0",
                    "Decisions delegation requires at least one question",
                ));
            }
            for question in questions {
                validate_question(question).map_err(|err| {
                    SetupError::new("delegation.questions", "invalid", err.to_string())
                })?;
                encode_question(question.clone()).map_err(|err| {
                    SetupError::new("delegation.questions", "invalid", err.to_string())
                })?;
            }
        }
        Delegation::Responses(backend) => validate_responses_backend(backend)?,
    }

    if let Some(ClientPermissions { send, receive }) = &setup.client {
        validate_permissions("client.send", send)?;
        validate_permissions("client.receive", receive)?;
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
    if let Some(choice) = &backend.tool_choice {
        tool_choice(choice.clone())
            .map_err(|err| SetupError::new("delegation.tool_choice", "invalid", err.to_string()))?;
    }
    if matches!(backend.reasoning, Some(Reasoning::Budget { .. })) {
        return Err(SetupError::new(
            "delegation.reasoning",
            "budget",
            "Responses backend takes a reasoning effort level, not a token budget",
        ));
    }
    Ok(())
}

fn encode_responses_backend(backend: &ResponsesBackend) -> Result<Value, SetupError> {
    let mut obj = Map::new();
    obj.insert("type".to_owned(), Value::String("responses".to_owned()));
    obj.insert("model".to_owned(), Value::String(backend.model.clone()));
    if let Some(instructions) = &backend.instructions {
        obj.insert(
            "instructions".to_owned(),
            Value::String(instructions.clone()),
        );
    }
    if !backend.tools.is_empty() {
        let tools: Vec<Value> = backend
            .tools
            .iter()
            .cloned()
            .map(ResponsesToolDefinition::from)
            .map(|tool| serde_json::to_value(tool).unwrap_or(Value::Null))
            .collect();
        obj.insert("tools".to_owned(), Value::Array(tools));
    }
    if let Some(choice) = &backend.tool_choice {
        let encoded = tool_choice(choice.clone())
            .map_err(|err| SetupError::new("delegation.tool_choice", "invalid", err.to_string()))?;
        obj.insert("tool_choice".to_owned(), encoded);
    }
    if let Some(parallel) = backend.parallel_tool_calls {
        obj.insert("parallel_tool_calls".to_owned(), Value::Bool(parallel));
    }
    if let Some(max_tokens) = backend.max_output_tokens {
        obj.insert("max_output_tokens".to_owned(), json!(max_tokens.get()));
    }
    if let Some(tier) = backend.service_tier {
        let tier_str = match tier {
            ServiceTier::Auto => "auto",
            ServiceTier::Default => "default",
            ServiceTier::Flex => "flex",
            ServiceTier::Priority => "priority",
        };
        obj.insert(
            "service_tier".to_owned(),
            Value::String(tier_str.to_owned()),
        );
    }
    if backend.reasoning.is_some() || backend.reasoning_summary.is_some() {
        let mut reasoning = Map::new();
        if let Some(r) = &backend.reasoning {
            match r {
                Reasoning::Off => {
                    reasoning.insert("effort".to_owned(), Value::String("none".to_owned()));
                }
                Reasoning::Effort(effort) => {
                    reasoning.insert(
                        "effort".to_owned(),
                        Value::String(effort.as_str().to_owned()),
                    );
                }
                Reasoning::Budget { .. } => {
                    return Err(SetupError::new(
                        "delegation.reasoning",
                        "budget",
                        "Responses backend takes a reasoning effort level, not a token budget",
                    ));
                }
            }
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

fn encode_delegation(setup: &LiveSetup) -> Result<Option<Value>, SetupError> {
    match &setup.delegation {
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
/// conversation history (`L27`).
///
/// Used identically by [`super::GptLive::startup`], [`super::GptLive::for_call`],
/// and [`start_with_history`].
pub(super) fn startup_session<W: LiveWire>(
    setup: &LiveSetup,
    input_format: AudioFormat,
) -> Result<Value, SetupError> {
    // A track's codec is its offer's: the format is named only where audio is in the events.
    let format = json!({"format": audio_format_json(input_format)});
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
        "store": setup.store.unwrap_or(false),
    });
    let delegation = encode_delegation(setup)?.map(|delegation| json!({"delegation": delegation}));
    let client = setup.client.as_ref().map(|perms| {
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
/// `session.input` (`L9`), plus any backend history items to queue via
/// `response.item.create` once the session starts.
pub(super) fn start_with_history<W: LiveWire>(
    setup: &LiveSetup,
    input_format: AudioFormat,
) -> Result<(Value, Vec<Value>), SetupError> {
    let mut session = startup_session::<W>(setup, input_format)?;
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

#[derive(Deserialize)]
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
    #[serde(default)]
    pub(super) start_ms: OptU64,
    #[serde(default)]
    pub(super) end_ms: OptU64,
    #[serde(default, borrow)]
    pub(super) session: OptObj<GptLiveSession<'a>>,
    #[serde(default, borrow)]
    pub(super) delegation: OptObj<GptLiveDelegation<'a>>,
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
}

#[derive(Serialize)]
pub(super) struct TextItemCreate<'a> {
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
    pub(super) client_event_id: &'a str,
    pub(super) item: TextItem<'a>,
}

#[derive(Serialize)]
pub(super) struct TextItem<'a> {
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
    pub(super) role: &'static str,
    pub(super) content: [TextPart<'a>; 1],
}

#[derive(Serialize)]
pub(super) struct TextPart<'a> {
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
    pub(super) text: &'a str,
}

#[derive(Serialize)]
pub(super) struct CommentaryAppend<'a> {
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
    pub(super) client_event_id: &'a str,
    pub(super) delegation_id: &'a str,
    pub(super) content: &'a str,
}
