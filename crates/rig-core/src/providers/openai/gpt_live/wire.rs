//! Wire payload builders, pre-connect validation, and borrowed frame types for
//! OpenAI GPT Live.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json, value::RawValue};

use crate::completion::{Reasoning, ServiceTier};
use crate::decision::validate_question;
use crate::live::{
    AudioFormat, AudioRoute, ClientPermissions, Delegation, HistoryItem, LiveSetup, LiveWire,
    OptObj, OptStr, OptU64, Permissions, ResponsesBackend, SetupError, VoiceId, merged,
    validate_extra_object, validate_named_voice, validate_tool_object_schema,
};
use crate::message::ToolChoice;
use crate::providers::openai::decisions::encode_question;
use crate::providers::openai::responses_api::{ResponsesToolDefinition, tool_choice};

/// Maximum startup history items allowed in one GPT Live setup.
pub(super) const MAX_HISTORY_ITEMS: usize = 128;

/// GPT Live instruction token budget exposed on `LiveLimits`.
pub(super) const MAX_INSTRUCTION_TOKENS: u32 = 16_384;

/// GPT Live single context-append token budget exposed on `LiveLimits`.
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

/// Validate `setup` against OpenAI GPT Live's pre-connect rules.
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
    if !setup.tools.is_empty() && !matches!(setup.delegation, Delegation::Auto | Delegation::Client)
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
        if let HistoryItem::Backend(value) = item {
            if !matches!(setup.delegation, Delegation::Responses(_)) {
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
            let mut seen_ids = HashSet::with_capacity(questions.len());
            for question in questions {
                if let Some(name) = question.name()
                    && !seen_ids.insert(name)
                {
                    return Err(SetupError::new(
                        "delegation.questions",
                        name,
                        "duplicate Decisions question id",
                    ));
                }
                let q_label = question.name().unwrap_or("unnamed");
                validate_question(question).map_err(|err| {
                    SetupError::new("delegation.questions", q_label, err.to_string())
                })?;
                encode_question(question.clone()).map_err(|err| {
                    SetupError::new("delegation.questions", q_label, err.to_string())
                })?;
            }
        }
        Delegation::Responses(backend) => validate_responses_backend(backend)?,
    }

    if let Some(ClientPermissions { send, receive }) = &setup.client {
        validate_permissions("client.send", send)?;
        validate_permissions("client.receive", receive)?;
    }

    if let Some(extra) = validate_extra_object(&setup.extra, "extra")? {
        for protected in ["store", "input", "client", "model"] {
            if extra.contains_key(protected) {
                return Err(SetupError::new(
                    "extra",
                    protected,
                    format!(
                        "`{protected}` must be set through the typed LiveSetup field, not `extra`"
                    ),
                ));
            }
        }
        if !matches!(setup.delegation, Delegation::Auto) && extra.contains_key("delegation") {
            return Err(SetupError::new(
                "extra",
                "delegation",
                "`delegation` in `extra` cannot override an explicit LiveSetup::delegation",
            ));
        }
        if setup.voice.is_some()
            && extra
                .get("audio")
                .and_then(|a| a.pointer("/output/voice"))
                .is_some()
        {
            return Err(SetupError::new(
                "extra",
                "audio.output.voice",
                "`audio.output.voice` in `extra` cannot override LiveSetup::voice",
            ));
        }
    }

    Ok(())
}

/// Validate `setup` together with wire-specific transport constraints (`W` and
/// `input_format`).
pub(super) fn validate_setup_for_wire<W: LiveWire>(
    setup: &LiveSetup,
    input_format: AudioFormat,
) -> Result<(), SetupError> {
    validate_setup(setup)?;
    if W::AUDIO == AudioRoute::Events
        && !super::GptLive::SUPPORTED_INPUT_FORMATS.contains(&input_format)
    {
        return Err(SetupError::new(
            "audio.format",
            format!("{input_format:?}"),
            "GPT Live socket supports PCM 24 kHz, PCM 16 kHz, G.711 mu-law, and G.711 A-law",
        ));
    }
    if setup.client.is_some() && W::AUDIO != AudioRoute::Track {
        return Err(SetupError::new(
            "client",
            "data_channel",
            "client data-channel permissions require a WebRTC session",
        ));
    }
    if W::AUDIO == AudioRoute::Events
        && setup
            .extra
            .as_ref()
            .and_then(|v| v.pointer("/audio/format"))
            .is_some()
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
    if let Some(choice) = &backend.tool_choice {
        if let ToolChoice::Specific { function_names } = choice {
            for name in function_names {
                if !backend.tools.iter().any(|t| t.name == *name) {
                    return Err(SetupError::new(
                        "delegation.tool_choice",
                        name.as_str(),
                        "specific tool_choice names a tool not present in delegation.tools",
                    ));
                }
            }
        }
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
    if let Some(summary) = &backend.reasoning_summary
        && !matches!(summary.as_str(), "auto" | "concise" | "detailed")
    {
        return Err(SetupError::new(
            "delegation.reasoning_summary",
            summary,
            "reasoning summary must be `auto`, `concise`, or `detailed`",
        ));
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
        let mut tools = Vec::with_capacity(backend.tools.len());
        for tool in &backend.tools {
            let encoded = serde_json::to_value(ResponsesToolDefinition::from(tool.clone()))
                .map_err(|err| {
                    SetupError::new("delegation.tools", tool.name.as_str(), err.to_string())
                })?;
            tools.push(encoded);
        }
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
/// conversation history.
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
/// `session.input`, plus any backend history items to queue via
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
