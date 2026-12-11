//! Live session setup types, pre-connect validation errors, and declared
//! provider capabilities (`L1`, `L9`, `L19`, `L20`, `L24`, `L26`, `L28`).

use serde_json::Value;

use crate::completion::{Reasoning, ServiceTier, ToolDefinition, Verbosity};
use crate::decision::Question;
use crate::message::ToolChoice;

use super::AudioFormat;

/// Speaker voice identity for a live session (`L24`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum VoiceId {
    /// A built-in named voice (for example `"marin"` or `"Kore"`).
    Named(String),
    /// A provider custom voice referenced by id (for example `"voice_..."`).
    Custom {
        /// Provider custom voice identifier.
        id: String,
    },
}

impl VoiceId {
    /// Built-in named voice.
    #[must_use]
    pub fn named(name: impl Into<String>) -> Self {
        Self::Named(name.into())
    }

    /// Provider custom voice by identifier.
    #[must_use]
    pub fn custom(id: impl Into<String>) -> Self {
        Self::Custom { id: id.into() }
    }

    /// The string value of a built-in named voice, or `None` for a custom id.
    #[must_use]
    pub fn as_named(&self) -> Option<&str> {
        match self {
            Self::Named(name) => Some(name.as_str()),
            Self::Custom { .. } => None,
        }
    }
}

impl From<&str> for VoiceId {
    fn from(name: &str) -> Self {
        Self::Named(name.to_owned())
    }
}

impl From<String> for VoiceId {
    fn from(name: String) -> Self {
        Self::Named(name)
    }
}

/// Failure discovered while validating a [`LiveSetup`](super::LiveSetup)
/// before opening a transport connection (`L26`).
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[error("invalid live setup field `{field}` ({value}): {reason}")]
pub struct SetupError {
    /// Setup field that failed validation.
    pub field: &'static str,
    /// Offending value (scrubbed / non-secret summary).
    pub value: String,
    /// Why the value is invalid.
    pub reason: String,
}

impl SetupError {
    /// Construct a new pre-connect setup validation error.
    #[must_use]
    pub fn new(field: &'static str, value: impl Into<String>, reason: impl Into<String>) -> Self {
        Self {
            field,
            value: value.into(),
            reason: reason.into(),
        }
    }
}

/// Validated positive output token cap for a live backend model (`L26`).
///
/// Refuses values below [`Self::MIN`] (`16`) at construction so an invalid
/// token limit cannot enter a setup payload.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct OutputTokens(u32);

impl OutputTokens {
    /// Minimum output token limit accepted by OpenAI Responses backends.
    pub const MIN: u32 = 16;

    /// Construct a validated output token limit.
    ///
    /// # Errors
    /// Returns [`SetupError`] naming `max_output_tokens` when `tokens < Self::MIN`.
    pub fn new(tokens: u32) -> Result<Self, SetupError> {
        if tokens < Self::MIN {
            return Err(SetupError::new(
                "max_output_tokens",
                tokens.to_string(),
                format!("must be at least {}", Self::MIN),
            ));
        }
        Ok(Self(tokens))
    }

    /// Underlying token limit (`>= Self::MIN`).
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Configuration of a backend Responses model delegated to from a live voice
/// session (`L1`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ResponsesBackend {
    /// Backend Responses model identifier (for example `"gpt-6.2-sol"`).
    pub model: String,
    /// Optional backend system instructions.
    pub instructions: Option<String>,
    /// Function tools exposed to the backend model.
    pub tools: Vec<ToolDefinition>,
    /// Optional tool choice policy for backend calls.
    pub tool_choice: Option<ToolChoice>,
    /// Whether the backend may emit parallel tool calls.
    pub parallel_tool_calls: Option<bool>,
    /// Validated output token cap for backend replies.
    pub max_output_tokens: Option<OutputTokens>,
    /// Service tier for backend Responses calls.
    pub service_tier: Option<ServiceTier>,
    /// Reasoning configuration (effort level or off).
    pub reasoning: Option<Reasoning>,
    /// Optional reasoning summary setting (for example `"auto"` or `"concise"`).
    pub reasoning_summary: Option<String>,
    /// Output verbosity level for backend replies.
    pub verbosity: Option<Verbosity>,
    /// Extra JSON object merged over the encoded backend delegation payload.
    pub extra: Option<Value>,
}

impl ResponsesBackend {
    /// Start a backend Responses delegation configuration for `model`.
    #[must_use]
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            ..Self::default()
        }
    }
}

/// Where a live voice model delegates work it does not answer directly (`L1`).
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum Delegation {
    /// Legacy behavior: `Client` when [`LiveSetup::tools`](super::LiveSetup::tools)
    /// is non-empty, none otherwise.
    #[default]
    Auto,
    /// No delegation configured.
    None,
    /// Delegate directly to the client application.
    Client,
    /// Delegate routing questions to a Decisions model; the application runs
    /// any resulting work.
    Decisions {
        /// Decisions model identifier (for example `"gpt-6-luna"`).
        model: String,
        /// Typed questions shared with [`crate::decision::Decide`].
        questions: Vec<Question>,
    },
    /// Delegate reasoning and tool execution to a backend Responses model.
    Responses(Box<ResponsesBackend>),
}

impl Delegation {
    /// Delegate to a backend Responses model.
    #[must_use]
    pub fn responses(backend: ResponsesBackend) -> Self {
        Self::Responses(Box::new(backend))
    }
}

/// One retained conversation turn supplied at session start or appended to a
/// provider that accepts mid-session history (`L9`).
#[derive(Clone, Debug, PartialEq)]
pub enum HistoryItem {
    /// Spoken or typed person message.
    Person(String),
    /// Prior assistant reply.
    Assistant(String),
    /// Pre-encoded backend conversation item (for example a Responses tool call
    /// or result item under [`Delegation::Responses`]).
    Backend(Value),
}

/// Event allowlist policy for one direction of a WebRTC client data channel (`L19`).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum Permissions {
    /// Allow all events in this direction.
    #[default]
    All,
    /// Allow only the explicitly named event types.
    Only(Vec<String>),
}

/// Client data-channel event permissions for a browser-direct WebRTC session (`L19`).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ClientPermissions {
    /// Events the browser client may send (`allowed_client_events`).
    pub send: Permissions,
    /// Events the browser client may receive (`allowed_server_events`).
    pub receive: Permissions,
}

/// Delegation mode supported by a live machine (`L28`).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum DelegationKind {
    /// Client-handled delegation.
    Client,
    /// Native Decisions model delegation.
    Decisions,
    /// Backend Responses model delegation.
    Responses,
}

/// Context append channel supported by a live machine (`L4`, `L28`).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ContextChannel {
    /// Instruction updates / session instructions channel.
    Instructions,
    /// Private thinking/guidance channel.
    Thinking,
    /// Delegation commentary channel.
    Commentary,
}

/// How a live provider supports cutting an in-progress reply (`L28`).
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub enum CutSupport {
    /// Provider accepts an explicit truncate/cut command.
    Provider,
    /// Provider takes no cut; the machine suppresses remaining audio locally.
    #[default]
    LocalOnly,
}

/// Protocol limits published alongside [`LiveCapabilities`] (`L26`, `L28`).
///
/// Rig does not count tokens; token limits are exposed as data so applications
/// can run their own pre-flight checks.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LiveLimits {
    /// Provider's maximum instruction token budget, when documented.
    pub max_instruction_tokens: Option<u32>,
    /// Provider's maximum single context-append token budget, when documented.
    pub max_append_tokens: Option<u32>,
    /// Maximum startup history items accepted in one setup, when bounded.
    pub max_history_items: Option<usize>,
    /// Minimum backend output-token limit, when enforced.
    pub min_output_tokens: Option<u32>,
}

/// Capabilities declared by a live machine (`L28`).
///
/// Every `false` capability corresponds to a request or setup option the
/// machine refuses with [`LiveError::Unsupported`](super::LiveError::Unsupported)
/// or [`SetupError`].
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct LiveCapabilities {
    /// Delegation modes the provider accepts at session start.
    pub delegation: Vec<DelegationKind>,
    /// Context append channels supported during an active session.
    pub context_channels: Vec<ContextChannel>,
    /// Whether decision items can be created/deleted mid-session.
    pub decision_items: bool,
    /// Whether retained history can be seeded in the startup setup.
    pub history_at_start: bool,
    /// Whether retained history can be appended mid-session.
    pub history_mid_session: bool,
    /// Whether person text input is accepted during a session.
    pub text_input: bool,
    /// Whether reply cuts are sent to the provider or enforced locally.
    pub cut: CutSupport,
    /// Whether transcription/session language can be updated in place.
    pub language_in_place: bool,
    /// Whether output audio muting is supported.
    pub mute: bool,
    /// Microphone input audio formats accepted by this machine.
    pub input_formats: Vec<AudioFormat>,
    /// Output audio formats emitted by this machine.
    pub output_formats: Vec<AudioFormat>,
    /// Protocol limits for application-side pre-flight checks.
    pub limits: LiveLimits,
}

/// Validate that a tool definition's `parameters` is a JSON object schema.
pub(crate) fn validate_tool_object_schema(
    tool: &ToolDefinition,
    field: &'static str,
    case_insensitive_type: bool,
) -> Result<(), SetupError> {
    let Some(obj) = tool.parameters.as_object() else {
        return Err(SetupError::new(
            field,
            tool.name.as_str(),
            "tool parameters must be a JSON object schema",
        ));
    };
    if let Some(kind) = obj.get("type") {
        let ok = kind.as_str().is_some_and(|s| {
            if case_insensitive_type {
                s.eq_ignore_ascii_case("object")
            } else {
                s == "object"
            }
        });
        if !ok {
            return Err(SetupError::new(
                field,
                tool.name.as_str(),
                format!("tool parameters `type` must be `object`, got {kind}"),
            ));
        }
    }
    Ok(())
}

/// Validate a built-in voice name (non-empty ASCII identifier characters).
pub(crate) fn validate_named_voice(name: &str) -> Result<(), SetupError> {
    if name.is_empty()
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(SetupError::new(
            "voice",
            name,
            "voice name must be a non-empty identifier without whitespace",
        ));
    }
    Ok(())
}
