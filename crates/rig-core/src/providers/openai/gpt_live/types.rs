//! OpenAI GPT Live–specific control commands, events, delegation configuration,
//! decision context items, mid-session patches, and telephony/backend event
//! types.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::completion::{Reasoning, ServiceTier, ToolDefinition, Verbosity};
use crate::decision::{DecisionResponse, Question};
use crate::live::{CommandId, LiveError, SetupError, VoiceId};
use crate::message::{ImageDetail, ToolChoice};

/// Minimum and validated backend output-token cap (`>= 16`).
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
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

/// Configuration of a backend Responses model delegated to from a GPT Live
/// voice session.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ResponsesBackend {
    /// Backend Responses model identifier (for example `"gpt-5"`).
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
    /// Extra JSON merged into the startup backend settings (`delegation.responses` by default).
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

/// Where a GPT Live voice model delegates work it does not answer directly.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum Delegation {
    /// Legacy behavior: `Client` when [`crate::live::LiveSetup::tools`] is
    /// non-empty, none otherwise.
    #[default]
    Auto,
    /// No delegation configured.
    None,
    /// Delegate directly to the client application.
    Client,
    /// Delegate routing questions to a Decisions model; the application runs
    /// any resulting work.
    Decisions {
        /// Decisions model identifier.
        model: String,
        /// Typed questions shared with [`crate::decision::Decide`].
        questions: Vec<Question>,
    },
    /// Delegate reasoning and tool execution to a backend Responses model.
    /// A cut is local to playback. The backend still waits for the result of
    /// a tool call even if the reply that announced it was cut.
    Responses(Box<ResponsesBackend>),
}

impl Delegation {
    pub(super) fn questions(&self) -> Option<&[Question]> {
        match self {
            Self::Decisions { questions, .. } => Some(questions),
            _ => None,
        }
    }

    /// Delegate to a backend Responses model.
    #[must_use]
    pub fn responses(backend: ResponsesBackend) -> Self {
        Self::Responses(Box::new(backend))
    }
}

/// Event allowlist policy for one direction of a WebRTC client data channel.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum Permissions {
    /// Allow all events in this direction.
    #[default]
    All,
    /// Allow only the explicitly named event types.
    Only(Vec<String>),
}

/// Client data-channel event permissions for a browser-direct WebRTC session.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ClientPermissions {
    /// Events the browser client may send (`allowed_client_events`).
    pub send: Permissions,
    /// Events the browser client may receive (`allowed_server_events`).
    pub receive: Permissions,
}

/// Context append channel supported by GPT Live.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ContextChannel {
    /// Instruction updates / session instructions channel.
    Instructions,
    /// Private thinking/guidance channel.
    Thinking,
    /// Delegation commentary channel.
    Commentary,
}

/// Provider-level target of a GPT Live session delegation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DelegationTarget {
    /// Delegated directly to the client application.
    Client,
    /// Delegated to a native Decisions model.
    Decisions,
    /// Delegated to a backend Responses model.
    Responses,
    /// Any other provider-reported delegation target.
    Other(String),
}

impl DelegationTarget {
    /// Parse a wire delegation target string.
    #[must_use]
    pub(crate) fn from_wire(raw: &str) -> Self {
        match raw {
            "client" => Self::Client,
            "decisions" => Self::Decisions,
            "responses" => Self::Responses,
            other => Self::Other(other.to_owned()),
        }
    }
}

/// Source event that triggered a provider-initiated native decision when no
/// explicit delegation started it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DecisionSource {
    /// Triggered from an input (person) transcript event.
    InputTranscript {
        /// Provider event type or id that triggered the decision.
        event: String,
    },
    /// Triggered from an output (assistant) transcript event.
    OutputTranscript {
        /// Provider event type or id that triggered the decision.
        event: String,
    },
}

/// Role of a [`DecisionItem`] added to decision context.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DecisionItemRole {
    /// System context or instructions for subsequent decisions.
    System,
    /// User / caller context for subsequent decisions.
    User,
    /// Assistant context for subsequent decisions.
    Assistant,
}

impl DecisionItemRole {
    /// Wire role name expected by OpenAI GPT Live (`"system"`, `"user"`, `"assistant"`).
    #[must_use]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
        }
    }
}

/// One content part inside a [`DecisionItem`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DecisionItemPart {
    /// Plain text content.
    Text(String),
    /// Image content by URL or data URI with optional detail level.
    Image {
        /// Image URL or data URI.
        url: String,
        /// Optional vision detail level.
        detail: Option<ImageDetail>,
    },
}

/// A typed context item added to a GPT Live session's decision context without
/// triggering a decision or speech.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DecisionItem {
    /// Message role for the context item.
    pub role: DecisionItemRole,
    /// Ordered text or image parts.
    pub content: Vec<DecisionItemPart>,
}

impl DecisionItem {
    fn text(role: DecisionItemRole, text: impl Into<String>) -> Self {
        Self {
            role,
            content: vec![DecisionItemPart::Text(text.into())],
        }
    }

    /// Construct a single-text user decision context item.
    #[must_use]
    pub fn user(text: impl Into<String>) -> Self {
        Self::text(DecisionItemRole::User, text)
    }

    /// Construct a single-text system decision context item.
    #[must_use]
    pub fn system(text: impl Into<String>) -> Self {
        Self::text(DecisionItemRole::System, text)
    }

    /// Construct a single-text assistant decision context item.
    #[must_use]
    pub fn assistant(text: impl Into<String>) -> Self {
        Self::text(DecisionItemRole::Assistant, text)
    }
}

/// Tri-state patch for nullable session configuration fields in [`SessionPatch`].
///
/// Distinct from `Option<Option<T>>`: [`Patch::Keep`] omits the field from the
/// update payload, [`Patch::Clear`] writes JSON `null`, and [`Patch::Set`]
/// writes the encoded value.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum Patch<T> {
    /// Leave the provider's current value untouched (omitted on wire).
    #[default]
    Keep,
    /// Explicitly clear the field (`null` on wire).
    Clear,
    /// Replace the field with a new value.
    Set(T),
}

/// Mid-session patch sent via [`GptLiveControl::Update`].
///
/// Updates `session.delegation.responses` on a Responses session. The Live
/// API keeps the voice and frontend instructions immutable. Only custom routes
/// using [`GptLive::with_legacy_wire`](super::GptLive::with_legacy_wire) can
/// patch those fields and send flat backend settings.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SessionPatch {
    /// Backend instructions patch.
    pub instructions: Patch<String>,
    /// Backend tool list patch. Use `Set(vec![])` to remove tools. Live refuses `Clear`.
    pub tools: Patch<Vec<ToolDefinition>>,
    /// Backend tool choice policy patch. Live requires an explicit choice instead of `Clear`.
    pub tool_choice: Patch<ToolChoice>,
    /// Backend parallel tool calls patch.
    pub parallel_tool_calls: Patch<bool>,
    /// Backend output token cap patch.
    pub max_output_tokens: Patch<OutputTokens>,
    /// Backend service tier patch.
    pub service_tier: Patch<ServiceTier>,
    /// Backend reasoning patch.
    pub reasoning: Patch<Reasoning>,
    /// Backend reasoning summary patch.
    pub reasoning_summary: Patch<String>,
    /// Backend verbosity patch.
    pub verbosity: Patch<Verbosity>,
    /// The voice's own instructions (`session.instructions`), or unchanged.
    pub session_instructions: Option<String>,
    /// The voice it speaks with (`session.audio.output.voice`), or
    /// unchanged. A custom id must start with `voice_`.
    pub voice: Option<VoiceId>,
    /// Additional JSON object merged into the `session` update payload. It
    /// may not set or replace a field the typed fields above set. With
    /// [`Delegation::Decisions`], `delegation.decisions.questions` and its
    /// legacy spelling `delegation.questions` are reserved:
    /// replies matched to tracked delegations are checked against the
    /// questions configured when each delegation started.
    pub extra: Option<Value>,
}

/// Decoded telephony/transport event received on a GPT Live session
/// ([`GptLiveEvent::Transport`]).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TransportEvent {
    /// Outbound or inbound call is ringing (`transport.ringing`).
    Ringing {
        /// Provider call identifier, when reported.
        call_id: Option<String>,
    },
    /// Call was answered (`transport.answered`).
    Answered {
        /// Provider call identifier, when reported.
        call_id: Option<String>,
    },
    /// DTMF tone received from the remote caller (`transport.dtmf.received`).
    DtmfReceived {
        /// DTMF digit (`"0"`–`"9"`, `"*"`, `"#"`, `"A"`–`"D"`).
        digit: String,
        /// Tone duration in milliseconds, when reported.
        duration_ms: Option<u64>,
    },
    /// DTMF tone sent toward the remote peer (`transport.dtmf.send`).
    DtmfSend {
        /// DTMF digit.
        digit: String,
        /// Tone duration in milliseconds, when reported.
        duration_ms: Option<u64>,
    },
    /// Transport-level failure reported by the provider (`transport.failed`).
    Failed {
        /// Provider error code, when reported.
        code: Option<String>,
        /// Human-readable failure description.
        message: String,
    },
}

/// Decoded Responses backend stream event received inside a GPT Live session
/// (`response.event` -> [`GptLiveEvent::Backend`]).
#[derive(Clone, Debug, PartialEq)]
pub enum BackendEvent {
    /// Backend response lifecycle event (`response.created`,
    /// `response.in_progress`, `response.completed`, `response.failed`,
    /// `response.incomplete`).
    Lifecycle {
        /// Responses event type (for example `"response.completed"`).
        kind: String,
        /// Resolved response status string, when reported.
        status: Option<String>,
        /// Error description on failure, when reported.
        error: Option<String>,
    },
    /// Incremental text output delta from the backend response.
    TextDelta(String),
    /// Incremental reasoning text or summary delta from the backend response.
    ReasoningDelta(String),
    /// Completed backend tool call (also emitted as [`crate::live::LiveEvent::ToolCall`]).
    ToolCall {
        /// Tool call identifier (`call_id`).
        call: String,
        /// Tool name.
        name: String,
        /// Arguments as the model wrote them, unchecked like those of
        /// [`LiveEvent::ToolCall`](crate::live::LiveEvent::ToolCall).
        arguments: String,
    },
    /// Any other recognized Responses stream event (`kind` + payload).
    Other {
        /// Responses event type.
        kind: String,
        /// Event payload JSON.
        payload: Value,
    },
}

/// Snapshot of a GPT Live session's resolved configuration reported by
/// [`GptLiveEvent::Described`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SessionSnapshot {
    /// Provider session id, when reported.
    pub id: Option<String>,
    /// Resolved session model id, when reported.
    pub model: Option<String>,
    /// Resolved session instructions, when reported.
    pub instructions: Option<String>,
    /// The voice reported at `audio.output.voice`, as a name or an object
    /// with an `id`. The `audio` object stays in [`extra`](Self::extra).
    pub voice: Option<VoiceId>,
    /// Provider session status string (for example `"active"` or `"closed"`).
    pub status: Option<String>,
    /// Whether input audio is currently muted, when reported.
    pub muted: Option<bool>,
    /// Any additional provider fields not mapped to typed fields above.
    pub extra: BTreeMap<String, Value>,
}

/// GPT Live–specific control commands sent via
/// [`LinkSession::native`](crate::session::LinkSession::native) or
/// [`LiveControl::Native`](crate::live::LiveControl::Native).
#[derive(Clone, Debug, PartialEq)]
pub enum GptLiveControl {
    /// Send `session.close` with a command id. Only a matching `session.closed`
    /// acknowledges it. An uncorrelated close still ends the session.
    /// Unlike [`LiveControl::Close`](crate::live::LiveControl::Close), this requires
    /// a ready session and space in the pending receipt table.
    CloseWithReceipt,
    /// Append text to one of the voice's context channels (standing
    /// instructions, private thinking facts, or delegation commentary).
    ///
    /// The provider adds it as input audio arrives. Without any, silence
    /// included, it is never confirmed, and the session expires.
    Context {
        /// Target context channel.
        channel: ContextChannel,
        /// Text to append.
        text: String,
        /// Optional delegation id this append responds to (`None` sends
        /// explicit `null` for commentary on GPT Live).
        about: Option<String>,
    },
    /// Add a typed context item for future native decisions without starting a
    /// decision or asking the voice to speak.
    AddDecisionItem(DecisionItem),
    /// Remove a previously added decision context item by id.
    RemoveDecisionItem(String),
    /// Mute (`true`) or unmute (`false`) provider processing of incoming audio.
    Mute(bool),
    /// Patch resolved session or backend settings in place.
    Update(SessionPatch),
    /// Request a resolved [`SessionSnapshot`] via [`GptLiveEvent::Described`].
    Describe,
    /// Append an input item directly to the Responses backend
    /// (`response.item.create`, without `delegation_id`). The provider can
    /// report a correlated error without promising a positive acknowledgment.
    BackendItem(Value),
    /// Trigger a Responses backend turn (`response.create`) without holding the
    /// voice's speech.
    ///
    /// The command does not distinguish an independent turn from a continuation.
    /// When the `response.created` receipt arrives with a fresh response id and
    /// no delegation id, the turn continues the sole pending Responses delegation
    /// if at least one of its tool calls has been answered and none are waiting.
    /// For an independent turn, wait for that delegation to finish or use a
    /// different session.
    RunBackend,
}

/// GPT Live–specific events emitted inside
/// [`LiveEvent::Native`](crate::live::LiveEvent::Native).
#[derive(Clone, Debug, PartialEq)]
pub enum GptLiveEvent {
    /// The provider delegated work to a client, Decisions model, or Responses
    /// backend.
    Delegated {
        /// Provider delegation identifier.
        delegation: String,
        /// Delegation target mode.
        target: DelegationTarget,
        /// Reply in progress when the delegation was created, if any.
        reply: Option<u64>,
        /// Associated backend response identifier, when reported.
        response: Option<String>,
    },
    /// A native Decisions evaluation completed inside the live session.
    Decided {
        /// Delegation that started this decision, or `None` when triggered
        /// automatically by the provider.
        delegation: Option<String>,
        /// Trigger identifier when provider-initiated.
        trigger: Option<String>,
        /// Transcript source when provider-initiated.
        source: Option<DecisionSource>,
        /// Decoded decision response (shared with [`crate::decision::Decide`]).
        decision: DecisionResponse,
    },
    /// A pending delegation or native decision failed.
    DecisionFailed {
        /// The delegation id, when known.
        delegation: Option<String>,
        /// Why it failed.
        error: LiveError,
    },
    /// A decision context item was added by [`GptLiveControl::AddDecisionItem`].
    DecisionItemAdded {
        /// Correlated command id.
        command: CommandId,
        /// Provider-assigned item id, when included in the receipt.
        item: Option<String>,
    },
    /// A decision context item was removed by [`GptLiveControl::RemoveDecisionItem`].
    DecisionItemRemoved {
        /// Correlated command id.
        command: CommandId,
        /// Removed item id.
        item: String,
    },
    /// Input audio mute state changed after [`GptLiveControl::Mute`].
    Muted(bool),
    /// A session configuration report confirms only the settings it includes.
    /// The machine emits this event only when at least one of `command` and
    /// `snapshot` is `Some`.
    Described {
        /// The [`GptLiveControl::Update`] or [`GptLiveControl::Describe`]
        /// the report answers, after its [`LiveEvent::Accepted`](crate::live::LiveEvent::Accepted).
        /// `None` for an unsolicited report or a final close receipt.
        command: Option<CommandId>,
        /// The session as reported, or `None` where a correlated report
        /// held no session object.
        snapshot: Option<SessionSnapshot>,
    },
    /// A Responses backend event received inside a live session
    /// (`response.event`).
    Backend {
        /// Associated delegation id, when reported.
        delegation: Option<String>,
        /// Associated backend response id, when reported.
        response: Option<String>,
        /// Decoded Responses stream event.
        event: BackendEvent,
    },
    /// Decoded telephony/transport event (`transport.*`).
    Transport(TransportEvent),
    /// Informational notification from the provider (`info`).
    Info {
        /// Provider info code, when reported.
        code: Option<String>,
        /// Informational message.
        message: String,
    },
}
