//! JSON command & event protocol exchanged over non-blocking channels between
//! the UI/Canvas layer and the `rig-native-voice` runtime.
//!
//! Zero keystroke synthesis, zero Bevy/UI dependencies:
//! - UI -> Voice sends [`VoiceControlCommand`].
//! - Voice -> UI emits [`VoiceOutputEvent`], including correlated
//!   [`UiCommandEnvelope`] tool requests whose `resolved_quotes` and
//!   `combined_verbatim_text` are resolved **authoritatively by the voice
//!   controller** from [`crate::utterance::UtteranceRing`] (never model
//!   paraphrase!).

use std::time::Duration;

use rig_core::completion::ToolDefinition;
use rig_core::live::{CutSupport, ReplyEndReason, ReplyStatus};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::adapter::{CutOutcome, ProviderProfile, ToolCallSurvival, VoiceProviderKind};
use crate::audio::MicMode;
use crate::utterance::{
    MarkId, OnsetContext, ResolvedUtteranceQuote, ResolvedUtteranceSpan, SealedUtterance,
    UtteranceId, UtteranceLookupError, UtteranceMark, UtteranceRegister, UtteranceSpanQuery,
};
use crate::vad::VoiceActivity;

/// Explicit structured target/recipient parsed from a `rig_ui_action` call.
///
/// Kept distinct from UI focus so viewing another pane/reviewer never silently
/// retargets a draft or worker operation.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ActionRecipient {
    /// Target host identity (e.g. `"local"` or VM alias/key).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host: Option<String>,
    /// Target top-level Rig session identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session: Option<String>,
    /// Target agent/thread identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
    /// Target draft identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_id: Option<String>,
    /// Optional draft revision expected by the caller.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_revision: Option<u64>,
    /// Original JSON value supplied by the model for full auditability.
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub raw: Value,
}

/// Correlated JSON action request sent from the voice controller to the UI.
///
/// When the model references retrospective speech (`quoted_span_ids` or
/// `quoted_span_query`), the voice controller resolves those handles against
/// [`crate::utterance::UtteranceRing`] BEFORE emitting this envelope. The UI
/// must copy quoted text strictly from `resolved_quotes` /
/// `combined_verbatim_text`, never from any model-authored paraphrase.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiCommandEnvelope {
    /// Controller-assigned monotonic correlation ID. Echo back in [`UiActionResponse`].
    pub request_id: u64,
    /// Provider's tool call ID.
    pub call_id: String,
    /// Provider's reply ID that issued the tool call.
    pub reply_id: u64,
    /// Provider active when the tool call was issued.
    pub provider: VoiceProviderKind,
    /// Registered tool name (e.g. `"rig_ui_action"` or a Canvas-supplied command tool).
    pub tool_name: String,
    /// Resolved operation identifier (e.g. `"draft.create"`, `"draft.send_literal"`,
    /// `"view.pin"`, `"worker.stop_turn"`).
    pub operation: String,
    /// Structured JSON arguments for `operation`.
    pub args: Value,
    /// Explicit structured recipient/target, when provided.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipient: Option<ActionRecipient>,
    /// Visible UI context snapshot captured at speech onset (never replaced by
    /// post-speech focus changes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<OnsetContext>,
    /// Ordered utterance handles resolved for this action.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub quoted_span_ids: Vec<UtteranceId>,
    /// Authoritative verbatim user utterances copied directly from the
    /// controller's [`crate::utterance::UtteranceRing`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub resolved_quotes: Vec<ResolvedUtteranceQuote>,
    /// Exact verbatim joined quote text (populated when `resolved_quotes` is
    /// non-empty). Never synthesized or paraphrased by the live model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub combined_verbatim_text: Option<String>,
    /// True if any resolved quote or onset snapshot carries remote/mixed provenance.
    #[serde(default)]
    pub contains_remote_or_mixed: bool,
    /// Raw JSON arguments received from the model for inspection/debugging.
    pub raw_arguments: Value,
}

/// Correlated JSON response sent from the UI back to the voice controller for
/// a [`UiCommandEnvelope`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiActionResponse {
    /// Matches [`UiCommandEnvelope::request_id`].
    pub request_id: u64,
    /// Whether the UI/owner executed the operation successfully.
    pub ok: bool,
    /// Structured JSON outcome payload returned to the live model.
    #[serde(default)]
    pub payload: Value,
    /// Optional error message when `ok == false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl UiActionResponse {
    /// Construct a successful JSON action response.
    #[must_use]
    pub fn ok(request_id: u64, payload: Value) -> Self {
        Self {
            request_id,
            ok: true,
            payload,
            error: None,
        }
    }

    /// Construct a refused/failed JSON action response.
    #[must_use]
    pub fn err(request_id: u64, message: impl Into<String>, payload: Value) -> Self {
        Self {
            request_id,
            ok: false,
            payload,
            error: Some(message.into()),
        }
    }
}

/// Snapshot of the voice runtime's live status for UI indicators.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct VoiceRuntimeStatus {
    /// Current microphone/listening mode.
    pub mic_mode: MicMode,
    /// Whether push-to-talk is currently held down.
    pub ptt_active: bool,
    /// Whether the microphone stream is physically open.
    pub mic_stream_open: bool,
    /// Whether the local VAD currently hears speech.
    pub local_speaking: bool,
    /// Active provider kind, if connected or connecting.
    pub active_provider: Option<VoiceProviderKind>,
    /// Active provider model ID, if connected.
    pub active_model: Option<String>,
    /// Whether the live provider handshake has completed (`Ready`).
    pub provider_ready: bool,
    /// Whether assistant audio is currently playing or queued locally.
    pub assistant_speaking: bool,
    /// Number of sealed user utterances currently retained in the bounded ring.
    pub retained_utterances: usize,
}

/// Commands sent from UI/Canvas into the voice runtime over a non-blocking
/// channel (`try_send` or async `send`).
#[derive(Clone, Debug)]
pub enum VoiceControlCommand {
    /// Change microphone mode (`Off` physically drops the hardware stream).
    SetMicMode(MicMode),
    /// Press or release push-to-talk (`true` = talking, `false` = release & `EndOfSpeech`).
    SetPushToTalk(bool),
    /// Immediately flush local speaker playback and issue an honest provider cut.
    /// Leaves all worker tasks untouched!
    LocalHush,
    /// Switch live provider at runtime while preserving utterance ring, marks,
    /// registers, bounded recap, and onset context.
    SwitchProvider {
        /// Target provider profile to connect.
        profile: ProviderProfile,
        /// Optional minimal Rig-authored recap override (replaces transcript replay).
        recap_override: Option<String>,
    },
    /// Reconnect the currently configured provider profile (e.g. after network loss).
    Reconnect,
    /// Push the latest visible UI context snapshot so speech onset captures it
    /// without blocking the UI thread.
    UpdateOnsetContext(OnsetContext),
    /// Replace the dynamic set of UI-registered `ToolDefinition`s (merged with
    /// voice-local tools on the next connect/switch).
    UpdateTools(Vec<ToolDefinition>),
    /// Return the JSON result of a [`UiCommandEnvelope`] back to the voice runtime.
    ActionResult(UiActionResponse),
    /// Inject a typed user message directly into the live conversational session.
    SendText(String),
    /// Place a conversational mark at the current utterance boundary.
    SetMark {
        /// Optional mark name.
        name: Option<String>,
    },
    /// Save an utterance span into a named register.
    SaveRegister {
        /// Register name.
        name: String,
        /// Query selecting utterances to pin.
        query: UtteranceSpanQuery,
    },
    /// Resolve a retrospective utterance span on behalf of keyboard/UI callers
    /// (exposes the exact same utterance objects without requiring voice).
    ResolveUtterances {
        /// Caller correlation ID echoed in [`VoiceOutputEvent::UtterancesResolved`].
        request_id: u64,
        /// Span query.
        query: UtteranceSpanQuery,
    },
    /// Purge remote/VM-tagged utterances and clear transcript recap (call on VM detach).
    PurgeRemoteMaterial,
    /// Cleanly close the live socket, physically drop mic & speaker streams, and exit.
    Shutdown,
}

/// Events emitted by the voice runtime to UI/Canvas over a non-blocking channel
/// (`try_recv` + wake callback).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum VoiceOutputEvent {
    /// Updated voice runtime status snapshot.
    StatusChanged(VoiceRuntimeStatus),
    /// Provider handshake completed and session is ready.
    Ready {
        /// Active provider kind.
        provider: VoiceProviderKind,
        /// Provider session id, if reported.
        session_id: Option<String>,
        /// Active model id.
        model: String,
        /// Honest cut support of this provider.
        cut_support: CutSupportKind,
        /// Honest tool-call survival contract of this provider.
        tool_call_survival: ToolCallSurvival,
    },
    /// Local VAD activity transition.
    MicActivity {
        /// Speech start or end.
        activity: VoiceActivity,
        /// Stream position in milliseconds.
        at_ms: u64,
    },
    /// Live user transcript delta or final from the provider.
    Heard {
        /// Transcribed text.
        text: String,
        /// Whether this is a provider final.
        done: bool,
    },
    /// One verbatim user utterance sealed into the bounded retrospective ring.
    UtteranceSealed(SealedUtterance),
    /// Conversational mark placed.
    MarkSet(UtteranceMark),
    /// Named register saved.
    RegisterSaved(UtteranceRegister),
    /// Response to [`VoiceControlCommand::ResolveUtterances`].
    UtterancesResolved {
        /// Matches the request's `request_id`.
        request_id: u64,
        /// Authoritative verbatim span or explicit lookup error.
        result: Result<ResolvedUtteranceSpan, UtteranceLookupError>,
    },
    /// Assistant reply started.
    ReplyStarted {
        /// Session-local reply number.
        reply: u64,
    },
    /// Assistant spoken transcript delta or final.
    Said {
        /// Reply id.
        reply: u64,
        /// Text delta or full transcript.
        text: String,
        /// Whether this is final.
        done: bool,
    },
    /// Assistant reply ended.
    ReplyEnded {
        /// Reply id.
        reply: u64,
        /// Completion/cut status string.
        status: String,
        /// Boundary reason string.
        reason: String,
    },
    /// Local hush executed immediately on the local speaker.
    LocalHushed {
        /// Active reply id that was hushed, if any.
        reply: Option<u64>,
        /// Exact milliseconds of reply audio actually played before silence.
        played_ms: u64,
    },
    /// Provider settled a playback cut.
    CutSettled {
        /// Reply id that was cut.
        reply: u64,
        /// Honest cut outcome (`ServerTruncated` vs `LocalOnlyNotTruncated`).
        outcome: CutOutcome,
    },
    /// Runtime provider switch completed.
    ProviderSwitched {
        /// Previous provider, if any.
        from: Option<VoiceProviderKind>,
        /// New active provider.
        to: VoiceProviderKind,
        /// Number of sealed utterances preserved untouched in the ring.
        preserved_utterances: usize,
        /// Number of marks preserved untouched in the ring.
        preserved_marks: usize,
    },
    /// Correlated JSON action request for UI/Canvas to execute and answer via
    /// [`VoiceControlCommand::ActionResult`].
    ActionRequest(UiCommandEnvelope),
    /// Provider disconnected or failed; local mic/utterance state remains alive
    /// for voice-only recovery or reconnect.
    ProviderDisconnected {
        /// Provider that disconnected.
        provider: VoiceProviderKind,
        /// Sanitized reason.
        reason: String,
    },
    /// Non-fatal operational error (audio device error, provider error, etc.).
    Error {
        /// Human-readable sanitized diagnostic.
        message: String,
    },
    /// Clean shutdown completed and hardware audio streams released.
    ShutdownComplete,
}

/// Serializable mirror of [`CutSupport`] for JSON event payloads.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CutSupportKind {
    /// Wire carries no audio playback.
    None,
    /// Provider truncates its own conversation record on cut.
    Provider,
    /// Playback cut is enforced locally only.
    LocalOnly,
}

impl From<CutSupport> for CutSupportKind {
    fn from(value: CutSupport) -> Self {
        match value {
            CutSupport::None => Self::None,
            CutSupport::Provider => Self::Provider,
            CutSupport::LocalOnly => Self::LocalOnly,
        }
    }
}

/// Format [`ReplyStatus`] stably for JSON UI events.
#[must_use]
pub fn format_reply_status(status: ReplyStatus) -> String {
    format!("{status:?}").to_ascii_lowercase()
}

/// Format [`ReplyEndReason`] stably for JSON UI events.
#[must_use]
pub fn format_reply_end_reason(reason: ReplyEndReason) -> String {
    format!("{reason:?}").to_ascii_lowercase()
}

/// Convert `Duration` to saturated milliseconds.
#[must_use]
pub fn duration_ms(d: Duration) -> u64 {
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX)
}

/// Re-export `MarkId` check helper.
#[must_use]
pub const fn mark_id(raw: u64) -> MarkId {
    MarkId(raw)
}
