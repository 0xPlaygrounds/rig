//! Honest 4-provider live-voice adapter (`GptLive`, `OpenAiRealtime`,
//! `GeminiLive`, `GrokVoice`) over `rig-core::live`, with explicit provider
//! semantics, optional `GptLive` `Utterances` wiring, and context-preserving
//! [`ProviderFailover`].
//!
//! Preserves all distinct provider paths without substituting one for another:
//! - [`VoiceProviderKind::GptLive`]: OpenAI `/v1/live/sessions`, `CutSupport::LocalOnly`,
//!   `ToolCallSurvival::ClientRetiredBackendSurvivesCut`, wired `Utterances`.
//! - [`VoiceProviderKind::OpenAiRealtime`]: OpenAI `/v1/realtime`, `CutSupport::Provider`,
//!   `ToolCallSurvival::HeldUntilCompletedRetiredOnCut`.
//! - [`VoiceProviderKind::GeminiLive`]: Google `BidiGenerateContent`, `CutSupport::LocalOnly`,
//!   `ToolCallSurvival::RetiredOnAnyReplyEnd`, opaque server `ResumptionHandle`.
//! - [`VoiceProviderKind::GrokVoice`]: xAI `/v1/realtime` (`xai::DIALECT`),
//!   `CutSupport::Provider`, `ToolCallSurvival::HeldUntilCompletedRetiredOnCut`.

use std::collections::VecDeque;
use std::fmt;
use std::ops::ControlFlow;
use std::time::Duration;

use bytes::Bytes;
use rig_core::error::{EncodeError, ProviderError};
use rig_core::link::socket::Sockets;
use rig_core::live::{
    AudioChunk, AudioFormat, CallEnd, CommandId, CutSupport, HistoryItem, LiveControl, LiveError,
    LiveEvent, LiveMedia, LiveSetup, ReplyBoundary, ReplyEndReason, ReplyStatus, SetupError,
    UtteranceClose, Utterances, Voice, VoiceId,
};
use rig_core::providers::gemini::GeminiConfig;
use rig_core::providers::gemini::live::{GeminiLive, GeminiLiveEvent};
use rig_core::providers::openai::gpt_live::{
    BackendEvent, Delegation, GptLive, GptLiveControl, GptLiveEvent, ResponsesBackend,
};
use rig_core::providers::openai::realtime::Realtime;
use rig_core::providers::openai::{GPT_LIVE_1_1, OpenAIConfig};
use rig_core::providers::xai;
use rig_core::session::{Clock as SessionClock, LinkSession};
use rig_core::wire::Secret;
use rig_core::ws_client::WebSocketClientExt;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::resample::{Pcm16Resampler, PcmRate, ResampleError};
use crate::vad::{BargeInDetector, VoiceActivityEvent};

/// Responses model behind GPT Live's tool calls unless the profile or
/// `RIG_VOICE_GPT_LIVE_BACKEND_MODEL` names another.
pub const GPT_LIVE_DEFAULT_BACKEND_MODEL: &str = "gpt-5.4-mini";

/// Supported live-voice providers in Native Rig.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceProviderKind {
    /// OpenAI GPT Live (`/v1/live/sessions`).
    GptLive,
    /// OpenAI Realtime (`/v1/realtime`). Distinct from GPT Live and Grok Voice.
    OpenAiRealtime,
    /// Google Gemini Live (`BidiGenerateContent`).
    GeminiLive,
    /// xAI Grok Voice Agent (`/v1/realtime` with `xai::DIALECT`).
    GrokVoice,
}

impl VoiceProviderKind {
    /// Parse a user-supplied provider name (e.g. from `:voice switch <provider>`
    /// or `RIG_VOICE_PROVIDER`).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "gpt" | "gpt_live" | "gpt-live" | "gptlive" | "openai_live" | "openai-live" => {
                Some(Self::GptLive)
            }
            "openai_realtime" | "openai-realtime" | "realtime" | "openai" => {
                Some(Self::OpenAiRealtime)
            }
            "gemini_live" | "gemini-live" | "gemini" | "google" => Some(Self::GeminiLive),
            "grok_voice" | "grok-voice" | "grok" | "xai" | "xai_grok" | "xai-grok" => {
                Some(Self::GrokVoice)
            }
            _ => None,
        }
    }

    /// Stable lowercase identifier for telemetry, UI status, and reports.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GptLive => "gpt_live",
            Self::OpenAiRealtime => "openai_realtime",
            Self::GeminiLive => "gemini_live",
            Self::GrokVoice => "grok_voice",
        }
    }

    /// Default wire microphone PCM16 sample rate expected by this provider.
    #[must_use]
    pub const fn wire_input_rate(self) -> PcmRate {
        match self {
            Self::GptLive | Self::OpenAiRealtime | Self::GrokVoice => PcmRate::Hz24000,
            Self::GeminiLive => PcmRate::Hz16000,
        }
    }

    /// Wire assistant audio PCM16 sample rate emitted by this provider.
    #[must_use]
    pub const fn wire_output_rate(self) -> PcmRate {
        match self {
            Self::GptLive | Self::OpenAiRealtime | Self::GeminiLive | Self::GrokVoice => {
                PcmRate::Hz24000
            }
        }
    }

    /// Verified playback-cut capability of this provider.
    #[must_use]
    pub const fn cut_support(self) -> CutSupport {
        match self {
            Self::OpenAiRealtime | Self::GrokVoice => CutSupport::Provider,
            Self::GptLive | Self::GeminiLive => CutSupport::LocalOnly,
        }
    }

    /// Verified tool-call survival contract across reply ends and playback cuts.
    #[must_use]
    pub const fn tool_call_survival(self) -> ToolCallSurvival {
        match self {
            Self::GeminiLive => ToolCallSurvival::RetiredOnAnyReplyEnd,
            Self::OpenAiRealtime | Self::GrokVoice => {
                ToolCallSurvival::HeldUntilCompletedRetiredOnCut
            }
            Self::GptLive => ToolCallSurvival::ClientRetiredBackendSurvivesCut,
        }
    }

    /// Whether this provider issues opaque server-side resumption handles.
    #[must_use]
    pub const fn supports_server_resumption_handle(self) -> bool {
        matches!(self, Self::GeminiLive)
    }

    /// Whether `rig-core` wires built-in `Utterances` assembly on this provider's machine.
    #[must_use]
    pub const fn has_native_utterance_tracker(self) -> bool {
        matches!(self, Self::GptLive)
    }

    /// Recommended default model id for this provider.
    #[must_use]
    pub const fn default_model(self) -> &'static str {
        match self {
            Self::GptLive => GPT_LIVE_1_1,
            Self::OpenAiRealtime => "gpt-realtime-mini",
            Self::GeminiLive => "gemini-2.5-flash-native-audio-latest",
            Self::GrokVoice => xai::GROK_VOICE_LATEST,
        }
    }
}

/// Honest outcome of cutting an in-progress assistant reply.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CutOutcome {
    /// Provider truncated its server-side conversation record to `played_ms`
    /// (`OpenAiRealtime` / `GrokVoice`).
    ServerTruncated {
        /// Milliseconds of reply audio retained by the server.
        played_ms: u64,
    },
    /// Playback was cut locally only; the provider does not truncate server
    /// audio history (`GptLive` & `GeminiLive`, or Realtime/Grok when no
    /// unheard audio was queued).
    LocalOnlyNotTruncated {
        /// Milliseconds of reply audio played locally before the cut.
        played_ms: u64,
    },
}

/// Verified provider contract describing when announced tool calls survive vs
/// retire across reply ends and playback cuts.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolCallSurvival {
    /// Gemini Live: any reply end (completed, interrupted, or cut) retires pending calls.
    RetiredOnAnyReplyEnd,
    /// OpenAI Realtime & xAI Grok Voice: calls survive normal completion until answered,
    /// but retire on cut/cancel.
    HeldUntilCompletedRetiredOnCut,
    /// OpenAI GPT Live: client delegations retire on cut, while Responses-backend calls
    /// survive cuts.
    ClientRetiredBackendSurvivesCut,
    /// One GPT Live Responses-backend function call: it survives reply ends and
    /// playback cuts, and the backend waits for exactly one result.
    BackendSurvivesCut,
}

/// Redacted wrapper around Gemini Live's opaque session-resumption handle.
///
/// Never exposes the token in `Debug` output so session-bearing handles cannot
/// leak into logs.
#[derive(Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct ResumptionHandle(String);

impl ResumptionHandle {
    /// Wrap a non-empty opaque resumption handle.
    #[must_use]
    pub fn new(handle: impl Into<String>) -> Option<Self> {
        let s = handle.into();
        if s.trim().is_empty() {
            None
        } else {
            Some(Self(s))
        }
    }

    /// Expose the raw handle strictly at the wire setup boundary.
    #[must_use]
    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for ResumptionHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ResumptionHandle(<redacted>)")
    }
}

/// Speaker attribution for a [`TranscriptTurn`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TranscriptSpeaker {
    /// Spoken or typed user utterance.
    User,
    /// Assistant reply.
    Assistant,
}

/// One bounded transcript turn retained for reconnect or provider-switch recap.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct TranscriptTurn {
    /// Who produced this turn.
    pub speaker: TranscriptSpeaker,
    /// Clean non-empty text of the turn.
    pub text: String,
}

/// Retention bounds for [`TranscriptSummary`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SummaryLimits {
    /// Maximum number of recent turns retained.
    pub max_turns: usize,
    /// Maximum total UTF-8 characters across all retained turns.
    pub max_chars: usize,
}

impl Default for SummaryLimits {
    fn default() -> Self {
        Self {
            max_turns: 12,
            max_chars: 2_400,
        }
    }
}

/// Bounded ring buffer of recent conversation turns for reconnect and runtime
/// cross-provider switching.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct TranscriptSummary {
    limits: SummaryLimits,
    turns: VecDeque<TranscriptTurn>,
    total_chars: usize,
}

impl Default for TranscriptSummary {
    fn default() -> Self {
        Self::new(SummaryLimits::default())
    }
}

impl TranscriptSummary {
    /// Create an empty summary bounded by `limits`.
    #[must_use]
    pub fn new(limits: SummaryLimits) -> Self {
        Self {
            limits,
            turns: VecDeque::new(),
            total_chars: 0,
        }
    }

    /// Configured retention bounds.
    #[must_use]
    pub const fn limits(&self) -> SummaryLimits {
        self.limits
    }

    /// Number of retained turns.
    #[must_use]
    pub fn len(&self) -> usize {
        self.turns.len()
    }

    /// Whether no turns have been recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.turns.is_empty()
    }

    /// Total UTF-8 character count across retained turns.
    #[must_use]
    pub const fn total_chars(&self) -> usize {
        self.total_chars
    }

    /// Clear all retained turns (e.g. when detaching from an ephemeral remote context).
    pub fn clear(&mut self) {
        self.turns.clear();
        self.total_chars = 0;
    }

    /// Inspect retained turns in chronological order.
    pub fn turns(&self) -> impl Iterator<Item = &TranscriptTurn> {
        self.turns.iter()
    }

    /// Record a new turn, coalescing adjacent turns only when `replace_last`
    /// is true (e.g. a `done: true` transcript replacing streamed deltas), and
    /// enforcing both `max_turns` and `max_chars` strictly.
    pub fn record(&mut self, speaker: TranscriptSpeaker, text: &str, replace_last: bool) {
        let trimmed = text.trim();
        if trimmed.is_empty() || self.limits.max_turns == 0 || self.limits.max_chars == 0 {
            return;
        }

        let bounded = truncate_chars(trimmed, self.limits.max_chars);
        let bounded_len = bounded.chars().count();

        if replace_last
            && let Some(last) = self.turns.back_mut()
            && last.speaker == speaker
        {
            self.total_chars = self.total_chars.saturating_sub(last.text.chars().count());
            last.text = bounded;
            self.total_chars = self.total_chars.saturating_add(bounded_len);
        } else {
            self.turns.push_back(TranscriptTurn {
                speaker,
                text: bounded,
            });
            self.total_chars = self.total_chars.saturating_add(bounded_len);
        }

        self.evict_excess();
    }

    /// Append a delta fragment to the latest turn of `speaker`, or start a new
    /// turn if the previous turn belongs to a different speaker.
    pub fn append_delta(&mut self, speaker: TranscriptSpeaker, delta: &str) {
        if delta.is_empty() || self.limits.max_turns == 0 || self.limits.max_chars == 0 {
            return;
        }

        if let Some(last) = self.turns.back_mut()
            && last.speaker == speaker
        {
            let prev_len = last.text.chars().count();
            last.text.push_str(delta);
            if last.text.chars().count() > self.limits.max_chars {
                last.text = truncate_tail_chars(&last.text, self.limits.max_chars);
            }
            let new_len = last.text.chars().count();
            self.total_chars = self
                .total_chars
                .saturating_sub(prev_len)
                .saturating_add(new_len);
            self.evict_excess();
            return;
        }

        self.record(speaker, delta, false);
    }

    /// Convert retained turns into `rig_core::live::HistoryItem` entries for
    /// providers supporting `LiveSetup::history` (`GptLive`, fresh `GeminiLive`).
    #[must_use]
    pub fn to_history_items(&self) -> Vec<HistoryItem> {
        self.turns
            .iter()
            .map(|turn| match turn.speaker {
                TranscriptSpeaker::User => HistoryItem::Person(turn.text.clone()),
                TranscriptSpeaker::Assistant => HistoryItem::Assistant(turn.text.clone()),
            })
            .collect()
    }

    /// Render a compact plain-text recap block for providers that do not
    /// accept `LiveSetup::history` (`OpenAiRealtime`, `GrokVoice`).
    #[must_use]
    pub fn render_replay_block(&self) -> Option<String> {
        if self.turns.is_empty() {
            return None;
        }
        let mut out = String::from(
            "[Prior conversation recap (context only; do not re-execute past commands)]\n",
        );
        for turn in &self.turns {
            let label = match turn.speaker {
                TranscriptSpeaker::User => "User",
                TranscriptSpeaker::Assistant => "Assistant",
            };
            out.push_str(label);
            out.push_str(": ");
            out.push_str(&turn.text);
            out.push('\n');
        }
        Some(out)
    }

    fn evict_excess(&mut self) {
        while self.turns.len() > self.limits.max_turns
            || (self.total_chars > self.limits.max_chars && self.turns.len() > 1)
        {
            if let Some(dropped) = self.turns.pop_front() {
                self.total_chars = self
                    .total_chars
                    .saturating_sub(dropped.text.chars().count());
            } else {
                break;
            }
        }
    }
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

fn truncate_tail_chars(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    let skip = count.saturating_sub(max_chars);
    text.chars().skip(skip).collect()
}

/// Cross-reconnect and cross-provider resumption state.
///
/// - For **Gemini Live**, carries the latest opaque `sessionResumption` handle
///   across reconnects (falling back to `summary` if no handle is present).
/// - For **GPT Live**, seeds `LiveSetup::history`.
/// - For **OpenAI Realtime** and **xAI Grok Voice**, appends a compact recap
///   block to instructions (never replaying prior commands).
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct ResumptionState {
    /// Bounded transcript recap preserved across reconnects and provider switches.
    pub summary: TranscriptSummary,
    /// Latest Gemini Live opaque resumption handle, if issued.
    pub gemini_handle: Option<ResumptionHandle>,
}

impl ResumptionState {
    /// Construct empty resumption state with explicit summary bounds.
    #[must_use]
    pub fn with_limits(limits: SummaryLimits) -> Self {
        Self {
            summary: TranscriptSummary::new(limits),
            gemini_handle: None,
        }
    }

    /// Record a completed user utterance into the bounded recap.
    pub fn record_user(&mut self, text: &str) {
        self.summary.record(TranscriptSpeaker::User, text, false);
    }

    /// Record a completed assistant utterance into the bounded recap.
    pub fn record_assistant(&mut self, text: &str) {
        self.summary
            .record(TranscriptSpeaker::Assistant, text, false);
    }

    /// Store a newly issued Gemini Live resumption handle.
    pub fn set_gemini_handle(&mut self, handle: impl Into<String>) {
        if let Some(wrapped) = ResumptionHandle::new(handle) {
            self.gemini_handle = Some(wrapped);
        }
    }

    /// Expose the stored Gemini Live resumption handle for wire setup.
    #[must_use]
    pub fn gemini_handle(&self) -> Option<&str> {
        self.gemini_handle.as_ref().map(ResumptionHandle::expose)
    }

    /// Project this resumption state onto a [`LiveSetup`] for `target`.
    #[must_use]
    pub fn apply_to_setup(
        &self,
        target: VoiceProviderKind,
        base: &LiveSetup,
        recap_override: Option<&str>,
    ) -> LiveSetup {
        let mut setup = base.clone();
        if let Some(override_text) = recap_override.map(str::trim).filter(|s| !s.is_empty()) {
            if !setup.instructions.is_empty() && !setup.instructions.ends_with('\n') {
                setup.instructions.push('\n');
            }
            setup.instructions.push_str("\n[Active Rig recap]\n");
            setup.instructions.push_str(override_text);
            setup.instructions.push('\n');
            return setup;
        }

        match target {
            VoiceProviderKind::GptLive => {
                if setup.history.is_empty() && !self.summary.is_empty() {
                    setup.history = self.summary.to_history_items();
                }
            }
            VoiceProviderKind::GeminiLive => {
                // Only seed startup history on fresh Gemini sessions without a server handle.
                if self.gemini_handle.is_none()
                    && setup.history.is_empty()
                    && !self.summary.is_empty()
                {
                    setup.history = self.summary.to_history_items();
                }
            }
            VoiceProviderKind::OpenAiRealtime | VoiceProviderKind::GrokVoice => {
                // Realtime / Grok reject `LiveSetup::history`; append compact recap to instructions.
                setup.history.clear();
                if let Some(replay) = self.summary.render_replay_block() {
                    if !setup.instructions.is_empty() && !setup.instructions.ends_with('\n') {
                        setup.instructions.push('\n');
                    }
                    setup.instructions.push('\n');
                    setup.instructions.push_str(&replay);
                }
            }
        }
        setup
    }
}

/// API credentials for live-voice providers. Redacted in `Debug`.
#[derive(Clone, Default)]
pub struct ProviderCredentials {
    /// OpenAI API key used by [`VoiceProviderKind::GptLive`] and
    /// [`VoiceProviderKind::OpenAiRealtime`].
    pub openai_api_key: Option<Secret>,
    /// Google Gemini API key used by [`VoiceProviderKind::GeminiLive`].
    pub gemini_api_key: Option<Secret>,
    /// xAI API key used by [`VoiceProviderKind::GrokVoice`].
    pub xai_api_key: Option<Secret>,
}

impl ProviderCredentials {
    /// Read any available provider keys from environment variables
    /// (`OPENAI_API_KEY`, `GEMINI_API_KEY` / `GOOGLE_API_KEY`, `XAI_API_KEY`).
    /// Never fails when one or more keys are absent.
    #[must_use]
    pub fn from_env() -> Self {
        let non_empty = |var: &str| {
            std::env::var(var)
                .ok()
                .map(|v| v.trim().to_owned())
                .filter(|v| !v.is_empty())
                .map(Secret::from)
        };
        Self {
            openai_api_key: non_empty("OPENAI_API_KEY"),
            gemini_api_key: non_empty("GEMINI_API_KEY").or_else(|| non_empty("GOOGLE_API_KEY")),
            xai_api_key: non_empty("XAI_API_KEY"),
        }
    }

    /// Whether credentials are present for `kind`.
    #[must_use]
    pub fn has_key(&self, kind: VoiceProviderKind) -> bool {
        match kind {
            VoiceProviderKind::GptLive | VoiceProviderKind::OpenAiRealtime => {
                self.openai_api_key.is_some()
            }
            VoiceProviderKind::GeminiLive => self.gemini_api_key.is_some(),
            VoiceProviderKind::GrokVoice => self.xai_api_key.is_some(),
        }
    }

    /// Return the highest-priority provider that currently has credentials configured
    /// (`GptLive` -> `OpenAiRealtime` -> `GeminiLive` -> `GrokVoice`).
    #[must_use]
    pub fn preferred_provider(&self) -> Option<VoiceProviderKind> {
        [
            VoiceProviderKind::GptLive,
            VoiceProviderKind::OpenAiRealtime,
            VoiceProviderKind::GeminiLive,
            VoiceProviderKind::GrokVoice,
        ]
        .into_iter()
        .find(|&kind| self.has_key(kind))
    }
}

impl fmt::Debug for ProviderCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProviderCredentials")
            .field("openai_api_key", &self.openai_api_key.is_some())
            .field("gemini_api_key", &self.gemini_api_key.is_some())
            .field("xai_api_key", &self.xai_api_key.is_some())
            .finish()
    }
}

/// Connection and machine configuration for one live voice provider.
#[derive(Clone, Debug)]
pub struct ProviderProfile {
    /// Which live voice provider this profile dials.
    pub kind: VoiceProviderKind,
    /// Model identifier (defaults to [`VoiceProviderKind::default_model`]).
    pub model: String,
    /// Optional custom HTTP/WS base URL (for fakes, proxies, or regional roots).
    pub base_url: Option<String>,
    /// Optional voice override applied to `LiveSetup::voice`.
    pub voice: Option<VoiceId>,
    /// GPT Live delegation mode. Defaults to a Responses backend running
    /// [`GPT_LIVE_DEFAULT_BACKEND_MODEL`]: a `client` delegation names no
    /// tool, so only a backend makes structured voice tool calls.
    pub gpt_live_delegation: Option<Delegation>,
    /// Optional GPT Live reply boundary overrides (e.g. `hold_for_backend: true`).
    pub gpt_live_reply_boundary: Option<ReplyBoundary>,
    /// Optional `rig-core` [`Utterances`] config wired directly on `GptLive`
    /// (and mirrored client-side on other providers).
    pub utterances: Option<Utterances>,
    /// Whether Gemini Live requests server resumption handles (default `true`).
    pub gemini_enable_resumption: bool,
    /// Whether OpenAI Realtime / Grok Voice uses manual turn commit instead of
    /// server VAD.
    pub realtime_manual_turns: bool,
}

impl ProviderProfile {
    /// Create a profile with sensible defaults for `kind`.
    #[must_use]
    pub fn new(kind: VoiceProviderKind) -> Self {
        Self {
            kind,
            model: kind.default_model().to_owned(),
            base_url: None,
            voice: None,
            gpt_live_delegation: (kind == VoiceProviderKind::GptLive).then(|| {
                Delegation::responses(ResponsesBackend::new(GPT_LIVE_DEFAULT_BACKEND_MODEL))
            }),
            gpt_live_reply_boundary: None,
            utterances: Some(Utterances::default()),
            gemini_enable_resumption: true,
            realtime_manual_turns: false,
        }
    }

    /// Construct a profile for `kind` applying optional environment overrides
    /// (`RIG_VOICE_MODEL`, `RIG_VOICE_VOICE`, `RIG_VOICE_BASE_URL`, and for
    /// GPT Live `RIG_VOICE_GPT_LIVE_BACKEND_MODEL`).
    #[must_use]
    pub fn from_env_for(kind: VoiceProviderKind) -> Self {
        let mut profile = Self::new(kind);
        if let Ok(model) = std::env::var("RIG_VOICE_MODEL") {
            let trimmed = model.trim();
            if !trimmed.is_empty() {
                profile.model = trimmed.to_owned();
            }
        }
        if let Ok(voice) = std::env::var("RIG_VOICE_VOICE") {
            let trimmed = voice.trim();
            if !trimmed.is_empty() {
                profile.voice = Some(VoiceId::from(trimmed.to_owned()));
            }
        }
        if let Ok(base_url) = std::env::var("RIG_VOICE_BASE_URL") {
            let trimmed = base_url.trim();
            if !trimmed.is_empty() {
                profile.base_url = Some(trimmed.to_owned());
            }
        }
        // Replaces the default backend model.
        if kind == VoiceProviderKind::GptLive
            && let Ok(model) = std::env::var("RIG_VOICE_GPT_LIVE_BACKEND_MODEL")
        {
            let trimmed = model.trim();
            if !trimmed.is_empty() {
                profile = profile.with_gpt_live_backend_model(trimmed);
            }
        }
        profile
    }

    /// Resolve a default profile from `RIG_VOICE_PROVIDER` (if set and valid) or
    /// the first provider with credentials present in `credentials`.
    #[must_use]
    pub fn from_env_default(credentials: &ProviderCredentials) -> Option<Self> {
        let chosen = std::env::var("RIG_VOICE_PROVIDER")
            .ok()
            .and_then(|raw| VoiceProviderKind::parse(&raw))
            .or_else(|| credentials.preferred_provider())?;
        Some(Self::from_env_for(chosen))
    }

    /// Override the model identifier.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Override the provider base URL (e.g. `format!("{}/v1", fake.http_url())`
    /// for OpenAI/xAI or `fake.http_url()` for Gemini).
    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }

    /// Override the voice identifier.
    #[must_use]
    pub fn with_voice(mut self, voice: impl Into<VoiceId>) -> Self {
        self.voice = Some(voice.into());
        self
    }

    /// Run GPT Live's structured tools on the Responses backend `model`
    /// instead of [`GPT_LIVE_DEFAULT_BACKEND_MODEL`]. The voice tools are
    /// moved onto the backend at session open; the backend is a separately
    /// billed Responses model.
    #[must_use]
    pub fn with_gpt_live_backend_model(self, model: impl Into<String>) -> Self {
        self.with_gpt_live_delegation(Delegation::responses(ResponsesBackend::new(model)))
    }

    /// Attach a GPT Live delegation mode (`Delegation::Responses`, `Decisions`, etc.).
    #[must_use]
    pub fn with_gpt_live_delegation(mut self, delegation: Delegation) -> Self {
        self.gpt_live_delegation = Some(delegation);
        self
    }

    /// Attach a GPT Live [`ReplyBoundary`].
    #[must_use]
    pub fn with_gpt_live_reply_boundary(mut self, boundary: ReplyBoundary) -> Self {
        self.gpt_live_reply_boundary = Some(boundary);
        self
    }

    /// Configure caller [`Utterances`] assembly (`None` disables native `GptLive`
    /// utterance tracker).
    #[must_use]
    pub fn with_utterances(mut self, utterances: Option<Utterances>) -> Self {
        self.utterances = utterances;
        self
    }

    /// Toggle OpenAI Realtime / Grok Voice manual turn mode.
    #[must_use]
    pub fn with_realtime_manual_turns(mut self, manual: bool) -> Self {
        self.realtime_manual_turns = manual;
        self
    }
}

/// Errors returned by the 4-provider adapter and [`ProviderFailover`].
#[derive(Debug, Error)]
pub enum VoiceAdapterError {
    /// Required credential for the selected provider was not supplied.
    #[error("missing API credentials for provider `{0:?}`")]
    MissingCredentials(VoiceProviderKind),
    /// Handshake or request encoding failed.
    #[error("failed to encode live handshake request: {0}")]
    Encode(#[from] EncodeError),
    /// Pre-connect live setup validation failed.
    #[error("invalid live setup: {0}")]
    Setup(#[from] SetupError),
    /// Underlying `rig-core` provider or transport failure.
    #[error("live session provider error: {0}")]
    Provider(#[from] ProviderError),
    /// PCM16 resampling failure on outbound microphone audio.
    #[error("audio resampling error: {0}")]
    Resample(#[from] ResampleError),
    /// Operation is specific to a different provider kind.
    #[error("operation unsupported on provider `{provider:?}`: {reason}")]
    Unsupported {
        /// Active provider kind.
        provider: VoiceProviderKind,
        /// Explanation of the mismatch.
        reason: &'static str,
    },
    /// Failover chain was empty or invalid.
    #[error("invalid failover configuration: {0}")]
    InvalidConfig(&'static str),
    /// Every configured provider in [`ProviderFailover`] has been tried.
    #[error("all configured voice providers exhausted")]
    AllProvidersExhausted,
}

/// Provider-normalized live voice events that keep provider semantics explicit.
#[derive(Clone, Debug, PartialEq)]
pub enum VoiceEvent {
    /// Session handshake and setup succeeded.
    Ready {
        /// Active provider kind.
        provider: VoiceProviderKind,
        /// Provider session id, when reported.
        session_id: Option<String>,
        /// Active model id.
        model: String,
        /// Effective microphone input audio format.
        input_format: AudioFormat,
        /// Effective reply output audio format.
        output_format: AudioFormat,
        /// Honest playback cut support declared by this provider.
        cut_support: CutSupport,
        /// Honest tool-call survival contract of this provider.
        tool_call_survival: ToolCallSurvival,
    },
    /// Provider detected person speaking.
    PersonStarted {
        /// Provider item id, when available.
        item: Option<String>,
    },
    /// Provider detected person stopped speaking.
    PersonStopped,
    /// Input speech transcription fragment or final transcript.
    Heard {
        /// Transcribed text.
        text: String,
        /// Whether this replaces prior deltas as the final transcript.
        done: bool,
    },
    /// Assembled caller utterance closed natively by `rig-core::live::Utterances`
    /// (wired on `GptLive`).
    PersonSaid {
        /// Verbatim assembled user utterance.
        text: String,
        /// Why the utterance closed.
        why: UtteranceClose,
    },
    /// Assistant reply started.
    ReplyStarted {
        /// Session-local monotonically increasing reply number (from 1).
        reply: u64,
    },
    /// Assistant reply audio chunk (24 kHz PCM16 across all 4 providers).
    Audio(AudioChunk),
    /// Assistant reply transcript fragment or final transcript.
    Said {
        /// Reply id.
        reply: u64,
        /// Text fragment or full transcript.
        text: String,
        /// Whether this is the final transcript for its item/part.
        done: bool,
    },
    /// Tool call requested by the model, tagged with this provider's honest
    /// [`ToolCallSurvival`] contract.
    ToolCall {
        /// Owning reply id.
        reply: u64,
        /// Provider call id.
        call: String,
        /// Tool name.
        name: String,
        /// JSON arguments string.
        arguments: String,
        /// How this provider handles call survival across reply end / cut.
        survival: ToolCallSurvival,
    },
    /// Announced tool call reached its local terminal state.
    ToolCallEnded {
        /// Owning reply id.
        reply: u64,
        /// Provider call id.
        call: String,
        /// Queued result or closed reason.
        end: CallEnd,
    },
    /// Assistant reply ended.
    ReplyEnded {
        /// Reply id.
        reply: u64,
        /// Completion or cut status.
        status: ReplyStatus,
        /// Boundary that ended the reply.
        why: ReplyEndReason,
    },
    /// Explicit settlement of a playback cut, distinguishing server truncation
    /// (`OpenAiRealtime` / `GrokVoice`) from local-only suppression
    /// (`GptLive` / `GeminiLive`).
    CutSettled {
        /// Reply id that was cut.
        reply: u64,
        /// Verified cut outcome.
        outcome: CutOutcome,
    },
    /// Gemini Live issued a fresh session-resumption handle (stored redacted in
    /// [`VoiceSession::resumption_state`]).
    ResumptionUpdated,
    /// Gemini Live warned that the socket will close soon.
    GoAway {
        /// Reported remaining lifetime, if provided.
        time_left: Option<Duration>,
    },
    /// GPT Live Responses-backend lifecycle notification.
    BackendEvent {
        /// Delegation id, when associated with a delegation.
        delegation_id: Option<String>,
        /// Backend event kind (e.g. `response.created`, `response.completed`).
        kind: String,
    },
    /// Provider closed the session in order.
    Ended {
        /// Provider's reason string.
        reason: String,
    },
    /// Provider or local admission error.
    Error(LiveError),
}

fn ensure_tls_crypto_provider() {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        let _ = rustls::crypto::ring::default_provider().install_default();
    });
}

enum SessionInner {
    GptLive(LinkSession<GptLive>),
    OpenAiRealtime(LinkSession<Realtime>),
    GeminiLive(LinkSession<GeminiLive>),
    GrokVoice(LinkSession<Realtime>),
}

/// Unified live voice session over `rig-core::live` supporting `GptLive`,
/// `OpenAiRealtime`, `GeminiLive`, and `GrokVoice` with honest provider
/// semantics.
pub struct VoiceSession {
    provider: VoiceProviderKind,
    inner: SessionInner,
    input_resampler: Option<Pcm16Resampler>,
    audio_scratch: Vec<u8>,
    resumption: ResumptionState,
    pending_cuts: VecDeque<(u64, Duration)>,
    events: VecDeque<VoiceEvent>,
    /// GPT Live call ids a Responses backend announced, awaiting their
    /// `LiveEvent::ToolCall` (bounded; replays rig-core drops never arrive).
    backend_calls: VecDeque<String>,
}

/// Bound on remembered backend call ids awaiting their tool-call event.
const MAX_BACKEND_CALLS: usize = 256;

/// GPT Live sends top-level `LiveSetup::tools` nowhere: a `client` delegation
/// carries no function name or arguments. Under a Responses backend the
/// voice tools move onto the backend, which emits structured calls. Tools the
/// caller already put on the backend win by name.
fn gpt_live_tools_on_backend(delegation: Delegation, setup: &mut LiveSetup) -> Delegation {
    match delegation {
        Delegation::Responses(mut backend) => {
            for tool in std::mem::take(&mut setup.tools) {
                if !backend.tools.iter().any(|t| t.name == tool.name) {
                    backend.tools.push(tool);
                }
            }
            Delegation::Responses(backend)
        }
        other => other,
    }
}

/// OpenAI Realtime's default `server_vad` ends a turn at any half-second
/// pause, so one spoken request became several turns and the later ones
/// cancelled the reply that was calling a tool. `semantic_vad` at low
/// eagerness waits until the person sounds finished. Setup `extra` the
/// caller gave still wins.
fn realtime_semantic_turns(setup: &mut LiveSetup) {
    let mut turns = serde_json::Map::new();
    turns.insert(
        "audio".to_owned(),
        serde_json::json!({"input": {"turn_detection": {"type": "semantic_vad", "eagerness": "low"}}}),
    );
    match setup.extra.take() {
        Some(serde_json::Value::Object(caller)) => {
            rig_core::json_utils::deep_merge(&mut turns, caller);
            setup.extra = Some(serde_json::Value::Object(turns));
        }
        // Anything else is the caller's to have validated.
        Some(other) => setup.extra = Some(other),
        None => setup.extra = Some(serde_json::Value::Object(turns)),
    }
}

impl VoiceSession {
    /// Open and validate a live voice session for `profile` using `creds`,
    /// projecting `resumption` (and optional `recap_override`) into the
    /// provider's setup/resume configuration.
    ///
    /// # Errors
    /// Returns [`VoiceAdapterError`] if credentials are missing, handshake URL
    /// encoding fails, or pre-connect `LiveMachine::validate_setup` rejects the
    /// setup.
    pub fn open<B: WebSocketClientExt + 'static>(
        profile: &ProviderProfile,
        creds: &ProviderCredentials,
        base_setup: &LiveSetup,
        resumption: ResumptionState,
        recap_override: Option<&str>,
        sockets: &Sockets<B>,
    ) -> Result<Self, VoiceAdapterError> {
        ensure_tls_crypto_provider();
        let mut setup = resumption.apply_to_setup(profile.kind, base_setup, recap_override);
        if setup.model.trim().is_empty() || !profile.model.trim().is_empty() {
            setup.model = profile.model.clone();
        }
        if let Some(voice) = &profile.voice {
            setup.voice = Some(voice.clone());
        }

        let inner = match profile.kind {
            VoiceProviderKind::GptLive => {
                let key = creds
                    .openai_api_key
                    .clone()
                    .ok_or(VoiceAdapterError::MissingCredentials(
                        VoiceProviderKind::GptLive,
                    ))?;
                let mut config = OpenAIConfig::new(key);
                if let Some(url) = &profile.base_url {
                    config = config.with_base_url(url.clone());
                }
                let delegation = profile
                    .gpt_live_delegation
                    .clone()
                    .map(|delegation| gpt_live_tools_on_backend(delegation, &mut setup));
                let mut machine = GptLive::new(setup);
                if let Some(delegation) = delegation {
                    machine = machine.with_delegation(delegation);
                }
                if let Some(boundary) = profile.gpt_live_reply_boundary {
                    machine = machine.with_reply_boundary(boundary);
                }
                if let Some(utterances) = profile.utterances {
                    machine = machine.with_utterances(utterances);
                }
                let dial = config.live_socket()?;
                let session = LinkSession::open_validated(machine, sockets, dial)?;
                SessionInner::GptLive(session)
            }
            VoiceProviderKind::OpenAiRealtime => {
                let key = creds
                    .openai_api_key
                    .clone()
                    .ok_or(VoiceAdapterError::MissingCredentials(
                        VoiceProviderKind::OpenAiRealtime,
                    ))?;
                let mut config = OpenAIConfig::new(key);
                if let Some(url) = &profile.base_url {
                    config = config.with_base_url(url.clone());
                }
                let model = setup.model.clone();
                if !profile.realtime_manual_turns {
                    realtime_semantic_turns(&mut setup);
                }
                let mut machine = Realtime::new(setup);
                if profile.realtime_manual_turns {
                    machine = machine.manual_turns();
                }
                let dial = config.realtime_socket(&model)?;
                let session = LinkSession::open_validated(machine, sockets, dial)?;
                SessionInner::OpenAiRealtime(session)
            }
            VoiceProviderKind::GeminiLive => {
                let key = creds
                    .gemini_api_key
                    .clone()
                    .ok_or(VoiceAdapterError::MissingCredentials(
                        VoiceProviderKind::GeminiLive,
                    ))?;
                let mut config = GeminiConfig::new(key);
                if let Some(url) = &profile.base_url {
                    config = config.with_base_url(url.clone());
                }
                let mut machine =
                    GeminiLive::new(setup).with_resumption(profile.gemini_enable_resumption);
                if let Some(handle) = resumption.gemini_handle() {
                    machine = machine.with_resume(handle);
                }
                let dial = config.live_socket()?;
                let session = LinkSession::open_validated(machine, sockets, dial)?;
                SessionInner::GeminiLive(session)
            }
            VoiceProviderKind::GrokVoice => {
                let key = creds
                    .xai_api_key
                    .clone()
                    .ok_or(VoiceAdapterError::MissingCredentials(
                        VoiceProviderKind::GrokVoice,
                    ))?;
                let mut config = OpenAIConfig::with_key(&xai::DIALECT, key);
                if let Some(url) = &profile.base_url {
                    config = config.with_base_url(url.clone());
                }
                let model = setup.model.clone();
                let mut machine = xai::live::new(setup);
                if profile.realtime_manual_turns {
                    machine = machine.manual_turns();
                }
                let dial = xai::live::socket(&config, &model)?;
                let session = LinkSession::open_validated(machine, sockets, dial)?;
                SessionInner::GrokVoice(session)
            }
        };

        Ok(Self {
            provider: profile.kind,
            inner,
            input_resampler: None,
            audio_scratch: Vec::with_capacity(4_800),
            resumption,
            pending_cuts: VecDeque::new(),
            events: VecDeque::new(),
            backend_calls: VecDeque::new(),
        })
    }

    /// Active provider kind.
    #[must_use]
    pub const fn provider(&self) -> VoiceProviderKind {
        self.provider
    }

    /// Honest cut capability of the active provider.
    #[must_use]
    pub const fn cut_support(&self) -> CutSupport {
        self.provider.cut_support()
    }

    /// Honest tool-call survival contract of the active provider.
    #[must_use]
    pub const fn tool_call_survival(&self) -> ToolCallSurvival {
        self.provider.tool_call_survival()
    }

    /// Wire microphone input sample rate expected by the active provider.
    #[must_use]
    pub fn wire_input_rate(&self) -> PcmRate {
        let fmt = match &self.inner {
            SessionInner::GptLive(s) => s.machine().input_format(),
            SessionInner::OpenAiRealtime(s) | SessionInner::GrokVoice(s) => {
                s.machine().input_format()
            }
            SessionInner::GeminiLive(s) => s.machine().input_format(),
        };
        PcmRate::from_audio_format(fmt).unwrap_or_else(|| self.provider.wire_input_rate())
    }

    /// Wire assistant output sample rate emitted by the active provider.
    #[must_use]
    pub fn wire_output_rate(&self) -> PcmRate {
        let fmt = match &self.inner {
            SessionInner::GptLive(s) => s.machine().output_format(),
            SessionInner::OpenAiRealtime(s) | SessionInner::GrokVoice(s) => {
                s.machine().output_format()
            }
            SessionInner::GeminiLive(s) => s.machine().output_format(),
        };
        PcmRate::from_audio_format(fmt).unwrap_or_else(|| self.provider.wire_output_rate())
    }

    /// Current resumption state (bounded recap + latest Gemini handle).
    #[must_use]
    pub const fn resumption_state(&self) -> &ResumptionState {
        &self.resumption
    }

    /// Consume this session and return its updated [`ResumptionState`] for
    /// reconnect or runtime provider switching.
    #[must_use]
    pub fn into_resumption_state(self) -> ResumptionState {
        self.resumption
    }

    /// Send microphone PCM16 little-endian audio at `input_rate`, automatically
    /// resampling to the active provider's wire input rate when needed (for
    /// example `24 kHz -> 16 kHz` for Gemini Live).
    ///
    /// # Errors
    /// Returns [`VoiceAdapterError::Resample`] on odd byte lengths or
    /// [`VoiceAdapterError::Provider`] if queueing on the link fails.
    pub fn send_audio(
        &mut self,
        now: Duration,
        input_rate: PcmRate,
        pcm_le_bytes: &[u8],
    ) -> Result<ControlFlow<()>, VoiceAdapterError> {
        let target_rate = self.wire_input_rate();
        let payload = if input_rate == target_rate {
            Bytes::copy_from_slice(pcm_le_bytes)
        } else {
            let resampler = match &mut self.input_resampler {
                Some(r) if r.from_rate() == input_rate && r.to_rate() == target_rate => r,
                slot => slot.insert(Pcm16Resampler::new(input_rate, target_rate)),
            };
            self.audio_scratch.clear();
            let _ = resampler.process_le_bytes(pcm_le_bytes, &mut self.audio_scratch)?;
            Bytes::copy_from_slice(&self.audio_scratch)
        };
        let media = LiveMedia::Audio(payload);
        let flow = match &mut self.inner {
            SessionInner::GptLive(s) => s.media(now, media)?,
            SessionInner::OpenAiRealtime(s) | SessionInner::GrokVoice(s) => s.media(now, media)?,
            SessionInner::GeminiLive(s) => s.media(now, media)?,
        };
        self.drain_machine_events();
        Ok(flow)
    }

    /// Signal end of microphone speech turn (`LiveMedia::EndOfSpeech`).
    ///
    /// # Errors
    /// Returns [`VoiceAdapterError::Provider`] on link queue error.
    pub fn send_end_of_speech(&mut self, now: Duration) -> Result<ControlFlow<()>, VoiceAdapterError> {
        let flow = match &mut self.inner {
            SessionInner::GptLive(s) => s.media(now, LiveMedia::EndOfSpeech)?,
            SessionInner::OpenAiRealtime(s) | SessionInner::GrokVoice(s) => {
                s.media(now, LiveMedia::EndOfSpeech)?
            }
            SessionInner::GeminiLive(s) => s.media(now, LiveMedia::EndOfSpeech)?,
        };
        self.drain_machine_events();
        Ok(flow)
    }

    /// Forward a local [`VoiceActivityEvent`] (from [`BargeInDetector`]) as
    /// [`LiveMedia::Activity`].
    ///
    /// # Errors
    /// Returns [`VoiceAdapterError::Provider`] on link queue error.
    pub fn send_activity(
        &mut self,
        now: Duration,
        activity: VoiceActivityEvent,
    ) -> Result<ControlFlow<()>, VoiceAdapterError> {
        let mark = BargeInDetector::to_rig_activity(activity);
        let flow = match &mut self.inner {
            SessionInner::GptLive(s) => s.media(now, LiveMedia::Activity(mark))?,
            SessionInner::OpenAiRealtime(s) | SessionInner::GrokVoice(s) => {
                s.media(now, LiveMedia::Activity(mark))?
            }
            SessionInner::GeminiLive(s) => s.media(now, LiveMedia::Activity(mark))?,
        };
        self.drain_machine_events();
        Ok(flow)
    }

    /// Send user text (`LiveControl::Text`) and record it in the bounded
    /// transcript summary.
    ///
    /// # Errors
    /// Returns [`VoiceAdapterError::Provider`] on link queue error.
    pub fn send_text(
        &mut self,
        now: Duration,
        text: impl Into<String>,
    ) -> Result<ControlFlow<(), CommandId>, VoiceAdapterError> {
        let text = text.into();
        self.resumption.record_user(&text);
        let flow = match &mut self.inner {
            SessionInner::GptLive(s) => s.control(now, LiveControl::Text(text))?,
            SessionInner::OpenAiRealtime(s) | SessionInner::GrokVoice(s) => {
                s.control(now, LiveControl::Text(text))?
            }
            SessionInner::GeminiLive(s) => s.control(now, LiveControl::Text(text))?,
        };
        self.drain_machine_events();
        Ok(flow)
    }

    /// Request a playback cut of `reply` at `played` duration.
    ///
    /// When the provider settles the cut, [`VoiceEvent::CutSettled`] reports
    /// [`CutOutcome::ServerTruncated`] (`OpenAiRealtime` / `GrokVoice`) or
    /// [`CutOutcome::LocalOnlyNotTruncated`] (`GptLive` / `GeminiLive`).
    ///
    /// # Errors
    /// Returns [`VoiceAdapterError::Provider`] on link queue error.
    pub fn cut(
        &mut self,
        now: Duration,
        reply: u64,
        played: Duration,
    ) -> Result<ControlFlow<(), CommandId>, VoiceAdapterError> {
        if self.pending_cuts.len() >= 16 {
            let _ = self.pending_cuts.pop_front();
        }
        self.pending_cuts.push_back((reply, played));
        let flow = match &mut self.inner {
            SessionInner::GptLive(s) => s.control(now, LiveControl::Cut { reply, played })?,
            SessionInner::OpenAiRealtime(s) | SessionInner::GrokVoice(s) => {
                s.control(now, LiveControl::Cut { reply, played })?
            }
            SessionInner::GeminiLive(s) => s.control(now, LiveControl::Cut { reply, played })?,
        };
        self.drain_machine_events();
        Ok(flow)
    }

    /// Return a tool call result to the provider for `(reply, call)`.
    ///
    /// # Errors
    /// Returns [`VoiceAdapterError::Provider`] on link queue error.
    pub fn send_tool_result(
        &mut self,
        now: Duration,
        reply: u64,
        call: impl Into<String>,
        output: impl Into<String>,
    ) -> Result<ControlFlow<(), CommandId>, VoiceAdapterError> {
        let call = call.into();
        let output = output.into();
        let flow = match &mut self.inner {
            SessionInner::GptLive(s) => {
                s.control(now, LiveControl::ToolResult { reply, call, output })?
            }
            SessionInner::OpenAiRealtime(s) | SessionInner::GrokVoice(s) => {
                s.control(now, LiveControl::ToolResult { reply, call, output })?
            }
            SessionInner::GeminiLive(s) => {
                s.control(now, LiveControl::ToolResult { reply, call, output })?
            }
        };
        self.drain_machine_events();
        Ok(flow)
    }

    /// Send a GPT Live native control (such as `GptLiveControl::CancelDelegation`).
    ///
    /// # Errors
    /// Returns [`VoiceAdapterError::Unsupported`] if the active provider is not
    /// [`VoiceProviderKind::GptLive`].
    pub fn send_gpt_live_control(
        &mut self,
        now: Duration,
        control: GptLiveControl,
    ) -> Result<ControlFlow<(), CommandId>, VoiceAdapterError> {
        let SessionInner::GptLive(session) = &mut self.inner else {
            return Err(VoiceAdapterError::Unsupported {
                provider: self.provider,
                reason: "GptLiveControl is only valid on GptLive sessions",
            });
        };
        let flow = session.control(now, LiveControl::Native(control))?;
        self.drain_machine_events();
        Ok(flow)
    }

    /// Close the live session cleanly.
    ///
    /// # Errors
    /// Returns [`VoiceAdapterError::Provider`] on link error.
    pub fn close(&mut self, now: Duration) -> Result<ControlFlow<(), CommandId>, VoiceAdapterError> {
        let flow = match &mut self.inner {
            SessionInner::GptLive(s) => s.control(now, LiveControl::Close)?,
            SessionInner::OpenAiRealtime(s) | SessionInner::GrokVoice(s) => {
                s.control(now, LiveControl::Close)?
            }
            SessionInner::GeminiLive(s) => s.control(now, LiveControl::Close)?,
        };
        self.drain_machine_events();
        Ok(flow)
    }

    /// Run one transport turn (flushing outbound frames, awaiting inbound wire
    /// events or machine timers) and normalize any produced [`VoiceEvent`]s.
    ///
    /// # Errors
    /// Returns [`VoiceAdapterError::Provider`] on WebSocket or protocol failure.
    pub async fn turn<C: SessionClock>(
        &mut self,
        clock: &C,
    ) -> Result<ControlFlow<()>, VoiceAdapterError> {
        let flow = match &mut self.inner {
            SessionInner::GptLive(s) => s.turn(clock).await?,
            SessionInner::OpenAiRealtime(s) | SessionInner::GrokVoice(s) => s.turn(clock).await?,
            SessionInner::GeminiLive(s) => s.turn(clock).await?,
        };
        self.drain_machine_events();
        Ok(flow)
    }

    /// Pop the next normalized [`VoiceEvent`], if any.
    pub fn next_event(&mut self) -> Option<VoiceEvent> {
        self.events.pop_front()
    }

    fn take_pending_cut_ms(&mut self, reply: u64) -> u64 {
        if let Some(pos) = self.pending_cuts.iter().position(|(r, _)| *r == reply)
            && let Some((_, dur)) = self.pending_cuts.remove(pos)
        {
            return u64::try_from(dur.as_millis()).unwrap_or(u64::MAX);
        }
        0
    }

    fn drain_machine_events(&mut self) {
        let provider = self.provider;
        match &mut self.inner {
            SessionInner::GptLive(session) => {
                let mut raw = Vec::new();
                while let Some(ev) = session.event() {
                    raw.push(ev);
                }
                let in_fmt = session.machine().input_format();
                let out_fmt = session.machine().output_format();
                for ev in raw {
                    self.ingest_gpt_live_event(provider, in_fmt, out_fmt, ev);
                }
            }
            SessionInner::OpenAiRealtime(session) | SessionInner::GrokVoice(session) => {
                let mut raw = Vec::new();
                while let Some(ev) = session.event() {
                    raw.push(ev);
                }
                let in_fmt = session.machine().input_format();
                let out_fmt = session.machine().output_format();
                for ev in raw {
                    self.ingest_common_event(provider, in_fmt, out_fmt, ev.into_common());
                }
            }
            SessionInner::GeminiLive(session) => {
                let mut raw = Vec::new();
                while let Some(ev) = session.event() {
                    raw.push(ev);
                }
                let in_fmt = session.machine().input_format();
                let out_fmt = session.machine().output_format();
                for ev in raw {
                    self.ingest_gemini_event(provider, in_fmt, out_fmt, ev);
                }
            }
        }
    }

    fn ingest_gpt_live_event(
        &mut self,
        provider: VoiceProviderKind,
        default_in: AudioFormat,
        default_out: AudioFormat,
        event: LiveEvent<GptLiveEvent>,
    ) {
        match event {
            LiveEvent::Native(GptLiveEvent::Backend {
                delegation, event, ..
            }) => {
                if let BackendEvent::ToolCall { call, .. } = &event
                    && !call.is_empty()
                {
                    if self.backend_calls.len() == MAX_BACKEND_CALLS {
                        let _ = self.backend_calls.pop_front();
                    }
                    self.backend_calls.push_back(call.clone());
                }
                let kind = match event {
                    BackendEvent::Lifecycle { kind, .. } => kind,
                    BackendEvent::TextDelta(_) => "response.output_text.delta".to_owned(),
                    BackendEvent::ReasoningDelta(_) => "response.reasoning.delta".to_owned(),
                    BackendEvent::ToolCall { .. } => "response.function_call".to_owned(),
                    BackendEvent::Other { kind, .. } => kind,
                };
                self.events.push_back(VoiceEvent::BackendEvent {
                    delegation_id: delegation,
                    kind,
                });
            }
            LiveEvent::Native(_) => {}
            LiveEvent::ToolCall {
                reply,
                call,
                name,
                arguments,
            } => {
                let backend = self.backend_calls.iter().position(|id| *id == call);
                let survival = match backend {
                    Some(idx) => {
                        let _ = self.backend_calls.remove(idx);
                        ToolCallSurvival::BackendSurvivesCut
                    }
                    None => provider.tool_call_survival(),
                };
                self.events.push_back(VoiceEvent::ToolCall {
                    reply,
                    call,
                    name,
                    arguments,
                    survival,
                });
            }
            other => self.ingest_common_event(provider, default_in, default_out, other.into_common()),
        }
    }

    fn ingest_gemini_event(
        &mut self,
        provider: VoiceProviderKind,
        default_in: AudioFormat,
        default_out: AudioFormat,
        event: LiveEvent<GeminiLiveEvent>,
    ) {
        match event {
            LiveEvent::Native(GeminiLiveEvent::Resumable { handle }) => {
                self.resumption.set_gemini_handle(handle);
                self.events.push_back(VoiceEvent::ResumptionUpdated);
            }
            LiveEvent::Native(GeminiLiveEvent::GoAway { time_left }) => {
                self.events.push_back(VoiceEvent::GoAway { time_left });
            }
            other => self.ingest_common_event(provider, default_in, default_out, other.into_common()),
        }
    }

    fn ingest_common_event(
        &mut self,
        provider: VoiceProviderKind,
        default_in: AudioFormat,
        default_out: AudioFormat,
        event: LiveEvent<()>,
    ) {
        match event {
            LiveEvent::Ready {
                session,
                model,
                input,
                output,
            } => {
                self.events.push_back(VoiceEvent::Ready {
                    provider,
                    session_id: session,
                    model,
                    input_format: input.unwrap_or(default_in),
                    output_format: output.unwrap_or(default_out),
                    cut_support: provider.cut_support(),
                    tool_call_survival: provider.tool_call_survival(),
                });
            }
            LiveEvent::PersonStarted { item } => {
                self.events.push_back(VoiceEvent::PersonStarted { item });
            }
            LiveEvent::PersonStopped => {
                self.events.push_back(VoiceEvent::PersonStopped);
            }
            LiveEvent::Heard { text, done, .. } => {
                if done {
                    self.resumption
                        .summary
                        .record(TranscriptSpeaker::User, &text, true);
                } else {
                    self.resumption
                        .summary
                        .append_delta(TranscriptSpeaker::User, &text);
                }
                self.events.push_back(VoiceEvent::Heard { text, done });
            }
            LiveEvent::PersonSaid { text, why } => {
                self.resumption
                    .summary
                    .record(TranscriptSpeaker::User, &text, true);
                self.events.push_back(VoiceEvent::PersonSaid { text, why });
            }
            LiveEvent::ReplyStarted { reply } => {
                self.events.push_back(VoiceEvent::ReplyStarted { reply });
            }
            LiveEvent::Audio(chunk) => {
                self.events.push_back(VoiceEvent::Audio(chunk));
            }
            LiveEvent::Said {
                reply, text, done, ..
            } => {
                if done {
                    self.resumption
                        .summary
                        .record(TranscriptSpeaker::Assistant, &text, true);
                } else {
                    self.resumption
                        .summary
                        .append_delta(TranscriptSpeaker::Assistant, &text);
                }
                self.events
                    .push_back(VoiceEvent::Said { reply, text, done });
            }
            LiveEvent::ToolCall {
                reply,
                call,
                name,
                arguments,
            } => {
                self.events.push_back(VoiceEvent::ToolCall {
                    reply,
                    call,
                    name,
                    arguments,
                    survival: provider.tool_call_survival(),
                });
            }
            LiveEvent::ToolCallEnded { reply, call, end } => {
                self.events
                    .push_back(VoiceEvent::ToolCallEnded { reply, call, end });
            }
            LiveEvent::ReplyEnded { reply, status, why } => {
                self.events
                    .push_back(VoiceEvent::ReplyEnded { reply, status, why });
            }
            LiveEvent::Truncated { reply, played } => {
                let _ = self.take_pending_cut_ms(reply);
                let played_ms = u64::try_from(played.as_millis()).unwrap_or(u64::MAX);
                self.events.push_back(VoiceEvent::CutSettled {
                    reply,
                    outcome: CutOutcome::ServerTruncated { played_ms },
                });
            }
            LiveEvent::NotTruncated { reply } => {
                let played_ms = self.take_pending_cut_ms(reply);
                self.events.push_back(VoiceEvent::CutSettled {
                    reply,
                    outcome: CutOutcome::LocalOnlyNotTruncated { played_ms },
                });
            }
            LiveEvent::Ended(reason) => {
                self.events.push_back(VoiceEvent::Ended { reason });
            }
            LiveEvent::Error(error) => {
                self.events.push_back(VoiceEvent::Error(error));
            }
            LiveEvent::InputBacklog { .. }
            | LiveEvent::Accepted { .. }
            | LiveEvent::Refused { .. }
            | LiveEvent::Usage { .. }
            | LiveEvent::Native(())
            | LiveEvent::Raw(_) => {}
        }
    }
}

/// Audit record of the most recent provider failover transition.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct FailoverRecord {
    /// Provider that disconnected or errored.
    pub from_provider: VoiceProviderKind,
    /// Provider selected to continue the voice session.
    pub to_provider: VoiceProviderKind,
    /// Sanitized reason for failing over.
    pub reason: String,
    /// Active bound target preserved unchanged across failover.
    pub preserved_target: String,
}

/// Outcome returned when [`ProviderFailover`] advances to the next provider.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct FailoverDecision {
    /// Failed provider.
    pub from_provider: VoiceProviderKind,
    /// Replacement provider.
    pub to_provider: VoiceProviderKind,
    /// Bound target guaranteed unchanged by failover.
    pub preserved_target: String,
    /// Number of bounded transcript turns carried forward.
    pub carried_summary_turns: usize,
    /// Whether the replacement provider can resume via a Gemini server handle.
    pub has_gemini_resumption_handle: bool,
}

/// Ordered live-voice provider failover manager.
///
/// Guarantees two invariants:
/// 1. Bounded conversation context ([`ResumptionState`]) is carried cleanly
///    across provider disconnects/errors.
/// 2. The active bound target (`bound_target`) is **never** silently
///    retargeted during failover — only an explicit call to
///    [`Self::retarget`] can change it.
#[derive(Clone, Debug)]
pub struct ProviderFailover {
    bound_target: String,
    profiles: Vec<ProviderProfile>,
    active_index: usize,
    resumption: ResumptionState,
    failover_count: u64,
    last_failure: Option<FailoverRecord>,
}

impl ProviderFailover {
    /// Create a failover manager bound to `bound_target` with an ordered
    /// non-empty fallback list of `profiles`.
    ///
    /// # Errors
    /// Returns [`VoiceAdapterError::InvalidConfig`] if `bound_target` is blank
    /// or `profiles` is empty.
    pub fn new(
        bound_target: impl Into<String>,
        profiles: Vec<ProviderProfile>,
        summary_limits: SummaryLimits,
    ) -> Result<Self, VoiceAdapterError> {
        let bound_target = bound_target.into();
        if bound_target.trim().is_empty() {
            return Err(VoiceAdapterError::InvalidConfig(
                "bound_target must not be empty",
            ));
        }
        if profiles.is_empty() {
            return Err(VoiceAdapterError::InvalidConfig(
                "profiles must contain at least one provider",
            ));
        }
        Ok(Self {
            bound_target,
            profiles,
            active_index: 0,
            resumption: ResumptionState::with_limits(summary_limits),
            failover_count: 0,
            last_failure: None,
        })
    }

    /// The bound target identifier (invariant across provider failovers).
    #[must_use]
    pub fn bound_target(&self) -> &str {
        &self.bound_target
    }

    /// Explicitly retarget the bound target. Failover never invokes this.
    ///
    /// # Errors
    /// Returns [`VoiceAdapterError::InvalidConfig`] when `new_target` is blank.
    pub fn retarget(&mut self, new_target: impl Into<String>) -> Result<(), VoiceAdapterError> {
        let next = new_target.into();
        if next.trim().is_empty() {
            return Err(VoiceAdapterError::InvalidConfig(
                "bound_target must not be empty",
            ));
        }
        self.bound_target = next;
        Ok(())
    }

    /// Currently active provider profile.
    ///
    /// # Errors
    /// Returns [`VoiceAdapterError::AllProvidersExhausted`] if exhausted.
    pub fn current_profile(&self) -> Result<&ProviderProfile, VoiceAdapterError> {
        self.profiles
            .get(self.active_index)
            .ok_or(VoiceAdapterError::AllProvidersExhausted)
    }

    /// Currently active [`VoiceProviderKind`].
    ///
    /// # Errors
    /// Returns [`VoiceAdapterError::AllProvidersExhausted`] if exhausted.
    pub fn current_provider(&self) -> Result<VoiceProviderKind, VoiceAdapterError> {
        Ok(self.current_profile()?.kind)
    }

    /// Current preserved [`ResumptionState`].
    #[must_use]
    pub const fn resumption_state(&self) -> &ResumptionState {
        &self.resumption
    }

    /// Number of failovers performed so far.
    #[must_use]
    pub const fn failover_count(&self) -> u64 {
        self.failover_count
    }

    /// Most recent failover audit record, if any.
    #[must_use]
    pub const fn last_failure(&self) -> Option<&FailoverRecord> {
        self.last_failure.as_ref()
    }

    /// Open a [`VoiceSession`] for the currently active profile, preserving
    /// [`Self::resumption_state`].
    ///
    /// # Errors
    /// Returns [`VoiceAdapterError`] if exhausted or session open/validation fails.
    pub fn open_active<B: WebSocketClientExt + 'static>(
        &self,
        creds: &ProviderCredentials,
        base_setup: &LiveSetup,
        sockets: &Sockets<B>,
    ) -> Result<VoiceSession, VoiceAdapterError> {
        let profile = self.current_profile()?;
        VoiceSession::open(
            profile,
            creds,
            base_setup,
            self.resumption.clone(),
            None,
            sockets,
        )
    }

    /// Absorb the updated [`ResumptionState`] from a closed/errored session and
    /// advance to the next configured provider while preserving `bound_target`.
    ///
    /// # Errors
    /// Returns [`VoiceAdapterError::AllProvidersExhausted`] when no fallback
    /// provider remains.
    pub fn failover_from_session(
        &mut self,
        failed_session: VoiceSession,
        reason: impl Into<String>,
    ) -> Result<FailoverDecision, VoiceAdapterError> {
        let from_provider = failed_session.provider();
        self.resumption = failed_session.into_resumption_state();
        self.advance(from_provider, reason)
    }

    /// Advance to the next configured provider while keeping `resumption` and
    /// `bound_target` intact.
    ///
    /// # Errors
    /// Returns [`VoiceAdapterError::AllProvidersExhausted`] when no fallback
    /// provider remains.
    pub fn advance(
        &mut self,
        from_provider: VoiceProviderKind,
        reason: impl Into<String>,
    ) -> Result<FailoverDecision, VoiceAdapterError> {
        let next_index = self.active_index.saturating_add(1);
        let next_profile = self
            .profiles
            .get(next_index)
            .ok_or(VoiceAdapterError::AllProvidersExhausted)?;
        let to_provider = next_profile.kind;

        self.active_index = next_index;
        self.failover_count = self.failover_count.saturating_add(1);
        let record = FailoverRecord {
            from_provider,
            to_provider,
            reason: reason.into(),
            preserved_target: self.bound_target.clone(),
        };
        self.last_failure = Some(record);

        Ok(FailoverDecision {
            from_provider,
            to_provider,
            preserved_target: self.bound_target.clone(),
            carried_summary_turns: self.resumption.summary.len(),
            has_gemini_resumption_handle: to_provider.supports_server_resumption_handle()
                && self.resumption.gemini_handle.is_some(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpt_live_backend_carries_voice_tools_and_validates() {
        use rig_core::live::LiveMachine as _;
        let voice_tools = crate::tools::default_voice_tools();
        assert!(!voice_tools.is_empty());
        let mut setup = LiveSetup {
            model: GPT_LIVE_1_1.to_owned(),
            tools: voice_tools.clone(),
            ..LiveSetup::default()
        };
        let mut backend = ResponsesBackend::new("caller-chosen-backend");
        let mut mine = voice_tools[0].clone();
        mine.description = "caller override".to_owned();
        backend.tools.push(mine);
        let moved = gpt_live_tools_on_backend(Delegation::responses(backend), &mut setup);
        assert!(setup.tools.is_empty(), "top-level tools never reach GPT Live");
        let Delegation::Responses(backend) = &moved else {
            panic!("delegation kind must be preserved");
        };
        assert_eq!(backend.model, "caller-chosen-backend");
        assert_eq!(backend.tools.len(), voice_tools.len());
        assert_eq!(backend.tools[0].description, "caller override");
        for tool in &voice_tools {
            assert_eq!(backend.tools.iter().filter(|t| t.name == tool.name).count(), 1);
        }
        GptLive::new(setup.clone())
            .with_delegation(moved)
            .validate_setup()
            .expect("voice tools are valid Responses backend tools");

        // Without the opt-in, tools and delegation pass through untouched.
        let mut plain = LiveSetup {
            tools: voice_tools.clone(),
            ..setup
        };
        let kept = gpt_live_tools_on_backend(Delegation::Client, &mut plain);
        assert_eq!(kept, Delegation::Client);
        assert_eq!(plain.tools.len(), voice_tools.len());
    }

    #[test]
    fn gpt_live_defaults_to_a_backend_and_the_caller_can_replace_it() {
        assert!(matches!(
            ProviderProfile::new(VoiceProviderKind::GptLive).gpt_live_delegation,
            Some(Delegation::Responses(ref b)) if b.model == GPT_LIVE_DEFAULT_BACKEND_MODEL
        ));
        for kind in [
            VoiceProviderKind::OpenAiRealtime,
            VoiceProviderKind::GeminiLive,
            VoiceProviderKind::GrokVoice,
        ] {
            assert!(ProviderProfile::new(kind).gpt_live_delegation.is_none());
        }
        let profile = ProviderProfile::new(VoiceProviderKind::GptLive)
            .with_gpt_live_backend_model("caller-chosen-backend");
        assert!(matches!(
            profile.gpt_live_delegation,
            Some(Delegation::Responses(ref b)) if b.model == "caller-chosen-backend"
        ));
    }

    #[test]
    fn provider_contracts_remain_distinct_and_honest() {
        assert_eq!(
            VoiceProviderKind::GptLive.cut_support(),
            CutSupport::LocalOnly
        );
        assert_eq!(
            VoiceProviderKind::OpenAiRealtime.cut_support(),
            CutSupport::Provider
        );
        assert_eq!(
            VoiceProviderKind::GeminiLive.cut_support(),
            CutSupport::LocalOnly
        );
        assert_eq!(
            VoiceProviderKind::GrokVoice.cut_support(),
            CutSupport::Provider
        );

        assert_eq!(
            VoiceProviderKind::GptLive.wire_input_rate(),
            PcmRate::Hz24000
        );
        assert_eq!(
            VoiceProviderKind::GeminiLive.wire_input_rate(),
            PcmRate::Hz16000
        );
        assert_eq!(
            VoiceProviderKind::GrokVoice.wire_input_rate(),
            PcmRate::Hz24000
        );

        assert!(VoiceProviderKind::GptLive.has_native_utterance_tracker());
        assert!(!VoiceProviderKind::OpenAiRealtime.has_native_utterance_tracker());
        assert!(!VoiceProviderKind::GeminiLive.has_native_utterance_tracker());
        assert!(!VoiceProviderKind::GrokVoice.has_native_utterance_tracker());
    }

    #[test]
    fn credentials_and_resumption_handles_are_redacted_in_debug() {
        let creds = ProviderCredentials {
            openai_api_key: Some("sk-secret-openai-9999".into()),
            gemini_api_key: Some("AIza-secret-gemini-9999".into()),
            xai_api_key: Some("xai-secret-grok-9999".into()),
        };
        let dbg = format!("{creds:?}");
        assert!(!dbg.contains("sk-secret"));
        assert!(!dbg.contains("AIza-secret"));
        assert!(!dbg.contains("xai-secret"));

        let handle = ResumptionHandle::new("opaque-token-xyz").unwrap();
        let hdbg = format!("{handle:?}");
        assert!(!hdbg.contains("opaque-token"));
        assert_eq!(handle.expose(), "opaque-token-xyz");
    }

    #[test]
    fn resumption_projects_properly_for_grok_and_realtime_without_history() {
        let mut res = ResumptionState::default();
        res.record_user("check cache invalidation");
        res.record_assistant("I will check the cache invalidation.");

        let base = LiveSetup {
            instructions: "Base prompt.".into(),
            ..LiveSetup::default()
        };

        let grok_setup = res.apply_to_setup(VoiceProviderKind::GrokVoice, &base, None);
        assert!(grok_setup.history.is_empty());
        assert!(grok_setup.instructions.contains("check cache invalidation"));

        let gpt_setup = res.apply_to_setup(VoiceProviderKind::GptLive, &base, None);
        assert_eq!(gpt_setup.history.len(), 2);
    }
}
