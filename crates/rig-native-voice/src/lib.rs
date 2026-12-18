#![forbid(unsafe_code)]
#![cfg_attr(
    test,
    allow(
        clippy::expect_used,
        clippy::indexing_slicing,
        clippy::panic,
        clippy::unwrap_used,
        clippy::unreachable
    )
)]
//! Native Rig real voice subsystem.
//!
//! Provides:
//! - Real native microphone and speaker I/O via `cpal 0.17` ([`audio::CpalAudioBackend`])
//!   and deterministic headless testing via [`audio::VirtualAudioBackend`].
//! - Zero-allocation polyphase windowed-sinc PCM16 resampling (`8k`/`16k`/`24k`)
//!   and arbitrary hardware rate resampling ([`resample`]).
//! - Offline Silero ONNX + acoustic fallback VAD barge-in detection via `rig-vad` ([`vad`]).
//! - Honest 4-provider live adapter over `rig-core::live` supporting
//!   [`VoiceProviderKind::GptLive`], [`VoiceProviderKind::OpenAiRealtime`],
//!   [`VoiceProviderKind::GeminiLive`], and [`VoiceProviderKind::GrokVoice`] ([`adapter`]).
//! - Bounded retrospective user utterance handles, marks, registers, speech-onset
//!   context snapshots, and provider-neutral utterance assembly ([`utterance`]).
//! - Structured JSON command & event channels (`try_send`, `try_recv`, wake
//!   callback) with authoritative controller-side quote resolution — never model
//!   paraphrase and never keystroke synthesis ([`protocol`], [`tools`], [`runtime`]).

pub mod adapter;
pub mod audio;
pub mod protocol;
pub mod resample;
pub mod runtime;
pub mod tools;
pub mod utterance;
pub mod vad;

pub use adapter::{
    CutOutcome, FailoverDecision, FailoverRecord, GPT_LIVE_DEFAULT_BACKEND_MODEL,
    ProviderCredentials, ProviderFailover, ProviderProfile, ResumptionHandle, ResumptionState,
    SummaryLimits, ToolCallSurvival, TranscriptSpeaker, TranscriptSummary, TranscriptTurn,
    VoiceAdapterError, VoiceEvent, VoiceProviderKind, VoiceSession,
};
pub use audio::{
    AudioBackend, AudioDeviceInfo, AudioError, AudioInputStream, AudioOutputStream,
    CANONICAL_RATE, CpalAudioBackend, MicMode, VirtualAudioBackend,
};
pub use protocol::{
    ActionRecipient, CutSupportKind, UiActionResponse, UiCommandEnvelope, VoiceControlCommand,
    VoiceOutputEvent, VoiceRuntimeStatus,
};
pub use resample::{ArbitraryRateResampler, Pcm16Resampler, PcmRate, ResampleError};
pub use runtime::{
    TokioClock, VoiceRuntime, VoiceRuntimeConfig, VoiceRuntimeError, VoiceRuntimeHandle,
    WakeCallback,
};
pub use tools::{
    DEFAULT_VOICE_INSTRUCTIONS, LocalToolSideEffect, RIG_UI_OPERATIONS, TOOL_RIG_UI_ACTION,
    TOOL_VOICE_LIST_UTTERANCES, TOOL_VOICE_LOCAL_HUSH, TOOL_VOICE_RESOLVE_UTTERANCES,
    TOOL_VOICE_SAVE_REGISTER, TOOL_VOICE_SET_MARK, ToolDispatchOutcome, default_voice_tools,
    dispatch_model_tool_call, merge_voice_tools, unoffered_tool_result,
};
pub use utterance::{
    MarkId, OnsetContext, ResolvedUtteranceQuote, ResolvedUtteranceSpan, SealedUtterance,
    UtteranceAssembler, UtteranceCloseReason, UtteranceId, UtteranceListEntry,
    UtteranceLookupError, UtteranceMark, UtteranceProvenance, UtteranceRegister, UtteranceRing,
    UtteranceRingLimits, UtteranceSpanQuery,
};
pub use vad::{
    AcousticVoiceScorer, BargeInConfig, BargeInDetector, BargeInError, VoiceActivity,
    VoiceActivityEvent,
};
