//! Async Native Rig voice runtime wiring native/virtual audio I/O, offline
//! Silero VAD barge-in, 4-provider live sessions, bounded retrospective
//! utterance handles, runtime provider switching, and non-blocking JSON UI
//! channels with wake callback support.

use std::collections::HashMap;
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use rig_core::completion::ToolDefinition;
use rig_core::link::socket::Sockets;
use rig_core::live::{Activity, LiveSetup, TrackAt, Utterances};
use rig_core::session::Clock as SessionClock;
use rig_core::ws_client::WebSocketClientExt;
use rig_http::tungstenite::TungsteniteClient;
use serde_json::json;
use thiserror::Error;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tracing::{debug, warn};

use crate::adapter::{
    ProviderCredentials, ProviderProfile, ResumptionState, SummaryLimits, ToolCallSurvival,
    VoiceEvent, VoiceProviderKind, VoiceSession,
};
use crate::audio::{
    AudioBackend, AudioInputStream, AudioOutputStream, CANONICAL_RATE, CpalAudioBackend, MicMode,
};
use crate::protocol::{
    CutSupportKind, UiActionResponse, VoiceControlCommand, VoiceOutputEvent, VoiceRuntimeStatus,
    duration_ms, format_reply_end_reason, format_reply_status,
};
use crate::tools::{
    DEFAULT_VOICE_INSTRUCTIONS, LocalToolSideEffect, ToolDispatchOutcome, dispatch_model_tool_call,
    merge_voice_tools, unoffered_tool_result,
};
use crate::utterance::{
    OnsetContext, UtteranceAssembler, UtteranceCloseReason, UtteranceRing, UtteranceRingLimits,
};
use crate::vad::{BargeInConfig, BargeInDetector, BargeInError, VoiceActivity};

/// Non-blocking callback invoked whenever the voice runtime enqueues a
/// [`VoiceOutputEvent`] for the UI (for example, to wake a Bevy/winit event
/// loop without polling).
pub type WakeCallback = Arc<dyn Fn() + Send + Sync + 'static>;

/// Monotonic wall-clock [`SessionClock`] backed by Tokio timers.
#[derive(Clone, Debug)]
pub struct TokioClock {
    origin: Instant,
}

impl Default for TokioClock {
    fn default() -> Self {
        Self::new()
    }
}

impl TokioClock {
    /// Start a new monotonic clock anchored at `Instant::now()`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            origin: Instant::now(),
        }
    }
}

impl SessionClock for TokioClock {
    fn now(&self) -> Duration {
        self.origin.elapsed()
    }

    fn wait_until(&self, at: Duration) -> impl std::future::Future<Output = ()> + Send + 'static {
        let now = self.origin.elapsed();
        let remaining = at.saturating_sub(now);
        async move {
            if !remaining.is_zero() {
                tokio::time::sleep(remaining).await;
            }
        }
    }
}

/// Errors encountered when constructing or spawning [`VoiceRuntime`].
#[derive(Debug, Error)]
pub enum VoiceRuntimeError {
    /// Failed to initialize local VAD (`rig-vad` config or Silero ONNX model).
    #[error("failed to initialize VAD detector: {0}")]
    Vad(#[from] BargeInError),
    /// Failed to initialize a detached Tokio runtime thread.
    #[error("failed to start voice runtime thread: {0}")]
    Runtime(String),
}

/// Configuration for [`VoiceRuntime`].
#[derive(Clone)]
pub struct VoiceRuntimeConfig {
    /// Initial live provider profile to connect on startup (`None` starts
    /// offline with full local utterance/mic controls ready for later switch).
    pub initial_profile: Option<ProviderProfile>,
    /// API credentials for OpenAI, Gemini, and xAI.
    pub credentials: ProviderCredentials,
    /// Re-read local sign-ins on connect and reconnect, including after a provider switch.
    pub credential_source: Option<fn() -> ProviderCredentials>,
    /// Base conversational system instructions sent to live providers.
    pub instructions: String,
    /// Additional UI/Rig command [`ToolDefinition`]s merged with
    /// [`crate::tools::default_voice_tools`].
    pub extra_tools: Vec<ToolDefinition>,
    /// Initial microphone/listening mode (`MicMode::Off` by default; set to
    /// `MicMode::HandsFree` for opt-in hands-free startup).
    pub initial_mic_mode: MicMode,
    /// Optional explicit OS input device name (`None` = default microphone).
    pub input_device: Option<String>,
    /// Optional explicit OS output device name (`None` = default speaker).
    pub output_device: Option<String>,
    /// Local VAD barge-in thresholds and hysteresis.
    pub vad_config: BargeInConfig,
    /// Optional path to Silero v5 ONNX weights; when `None`, falls back cleanly
    /// to [`crate::vad::AcousticVoiceScorer`].
    pub silero_model_path: Option<PathBuf>,
    /// Retention bounds for the retrospective [`UtteranceRing`].
    pub utterance_limits: UtteranceRingLimits,
    /// Retention bounds for cross-provider [`crate::adapter::TranscriptSummary`].
    pub summary_limits: SummaryLimits,
    /// Caller utterance sealing policy (grace window, quiet/deadline timeouts).
    pub utterances_policy: Utterances,
    /// Automatically hush local speaker playback when local VAD detects
    /// [`VoiceActivity::SpeechStart`] while assistant audio is playing.
    pub auto_local_hush_on_barge_in: bool,
    /// Interval at which microphone capture frames and utterance deadlines are
    /// serviced (default `16 ms`).
    pub audio_poll_interval: Duration,
    /// Capacity of the UI -> Voice command channel.
    pub cmd_channel_capacity: usize,
    /// Capacity of the Voice -> UI event channel.
    pub event_channel_capacity: usize,
    /// Optional wake callback invoked whenever an event is pushed to the UI
    /// channel so GUI event loops can wake without busy polling.
    pub on_event_wake: Option<WakeCallback>,
}

impl VoiceRuntimeConfig {
    /// Load credentials and optional device/VAD settings from environment
    /// variables (`OPENAI_API_KEY`, `GEMINI_API_KEY`/`GOOGLE_API_KEY`,
    /// `XAI_API_KEY`, `RIG_VOICE_SILERO_MODEL`, `RIG_VOICE_INPUT_DEVICE`,
    /// `RIG_VOICE_OUTPUT_DEVICE`).
    ///
    /// Leaves `initial_mic_mode = MicMode::Off` and `initial_profile = None` so
    /// spawning at startup never opens a microphone or dials a remote provider
    /// until voice is explicitly enabled. Chain [`Self::with_env_initial_profile`]
    /// if eager connection is desired.
    #[must_use]
    pub fn from_env() -> Self {
        let non_empty_env = |var: &str| {
            std::env::var(var)
                .ok()
                .map(|v| v.trim().to_owned())
                .filter(|v| !v.is_empty())
        };
        Self {
            credentials: ProviderCredentials::from_env(),
            input_device: non_empty_env("RIG_VOICE_INPUT_DEVICE"),
            output_device: non_empty_env("RIG_VOICE_OUTPUT_DEVICE"),
            silero_model_path: non_empty_env("RIG_VOICE_SILERO_MODEL").map(PathBuf::from),
            ..Self::default()
        }
    }

    /// Populate `initial_profile` from `RIG_VOICE_PROVIDER` or the highest-priority
    /// configured credential in [`Self::credentials`].
    #[must_use]
    pub fn with_env_initial_profile(mut self) -> Self {
        self.initial_profile = ProviderProfile::from_env_default(&self.credentials);
        self
    }

    /// Attach a non-blocking wake callback invoked whenever an event is enqueued.
    #[must_use]
    pub fn with_wake_callback(mut self, wake: WakeCallback) -> Self {
        self.on_event_wake = Some(wake);
        self
    }
}

impl Default for VoiceRuntimeConfig {
    fn default() -> Self {
        Self {
            initial_profile: None,
            credentials: ProviderCredentials::default(),
            credential_source: None,
            instructions: DEFAULT_VOICE_INSTRUCTIONS.to_owned(),
            extra_tools: Vec::new(),
            initial_mic_mode: MicMode::Off,
            input_device: None,
            output_device: None,
            vad_config: BargeInConfig::default(),
            silero_model_path: None,
            utterance_limits: UtteranceRingLimits::default(),
            summary_limits: SummaryLimits::default(),
            utterances_policy: Utterances::default(),
            auto_local_hush_on_barge_in: true,
            audio_poll_interval: Duration::from_millis(16),
            cmd_channel_capacity: 128,
            event_channel_capacity: 256,
            on_event_wake: None,
        }
    }
}

impl std::fmt::Debug for VoiceRuntimeConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VoiceRuntimeConfig")
            .field("initial_profile", &self.initial_profile)
            .field("credentials", &self.credentials)
            .field("initial_mic_mode", &self.initial_mic_mode)
            .field("input_device", &self.input_device)
            .field("output_device", &self.output_device)
            .field(
                "auto_local_hush_on_barge_in",
                &self.auto_local_hush_on_barge_in,
            )
            .field("has_wake_callback", &self.on_event_wake.is_some())
            .finish_non_exhaustive()
    }
}

/// Non-blocking + async handle to a running [`VoiceRuntime`].
///
/// Designed for zero-blocking integration into Bevy/Canvas frame loops via
/// [`Self::try_send`], [`Self::try_recv`], [`Self::drain_events`], and
/// [`VoiceRuntimeConfig::on_event_wake`].
pub struct VoiceRuntimeHandle {
    cmd_tx: mpsc::Sender<VoiceControlCommand>,
    event_rx: mpsc::Receiver<VoiceOutputEvent>,
    task: Option<JoinHandle<()>>,
    bg_thread: Option<std::thread::JoinHandle<()>>,
}

impl VoiceRuntimeHandle {
    /// Cloneable command sender for dispatching [`VoiceControlCommand`]s from
    /// any UI system or thread.
    #[must_use]
    pub fn command_sender(&self) -> mpsc::Sender<VoiceControlCommand> {
        self.cmd_tx.clone()
    }

    /// Non-blocking send of one [`VoiceControlCommand`] into the voice runtime.
    ///
    /// # Errors
    /// Returns [`mpsc::error::TrySendError`] if the channel is full or closed.
    pub fn try_send(
        &self,
        cmd: VoiceControlCommand,
    ) -> Result<(), mpsc::error::TrySendError<VoiceControlCommand>> {
        self.cmd_tx.try_send(cmd)
    }

    /// Non-blocking receive of one [`VoiceOutputEvent`] from the voice runtime.
    ///
    /// # Errors
    /// Returns [`mpsc::error::TryRecvError::Empty`] when no event is queued or
    /// [`mpsc::error::TryRecvError::Disconnected`] after shutdown.
    pub fn try_recv(&mut self) -> Result<VoiceOutputEvent, mpsc::error::TryRecvError> {
        self.event_rx.try_recv()
    }

    /// Drain all currently queued [`VoiceOutputEvent`]s without blocking.
    pub fn drain_events(&mut self) -> Vec<VoiceOutputEvent> {
        let mut out = Vec::new();
        while let Ok(ev) = self.event_rx.try_recv() {
            out.push(ev);
        }
        out
    }

    /// Non-blocking microphone mode change.
    ///
    /// # Errors
    /// Returns [`mpsc::error::TrySendError`] if the command channel is full or closed.
    pub fn try_set_mic_mode(
        &self,
        mode: MicMode,
    ) -> Result<(), mpsc::error::TrySendError<VoiceControlCommand>> {
        self.try_send(VoiceControlCommand::SetMicMode(mode))
    }

    /// Non-blocking push-to-talk key state update.
    ///
    /// # Errors
    /// Returns [`mpsc::error::TrySendError`] if the command channel is full or closed.
    pub fn try_set_ptt(
        &self,
        active: bool,
    ) -> Result<(), mpsc::error::TrySendError<VoiceControlCommand>> {
        self.try_send(VoiceControlCommand::SetPushToTalk(active))
    }

    /// Non-blocking immediate local playback hush (leaves worker jobs untouched).
    ///
    /// # Errors
    /// Returns [`mpsc::error::TrySendError`] if the command channel is full or closed.
    pub fn try_hush(&self) -> Result<(), mpsc::error::TrySendError<VoiceControlCommand>> {
        self.try_send(VoiceControlCommand::LocalHush)
    }

    /// Non-blocking runtime provider switch preserving utterance handles, marks,
    /// registers, and bounded recap.
    ///
    /// # Errors
    /// Returns [`mpsc::error::TrySendError`] if the command channel is full or closed.
    pub fn try_switch_provider(
        &self,
        profile: ProviderProfile,
        recap_override: Option<String>,
    ) -> Result<(), mpsc::error::TrySendError<VoiceControlCommand>> {
        self.try_send(VoiceControlCommand::SwitchProvider {
            profile,
            recap_override,
        })
    }

    /// Non-blocking update of the visible UI [`OnsetContext`] snapshot.
    ///
    /// # Errors
    /// Returns [`mpsc::error::TrySendError`] if the command channel is full or closed.
    pub fn try_update_onset_context(
        &self,
        context: OnsetContext,
    ) -> Result<(), mpsc::error::TrySendError<VoiceControlCommand>> {
        self.try_send(VoiceControlCommand::UpdateOnsetContext(context))
    }

    /// Non-blocking reply to a [`crate::protocol::UiCommandEnvelope`].
    ///
    /// # Errors
    /// Returns [`mpsc::error::TrySendError`] if the command channel is full or closed.
    pub fn try_respond_action(
        &self,
        response: UiActionResponse,
    ) -> Result<(), mpsc::error::TrySendError<VoiceControlCommand>> {
        self.try_send(VoiceControlCommand::ActionResult(response))
    }

    /// Non-blocking purge of remote/ephemeral utterances and transcript recap.
    ///
    /// # Errors
    /// Returns [`mpsc::error::TrySendError`] if the command channel is full or closed.
    pub fn try_purge_remote_material(
        &self,
    ) -> Result<(), mpsc::error::TrySendError<VoiceControlCommand>> {
        self.try_send(VoiceControlCommand::PurgeRemoteMaterial)
    }

    /// Non-blocking shutdown request (releases hardware mic & speaker).
    ///
    /// # Errors
    /// Returns [`mpsc::error::TrySendError`] if the command channel is full or closed.
    pub fn try_shutdown(&self) -> Result<(), mpsc::error::TrySendError<VoiceControlCommand>> {
        self.try_send(VoiceControlCommand::Shutdown)
    }

    /// Async send of one [`VoiceControlCommand`].
    ///
    /// # Errors
    /// Returns [`mpsc::error::SendError`] if the runtime has shut down.
    pub async fn send(
        &self,
        cmd: VoiceControlCommand,
    ) -> Result<(), mpsc::error::SendError<VoiceControlCommand>> {
        self.cmd_tx.send(cmd).await
    }

    /// Async receive of the next [`VoiceOutputEvent`].
    pub async fn recv(&mut self) -> Option<VoiceOutputEvent> {
        self.event_rx.recv().await
    }

    /// Request graceful shutdown and await completion so hardware audio streams
    /// are deterministically released before returning.
    pub async fn shutdown(mut self) {
        let _ = self.cmd_tx.send(VoiceControlCommand::Shutdown).await;
        if let Some(task) = self.task.take() {
            let _ = task.await;
        }
        if let Some(thread) = self.bg_thread.take() {
            let _ = thread.join();
        }
    }
}

impl Drop for VoiceRuntimeHandle {
    fn drop(&mut self) {
        // Best-effort non-blocking shutdown signal so dropping the UI handle
        // (e.g. window close) promptly releases mic and speaker streams.
        let _ = self.cmd_tx.try_send(VoiceControlCommand::Shutdown);
    }
}

/// Entrypoint for spawning the Native Rig voice runtime.
pub struct VoiceRuntime;

impl VoiceRuntime {
    /// Spawn the production Native Rig voice runtime backed by real `cpal 0.17`
    /// native audio devices, `rig-http` `TungsteniteClient` WebSockets, and
    /// [`TokioClock`].
    ///
    /// Must be called inside a Tokio runtime context. For synchronous UI threads
    /// (such as Bevy systems), use [`Self::spawn_native_detached`].
    ///
    /// # Errors
    /// Returns [`VoiceRuntimeError::Vad`] if VAD initialization fails.
    pub fn spawn_native(
        config: VoiceRuntimeConfig,
    ) -> Result<VoiceRuntimeHandle, VoiceRuntimeError> {
        let audio: Arc<dyn AudioBackend> = Arc::new(CpalAudioBackend::new());
        let sockets = Sockets::new(TungsteniteClient::new());
        let clock = TokioClock::new();
        Self::spawn_with(config, audio, sockets, clock)
    }

    /// Spawn the production Native Rig voice runtime from any synchronous thread
    /// (such as a Bevy UI system). Uses the ambient Tokio runtime if present, or
    /// starts a dedicated background Tokio runtime thread that exits cleanly on
    /// shutdown or handle drop.
    ///
    /// # Errors
    /// Returns [`VoiceRuntimeError`] if VAD or background runtime creation fails.
    pub fn spawn_native_detached(
        config: VoiceRuntimeConfig,
    ) -> Result<VoiceRuntimeHandle, VoiceRuntimeError> {
        let audio: Arc<dyn AudioBackend> = Arc::new(CpalAudioBackend::new());
        let sockets = Sockets::new(TungsteniteClient::new());
        let clock = TokioClock::new();
        Self::spawn_with_detached(config, audio, sockets, clock)
    }

    /// Spawn a detached headless voice runtime backed by [`crate::audio::VirtualAudioBackend`]
    /// (zero real hardware audio devices) and `TungsteniteClient` WebSockets,
    /// suitable for isolated offline UI/Canvas tests against `rig-live-fakes`.
    ///
    /// # Errors
    /// Returns [`VoiceRuntimeError`] if VAD or background runtime creation fails.
    pub fn spawn_virtual_detached(
        config: VoiceRuntimeConfig,
        audio: Arc<crate::audio::VirtualAudioBackend>,
    ) -> Result<VoiceRuntimeHandle, VoiceRuntimeError> {
        let audio: Arc<dyn AudioBackend> = audio;
        let sockets = Sockets::new(TungsteniteClient::new());
        let clock = TokioClock::new();
        Self::spawn_with_detached(config, audio, sockets, clock)
    }

    /// Spawn a voice runtime with injectable [`AudioBackend`], [`Sockets`], and
    /// [`SessionClock`] (for deterministic offline tests against `rig-live-fakes`
    /// and [`crate::audio::VirtualAudioBackend`]).
    ///
    /// # Errors
    /// Returns [`VoiceRuntimeError::Vad`] if VAD initialization fails.
    pub fn spawn_with<B, C>(
        config: VoiceRuntimeConfig,
        audio: Arc<dyn AudioBackend>,
        sockets: Sockets<B>,
        clock: C,
    ) -> Result<VoiceRuntimeHandle, VoiceRuntimeError>
    where
        B: WebSocketClientExt + 'static,
        C: SessionClock + Clone + Send + Sync + 'static,
    {
        let (actor, cmd_tx, cmd_rx, event_rx) = Self::build_actor(config, audio, sockets, clock)?;
        let task = tokio::spawn(actor.run(cmd_rx));
        Ok(VoiceRuntimeHandle {
            cmd_tx,
            event_rx,
            task: Some(task),
            bg_thread: None,
        })
    }

    /// Spawn an injectable voice runtime from any synchronous thread (using the
    /// ambient Tokio runtime when available, or a dedicated background thread).
    ///
    /// # Errors
    /// Returns [`VoiceRuntimeError`] if VAD or background runtime creation fails.
    pub fn spawn_with_detached<B, C>(
        config: VoiceRuntimeConfig,
        audio: Arc<dyn AudioBackend>,
        sockets: Sockets<B>,
        clock: C,
    ) -> Result<VoiceRuntimeHandle, VoiceRuntimeError>
    where
        B: WebSocketClientExt + 'static,
        C: SessionClock + Clone + Send + Sync + 'static,
    {
        let (actor, cmd_tx, cmd_rx, event_rx) = Self::build_actor(config, audio, sockets, clock)?;
        if let Ok(rt_handle) = tokio::runtime::Handle::try_current() {
            let task = rt_handle.spawn(actor.run(cmd_rx));
            return Ok(VoiceRuntimeHandle {
                cmd_tx,
                event_rx,
                task: Some(task),
                bg_thread: None,
            });
        }
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|err| VoiceRuntimeError::Runtime(err.to_string()))?;
        let bg_thread = std::thread::Builder::new()
            .name("rig-native-voice".to_owned())
            .spawn(move || {
                rt.block_on(actor.run(cmd_rx));
            })
            .map_err(|err| VoiceRuntimeError::Runtime(err.to_string()))?;
        Ok(VoiceRuntimeHandle {
            cmd_tx,
            event_rx,
            task: None,
            bg_thread: Some(bg_thread),
        })
    }

    #[allow(clippy::type_complexity)]
    fn build_actor<B, C>(
        config: VoiceRuntimeConfig,
        audio: Arc<dyn AudioBackend>,
        sockets: Sockets<B>,
        clock: C,
    ) -> Result<
        (
            VoiceActor<B, C>,
            mpsc::Sender<VoiceControlCommand>,
            mpsc::Receiver<VoiceControlCommand>,
            mpsc::Receiver<VoiceOutputEvent>,
        ),
        VoiceRuntimeError,
    >
    where
        B: WebSocketClientExt + 'static,
        C: SessionClock + Clone + Send + Sync + 'static,
    {
        let vad = match &config.silero_model_path {
            Some(path) => {
                BargeInDetector::from_silero_file(path, CANONICAL_RATE, config.vad_config)?
            }
            None => BargeInDetector::offline_acoustic(CANONICAL_RATE, config.vad_config)?,
        };

        let (cmd_tx, cmd_rx) = mpsc::channel(config.cmd_channel_capacity.max(1));
        let (event_tx, event_rx) = mpsc::channel(config.event_channel_capacity.max(1));

        let actor = VoiceActor {
            config,
            audio,
            sockets,
            clock,
            vad,
            event_tx,
            mic_mode: MicMode::Off,
            ptt_active: false,
            mic_stream: None,
            speaker_stream: None,
            active_profile: None,
            session: None,
            provider_ready: false,
            session_generation: 0,
            resumption: ResumptionState::default(),
            utterance_ring: UtteranceRing::default(),
            utterance_assembler: UtteranceAssembler::default(),
            latest_onset_context: None,
            pinned_speech_onset: None,
            active_reply: None,
            next_request_id: 1,
            pending_ui_calls: HashMap::new(),
            capture_pcm_scratch: Vec::with_capacity(2_048),
            capture_bytes_scratch: Vec::with_capacity(4_096),
        };
        Ok((actor, cmd_tx, cmd_rx, event_rx))
    }
}

struct PendingUiCall {
    session_generation: u64,
    reply_id: u64,
    call_id: String,
    survival: ToolCallSurvival,
    retired: bool,
}

struct VoiceActor<B: WebSocketClientExt + 'static, C: SessionClock + Clone + Send + Sync + 'static>
{
    config: VoiceRuntimeConfig,
    audio: Arc<dyn AudioBackend>,
    sockets: Sockets<B>,
    clock: C,
    vad: BargeInDetector,
    event_tx: mpsc::Sender<VoiceOutputEvent>,

    mic_mode: MicMode,
    ptt_active: bool,
    mic_stream: Option<Box<dyn AudioInputStream>>,
    speaker_stream: Option<Box<dyn AudioOutputStream>>,

    active_profile: Option<ProviderProfile>,
    session: Option<VoiceSession>,
    provider_ready: bool,
    session_generation: u64,
    resumption: ResumptionState,

    utterance_ring: UtteranceRing,
    utterance_assembler: UtteranceAssembler,
    latest_onset_context: Option<OnsetContext>,
    pinned_speech_onset: Option<OnsetContext>,
    active_reply: Option<u64>,

    next_request_id: u64,
    pending_ui_calls: HashMap<u64, PendingUiCall>,

    capture_pcm_scratch: Vec<i16>,
    capture_bytes_scratch: Vec<u8>,
}

impl<B, C> VoiceActor<B, C>
where
    B: WebSocketClientExt + 'static,
    C: SessionClock + Clone + Send + Sync + 'static,
{
    async fn run(mut self, mut cmd_rx: mpsc::Receiver<VoiceControlCommand>) {
        self.resumption = ResumptionState::with_limits(self.config.summary_limits);
        self.utterance_ring = UtteranceRing::new(self.config.utterance_limits);
        self.utterance_assembler = UtteranceAssembler::new(self.config.utterances_policy);

        // Apply initial mic mode and initial provider profile (if configured).
        self.apply_mic_mode(self.config.initial_mic_mode);
        if let Some(profile) = self.config.initial_profile.clone() {
            self.connect_provider(profile, None);
        }
        self.emit_status();

        let poll_interval = self
            .config
            .audio_poll_interval
            .max(Duration::from_millis(2));
        let mut audio_tick = tokio::time::interval(poll_interval);
        audio_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        loop {
            if self.session.is_some() {
                let clock = self.clock.clone();
                enum Step {
                    Cmd(Option<VoiceControlCommand>),
                    Tick,
                    Turn(Result<ControlFlow<()>, crate::adapter::VoiceAdapterError>),
                }

                let step = {
                    let Some(session) = self.session.as_mut() else {
                        continue;
                    };
                    tokio::select! {
                        biased;
                        cmd = cmd_rx.recv() => Step::Cmd(cmd),
                        _ = audio_tick.tick() => Step::Tick,
                        res = session.turn(&clock) => Step::Turn(res),
                    }
                };

                match step {
                    Step::Cmd(Some(cmd)) => {
                        if self.handle_command(cmd) {
                            break;
                        }
                    }
                    Step::Cmd(None) => break,
                    Step::Tick => {
                        self.poll_audio_and_deadlines();
                    }
                    Step::Turn(Ok(flow)) => {
                        self.drain_session_events();
                        if matches!(flow, ControlFlow::Break(())) {
                            self.handle_session_ended("session closed cleanly".to_owned());
                        }
                    }
                    Step::Turn(Err(err)) => {
                        self.drain_session_events();
                        self.handle_session_ended(err.to_string());
                    }
                }
            } else {
                tokio::select! {
                    biased;
                    cmd = cmd_rx.recv() => match cmd {
                        Some(cmd) => {
                            if self.handle_command(cmd) {
                                break;
                            }
                        }
                        None => break,
                    },
                    _ = audio_tick.tick() => {
                        self.poll_audio_and_deadlines();
                    }
                }
            }
        }

        // Graceful cleanup: flush open utterance, close session, release mic & speaker.
        self.flush_open_utterance_on_close();
        if let Some(mut session) = self.session.take() {
            let _ = session.close(self.clock.now());
        }
        self.mic_stream = None;
        self.speaker_stream = None;
        self.emit(VoiceOutputEvent::ShutdownComplete);
    }

    fn emit(&self, event: VoiceOutputEvent) {
        if self.event_tx.try_send(event).is_err() {
            warn!("voice event channel full or disconnected; dropping event");
        } else if let Some(wake) = &self.config.on_event_wake {
            wake();
        }
    }

    fn emit_status(&self) {
        let assistant_speaking = self.active_reply.is_some()
            || self
                .speaker_stream
                .as_ref()
                .is_some_and(|s| !s.queued_duration().is_zero());
        self.emit(VoiceOutputEvent::StatusChanged(VoiceRuntimeStatus {
            mic_mode: self.mic_mode,
            ptt_active: self.ptt_active,
            mic_stream_open: self.mic_stream.is_some(),
            local_speaking: self.vad.is_speaking(),
            active_provider: self.active_profile.as_ref().map(|p| p.kind),
            active_model: self.active_profile.as_ref().map(|p| p.model.clone()),
            provider_ready: self.provider_ready,
            assistant_speaking,
            retained_utterances: self.utterance_ring.len(),
        }));
    }

    /// Returns `true` when the runtime should exit cleanly.
    fn handle_command(&mut self, cmd: VoiceControlCommand) -> bool {
        match cmd {
            VoiceControlCommand::SetMicMode(mode) => {
                self.apply_mic_mode(mode);
                self.emit_status();
            }
            VoiceControlCommand::SetPushToTalk(active) => {
                let was_active = self.ptt_active;
                self.ptt_active = active;
                if self.mic_mode == MicMode::PushToTalk {
                    if active && !was_active {
                        self.pinned_speech_onset = self.latest_onset_context.clone();
                        if let Some(ctx) = self.pinned_speech_onset.clone() {
                            self.utterance_assembler.set_onset_context(ctx);
                        }
                    } else if !active && was_active {
                        let now = self.clock.now();
                        if let Some(session) = self.session.as_mut()
                            && self.provider_ready
                        {
                            let _ = session.send_end_of_speech(now);
                        }
                    }
                }
                self.emit_status();
            }
            VoiceControlCommand::LocalHush => {
                self.perform_local_hush();
            }
            VoiceControlCommand::SwitchProvider {
                profile,
                recap_override,
            } => {
                self.connect_provider(profile, recap_override.as_deref());
                self.emit_status();
            }
            VoiceControlCommand::Reconnect => {
                if let Some(profile) = self.active_profile.clone() {
                    self.connect_provider(profile, None);
                    self.emit_status();
                } else {
                    self.emit(VoiceOutputEvent::Error {
                        message: "cannot reconnect: no provider profile configured".to_owned(),
                    });
                }
            }
            VoiceControlCommand::UpdateOnsetContext(ctx) => {
                self.latest_onset_context = Some(ctx);
            }
            VoiceControlCommand::UpdateTools(tools) => {
                self.config.extra_tools = tools;
            }
            VoiceControlCommand::ActionResult(response) => {
                self.handle_ui_action_response(response);
            }
            VoiceControlCommand::SendText(text) => {
                let now = self.clock.now();
                if let Some(session) = self.session.as_mut() {
                    if self.provider_ready {
                        if let Err(err) = session.send_text(now, text) {
                            self.emit(VoiceOutputEvent::Error {
                                message: format!("send_text failed: {err}"),
                            });
                        } else {
                            self.drain_session_events();
                        }
                    } else {
                        self.emit(VoiceOutputEvent::Error {
                            message: "cannot send text before provider session is ready".to_owned(),
                        });
                    }
                } else {
                    self.emit(VoiceOutputEvent::Error {
                        message: "cannot send text: no live provider connected".to_owned(),
                    });
                }
            }
            VoiceControlCommand::SetMark { name } => {
                let mark = self
                    .utterance_ring
                    .set_mark(name, duration_ms(self.clock.now()));
                self.emit(VoiceOutputEvent::MarkSet(mark));
            }
            VoiceControlCommand::SaveRegister { name, query } => {
                match self
                    .utterance_ring
                    .save_register(name, &query, duration_ms(self.clock.now()))
                {
                    Ok(reg) => self.emit(VoiceOutputEvent::RegisterSaved(reg)),
                    Err(err) => self.emit(VoiceOutputEvent::Error {
                        message: err.to_string(),
                    }),
                }
            }
            VoiceControlCommand::ResolveUtterances { request_id, query } => {
                let result = self.utterance_ring.resolve(&query);
                self.emit(VoiceOutputEvent::UtterancesResolved { request_id, result });
            }
            VoiceControlCommand::PurgeRemoteMaterial => {
                let _ = self.utterance_ring.purge_remote_material();
                self.resumption.summary.clear();
                self.latest_onset_context = None;
                self.pinned_speech_onset = None;
                self.emit_status();
            }
            VoiceControlCommand::Shutdown => {
                return true;
            }
        }
        false
    }

    fn apply_mic_mode(&mut self, mode: MicMode) {
        self.mic_mode = mode;
        if mode != MicMode::PushToTalk {
            self.ptt_active = false;
        }
        if !mode.requires_input_stream() {
            // Hard mic-off: physically drop the capture stream and reset VAD.
            self.mic_stream = None;
            self.vad.reset();
            self.pinned_speech_onset = None;
            return;
        }
        if self.mic_stream.is_none() {
            match self.audio.open_input(self.config.input_device.as_deref()) {
                Ok(stream) => self.mic_stream = Some(stream),
                Err(err) => {
                    self.emit(VoiceOutputEvent::Error {
                        message: format!("failed to open microphone: {err}"),
                    });
                }
            }
        }
    }

    fn ensure_speaker_open(&mut self) -> Option<&mut Box<dyn AudioOutputStream>> {
        if self.speaker_stream.is_none() {
            match self.audio.open_output(self.config.output_device.as_deref()) {
                Ok(stream) => self.speaker_stream = Some(stream),
                Err(err) => {
                    self.emit(VoiceOutputEvent::Error {
                        message: format!("failed to open speaker: {err}"),
                    });
                    return None;
                }
            }
        }
        self.speaker_stream.as_mut()
    }

    fn perform_local_hush(&mut self) {
        let played = self
            .speaker_stream
            .as_mut()
            .map_or(Duration::ZERO, |speaker| speaker.hush());
        let reply = self.active_reply.take();
        self.emit(VoiceOutputEvent::LocalHushed {
            reply,
            played_ms: duration_ms(played),
        });

        if let Some(reply_id) = reply {
            self.retire_calls_on_cut(reply_id);
            if self.provider_ready
                && let Some(session) = self.session.as_mut()
            {
                let now = self.clock.now();
                if let Err(err) = session.cut(now, reply_id, played) {
                    self.emit(VoiceOutputEvent::Error {
                        message: format!("provider cut notification failed: {err}"),
                    });
                } else {
                    self.drain_session_events();
                }
            }
        }
        self.emit_status();
    }

    fn connect_provider(&mut self, mut profile: ProviderProfile, recap_override: Option<&str>) {
        let from_kind = self.active_profile.as_ref().map(|p| p.kind);

        // Flush any open partial user utterance before tearing down old provider.
        self.flush_open_utterance_on_close();

        // Immediately hush any stale local speaker audio from the previous provider.
        if let Some(speaker) = self.speaker_stream.as_mut() {
            let _ = speaker.hush();
        }
        self.active_reply = None;

        // Absorb resumption state from previous session (preserving Gemini handle & bounded recap).
        if let Some(mut prev) = self.session.take() {
            let _ = prev.close(self.clock.now());
            self.resumption = prev.into_resumption_state();
        }

        // Bump generation so stale UI action replies from the old session cannot leak into the new one.
        self.session_generation = self.session_generation.saturating_add(1);
        for call in self.pending_ui_calls.values_mut() {
            call.retired = true;
        }
        self.provider_ready = false;

        if profile.utterances.is_none() && profile.kind.has_native_utterance_tracker() {
            profile.utterances = Some(self.config.utterances_policy);
        }

        let base_setup = LiveSetup {
            model: profile.model.clone(),
            instructions: self.config.instructions.clone(),
            tools: merge_voice_tools(&self.config.extra_tools),
            voice: profile.voice.clone(),
            ..LiveSetup::default()
        };

        if let Some(source) = self.config.credential_source {
            self.config.credentials = source();
        }
        let target_kind = profile.kind;
        match VoiceSession::open(
            &profile,
            &self.config.credentials,
            &base_setup,
            self.resumption.clone(),
            recap_override,
            &self.sockets,
        ) {
            Ok(session) => {
                self.active_profile = Some(profile);
                self.session = Some(session);
                self.emit(VoiceOutputEvent::ProviderSwitched {
                    from: from_kind,
                    to: target_kind,
                    preserved_utterances: self.utterance_ring.len(),
                    preserved_marks: self.utterance_ring.marks().len(),
                });
            }
            Err(err) => {
                self.active_profile = Some(profile);
                self.session = None;
                self.emit(VoiceOutputEvent::Error {
                    message: format!("failed to open provider `{}`: {err}", target_kind.as_str()),
                });
            }
        }
    }

    fn handle_session_ended(&mut self, reason: String) {
        self.flush_open_utterance_on_close();
        let ended_provider = self.active_profile.as_ref().map(|p| p.kind);
        if let Some(prev) = self.session.take() {
            self.resumption = prev.into_resumption_state();
        }
        self.provider_ready = false;
        self.active_reply = None;
        self.session_generation = self.session_generation.saturating_add(1);
        for call in self.pending_ui_calls.values_mut() {
            call.retired = true;
        }
        if let Some(provider) = ended_provider {
            self.emit(VoiceOutputEvent::ProviderDisconnected { provider, reason });
        }
        self.emit_status();
    }

    fn poll_audio_and_deadlines(&mut self) {
        let now = self.clock.now();

        // Advance provider-neutral utterance assembly deadlines (seals missing finals).
        if let Some((text, reason, onset)) = self.utterance_assembler.on_tick(now) {
            self.seal_utterance(&text, reason, onset, now);
        }

        // Read available microphone audio when stream is open.
        self.capture_pcm_scratch.clear();
        let read_result = if let Some(mic) = self.mic_stream.as_mut() {
            // Drain up to ~64 ms per tick (1,536 samples at 24 kHz) so bursts stay smooth.
            mic.take_pcm_24k(
                CANONICAL_RATE.samples_for_ms(64),
                &mut self.capture_pcm_scratch,
            )
        } else {
            return;
        };

        let samples_read = match read_result {
            Ok(n) => n,
            Err(err) => {
                self.emit(VoiceOutputEvent::Error {
                    message: format!("microphone read error: {err}"),
                });
                return;
            }
        };

        if samples_read == 0 {
            return;
        }

        // Muted mode drains the hardware buffer to avoid stale buildup, then drops all samples.
        if !self.mic_mode.runs_local_vad() {
            return;
        }

        let vad_events = self
            .vad
            .push_pcm16_with_clock(&self.capture_pcm_scratch, now);
        let track_pos = TrackAt(self.vad.stream_position());

        for ev in vad_events {
            self.emit(VoiceOutputEvent::MicActivity {
                activity: ev.activity,
                at_ms: duration_ms(ev.at),
            });

            match ev.activity {
                VoiceActivity::SpeechStart => {
                    // Capture visible UI context snapshot at speech onset!
                    let onset = self.latest_onset_context.clone();
                    self.pinned_speech_onset = onset.clone();

                    // Auto local barge-in hush when assistant audio is active in HandsFree mode.
                    if self.config.auto_local_hush_on_barge_in
                        && self.mic_mode == MicMode::HandsFree
                        && (self.active_reply.is_some()
                            || self
                                .speaker_stream
                                .as_ref()
                                .is_some_and(|s| !s.queued_duration().is_zero()))
                    {
                        self.perform_local_hush();
                    }

                    let closed = self.utterance_assembler.on_activity(
                        now,
                        track_pos,
                        Activity::Started,
                        onset,
                    );
                    for (text, reason, ctx) in closed {
                        self.seal_utterance(&text, reason, ctx, now);
                    }
                }
                VoiceActivity::SpeechEnd => {
                    let closed = self.utterance_assembler.on_activity(
                        now,
                        track_pos,
                        Activity::EndedAt(TrackAt(ev.at)),
                        None,
                    );
                    for (text, reason, ctx) in closed {
                        self.seal_utterance(&text, reason, ctx, now);
                    }
                }
            }

            // Forward local VAD activity marks to the provider session when ready and forwarding.
            if self.mic_mode.forwards_to_provider(self.ptt_active)
                && self.provider_ready
                && let Some(session) = self.session.as_mut()
            {
                let _ = session.send_activity(now, ev);
            }
        }

        // Forward audio to live provider ONLY when mode permits (`HandsFree` or active `PushToTalk`).
        // `Sleep`, `Muted`, and `Off` NEVER send microphone audio to cloud providers.
        if self.mic_mode.forwards_to_provider(self.ptt_active)
            && self.provider_ready
            && let Some(session) = self.session.as_mut()
        {
            self.capture_bytes_scratch.clear();
            self.capture_bytes_scratch
                .reserve(self.capture_pcm_scratch.len().saturating_mul(2));
            for &s in &self.capture_pcm_scratch {
                self.capture_bytes_scratch
                    .extend_from_slice(&s.to_le_bytes());
            }
            if let Err(err) = session.send_audio(now, CANONICAL_RATE, &self.capture_bytes_scratch) {
                self.emit(VoiceOutputEvent::Error {
                    message: format!("failed to send mic audio: {err}"),
                });
            } else {
                self.drain_session_events();
            }
        }
    }

    fn drain_session_events(&mut self) {
        let mut drained = Vec::new();
        if let Some(session) = self.session.as_mut() {
            while let Some(ev) = session.next_event() {
                drained.push(ev);
            }
        }
        for ev in drained {
            self.process_voice_event(ev);
        }
    }

    fn process_voice_event(&mut self, event: VoiceEvent) {
        let now = self.clock.now();
        let active_kind = self
            .active_profile
            .as_ref()
            .map_or(VoiceProviderKind::GptLive, |p| p.kind);

        match event {
            VoiceEvent::Ready {
                provider,
                session_id,
                model,
                cut_support,
                tool_call_survival,
                ..
            } => {
                self.provider_ready = true;
                self.emit(VoiceOutputEvent::Ready {
                    provider,
                    session_id,
                    model,
                    cut_support: CutSupportKind::from(cut_support),
                    tool_call_survival,
                });
                self.emit_status();
            }
            VoiceEvent::PersonStarted { .. } => {
                if self.pinned_speech_onset.is_none() {
                    let onset = self.latest_onset_context.clone();
                    self.pinned_speech_onset = onset.clone();
                    if let Some(ctx) = onset {
                        self.utterance_assembler.set_onset_context(ctx);
                    }
                }
            }
            VoiceEvent::PersonStopped => {}
            VoiceEvent::Heard { text, done } => {
                self.emit(VoiceOutputEvent::Heard {
                    text: text.clone(),
                    done,
                });
                // When using a provider without rig-core's built-in `Utterances`
                // tracker (OpenAI Realtime, Gemini Live, Grok Voice), assemble
                // and seal utterances locally.
                if !active_kind.has_native_utterance_tracker() {
                    let track_pos = TrackAt(self.vad.stream_position());
                    let fallback_onset = self
                        .pinned_speech_onset
                        .clone()
                        .or_else(|| self.latest_onset_context.clone());
                    let (_admitted, closed) = self.utterance_assembler.on_caption(
                        now,
                        track_pos,
                        &text,
                        done,
                        fallback_onset,
                    );
                    for (sealed_text, reason, onset) in closed {
                        self.seal_utterance(&sealed_text, reason, onset, now);
                    }
                }
            }
            VoiceEvent::PersonSaid { text, why } => {
                // Native `GptLive` `Utterances` sealed this utterance directly.
                self.utterance_assembler.clear_fragments();
                let onset = self
                    .utterance_assembler
                    .take_onset_context()
                    .or_else(|| self.pinned_speech_onset.take())
                    .or_else(|| self.latest_onset_context.clone());
                self.seal_utterance(&text, UtteranceCloseReason::from(why), onset, now);
            }
            VoiceEvent::ReplyStarted { reply } => {
                // Substantive reply closes any pending partial user utterance.
                if !active_kind.has_native_utterance_tracker()
                    && let Some((text, reason, onset)) =
                        self.utterance_assembler.on_substantive_reply()
                {
                    self.seal_utterance(&text, reason, onset, now);
                }
                self.active_reply = Some(reply);
                if let Some(speaker) = self.speaker_stream.as_mut() {
                    speaker.reset_played_duration();
                }
                self.emit(VoiceOutputEvent::ReplyStarted { reply });
                self.emit_status();
            }
            VoiceEvent::Audio(chunk) => {
                if self.active_reply == Some(chunk.reply)
                    && let Some(speaker) = self.ensure_speaker_open()
                    && let Err(err) = speaker.push_pcm_24k_le_bytes(&chunk.data)
                {
                    self.emit(VoiceOutputEvent::Error {
                        message: format!("speaker playback error: {err}"),
                    });
                }
            }
            VoiceEvent::Said { reply, text, done } => {
                self.emit(VoiceOutputEvent::Said { reply, text, done });
            }
            VoiceEvent::ToolCall {
                reply,
                call,
                name,
                arguments,
                survival,
            } => {
                self.handle_model_tool_call(active_kind, reply, call, name, arguments, survival);
            }
            VoiceEvent::ToolCallEnded { reply, call, .. } => {
                for pending in self.pending_ui_calls.values_mut() {
                    if pending.session_generation == self.session_generation
                        && pending.reply_id == reply
                        && pending.call_id == call
                    {
                        pending.retired = true;
                    }
                }
            }
            VoiceEvent::ReplyEnded { reply, status, why } => {
                if self.active_reply == Some(reply) {
                    self.active_reply = None;
                }
                if active_kind.tool_call_survival() == ToolCallSurvival::RetiredOnAnyReplyEnd {
                    for pending in self.pending_ui_calls.values_mut() {
                        if pending.session_generation == self.session_generation
                            && pending.reply_id == reply
                        {
                            pending.retired = true;
                        }
                    }
                }
                self.emit(VoiceOutputEvent::ReplyEnded {
                    reply,
                    status: format_reply_status(status),
                    reason: format_reply_end_reason(why),
                });
                self.emit_status();
            }
            VoiceEvent::CutSettled { reply, outcome } => {
                self.emit(VoiceOutputEvent::CutSettled { reply, outcome });
            }
            VoiceEvent::Ended { reason } => {
                self.handle_session_ended(reason);
            }
            VoiceEvent::Error(err) => {
                self.emit(VoiceOutputEvent::Error {
                    message: err.to_string(),
                });
            }
            VoiceEvent::ResumptionUpdated
            | VoiceEvent::GoAway { .. }
            | VoiceEvent::BackendEvent { .. } => {
                debug!("live provider lifecycle event received");
            }
        }
    }

    fn handle_model_tool_call(
        &mut self,
        provider: VoiceProviderKind,
        reply_id: u64,
        call_id: String,
        tool_name: String,
        arguments: String,
        survival: ToolCallSurvival,
    ) {
        let now = self.clock.now();
        let now_ms = duration_ms(now);
        let request_id = self.next_request_id;
        self.next_request_id = self.next_request_id.saturating_add(1);

        let onset_snapshot = self
            .pinned_speech_onset
            .clone()
            .or_else(|| self.latest_onset_context.clone());

        let offered = merge_voice_tools(&self.config.extra_tools);
        let outcome = match unoffered_tool_result(&tool_name, &offered) {
            Some(tool_result_json) => ToolDispatchOutcome::HandledLocally {
                tool_result_json,
                side_effect: LocalToolSideEffect::None,
            },
            None => dispatch_model_tool_call(
                request_id,
                provider,
                reply_id,
                &call_id,
                &tool_name,
                &arguments,
                onset_snapshot,
                &mut self.utterance_ring,
                now_ms,
            ),
        };
        match outcome {
            ToolDispatchOutcome::HandledLocally {
                tool_result_json,
                side_effect,
            } => {
                match side_effect {
                    LocalToolSideEffect::None => {}
                    LocalToolSideEffect::LocalHush => {
                        self.perform_local_hush();
                    }
                    LocalToolSideEffect::MarkCreated(mark) => {
                        self.emit(VoiceOutputEvent::MarkSet(mark));
                    }
                    LocalToolSideEffect::RegisterSaved(reg) => {
                        self.emit(VoiceOutputEvent::RegisterSaved(reg));
                    }
                }
                if let Some(session) = self.session.as_mut()
                    && self.provider_ready
                    && let Err(err) =
                        session.send_tool_result(now, reply_id, call_id, tool_result_json)
                {
                    self.emit(VoiceOutputEvent::Error {
                        message: format!("failed to send local tool result: {err}"),
                    });
                }
            }
            ToolDispatchOutcome::ForwardToUi(envelope) => {
                let _ = self.pending_ui_calls.insert(
                    request_id,
                    PendingUiCall {
                        session_generation: self.session_generation,
                        reply_id,
                        call_id,
                        survival,
                        retired: false,
                    },
                );
                self.emit(VoiceOutputEvent::ActionRequest(envelope));
            }
        }
    }

    fn handle_ui_action_response(&mut self, response: UiActionResponse) {
        let Some(pending) = self.pending_ui_calls.remove(&response.request_id) else {
            debug!(
                request_id = response.request_id,
                "ignoring unknown or duplicate UI action response"
            );
            return;
        };
        if pending.retired || pending.session_generation != self.session_generation {
            debug!(
                request_id = response.request_id,
                "ignoring UI action response for retired/previous-session tool call"
            );
            return;
        }
        let output_json = json!({
            "ok": response.ok,
            "payload": response.payload,
            "error": response.error,
        })
        .to_string();
        if let Some(session) = self.session.as_mut()
            && self.provider_ready
        {
            let now = self.clock.now();
            if let Err(err) =
                session.send_tool_result(now, pending.reply_id, pending.call_id, output_json)
            {
                self.emit(VoiceOutputEvent::Error {
                    message: format!("failed to send UI tool result to provider: {err}"),
                });
            }
        }
    }

    fn retire_calls_on_cut(&mut self, reply_id: u64) {
        for pending in self.pending_ui_calls.values_mut() {
            if pending.session_generation == self.session_generation
                && pending.reply_id == reply_id
                && matches!(
                    pending.survival,
                    ToolCallSurvival::RetiredOnAnyReplyEnd
                        | ToolCallSurvival::HeldUntilCompletedRetiredOnCut
                        | ToolCallSurvival::ClientRetiredBackendSurvivesCut
                )
            {
                pending.retired = true;
            }
        }
    }

    fn seal_utterance(
        &mut self,
        text: &str,
        reason: UtteranceCloseReason,
        onset: Option<OnsetContext>,
        now: Duration,
    ) {
        let provider = self
            .active_profile
            .as_ref()
            .map_or(VoiceProviderKind::GptLive, |p| p.kind);
        if let Some(sealed) =
            self.utterance_ring
                .seal(text, provider, reason, onset, duration_ms(now))
        {
            self.emit(VoiceOutputEvent::UtteranceSealed(sealed));
            self.emit_status();
        }
    }

    fn flush_open_utterance_on_close(&mut self) {
        let now = self.clock.now();
        if let Some((text, reason, onset)) = self.utterance_assembler.on_session_close() {
            self.seal_utterance(&text, reason, onset, now);
        }
    }
}
