//! Bevy UI adapter wiring [`rig_native_voice`] into Native Rig's [`Client`].
//!
//! Responsibilities:
//! - Hard mic-off default: installing this module never opens a microphone or
//!   dials a live voice provider until explicitly activated (`SPC v v` / `:voice`,
//!   `:voice-provider <name>`, [`VoiceBridge::activate_native`], or
//!   [`VoiceBridge::attach_handle`]).
//! - Local control (`VoiceOp::Toggle`, `VoiceOp::Provider`, `VoiceOp::Hush`)
//!   with immediate local playback hush that never touches running worker turns.
//! - Non-blocking Bevy `Update` bridge using [`VoiceRuntimeHandle::try_send`],
//!   [`VoiceRuntimeHandle::try_recv`], and [`Wake`] so voice events wake the
//!   windowed event loop without polling or blocking frames.
//! - Authoritative structured execution of `rig_ui_action` operations
//!   (`session.inspect`, `draft.create`, `draft.append`, `draft.replace`,
//!   `draft.read_back`, `draft.send_literal`, `view.focus`, `command.run`,
//!   `picker.select`, `worker.stop_turn`, `voice.switch`) with:
//!   - zero keystroke synthesis and zero dependence on Insert/Normal mode,
//!   - literal draft preservation (`literal: true`, never executing leading `/`),
//!   - verbatim retrospective quote injection (never trusting paraphrased `args.text`),
//!   - strict draft/picker/turn/snapshot revision & onset-order checks,
//!   - explicit ambiguity and stale/mismatched recipient refusal,
//!   - remote-session privacy (`ephemeral` tagging, secret-picker redaction, and
//!     automatic `PurgeRemoteMaterial` on remote detach).

use std::collections::VecDeque;
use std::sync::Arc;

use bevy::prelude::*;
use rig_ecs::tasks::Wake;
use rig_native_voice::{
    MicMode, OnsetContext, ProviderProfile, UiActionResponse, UiCommandEnvelope, VoiceOutputEvent,
    VoiceProviderKind, VoiceRuntime, VoiceRuntimeConfig, VoiceRuntimeHandle, VoiceRuntimeStatus,
};
use rig_session_protocol::{Agent, Block, Picker};
use rig_tui::RequestRedraw;
use serde_json::{Value, json};

use crate::client::draft::{DraftError, DraftId, Recipient};
use crate::client::link::Outcome;
use crate::client::ops::{Action, CATALOG};
use crate::client::panes::{Axis, Buffer, Dir};
use crate::client::plugin::{ClientUi, NativeClient, run_action_without_editor};
use crate::client::{Client, CommandLine, SendError, Slot, VoiceOp};

const MAX_ONSET_SNAPSHOTS: usize = 32;

/// Installs the Native Rig voice UI bridge into a Bevy [`App`].
///
/// Safe for both the full windowed `CanvasPlugin` and minimal headless test
/// apps: initializes [`NativeClient`], [`ClientUi`], [`VoiceBridge`], and
/// `Messages<RequestRedraw>` idempotently, and schedules [`drive_voice`] in
/// [`Update`] (strictly after `PreUpdate` link polling/key routing and before
/// `PostUpdate` editor sync/rendering).
///
/// Mic and provider connections remain completely inactive until explicitly
/// enabled by a [`VoiceOp`] or [`VoiceBridge`] activation call.
pub(crate) fn install(app: &mut App) {
    app.init_resource::<NativeClient>()
        .init_resource::<ClientUi>()
        .init_resource::<VoiceBridge>()
        .add_message::<RequestRedraw>()
        .add_systems(Update, drive_voice);
}

/// Start only the explicitly named provider; a missing key never opens the mic.
pub(crate) fn hands_free_start(mut client: ResMut<NativeClient>, mut bridge: ResMut<VoiceBridge>) {
    let Some(kind) = std::env::var("RIG_VOICE_PROVIDER")
        .ok()
        .and_then(|name| VoiceProviderKind::parse(&name))
    else {
        push_note(
            &mut client,
            "mic off: choose RIG_VOICE_PROVIDER explicitly".into(),
        );
        return;
    };
    if !rig_native_voice::ProviderCredentials::from_env().has_key(kind) {
        push_note(
            &mut client,
            format!("mic off: missing credentials for {}", kind.as_str()),
        );
        return;
    }
    bridge.desired_provider = Some(kind);
    client.voice.push(VoiceOp::Toggle);
}

#[derive(Clone, Debug)]
struct OnsetSnapshot {
    id: u64,
    context: OnsetContext,
    picker_id: Option<String>,
    picker_revision: Option<u64>,
    session_incarnation: Option<String>,
    agent_turn: Option<String>,
}

/// Bevy resource owning the non-blocking handle and UI-side voice state.
///
/// Isolated tests can inject a headless runtime backed by
/// [`rig_native_voice::VirtualAudioBackend`] and `rig-live-fakes` via
/// [`Self::attach_handle`], or test structured operations synchronously via
/// [`Self::execute_ui_action`].
#[derive(Resource, Default)]
pub struct VoiceBridge {
    runtime: Option<VoiceRuntimeHandle>,
    desired_provider: Option<VoiceProviderKind>,
    status: VoiceRuntimeStatus,
    last_onset_context: Option<OnsetContext>,
    snapshots: VecDeque<OnsetSnapshot>,
    next_snapshot_id: u64,
    purged_detach_epoch: u64,
    history_sequence: u64,
    pending_history: Option<u64>,
    /// Most recent user transcript text reported by the voice runtime.
    pub last_heard: Option<String>,
    /// Most recent assistant reply text reported by the voice runtime.
    pub last_said: Option<String>,
    /// Most recent voice subsystem error string, if any.
    pub last_error: Option<String>,
}

impl VoiceBridge {
    /// Attach an already-spawned [`VoiceRuntimeHandle`] (for deterministic
    /// offline tests using `VirtualAudioBackend` and `rig-live-fakes`, or custom
    /// embedders).
    #[allow(dead_code)]
    pub fn attach_handle(&mut self, handle: VoiceRuntimeHandle) {
        self.runtime = Some(handle);
        self.last_onset_context = None;
    }

    /// Explicitly spawn the real native voice runtime (`cpal 0.17` + live
    /// WebSockets) with `config` and an optional Bevy [`Wake`] callback.
    ///
    /// # Errors
    /// Returns an error string if VAD or background runtime creation fails.
    pub fn activate_native(
        &mut self,
        mut config: VoiceRuntimeConfig,
        wake: Option<&Wake>,
    ) -> Result<(), String> {
        if config.on_event_wake.is_none()
            && let Some(w) = wake
        {
            let w = w.clone();
            config = config.with_wake_callback(Arc::new(move || w.wake()));
        }
        let handle = VoiceRuntime::spawn_native_detached(config).map_err(|err| err.to_string())?;
        self.runtime = Some(handle);
        self.last_onset_context = None;
        Ok(())
    }

    /// Latest status snapshot emitted by the voice runtime (defaults to
    /// `MicMode::Off`, disconnected).
    #[allow(dead_code)]
    #[must_use]
    pub const fn status(&self) -> &VoiceRuntimeStatus {
        &self.status
    }

    /// Whether a voice runtime handle is currently attached.
    #[allow(dead_code)]
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.runtime.is_some()
    }

    /// Mutable access to the underlying [`VoiceRuntimeHandle`], if active.
    #[allow(dead_code)]
    pub fn handle_mut(&mut self) -> Option<&mut VoiceRuntimeHandle> {
        self.runtime.as_mut()
    }

    /// Request non-blocking shutdown and drop the attached runtime handle.
    #[allow(dead_code)]
    pub fn detach_and_shutdown(&mut self) {
        if let Some(handle) = self.runtime.take() {
            let _ = handle.try_shutdown();
        }
        self.status = VoiceRuntimeStatus::default();
        self.last_onset_context = None;
    }

    /// Synchronously execute one structured [`UiCommandEnvelope`] against
    /// `client` and `ui`, enforcing literal preservation, verbatim quote
    /// injection, revision/onset-order checks, privacy, and recipient safety.
    ///
    /// Returns the correlated [`UiActionResponse`] to send back to the live
    /// voice provider.
    pub fn execute_ui_action(
        &mut self,
        envelope: &UiCommandEnvelope,
        client: &mut Client,
        ui: &mut ClientUi,
    ) -> UiActionResponse {
        // Defense-in-depth: if quote handles were requested, the voice
        // controller must have resolved verbatim text before forwarding.
        if !envelope.quoted_span_ids.is_empty() && envelope.combined_verbatim_text.is_none() {
            return err_response(
                envelope.request_id,
                "unresolved_quote",
                "quoted_span_ids were provided without controller-resolved verbatim text",
                Value::Null,
            );
        }

        // Optional explicit snapshot check (`args.snapshot` / `args.snapshot_id`).
        if let Err(resp) = self.validate_requested_snapshot(envelope, client) {
            return resp;
        }

        match envelope.operation.as_str() {
            "session.inspect" => self.op_session_inspect(envelope, client, ui),
            "draft.create" => self.op_draft_create(envelope, client),
            "draft.append" => self.op_draft_append(envelope, client),
            "draft.replace" => self.op_draft_replace(envelope, client),
            "draft.read_back" => self.op_draft_read_back(envelope, client),
            "draft.send_literal" => self.op_draft_send_literal(envelope, client, ui),
            "draft.discard" => self.op_draft_discard(envelope, client, ui),
            "view.focus" => self.op_view_focus(envelope, client, ui),
            "view.desktop" => self.op_view_desktop(envelope, client, ui),
            "command.run" => self.op_command_run(envelope, client, ui),
            "picker.dismiss" => {
                let expected = envelope.args.get("picker_id").and_then(Value::as_str)
                    .or_else(|| envelope.snapshot.as_ref()?.extra.get("open_picker_id")?.as_str());
                if let Some(id) = expected
                    && !ui.picker.as_ref().is_some_and(|p| format!("client:{}", p.instance) == id)
                {
                    return err_response(envelope.request_id, "stale_picker", "The picker changed", Value::Null);
                }
                if ui.dismiss_local_picker() {
                    UiActionResponse::ok(envelope.request_id, json!({"dismissed": true}))
                } else {
                    err_response(envelope.request_id, "no_client_picker", "No local picker is open", Value::Null)
                }
            }
            "picker.select" => self.op_picker_select(envelope, client, ui),
            "worker.stop_turn" => self.op_worker_stop_turn(envelope, client),
            "voice.switch" => self.op_voice_switch(envelope, client),
            "voice.hush" => {
                client.voice.push(VoiceOp::Hush);
                UiActionResponse::ok(
                    envelope.request_id,
                    json!({
                        "hushed_locally": true,
                        "workers_affected": false,
                    }),
                )
            }
            other => err_response(
                envelope.request_id,
                "unknown_operation",
                &format!(
                    "unknown operation `{other}`; supported: session.inspect, draft.create, draft.append, draft.replace, draft.read_back, draft.send_literal, view.focus, command.run, picker.select, picker.dismiss, worker.stop_turn, voice.switch"
                ),
                Value::Null,
            ),
        }
    }

    fn record_snapshot(&mut self, client: &Client, ui: &ClientUi) -> OnsetContext {
        let mut ctx = build_onset_context(client, ui);
        if self.last_onset_context.as_ref().is_some_and(|prev| {
            prev.host == ctx.host
                && prev.session == ctx.session
                && prev.agent == ctx.agent
                && prev.draft_id == ctx.draft_id
                && prev.draft_revision == ctx.draft_revision
                && prev.focused_pane == ctx.focused_pane
                && prev.picker_order == ctx.picker_order
                && prev.ephemeral == ctx.ephemeral
                && prev.extra.get("open_picker_id") == ctx.extra.get("open_picker_id")
                && prev.extra.get("open_picker_revision") == ctx.extra.get("open_picker_revision")
                && prev.extra.get("focused_session_incarnation")
                    == ctx.extra.get("focused_session_incarnation")
                && prev.extra.get("focused_agent_turn") == ctx.extra.get("focused_agent_turn")
        }) {
            return self.last_onset_context.clone().unwrap_or(ctx);
        }

        self.next_snapshot_id = self.next_snapshot_id.saturating_add(1);
        let snap_id = self.next_snapshot_id;
        ctx.captured_at_ms = snap_id;
        if let Some(obj) = ctx.extra.as_object_mut() {
            obj.insert("snapshot_id".to_owned(), json!(snap_id));
        }

        let picker_id = ctx
            .extra
            .get("open_picker_id")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let picker_revision = ctx
            .extra
            .get("open_picker_revision")
            .and_then(Value::as_u64);
        let session_incarnation = ctx
            .extra
            .get("focused_session_incarnation")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let agent_turn = ctx
            .extra
            .get("focused_agent_turn")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);

        self.snapshots.push_back(OnsetSnapshot {
            id: snap_id,
            context: ctx.clone(),
            picker_id,
            picker_revision,
            session_incarnation,
            agent_turn,
        });
        while self.snapshots.len() > MAX_ONSET_SNAPSHOTS {
            let _ = self.snapshots.pop_front();
        }
        self.last_onset_context = Some(ctx.clone());
        ctx
    }

    fn validate_requested_snapshot(
        &self,
        envelope: &UiCommandEnvelope,
        client: &Client,
    ) -> Result<(), UiActionResponse> {
        let requested_id = envelope
            .args
            .get("snapshot")
            .or_else(|| envelope.args.get("snapshot_id"))
            .and_then(parse_u64_id);
        let Some(id) = requested_id else {
            return Ok(());
        };
        let Some(snap) = self.snapshots.iter().find(|s| s.id == id) else {
            return Err(err_response(
                envelope.request_id,
                "stale_snapshot",
                &format!("snapshot `{id}` is expired or unavailable; inspect current state first"),
                json!({ "snapshot_id": id }),
            ));
        };
        // If the snapshot captured a session incarnation that has since restarted or detached, reject.
        if let (Some(sess), Some(snap_inc)) = (&snap.context.session, &snap.session_incarnation) {
            match client.slot(sess) {
                None => {
                    return Err(err_response(
                        envelope.request_id,
                        "stale_session",
                        &format!("session `{sess}` from snapshot `{id}` is no longer attached"),
                        json!({ "session": sess, "snapshot_id": id }),
                    ));
                }
                Some(slot) if slot.incarnation.as_deref() != Some(snap_inc.as_str()) => {
                    return Err(err_response(
                        envelope.request_id,
                        "stale_session",
                        &format!("session `{sess}` restarted since snapshot `{id}`"),
                        json!({
                            "session": sess,
                            "expected_incarnation": snap_inc,
                            "actual_incarnation": slot.incarnation,
                        }),
                    ));
                }
                _ => {}
            }
        }
        if let (Some(sess), Some(snap_pid), Some(snap_prev)) =
            (&snap.context.session, &snap.picker_id, snap.picker_revision)
            && envelope.operation == "picker.select"
        {
            let current_rev = client
                .slot(sess)
                .and_then(|s| s.state.as_ref())
                .and_then(|st| st.pickers.iter().find(|p| &p.id == snap_pid))
                .map(|p| p.revision);
            if current_rev != Some(snap_prev) {
                return Err(err_response(
                    envelope.request_id,
                    "stale_picker",
                    &format!("picker `{snap_pid}` changed or closed since snapshot `{id}`"),
                    json!({
                        "picker_id": snap_pid,
                        "expected_revision": snap_prev,
                        "actual_revision": current_rev,
                    }),
                ));
            }
        }
        if let (Some(sess), Some(agent_id), Some(snap_turn)) =
            (&snap.context.session, &snap.context.agent, &snap.agent_turn)
            && envelope.operation == "worker.stop_turn"
        {
            let current_turn = client
                .slot(sess)
                .and_then(|s| s.agent(agent_id))
                .and_then(|a| a.turn.as_deref());
            if current_turn != Some(snap_turn.as_str()) {
                return Err(err_response(
                    envelope.request_id,
                    "stale_turn",
                    &format!("agent `{agent_id}` turn changed since snapshot `{id}`"),
                    json!({
                        "expected_turn": snap_turn,
                        "actual_turn": current_turn,
                    }),
                ));
            }
        }
        Ok(())
    }

    fn ensure_native_runtime(
        &mut self,
        wake: Option<&Wake>,
        initial_profile: Option<ProviderProfile>,
    ) -> Result<(), String> {
        if self.runtime.is_some() {
            return Ok(());
        }
        let mut config = VoiceRuntimeConfig::from_env();
        config.initial_mic_mode = MicMode::Off;
        config.initial_profile = initial_profile;
        self.activate_native(config, wake)
    }

    fn handle_voice_op(&mut self, op: VoiceOp, client: &mut Client, wake: Option<&Wake>) -> bool {
        match op {
            VoiceOp::Toggle => {
                let enable = !self.status.mic_mode.requires_input_stream();
                if enable {
                    let default_profile = self
                        .desired_provider
                        .map(ProviderProfile::from_env_for)
                        .or_else(|| {
                            let creds = rig_native_voice::ProviderCredentials::from_env();
                            ProviderProfile::from_env_default(&creds)
                        });
                    if self.runtime.is_none() {
                        if let Err(err) = self.ensure_native_runtime(wake, default_profile.clone())
                        {
                            push_note(client, format!("voice start failed: {err}"));
                            self.last_error = Some(err);
                            return true;
                        }
                        if default_profile.is_none() {
                            push_note(
                                client,
                                "voice: mic active locally (set OPENAI_API_KEY, GEMINI_API_KEY, or XAI_API_KEY to connect a provider)"
                                    .to_owned(),
                            );
                        }
                    } else if self.status.active_provider.is_none()
                        && let Some(profile) = default_profile
                        && let Some(handle) = self.runtime.as_ref()
                    {
                        let _ = handle.try_switch_provider(profile, None);
                    }
                    if let Some(handle) = self.runtime.as_ref() {
                        match handle.try_set_mic_mode(MicMode::HandsFree) {
                            Ok(()) => {
                                self.status.mic_mode = MicMode::HandsFree;
                                push_note(client, "voice: listening (hands-free)".to_owned());
                            }
                            Err(err) => {
                                push_note(client, format!("voice mic enable failed: {err}"));
                            }
                        }
                    }
                } else if let Some(handle) = self.runtime.as_ref() {
                    match handle.try_set_mic_mode(MicMode::Off) {
                        Ok(()) => {
                            self.status.mic_mode = MicMode::Off;
                            push_note(client, "voice: mic off".to_owned());
                        }
                        Err(err) => {
                            push_note(client, format!("voice mic disable failed: {err}"));
                        }
                    }
                } else {
                    self.status.mic_mode = MicMode::Off;
                }
                true
            }
            VoiceOp::Provider(raw) => {
                let Some(kind) = VoiceProviderKind::parse(&raw) else {
                    push_note(
                        client,
                        format!(
                            "unknown voice provider `{raw}` (use gpt, realtime, gemini, or grok)"
                        ),
                    );
                    return true;
                };
                self.desired_provider = Some(kind);
                let profile = ProviderProfile::from_env_for(kind);
                if self.runtime.is_none() {
                    // Explicit provider selection connects cleanly while keeping mic OFF
                    // until the user explicitly toggles listening on!
                    if let Err(err) = self.ensure_native_runtime(wake, Some(profile)) {
                        push_note(client, format!("voice provider start failed: {err}"));
                        self.last_error = Some(err);
                    } else {
                        push_note(
                            client,
                            format!(
                                "voice: connecting {} (mic stays off until :voice)",
                                kind.as_str()
                            ),
                        );
                    }
                } else if let Some(handle) = self.runtime.as_ref() {
                    match handle.try_switch_provider(profile, None) {
                        Ok(()) => {
                            push_note(client, format!("voice: switching to {}", kind.as_str()));
                        }
                        Err(err) => {
                            push_note(client, format!("voice provider switch failed: {err}"));
                        }
                    }
                }
                true
            }
            VoiceOp::MarkSpeech | VoiceOp::RecentSpeech => {
                use rig_native_voice::{UtteranceSpanQuery, VoiceControlCommand};
                let Some(handle) = &self.runtime else {
                    push_note(client, "No voice session; listening remains off".into());
                    return true;
                };
                let command = if op == VoiceOp::MarkSpeech {
                    VoiceControlCommand::SetMark { name: None }
                } else {
                    self.history_sequence = self.history_sequence.wrapping_add(1);
                    self.pending_history = Some(self.history_sequence);
                    VoiceControlCommand::ResolveUtterances {
                        request_id: self.history_sequence,
                        query: UtteranceSpanQuery::Latest { count: 32, exclude_latest: 0 },
                    }
                };
                if handle.try_send(command).is_err() {
                    if op == VoiceOp::RecentSpeech {
                        self.pending_history = None;
                    }
                    push_note(client, "Voice history unavailable; try again".into());
                }
                true
            }
            VoiceOp::Hush => {
                if let Some(handle) = self.runtime.as_ref() {
                    let _ = handle.try_hush();
                    push_note(client, "voice: hushed (work continues)".to_owned());
                } else {
                    push_note(client, "voice: not active".to_owned());
                }
                true
            }
        }
    }

    fn sync_remote_privacy_and_context(&mut self, client: &Client, ui: &ClientUi) {
        if self.purged_detach_epoch != client.remote_detach_epoch {
            // Captions, recaps and diagnostics may contain derived text. Their
            // provenance is unknown even after the runtime has stopped.
            self.pending_history = None;
            self.last_heard = None;
            self.last_said = None;
            self.last_error = None;
            // Drop any local onset snapshots that observed remote/ephemeral material.
            self.snapshots.retain(|s| !s.context.ephemeral);
            if self
                .last_onset_context
                .as_ref()
                .is_some_and(|ctx| ctx.ephemeral)
            {
                self.last_onset_context = None;
            }
            if let Some(handle) = self.runtime.as_ref()
                && handle.try_purge_remote_material().is_err()
            {
                // Do not publish a local context ahead of a pending purge.
                // Keep the detach observable on the next update.
                return;
            }
        }
        self.purged_detach_epoch = client.remote_detach_epoch;

        if self.runtime.is_some() {
            let prev = self.last_onset_context.clone();
            let ctx = self.record_snapshot(client, ui);
            let changed = prev.as_ref() != Some(&ctx);
            if changed && let Some(handle) = self.runtime.as_ref() {
                let _ = handle.try_update_onset_context(ctx);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Structured `rig_ui_action` operation handlers
    // -------------------------------------------------------------------------

    fn op_session_inspect(
        &self,
        envelope: &UiCommandEnvelope,
        client: &Client,
        ui: &ClientUi,
    ) -> UiActionResponse {
        let filter_session = envelope
            .recipient
            .as_ref()
            .and_then(|r| r.session.as_deref())
            .or_else(|| envelope.args.get("session").and_then(Value::as_str));
        let filter_agent = envelope
            .recipient
            .as_ref()
            .and_then(|r| r.agent.as_deref())
            .or_else(|| envelope.args.get("agent").and_then(Value::as_str));

        let active_session_id = client.active().map(|s| s.info.id.as_str());
        let sessions: Vec<Value> = client
            .slots()
            .iter()
            .filter(|slot| {
                filter_session.is_none_or(|f| slot.info.id == f || slot.info.label.contains(f))
            })
            .map(|slot| {
                let ephemeral = slot.is_remote();
                let agents: Vec<Value> = slot
                    .state
                    .as_ref()
                    .map(|state| {
                        state
                            .agents
                            .iter()
                            .filter(|a| filter_agent.is_none_or(|f| a.id == f || a.name == f))
                            .map(|a| agent_json(a, ephemeral))
                            .collect()
                    })
                    .unwrap_or_default();
                let commands: Vec<Value> = slot
                    .state
                    .as_ref()
                    .map(|state| {
                        state
                            .commands
                            .iter()
                            .map(|c| json!({ "name": c.name, "line":format!("owner:{}",c.name), "args":c.args, "help": c.help }))
                            .collect()
                    })
                    .unwrap_or_default();
                let pickers: Vec<Value> = slot
                    .state
                    .as_ref()
                    .map(|state| state.pickers.iter().map(picker_json).collect())
                    .unwrap_or_default();
                json!({
                    "id": slot.info.id,
                    "label": slot.info.label,
                    "host": slot.info.host,
                    "ephemeral": ephemeral,
                    "project": slot.info.project.display().to_string(),
                    "active": active_session_id == Some(slot.info.id.as_str()),
                    "incarnation": slot.incarnation,
                    "seq": slot.seq,
                    "stale": slot.stale,
                    "agents": agents,
                    "commands": commands,
                    "operations": slot.state.as_ref().map(|state| state.operations.iter().take(24).map(|op| json!({
                        "line":format!("invoke {}",op.address()),"help":op.help,"params":op.params,"unavailable":op.unavailable
                    })).collect::<Vec<_>>()),
                    "pickers": pickers,
                })
            })
            .collect();

        let drafts: Vec<Value> = client
            .drafts
            .iter()
            .map(|d| {
                let ephemeral = client
                    .slot(&d.recipient.session)
                    .is_some_and(Slot::is_remote);
                json!({
                    "draft_id": d.id,
                    "name": d.name,
                    "recipient": {
                        "session": d.recipient.session,
                        "agent": d.recipient.agent,
                    },
                    "revision": d.revision,
                    "literal": d.literal,
                    "ephemeral": ephemeral,
                    "char_len": d.text.chars().count(),
                    "text": d.text,
                })
            })
            .collect();

        let recent_requests: Vec<Value> = client
            .requests
            .iter()
            .rev()
            .take(16)
            .map(|r| {
                json!({
                    "request_id": r.id,
                    "session": r.session,
                    "summary": r.summary,
                    "outcome": r.outcome.label(),
                    "detail": outcome_detail(&r.outcome),
                    "result": if let Outcome::Returned(data) = &r.outcome {Some(data)} else {None},
                    "final": r.outcome.is_final(),
                })
            })
            .collect();

        let catalog_ops: Vec<Value> = CATALOG
            .iter()
            .map(|e| json!({ "name": e.name, "line":format!("client:{}",e.name), "help": e.help }))
            .collect();

        let onset = build_onset_context(client, ui);
        let latest_snapshot_id = self.snapshots.back().map(|s| s.id);

        UiActionResponse::ok(
            envelope.request_id,
            json!({
                "snapshot_id": latest_snapshot_id,
                "focused": onset,
                "bound_draft": ui.bound.map(|(id, rev)| json!({"draft_id": id, "revision": rev})),
                "voice": {
                    "active": self.runtime.is_some(),
                    "mic_mode": self.status.mic_mode,
                    "provider": self.status.active_provider.map(VoiceProviderKind::as_str),
                    "model": self.status.active_model,
                    "provider_ready": self.status.provider_ready,
                    "assistant_speaking": self.status.assistant_speaking,
                    "retained_utterances": self.status.retained_utterances,
                },
                "sessions": sessions,
                "drafts": drafts,
                "recent_requests": recent_requests,
                "client_operations": catalog_ops,
            }),
        )
    }

    fn op_draft_create(
        &self,
        envelope: &UiCommandEnvelope,
        client: &mut Client,
    ) -> UiActionResponse {
        let recipient = match resolve_recipient(envelope, client, false) {
            Ok(r) => r,
            Err(resp) => return resp,
        };
        let text = compose_text_with_quote(envelope, "");
        let name = envelope
            .args
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        let id = client.drafts.create(recipient.clone(), name);
        let revision = if text.is_empty() {
            0
        } else {
            match client.drafts.set_text(id, 0, text.clone()) {
                Ok(rev) => rev,
                Err(err) => {
                    return err_response(
                        envelope.request_id,
                        "draft_error",
                        &err.to_string(),
                        Value::Null,
                    );
                }
            }
        };

        let focus = envelope
            .args
            .get("focus")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        if focus && let Some(panes) = &mut client.panes {
            panes.visit(Buffer::Draft(id));
        }

        UiActionResponse::ok(
            envelope.request_id,
            json!({
                "draft_id": id,
                "revision": revision,
                "recipient": {
                    "session": recipient.session,
                    "agent": recipient.agent,
                },
                "literal": true,
                "text": text,
                "quoted_span_ids": envelope.quoted_span_ids,
            }),
        )
    }

    fn op_draft_append(
        &self,
        envelope: &UiCommandEnvelope,
        client: &mut Client,
    ) -> UiActionResponse {
        let (draft_id, expected_rev) = match resolve_draft_target(envelope, client, true) {
            Ok(pair) => pair,
            Err(resp) => return resp,
        };
        let Some(existing) = client.drafts.get(draft_id).cloned() else {
            return err_response(
                envelope.request_id,
                "draft_missing",
                &format!("draft {draft_id} does not exist"),
                Value::Null,
            );
        };
        let addition = compose_text_with_quote(envelope, "");
        if addition.is_empty() {
            return err_response(
                envelope.request_id,
                "empty_append",
                "draft.append requires non-empty `text` or `quoted_span_ids`",
                Value::Null,
            );
        }
        let sep = envelope
            .args
            .get("separator")
            .and_then(Value::as_str)
            .unwrap_or(" ");
        let new_text = if existing.text.is_empty() {
            addition
        } else if existing.text.ends_with(char::is_whitespace)
            || addition.starts_with(char::is_whitespace)
        {
            format!("{}{}", existing.text, addition)
        } else {
            format!("{}{}{}", existing.text, sep, addition)
        };

        match client.drafts.set_text(draft_id, expected_rev, new_text) {
            Ok(revision) => {
                let text = client
                    .drafts
                    .get(draft_id)
                    .map(|d| d.text.clone())
                    .unwrap_or_default();
                UiActionResponse::ok(
                    envelope.request_id,
                    json!({
                        "draft_id": draft_id,
                        "revision": revision,
                        "recipient": {
                            "session": existing.recipient.session,
                            "agent": existing.recipient.agent,
                        },
                        "literal": existing.literal,
                        "text": text,
                        "quoted_span_ids": envelope.quoted_span_ids,
                    }),
                )
            }
            Err(err) => draft_error_response(envelope.request_id, &err),
        }
    }

    fn op_draft_replace(
        &self,
        envelope: &UiCommandEnvelope,
        client: &mut Client,
    ) -> UiActionResponse {
        let (draft_id, expected_rev) = match resolve_draft_target(envelope, client, true) {
            Ok(pair) => pair,
            Err(resp) => return resp,
        };
        let Some(existing) = client.drafts.get(draft_id).cloned() else {
            return err_response(
                envelope.request_id,
                "draft_missing",
                &format!("draft {draft_id} does not exist"),
                Value::Null,
            );
        };

        let replacement = compose_text_with_quote(envelope, "");

        let new_text = if let Some(find) = envelope
            .args
            .get("find")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            let matches = existing.text.matches(find).count();
            let replace_all = envelope
                .args
                .get("replace_all")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if matches == 0 {
                return err_response(
                    envelope.request_id,
                    "pattern_not_found",
                    &format!("text `{find}` was not found in draft {draft_id}"),
                    json!({ "draft_id": draft_id, "revision": existing.revision }),
                );
            }
            if matches > 1 && !replace_all {
                return err_response(
                    envelope.request_id,
                    "ambiguous_replacement",
                    &format!(
                        "text `{find}` occurs {matches} times in draft {draft_id}; clarify or set `replace_all: true`"
                    ),
                    json!({ "draft_id": draft_id, "matches": matches }),
                );
            }
            if replace_all {
                existing.text.replace(find, &replacement)
            } else {
                existing.text.replacen(find, &replacement, 1)
            }
        } else {
            replacement
        };

        match client.drafts.set_text(draft_id, expected_rev, new_text) {
            Ok(revision) => {
                let text = client
                    .drafts
                    .get(draft_id)
                    .map(|d| d.text.clone())
                    .unwrap_or_default();
                UiActionResponse::ok(
                    envelope.request_id,
                    json!({
                        "draft_id": draft_id,
                        "revision": revision,
                        "recipient": {
                            "session": existing.recipient.session,
                            "agent": existing.recipient.agent,
                        },
                        "literal": existing.literal,
                        "text": text,
                        "quoted_span_ids": envelope.quoted_span_ids,
                    }),
                )
            }
            Err(err) => draft_error_response(envelope.request_id, &err),
        }
    }

    fn op_draft_read_back(
        &self,
        envelope: &UiCommandEnvelope,
        client: &Client,
    ) -> UiActionResponse {
        let (draft_id, _) = match resolve_draft_target(envelope, client, false) {
            Ok(pair) => pair,
            Err(resp) => return resp,
        };
        let Some(draft) = client.drafts.get(draft_id) else {
            return err_response(
                envelope.request_id,
                "draft_missing",
                &format!("draft {draft_id} does not exist"),
                Value::Null,
            );
        };
        let stale_reason = client
            .slot(&draft.recipient.session)
            .and_then(|s| s.stale.clone());
        let recipient_label = recipient_label(client, &draft.recipient);
        UiActionResponse::ok(
            envelope.request_id,
            json!({
                "draft_id": draft.id,
                "name": draft.name,
                "revision": draft.revision,
                "recipient": {
                    "session": draft.recipient.session,
                    "agent": draft.recipient.agent,
                },
                "recipient_label": recipient_label,
                "literal": draft.literal,
                "text": draft.text,
                "stale_connection": stale_reason,
            }),
        )
    }

    fn op_draft_send_literal(
        &self,
        envelope: &UiCommandEnvelope,
        client: &mut Client,
        ui: &mut ClientUi,
    ) -> UiActionResponse {
        let (draft_id, expected_rev) = match resolve_draft_target(envelope, client, true) {
            Ok(pair) => pair,
            Err(resp) => return resp,
        };
        let Some(draft) = client.drafts.get(draft_id).cloned() else {
            return err_response(
                envelope.request_id,
                "draft_missing",
                &format!("draft {draft_id} does not exist"),
                Value::Null,
            );
        };

        // Explicit recipient check: never send a draft addressed to A when the
        // model/user named recipient B!
        if let Some(rec) = &envelope.recipient {
            if let Some(sess) = &rec.session
                && !session_matches_id(client, sess, &draft.recipient.session)
            {
                return err_response(
                    envelope.request_id,
                    "recipient_mismatch",
                    &format!(
                        "draft {draft_id} is addressed to session `{}`, not `{sess}`",
                        draft.recipient.session
                    ),
                    json!({
                        "draft_id": draft_id,
                        "draft_recipient": {
                            "session": draft.recipient.session,
                            "agent": draft.recipient.agent,
                        }
                    }),
                );
            }
            if let Some(agent) = &rec.agent
                && !agent_matches_id(
                    client,
                    &draft.recipient.session,
                    agent,
                    &draft.recipient.agent,
                )
            {
                return err_response(
                    envelope.request_id,
                    "recipient_mismatch",
                    &format!(
                        "draft {draft_id} is addressed to agent `{}`, not `{agent}`",
                        draft.recipient.agent
                    ),
                    json!({
                        "draft_id": draft_id,
                        "draft_recipient": {
                            "session": draft.recipient.session,
                            "agent": draft.recipient.agent,
                        }
                    }),
                );
            }
        }

        let label = recipient_label(client, &draft.recipient);
        match client.send_draft(draft_id, expected_rev) {
            Ok(request_id) => {
                ui.retire_draft(draft_id);
                let outcome = client
                    .outcome(&request_id)
                    .map_or("accepted", Outcome::label);
                UiActionResponse::ok(
                    envelope.request_id,
                    json!({
                        "request_id": request_id,
                        "draft_id": draft_id,
                        "revision": expected_rev,
                        "recipient": {
                            "session": draft.recipient.session,
                            "agent": draft.recipient.agent,
                        },
                        "recipient_label": label,
                        "literal": draft.literal,
                        "text": draft.text,
                        "outcome": outcome,
                    }),
                )
            }
            Err(SendError::Draft(err)) => draft_error_response(envelope.request_id, &err),
            Err(err) => send_error_response(envelope.request_id, &err),
        }
    }

    fn op_draft_discard(
        &self,
        envelope: &UiCommandEnvelope,
        client: &mut Client,
        ui: &mut ClientUi,
    ) -> UiActionResponse {
        let (draft_id, expected_rev) = match resolve_draft_target(envelope, client, true) {
            Ok(pair) => pair,
            Err(resp) => return resp,
        };
        if let Some(draft) = client.drafts.get(draft_id)
            && draft.revision != expected_rev
        {
            return draft_error_response(
                envelope.request_id,
                &DraftError::Stale {
                    expected: expected_rev,
                    actual: draft.revision,
                },
            );
        }
        if client.discard_draft(draft_id) {
            ui.retire_draft(draft_id);
            UiActionResponse::ok(
                envelope.request_id,
                json!({ "draft_id": draft_id, "discarded": true }),
            )
        } else {
            err_response(
                envelope.request_id,
                "draft_missing",
                &format!("draft {draft_id} does not exist"),
                Value::Null,
            )
        }
    }

    fn op_view_focus(
        &self,
        envelope: &UiCommandEnvelope,
        client: &mut Client,
        ui: &mut ClientUi,
    ) -> UiActionResponse {
        // 1. Directional / pane layout / scroll / jump navigation.
        if let Some(dir_str) = envelope.args.get("direction").and_then(Value::as_str) {
            let Some(dir) = parse_dir(dir_str) else {
                return err_response(
                    envelope.request_id,
                    "invalid_arguments",
                    &format!("unknown direction `{dir_str}` (use left, down, up, right)"),
                    Value::Null,
                );
            };
            run_action_without_editor(Action::Focus(dir), "", client, ui);
            return UiActionResponse::ok(
                envelope.request_id,
                json!({ "focused": build_onset_context(client, ui) }),
            );
        }
        if let Some(split_str) = envelope.args.get("split").and_then(Value::as_str) {
            let axis = match split_str.trim().to_ascii_lowercase().as_str() {
                "right" | "columns" | "vertical" | "v" => Axis::Columns,
                "below" | "rows" | "horizontal" | "s" => Axis::Rows,
                other => {
                    return err_response(
                        envelope.request_id,
                        "invalid_arguments",
                        &format!("unknown split `{other}` (use right/columns or below/rows)"),
                        Value::Null,
                    );
                }
            };
            run_action_without_editor(Action::Split(axis), "", client, ui);
            return UiActionResponse::ok(
                envelope.request_id,
                json!({ "focused": build_onset_context(client, ui) }),
            );
        }
        if envelope
            .args
            .get("close")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            run_action_without_editor(Action::ClosePane, "", client, ui);
            return UiActionResponse::ok(
                envelope.request_id,
                json!({ "focused": build_onset_context(client, ui) }),
            );
        }
        if let Some(jump) = envelope.args.get("jump").and_then(Value::as_str) {
            let action = match jump.trim().to_ascii_lowercase().as_str() {
                "back" | "prev" => Action::JumpBack,
                "forward" | "next" => Action::JumpForward,
                other => {
                    return err_response(
                        envelope.request_id,
                        "invalid_arguments",
                        &format!("unknown jump `{other}` (use back or forward)"),
                        Value::Null,
                    );
                }
            };
            run_action_without_editor(action, "", client, ui);
            return UiActionResponse::ok(
                envelope.request_id,
                json!({ "focused": build_onset_context(client, ui) }),
            );
        }
        if let Some(scroll) = envelope.args.get("scroll").and_then(Value::as_str) {
            let action = match scroll.trim().to_ascii_lowercase().as_str() {
                "up" => Action::ScrollUp,
                "down" => Action::ScrollDown,
                "top" | "start" => Action::Top,
                "bottom" | "end" => Action::Bottom,
                other => {
                    return err_response(
                        envelope.request_id,
                        "invalid_arguments",
                        &format!("unknown scroll `{other}` (use up, down, top, bottom)"),
                        Value::Null,
                    );
                }
            };
            run_action_without_editor(action, "", client, ui);
            return UiActionResponse::ok(
                envelope.request_id,
                json!({ "focused": build_onset_context(client, ui) }),
            );
        }

        // 2. Explicit view kinds: `sessions`, `desktop`, `draft`.
        let kind = envelope
            .args
            .get("kind")
            .and_then(Value::as_str)
            .map(str::to_ascii_lowercase);
        if kind.as_deref() == Some("sessions") {
            if let Some(panes) = &mut client.panes {
                panes.visit(Buffer::Sessions);
            }
            return UiActionResponse::ok(
                envelope.request_id,
                json!({ "focused": build_onset_context(client, ui) }),
            );
        }
        if kind.as_deref() == Some("desktop")
            || envelope
                .args
                .get("desktop")
                .and_then(Value::as_bool)
                .unwrap_or(false)
        {
            return self.op_view_desktop(envelope, client, ui);
        }

        if let Some(draft_id) = requested_draft_id(envelope) {
            if client.drafts.get(draft_id).is_none() {
                return err_response(
                    envelope.request_id,
                    "draft_missing",
                    &format!("draft {draft_id} does not exist"),
                    Value::Null,
                );
            }
            if let Some(panes) = &mut client.panes {
                panes.visit(Buffer::Draft(draft_id));
            }
            return UiActionResponse::ok(
                envelope.request_id,
                json!({ "focused": build_onset_context(client, ui) }),
            );
        }

        // 3. Session / agent focus with ambiguity checking.
        let req_session = envelope
            .recipient
            .as_ref()
            .and_then(|r| r.session.as_deref())
            .or_else(|| envelope.args.get("session").and_then(Value::as_str));
        let req_agent = envelope
            .recipient
            .as_ref()
            .and_then(|r| r.agent.as_deref())
            .or_else(|| envelope.args.get("agent").and_then(Value::as_str));

        if let Some(sess_query) = req_session {
            let session_id = match resolve_session_id(envelope.request_id, client, sess_query) {
                Ok(id) => id,
                Err(resp) => return resp,
            };
            let _ = client.switch_session(&session_id);
        }
        if let Some(agent_query) = req_agent {
            let Some(active_id) = client.active().map(|s| s.info.id.clone()) else {
                return err_response(
                    envelope.request_id,
                    "no_session",
                    "no session is attached",
                    Value::Null,
                );
            };
            let agent_id =
                match resolve_agent_id(envelope.request_id, client, &active_id, agent_query) {
                    Ok(id) => id,
                    Err(resp) => return resp,
                };
            let _ = client.show_agent(&agent_id);
        }

        if req_session.is_none() && req_agent.is_none() {
            return err_response(
                envelope.request_id,
                "invalid_arguments",
                "view.focus requires session, agent, draft_id, kind, direction, split, close, jump, or scroll",
                Value::Null,
            );
        }

        UiActionResponse::ok(
            envelope.request_id,
            json!({ "focused": build_onset_context(client, ui) }),
        )
    }

    fn op_view_desktop(
        &self,
        envelope: &UiCommandEnvelope,
        client: &mut Client,
        ui: &ClientUi,
    ) -> UiActionResponse {
        let recipient = match resolve_recipient(envelope, client, false) {
            Ok(r) => r,
            Err(resp) => return resp,
        };
        let _ = client.switch_session(&recipient.session);
        client.show_desktop(&recipient);
        UiActionResponse::ok(
            envelope.request_id,
            json!({
                "view": "desktop",
                "recipient": {
                    "session": recipient.session,
                    "agent": recipient.agent,
                },
                "focused": build_onset_context(client, ui),
            }),
        )
    }

    fn op_command_run(
        &self,
        envelope: &UiCommandEnvelope,
        client: &mut Client,
        ui: &mut ClientUi,
    ) -> UiActionResponse {
        let Some(raw_line) = envelope
            .args
            .get("line")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return err_response(
                envelope.request_id,
                "invalid_arguments",
                "`command.run` requires a non-empty string `args.line`",
                Value::Null,
            );
        };

        let normalized = raw_line.trim_start_matches([':', '/']).trim();
        let (cmd_name, _) = normalized.split_once(' ').unwrap_or((normalized, ""));

        // Guard bare `:stop` from voice `command.run` unless an explicit worker recipient is named!
        if matches!(cmd_name, "stop" | "client:stop" | "owner:stop")
            && !has_explicit_recipient(envelope)
        {
            return err_response(
                envelope.request_id,
                "explicit_recipient_required",
                "stopping a worker turn requires an explicit target via `worker.stop_turn` (use `voice_local_hush` for speech playback hush)",
                Value::Null,
            );
        }

        // If an explicit recipient was provided, validate and target it without leaking focus changes.
        let explicit_target = if has_explicit_recipient(envelope) {
            match resolve_recipient(envelope, client, true) {
                Ok(r) => Some(r),
                Err(resp) => return resp,
            }
        } else {
            None
        };

        let saved_focus = explicit_target.as_ref().map(|target| {
            let prev = capture_focus(client);
            let _ = client.switch_session(&target.session);
            let _ = client.show_agent(&target.agent);
            prev
        });

        let result = client.command_line(raw_line);
        match result {
            Ok(CommandLine::Client(action, cmd_args)) => {
                run_action_without_editor(action, &cmd_args, client, ui);
                if let Some(prev) = saved_focus
                    && !is_navigation_action(action)
                {
                    restore_focus(client, prev);
                }
                let new_notes: Vec<String> =
                    client.notes.clone();
                UiActionResponse::ok(
                    envelope.request_id,
                    json!({
                        "kind": "client_action",
                        "command": cmd_name,
                        "args": cmd_args,
                        "notes": new_notes,
                        "focused": build_onset_context(client, ui),
                    }),
                )
            }
            Ok(CommandLine::Owner(request_id)) => {
                if let Some(prev) = saved_focus {
                    restore_focus(client, prev);
                }
                let outcome = client
                    .outcome(&request_id)
                    .map_or("accepted", Outcome::label);
                UiActionResponse::ok(
                    envelope.request_id,
                    json!({
                        "kind": "owner_command",
                        "request_id": request_id,
                        "line": normalized,
                        "outcome": outcome,
                    }),
                )
            }
            Err(err) => {
                if let Some(prev) = saved_focus {
                    restore_focus(client, prev);
                }
                send_error_response(envelope.request_id, &err)
            }
        }
    }

    fn op_picker_select(
        &self,
        envelope: &UiCommandEnvelope,
        client: &mut Client,
        ui: &mut ClientUi,
    ) -> UiActionResponse {
        if ui.picker.as_ref().is_some_and(|p| matches!(p.source, crate::client::picker::PickSource::Client)) {
            return err_response(envelope.request_id, "client_picker", "Use picker.dismiss to close the window picker before selecting an owner question", Value::Null);
        }
        // Resolve session (explicit or active).
        let session_id = if let Some(sess_q) = envelope
            .recipient
            .as_ref()
            .and_then(|r| r.session.as_deref())
            .or_else(|| envelope.args.get("session").and_then(Value::as_str))
        {
            match resolve_session_id(envelope.request_id, client, sess_q) {
                Ok(id) => id,
                Err(resp) => return resp,
            }
        } else if let Some(slot) = client.active() {
            slot.info.id.clone()
        } else {
            return err_response(
                envelope.request_id,
                "no_session",
                "no active session with a picker",
                Value::Null,
            );
        };

        let Some(slot) = client.slot(&session_id) else {
            return err_response(
                envelope.request_id,
                "no_session",
                &format!("session `{session_id}` is not attached"),
                Value::Null,
            );
        };
        if let Some(stale) = &slot.stale {
            return err_response(
                envelope.request_id,
                "stale_session",
                &format!("session `{session_id}` is stale ({stale}); picker selection refused"),
                Value::Null,
            );
        }
        let Some(state) = slot.state.as_ref() else {
            return err_response(
                envelope.request_id,
                "no_picker",
                "session state is not ready yet",
                Value::Null,
            );
        };
        if state.pickers.is_empty() {
            return err_response(
                envelope.request_id,
                "no_picker",
                "there is no open picker in this session",
                Value::Null,
            );
        }

        let requested_picker_id = envelope
            .args
            .get("picker_id")
            .and_then(Value::as_str)
            .or_else(|| {
                envelope
                    .snapshot
                    .as_ref()
                    .and_then(|s| s.extra.get("open_picker_id"))
                    .and_then(Value::as_str)
            });

        let picker: &Picker = if let Some(pid) = requested_picker_id {
            match state.pickers.iter().find(|p| p.id == pid) {
                Some(p) => p,
                None => {
                    return err_response(
                        envelope.request_id,
                        "stale_picker",
                        &format!("picker `{pid}` is no longer open"),
                        Value::Null,
                    );
                }
            }
        } else if state.pickers.len() == 1 {
            match state.pickers.first() {
                Some(p) => p,
                None => {
                    return err_response(
                        envelope.request_id,
                        "no_picker",
                        "no open picker",
                        Value::Null,
                    );
                }
            }
        } else {
            let candidates: Vec<Value> = state
                .pickers
                .iter()
                .map(|p| json!({ "id": p.id, "title": p.title, "revision": p.revision }))
                .collect();
            return err_response(
                envelope.request_id,
                "ambiguous_picker",
                "multiple pickers are open; specify `picker_id`",
                json!({ "pickers": candidates }),
            );
        };

        if picker.truncated {
            return err_response(
                envelope.request_id,
                "picker_truncated",
                "picker is truncated and cannot be selected by voice",
                json!({ "picker_id": picker.id }),
            );
        }

        // Enforce picker revision staleness check (against explicit args or onset snapshot).
        let expected_rev = envelope
            .args
            .get("revision")
            .and_then(Value::as_u64)
            .or_else(|| {
                envelope
                    .snapshot
                    .as_ref()
                    .filter(|s| {
                        s.extra.get("open_picker_id").and_then(Value::as_str)
                            == Some(picker.id.as_str())
                    })
                    .and_then(|s| s.extra.get("open_picker_revision"))
                    .and_then(Value::as_u64)
            });
        if let Some(exp) = expected_rev
            && exp != picker.revision
        {
            return err_response(
                envelope.request_id,
                "stale_picker",
                &format!(
                    "picker `{}` changed since speech onset (expected revision {exp}, actual {})",
                    picker.id, picker.revision
                ),
                json!({
                    "picker_id": picker.id,
                    "expected_revision": exp,
                    "actual_revision": picker.revision,
                }),
            );
        }

        // Resolve free-text vs item indices with privacy & onset-order checks.
        let free_text = if envelope.combined_verbatim_text.is_some() {
            envelope.combined_verbatim_text.clone()
        } else {
            envelope
                .args
                .get("text")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
        };

        if free_text.is_some() {
            if picker.secret {
                return err_response(
                    envelope.request_id,
                    "secret_picker_voice_forbidden",
                    "cannot submit spoken free text into a secret picker; type it directly on the keyboard",
                    json!({ "picker_id": picker.id }),
                );
            }
            if !picker.free_text {
                return err_response(
                    envelope.request_id,
                    "free_text_not_allowed",
                    "this picker does not accept free text; select by index/ordinal or label",
                    json!({ "picker_id": picker.id }),
                );
            }
        }

        let mut indices: Vec<usize> = Vec::new();
        let mut used_positional = false;

        if let Some(arr) = envelope.args.get("indices").and_then(Value::as_array) {
            used_positional = true;
            for v in arr {
                let Some(idx) = v.as_u64().and_then(|n| usize::try_from(n).ok()) else {
                    return err_response(
                        envelope.request_id,
                        "invalid_arguments",
                        "`indices` must be non-negative integers",
                        Value::Null,
                    );
                };
                indices.push(idx);
            }
        } else if let Some(idx) = envelope
            .args
            .get("index")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
        {
            used_positional = true;
            indices.push(idx);
        } else if let Some(ord) = envelope
            .args
            .get("ordinal")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
        {
            if ord == 0 {
                return err_response(
                    envelope.request_id,
                    "invalid_arguments",
                    "`ordinal` is 1-based (must be >= 1)",
                    Value::Null,
                );
            }
            used_positional = true;
            indices.push(ord - 1);
        }

        if let Some(label) = envelope.args.get("label").and_then(Value::as_str) {
            match match_picker_label(picker, label) {
                Ok(idx) => indices.push(idx),
                Err(resp) => return resp(envelope.request_id),
            }
        }
        if let Some(labels) = envelope.args.get("labels").and_then(Value::as_array) {
            for val in labels {
                let Some(label) = val.as_str() else {
                    return err_response(
                        envelope.request_id,
                        "invalid_arguments",
                        "`labels` entries must be strings",
                        Value::Null,
                    );
                };
                match match_picker_label(picker, label) {
                    Ok(idx) => indices.push(idx),
                    Err(resp) => return resp(envelope.request_id),
                }
            }
        }

        if indices.is_empty() && free_text.is_none() {
            return err_response(
                envelope.request_id,
                "invalid_arguments",
                "picker.select requires `index`/`indices`, `ordinal`, `label`/`labels`, or `text`",
                Value::Null,
            );
        }
        if !picker.multiple && indices.len() > 1 {
            return err_response(
                envelope.request_id,
                "multiple_not_allowed",
                "this picker only permits selecting one item",
                json!({ "picker_id": picker.id }),
            );
        }

        // Validate bounds and verify onset picker order did not shift underneath positional picks!
        let onset_order = envelope.snapshot.as_ref().map(|s| &s.picker_order);
        let mut selected_labels = Vec::with_capacity(indices.len());
        for &idx in &indices {
            let Some(item) = picker.items.get(idx) else {
                return err_response(
                    envelope.request_id,
                    "index_out_of_bounds",
                    &format!(
                        "picker item index {idx} out of bounds (picker has {} items)",
                        picker.items.len()
                    ),
                    json!({ "picker_id": picker.id, "item_count": picker.items.len() }),
                );
            };
            if used_positional
                && !picker.secret
                && let Some(order) = onset_order
                && !order.is_empty()
                && order.get(idx).map(String::as_str) != Some(item.label.as_str())
            {
                return err_response(
                    envelope.request_id,
                    "stale_picker_order",
                    "visible picker item order changed since speech onset; re-inspect before selecting",
                    json!({
                        "picker_id": picker.id,
                        "index": idx,
                        "onset_label": order.get(idx),
                        "current_label": item.label,
                    }),
                );
            }
            selected_labels.push(if picker.secret {
                "<redacted>".to_owned()
            } else {
                item.label.clone()
            });
        }

        let picker_id = picker.id.clone();
        let picker_rev = picker.revision;

        let pick_res = client.pick_in(
            &session_id,
            &picker_id,
            picker_rev,
            indices.clone(),
            free_text,
        );

        match pick_res {
            Ok(request_id) => {
                ui.answered.insert(picker_id.clone(), picker_rev);
                let outcome = client
                    .outcome(&request_id)
                    .map_or("accepted", Outcome::label);
                UiActionResponse::ok(
                    envelope.request_id,
                    json!({
                        "request_id": request_id,
                        "picker_id": picker_id,
                        "revision": picker_rev,
                        "selected_indices": indices,
                        "selected_labels": selected_labels,
                        "outcome": outcome,
                    }),
                )
            }
            Err(err) => send_error_response(envelope.request_id, &err),
        }
    }

    fn op_worker_stop_turn(
        &self,
        envelope: &UiCommandEnvelope,
        client: &mut Client,
    ) -> UiActionResponse {
        // Explicit target REQUIRED: bare "stop" only quiets local speech playback!
        if !has_explicit_recipient(envelope) {
            return err_response(
                envelope.request_id,
                "explicit_recipient_required",
                "`worker.stop_turn` requires an explicit recipient (session/agent); bare stop only hushes speech via `voice_local_hush`",
                Value::Null,
            );
        }

        let recipient = match resolve_recipient(envelope, client, true) {
            Ok(r) => r,
            Err(resp) => return resp,
        };

        let Some(slot) = client.slot(&recipient.session) else {
            return err_response(
                envelope.request_id,
                "no_session",
                &format!("session `{}` is not attached", recipient.session),
                Value::Null,
            );
        };
        if let Some(stale) = &slot.stale {
            return err_response(
                envelope.request_id,
                "stale_session",
                &format!(
                    "session `{}` is stale ({stale}); stop refused",
                    recipient.session
                ),
                Value::Null,
            );
        }
        let Some(agent) = slot.agent(&recipient.agent) else {
            return err_response(
                envelope.request_id,
                "no_agent",
                &format!(
                    "agent `{}` not found in session `{}`",
                    recipient.agent, recipient.session
                ),
                Value::Null,
            );
        };

        let expected_turn = envelope.args.get("turn").and_then(Value::as_str);
        if let Some(exp_turn) = expected_turn
            && agent.turn.as_deref() != Some(exp_turn)
        {
            return err_response(
                envelope.request_id,
                "stale_turn",
                &format!(
                    "agent `{}` turn changed (expected `{exp_turn}`, actual `{:?}`)",
                    agent.name, agent.turn
                ),
                json!({
                    "expected_turn": exp_turn,
                    "actual_turn": agent.turn,
                }),
            );
        }
        let target_turn = agent.turn.clone();
        let target_label = recipient_label(client, &recipient);

        let saved_focus = capture_focus(client);
        let _ = client.switch_session(&recipient.session);
        let _ = client.show_agent(&recipient.agent);
        let stop_res = client.stop_focused();
        restore_focus(client, saved_focus);

        match stop_res {
            Ok(request_id) => {
                let outcome = client
                    .outcome(&request_id)
                    .map_or("accepted", Outcome::label);
                UiActionResponse::ok(
                    envelope.request_id,
                    json!({
                        "request_id": request_id,
                        "recipient": {
                            "session": recipient.session,
                            "agent": recipient.agent,
                        },
                        "recipient_label": target_label,
                        "turn": target_turn,
                        "outcome": outcome,
                    }),
                )
            }
            Err(err) => send_error_response(envelope.request_id, &err),
        }
    }

    fn op_voice_switch(
        &self,
        envelope: &UiCommandEnvelope,
        client: &mut Client,
    ) -> UiActionResponse {
        let Some(raw) = envelope
            .args
            .get("provider")
            .or_else(|| envelope.args.get("name"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return err_response(
                envelope.request_id,
                "invalid_arguments",
                "`voice.switch` requires `args.provider` (gpt_live, openai_realtime, gemini_live, or grok_voice)",
                Value::Null,
            );
        };
        let Some(kind) = VoiceProviderKind::parse(raw) else {
            return err_response(
                envelope.request_id,
                "unknown_provider",
                &format!(
                    "unknown voice provider `{raw}`; valid providers: gpt_live, openai_realtime, gemini_live, grok_voice"
                ),
                Value::Null,
            );
        };
        client
            .voice
            .push(VoiceOp::Provider(kind.as_str().to_owned()));
        UiActionResponse::ok(
            envelope.request_id,
            json!({
                "switching_to": kind.as_str(),
                "model": kind.default_model(),
                "preserves_utterances": true,
            }),
        )
    }
}

/// Non-blocking Bevy [`Update`] system driving [`VoiceBridge`] against
/// [`NativeClient`] and [`ClientUi`].
fn drive_voice(
    mut bridge: ResMut<VoiceBridge>,
    mut client: ResMut<NativeClient>,
    mut ui: ResMut<ClientUi>,
    wake: Option<Res<Wake>>,
    mut redraw: MessageWriter<RequestRedraw>,
) {
    let mut changed = false;

    // 1. Drain user/command `VoiceOp`s (`SPC v v`, `:voice-provider`, `SPC v h`).
    if !client.voice.is_empty() {
        let ops = std::mem::take(&mut client.bypass_change_detection().voice);
        for op in ops {
            changed |= bridge.handle_voice_op(op, &mut client, wake.as_deref());
        }
    }

    // 2. Enforce remote detach privacy purge and sync latest visible `OnsetContext`.
    if bridge.purged_detach_epoch != client.remote_detach_epoch
        && ui.picker.as_ref().is_some_and(|picker| picker.items.iter().any(|item| {
            matches!(item.key, crate::client::picker::PickKey::Utterance(_))
        }))
    {
        ui.picker = None;
        changed = true;
    }
    bridge.sync_remote_privacy_and_context(&client, &ui);

    // 3. Drain non-blocking `VoiceOutputEvent`s from the active runtime.
    let events = match bridge.runtime.as_mut() {
        Some(handle) => handle.drain_events(),
        None => Vec::new(),
    };

    for ev in events {
        changed = true;
        match ev {
            VoiceOutputEvent::Ready {
                provider, model, ..
            } => {
                bridge.status.provider_ready = true;
                bridge.status.active_provider = Some(provider);
                bridge.status.active_model = Some(model.clone());
                bridge.last_error = None;
                push_note(
                    &mut client,
                    format!("voice: ready ({} / {model})", provider.as_str()),
                );
            }
            VoiceOutputEvent::StatusChanged(status) => {
                bridge.status = status;
            }
            VoiceOutputEvent::Heard { text, done } => {
                if done || !text.is_empty() {
                    bridge.last_heard = Some(text);
                }
            }
            VoiceOutputEvent::UtteranceSealed(sealed) => {
                bridge.last_heard = Some(sealed.text);
            }
            VoiceOutputEvent::Said { text, done, .. } => {
                if done || !text.is_empty() {
                    bridge.last_said = Some(text);
                }
            }
            VoiceOutputEvent::LocalHushed { .. } => {
                bridge.status.assistant_speaking = false;
            }
            VoiceOutputEvent::ProviderSwitched {
                to,
                preserved_utterances,
                ..
            } => {
                bridge.status.active_provider = Some(to);
                bridge.status.provider_ready = false;
                push_note(
                    &mut client,
                    format!(
                        "voice: switched to {} ({preserved_utterances} utterances kept)",
                        to.as_str()
                    ),
                );
            }
            VoiceOutputEvent::ProviderDisconnected { provider, reason } => {
                bridge.status.provider_ready = false;
                push_note(
                    &mut client,
                    format!("voice: {} disconnected ({reason})", provider.as_str()),
                );
            }
            VoiceOutputEvent::ActionRequest(envelope) => {
                let response = bridge.execute_ui_action(&envelope, &mut client, &mut ui);
                if let Some(handle) = bridge.runtime.as_ref() {
                    let _ = handle.try_respond_action(response);
                }
            }
            VoiceOutputEvent::Error { message } => {
                bridge.last_error = Some(message.clone());
                push_note(&mut client, format!("voice error: {message}"));
            }
            VoiceOutputEvent::ShutdownComplete => {
                bridge.runtime = None;
                bridge.status = VoiceRuntimeStatus::default();
            }
            VoiceOutputEvent::MarkSet(mark) => {
                push_note(&mut client, format!("Speech mark #{}", mark.id.0));
            }
            VoiceOutputEvent::UtterancesResolved { request_id, result } => {
                use crate::client::picker::{PickItem, PickKey, Picker as ClientPicker};
                if bridge.pending_history != Some(request_id) {
                    continue;
                }
                bridge.pending_history = None;
                if ui.picker.is_some() || ui.prompt.is_some() {
                    continue;
                }
                match result {
                    Ok(span) => {
                        let items = span.quotes.into_iter().rev().map(|quote| PickItem {
                            key: PickKey::Utterance(quote.id.0),
                            label: format!("#{} {}", quote.id.0, quote.text),
                            detail: Some(quote.provider.as_str().to_owned()),
                            checked: false,
                            parent: None,
                        }).collect();
                        ui.picker = Some(ClientPicker::client("Recent speech", items));
                    }
                    Err(why) => push_note(&mut client, format!("Voice history: {why}")),
                }
            }
            VoiceOutputEvent::MicActivity { .. }
            | VoiceOutputEvent::ReplyStarted { .. }
            | VoiceOutputEvent::ReplyEnded { .. }
            | VoiceOutputEvent::CutSettled { .. }
            | VoiceOutputEvent::RegisterSaved(_) => {}
        }
    }

    // 4. Execute any `VoiceOp` enqueued by an ActionRequest (e.g. `voice.switch` / `voice.hush`)
    //    on the same frame without waiting for the next tick!
    if !client.voice.is_empty() {
        let ops = std::mem::take(&mut client.bypass_change_detection().voice);
        for op in ops {
            changed |= bridge.handle_voice_op(op, &mut client, wake.as_deref());
        }
    }

    if changed {
        client.set_changed();
        redraw.write(RequestRedraw);
    }
}

// -----------------------------------------------------------------------------
// Helper functions (pure, panic-free)
// -----------------------------------------------------------------------------

fn push_note(client: &mut Client, note: String) {
    client.notes.push(note);
    if client.notes.len() > 16 {
        let excess = client.notes.len().saturating_sub(16);
        client.notes.drain(..excess);
    }
}

fn build_onset_context(client: &Client, ui: &ClientUi) -> OnsetContext {
    let focused_recipient = client.focused_agent();
    let focused_slot = focused_recipient
        .as_ref()
        .and_then(|r| client.slot(&r.session))
        .or_else(|| client.active());

    let (focused_pane, draft_id, draft_revision) = match client
        .panes
        .as_ref()
        .and_then(|p| p.focused())
        .map(|p| &p.buffer)
    {
        Some(Buffer::Transcript { session, agent }) => {
            let draft = client.drafts.for_recipient(&Recipient {
                session: session.clone(),
                agent: agent.clone(),
            });
            (
                Some(format!("transcript:{session}:{agent}")),
                draft.map(|d| d.id.to_string()),
                draft.map(|d| d.revision),
            )
        }
        Some(Buffer::Desktop { session, agent }) => {
            (Some(format!("desktop:{session}:{agent}")), None, None)
        }
        Some(Buffer::Draft(id)) => (
            Some(format!("draft:{id}")),
            Some(id.to_string()),
            client.drafts.get(*id).map(|d| d.revision),
        ),
        Some(Buffer::Sessions) => (Some("sessions".to_owned()), None, None),
        None => (None, None, None),
    };

    let local = ui.picker.as_ref().filter(|p| matches!(p.source, crate::client::picker::PickSource::Client));
    let open_picker = focused_slot
        .and_then(|s| s.state.as_ref())
        .and_then(|st| st.pickers.first())
        .filter(|_| local.is_none());
    let picker_order = open_picker
        .map(|p| {
            p.items
                .iter()
                .map(|item| {
                    if p.secret {
                        "<redacted>".to_owned()
                    } else {
                        item.label.clone()
                    }
                })
                .collect()
        })
        .unwrap_or_default();

    let focused_agent_turn = focused_recipient
        .as_ref()
        .and_then(|r| client.slot(&r.session).and_then(|s| s.agent(&r.agent)))
        .and_then(|a| a.turn.clone());

    let ephemeral =
        focused_slot.is_some_and(Slot::is_remote) || open_picker.is_some_and(|p| p.secret);

    OnsetContext {
        host: focused_slot.map(|s| s.info.host.clone()),
        session: focused_recipient
            .as_ref()
            .map(|r| r.session.clone())
            .or_else(|| focused_slot.map(|s| s.info.id.clone())),
        agent: focused_recipient.map(|r| r.agent),
        draft_id,
        draft_revision,
        focused_pane,
        picker_order,
        selection: None,
        ephemeral,
        captured_at_ms: 0,
        extra: json!({
            "open_picker_id": local.map(|p| format!("client:{}", p.instance))
                .or_else(|| open_picker.map(|p| p.id.clone())),
            "open_picker_title": local.map(|p| p.title.as_str()),
            "open_picker_source": local.map(|_| "client").or_else(|| open_picker.map(|_| "owner")),
            "open_picker_revision": open_picker.map(|p| p.revision),
            "focused_session_incarnation": focused_slot.and_then(|s| s.incarnation.as_deref()),
            "focused_agent_turn": focused_agent_turn,
        }),
    }
}

fn err_response(
    request_id: u64,
    error_kind: &str,
    message: &str,
    detail: Value,
) -> UiActionResponse {
    UiActionResponse {
        request_id,
        ok: false,
        payload: json!({
            "error_kind": error_kind,
            "detail": detail,
        }),
        error: Some(message.to_owned()),
    }
}

fn draft_error_response(request_id: u64, err: &DraftError) -> UiActionResponse {
    match err {
        DraftError::Missing(id) => err_response(
            request_id,
            "draft_missing",
            &err.to_string(),
            json!({ "draft_id": id }),
        ),
        DraftError::Stale { expected, actual } => err_response(
            request_id,
            "stale_draft",
            &err.to_string(),
            json!({ "expected_revision": expected, "actual_revision": actual }),
        ),
    }
}

fn send_error_response(request_id: u64, err: &SendError) -> UiActionResponse {
    let kind = match err {
        SendError::Draft(DraftError::Missing(_)) => "draft_missing",
        SendError::Draft(DraftError::Stale { .. }) => "stale_draft",
        SendError::NoSession(_) => "no_session",
        SendError::Stale(_) => "stale_session",
        SendError::NoAgent(_) => "no_agent",
        SendError::Empty => "empty",
        SendError::Operation(_) => "operation_unavailable",
        SendError::AmbiguousCommand(_) => "ambiguous_command",
        SendError::UnknownCommand(_) => "unknown_command",
    };
    err_response(request_id, kind, &err.to_string(), Value::Null)
}

fn has_explicit_recipient(envelope: &UiCommandEnvelope) -> bool {
    envelope
        .recipient
        .as_ref()
        .is_some_and(|r| r.session.is_some() || r.agent.is_some() || r.host.is_some())
        || envelope
            .args
            .get("session")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty())
        || envelope
            .args
            .get("agent")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty())
}

fn resolve_session_id(
    request_id: u64,
    client: &Client,
    query: &str,
) -> Result<String, UiActionResponse> {
    let q = query.trim();
    if let Some(exact) = client
        .slots()
        .iter()
        .find(|s| s.info.id == q || s.info.label == q)
    {
        return Ok(exact.info.id.clone());
    }
    let q_low = q.to_ascii_lowercase();
    let matches: Vec<&Slot> = client
        .slots()
        .iter()
        .filter(|s| {
            s.info.id.to_ascii_lowercase().contains(&q_low)
                || s.info.label.to_ascii_lowercase().contains(&q_low)
        })
        .collect();
    match matches.as_slice() {
        [one] => Ok(one.info.id.clone()),
        [] => Err(err_response(
            request_id,
            "no_session",
            &format!("no attached session matches `{q}`"),
            Value::Null,
        )),
        many => {
            let candidates: Vec<Value> = many
                .iter()
                .map(|s| json!({ "id": s.info.id, "label": s.info.label, "host": s.info.host }))
                .collect();
            Err(err_response(
                request_id,
                "ambiguous_recipient",
                &format!("multiple sessions match `{q}`; clarify which session you mean"),
                json!({ "sessions": candidates }),
            ))
        }
    }
}

fn resolve_agent_id(
    request_id: u64,
    client: &Client,
    session_id: &str,
    query: &str,
) -> Result<String, UiActionResponse> {
    let q = query.trim();
    let Some(slot) = client.slot(session_id) else {
        return Err(err_response(
            request_id,
            "no_session",
            &format!("session `{session_id}` is not attached"),
            Value::Null,
        ));
    };
    let Some(state) = slot.state.as_ref() else {
        return Err(err_response(
            request_id,
            "no_agent",
            &format!("session `{session_id}` has no agent state yet"),
            Value::Null,
        ));
    };
    if let Some(exact) = state.agents.iter().find(|a| a.id == q) {
        return Ok(exact.id.clone());
    }
    let exact_name: Vec<&Agent> = state.agents.iter().filter(|a| a.name == q).collect();
    if let [one] = exact_name.as_slice() {
        return Ok(one.id.clone());
    }
    if exact_name.len() > 1 {
        let candidates: Vec<Value> = exact_name
            .iter()
            .map(|a| json!({ "id": a.id, "name": a.name }))
            .collect();
        return Err(err_response(
            request_id,
            "ambiguous_recipient",
            &format!("multiple agents are named `{q}` in session `{session_id}`; specify agent id"),
            json!({ "agents": candidates }),
        ));
    }
    let q_low = q.to_ascii_lowercase();
    let partial: Vec<&Agent> = state
        .agents
        .iter()
        .filter(|a| {
            a.id.to_ascii_lowercase().contains(&q_low)
                || a.name.to_ascii_lowercase().contains(&q_low)
        })
        .collect();
    match partial.as_slice() {
        [one] => Ok(one.id.clone()),
        [] => Err(err_response(
            request_id,
            "no_agent",
            &format!("no agent matching `{q}` in session `{session_id}`"),
            Value::Null,
        )),
        many => {
            let candidates: Vec<Value> = many
                .iter()
                .map(|a| json!({ "id": a.id, "name": a.name }))
                .collect();
            Err(err_response(
                request_id,
                "ambiguous_recipient",
                &format!("multiple agents match `{q}` in session `{session_id}`; clarify target"),
                json!({ "agents": candidates }),
            ))
        }
    }
}

fn resolve_recipient(
    envelope: &UiCommandEnvelope,
    client: &Client,
    require_explicit: bool,
) -> Result<Recipient, UiActionResponse> {
    let req_host = envelope.recipient.as_ref().and_then(|r| r.host.as_deref());
    let req_session = envelope
        .recipient
        .as_ref()
        .and_then(|r| r.session.as_deref())
        .or_else(|| envelope.args.get("session").and_then(Value::as_str));
    let req_agent = envelope
        .recipient
        .as_ref()
        .and_then(|r| r.agent.as_deref())
        .or_else(|| envelope.args.get("agent").and_then(Value::as_str));

    if require_explicit && req_session.is_none() && req_agent.is_none() {
        return Err(err_response(
            envelope.request_id,
            "explicit_recipient_required",
            "an explicit recipient (session or agent) is required for this operation",
            Value::Null,
        ));
    }

    // If only an agent name was given across multiple attached sessions, check across ALL
    // sessions first so we never silently pick the wrong session's identically named worker!
    if req_session.is_none()
        && let Some(agent_q) = req_agent
    {
        let mut matches: Vec<Recipient> = Vec::new();
        for slot in client.slots() {
            if let Some(host) = req_host
                && slot.info.host != host
            {
                continue;
            }
            if let Some(state) = &slot.state {
                for a in &state.agents {
                    if a.id == agent_q
                        || a.name == agent_q
                        || a.name
                            .to_ascii_lowercase()
                            .contains(&agent_q.to_ascii_lowercase())
                    {
                        matches.push(Recipient {
                            session: slot.info.id.clone(),
                            agent: a.id.clone(),
                        });
                    }
                }
            }
        }
        // Prefer exact id/name matches if partial matches also exist.
        let exact: Vec<Recipient> = matches
            .iter()
            .filter(|r| {
                r.agent == agent_q
                    || client
                        .slot(&r.session)
                        .and_then(|s| s.agent(&r.agent))
                        .is_some_and(|a| a.name == agent_q)
            })
            .cloned()
            .collect();
        let effective = if exact.is_empty() { matches } else { exact };
        return match effective.as_slice() {
            [one] => {
                check_slot_host_and_stale(envelope.request_id, client, &one.session, req_host)?;
                Ok(one.clone())
            }
            [] => Err(err_response(
                envelope.request_id,
                "no_agent",
                &format!("no attached session has an agent matching `{agent_q}`"),
                Value::Null,
            )),
            many => {
                let candidates: Vec<Value> = many
                    .iter()
                    .map(|r| {
                        json!({
                            "session": r.session,
                            "agent": r.agent,
                            "label": recipient_label(client, r),
                        })
                    })
                    .collect();
                Err(err_response(
                    envelope.request_id,
                    "ambiguous_recipient",
                    &format!(
                        "agent `{agent_q}` matches multiple targets across sessions; specify session"
                    ),
                    json!({ "candidates": candidates }),
                ))
            }
        };
    }

    let session_id = if let Some(sess_q) = req_session {
        resolve_session_id(envelope.request_id, client, sess_q)?
    } else if let Some(onset_sess) = envelope
        .snapshot
        .as_ref()
        .and_then(|s| s.session.as_deref())
    {
        if client.slot(onset_sess).is_some() {
            onset_sess.to_owned()
        } else {
            return Err(err_response(
                envelope.request_id,
                "stale_session",
                &format!("speech-onset session `{onset_sess}` is no longer attached"),
                Value::Null,
            ));
        }
    } else if let Some(focused) = client.focused_agent() {
        focused.session
    } else {
        return Err(err_response(
            envelope.request_id,
            "no_session",
            "no session is attached",
            Value::Null,
        ));
    };

    check_slot_host_and_stale(envelope.request_id, client, &session_id, req_host)?;

    let agent_id = if let Some(agent_q) = req_agent {
        resolve_agent_id(envelope.request_id, client, &session_id, agent_q)?
    } else if let Some(onset_agent) = envelope
        .snapshot
        .as_ref()
        .filter(|s| s.session.as_deref() == Some(session_id.as_str()))
        .and_then(|s| s.agent.as_deref())
    {
        if client
            .slot(&session_id)
            .is_some_and(|s| s.agent(onset_agent).is_some())
        {
            onset_agent.to_owned()
        } else {
            return Err(err_response(
                envelope.request_id,
                "stale_recipient",
                &format!(
                    "speech-onset agent `{onset_agent}` is no longer present in `{session_id}`"
                ),
                Value::Null,
            ));
        }
    } else if let Some(focused) = client.focused_agent().filter(|r| r.session == session_id) {
        focused.agent
    } else if let Some(main) = client.slot(&session_id).and_then(Slot::main_agent) {
        main.id.clone()
    } else {
        return Err(err_response(
            envelope.request_id,
            "no_agent",
            &format!("session `{session_id}` has no available agent"),
            Value::Null,
        ));
    };

    Ok(Recipient {
        session: session_id,
        agent: agent_id,
    })
}

fn check_slot_host_and_stale(
    request_id: u64,
    client: &Client,
    session_id: &str,
    req_host: Option<&str>,
) -> Result<(), UiActionResponse> {
    let Some(slot) = client.slot(session_id) else {
        return Err(err_response(
            request_id,
            "no_session",
            &format!("session `{session_id}` is not attached"),
            Value::Null,
        ));
    };
    if let Some(host) = req_host
        && slot.info.host != host
    {
        return Err(err_response(
            request_id,
            "recipient_mismatch",
            &format!(
                "session `{session_id}` runs on host `{}`, not `{host}`",
                slot.info.host
            ),
            Value::Null,
        ));
    }
    if let Some(stale) = &slot.stale {
        return Err(err_response(
            request_id,
            "stale_session",
            &format!("session `{session_id}` connection is stale ({stale}); action refused"),
            Value::Null,
        ));
    }
    Ok(())
}

fn requested_draft_id(envelope: &UiCommandEnvelope) -> Option<DraftId> {
    envelope
        .recipient
        .as_ref()
        .and_then(|r| r.draft_id.as_deref())
        .and_then(|s| s.trim().parse::<DraftId>().ok())
        .or_else(|| envelope.args.get("draft_id").and_then(parse_u64_id))
}

fn resolve_draft_target(
    envelope: &UiCommandEnvelope,
    client: &Client,
    check_onset_revision: bool,
) -> Result<(DraftId, u64), UiActionResponse> {
    let draft_id = if let Some(id) = requested_draft_id(envelope) {
        if client.drafts.get(id).is_none() {
            return Err(err_response(
                envelope.request_id,
                "draft_missing",
                &format!("draft {id} does not exist"),
                json!({ "draft_id": id }),
            ));
        }
        id
    } else if has_explicit_recipient(envelope) {
        let recipient = resolve_recipient(envelope, client, false)?;
        let matching: Vec<DraftId> = client
            .drafts
            .iter()
            .filter(|d| d.recipient == recipient)
            .map(|d| d.id)
            .collect();
        match matching.as_slice() {
            [one] => *one,
            [] => {
                return Err(err_response(
                    envelope.request_id,
                    "draft_missing",
                    &format!(
                        "no draft exists for {}",
                        recipient_label(client, &recipient)
                    ),
                    Value::Null,
                ));
            }
            many => {
                return Err(err_response(
                    envelope.request_id,
                    "ambiguous_draft",
                    "multiple drafts exist for this recipient; specify `draft_id`",
                    json!({ "draft_ids": many }),
                ));
            }
        }
    } else if let Some(onset_id) = envelope
        .snapshot
        .as_ref()
        .and_then(|s| s.draft_id.as_deref())
        .and_then(|s| s.parse::<DraftId>().ok())
    {
        if client.drafts.get(onset_id).is_none() {
            return Err(err_response(
                envelope.request_id,
                "draft_missing",
                &format!("draft {onset_id} from speech onset no longer exists"),
                json!({ "draft_id": onset_id }),
            ));
        }
        onset_id
    } else if let Some(Buffer::Draft(id)) = client
        .panes
        .as_ref()
        .and_then(|p| p.focused())
        .map(|p| &p.buffer)
    {
        *id
    } else if let Some(focused) = client.focused_agent()
        && let Some(draft) = client.drafts.for_recipient(&focused)
    {
        draft.id
    } else {
        return Err(err_response(
            envelope.request_id,
            "draft_missing",
            "no target draft found; create one with `draft.create` or pass `draft_id`",
            Value::Null,
        ));
    };

    let Some(draft) = client.drafts.get(draft_id) else {
        return Err(err_response(
            envelope.request_id,
            "draft_missing",
            &format!("draft {draft_id} does not exist"),
            Value::Null,
        ));
    };

    let explicit_rev = envelope
        .recipient
        .as_ref()
        .and_then(|r| r.draft_revision)
        .or_else(|| {
            envelope
                .args
                .get("draft_revision")
                .or_else(|| envelope.args.get("revision"))
                .and_then(Value::as_u64)
        });

    let expected_rev = if let Some(rev) = explicit_rev {
        rev
    } else if check_onset_revision
        && let Some(onset) = envelope.snapshot.as_ref()
        && onset.draft_id.as_deref() == Some(draft_id.to_string().as_str())
        && let Some(onset_rev) = onset.draft_revision
    {
        // Guard against clobbering keyboard edits typed AFTER speech onset!
        onset_rev
    } else {
        draft.revision
    };

    Ok((draft_id, expected_rev))
}

/// Authoritatively compose text: whenever controller-resolved verbatim quote
/// text exists (`envelope.combined_verbatim_text`), it ALWAYS wins over any
/// model-supplied `args.text` (preventing model paraphrase!). Optional explicit
/// `args.prefix` / `args.suffix` may surround the verbatim quote.
fn compose_text_with_quote(envelope: &UiCommandEnvelope, default_text: &str) -> String {
    if let Some(verbatim) = &envelope.combined_verbatim_text {
        let prefix = envelope
            .args
            .get("prefix")
            .and_then(Value::as_str)
            .unwrap_or("");
        let suffix = envelope
            .args
            .get("suffix")
            .and_then(Value::as_str)
            .unwrap_or("");
        let mut out = String::with_capacity(prefix.len() + verbatim.len() + suffix.len());
        out.push_str(prefix);
        out.push_str(verbatim);
        out.push_str(suffix);
        return out;
    }
    envelope
        .args
        .get("text")
        .or_else(|| envelope.args.get("replace_with"))
        .and_then(Value::as_str)
        .unwrap_or(default_text)
        .to_owned()
}

fn match_picker_label(
    picker: &Picker,
    query: &str,
) -> Result<usize, Box<dyn FnOnce(u64) -> UiActionResponse>> {
    let q = query.trim();
    if picker.secret {
        return Err(Box::new(|req_id| {
            err_response(
                req_id,
                "secret_picker_voice_forbidden",
                "cannot match secret picker items by label; select by index/ordinal or keyboard",
                Value::Null,
            )
        }));
    }
    let exact: Vec<usize> = picker
        .items
        .iter()
        .enumerate()
        .filter(|(_, item)| item.label.eq_ignore_ascii_case(q))
        .map(|(i, _)| i)
        .collect();
    if let [one] = exact.as_slice() {
        return Ok(*one);
    }
    let q_low = q.to_ascii_lowercase();
    let partial: Vec<usize> = picker
        .items
        .iter()
        .enumerate()
        .filter(|(_, item)| item.label.to_ascii_lowercase().contains(&q_low))
        .map(|(i, _)| i)
        .collect();
    match partial.as_slice() {
        [one] => Ok(*one),
        [] => {
            let msg = format!("no picker item matches `{q}`");
            Err(Box::new(move |req_id| {
                err_response(req_id, "picker_item_not_found", &msg, Value::Null)
            }))
        }
        many => {
            let candidates: Vec<Value> = many
                .iter()
                .filter_map(|&i| {
                    picker
                        .items
                        .get(i)
                        .map(|item| json!({ "index": i, "label": item.label }))
                })
                .collect();
            let msg = format!("multiple picker items match `{q}`; clarify choice");
            Err(Box::new(move |req_id| {
                err_response(
                    req_id,
                    "ambiguous_picker_item",
                    &msg,
                    json!({ "candidates": candidates }),
                )
            }))
        }
    }
}

fn agent_json(agent: &Agent, ephemeral: bool) -> Value {
    let last_text = agent.items.iter().rev().find_map(|item| {
        item.blocks.iter().rev().find_map(|b| match b {
            Block::Text { text } if !text.trim().is_empty() => Some(truncate_chars(text, 240)),
            _ => None,
        })
    });
    json!({
        "id": agent.id,
        "name": agent.name,
        "parent": agent.parent,
        "main": agent.main,
        "working": agent.working,
        "turn": agent.turn,
        "model": agent.model,
        "queued_count": agent.queued.len(),
        "ephemeral": ephemeral,
        "last_text": last_text,
    })
}

fn picker_json(picker: &Picker) -> Value {
    let items: Vec<Value> = picker
        .items
        .iter()
        .enumerate()
        .map(|(i, item)| {
            if picker.secret {
                json!({
                    "index": i,
                    "ordinal": i + 1,
                    "label": "<redacted>",
                    "checked": item.checked,
                })
            } else {
                json!({
                    "index": i,
                    "ordinal": i + 1,
                    "label": item.label,
                    "detail": item.detail,
                    "checked": item.checked,
                })
            }
        })
        .collect();
    json!({
        "id": picker.id,
        "revision": picker.revision,
        "agent": picker.agent,
        "title": picker.title,
        "body": if picker.secret { "<redacted>" } else { picker.body.as_str() },
        "free_text": picker.free_text,
        "multiple": picker.multiple,
        "secret": picker.secret,
        "truncated": picker.truncated,
        "selected": picker.selected,
        "items": items,
    })
}

fn outcome_detail(outcome: &Outcome) -> Option<&str> {
    match outcome {
        Outcome::Refused(why) | Outcome::Failed(why) => Some(why.as_str()),
        _ => None,
    }
}

fn recipient_label(client: &Client, recipient: &Recipient) -> String {
    let slot = client.slot(&recipient.session);
    let agent = slot
        .and_then(|s| s.agent(&recipient.agent))
        .map_or(recipient.agent.as_str(), |a| a.name.as_str());
    let session = slot.map_or(recipient.session.as_str(), |s| s.info.label.as_str());
    format!("{agent}@{session}")
}

fn session_matches_id(client: &Client, query: &str, session_id: &str) -> bool {
    if query == session_id {
        return true;
    }
    client
        .slot(session_id)
        .is_some_and(|s| s.info.label == query)
}

fn agent_matches_id(client: &Client, session_id: &str, query: &str, agent_id: &str) -> bool {
    if query == agent_id {
        return true;
    }
    client
        .slot(session_id)
        .and_then(|s| s.agent(agent_id))
        .is_some_and(|a| a.name == query)
}

fn parse_u64_id(val: &Value) -> Option<u64> {
    val.as_u64()
        .or_else(|| val.as_str().and_then(|s| s.trim().parse::<u64>().ok()))
}

fn parse_dir(s: &str) -> Option<Dir> {
    match s.trim().to_ascii_lowercase().as_str() {
        "left" | "h" => Some(Dir::Left),
        "down" | "j" => Some(Dir::Down),
        "up" | "k" => Some(Dir::Up),
        "right" | "l" => Some(Dir::Right),
        _ => None,
    }
}

fn is_navigation_action(action: Action) -> bool {
    matches!(
        action,
        Action::SessionNext
            | Action::SessionPrev
            | Action::SessionPick
            | Action::AgentPick
            | Action::BufferPick
            | Action::Split(_)
            | Action::Focus(_)
            | Action::ClosePane
            | Action::JumpBack
            | Action::JumpForward
            | Action::ScrollUp
            | Action::ScrollDown
            | Action::Top
            | Action::Bottom
            | Action::DraftNew
            | Action::Desktop
            | Action::Detach
    )
}

struct SavedFocus {
    active_session: Option<String>,
    panes: Option<crate::client::panes::Panes>,
}

fn capture_focus(client: &Client) -> SavedFocus {
    SavedFocus {
        active_session: client.active().map(|s| s.info.id.clone()),
        panes: client.panes.clone(),
    }
}

fn restore_focus(client: &mut Client, saved: SavedFocus) {
    if let Some(id) = saved.active_session {
        let _ = client.switch_session(&id);
    }
    client.panes = saved.panes;
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let mut out: String = text.chars().take(max_chars).collect();
    if text.chars().count() > max_chars {
        out.push('…');
    }
    out
}

#[cfg(test)]
#[allow(
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::unwrap_used
)]
mod tests {
    use std::path::PathBuf;

    use rig_native_voice::{
        ActionRecipient, ResolvedUtteranceQuote, UtteranceId, UtteranceProvenance,
        VirtualAudioBackend,
    };
    use rig_session_protocol::{Command, CommandArgs, Item, Op, PickerItem, Role, State};

    use super::*;
    use crate::client::link::{Event, FakeLink, SessionInfo};

    fn make_session_info(id: &str, host: &str) -> SessionInfo {
        SessionInfo {
            id: id.to_owned(),
            label: format!("{id}-lbl"),
            project: PathBuf::from(format!("/proj/{id}")),
            host: host.to_owned(),
            attachable: true,
        }
    }

    fn make_agent(id: &str, name: &str, main: bool, working: bool) -> Agent {
        Agent {
            id: id.to_owned(),
            name: name.to_owned(),
            parent: None,
            main,
            working,
            turn: working.then(|| format!("turn-{id}")),
            model: Some("gpt-5".to_owned()),
            queued: Vec::new(),
            items: vec![Item {
                id: format!("item-{id}"),
                role: Role::Assistant,
                author: None,
                made: 1,
                blocks: vec![Block::Text {
                    text: format!("status from {name}"),
                }],
                stopped: false,
                truncated: false,
            }],
            earlier: 0,
            live: None,
        }
    }

    fn make_state(agents: Vec<Agent>, pickers: Vec<Picker>) -> State {
        State {
            agents,
            agents_omitted: 0,
            operations: Vec::new(),
            commands: vec![Command {
                name: "model".to_owned(),
                help: "Switch model".to_owned(),
                args: CommandArgs::Text,
            }],
            pickers,
            notices: Vec::new(),
        }
    }

    fn setup_client_with_two_sessions() -> (Client, FakeLink, FakeLink) {
        let mut client = Client::default();
        let link_a = FakeLink::default();
        let link_b = FakeLink::default();

        client.attach(make_session_info("s1", "local"), Box::new(link_a.clone()));
        link_a.push(Event::State {
            incarnation: "inc-1".to_owned(),
            seq: 1,
            state: make_state(
                vec![
                    make_agent("a-main", "main", true, false),
                    make_agent("a-worker", "builder", false, true),
                ],
                vec![Picker {
                    id: "pick-1".to_owned(),
                    revision: 3,
                    agent: Some("a-main".to_owned()),
                    title: "Choose target".to_owned(),
                    body: "Pick build mode".to_owned(),
                    items: vec![
                        PickerItem {
                            label: "debug".to_owned(),
                            detail: None,
                            more: None,
                            checked: false,
                            parent: None,
                        },
                        PickerItem {
                            label: "release".to_owned(),
                            detail: None,
                            more: None,
                            checked: false,
                            parent: None,
                        },
                    ],
                    selected: 0,
                    free_text: false,
                    multiple: false,
                    secret: false,
                    truncated: false,
                }],
            ),
        });

        client.attach(make_session_info("s2", "box2"), Box::new(link_b.clone()));
        link_b.push(Event::State {
            incarnation: "inc-2".to_owned(),
            seq: 1,
            state: make_state(vec![make_agent("b-main", "builder", true, true)], vec![]),
        });

        let _ = client.poll();
        let _ = client.switch_session("s1");
        (client, link_a, link_b)
    }

    fn env_action(operation: &str, args: Value) -> UiCommandEnvelope {
        UiCommandEnvelope {
            request_id: 1,
            call_id: "call-1".to_owned(),
            reply_id: 1,
            provider: VoiceProviderKind::GptLive,
            tool_name: "rig_ui_action".to_owned(),
            operation: operation.to_owned(),
            args,
            recipient: None,
            snapshot: None,
            quoted_span_ids: Vec::new(),
            resolved_quotes: Vec::new(),
            combined_verbatim_text: None,
            contains_remote_or_mixed: false,
            raw_arguments: Value::Null,
        }
    }

    #[test]
    #[ignore = "requires explicit opt-in, a disposable remote owner and live synthetic audio"]
    fn live_spoken_remote_operation() {
        use rig_native_client::{Connection, remote_sessions};
        use std::time::{Duration, Instant};
        // Test-only transport setup. No model transcript or UI command is injected.
        let address = std::env::var("RIG_TEST_PEER").expect("disposable peer");
        let session = std::env::var("RIG_TEST_SESSION").expect("session");
        let pcm =
            std::fs::read(std::env::var("RIG_TEST_PCM").expect("synthetic PCM file")).expect("PCM");
        assert!((48000..=960000).contains(&pcm.len()) && pcm.len().is_multiple_of(2));
        let samples: Vec<_> = pcm
            .chunks_exact(2)
            .map(|chunk| i16::from_le_bytes([chunk[0], chunk[1]]))
            .collect();
        let mut blocks = samples.chunks(480);
        let info = remote_sessions(&address)
            .expect("remote list")
            .into_iter()
            .find(|s| s.label == session)
            .expect("test session available");
        let conn = Connection::connect(&info.id, Arc::new(|| {})).expect("connect");
        let mut app = App::new();
        install(&mut app);
        app.world_mut()
            .resource_mut::<NativeClient>()
            .attach(info, Box::new(conn));
        let start = Instant::now();
        loop {
            let mut client = app.world_mut().resource_mut::<NativeClient>();
            client.poll();
            if client
                .focused_state()
                .is_some_and(|state| !state.operations.is_empty())
            {
                break;
            }
            assert!(
                start.elapsed() < Duration::from_secs(12),
                "no remote catalog"
            );
            std::thread::sleep(Duration::from_millis(30));
        }
        let backend = Arc::new(VirtualAudioBackend::new());
        backend.set_auto_play(true);
        let cfg = VoiceRuntimeConfig::from_env().with_env_initial_profile();
        assert!(
            cfg.initial_profile
                .as_ref()
                .is_some_and(|profile| cfg.credentials.has_key(profile.kind))
        );
        let handle = VoiceRuntime::spawn_virtual_detached(
            VoiceRuntimeConfig {
                initial_mic_mode: MicMode::HandsFree,
                ..cfg
            },
            backend.clone(),
        )
        .expect("audio actor");
        app.world_mut()
            .resource_mut::<VoiceBridge>()
            .attach_handle(handle);
        let start = Instant::now();
        let mut heard = false;
        let mut answer = None;
        while start.elapsed() < Duration::from_secs(38) {
            app.world_mut().resource_mut::<NativeClient>().poll();
            app.update();
            let bridge = app.world().resource::<VoiceBridge>();
            heard |= bridge.last_heard.is_some();
            if bridge.status().provider_ready && backend.is_input_open() {
                backend.push_mic_24k(blocks.next().unwrap_or(&[0; 480]));
            }
            let client = app.world().resource::<NativeClient>();
            if let Some(req) = client.requests.last()
                && req.outcome.is_final()
            {
                if let Outcome::Returned(value) = &req.outcome {
                    answer = Some(value.clone());
                }
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        app.world_mut()
            .resource_mut::<VoiceBridge>()
            .detach_and_shutdown();
        let client = app.world().resource::<NativeClient>();
        assert!(heard, "no provider captions");
        assert_eq!(
            client.requests.len(),
            1,
            "expected one dispatched operation"
        );
        let result = answer.expect("missing typed owner result");
        let prefix = std::env::var("RIG_TEST_EXPECT").expect("expected test label");
        assert!(
            result
                .get("fallback")
                .and_then(Value::as_str)
                .is_some_and(|s| s.eq_ignore_ascii_case(&prefix)),
            "unexpected remote response"
        );
    }

    #[test]
    fn reported_show_agent_is_visible_to_voice_and_back_closes_it() {
        let (mut client, _, link) = setup_client_with_two_sessions();
        client.switch_session("s2");
        let mut ui = ClientUi::default();
        let mut bridge = VoiceBridge::default();
        let mut editor = rig_tui::Editor::default();
        ui.command("client:agent", &mut client, &mut editor);
        assert_eq!(ui.picker.as_ref().unwrap().title, "Show agent");
        let inspect = env_action("session.inspect", json!({}));
        let state = bridge.execute_ui_action(&inspect, &mut client, &mut ui);
        assert!(state.payload["focused"]["extra"]["open_picker_id"].is_string());
        let back = env_action("command.run", json!({"line":"client:back"}));
        assert!(bridge.execute_ui_action(&back, &mut client, &mut ui).ok);
        assert!(ui.picker.is_none());
        assert!(link.sent().is_empty());
    }

    #[test]
    fn reported_picker_dismissal_is_local_and_rejects_replaced_instances() {
        let (mut client, link, _) = setup_client_with_two_sessions();
        let mut ui = ClientUi::default();
        let mut bridge = VoiceBridge::default();
        let show = env_action("command.run", json!({"line":"client:agent"}));
        let first = bridge.execute_ui_action(&show, &mut client, &mut ui);
        let id = &first.payload["focused"]["extra"]["open_picker_id"];
        assert!(id.as_str().is_some_and(|s| s.starts_with("client:")));
        let close = env_action("picker.dismiss", json!({"picker_id":id}));
        assert!(bridge.execute_ui_action(&close, &mut client, &mut ui).ok);
        assert!(ui.picker.is_none());
        assert!(bridge.execute_ui_action(&show, &mut client, &mut ui).ok);
        assert!(!bridge.execute_ui_action(&close, &mut client, &mut ui).ok);
        assert!(ui.picker.is_some());
        assert!(link.sent().is_empty());
    }

    #[test]
    fn reported_failed_or_background_send_preserves_the_visible_editor() {
        use rig_tui::{Editor, MainEditor};
        let (mut client, link, _) = setup_client_with_two_sessions();
        let mut bridge = VoiceBridge::default();
        let mut ui = ClientUi::default();
        let create = env_action("draft.create", json!({"text":"keep this"}));
        let draft = bridge.execute_ui_action(&create, &mut client, &mut ui);
        let mut app = App::new();
        let editor = app.world_mut().spawn((MainEditor, Editor::default())).id();
        app.add_systems(Update, crate::client::plugin::sync_editor);
        app.insert_resource(NativeClient(client)).insert_resource(ui);
        app.update();
        client = app.world_mut().remove_resource::<NativeClient>().unwrap().0;
        ui = app.world_mut().remove_resource::<ClientUi>().unwrap();
        let stale = env_action("draft.send_literal", json!({"draft_id":draft.payload["draft_id"],"revision":999}));
        assert!(!bridge.execute_ui_action(&stale, &mut client, &mut ui).ok);
        assert!(link.sent().is_empty());
        let other = env_action("draft.create", json!({"text":"background", "focus":false}));
        let bg = bridge.execute_ui_action(&other, &mut client, &mut ui);
        let send = env_action("draft.send_literal", json!({"draft_id":bg.payload["draft_id"],"revision":bg.payload["revision"]}));
        assert!(bridge.execute_ui_action(&send, &mut client, &mut ui).ok);
        app.insert_resource(NativeClient(client)).insert_resource(ui);
        app.update();
        assert_eq!(app.world().get::<Editor>(editor).unwrap().text(), "keep this");
        assert_eq!(link.sent().len(), 1);
    }

    #[test]
    fn reported_literal_send_clears_the_real_editor_after_each_send() {
        use rig_tui::{Editor, MainEditor};
        let (mut client, link, _) = setup_client_with_two_sessions();
        let mut ui = ClientUi::default();
        let mut bridge = VoiceBridge::default();
        let mut app = App::new();
        let editor = app.world_mut().spawn((MainEditor, Editor::default())).id();
        app.add_systems(Update, crate::client::plugin::sync_editor);
        for text in ["first literal", "second literal"] {
            let create = env_action("draft.create", json!({"text":text}));
            let draft = bridge.execute_ui_action(&create, &mut client, &mut ui);
            assert!(draft.ok, "{draft:?}");
            app.insert_resource(NativeClient(client)).insert_resource(ui);
            app.update();
            assert_eq!(app.world().get::<Editor>(editor).unwrap().text(), text);
            client = app.world_mut().remove_resource::<NativeClient>().unwrap().0;
            ui = app.world_mut().remove_resource::<ClientUi>().unwrap();
            let send = env_action("draft.send_literal", json!({
                "draft_id": draft.payload["draft_id"], "revision": draft.payload["revision"]
            }));
            let result = bridge.execute_ui_action(&send, &mut client, &mut ui);
            assert!(result.ok, "{result:?}");
            app.insert_resource(NativeClient(client)).insert_resource(ui);
            app.update();
            app.update();
            assert!(app.world().get::<Editor>(editor).unwrap().text().is_empty());
            client = app.world_mut().remove_resource::<NativeClient>().unwrap().0;
            ui = app.world_mut().remove_resource::<ClientUi>().unwrap();
            assert!(client.drafts.iter().next().is_none());
            assert!(client.focused_agent().is_some());
        }
        assert_eq!(link.sent().len(), 2);
    }

    #[test]
    fn install_keeps_mic_off_and_runtime_unspawned_by_default() {
        let mut app = App::new();
        install(&mut app);
        app.update();

        let bridge = app.world().resource::<VoiceBridge>();
        assert!(!bridge.is_active());
        assert_eq!(bridge.status().mic_mode, MicMode::Off);
        assert!(!bridge.status().mic_stream_open);
    }

    #[test]
    fn draft_create_uses_verbatim_quote_over_paraphrase_and_enforces_stale_revision_and_recipient()
    {
        let (mut client, link_a, _link_b) = setup_client_with_two_sessions();
        let mut ui = ClientUi::default();
        let mut bridge = VoiceBridge::default();

        // Model passes paraphrased args.text, plus controller-resolved verbatim quote.
        let mut create = env_action(
            "draft.create",
            json!({ "text": "paraphrased text must be ignored" }),
        );
        create.recipient = Some(ActionRecipient {
            session: Some("s1".to_owned()),
            agent: Some("a-main".to_owned()),
            ..ActionRecipient::default()
        });
        create.quoted_span_ids = vec![UtteranceId(1)];
        create.resolved_quotes = vec![ResolvedUtteranceQuote {
            id: UtteranceId(1),
            text: "/not-a-command keep exact bytes".to_owned(),
            provider: VoiceProviderKind::GptLive,
            provenance: UtteranceProvenance::LocalSpeech,
            sealed_at_ms: 10,
        }];
        create.combined_verbatim_text = Some("/not-a-command keep exact bytes".to_owned());

        let resp = bridge.execute_ui_action(&create, &mut client, &mut ui);
        assert!(resp.ok, "{resp:?}");
        let draft_id = resp.payload["draft_id"].as_u64().unwrap();
        let rev = resp.payload["revision"].as_u64().unwrap();
        assert_eq!(resp.payload["text"], "/not-a-command keep exact bytes");
        assert_eq!(resp.payload["literal"], true);

        // Keyboard edits the draft, bumping its revision.
        let new_rev = client
            .drafts
            .set_text(draft_id, rev, "/not-a-command keyboard edit")
            .unwrap();
        assert_eq!(new_rev, rev + 1);

        // Stale voice append naming old revision must be refused!
        let mut stale_append = env_action(
            "draft.append",
            json!({ "draft_id": draft_id, "revision": rev, "text": "late speech" }),
        );
        stale_append.request_id = 2;
        let stale_resp = bridge.execute_ui_action(&stale_append, &mut client, &mut ui);
        assert!(!stale_resp.ok);
        assert_eq!(stale_resp.payload["error_kind"], "stale_draft");

        // Recipient mismatch on send must be refused!
        let mut bad_send = env_action(
            "draft.send_literal",
            json!({ "draft_id": draft_id, "revision": new_rev }),
        );
        bad_send.recipient = Some(ActionRecipient {
            session: Some("s1".to_owned()),
            agent: Some("a-worker".to_owned()),
            ..ActionRecipient::default()
        });
        let mismatch = bridge.execute_ui_action(&bad_send, &mut client, &mut ui);
        assert!(!mismatch.ok);
        assert_eq!(mismatch.payload["error_kind"], "recipient_mismatch");
        assert!(link_a.sent().is_empty());

        // Correct revision & recipient sends literally (`literal: true`)!
        let mut good_send = env_action(
            "draft.send_literal",
            json!({ "draft_id": draft_id, "revision": new_rev }),
        );
        good_send.recipient = Some(ActionRecipient {
            session: Some("s1".to_owned()),
            agent: Some("a-main".to_owned()),
            ..ActionRecipient::default()
        });
        let sent = bridge.execute_ui_action(&good_send, &mut client, &mut ui);
        assert!(sent.ok, "{sent:?}");
        assert_eq!(sent.payload["literal"], true);
        let ops = link_a.sent();
        assert_eq!(ops.len(), 1);
        assert!(matches!(
            &ops[0].1,
            Op::Message { agent, text, literal: true, .. }
            if agent == "a-main" && text == "/not-a-command keyboard edit"
        ));
    }

    #[test]
    fn worker_stop_requires_explicit_unambiguous_target_and_restores_focus() {
        let (mut client, link_a, _link_b) = setup_client_with_two_sessions();
        let mut ui = ClientUi::default();
        let mut bridge = VoiceBridge::default();

        // Bare stop without recipient must be refused (bare stop is hush!).
        let bare_stop = env_action("worker.stop_turn", json!({}));
        let bare_resp = bridge.execute_ui_action(&bare_stop, &mut client, &mut ui);
        assert!(!bare_resp.ok);
        assert_eq!(
            bare_resp.payload["error_kind"],
            "explicit_recipient_required"
        );

        // Ambiguous agent "builder" exists in both s1 and s2 -> must refuse!
        let mut ambig = env_action("worker.stop_turn", json!({ "agent": "builder" }));
        ambig.request_id = 2;
        let ambig_resp = bridge.execute_ui_action(&ambig, &mut client, &mut ui);
        assert!(!ambig_resp.ok);
        assert_eq!(ambig_resp.payload["error_kind"], "ambiguous_recipient");

        // Explicit session + agent succeeds and preserves focus on a-main!
        let mut targeted = env_action("worker.stop_turn", json!({}));
        targeted.recipient = Some(ActionRecipient {
            session: Some("s1".to_owned()),
            agent: Some("builder".to_owned()),
            ..ActionRecipient::default()
        });
        let ok_resp = bridge.execute_ui_action(&targeted, &mut client, &mut ui);
        assert!(ok_resp.ok, "{ok_resp:?}");
        assert_eq!(
            client.focused_agent().map(|r| r.agent),
            Some("a-main".to_owned())
        );
        assert!(matches!(
            &link_a.sent()[0].1,
            Op::Stop { agent, turn: Some(t) } if agent == "a-worker" && t == "turn-a-worker"
        ));
    }

    #[test]
    fn picker_select_enforces_revision_onset_order_and_secret_privacy() {
        let (mut client, link_a, _link_b) = setup_client_with_two_sessions();
        let mut ui = ClientUi::default();
        let mut bridge = VoiceBridge::default();

        // Stale onset picker order must refuse positional select!
        let mut reordered = env_action("picker.select", json!({ "ordinal": 2 }));
        reordered.snapshot = Some(OnsetContext {
            picker_order: vec!["release".to_owned(), "debug".to_owned()],
            extra: json!({ "open_picker_id": "pick-1", "open_picker_revision": 3 }),
            ..OnsetContext::default()
        });
        let resp = bridge.execute_ui_action(&reordered, &mut client, &mut ui);
        assert!(!resp.ok);
        assert_eq!(resp.payload["error_kind"], "stale_picker_order");

        // Valid label select dispatches Op::Pick!
        let valid = env_action(
            "picker.select",
            json!({ "label": "release", "revision": 3 }),
        );
        let ok = bridge.execute_ui_action(&valid, &mut client, &mut ui);
        assert!(ok.ok, "{ok:?}");
        assert!(matches!(
            &link_a.sent()[0].1,
            Op::Pick { picker, revision: 3, items, text: None }
            if picker == "pick-1" && items == &vec![1]
        ));
    }

    #[test]
    fn view_desktop_command_run_and_voice_switch_work_and_hush_leaves_workers_running() {
        let (mut client, link_a, _link_b) = setup_client_with_two_sessions();
        let mut ui = ClientUi::default();
        let mut bridge = VoiceBridge::default();

        // Focus desktop view for worker.
        let mut desk = env_action("view.focus", json!({ "kind": "desktop" }));
        desk.recipient = Some(ActionRecipient {
            session: Some("s1".to_owned()),
            agent: Some("a-worker".to_owned()),
            ..ActionRecipient::default()
        });
        let d_resp = bridge.execute_ui_action(&desk, &mut client, &mut ui);
        assert!(d_resp.ok, "{d_resp:?}");
        assert!(matches!(
            client.panes.as_ref().and_then(|p| p.focused()).map(|p| &p.buffer),
            Some(Buffer::Desktop { session, agent }) if session == "s1" && agent == "a-worker"
        ));

        // Bare `:stop` via command.run refused.
        let stop_cmd = env_action("command.run", json!({ "line": ":stop" }));
        let s_resp = bridge.execute_ui_action(&stop_cmd, &mut client, &mut ui);
        assert!(!s_resp.ok);
        assert_eq!(s_resp.payload["error_kind"], "explicit_recipient_required");

        // Owner slash command `/model gpt-5` works.
        let model_cmd = env_action("command.run", json!({ "line": "model gpt-5" }));
        let m_resp = bridge.execute_ui_action(&model_cmd, &mut client, &mut ui);
        assert!(m_resp.ok, "{m_resp:?}");
        assert!(matches!(
            &link_a.sent()[0].1,
            Op::Command { line, .. } if line == "model gpt-5"
        ));

        // `voice.switch` queues VoiceOp::Provider cleanly.
        let sw = env_action("voice.switch", json!({ "provider": "grok" }));
        let sw_resp = bridge.execute_ui_action(&sw, &mut client, &mut ui);
        assert!(sw_resp.ok, "{sw_resp:?}");
        assert_eq!(
            client.voice,
            vec![VoiceOp::Provider("grok_voice".to_owned())]
        );

        // VoiceOp::Hush never touches running workers.
        let sent_before = link_a.sent().len();
        let _ = bridge.handle_voice_op(VoiceOp::Hush, &mut client, None);
        assert_eq!(link_a.sent().len(), sent_before);
    }

    #[test]
    fn reattaching_the_same_remote_between_updates_cannot_restore_old_voice_text() {
        let (mut client, _, _) = setup_client_with_two_sessions();
        let mut bridge = VoiceBridge::default();
        bridge.sync_remote_privacy_and_context(&client, &ClientUi::default());
        bridge.last_said = Some("old remote recap".into());
        bridge.pending_history = Some(7);
        client.detach("s2");
        client.attach(make_session_info("s2", "box2"), Box::new(FakeLink::default()));
        bridge.sync_remote_privacy_and_context(&client, &ClientUi::default());
        assert!(bridge.last_said.is_none());
        assert!(bridge.pending_history.is_none());
    }

    #[test]
    fn remote_detach_forgets_voice_text_even_without_an_active_runtime() {
        let (mut client, _, _) = setup_client_with_two_sessions();
        let mut bridge = VoiceBridge::default();
        bridge.sync_remote_privacy_and_context(&client, &ClientUi::default());
        bridge.last_heard = Some("remote draft".into());
        bridge.last_said = Some("remote recap".into());
        bridge.last_error = Some("remote diagnostic".into());
        client.detach("s2");
        bridge.sync_remote_privacy_and_context(&client, &ClientUi::default());
        assert!(bridge.last_heard.is_none());
        assert!(bridge.last_said.is_none());
        assert!(bridge.last_error.is_none());
    }

    #[test]
    fn history_and_marks_use_the_actor_without_opening_audio_or_touching_workers() {
        let (mut client, a, b) = setup_client_with_two_sessions();
        let audio = Arc::new(VirtualAudioBackend::new());
        let handle = VoiceRuntime::spawn_virtual_detached(
            VoiceRuntimeConfig::default(),
            audio.clone(),
        ).expect("virtual runtime");
        client.voice.extend([VoiceOp::MarkSpeech, VoiceOp::RecentSpeech]);
        let mut app = App::new();
        install(&mut app);
        app.world_mut().resource_mut::<NativeClient>().0 = client;
        app.world_mut().resource_mut::<VoiceBridge>().attach_handle(handle);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        loop {
            app.update();
            let notes = &app.world().resource::<NativeClient>().notes;
            if notes.iter().any(|n| n.starts_with("Speech mark #"))
                && notes.iter().any(|n| n.starts_with("Voice history:"))
            {
                break;
            }
            assert!(std::time::Instant::now() < deadline, "no mark or empty-ring response");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(audio.input_open_count(), 0);
        assert!(a.sent().is_empty() && b.sent().is_empty());
        app.world_mut().resource_mut::<VoiceBridge>().detach_and_shutdown();
    }

    #[test]
    fn remote_detach_purges_ephemeral_snapshots_and_virtual_handle_stays_nonblocking() {
        let (client, _link_a, _link_b) = setup_client_with_two_sessions();
        let virtual_audio = Arc::new(VirtualAudioBackend::new());
        let handle = VoiceRuntime::spawn_virtual_detached(
            VoiceRuntimeConfig::default(),
            Arc::clone(&virtual_audio),
        )
        .expect("spawn virtual voice runtime");

        let mut app = App::new();
        install(&mut app);
        app.world_mut().resource_mut::<NativeClient>().0 = client;
        app.world_mut()
            .resource_mut::<VoiceBridge>()
            .attach_handle(handle);

        // Focus remote session s2 (`box2`) -> ephemeral snapshot recorded.
        let _ = app
            .world_mut()
            .resource_mut::<NativeClient>()
            .switch_session("s2");
        app.update();
        assert!(
            app.world()
                .resource::<VoiceBridge>()
                .snapshots
                .iter()
                .any(|s| s.context.ephemeral)
        );
        assert_eq!(virtual_audio.input_open_count(), 0);

        // Detach remote session s2 -> ephemeral snapshots purged immediately!
        let _ = app.world_mut().resource_mut::<NativeClient>().detach("s2");
        app.update();
        assert!(
            !app.world()
                .resource::<VoiceBridge>()
                .snapshots
                .iter()
                .any(|s| s.context.ephemeral)
        );

        app.world_mut()
            .resource_mut::<VoiceBridge>()
            .detach_and_shutdown();
    }

    #[test]
    fn session_inspect_redacts_secret_picker_and_draft_replace_enforces_ambiguity() {
        let (mut client, link_a, _link_b) = setup_client_with_two_sessions();
        let mut ui = ClientUi::default();
        let mut bridge = VoiceBridge::default();

        // Replace s1 picker with a secret picker.
        link_a.push(Event::State {
            incarnation: "inc-1".to_owned(),
            seq: 2,
            state: make_state(
                vec![make_agent("a-main", "main", true, false)],
                vec![Picker {
                    id: "sec-1".to_owned(),
                    revision: 1,
                    agent: Some("a-main".to_owned()),
                    title: "API token".to_owned(),
                    body: "super-secret-value".to_owned(),
                    items: vec![PickerItem {
                        label: "sk-secret-123".to_owned(),
                        detail: None,
                        more: None,
                        checked: false,
                        parent: None,
                    }],
                    selected: 0,
                    free_text: true,
                    multiple: false,
                    secret: true,
                    truncated: false,
                }],
            ),
        });
        let _ = client.poll();

        // session.inspect redacts secret picker body & item labels and exposes CATALOG ops.
        let inspect = env_action("session.inspect", json!({}));
        let insp_resp = bridge.execute_ui_action(&inspect, &mut client, &mut ui);
        assert!(insp_resp.ok, "{insp_resp:?}");
        let serialized = insp_resp.payload.to_string();
        assert!(!serialized.contains("sk-secret-123"));
        assert!(!serialized.contains("super-secret-value"));
        assert!(serialized.contains("<redacted>"));
        assert!(
            insp_resp.payload["client_operations"]
                .as_array()
                .is_some_and(|ops| !ops.is_empty())
        );

        // Voice free-text into a secret picker is forbidden!
        let sec_pick = env_action("picker.select", json!({ "text": "my-secret" }));
        let sec_resp = bridge.execute_ui_action(&sec_pick, &mut client, &mut ui);
        assert!(!sec_resp.ok);
        assert_eq!(
            sec_resp.payload["error_kind"],
            "secret_picker_voice_forbidden"
        );

        // Draft replace ambiguity check + read_back verification.
        let create = env_action("draft.create", json!({ "text": "foo bar foo" }));
        let created = bridge.execute_ui_action(&create, &mut client, &mut ui);
        assert!(created.ok);
        let draft_id = created.payload["draft_id"].as_u64().unwrap();

        let ambig_rep = env_action(
            "draft.replace",
            json!({ "draft_id": draft_id, "find": "foo", "replace_with": "baz" }),
        );
        let ambig_resp = bridge.execute_ui_action(&ambig_rep, &mut client, &mut ui);
        assert!(!ambig_resp.ok);
        assert_eq!(ambig_resp.payload["error_kind"], "ambiguous_replacement");

        let exact_rep = env_action(
            "draft.replace",
            json!({ "draft_id": draft_id, "find": "foo", "replace_with": "baz", "replace_all": true }),
        );
        let ok_rep = bridge.execute_ui_action(&exact_rep, &mut client, &mut ui);
        assert!(ok_rep.ok);
        assert_eq!(ok_rep.payload["text"], "baz bar baz");

        let read_back = env_action("draft.read_back", json!({ "draft_id": draft_id }));
        let rb_resp = bridge.execute_ui_action(&read_back, &mut client, &mut ui);
        assert!(rb_resp.ok);
        assert_eq!(rb_resp.payload["text"], "baz bar baz");
        assert_eq!(rb_resp.payload["literal"], true);
    }
}
