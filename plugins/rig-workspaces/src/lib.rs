//! View and drive another Rig process held in a pseudo-terminal inside the
//! local Rig's terminal UI.
//!
//! [`WorkspacesPlugin`] adds the `/workspace` slash command, a full-screen
//! terminal emulator pane placed with [`Placement::Cover`] above the
//! multiplexer's bar, and raw key/paste pass-through while a workspace is
//! shown. One reserved chord (default `ctrl+b`, configurable under
//! `[workspaces]` in `settings.toml`) still reaches the local Rig; pressing it
//! twice forwards one copy to the remote terminal.
//!
//! ```no_run
//! use rig_harness::prelude::*;
//! use rig_workspaces::{WorkspacesPlugin, is_workspace_shown};
//!
//! let mut app = App::new();
//! app.add_plugins((rig_tui::TuiPlugin, WorkspacesPlugin));
//! assert!(!is_workspace_shown(app.world()));
//! ```

pub mod keys;
pub mod protocol;
pub mod screen;
pub mod transport;

use std::time::{Duration, SystemTime};

use bevy_log::warn;
use crossbeam_channel::Receiver;
use rig_harness::clock::WakeAt;
use rig_harness::prelude::*;
use rig_tui::crossterm::event::{Event, KeyEventKind};
use rig_tui::ratatui::layout::Rect;
use rig_tui::ratatui::style::{Modifier, Style};
use rig_tui::ratatui::text::Line;
use rig_tui::{
    InputContext, InputSystems, KeyFocus, KeyInput, KeyPress, PanelCanvas, PendingInput, Placement,
    RequestRedraw, TerminalSize, Theme, TuiFrame, TuiKeys, TuiPanel, TuiSystems, TuiTestScreen,
};
use serde::Deserialize;

use crate::keys::{encode_key, encode_paste};
use crate::protocol::WorkspaceTarget;
use crate::screen::TerminalEmulator;
use crate::transport::{
    RemoteDiscovery, RemotePeerWorkspaces, SessionEvent, WorkspaceSession, discover_remote_async,
    list_local_workspaces,
};

#[cfg(test)]
mod tests;

/// Initial reconnect delay after a lost connection.
const INITIAL_BACKOFF: Duration = Duration::from_millis(250);

/// Maximum reconnect delay after repeated connection failures.
const MAX_BACKOFF: Duration = Duration::from_secs(5);

/// `[workspaces]` in `settings.toml`.
#[derive(Resource, Default, Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct WorkspaceSettings {
    /// Reserved local prefix chord; defaults to `ctrl+b`. Set to `""` to disable.
    pub prefix: Option<String>,
}

/// System set for [`WorkspacesPlugin`]'s key pass-through filter in
/// [`TuiKeys`] / [`InputSystems::Filter`].
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WorkspaceInput;

/// Marker component on the workspace terminal panel entity while a workspace is
/// shown.
#[derive(Component, Clone, Debug, PartialEq, Eq)]
pub struct WorkspacePane {
    /// The workspace currently displayed in this panel.
    pub target: WorkspaceTarget,
}

/// Marker component for the internal reconnect timer entity.
#[derive(Component)]
struct ReconnectAlarm;

/// Resolved local prefix key parsed from [`WorkspaceSettings`].
#[derive(Resource, Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkspacePrefix(pub Option<KeyPress>);

impl Default for WorkspacePrefix {
    fn default() -> Self {
        Self(Some(KeyPress::ctrl('b')))
    }
}

/// Currently active workspace state, readable by other plugins.
///
/// A workspace that is not on screen holds no open socket connection.
#[derive(Resource, Default)]
pub struct ActiveWorkspace {
    target: Option<WorkspaceTarget>,
    session: Option<WorkspaceSession>,
    emulator: Option<TerminalEmulator>,
    connected: bool,
    direct: bool,
    status: Option<String>,
    retry_attempt: u32,
    retry_at: Option<SystemTime>,
    prefix_pending: bool,
    panel_size: (u16, u16),
}

impl ActiveWorkspace {
    /// The workspace currently shown on screen, or `None` when viewing the
    /// local Rig.
    pub fn target(&self) -> Option<&WorkspaceTarget> {
        self.target.as_ref()
    }

    /// Whether a remote or held workspace is currently shown on screen.
    pub fn is_shown(&self) -> bool {
        self.target.is_some()
    }

    /// Whether the active workspace connection is currently open.
    pub fn is_connected(&self) -> bool {
        self.connected
    }

    /// Current status banner when connecting or disconnected, if any.
    pub fn status(&self) -> Option<&str> {
        self.status.as_deref()
    }

    /// Switches the active view to `target`, closing any prior connection.
    pub fn show(&mut self, target: WorkspaceTarget) {
        self.session = None;
        self.emulator = None;
        self.connected = false;
        self.direct = false;
        self.status = Some(format!("Connecting to {target}..."));
        self.retry_attempt = 0;
        self.retry_at = None;
        self.prefix_pending = false;
        self.panel_size = (0, 0);
        self.target = Some(target);
    }

    /// Returns to the local Rig, closing any open connection immediately.
    pub fn show_local(&mut self) {
        self.target = None;
        self.session = None;
        self.emulator = None;
        self.connected = false;
        self.direct = false;
        self.status = None;
        self.retry_attempt = 0;
        self.retry_at = None;
        self.prefix_pending = false;
        self.panel_size = (0, 0);
    }
}

/// Returns `true` when a workspace terminal pane is currently shown on screen.
///
/// Intended for multiplexers and other plugins coordinating keys or bar state.
pub fn is_workspace_shown(world: &World) -> bool {
    world
        .get_resource::<ActiveWorkspace>()
        .is_some_and(ActiveWorkspace::is_shown)
}

/// Cached remote peers and in-flight discovery requests from `control.sock`.
#[derive(Resource, Default)]
struct DiscoveryState {
    remote: Vec<RemotePeerWorkspaces>,
    in_flight: Option<Receiver<RemoteDiscovery>>,
    /// Agents waiting for a `/workspace` listing notice once discovery completes.
    pending_list_notices: Vec<Option<Entity>>,
}

/// Plugin that adds held-terminal workspace viewing and `/workspace` commands.
#[derive(Default)]
pub struct WorkspacesPlugin;

impl Plugin for WorkspacesPlugin {
    fn build(&self, app: &mut App) {
        app.add_setting::<WorkspaceSettings>("workspaces")
            .init_resource::<ActiveWorkspace>()
            .init_resource::<WorkspacePrefix>()
            .init_resource::<DiscoveryState>()
            .init_resource::<PendingInput>()
            .init_resource::<InputContext>()
            .init_resource::<KeyFocus>()
            .add_message::<Notice>()
            .add_message::<RequestRedraw>()
            .add_command(
                "workspace",
                "List or view held terminal workspaces: /workspace [show [PEER:]NAME | local | next | prev]",
                workspace_command,
            )
            .add_systems(Startup, (load_prefix_setting, kick_off_discovery))
            .add_systems(
                TuiKeys,
                workspace_keys
                    .in_set(WorkspaceInput)
                    .in_set(InputSystems::Filter),
            )
            .add_systems(PreUpdate, poll_discovery)
            .add_systems(
                PostUpdate,
                (
                    (poll_workspace, place_workspace_panel)
                        .chain()
                        .in_set(TuiSystems::Prepare),
                    draw_workspace_panel.in_set(TuiSystems::Draw),
                ),
            );
    }
}

fn load_prefix_setting(
    settings: Option<Res<WorkspaceSettings>>,
    mut prefix: ResMut<WorkspacePrefix>,
    mut notices: MessageWriter<Notice>,
) {
    let raw = settings
        .as_deref()
        .and_then(|s| s.prefix.as_deref())
        .unwrap_or("ctrl+b");
    if raw.is_empty() {
        prefix.0 = None;
        return;
    }
    match raw.parse::<KeyPress>() {
        Ok(key) => prefix.0 = Some(key),
        Err(why) => {
            warn!("workspaces.prefix `{raw}`: {why}");
            notices.write(Notice::error(
                None,
                format!("workspaces.prefix `{raw}`: {why}"),
            ));
            prefix.0 = Some(KeyPress::ctrl('b'));
        }
    }
}

fn rig_home_root(home: Option<&RigHome>) -> std::path::PathBuf {
    home.map_or_else(
        || RigHome::default().0.root().to_path_buf(),
        |h| h.0.root().to_path_buf(),
    )
}

fn kick_off_discovery(
    home: Option<Res<RigHome>>,
    wake: Option<Res<Wake>>,
    mut discovery: ResMut<DiscoveryState>,
) {
    let rig_home = rig_home_root(home.as_deref());
    if protocol::control_socket_path(&rig_home).exists() && discovery.in_flight.is_none() {
        let wake = wake.map(|w| w.clone()).unwrap_or_default();
        discovery.in_flight = Some(discover_remote_async(rig_home, wake));
    }
}

/// Handles `/workspace [show [PEER:]NAME | local | next | prev]`.
fn workspace_command(
    In(args): In<CommandArgs>,
    home: Option<Res<RigHome>>,
    wake: Option<Res<Wake>>,
    mut active: ResMut<ActiveWorkspace>,
    mut discovery: ResMut<DiscoveryState>,
    mut notices: MessageWriter<Notice>,
    mut redraw: MessageWriter<RequestRedraw>,
) {
    let rig_home = rig_home_root(home.as_deref());
    let trimmed = args.args.trim();
    if trimmed.is_empty() {
        if protocol::control_socket_path(&rig_home).exists() {
            if discovery.in_flight.is_none() {
                let wake = wake.map(|w| w.clone()).unwrap_or_default();
                discovery.in_flight = Some(discover_remote_async(rig_home, wake));
            }
            discovery.pending_list_notices.push(Some(args.agent));
        } else {
            let local = list_local_workspaces(&rig_home);
            let text = format_listing(&local, &[], None, active.target());
            notices.write(Notice::info(args.agent, text));
        }
        return;
    }

    let mut parts = trimmed.split_whitespace();
    let sub = parts.next().unwrap_or_default();
    let rest: Vec<&str> = parts.collect();

    match sub {
        "show" => {
            if rest.len() != 1 {
                notices.write(Notice::error(
                    args.agent,
                    format!(
                        "invalid `/workspace show` arguments `{trimmed}`: expected `/workspace show [PEER:]NAME`"
                    ),
                ));
                return;
            }
            let spec = rest.first().copied().unwrap_or_default();
            match spec.parse::<WorkspaceTarget>() {
                Ok(target) => {
                    active.show(target);
                    redraw.write(RequestRedraw);
                }
                Err(err) => {
                    notices.write(Notice::error(args.agent, err.to_string()));
                }
            }
        }
        "local" => {
            if !rest.is_empty() {
                notices.write(Notice::error(
                    args.agent,
                    format!("unexpected arguments to `/workspace local`: `{trimmed}`"),
                ));
                return;
            }
            active.show_local();
            redraw.write(RequestRedraw);
        }
        "next" | "prev" => {
            if !rest.is_empty() {
                notices.write(Notice::error(
                    args.agent,
                    format!("unexpected arguments to `/workspace {sub}`: `{trimmed}`"),
                ));
                return;
            }
            let forward = sub == "next";
            let local = list_local_workspaces(&rig_home);
            let cycle = build_cycle(&local, &discovery.remote);
            if cycle.len() <= 1 {
                notices.write(Notice::info(args.agent, "No workspaces available."));
                return;
            }
            let current_idx = cycle
                .iter()
                .position(|slot| slot.as_ref() == active.target())
                .unwrap_or(0);
            let next_idx = if forward {
                (current_idx + 1) % cycle.len()
            } else {
                (current_idx + cycle.len() - 1) % cycle.len()
            };
            match cycle.get(next_idx).and_then(Clone::clone) {
                Some(target) => active.show(target),
                None => active.show_local(),
            }
            redraw.write(RequestRedraw);
            if protocol::control_socket_path(&rig_home).exists() && discovery.in_flight.is_none() {
                let wake = wake.map(|w| w.clone()).unwrap_or_default();
                discovery.in_flight = Some(discover_remote_async(rig_home, wake));
            }
        }
        other => {
            notices.write(Notice::error(
                args.agent,
                format!(
                    "unknown `/workspace` subcommand `{other}`: use `/workspace`, `/workspace show [PEER:]NAME`, `/workspace local`, `/workspace next`, or `/workspace prev`"
                ),
            ));
        }
    }
}

fn build_cycle(local: &[String], remote: &[RemotePeerWorkspaces]) -> Vec<Option<WorkspaceTarget>> {
    let mut cycle = Vec::with_capacity(1 + local.len());
    cycle.push(None);
    for name in local {
        cycle.push(Some(WorkspaceTarget::local(name)));
    }
    for peer in remote {
        for name in &peer.names {
            cycle.push(Some(WorkspaceTarget::remote(&peer.peer.alias, name)));
        }
    }
    cycle
}

fn format_listing(
    local: &[String],
    remote: &[RemotePeerWorkspaces],
    control_error: Option<&str>,
    current: Option<&WorkspaceTarget>,
) -> String {
    let mut lines = Vec::new();
    let local_marker = if current.is_none() { " (shown)" } else { "" };
    lines.push(format!("local Rig{local_marker}"));

    if local.is_empty() {
        lines.push("Local workspaces: none".to_owned());
    } else {
        lines.push("Local workspaces:".to_owned());
        for name in local {
            let target = WorkspaceTarget::local(name);
            let shown = if current == Some(&target) {
                " (shown)"
            } else {
                ""
            };
            lines.push(format!("  {name}{shown}"));
        }
    }

    if let Some(err) = control_error {
        lines.push(format!("Remote peers: unavailable ({err})"));
    } else if remote.is_empty() {
        lines.push("Remote peers: none".to_owned());
    } else {
        lines.push("Remote peers:".to_owned());
        for entry in remote {
            let conn = if entry.peer.connected {
                "connected"
            } else {
                "disconnected"
            };
            let path = if entry.peer.direct {
                "direct"
            } else {
                "relayed"
            };
            if let Some(err) = &entry.error {
                lines.push(format!(
                    "  {} [{conn}, {path}]: error ({err})",
                    entry.peer.alias
                ));
            } else if entry.names.is_empty() {
                lines.push(format!(
                    "  {} [{conn}, {path}]: no terminals",
                    entry.peer.alias
                ));
            } else {
                for name in &entry.names {
                    let target = WorkspaceTarget::remote(&entry.peer.alias, name);
                    let shown = if current == Some(&target) {
                        " (shown)"
                    } else {
                        ""
                    };
                    lines.push(format!(
                        "  {}:{name} [{conn}, {path}]{shown}",
                        entry.peer.alias
                    ));
                }
            }
        }
    }
    lines.join("\n")
}

fn poll_discovery(
    home: Option<Res<RigHome>>,
    active: Res<ActiveWorkspace>,
    mut discovery: ResMut<DiscoveryState>,
    mut notices: MessageWriter<Notice>,
) {
    let Some(rx) = discovery.in_flight.as_ref() else {
        return;
    };
    let result = match rx.try_recv() {
        Ok(res) => res,
        Err(crossbeam_channel::TryRecvError::Empty) => return,
        Err(crossbeam_channel::TryRecvError::Disconnected) => {
            discovery.in_flight = None;
            return;
        }
    };
    discovery.in_flight = None;
    if result.error.is_none() {
        discovery.remote = result.peers.clone();
    }
    if !discovery.pending_list_notices.is_empty() {
        let rig_home = rig_home_root(home.as_deref());
        let local = list_local_workspaces(&rig_home);
        let text = format_listing(
            &local,
            &result.peers,
            result.error.as_deref(),
            active.target(),
        );
        for agent in discovery.pending_list_notices.drain(..) {
            notices.write(Notice::info(agent, text.clone()));
        }
    }
}

/// Intercepts keys and pastes while a workspace is shown, keeping the reserved
/// prefix chord local and forwarding double-prefix once.
fn workspace_keys(
    mut events: ResMut<PendingInput>,
    mut active: ResMut<ActiveWorkspace>,
    prefix: Res<WorkspacePrefix>,
    input_context: Res<InputContext>,
    overlays: Query<&TuiPanel, Without<WorkspacePane>>,
    mut redraw: MessageWriter<RequestRedraw>,
) {
    if !active.is_shown() {
        active.prefix_pending = false;
        return;
    }
    if input_context.picking().is_some() || input_context.answering().is_some() {
        return;
    }
    let Some(first) = events.0.first().cloned() else {
        return;
    };
    let has_overlay = overlays.iter().any(|panel| {
        matches!(
            panel.placement,
            Placement::Corner { .. } | Placement::Over { .. }
        )
    });
    let modes = active
        .emulator
        .as_ref()
        .map(TerminalEmulator::input_modes)
        .unwrap_or_default();

    match first {
        KeyInput::Event(Event::Key(key)) => {
            if key.kind == KeyEventKind::Release {
                events.0.remove(0);
                return;
            }
            let is_prefix = prefix.0.is_some_and(|p| KeyPress::of(&key) == p);
            if has_overlay {
                // If an overlay (such as a multiplexer corner menu) already handled
                // double-prefix by closing itself and leaving the prefix event in
                // PendingInput, forward that one prefix key to the remote.
                if is_prefix {
                    events.0.remove(0);
                    active.prefix_pending = false;
                    if let Some(bytes) = encode_key(&key, modes)
                        && let Some(session) = active.session.as_ref()
                    {
                        session.send_input(bytes);
                    }
                    redraw.write(RequestRedraw);
                }
                return;
            }
            if active.prefix_pending {
                active.prefix_pending = false;
                if is_prefix {
                    events.0.remove(0);
                    if let Some(bytes) = encode_key(&key, modes)
                        && let Some(session) = active.session.as_ref()
                    {
                        session.send_input(bytes);
                    }
                    redraw.write(RequestRedraw);
                }
                // Any non-prefix key immediately following the prefix reaches the local Rig.
                return;
            }
            if is_prefix {
                active.prefix_pending = true;
                return;
            }
            events.0.remove(0);
            if let Some(bytes) = encode_key(&key, modes)
                && let Some(session) = active.session.as_ref()
            {
                session.send_input(bytes);
            }
        }
        KeyInput::Event(Event::Paste(text)) => {
            if has_overlay {
                return;
            }
            active.prefix_pending = false;
            events.0.remove(0);
            let bytes = encode_paste(&text, modes.bracketed_paste);
            if let Some(session) = active.session.as_ref() {
                session.send_input(bytes);
            }
        }
        _ => {}
    }
}

fn backoff_for(attempt: u32) -> Duration {
    let shift = attempt.min(5);
    let factor = 1u32.checked_shl(shift).unwrap_or(32);
    INITIAL_BACKOFF.saturating_mul(factor).min(MAX_BACKOFF)
}

fn initial_dimensions(
    active: &ActiveWorkspace,
    test_screen: Option<&TuiTestScreen>,
    terminal_size: Option<&TerminalSize>,
    frame: Option<&TuiFrame>,
) -> Option<(u16, u16)> {
    if active.panel_size.0 > 0 && active.panel_size.1 > 0 {
        return Some(active.panel_size);
    }
    if let Some(test) = test_screen {
        let size = test.size();
        if size.width > 0 && size.height > 0 {
            return Some((size.width, size.height));
        }
    }
    if let Some(size) = terminal_size
        && size.0.width > 0
        && size.0.height > 0
    {
        return Some((size.0.width, size.0.height));
    }
    if let Some(frame) = frame
        && frame.screen.width > 0
        && frame.screen.height > 0
    {
        return Some((frame.screen.width, frame.screen.height));
    }
    None
}

/// Drains background session events, updates the terminal emulator, and drives
/// reconnect backoff without blocking.
fn poll_workspace(
    home: Option<Res<RigHome>>,
    wake: Option<Res<Wake>>,
    shown: Option<Res<ShownAgent>>,
    test_screen: Option<Res<TuiTestScreen>>,
    terminal_size: Option<Res<TerminalSize>>,
    frame: Option<Res<TuiFrame>>,
    mut active: ResMut<ActiveWorkspace>,
    mut notices: MessageWriter<Notice>,
    mut redraw: MessageWriter<RequestRedraw>,
    alarms: Query<Entity, With<ReconnectAlarm>>,
    mut commands: Commands,
) {
    let agent = shown.and_then(|s| s.0);
    let events = active
        .session
        .as_ref()
        .map(WorkspaceSession::drain_events)
        .unwrap_or_default();

    let mut needs_redraw = false;
    let mut returned_local = false;

    for event in events {
        match event {
            SessionEvent::Connected { direct } => {
                active.connected = true;
                active.direct = direct;
                active.status = None;
                active.retry_attempt = 0;
                active.retry_at = None;
                for alarm in &alarms {
                    commands.entity(alarm).despawn();
                }
                needs_redraw = true;
            }
            SessionEvent::Output(bytes) => {
                let (cols, rows) = active.panel_size;
                let emu = active
                    .emulator
                    .get_or_insert_with(|| TerminalEmulator::new(cols.max(1), rows.max(1)));
                emu.process(&bytes);
                needs_redraw = true;
            }
            SessionEvent::Exited(code) => {
                let name = active
                    .target()
                    .map(ToString::to_string)
                    .unwrap_or_else(|| "workspace".to_owned());
                let msg = format!("Workspace `{name}` exited with status {code}.");
                if code == 0 {
                    notices.write(Notice::info(agent, msg));
                } else {
                    notices.write(Notice::error(agent, msg));
                }
                active.show_local();
                returned_local = true;
                needs_redraw = true;
                break;
            }
            SessionEvent::OpenError(err) => {
                let name = active
                    .target()
                    .map(ToString::to_string)
                    .unwrap_or_else(|| "workspace".to_owned());
                notices.write(Notice::error(
                    agent,
                    format!("Could not open workspace `{name}`: {err}"),
                ));
                active.show_local();
                returned_local = true;
                needs_redraw = true;
                break;
            }
            SessionEvent::Disconnected(reason) => {
                active.session = None;
                active.connected = false;
                let delay = backoff_for(active.retry_attempt);
                active.retry_attempt = active.retry_attempt.saturating_add(1);
                let retry_at = SystemTime::now() + delay;
                active.retry_at = Some(retry_at);
                let target = active
                    .target()
                    .map(ToString::to_string)
                    .unwrap_or_else(|| "workspace".to_owned());
                let secs = delay.as_secs_f32();
                active.status = Some(format!(
                    "Disconnected from {target}: {reason}. Retrying in {secs:.2}s..."
                ));
                for alarm in &alarms {
                    commands.entity(alarm).despawn();
                }
                commands.spawn((ReconnectAlarm, WakeAt(retry_at)));
                needs_redraw = true;
                break;
            }
        }
    }

    if returned_local || !active.is_shown() {
        for alarm in &alarms {
            commands.entity(alarm).despawn();
        }
    } else if active.session.is_none()
        && let Some(retry_at) = active.retry_at
        && SystemTime::now() >= retry_at
        && let Some(target) = active.target.clone()
        && let Some((cols, rows)) = initial_dimensions(
            &active,
            test_screen.as_deref(),
            terminal_size.as_deref(),
            frame.as_deref(),
        )
    {
        active.retry_at = None;
        active.status = Some(format!("Reconnecting to {target}..."));
        let rig_home = rig_home_root(home.as_deref());
        let wake = wake.map(|w| w.clone()).unwrap_or_default();
        active.emulator = Some(TerminalEmulator::new(cols, rows));
        active.session = Some(WorkspaceSession::connect(
            rig_home, target, cols, rows, wake,
        ));
        for alarm in &alarms {
            commands.entity(alarm).despawn();
        }
        needs_redraw = true;
    }

    if needs_redraw {
        redraw.write(RequestRedraw);
    }
}

/// Spawns or despawns the [`Placement::Cover`] panel and coordinates [`KeyFocus`].
fn place_workspace_panel(
    active: Res<ActiveWorkspace>,
    panels: Query<(Entity, &WorkspacePane)>,
    mut focus: ResMut<KeyFocus>,
    mut commands: Commands,
) {
    let existing = panels.iter().next();
    match (active.target(), existing) {
        (Some(target), None) => {
            let entity = commands
                .spawn((
                    Name::new("tui:workspace"),
                    WorkspacePane {
                        target: target.clone(),
                    },
                    TuiPanel::new(Placement::Cover),
                ))
                .id();
            focus.0 = Some(entity);
        }
        (Some(target), Some((entity, pane))) => {
            if &pane.target != target {
                commands.entity(entity).insert(WorkspacePane {
                    target: target.clone(),
                });
            }
            if focus.0 != Some(entity) {
                focus.0 = Some(entity);
            }
        }
        (None, Some((entity, _))) => {
            if focus.0 == Some(entity) {
                focus.0 = None;
            }
            commands.entity(entity).despawn();
        }
        (None, None) => {}
    }
}

/// Starts the initial connection at the exact laid-out panel size, propagates
/// panel resizes to the holder and emulator, and draws the emulated screen (or
/// connection status message) into the panel's canvas.
fn draw_workspace_panel(
    home: Option<Res<RigHome>>,
    wake: Option<Res<Wake>>,
    theme: Option<Res<Theme>>,
    mut active: ResMut<ActiveWorkspace>,
    mut panels: Query<&mut PanelCanvas, With<WorkspacePane>>,
) {
    let Some(target) = active.target.clone() else {
        return;
    };
    let Some(mut canvas) = panels.iter_mut().next() else {
        return;
    };
    let area = canvas.area();
    if area.width == 0 || area.height == 0 {
        return;
    }

    // Start the first connection once the real Cover area is known so the very
    // first frame sent to the holder has the exact panel dimensions.
    if active.session.is_none() && active.retry_at.is_none() {
        active.panel_size = (area.width, area.height);
        active.emulator = Some(TerminalEmulator::new(area.width, area.height));
        let rig_home = rig_home_root(home.as_deref());
        let wake = wake.map(|w| w.clone()).unwrap_or_default();
        active.session = Some(WorkspaceSession::connect(
            rig_home,
            target.clone(),
            area.width,
            area.height,
            wake,
        ));
    } else if active.panel_size != (area.width, area.height) {
        active.panel_size = (area.width, area.height);
        if let Some(emu) = active.emulator.as_mut() {
            emu.resize(area.width, area.height);
        }
        if let Some(session) = active.session.as_ref() {
            session.send_resize(area.width, area.height);
        }
    }

    let buf = canvas.buffer_mut();
    if let Some(emu) = active.emulator.as_ref()
        && active.connected
    {
        emu.render(area, buf);
        return;
    }

    // While connecting or disconnected, draw any last screen beneath a plain
    // top-line banner (or a clean message when nothing was received yet).
    if let Some(emu) = active.emulator.as_ref() {
        emu.render(area, buf);
    }
    if let Some(status) = active.status.as_deref() {
        let banner_area = Rect::new(area.x, area.y, area.width, 1);
        let style = theme
            .as_deref()
            .map_or(Style::new().add_modifier(Modifier::REVERSED), |t| {
                Style::new()
                    .bg(t.panel_surface)
                    .add_modifier(Modifier::BOLD)
            });
        buf.set_style(banner_area, style);
        buf.set_line(
            area.x,
            area.y,
            &Line::styled(format!(" {status}"), style),
            area.width,
        );
    }
}
