//! View and drive another Rig process held in a pseudo-terminal inside the
//! local Rig's terminal UI.
//!
//! [`WorkspacesPlugin`] adds the `/workspace` slash command, a full-screen
//! terminal emulator pane placed with [`Placement::Cover`] above the
//! multiplexer's bar, and raw key/paste pass-through while a workspace is
//! shown. The local command menu owns its prefix; without a menu the
//! standalone prefix defaults to `ctrl+b`. Follow it with `w` to pick or
//! `W` to detach. Press twice to forward one copy.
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

use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, SystemTime};

use async_channel::Receiver;
use bevy_log::warn;
use rig_harness::clock::WakeAt;
use rig_harness::prelude::*;
use rig_tui::crossterm::event::{Event, KeyCode, KeyEventKind};
use rig_tui::ratatui::layout::Rect;
use rig_tui::ratatui::style::{Modifier, Style};
use rig_tui::ratatui::text::Line;
use rig_tui::ratatui::widgets::{Clear, Widget};
use rig_tui::{
    ForwardInput, InputContext, KeyFocus, KeyInput, KeyPress, PanelCanvas, PendingInput, Placement,
    RequestRedraw, Theme, TuiKeys, TuiPanel, TuiSystems,
};
use serde::Deserialize;

use crate::keys::{encode_key, encode_paste};
use crate::protocol::WorkspaceTarget;
use crate::screen::TerminalEmulator;
use crate::transport::{
    DiscoveryUpdate, RemotePeerWorkspaces, SessionEvent, WorkspaceSession, list_local_workspaces,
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
    /// Additional local prefix. Defaults to `ctrl+b` only without a command menu.
    pub prefix: Option<String>,
}

/// System set for [`WorkspacesPlugin`]'s key pass-through filter in
/// [`TuiKeys`] / [`ForwardInput`].
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WorkspaceInput;

/// Marker component on the workspace terminal panel entity while a workspace is
/// shown.
#[derive(Component, Clone, Debug, PartialEq, Eq)]
pub struct WorkspacePane {
    /// The workspace currently displayed in this panel.
    pub target: WorkspaceTarget,
}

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
    pane: Option<Workspace>,
    pending_cycle: Option<PendingCycle>,
}

struct Workspace {
    // One peer selection survives all transports opened for this pane.
    binding: Arc<OnceLock<String>>,
    target: WorkspaceTarget,
    terminal: TerminalEmulator,
    link: Link,
    delay: Duration,
    prefix_hint: Option<&'static str>,
    interrupted: bool,
    // Input integrity belongs to the selected workspace, not a single connection.
    refused: bool,
}

const NOT_SENT: &str =
    "Workspace input not sent. Check the remote terminal before reopening this workspace.";

const NO_TERMINALS: &str = "No held terminals. In another shell with the same RIG_HOME, run:
rig-hold start demo -- /bin/cat
Reopen /workspace pick. Stop the demo with rig-hold stop demo.";

enum Link {
    // No session until layout supplies the actual dimensions.
    Opening { status: String, take_focus: bool },
    // The opening banner lasts until the transport reports Connected.
    Stream(WorkspaceSession, Option<String>),
    Backoff(WakeAt, String),
}

impl Workspace {
    // The banner persists across reconnects; the transcript needs just one notice.
    fn refuse_input(&mut self, notices: &mut MessageWriter<Notice>) {
        if !self.refused {
            self.refused = true;
            notices.write(Notice::error(None, NOT_SENT));
        }
    }

    fn session(&self) -> Option<&WorkspaceSession> {
        match &self.link {
            Link::Stream(session, _) => Some(session),
            _ => None,
        }
    }

    fn status(&self) -> Option<&str> {
        if self.prefix_hint.is_some() {
            return self.prefix_hint;
        }
        if self.refused {
            return Some(NOT_SENT);
        }
        match &self.link {
            Link::Opening { status, .. } | Link::Backoff(_, status) => Some(status),
            Link::Stream(_, connecting) => connecting.as_deref(),
        }
    }
}

impl ActiveWorkspace {
    /// The workspace currently shown, or `None` when viewing the local Rig.
    pub fn target(&self) -> Option<&WorkspaceTarget> {
        self.pane.as_ref().map(|pane| &pane.target)
    }

    /// Whether a remote or held workspace is currently shown on screen.
    pub fn is_shown(&self) -> bool {
        self.pane.is_some()
    }

    /// Whether the active workspace connection is currently open.
    pub fn is_connected(&self) -> bool {
        matches!(
            self.pane.as_ref().map(|p| &p.link),
            Some(Link::Stream(_, None))
        )
    }

    /// Connection status or a latched input refusal, if any.
    pub fn status(&self) -> Option<&str> {
        self.pane.as_ref()?.status()
    }

    /// Switches the active view to `target`, closing any prior connection.
    pub fn show(&mut self, target: WorkspaceTarget) {
        self.select(target, []);
    }

    fn select<'a>(
        &mut self,
        target: WorkspaceTarget,
        peers: impl IntoIterator<Item = &'a RemotePeerWorkspaces>,
    ) {
        let binding = self
            .pane
            .as_ref()
            .filter(|shown| target.peer().is_some() && shown.target.peer() == target.peer())
            .map(|shown| shown.binding.clone())
            .unwrap_or_default();
        if let Some(peer) = peers
            .into_iter()
            .find(|entry| Some(entry.peer.alias.as_str()) == target.peer())
        {
            let _ = binding.set(peer.peer.id.clone());
        }
        self.pending_cycle = None;
        self.pane = Some(Workspace {
            binding,
            link: Link::Opening {
                status: format!("Connecting to {target}..."),
                take_focus: true,
            },
            target,
            terminal: TerminalEmulator::new(1, 1),
            delay: INITIAL_BACKOFF,
            prefix_hint: None,
            interrupted: false,
            refused: false,
        });
    }

    /// Returns to the local Rig, cancelling any connection or pending navigation.
    pub fn show_local(&mut self) {
        *self = Self::default();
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

#[derive(Clone, Copy)]
struct PendingCycle {
    agent: Entity,
    forward: bool,
}

/// The same picker is refilled when remote discovery finishes. Dismissing
/// it destroys the recipient, so a late reply cannot reopen the menu.
#[derive(Component)]
struct WorkspaceList(Option<WorkspaceTarget>);

fn dismiss_list(lists: &Query<(Entity, &WorkspaceList)>, commands: &mut Commands) {
    if !lists.is_empty() {
        for (entity, _) in lists {
            commands.entity(entity).try_despawn();
        }
        commands.queue(rig_tui::refresh_input);
    }
}

/// Cached remote peers and in-flight discovery requests from `control.sock`.
#[derive(Resource, Default)]
struct DiscoveryState {
    remote: Vec<RemotePeerWorkspaces>,
    in_flight: Option<Scan>,
}

// A picker can show arrivals immediately. Only completed, sorted passes drive cycling.
struct Scan {
    notices: Vec<Entity>,
    updates: Receiver<DiscoveryUpdate>,
    arrivals: Vec<RemotePeerWorkspaces>,
}

impl Scan {
    // Never present a different endpoint under the alias of the visible
    // terminal. A fresh local selection may resolve the alias again.
    fn check_binding(&mut self, active: &ActiveWorkspace, from: usize) {
        if let Some(pane) = &active.pane
            && let Some(alias) = pane.target.peer()
            && let Some(entry) = self
                .arrivals
                .iter_mut()
                .skip(from)
                .find(|entry| entry.peer.alias == alias)
        {
            let bound = pane.binding.get_or_init(|| entry.peer.id.clone());
            if bound != &entry.peer.id {
                // Remember the rejected address as unavailable, not as a new pin.
                entry.peer.id.clone_from(bound);
                entry.peer.connected = false;
                entry.peer.direct = false;
                entry.names.clear();
                entry.error =
                    Some("peer identity changed; return to local Rig and list again".into());
            }
        }
    }
}

impl DiscoveryState {
    // A failed refresh invalidates availability, not the identities we've seen.
    fn offline(&mut self) {
        for entry in &mut self.remote {
            entry.names.clear();
            entry.peer.connected = false;
            entry.peer.direct = false;
        }
    }

    // A picker may have opened a terminal before its scan replaced the cache.
    // Its neighbors must come from the same peer, not a previous alias owner.
    fn has_neighbors(&self, active: &ActiveWorkspace, local: &[String]) -> bool {
        if let Some(pane) = &active.pane
            && let Some(alias) = pane.target.peer()
        {
            return self.remote.iter().any(|entry| {
                entry.peer.alias == alias
                    && pane.binding.get() == Some(&entry.peer.id)
                    && entry.names.iter().any(|name| name == pane.target.name())
            });
        }
        !local.is_empty() || self.remote.iter().any(|p| !p.names.is_empty())
    }

    fn arrivals(&self) -> &[RemotePeerWorkspaces] {
        self.in_flight.as_ref().map_or(&[], |scan| &scan.arrivals)
    }

    fn scan(&mut self, rig_home: &Path, wake: Option<&Wake>) -> Option<&mut Scan> {
        if !protocol::control_socket_path(rig_home).exists() {
            self.offline();
            return None;
        }
        Some(self.in_flight.get_or_insert_with(|| Scan {
            updates: transport::discover(
                rig_home.to_path_buf(),
                wake.cloned().unwrap_or_default(),
                Some,
            ),
            arrivals: Vec::new(),
            notices: Vec::new(),
        }))
    }
}

/// Plugin that adds held-terminal workspace viewing and `/workspace` commands.
#[derive(Default)]
pub struct WorkspacesPlugin;

impl Plugin for WorkspacesPlugin {
    fn build(&self, app: &mut App) {
        app.ensure_plugin(rig_harness::pick::PickPlugin)
            .add_setting::<WorkspaceSettings>("workspaces")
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
                "List or view held terminal workspaces: /workspace [pick | show [PEER:]NAME | local | next | prev]",
                workspace_command,
            )
            .add_observer(return_to_agent)
            .add_systems(Startup, load_prefix_setting)
            // A public show or menu switch may precede the next key in a
            // batch. Assign the cover its focus before dispatch, not on draw.
            .add_systems(
                TuiKeys,
                (cancel_pending_cycle, place_workspace_panel).in_set(rig_tui::PrepareInput),
            )
            .add_systems(
                TuiKeys,
                workspace_keys
                    .in_set(WorkspaceInput)
                    .in_set(ForwardInput),
            )
            .add_systems(
                PostUpdate,
                (
                    (poll_discovery, poll_workspace, place_workspace_panel.in_set(rig_tui::PrepareInput))
                        .chain()
                        .in_set(TuiSystems::Prepare),
                    draw_workspace_panel.in_set(TuiSystems::Draw),
                ),
            );
    }
}

// A delayed discovery result must never redirect an editor mid-draft.
fn cancel_pending_cycle(input: Res<PendingInput>, mut active: ResMut<ActiveWorkspace>) {
    if active.pending_cycle.is_some()
        && input.0.iter().any(|event| match event {
            KeyInput::Event(Event::Key(key)) => key.kind != KeyEventKind::Release,
            KeyInput::Event(Event::Paste(_)) | KeyInput::Action(_) => true,
            _ => false,
        })
    {
        active.pending_cycle = None;
    }
}

fn return_to_agent(
    event: On<rig_tui::ShowAgent>,
    lists: Query<(Entity, &WorkspaceList)>,
    mut commands: Commands,
    agents: Query<(), With<Agent>>,
    panes: Query<(), With<WorkspacePane>>,
    mut focus: ResMut<KeyFocus>,
    mut active: ResMut<ActiveWorkspace>,
) {
    if agents.contains(event.entity) {
        dismiss_list(&lists, &mut commands);
        active.show_local();
        // A paste can arrive before the panel is removed in PostUpdate.
        if focus.0.is_some_and(|entity| panes.contains(entity)) {
            focus.0 = None;
        }
    }
}

fn shortcut(key: KeyPress) -> Option<&'static str> {
    if !key.modifiers.is_empty() {
        return None;
    }
    match key.code {
        KeyCode::Char('w') => Some("workspace pick"),
        KeyCode::Char('W') => Some("workspace local"),
        _ => None,
    }
}

fn load_prefix_setting(
    menu: Option<Res<rig_tui::CommandPrefix>>,
    settings: Option<Res<WorkspaceSettings>>,
    mut prefix: ResMut<WorkspacePrefix>,
    mut notices: MessageWriter<Notice>,
) {
    // A command menu already handles both presses. Only reserve a second
    // prefix if configured explicitly, never reinterpreting its literal key.
    let fallback = menu.is_none().then_some(KeyPress::ctrl('b'));
    prefix.0 = match settings.as_deref().and_then(|s| s.prefix.as_deref()) {
        None => fallback,
        Some("") => None,
        Some(raw) => match raw.parse::<KeyPress>().and_then(|key| {
            if shortcut(key).is_some() {
                Err("reserved for workspace list and return".to_owned())
            } else {
                Ok(key)
            }
        }) {
            Ok(key) => Some(key),
            Err(why) => {
                warn!("workspaces.prefix `{raw}`: {why}");
                notices.write(Notice::error(
                    None,
                    format!("workspaces.prefix `{raw}`: {why}"),
                ));
                fallback
            }
        },
    };
    if menu.is_some_and(|owner| owner.0 == prefix.0) {
        prefix.0 = None;
    }
}

fn rig_home_root(home: Option<&RigHome>) -> std::path::PathBuf {
    home.map_or_else(
        || RigHome::default().0.root().to_path_buf(),
        |h| h.0.root().to_path_buf(),
    )
}

/// Handles `/workspace [pick | show [PEER:]NAME | local | next | prev]`.
fn workspace_command(
    In(args): In<CommandArgs>,
    lists: Query<(Entity, &WorkspaceList)>,
    covers: Query<&PanelCanvas, With<WorkspacePane>>,
    mut commands: Commands,
    home: Option<Res<RigHome>>,
    wake: Option<Res<Wake>>,
    mut active: ResMut<ActiveWorkspace>,
    mut discovery: ResMut<DiscoveryState>,
    mut notices: MessageWriter<Notice>,
    mut redraw: MessageWriter<RequestRedraw>,
) {
    let rig_home = rig_home_root(home.as_deref());
    let trimmed = args.args.trim();
    if matches!(trimmed, "" | "pick") {
        if !lists.is_empty() {
            return;
        }
        let scan = discovery.scan(&rig_home, wake.as_deref());
        // A headless front can select a target without ever drawing a cover.
        let covered = active.is_shown() && covers.iter().any(|canvas| !canvas.area().is_empty());
        if trimmed == "pick" || covered {
            active.pending_cycle = None;
            let local = list_local_workspaces(&rig_home);
            let mut picker = Picker::new("Workspaces").for_agent(args.agent);
            let mut here = PickItem::new("local Rig", "workspace local");
            if !active.is_shown() {
                here = here.detail("shown");
            }
            picker.items.push(here);
            if scan.is_some() {
                picker.body = "Looking for remote terminals…".into();
            }
            if let Some(scan) = &mut discovery.in_flight {
                scan.check_binding(&active, 0);
            }
            append_targets(&mut picker, &local, discovery.arrivals(), active.target());
            commands.spawn((picker, WorkspaceList(active.target().cloned())));
            // The rest of this input batch belongs to the picker, not the shell.
            commands.queue(rig_tui::refresh_input);
        } else if let Some(scan) = scan {
            scan.notices.push(args.agent);
        } else {
            let local = list_local_workspaces(&rig_home);
            let text = format_listing(&local, &[], None, active.target());
            notices.write(Notice::info(args.agent, text));
        }
        return;
    }

    let mut parts = trimmed.split_whitespace();
    let sub = parts.next().unwrap_or_default();
    let target = match (sub, parts.next(), parts.next()) {
        ("show", Some(spec), None) => match spec.parse::<WorkspaceTarget>() {
            Ok(target) => Some(target),
            Err(err) => {
                notices.write(Notice::error(args.agent, err.to_string()));
                return;
            }
        },
        ("local" | "next" | "prev", None, _) => None,
        _ => {
            notices.write(Notice::error(args.agent, format!(
                "invalid `/workspace {trimmed}`: use `/workspace [pick | show [PEER:]NAME | local | next | prev]`"
            )));
            return;
        }
    };
    dismiss_list(&lists, &mut commands);
    active.pending_cycle = None;
    if let Some(target) = target {
        active.select(target, discovery.arrivals().iter().chain(&discovery.remote));
    } else if sub == "local" {
        active.show_local();
    } else {
        let forward = sub == "next";
        let local = list_local_workspaces(&rig_home);
        let loading = discovery.scan(&rig_home, wake.as_deref()).is_some();
        if loading && !discovery.has_neighbors(&active, &local) {
            active.pending_cycle = Some(PendingCycle {
                agent: args.agent,
                forward,
            });
            return;
        }
        if !step_cycle(&local, &discovery.remote, &mut active, forward) {
            notices.write(Notice::info(args.agent, "No workspaces available."));
            return;
        }
    }
    redraw.write(RequestRedraw);
}

// The local Rig is the boundary on both ends of this ordered list.
fn targets<'a>(
    local: &'a [String],
    remote: &'a [RemotePeerWorkspaces],
) -> impl DoubleEndedIterator<Item = WorkspaceTarget> + 'a {
    local
        .iter()
        .map(WorkspaceTarget::local)
        .chain(remote.iter().flat_map(|entry| {
            entry
                .names
                .iter()
                .map(|name| WorkspaceTarget::remote(&entry.peer.alias, name))
        }))
}

fn step_cycle(
    local: &[String],
    remote: &[RemotePeerWorkspaces],
    active: &mut ActiveWorkspace,
    forward: bool,
) -> bool {
    let mut choices = targets(local, remote);
    let next = if forward {
        if let Some(current) = active.target() {
            choices.find(|target| target == current);
        }
        choices.next()
    } else {
        if let Some(current) = active.target() {
            choices.rfind(|target| target == current);
        }
        choices.next_back()
    };
    match next {
        Some(target) => active.select(target, remote),
        None if active.is_shown() => active.show_local(),
        None => return false,
    }
    true
}

fn append_targets(
    picker: &mut Picker,
    local: &[String],
    remote: &[RemotePeerWorkspaces],
    current: Option<&WorkspaceTarget>,
) {
    picker.items.extend(targets(local, remote).map(|target| {
        let mut item = PickItem::new(target.to_string(), format!("workspace show {target}"));
        if Some(&target) == current {
            item = item.detail("shown");
        }
        item
    }));
    if picker.items.len() == 1 && picker.body.is_empty() {
        picker.body = NO_TERMINALS.into();
    }
}

fn format_listing(
    local: &[String],
    remote: &[RemotePeerWorkspaces],
    control_error: Option<&str>,
    current: Option<&WorkspaceTarget>,
) -> String {
    let shown = |target: Option<&WorkspaceTarget>| if target == current { " (shown)" } else { "" };
    let mut lines = vec![format!("local Rig{}", shown(None))];

    if local.is_empty() {
        lines.push("Local workspaces: none".to_owned());
    } else {
        lines.push("Local workspaces:".to_owned());
        for name in local {
            let target = WorkspaceTarget::local(name);
            lines.push(format!("  {name}{}", shown(Some(&target))));
        }
    }

    if let Some(err) = control_error {
        lines.push(format!("Remote peers: unavailable ({err})"));
    } else if remote.is_empty() {
        lines.push("Remote peers: none".to_owned());
    } else {
        lines.push("Remote peers:".to_owned());
        for entry in remote {
            let status = match (entry.peer.connected, entry.peer.direct) {
                (false, _) => "disconnected",
                (true, true) => "connected, direct",
                (true, false) => "connected, relayed",
            };
            if let Some(err) = &entry.error {
                lines.push(format!("  {} [{status}]: error ({err})", entry.peer.alias));
            } else if entry.names.is_empty() {
                lines.push(format!("  {} [{status}]: no terminals", entry.peer.alias));
            } else {
                for name in &entry.names {
                    let target = WorkspaceTarget::remote(&entry.peer.alias, name);
                    lines.push(format!("  {target} [{status}]{}", shown(Some(&target))));
                }
            }
        }
    }
    if local.is_empty() && remote.is_empty() && control_error.is_none() {
        lines.push(NO_TERMINALS.into());
    }
    lines.join("\n")
}

fn poll_discovery(
    mut lists: Query<&mut Picker, With<WorkspaceList>>,
    mut commands: Commands,
    home: Option<Res<RigHome>>,
    mut active: ResMut<ActiveWorkspace>,
    mut discovery: ResMut<DiscoveryState>,
    mut notices: MessageWriter<Notice>,
    mut redraw: MessageWriter<RequestRedraw>,
) {
    let Some(scan) = &mut discovery.in_flight else {
        return;
    };
    let before = scan.arrivals.len();
    let done = loop {
        if scan.arrivals.len() - before == transport::DISCOVERY_WINDOW {
            break None;
        }
        match scan.updates.try_recv() {
            Ok(DiscoveryUpdate::Peer(peer)) => scan.arrivals.push(peer),
            Ok(DiscoveryUpdate::Done(error)) => break Some(error),
            Err(async_channel::TryRecvError::Empty) => break None,
            Err(async_channel::TryRecvError::Closed) => {
                break Some(Some("Remote discovery stopped".into()));
            }
        }
    };
    scan.check_binding(&active, if done.is_some() { 0 } else { before });
    let fresh = scan.arrivals.split_at(before).1;
    if done.is_none() && fresh.iter().all(|peer| peer.names.is_empty()) {
        return;
    }
    for mut picker in &mut lists {
        // Keep the initial local rows, even if a terminal disappeared. Replacing
        // them by index could turn Enter into a selection of a different host.
        if let Some(error) = &done {
            picker.body = error
                .iter()
                .cloned()
                .chain(scan.arrivals.iter().filter_map(|entry| {
                    entry
                        .error
                        .as_ref()
                        .map(|error| format!("{}: {error}", entry.peer.alias))
                }))
                .collect::<Vec<_>>()
                .join("\n");
        }
        append_targets(&mut picker, &[], fresh, active.target());
        commands.queue(rig_tui::refresh_input);
    }
    let Some(error) = done else { return };
    let mut peers = std::mem::take(&mut scan.arrivals);
    let waiting = std::mem::take(&mut scan.notices);
    discovery.in_flight = None;
    if error.is_some() {
        // Retain early picker pins ahead of older aliases, but no stale names.
        peers.append(&mut discovery.remote);
    }
    peers.sort_by(|a, b| a.peer.alias.cmp(&b.peer.alias));
    discovery.remote = peers;
    if error.is_some() {
        discovery
            .remote
            .dedup_by(|a, b| a.peer.alias == b.peer.alias);
        discovery.offline();
    }
    if waiting.is_empty() && active.pending_cycle.is_none() {
        return;
    }
    let local = list_local_workspaces(&rig_home_root(home.as_deref()));
    if !waiting.is_empty() {
        let text = format_listing(&local, &discovery.remote, error.as_deref(), active.target());
        for agent in waiting {
            notices.write(Notice::info(agent, text.clone()));
        }
    }
    if let Some(pending) = active.pending_cycle.take() {
        if step_cycle(&local, &discovery.remote, &mut active, pending.forward) {
            redraw.write(RequestRedraw);
        } else if let Some(err) = error.as_deref() {
            notices.write(Notice::error(
                pending.agent,
                format!("No workspaces available (remote peers unavailable: {err})."),
            ));
        } else {
            notices.write(Notice::info(pending.agent, "No workspaces available."));
        }
    }
}

// Don't allocate a second copy of text that could never fit even an empty queue.
fn bounded_paste(text: &str, bracketed: bool, limit: usize) -> Option<Vec<u8>> {
    let markers = if bracketed { keys::PASTE_OVERHEAD } else { 0 };
    (text.len().saturating_add(markers) <= limit).then(|| encode_paste(text, bracketed))
}

/// Intercepts keys and pastes while a workspace is shown, keeping the reserved
/// prefix chord local and forwarding double-prefix once.
fn workspace_keys(
    mut events: ResMut<PendingInput>,
    mut notices: MessageWriter<Notice>,
    mut active: ResMut<ActiveWorkspace>,
    prefix: Res<WorkspacePrefix>,
    menu: Option<Res<rig_tui::CommandPrefix>>,
    shown: Res<ShownAgent>,
    mut commands: Commands,
    input_context: Res<InputContext>,
    mut focus: ResMut<KeyFocus>,
    panes: Query<(), With<WorkspacePane>>,
    mut redraw: MessageWriter<RequestRedraw>,
) {
    let Some(active) = active.pane.as_mut() else {
        // Local input can follow the switch in the same batch, before the
        // cover is removed at draw time. Only give up our own focus.
        if focus.0.is_some_and(|panel| panes.contains(panel)) {
            focus.0 = None;
        }
        return;
    };
    if input_context.picking().is_some()
        || input_context.answering().is_some()
        || focus.0.is_some_and(|panel| !panes.contains(panel))
        || events.0.is_empty()
    {
        active.prefix_hint = None;
        return;
    }
    let modes = active.terminal.input_modes();

    events.0.retain(|item| {
        let bytes = match item {
            KeyInput::Event(Event::Key(key)) => {
                let is_prefix = prefix.0.is_some_and(|p| KeyPress::of(key) == p);
                if key.kind == KeyEventKind::Release {
                    return true;
                }
                if is_prefix && key.kind == KeyEventKind::Repeat {
                    return false;
                }
                if active.prefix_hint.take().is_some() {
                    redraw.write(RequestRedraw);
                    if !is_prefix {
                        // A standalone viewer must be escapable without rig-voice.
                        let Some(command) = shortcut(KeyPress::of(key)) else {
                            return true;
                        };
                        commands.queue(rig_tui::cancel_key_sequence);
                        if let Some(agent) = shown.0 {
                            commands
                                .queue(rig_harness::rig_ecs::commands::run_chosen(agent, command));
                        }
                        return false;
                    }
                    commands.queue(rig_tui::cancel_key_sequence);
                } else if is_prefix {
                    active.prefix_hint =
                        Some(match menu.as_ref().and_then(|p| p.0).and_then(shortcut) {
                            Some("workspace local") => {
                                "Workspace: w list · repeat prefix to send it"
                            }
                            Some(_) => "Workspace: W return · repeat prefix to send it",
                            None => "Workspace: w list · W return · repeat prefix to send it",
                        });
                    redraw.write(RequestRedraw);
                    return true;
                }
                if active.refused {
                    return false;
                }
                let Some(bytes) = encode_key(key, modes) else {
                    return false;
                };
                Some(bytes)
            }
            KeyInput::Event(Event::Paste(text)) => {
                active.prefix_hint = None;
                if active.refused {
                    return false;
                }
                bounded_paste(text, modes.bracketed_paste, transport::INPUT_BYTES)
            }
            _ => return true,
        };
        if !bytes.is_some_and(|bytes| {
            bytes.is_empty()
                || active
                    .session()
                    .is_some_and(|session| session.send_input(bytes))
        }) {
            active.refuse_input(&mut notices);
            redraw.write(RequestRedraw);
        }
        false
    });
}

/// Disconnect keeps the last frame, but the next connection starts with a fresh terminal.
fn poll_workspace(
    shown: Option<Res<ShownAgent>>,
    mut active: ResMut<ActiveWorkspace>,
    mut notices: MessageWriter<Notice>,
    mut redraw: MessageWriter<RequestRedraw>,
) {
    let Some(pane) = active.pane.as_mut() else {
        return;
    };
    let agent = shown.and_then(|s| s.0);
    let target = &pane.target;
    let (session, connecting) = match &mut pane.link {
        Link::Backoff(at, _) if SystemTime::now() >= at.0 => {
            pane.link = Link::Opening {
                status: format!("Reconnecting to {target}..."),
                take_focus: false,
            };
            redraw.write(RequestRedraw);
            return;
        }
        Link::Stream(session, connecting) => (session, connecting),
        _ => return,
    };
    let events = session.drain_events();
    if !events.is_empty() {
        redraw.write(RequestRedraw);
    }
    for event in events {
        match event {
            SessionEvent::Connected { .. } => {
                *connecting = None;
                pane.delay = INITIAL_BACKOFF;
            }
            SessionEvent::Output(bytes) => pane.terminal.process(&bytes),
            SessionEvent::Exited(code) => {
                let msg = format!("Workspace `{target}` exited with status {code}.");
                notices.write(if code == 0 {
                    Notice::info(agent, msg)
                } else {
                    Notice::error(agent, msg)
                });
                active.show_local();
                break;
            }
            SessionEvent::OpenError(err) => {
                notices.write(Notice::error(
                    agent,
                    format!("Could not open workspace `{target}`: {err}"),
                ));
                active.show_local();
                break;
            }
            SessionEvent::Disconnected(reason) => {
                // Output is not replayed. Keep one warning even if a repaint
                // immediately replaces the reconnect banner.
                if connecting.is_none() && !pane.interrupted {
                    pane.interrupted = true;
                    notices.write(Notice::warn(
                        agent,
                        format!("Lost connection to {target}; output may be missing."),
                    ));
                }
                let unfinished = session.unfinished_input();
                let delay = pane.delay;
                pane.delay = (delay * 2).min(MAX_BACKOFF);
                let secs = delay.as_secs_f32();
                pane.link = Link::Backoff(
                    WakeAt::after(delay),
                    format!("Disconnected from {target}: {reason}. Retrying in {secs:.2}s..."),
                );
                if unfinished {
                    pane.refuse_input(&mut notices);
                }
                break;
            }
        }
    }
}

/// Spawns or despawns the [`Placement::Cover`] panel and coordinates [`KeyFocus`].
fn place_workspace_panel(
    mut active: ResMut<ActiveWorkspace>,
    questions: Query<&rig_tui::PickerInput>,
    lists: Query<(Entity, &WorkspaceList)>,
    panels: Query<(Entity, &WorkspacePane, &PanelCanvas, Option<&WakeAt>)>,
    others: Query<&TuiPanel, Without<WorkspacePane>>,
    mut focus: ResMut<KeyFocus>,
    mut commands: Commands,
) {
    // Only an explicit selection can take focus, and only on first placement.
    let entering = match active.pane.as_mut().map(|pane| &mut pane.link) {
        Some(Link::Opening { take_focus, .. }) => std::mem::take(take_focus),
        _ => false,
    };
    // Inline questions own the main editor, which a Cover would hide.
    if questions.iter().any(rig_tui::PickerInput::in_input) {
        active.show_local();
    } else if active.is_shown()
        && let Some(panel) = focus.0.and_then(|entity| others.get(entity).ok())
        && panel.placement.hidden_by_top_cover()
    {
        // Opening takes focus from an editor the cover will hide. A later
        // request to focus that editor must instead reveal it.
        if entering {
            focus.0 = None;
        } else {
            active.show_local();
        }
    }
    // A drag belongs to the terminal it started on. Give each replacement
    // its own surface, even on reconnect to the same name.
    let existing = panels
        .iter()
        .next()
        .and_then(|(entity, shown, canvas, alarm)| {
            if let Some(pane) = &active.pane
                && shown.target == pane.target
                && (!matches!(pane.link, Link::Opening { .. }) || canvas.area().is_empty())
            {
                return Some((entity, alarm));
            }
            if focus.0 == Some(entity) {
                focus.0 = None;
            }
            commands.entity(entity).despawn();
            None
        });
    if lists
        .iter()
        .any(|(_, list)| list.0.as_ref() != active.target())
    {
        dismiss_list(&lists, &mut commands);
    }
    let Some(pane) = active.pane.as_ref() else {
        return;
    };
    let (entity, alarm) = existing.unwrap_or_else(|| {
        let entity = commands
            .spawn((
                Name::new("tui:workspace"),
                WorkspacePane {
                    target: pane.target.clone(),
                },
                TuiPanel::new(Placement::Cover),
            ))
            .id();
        (entity, None)
    });
    if focus.0.is_none() {
        focus.0 = Some(entity);
    }
    // The pane owns the wake, so closing it cancels the retry too.
    if let Link::Backoff(at, _) = &pane.link {
        if alarm != Some(at) {
            commands.entity(entity).insert(*at);
        }
    } else if alarm.is_some() {
        commands
            .entity(entity)
            .remove::<(WakeAt, rig_harness::clock::Due)>();
    }
}

/// Starts the initial connection at the exact laid-out panel size, propagates
/// panel resizes to the holder and emulator, and draws the emulated screen (or
/// connection status message) into the panel's canvas.
fn draw_workspace_panel(
    home: Option<Res<RigHome>>,
    wake: Option<Res<Wake>>,
    theme: Option<Res<Theme>>,
    prefix: Res<WorkspacePrefix>,
    menu: Option<Res<rig_tui::CommandPrefix>>,
    mut active: ResMut<ActiveWorkspace>,
    mut panels: Query<&mut PanelCanvas, With<WorkspacePane>>,
) {
    let Some(pane) = active.pane.as_mut() else {
        return;
    };
    let Some(mut canvas) = panels.iter_mut().next() else {
        return;
    };
    let area = canvas.area();
    if area.width == 0 || area.height == 0 {
        return;
    }

    if let Link::Opening { status, .. } = &mut pane.link {
        pane.terminal = TerminalEmulator::new(area.width, area.height);
        let session = WorkspaceSession::connect_bound(
            rig_home_root(home.as_deref()),
            pane.target.clone(),
            area.width,
            area.height,
            wake.map(|w| w.clone()).unwrap_or_default(),
            pane.binding.clone(),
        );
        pane.link = Link::Stream(session, Some(std::mem::take(status)));
    } else if pane.terminal.resize(area.width, area.height)
        && let Some(session) = pane.session()
    {
        session.send_resize(area.width, area.height);
    }

    let buf = canvas.buffer_mut();
    pane.terminal.render(area, buf);
    let status = match pane.status() {
        Some(status) => format!(" {status}"),
        None if pane.terminal.has_output() => return,
        None => {
            let hint = match menu.and_then(|menu| menu.0).or(prefix.0) {
                Some(key) if shortcut(key).is_none() => format!("{key} W to detach"),
                Some(key) => format!("{key} opens the menu"),
                None => "Local prefix disabled".to_owned(),
            };
            if pane.interrupted {
                format!(
                    " Reconnected · output may be missing · {hint} · {}",
                    pane.target
                )
            } else {
                format!(" {hint} · Attached to {}", pane.target)
            }
        }
    };
    let banner_area = Rect::new(area.x, area.y, area.width, 1);
    let style = theme
        .as_deref()
        .map_or(Style::new().add_modifier(Modifier::REVERSED), |t| {
            Style::new()
                .bg(t.panel_surface)
                .add_modifier(Modifier::BOLD)
        });
    Clear.render(banner_area, buf);
    buf.set_style(banner_area, style);
    buf.set_line(area.x, area.y, &Line::styled(status, style), area.width);
}
