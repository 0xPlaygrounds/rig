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
//! use rig_workspaces::{WorkspacesPlugin, plugin::is_workspace_shown};
//!
//! let mut app = App::new();
//! app.add_plugins((rig_tui::TuiPlugin, WorkspacesPlugin));
//! assert!(!is_workspace_shown(app.world()));
//! ```

mod held;
pub mod keys;
pub mod protocol;
pub mod screen;
pub mod transport;

use std::time::{Duration, SystemTime};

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

use self::keys::{encode_key, encode_paste};
use self::protocol::WorkspaceTarget;
use self::screen::TerminalEmulator;
use self::transport::{SessionEvent, WorkspaceSession, list_local_workspaces};
use crate::WorkspacesPlugin;

#[cfg(test)]
mod tests;

/// Initial reconnect delay after a lost connection.
const INITIAL_BACKOFF: Duration = Duration::from_millis(250);

/// Maximum reconnect delay after repeated connection failures.
const MAX_BACKOFF: Duration = Duration::from_secs(5);

/// `[workspaces]` in `settings.toml`.
#[derive(
    rig_harness::rig_core::schemars::JsonSchema,
    Resource,
    Default,
    Deserialize,
    Clone,
    Debug,
    PartialEq,
    Eq,
)]
#[schemars(crate = "rig_harness::rig_core::schemars", extend("x-rig-public" = true))]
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
}

struct Workspace {
    id: String,
    window_size: Option<(u16, u16)>,
    target: WorkspaceTarget,
    terminal: TerminalEmulator,
    connection: Connection,
    delay: Duration,
    prefix_hint: Option<&'static str>,
    interrupted: bool,
    // Input integrity belongs to the selected workspace, not a single connection.
    refused: bool,
}

const NOT_SENT: &str =
    "Workspace input not sent. Check the held terminal before reopening this workspace.";

const NO_TERMINALS: &str = "No held terminals. In another shell with the same RIG_HOME, run:
rig-hold start demo -- /bin/cat
Reopen /workspace pick. Stop the demo with rig-hold stop demo.";

enum Connection {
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
        match &self.connection {
            Connection::Stream(session, _) => Some(session),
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
        match &self.connection {
            Connection::Opening { status, .. } | Connection::Backoff(_, status) => Some(status),
            Connection::Stream(_, connecting) => connecting.as_deref(),
        }
    }
}

impl ActiveWorkspace {
    /// The workspace currently shown, or `None` when viewing the local Rig.
    pub fn target(&self) -> Option<&WorkspaceTarget> {
        self.pane.as_ref().map(|pane| &pane.target)
    }

    /// Whether a held workspace is currently shown on screen.
    pub fn is_shown(&self) -> bool {
        self.pane.is_some()
    }

    /// Whether the active workspace connection is currently open.
    pub fn is_connected(&self) -> bool {
        matches!(
            self.pane.as_ref().map(|p| &p.connection),
            Some(Connection::Stream(_, None))
        )
    }

    /// Connection status or a latched input refusal, if any.
    pub fn status(&self) -> Option<&str> {
        self.pane.as_ref()?.status()
    }

    /// Switches the active view to `target`, closing any prior connection.
    pub fn show(&mut self, target: WorkspaceTarget) {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(1);
        self.pane = Some(Workspace {
            id: format!(
                "{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ),
            window_size: None,
            connection: Connection::Opening {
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

    /// Returns to the local Rig, cancelling any connection.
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

/// The selection when the picker opened. A switch dismisses the picker.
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

impl Plugin for WorkspacesPlugin {
    fn build(&self, app: &mut App) {
        app.ensure_plugin(rig_harness::pick::PickPlugin)
            .add_setting::<WorkspaceSettings>("workspaces")
            .init_resource::<ActiveWorkspace>()
            .insert_resource(held::viewer())
            .init_resource::<WorkspacePrefix>()
            .init_resource::<PendingInput>()
            .init_resource::<InputContext>()
            .init_resource::<KeyFocus>()
            .add_message::<Notice>()
            .add_message::<RequestRedraw>()
            .add_command(
                "workspace",
                "List or view held terminal workspaces: /workspace [pick | show NAME | local | next | prev]",
                workspace_command,
            )
            .add_observer(return_to_agent)
            .add_systems(Startup, load_prefix_setting)
            // A public show or menu switch may precede the next key in a
            // batch. Assign the cover its focus before dispatch, not on draw.
            .add_systems(
                TuiKeys,
                place_workspace_panel.in_set(rig_tui::PrepareInput),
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
                    (poll_workspace, place_workspace_panel.in_set(rig_tui::PrepareInput))
                        .chain()
                        .in_set(TuiSystems::Prepare),
                    draw_workspace_panel.in_set(TuiSystems::Draw),
                ),
            );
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

/// Handles `/workspace [pick | show NAME | local | next | prev]`.
fn workspace_command(
    In(args): In<CommandArgs>,
    lists: Query<(Entity, &WorkspaceList)>,
    covers: Query<&PanelCanvas, With<WorkspacePane>>,
    mut commands: Commands,
    home: Option<Res<RigHome>>,
    mut active: ResMut<ActiveWorkspace>,
    mut notices: MessageWriter<Notice>,
    mut redraw: MessageWriter<RequestRedraw>,
) {
    let rig_home = rig_home_root(home.as_deref());
    let trimmed = args.args.trim();
    if matches!(trimmed, "" | "pick") {
        if !lists.is_empty() {
            return;
        }
        let local = list_local_workspaces(&rig_home);
        // A headless front can select a target without ever drawing a cover.
        let covered = active.is_shown() && covers.iter().any(|canvas| !canvas.area().is_empty());
        if trimmed == "pick" || covered {
            let mut picker = Picker::new("Workspaces").for_agent(args.agent);
            let mut here = PickItem::new("local Rig", "workspace local");
            if !active.is_shown() {
                here = here.detail("shown");
            }
            picker.items.push(here);
            if local.is_empty() {
                picker.body = NO_TERMINALS.into();
            }
            for name in local {
                let mut item = PickItem::new(name.clone(), format!("workspace show {name}"));
                if active.target().is_some_and(|target| target.name() == name) {
                    item = item.detail("shown");
                }
                picker.items.push(item);
            }
            commands.spawn((picker, WorkspaceList(active.target().cloned())));
            // The rest of this input batch belongs to the picker, not the shell.
            commands.queue(rig_tui::refresh_input);
        } else {
            let text = format_listing(&local, active.target());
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
                "invalid `/workspace {trimmed}`: use `/workspace [pick | show NAME | local | next | prev]`"
            )));
            return;
        }
    };
    dismiss_list(&lists, &mut commands);
    if let Some(target) = target {
        active.show(target);
    } else if sub == "local" {
        active.show_local();
    } else {
        let forward = sub == "next";
        let local = list_local_workspaces(&rig_home);
        if !step_cycle(&local, &mut active, forward) {
            notices.write(Notice::info(args.agent, "No workspaces available."));
            return;
        }
    }
    redraw.write(RequestRedraw);
}

// The local Rig is the boundary on both ends of this ordered list.
fn step_cycle(local: &[String], active: &mut ActiveWorkspace, forward: bool) -> bool {
    let mut choices = local.iter().map(String::as_str);
    let next = if forward {
        if let Some(current) = active.target() {
            choices.find(|target| *target == current.name());
        }
        choices.next()
    } else {
        if let Some(current) = active.target() {
            choices.rfind(|target| *target == current.name());
        }
        choices.next_back()
    };
    match next {
        Some(name) => active.show(WorkspaceTarget::local(name)),
        None if active.is_shown() => active.show_local(),
        None => return false,
    }
    true
}

fn format_listing(local: &[String], current: Option<&WorkspaceTarget>) -> String {
    let current = current.map(WorkspaceTarget::name);
    let shown = |name: Option<&str>| if name == current { " (shown)" } else { "" };
    let mut lines = vec![format!("local Rig{}", shown(None))];

    if local.is_empty() {
        lines.push("Local workspaces: none".to_owned());
        lines.push(NO_TERMINALS.into());
    } else {
        lines.push("Local workspaces:".to_owned());
        for name in local {
            lines.push(format!("  {name}{}", shown(Some(name))));
        }
    }
    lines.join("\n")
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
    let (session, connecting) = match &mut pane.connection {
        Connection::Backoff(at, _) if SystemTime::now() >= at.0 => {
            pane.connection = Connection::Opening {
                status: format!("Reconnecting to {target}..."),
                take_focus: false,
            };
            redraw.write(RequestRedraw);
            return;
        }
        Connection::Stream(session, connecting) => (session, connecting),
        _ => return,
    };
    let events = session.drain_events();
    if !events.is_empty() {
        redraw.write(RequestRedraw);
    }
    for event in events {
        match event {
            SessionEvent::Connected => {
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
                pane.connection = Connection::Backoff(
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
    editors: Query<&rig_tui::Editor>,
    lists: Query<(Entity, &WorkspaceList)>,
    panels: Query<(Entity, &WorkspacePane, &PanelCanvas, Option<&WakeAt>)>,
    others: Query<&TuiPanel, Without<WorkspacePane>>,
    mut focus: ResMut<KeyFocus>,
    mut commands: Commands,
) {
    // Only an explicit selection can take focus, and only on first placement.
    let entering = match active.pane.as_mut().map(|pane| &mut pane.connection) {
        Some(Connection::Opening { take_focus, .. }) => std::mem::take(take_focus),
        _ => false,
    };
    // Inline questions own the main editor, which a Cover would hide.
    if editors.iter().any(|editor| editor.answering().is_some()) {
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
                && (!matches!(pane.connection, Connection::Opening { .. })
                    || canvas.area().is_empty())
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
    if let Connection::Backoff(at, _) = &pane.connection {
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

    if let Connection::Opening { status, .. } = &mut pane.connection {
        let (cols, rows) = pane.window_size.unwrap_or((area.width, area.height));
        pane.terminal = TerminalEmulator::new(cols, rows);
        let session = WorkspaceSession::connect(
            rig_home_root(home.as_deref()),
            pane.target.clone(),
            cols,
            rows,
            wake.map(|w| w.clone()).unwrap_or_default(),
        );
        pane.connection = Connection::Stream(session, Some(std::mem::take(status)));
    } else if pane.window_size.is_none()
        && pane.terminal.resize(area.width, area.height)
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
