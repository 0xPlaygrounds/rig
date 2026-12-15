//! The plugin: its tools, slash command, and settings, and the systems that guard batched
//! `screen` calls, gate privileged ones, and elide old screenshots.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, TryLockError};
use std::time::Instant;

use bevy_tasks::IoTaskPool;
use rig_basics::approval::{ApprovalPlugin, Approved, NeedsApproval};
use rig_harness::prelude::*;
use rig_harness::rig_core::completion::Message;
use rig_harness::rig_core::conversation::Conversation;
use rig_harness::rig_core::message::{ImageMediaType, ToolResultContent};
use rig_harness::rig_core::tool::{CancelScope, ToolOutput};
use serde::Deserialize;

use crate::error::{DesktopError, cancelled, failed};
use crate::lock;
use crate::schema::{
    DesktopArgs, DesktopCmd, MAX_CLIPBOARD_BYTES, MAX_TYPE_CHARS, Program, ScreenArgs, ScreenInput,
    ScreenOp, validate_size,
};
use crate::supervise::DesktopSession;
use crate::sway_ipc;

/// Plugin origin name used in decisions, approvals, and conversation edits.
pub const PLUGIN_NAME: &str = "rig-hidden-desktop-wayland";
/// Name of the desktop lifecycle, window, and clipboard tool.
pub const DESKTOP_TOOL: &str = "desktop";
/// Name of the screenshot and virtual input tool.
pub const SCREEN_TOOL: &str = "screen";

const DESKTOP_DESCRIPTION: &str = "Manage an isolated, invisible headless Wayland desktop for GUI \
    apps and browsers without touching the user's real display, focus, clipboard, or browser \
    profile. Actions: `launch` (exact `argv` array, no shell; starts the desktop automatically on \
    first call), `browser` (starts Firefox on a fresh disposable profile, or an approved disposable \
    `copy_profile` deleted on close), `windows` (list open windows with ids and geometry), `focus` \
    (focus a window by id), `clipboard_get` (read exact UTF-8 text from the isolated clipboard; \
    always use this instead of OCR for URLs, codes, or tokens), `clipboard_set` (write text or a \
    secret from `secret_file`/`secret_env`), and `close` (tear down the desktop, all child \
    processes, and temporary profiles). Always call `close` when finished.";

const SCREEN_DESCRIPTION: &str = "See and drive the running isolated Wayland desktop using 1:1 \
    screenshot pixel coordinates (origin top-left). Perform ONE action per reply (`screenshot`, \
    `click`, `move`, `drag`, `scroll`, `key`, or `type`); batched `screen` calls in one reply are \
    refused so you inspect each screenshot before acting again. Text typing uses a persistent \
    virtual keyboard (no dropped first keys; full ASCII + Unicode). For passwords/tokens, prefer \
    `secret_file` or `secret_env` (which suppresses the screenshot by default). Before irreversible \
    or outward actions (OAuth authorize, payments, sending messages, account changes, 2FA), verify \
    the signed-in account and stop to ask the user.";

const CMD_HELP: &str = "Inspect or close the hidden Wayland desktop: /desktop or /desktop close";

/// `[desktop]` settings table in `RIG_HOME/settings.toml`.
#[derive(Resource, Deserialize, Clone, Debug)]
#[serde(default, deny_unknown_fields)]
pub struct DesktopSettings {
    /// Default output width in pixels (`320..=2560`, default `1280`).
    pub width: u32,
    /// Default output height in pixels (`240..=1600`, default `800`).
    pub height: u32,
    /// Number of newest desktop/screen PNGs kept in model request history (default `3`).
    pub keep_screenshots: usize,
    /// Maximum concurrent desktops across all agents (default `4`).
    pub max_desktops: usize,
}

impl Default for DesktopSettings {
    fn default() -> Self {
        Self {
            width: 1280,
            height: 800,
            keep_screenshots: 3,
            max_desktops: 4,
        }
    }
}

/// Public system set refusing a second `screen` tool call of one model reply.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DesktopGuardSystems;

/// Public system set eliding older desktop screenshots from `ModelRequest.history`.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DesktopElideSystems;

/// Public system set gating high-privilege desktop actions (`copy_profile`, secret injection).
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DesktopGateSystems;

fn not_running() -> DesktopError {
    DesktopError::InvalidArgs(
        "no hidden desktop is running; call `desktop` with `launch` or `browser` first".to_owned(),
    )
}

/// One agent's desktop: running at most once and closed at most once, without holding a lock
/// that status or input would wait on across slow compositor startup. A failed start leaves
/// it reusable: the next `launch` or `browser` retries.
pub(crate) struct DesktopSlot {
    session: OnceLock<DesktopSession>,
    closed: AtomicBool,
    failed: AtomicBool,
    start: Mutex<()>,
}

impl DesktopSlot {
    pub(crate) fn new() -> Self {
        Self {
            session: OnceLock::new(),
            closed: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            start: Mutex::new(()),
        }
    }

    /// Whether it holds or is starting a desktop, and so counts toward `max_desktops`.
    pub(crate) fn is_active(&self) -> bool {
        !self.is_closed() && !self.failed.load(Ordering::Acquire)
    }

    /// Whether `close()` has permanently closed this slot.
    pub(crate) fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    /// Synchronously reserves a previously failed slot for retry at admission so concurrent
    /// agents observe the updated `max_desktops` count before the worker thread starts.
    pub(crate) fn claim_retry(&self) -> bool {
        !self.is_closed() && self.failed.swap(false, Ordering::AcqRel)
    }

    /// Marks an unstarted, non-closed slot failed if its launching task is dropped before
    /// storing a running session (e.g. cancelled before `IoTaskPool` polls it).
    pub(crate) fn mark_failed_if_unstarted(&self) {
        let _start = match self.start.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(error)) => error.into_inner(),
            Err(TryLockError::WouldBlock) => return,
        };
        if self.session.get().is_none() && !self.is_closed() {
            self.failed.store(true, Ordering::Release);
        }
    }

    /// A one-line status that never blocks.
    pub(crate) fn describe(&self) -> String {
        if self.is_closed() {
            return "Hidden desktop is closing.".to_owned();
        }
        if self.failed.load(Ordering::Acquire) {
            return "Hidden desktop failed to start; the next `desktop` launch retries.".to_owned();
        }
        match self.session.get() {
            Some(s) => format!(
                "Hidden desktop running: {}x{} ({}, state {}).",
                s.width,
                s.height,
                s.wayland_display,
                s.state_dir().display()
            ),
            None => "Hidden desktop is starting.".to_owned(),
        }
    }

    /// The running session.
    pub(crate) fn session(&self) -> Result<&DesktopSession, DesktopError> {
        if !self.is_active() {
            return Err(not_running());
        }
        self.session.get().ok_or_else(|| {
            failed("hidden desktop is still starting; wait for `desktop` launch to finish first")
        })
    }

    /// The running session, or one `start` makes at `requested` (default `default_size`), and
    /// whether it is new. A failed start marks the slot failed until the next attempt.
    pub(crate) fn get_or_start(
        &self,
        requested: Option<[u32; 2]>,
        default_size: [u32; 2],
        start: impl FnOnce([u32; 2]) -> Result<DesktopSession, DesktopError>,
    ) -> Result<(&DesktopSession, bool), DesktopError> {
        let _start = lock(&self.start);
        if self.is_closed() {
            return Err(not_running());
        }
        if let Some(existing) = self.session.get() {
            if let Some([w, h]) = requested
                && [w, h] != [existing.width, existing.height]
            {
                return Err(DesktopError::InvalidArgs(format!(
                    "desktop already running at {}x{}; close it before requesting {w}x{h}",
                    existing.width, existing.height
                )));
            }
            return Ok((existing, false));
        }
        self.failed.store(false, Ordering::Release);
        let session = requested
            .map_or_else(|| validate_size(default_size), Ok)
            .and_then(start)
            .inspect_err(|_| self.failed.store(true, Ordering::Release))?;
        if self.is_closed() {
            let _ = session.close();
            return Err(failed("hidden desktop was closed while starting"));
        }
        let session = self.session.get_or_init(|| session);
        Ok((session, true))
    }

    /// Closes the desktop once any start in flight has finished, returning after cleanup.
    pub(crate) fn close(&self) -> Result<(), DesktopError> {
        self.closed.store(true, Ordering::Release);
        drop(lock(&self.start));
        self.session.get().map_or(Ok(()), DesktopSession::close)
    }
}

/// An agent's desktop, on the agent: at most one each. Dropping it, as despawning the agent
/// does, closes the desktop off the main thread.
#[derive(Component)]
pub(crate) struct LiveDesktop(pub(crate) Arc<DesktopSlot>);

impl Drop for LiveDesktop {
    fn drop(&mut self) {
        let slot = self.0.clone();
        let _ = std::thread::Builder::new()
            .name("hd-close".to_owned())
            .spawn(move || slot.close());
    }
}

/// Adds the plugin's tools, command, settings, and systems to `app`.
pub(crate) fn build(app: &mut App) {
    rig_harness::load::<ApprovalPlugin>(app, "rig-basics", "");

    let write_opts = ToolOptions {
        footprint: Some(Touches::Writes(Scope::Anything)),
    };
    app.add_setting::<DesktopSettings>("desktop")
        .configure_sets(
            AgentPass,
            (
                DesktopGuardSystems.in_set(PrepareSystems::Compose),
                DesktopElideSystems.in_set(PrepareSystems::Edit),
                DesktopGateSystems.in_set(Stage::Gate),
            ),
        )
        .add_open_tool(
            DESKTOP_TOOL,
            DESKTOP_DESCRIPTION,
            write_opts.clone(),
            on_desktop,
        )
        .add_open_tool(SCREEN_TOOL, SCREEN_DESCRIPTION, write_opts, on_screen)
        .add_command("desktop", CMD_HELP, desktop_command)
        .add_systems(
            AgentPass,
            (
                refuse_batched_screen_calls.in_set(DesktopGuardSystems),
                // Only elides older `desktop`/`screen` screenshot blocks in
                // `ModelRequest.history`, commuting with other `PrepareSystems::Edit` edits.
                elide_old_screenshots
                    .in_set(DesktopElideSystems)
                    .ambiguous_with(PrepareSystems::Edit),
                gate_privileged_desktop_calls.in_set(DesktopGateSystems),
            ),
        )
        .add_systems(
            Last,
            close_all_on_exit
                .in_set(OnAppExitSystems)
                .run_if(resource_exists::<ExitReason>),
        );
}

/// Refuses every `screen` call of a model reply but its first, so each input is checked
/// against a fresh screenshot. The first is found among every call still present, and a
/// same-slot successor is refused if an earlier call in that slot already [`Started`].
pub(crate) fn refuse_batched_screen_calls(
    all: Query<(&ForAgent, &InReply, &ToolRequest, Has<Started>), ToolCalls>,
    mut calls: Query<
        (&ForAgent, &InReply, &ToolRequest, &mut Decision),
        (Added<Admitted>, ToolCalls),
    >,
) {
    let is_screen = |request: &ToolRequest| request.call.function.name.as_str() == SCREEN_TOOL;
    let mut first = HashMap::new();
    for (agent, place, request, started) in &all {
        if !is_screen(request) {
            continue;
        }
        let at = place.at();
        // At equal indices, a started call wins the tie and closes the slot.
        let candidate = (at.index, !started);
        let slot = first.entry((agent.0, at.reply)).or_insert(candidate);
        *slot = (*slot).min(candidate);
    }
    for (agent, place, request, mut decision) in &mut calls {
        let at = place.at();
        if is_screen(request) && first.get(&(agent.0, at.reply)) != Some(&(at.index, true)) {
            decision.decide(
                Decider::plugin(PLUGIN_NAME),
                Outcome::refused(
                    "only one `screen` action is allowed per reply: inspect the screenshot first \
                     before issuing the next input action",
                ),
            );
        }
    }
}

fn gate_privileged_desktop_calls(
    calls: Query<(Entity, &ToolRequest), (ReadyToStart, ToolCalls, Without<Approved>)>,
    mut commands: Commands,
) {
    for (call, request) in &calls {
        let name = request.call.function.name.as_str();
        let args = &request.call.function.arguments;
        if name == DESKTOP_TOOL
            && let Some(profile) = args.get("copy_profile").and_then(|v| v.as_str())
        {
            commands.entity(call).queue(NeedsApproval::add(
                PLUGIN_NAME,
                format!(
                    "Copies Firefox profile `{profile}` (which may contain saved logins/cookies) \
                     into a disposable hidden desktop profile."
                ),
            ));
        }
        if matches!(name, DESKTOP_TOOL | SCREEN_TOOL) {
            if let Some(path) = args.get("secret_file").and_then(|v| v.as_str()) {
                commands.entity(call).queue(NeedsApproval::add(
                    PLUGIN_NAME,
                    format!("Injects secret contents of `{path}` into the hidden desktop."),
                ));
            }
            if let Some(var) = args.get("secret_env").and_then(|v| v.as_str()) {
                commands.entity(call).queue(NeedsApproval::add(
                    PLUGIN_NAME,
                    format!("Injects secret environment variable `{var}` into the hidden desktop."),
                ));
            }
        }
    }
}

fn elide_old_screenshots(
    settings: Res<DesktopSettings>,
    mut requests: Query<&mut ModelRequest, Added<Admitted>>,
) {
    let keep = settings.keep_screenshots.max(1);
    for mut req in &mut requests {
        let Some(history) = req.history.as_mut() else {
            continue;
        };
        elide_conversation_screenshots(history, keep);
    }
}

/// Replaces older `desktop` and `screen` image blocks beyond `keep` with a one-line text
/// marker while preserving entry IDs, order, and all non-desktop images.
pub fn elide_conversation_screenshots(history: &mut Conversation, keep: usize) {
    let mut edits: Option<Vec<Entry>> = None;
    let mut remaining = keep;
    for (index, message) in history.messages().iter().enumerate().rev() {
        let Message::User { content } = message.as_ref() else {
            continue;
        };
        for (block, item) in content.iter().enumerate().rev() {
            let UserContent::ToolResult(result) = item else {
                continue;
            };
            if !matches!(result.name.as_str(), DESKTOP_TOOL | SCREEN_TOOL) {
                continue;
            }
            for (at, part) in result.content.iter().enumerate().rev() {
                if !matches!(part, ToolResultContent::Image(_)) {
                    continue;
                }
                if remaining > 0 {
                    remaining -= 1;
                    continue;
                }
                // Copy only on the first omission, never for a retained image.
                let entries = edits.get_or_insert_with(|| {
                    (0..history.messages().len())
                        .filter_map(|i| history.entry(i))
                        .collect()
                });
                if let Some(entry) = entries.get_mut(index)
                    && let Message::User { content } = Arc::make_mut(&mut entry.message)
                    && let Some(UserContent::ToolResult(result)) = content.get_mut(block)
                    && let Some(image) = result.content.get_mut(at)
                {
                    *image = ToolResultContent::text(
                        "[earlier hidden-desktop screenshot omitted to save context]",
                    );
                }
            }
        }
    }
    if let Some(entries) = edits {
        history.set_entries(entries, Author::plugin(PLUGIN_NAME));
    }
}

fn close_all_on_exit(desktops: Query<&LiveDesktop>) {
    for live in &desktops {
        let _ = live.0.close();
    }
}

fn desktop_command(
    In(args): In<CommandArgs>,
    desktops: Query<&LiveDesktop>,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    let agent = args.agent;
    let live = desktops.get(agent).ok();
    let notice = match (args.args.trim(), live) {
        ("" | "status", Some(live)) => Notice::info(agent, live.0.describe()),
        ("" | "status", None) => {
            Notice::info(agent, "No hidden desktop is running for this agent.")
        }
        ("close" | "off", Some(_)) => {
            commands.entity(agent).remove::<LiveDesktop>();
            Notice::info(agent, "Hidden desktop closing and cleaning up.")
        }
        ("close" | "off", None) => Notice::info(agent, "No hidden desktop was running."),
        (other, _) => Notice::error(
            agent,
            format!("unknown `/desktop` argument `{other}`; use `/desktop` or `/desktop close`"),
        ),
    };
    notices.write(notice);
}

/// Answers `call` with `work` run on its own thread, observing the call's cancellation.
fn answer(
    commands: &mut Commands,
    wake: &Wake,
    cancels: &Query<&CallCancel>,
    call: Entity,
    work: impl FnOnce(&CancelToken) -> Result<ToolOutput, DesktopError> + Send + 'static,
) {
    let cancel = cancels
        .get(call)
        .map_or_else(|_| CancelScope::new().token(), CallCancel::token);
    let task = async move {
        match blocking(move || work(&cancel).map_err(ToolExecutionError::from)).await {
            Ok(output) => ToolResult::success(output),
            Err(e) => ToolResult::failed(e),
        }
    };
    commands
        .entity(call)
        .insert(Running::answering(IoTaskPool::get(), wake, task));
}

/// Releases a reserved `DesktopSlot` back to `failed` if the launching task is dropped before
/// storing a live session (for example, cancelled before `IoTaskPool` polls it).
struct StartGuard {
    slot: Option<Arc<DesktopSlot>>,
    reserved: bool,
}

impl Drop for StartGuard {
    fn drop(&mut self) {
        if self.reserved
            && let Some(slot) = &self.slot
        {
            slot.mark_failed_if_unstarted();
        }
    }
}

/// The agent's desktop slot for `cmd`: a new or synchronously reclaimed one for a start within
/// `max_desktops`, and the one `close` removes from the agent. The bool indicates whether this
/// call reserved capacity and should release it if dropped before starting.
pub(crate) fn slot_for(
    cmd: &DesktopCmd,
    agent: Entity,
    max_desktops: usize,
    desktops: &Query<&LiveDesktop>,
    commands: &mut Commands,
) -> Result<(Option<Arc<DesktopSlot>>, bool), DesktopError> {
    let existing = desktops.get(agent).ok().map(|live| live.0.clone());
    match cmd {
        DesktopCmd::Close if existing.is_some() => {
            commands.entity(agent).remove::<LiveDesktop>();
        }
        DesktopCmd::Launch { .. } if existing.as_ref().is_none_or(|slot| !slot.is_active()) => {
            if max_desktops == 0 {
                return Err(DesktopError::InvalidArgs(
                    "`[desktop] max_desktops` is 0; desktop starts are disabled".to_owned(),
                ));
            }
            if desktops.iter().filter(|live| live.0.is_active()).count() >= max_desktops {
                return Err(DesktopError::InvalidArgs(format!(
                    "maximum concurrent hidden desktops ({max_desktops}) reached; close one first"
                )));
            }
            if let Some(slot) = existing.filter(|slot| slot.claim_retry()) {
                return Ok((Some(slot), true));
            }
            let slot = Arc::new(DesktopSlot::new());
            commands.entity(agent).insert(LiveDesktop(slot.clone()));
            return Ok((Some(slot), true));
        }
        _ => {}
    }
    Ok((existing, false))
}

fn on_desktop(
    called: On<ToolCalled<DesktopArgs>>,
    settings: Res<DesktopSettings>,
    desktops: Query<&LiveDesktop>,
    cancels: Query<&CallCancel>,
    wake: Res<Wake>,
    mut commands: Commands,
) {
    let prepared = DesktopCmd::try_from(called.args.clone()).and_then(|cmd| {
        let (slot, reserved) = slot_for(
            &cmd,
            called.agent,
            settings.max_desktops,
            &desktops,
            &mut commands,
        )?;
        Ok((cmd, StartGuard { slot, reserved }))
    });
    let default_size = [settings.width, settings.height];
    answer(&mut commands, &wake, &cancels, called.call, move |cancel| {
        let (cmd, mut guard) = prepared?;
        let result = run_desktop(cmd, guard.slot.as_deref(), default_size, cancel);
        // Startup already recorded its outcome. A retry may own the slot by now.
        guard.reserved = false;
        result
    });
}

fn on_screen(
    called: On<ToolCalled<ScreenArgs>>,
    desktops: Query<&LiveDesktop>,
    cancels: Query<&CallCancel>,
    wake: Res<Wake>,
    mut commands: Commands,
) {
    let op = ScreenOp::try_from(called.args.clone());
    let slot = desktops.get(called.agent).ok().map(|live| live.0.clone());
    answer(&mut commands, &wake, &cancels, called.call, move |cancel| {
        let op = op?;
        let slot = slot.ok_or_else(not_running)?;
        run_screen(slot.session()?, op, cancel)
    });
}

fn run_desktop(
    cmd: DesktopCmd,
    slot: Option<&DesktopSlot>,
    default_size: [u32; 2],
    cancel: &CancelToken,
) -> Result<ToolOutput, DesktopError> {
    let Some(slot) = slot else {
        return match cmd {
            DesktopCmd::Close => Ok(ToolOutput::text("no hidden desktop was running")),
            _ => Err(not_running()),
        };
    };
    match cmd {
        DesktopCmd::Launch { program, size } => {
            let (session, fresh) = slot.get_or_start(size, default_size, |size| {
                DesktopSession::start(size, cancel)
            })?;
            let mut note = match program {
                Program::Argv(argv) => session.launch_argv(&argv, cancel)?,
                Program::Browser { url, copy_profile } => {
                    session.launch_browser(&url, copy_profile.as_deref(), cancel)?
                }
            };
            if fresh {
                note = format!(
                    "started {}x{} hidden desktop; {note}",
                    session.width, session.height
                );
            }
            visual(session, &note, None, cancel)
        }
        DesktopCmd::Windows { focus } => {
            if focus.is_some() {
                cancelled(cancel)?;
            }
            let session = slot.session()?;
            let prefix = if let Some(window) = focus {
                sway_ipc::focus_window(session.swaysock(), window)?;
                format!("focused window {window}")
            } else {
                format!("{}x{}", session.width, session.height)
            };
            let windows = sway_ipc::get_windows(session.swaysock())?;
            Ok(ToolOutput::text(format!(
                "{prefix}; {}",
                sway_ipc::format_windows(&windows)
            )))
        }
        DesktopCmd::ClipboardGet => {
            let text = slot.session()?.engine(cancel, |e, _| e.clipboard_get())?;
            Ok(ToolOutput::text(text))
        }
        DesktopCmd::ClipboardSet { source } => {
            let session = slot.session()?;
            let secret = source.is_secret();
            let text = source.resolve(MAX_CLIPBOARD_BYTES)?;
            let chars = text.chars().count();
            session.engine(cancel, move |e, _| e.clipboard_set(text, secret))?;
            Ok(ToolOutput::text(sent(
                "set the clipboard to",
                secret,
                chars,
            )))
        }
        DesktopCmd::Close => {
            slot.close()?;
            Ok(ToolOutput::text("hidden desktop closed and cleaned up"))
        }
    }
}

fn run_screen(
    session: &DesktopSession,
    op: ScreenOp,
    cancel: &CancelToken,
) -> Result<ToolOutput, DesktopError> {
    let ScreenOp {
        input,
        wait_ms,
        screenshot,
    } = op;
    let settle_ms = match input {
        _ if wait_ms > 0 => wait_ms,
        ScreenInput::Screenshot(_) => 0,
        _ if screenshot => 150,
        _ => 0,
    };
    let (summary, region) = match input {
        ScreenInput::Screenshot(region) => ("screenshot".to_owned(), region),
        ScreenInput::Click(at, button, clicks) => {
            session.engine(cancel, move |e, token| e.click(at, button, clicks, token))?;
            (format!("clicked {button:?} x{clicks} at {at:?}"), None)
        }
        ScreenInput::Move(at) => {
            session.engine(cancel, move |e, _| e.move_to(at))?;
            (format!("moved to {at:?}"), None)
        }
        ScreenInput::Drag(from, to, button) => {
            session.engine(cancel, move |e, token| e.drag(from, to, button, token))?;
            (format!("dragged {button:?} from {from:?} to {to:?}"), None)
        }
        ScreenInput::Scroll(at, direction, amount) => {
            session.engine(cancel, move |e, token| {
                e.scroll(at, direction, amount, token)
            })?;
            (format!("scrolled {direction:?} {amount} at {at:?}"), None)
        }
        ScreenInput::Key(keys, stroke) => {
            session.engine(cancel, move |e, _| e.key(stroke))?;
            (format!("key `{keys}`"), None)
        }
        ScreenInput::Type(source) => {
            let text = source.resolve(MAX_TYPE_CHARS * 4)?;
            let secret = source.is_secret();
            let per_char = Duration::from_millis(15).saturating_mul(text.chars().count() as u32);
            let deadline = DesktopSession::deadline(per_char);
            let typed = session.engine_until(deadline, cancel, move |e, token| {
                e.type_text(&text, secret, deadline, token)
            })?;
            (sent("typed", secret, typed), None)
        }
    };
    pause(settle_ms, cancel)?;
    if screenshot {
        return visual(session, &summary, region, cancel);
    }
    Ok(ToolOutput::text(format!(
        "{}x{} {summary} (screenshot skipped); {}",
        session.width,
        session.height,
        windows(session)
    )))
}

/// What a reply says about text it sent: a literal's length, never a secret's.
pub(crate) fn sent(verb: &str, secret: bool, chars: usize) -> String {
    if secret {
        format!("{verb} secret text")
    } else {
        format!("{verb} {chars} chars")
    }
}

/// Sleeps `ms`, returning early with [`DesktopError::Cancelled`] when `cancel` fires.
pub(crate) fn pause(ms: u32, cancel: &CancelToken) -> Result<(), DesktopError> {
    let end = Instant::now() + Duration::from_millis(ms.into());
    loop {
        cancelled(cancel)?;
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Ok(());
        }
        std::thread::sleep(left.min(Duration::from_millis(50)));
    }
}

fn windows(session: &DesktopSession) -> String {
    sway_ipc::get_windows(session.swaysock())
        .map(|w| sway_ipc::format_windows(&w))
        .unwrap_or_else(|_| "windows: unavailable".to_owned())
}

fn visual(
    session: &DesktopSession,
    summary: &str,
    region: Option<[u32; 4]>,
    cancel: &CancelToken,
) -> Result<ToolOutput, DesktopError> {
    let shot = session.engine(cancel, move |e, _| e.screenshot(region))?;
    let kb = shot.png_bytes.len().div_ceil(1024);
    let b64 = base64::Engine::encode(&base64::engine::general_purpose::STANDARD, &shot.png_bytes);
    let text = format!(
        "{}x{} ({kb} KB PNG) {summary}; {}",
        shot.width,
        shot.height,
        windows(session)
    );
    ToolOutput::content(vec![
        ToolResultContent::text(text),
        ToolResultContent::image_base64(b64, Some(ImageMediaType::PNG), None),
    ])
    .map_err(|e| failed(e.to_string()))
}
