//! Bevy glue: polls the links, routes keys through [`ClientUi::key`] and
//! draws panes, the picker and the status rail into a `rig-tui` panel. The
//! real editor stays the place to type a draft.

use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex};

use bevy::prelude::*;
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, Paragraph, Widget};
use rig_ecs::tasks::Wake;
use rig_tui::crossterm::event::{Event as TermEvent, KeyEventKind};
use rig_tui::{
    CopyToClipboard, Editor, HistorySystems, KeyInput, MainEditor, PanelCanvas, PendingInput,
    Placement, PromptHistory, RequestRedraw, TuiPanel,
};

use super::Mode;
use super::keys::{Effect, pane_lines};
use super::link::{Connection, OwnerLink, SessionInfo};
use super::panes::{Area, Buffer};
use super::picker::PickSource;
use super::prompt::PromptKind;
use super::{Client, Job, project};
use crate::CanvasMode;
use crate::input::CanvasInputState;

/// The window's client state, as a Bevy resource.
#[derive(Resource, Default, Deref, DerefMut)]
pub struct NativeClient(pub Client);

pub use super::keys::ClientUi;

/// Runs a catalog action for a caller without the editor (such as voice):
/// at once when it does not need the editor, else on the next key pass.
pub fn run_action_without_editor(
    action: super::ops::Action,
    args: &str,
    client: &mut Client,
    ui: &mut ClientUi,
) {
    use super::ops::Action;
    match action {
        Action::JumpBack if ui.dismiss_local_picker() => {}
        Action::AgentPick if args.is_empty() => {
            if ui
                .picker
                .as_ref()
                .is_none_or(|p| matches!(p.source, PickSource::Client))
            {
                ui.picker = Some(super::keys::agent_picker(client));
            }
        }
        Action::Split(_)
        | Action::Focus(_)
        | Action::ClosePane
        | Action::JumpBack
        | Action::JumpForward
        | Action::Desktop
        | Action::Overview
        | Action::SessionNext
        | Action::SessionPrev
        | Action::StopTurn
        | Action::New
        | Action::Connect
        | Action::Reload
        | Action::ReportTo
        | Action::Report
        | Action::VoiceToggle
        | Action::VoiceProvider
        | Action::RecentSpeech
        | Action::MarkSpeech
        | Action::Hush => super::keys::run_plain(action, args, client),
        Action::SessionPick | Action::AgentPick if !args.is_empty() => {
            super::keys::run_plain(action, args, client);
        }
        _ => ui
            .deferred
            .push((action, args.to_owned(), client.focused_agent())),
    }
}

/// The panel the pane tree is drawn into.
#[derive(Component)]
pub struct ClientPanesPanel;

/// The cell area of each pane in the last frame, for overlays (such as a
/// desktop's image) that draw over a pane. Areas are in terminal cells of
/// the `rig-tui` grid; [`crate::screen::CanvasScreen`] maps cells to pixels.
#[derive(Resource, Default, Debug, Clone)]
pub struct PaneAreas(pub Vec<(u32, Buffer, Rect)>);

/// Installs the client into a running Canvas front.
pub fn install(app: &mut App) {
    super::reload::install(app);
    app.init_resource::<NativeClient>()
        .init_resource::<ClientUi>()
        .init_resource::<PaneAreas>()
        .init_resource::<Attacher>()
        .add_systems(Startup, (spawn_panel, memory_only_history, attach_local))
        .add_systems(
            PreUpdate,
            (
                run_jobs,
                take_attached,
                poll,
                terminal_transcript_only,
                route_keys,
            )
                .chain()
                .run_if(not(resource_exists::<rig_harness::prelude::ExitReason>))
                .after(crate::input::translate_window_input)
                .before(rig_tui::TuiPreUpdateSystems::RunKeys),
        )
        .add_systems(Update, memory_only_history.after(HistorySystems::Record))
        .add_systems(
            PostUpdate,
            (
                sync_editor.in_set(rig_tui::TuiSystems::Prepare),
                draw.in_set(rig_tui::TuiSystems::Draw),
            ),
        );
}

fn spawn_panel(mut commands: Commands) {
    commands.spawn((ClientPanesPanel, TuiPanel::new(Placement::Rest)));
}

/// Remote text passes through the editor, so its prompt history never
/// keeps anything, in memory or on disk: neither sent nor dropped text.
fn memory_only_history(history: Option<ResMut<PromptHistory>>) {
    if let Some(mut history) = history
        && (history.file.is_some() || !history.entries.is_empty())
    {
        history.file = None;
        history.entries.clear();
    }
}

/// The native Markdown overlay renders the local agent world, which a
/// client window does not have; keep the projected transcript instead.
fn terminal_transcript_only(mut mode: ResMut<CanvasMode>, mut client: ResMut<NativeClient>) {
    if *mode == CanvasMode::Native {
        *mode = CanvasMode::Terminal;
        client
            .notes
            .push("native Markdown is not available for owner sessions yet".to_owned());
    }
}

/// Asks for discovery at startup, spawning a session in the working
/// directory when none runs (bare `rig`).
fn attach_local(mut client: ResMut<NativeClient>) {
    if rig_harness::harness_protocol::handoff::expected() {
        return;
    }
    let spawn_in = std::env::current_dir().ok();
    client.jobs.push(Job::Discover { spawn_in });
}

/// Where finished jobs report: sessions to attach, or what went wrong.
#[derive(Resource)]
pub struct Attacher {
    tx: Sender<Vec<Result<(SessionInfo, Connection), String>>>,
    rx: Mutex<Receiver<Vec<Result<(SessionInfo, Connection), String>>>>,
    pub(super) pending: usize,
}

impl Default for Attacher {
    fn default() -> Self {
        let (tx, rx) = std::sync::mpsc::channel();
        Self {
            tx,
            rx: Mutex::new(rx),
            pending: 0,
        }
    }
}

pub(super) fn waker(wake: Option<&Wake>) -> Arc<dyn Fn() + Send + Sync> {
    match wake {
        Some(wake) => {
            let wake = wake.clone();
            Arc::new(move || wake.wake())
        }
        None => Arc::new(|| {}),
    }
}

/// Runs each queued job on its own thread; it never blocks the frame.
fn run_jobs(
    mut client: ResMut<NativeClient>,
    mut attacher: ResMut<Attacher>,
    wake: Option<Res<Wake>>,
) {
    if client.jobs.is_empty() {
        return;
    }
    let jobs = std::mem::take(&mut client.bypass_change_detection().jobs);
    for job in jobs {
        let tx = attacher.tx.clone();
        let wake = waker(wake.as_deref());
        let spawned = std::thread::Builder::new()
            .name("rig-native-attach".to_owned())
            .spawn(move || {
                let _ = tx.send(run_job(job, &wake));
                wake();
            });
        if let Err(err) = spawned {
            client.notes.push(format!("could not start a job: {err}"));
        } else {
            attacher.pending += 1;
        }
    }
}

fn connect(
    info: SessionInfo,
    wake: &Arc<dyn Fn() + Send + Sync>,
) -> Result<(SessionInfo, Connection), String> {
    Connection::connect(&info.id, wake.clone())
        .map(|link| (info.clone(), link))
        .map_err(|err| format!("{}: {err}", info.label))
}

/// Blocking: what one job found.
fn run_job(
    job: Job,
    wake: &Arc<dyn Fn() + Send + Sync>,
) -> Vec<Result<(SessionInfo, Connection), String>> {
    let infos: Result<Vec<SessionInfo>, String> = match job {
        Job::Discover { spawn_in } => match rig_native_client::discover() {
            Ok(found) if found.iter().any(|i| i.attachable) => Ok(found),
            Ok(_) => match spawn_in {
                Some(dir) => rig_native_client::spawn_session(&dir)
                    .map(|info| vec![info])
                    .map_err(|err| format!("could not start a session: {err}")),
                None => Ok(Vec::new()),
            },
            Err(err) => Err(format!("session discovery failed: {err}")),
        },
        Job::Spawn {
            host: None,
            project,
        } => rig_native_client::spawn_session(&project)
            .map(|info| vec![info])
            .map_err(|err| format!("could not start a session: {err}")),
        Job::Spawn {
            host: Some(host),
            project,
        } => rig_native_client::remote_spawn(&host, &project)
            .map(|info| vec![info])
            .map_err(|err| format!("could not start a session on {host}: {err}")),
        Job::Connect { address } => rig_native_client::remote_sessions(&address)
            .map_err(|err| format!("could not reach {address}: {err}")),
    };
    match infos {
        Ok(infos) => infos
            .into_iter()
            .filter(|info| info.attachable)
            .map(|info| connect(info, wake))
            .collect(),
        Err(err) => vec![Err(err)],
    }
}

/// Attaches what finished jobs found.
fn take_attached(
    mut client: ResMut<NativeClient>,
    mut attacher: ResMut<Attacher>,
    mut redraw: MessageWriter<RequestRedraw>,
) {
    let attacher = &mut *attacher;
    let Ok(rx) = attacher.rx.lock() else { return };
    while let Ok(batch) = rx.try_recv() {
        attacher.pending = attacher.pending.saturating_sub(1);
        for found in batch {
            match found {
                Ok((info, link)) if client.slot(&info.id).is_none() => {
                    client
                        .notes
                        .retain(|n| !n.starts_with("connecting to ") && n != "starting a session…");
                    client.attach(info, Box::new(link) as Box<dyn OwnerLink>);
                }
                Ok(_) => {}
                Err(err) => client.notes.push(err),
            }
        }
        redraw.write(RequestRedraw);
    }
}

fn poll(
    mut client: ResMut<NativeClient>,
    mut ui: ResMut<ClientUi>,
    mut redraw: MessageWriter<RequestRedraw>,
) {
    if client.bypass_change_detection().poll() {
        client.set_changed();
        ui.sync_owner_picker(&client);
        redraw.write(RequestRedraw);
    }
}

/// Takes keys from the pending input for the client; the rest (typing in
/// Insert mode) reach the real editor. An IME commit in the same batch
/// makes a following Enter the IME's, not a send.
fn route_keys(
    mut pending: ResMut<PendingInput>,
    mut client: ResMut<NativeClient>,
    mut ui: ResMut<ClientUi>,
    ime: Res<CanvasInputState>,
    mut editor: Query<&mut Editor, With<MainEditor>>,
    mut redraw: MessageWriter<RequestRedraw>,
    mut copies: MessageWriter<CopyToClipboard>,
    mut clipboard: Option<ResMut<bevy::clipboard::Clipboard>>,
) {
    if pending.0.is_empty() && ui.deferred.is_empty() {
        return;
    }
    let Ok(mut editor) = editor.single_mut() else {
        return;
    };
    for (action, args, target) in std::mem::take(&mut ui.deferred) {
        if target != client.focused_agent() {
            client.notes.push("focus changed; action cancelled".into());
            continue;
        }
        if let Effect::Copy(text) =
            ui.run(action, &args, &mut client, editor.bypass_change_detection())
        {
            copies.write(CopyToClipboard(text));
        }
        redraw.write(RequestRedraw);
    }
    let mut committed = false;
    let input = std::mem::take(&mut pending.0);
    for item in input {
        let effect = match &item {
            KeyInput::Event(TermEvent::FocusLost) => {
                ui.focus_lost();
                Effect::Pass
            }
            KeyInput::Event(TermEvent::Paste(text)) => {
                committed = true;
                if ui.paste(text) {
                    Effect::Handled
                } else if client.mode == Mode::Normal {
                    // Pasting in Normal mode types into the draft.
                    client.mode = Mode::Insert;
                    Effect::Pass
                } else {
                    Effect::Pass
                }
            }
            KeyInput::Event(TermEvent::Key(key)) if key.kind != KeyEventKind::Release => {
                if ui.picker.as_ref().is_some_and(|picker| picker.secret)
                    && key.code == rig_tui::crossterm::event::KeyCode::Char('v')
                    && key.modifiers == rig_tui::crossterm::event::KeyModifiers::CONTROL
                {
                    if let Some(clip) = clipboard.as_deref_mut()
                        && let Some(Ok(text)) = clip.fetch_text().poll_result()
                    {
                        ui.paste(&text);
                        redraw.write(RequestRedraw);
                    }
                    continue;
                }
                let composing = ime.ime_composing || committed;
                if composing
                    && client.mode == Mode::Insert
                    && ui.prompt.is_none()
                    && ui.picker.is_none()
                {
                    Effect::Pass
                } else {
                    ui.key(key, &mut client, editor.bypass_change_detection())
                }
            }
            _ => Effect::Pass,
        };
        match effect {
            Effect::Pass => pending.0.push(item),
            Effect::Handled => {
                redraw.write(RequestRedraw);
            }
            Effect::Copy(text) => {
                copies.write(CopyToClipboard(text));
                redraw.write(RequestRedraw);
            }
        }
    }
    editor.set_changed();
}

/// Keeps the editor mirroring the focused recipient's draft: on focus
/// change the old draft keeps the editor's text and the new one's loads.
pub(crate) fn sync_editor(
    mut client: ResMut<NativeClient>,
    mut ui: ResMut<ClientUi>,
    mut editor: Query<&mut Editor, With<MainEditor>>,
) {
    let Ok(mut editor) = editor.single_mut() else {
        return;
    };
    let client = client.bypass_change_detection();
    let ui = ui.bypass_change_detection();
    // A consumed editor mirror is not fresh, unbound keyboard input.
    if std::mem::take(&mut ui.reset_editor) {
        editor.bypass_change_detection().take();
    }
    let want = match client
        .panes
        .as_ref()
        .and_then(|p| p.focused())
        .map(|p| &p.buffer)
    {
        Some(Buffer::Draft(id)) => client.drafts.get(*id).map(|d| d.id),
        Some(_) => client
            .focused_agent()
            .and_then(|r| client.drafts.for_recipient(&r).map(|d| d.id)),
        None => None,
    };
    // If voice edited this draft during Update, the newer revision wins.
    // Keep its identity until now so a send in the same frame can retire it.
    let bound = ui
        .bound
        .filter(|(id, revision)| {
            client
                .drafts
                .get(*id)
                .is_some_and(|d| d.revision == *revision)
        })
        .map(|(id, _)| id);
    if bound.is_some() && bound == want {
        if editor.is_changed() {
            ui.save_draft(client, &editor);
        }
        return;
    }
    if bound.is_some() {
        // Leaving a draft: it keeps the editor's text.
        ui.save_draft(client, &editor);
    } else if want.is_none() && !editor.text().is_empty() {
        // Typing with no draft yet makes the focused recipient's.
        ui.save_draft(client, &editor);
        return;
    }
    ui.bound = want
        .and_then(|id| client.drafts.get(id))
        .map(|d| (d.id, d.revision));
    let text = want
        .and_then(|id| client.drafts.get(id))
        .map(|d| d.text.clone())
        .unwrap_or_default();
    if editor.text() != text {
        // `take` then `set`: the old text belongs to its draft, not history.
        editor.bypass_change_detection().take();
        editor.bypass_change_detection().set(text);
    }
}

fn draw(
    report: Option<Res<crate::report::Pending>>,
    voice: Option<Res<crate::voice::VoiceBridge>>,
    mut client: ResMut<NativeClient>,
    ui: Res<ClientUi>,
    mut areas: ResMut<PaneAreas>,
    mut panels: Query<&mut PanelCanvas, With<ClientPanesPanel>>,
) {
    let Ok(mut canvas) = panels.single_mut() else {
        return;
    };
    let full = canvas.area();
    if full.width == 0 || full.height < 2 {
        return;
    }
    let client = client.bypass_change_detection();
    let body = Rect::new(full.x, full.y, full.width, full.height - 1);
    let rail = Rect::new(full.x, full.y + full.height - 1, full.width, 1);
    let mut drawn = Vec::new();
    let search = ui.search.as_ref().map(|(s, _)| s.to_lowercase());
    let unit = Area {
        x: 0.0,
        y: 0.0,
        w: 1.0,
        h: 1.0,
    };
    let layout = client.panes.as_ref().map(|p| (p.layout(unit), p.focus()));
    if let Some((layout, focus)) = layout {
        for (id, area) in layout {
            let Some(buffer) = client
                .panes
                .as_ref()
                .and_then(|p| p.pane(id))
                .map(|p| p.buffer.clone())
            else {
                continue;
            };
            let rect = cell_rect(body, area);
            let title = buffer_title(client, &buffer);
            let height = rect.height.saturating_sub(2) as usize;
            let Some(pane) = client.panes.as_mut().and_then(|p| p.pane_mut_by_id(id)) else {
                continue;
            };
            pane.width = usize::from(rect.width.saturating_sub(2));
            let shape = pane.clone();
            let mut lines = pane_lines(client, &shape);
            let Some(pane) = client.panes.as_mut().and_then(|p| p.pane_mut_by_id(id)) else {
                continue;
            };
            let top = pane.fit(lines.len(), height);
            // The overview always shows which row its keys act on.
            let point = (pane.cursor.is_some() || buffer == Buffer::Sessions)
                .then(|| pane.point(lines.len()));
            let selection = pane.selection(lines.len());
            for (n, line) in lines.iter_mut().enumerate() {
                let selected = selection.is_some_and(|(a, b)| (a..=b).contains(&n));
                if selected {
                    *line = line
                        .clone()
                        .style(Style::default().bg(Color::Rgb(50, 60, 90)));
                } else if point == Some(n) && id == focus {
                    *line = line
                        .clone()
                        .style(Style::default().bg(Color::Rgb(40, 40, 48)));
                }
                if let Some(needle) = search.as_deref()
                    && !needle.is_empty()
                    && line.to_string().to_lowercase().contains(needle)
                {
                    *line = line
                        .clone()
                        .patch_style(Style::default().add_modifier(Modifier::UNDERLINED));
                }
            }
            let shown: Vec<Line> = lines.into_iter().skip(top).take(height).collect();
            let style = if id == focus {
                Style::default().fg(Color::Cyan)
            } else {
                Style::default().fg(Color::DarkGray)
            };
            Paragraph::new(shown)
                .block(
                    Block::default()
                        .borders(Borders::ALL)
                        .border_style(style)
                        .title(title),
                )
                .render(rect, canvas.buffer_mut());
            drawn.push((id, buffer, rect));
        }
    } else {
        Paragraph::new("No live Rig sessions yet. `:new [path]` starts one; `:connect <host>` attaches a host.")
            .render(body, canvas.buffer_mut());
    }
    if let Some(picker) = &ui.picker {
        let modal = draw_picker(picker, body, canvas.buffer_mut());
        // The picker is in the terminal texture, below Bevy image nodes.
        // Suspend only the overlays that would obscure it.
        drawn.retain(|(_, _, rect)| !modal.intersects(*rect));
    }
    areas.0 = drawn;
    let text = rail_text(client, &ui);
    let text = voice
        .as_ref()
        .filter(|_| !report.as_ref().is_some_and(|r| r.busy()))
        .and_then(|v| v.rail_line())
        .map_or(text.clone(), |v| format!("{v} │ {text}"));
    Paragraph::new(text).render(rail, canvas.buffer_mut());
}

fn draw_picker(
    picker: &super::picker::Picker,
    body: Rect,
    buf: &mut ratatui::buffer::Buffer,
) -> Rect {
    let width = body.width.saturating_sub(4).clamp(20, 80).min(body.width);
    let height = body.height.saturating_sub(2).clamp(4, 20).min(body.height);
    let area = Rect::new(
        body.x + (body.width - width) / 2,
        body.y + (body.height - height) / 3,
        width,
        height,
    );
    Clear.render(area, buf);
    let owner = matches!(picker.source, PickSource::Owner { .. });
    let query = if picker.secret {
        "•".repeat(picker.query.text().chars().count())
    } else {
        picker.query.text().to_owned()
    };
    let mut lines = Vec::new();
    if !picker.body.is_empty() {
        for l in picker.body.lines().take(3) {
            lines.push(Line::styled(l.to_owned(), Style::default().fg(Color::Gray)));
        }
    }
    lines.push(Line::from(vec![
        Span::styled("> ", Style::default().fg(Color::Cyan)),
        Span::raw(query),
    ]));
    let shown = picker.shown();
    let room = (area.height as usize).saturating_sub(lines.len() + 3);
    let first = picker.selected.saturating_sub(room.saturating_sub(1));
    for (pos, &i) in shown.iter().enumerate().skip(first).take(room) {
        let Some(item) = picker.items.get(i) else {
            continue;
        };
        let tick = if picker.multiple {
            if item.checked { "[x] " } else { "[ ] " }
        } else {
            ""
        };
        let indent = if item.parent.is_some() { "  " } else { "" };
        let mut spans = vec![Span::raw(format!("{indent}{tick}{}", item.label))];
        if let Some(detail) = &item.detail {
            spans.push(Span::styled(
                format!("  {detail}"),
                Style::default().fg(Color::DarkGray),
            ));
        }
        let mut line = Line::from(spans);
        if pos == picker.selected {
            line = line.style(Style::default().bg(Color::Rgb(50, 60, 90)));
        }
        lines.push(line);
    }
    if shown.is_empty() {
        let none = if picker.free_text {
            "(Enter answers with the text typed)"
        } else {
            "(no match)"
        };
        lines.push(Line::styled(none, Style::default().fg(Color::DarkGray)));
    }
    let keys = match (picker.closed_only, picker.multiple) {
        (true, _) => "too large to show here · Esc closes",
        (false, true) => "Tab tick · Enter answer · Esc close",
        (false, false) if owner => "Enter answer · Esc close",
        (false, false) => "Enter choose · Esc back",
    };
    lines.push(Line::styled(keys, Style::default().fg(Color::DarkGray)));
    Paragraph::new(lines)
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::Yellow))
                .title(format!(" {} ", picker.title)),
        )
        .render(area, buf);
    area
}

fn cell_rect(body: Rect, area: Area) -> Rect {
    let x = body.x + (area.x * f32::from(body.width)).round() as u16;
    let y = body.y + (area.y * f32::from(body.height)).round() as u16;
    let right = body.x + ((area.x + area.w) * f32::from(body.width)).round() as u16;
    let bottom = body.y + ((area.y + area.h) * f32::from(body.height)).round() as u16;
    Rect::new(x, y, right.saturating_sub(x), bottom.saturating_sub(y))
}

fn buffer_title(client: &Client, buffer: &Buffer) -> String {
    match buffer {
        Buffer::Transcript { session, agent } | Buffer::Desktop { session, agent } => {
            let slot = client.slot(session);
            let name = slot
                .and_then(|s| s.agent(agent))
                .map_or(agent.as_str(), |a| a.name.as_str());
            let label = slot.map_or(session.as_str(), |s| s.info.label.as_str());
            let status = slot.map_or("detached", project::status_word);
            let kind = if matches!(buffer, Buffer::Desktop { .. }) {
                " desktop"
            } else {
                ""
            };
            let route = match slot {
                Some(s) if s.info.host != "local" => match s.relayed {
                    Some(true) => " · iroh relay",
                    Some(false) => " · iroh direct",
                    None => " · iroh ?",
                },
                _ => "",
            };
            format!(" {name}{kind} @ {label} · {status}{route} ")
        }
        Buffer::Draft(id) => format!(" draft {id} "),
        Buffer::Sessions => {
            let agents: usize = client
                .slots()
                .iter()
                .filter_map(|s| s.state.as_ref())
                .map(|s| s.agents.len())
                .sum();
            format!(
                " agents {agents}/{} sessions · RET open · d desktop · xx stop ",
                client.slots().len()
            )
        }
    }
}

pub(super) fn rail_text(client: &Client, ui: &ClientUi) -> String {
    if let Some((kind, line)) = &ui.prompt {
        let lead = match kind {
            PromptKind::Command => ":",
            PromptKind::Slash(_) => "/",
            PromptKind::Arguments { address, field, .. } => {
                let hint = field.as_deref().unwrap_or("JSON");
                return format!("{address} · {hint}: {}", line.text());
            }
            PromptKind::Search { forward: true } => "/",
            PromptKind::Search { forward: false } => "?",
        };
        let more = if ui.completions.is_empty() {
            String::new()
        } else {
            format!("   {}", ui.completions.join("  "))
        };
        return format!("{lead}{}{more}", line.text());
    }
    let mode = match client.mode {
        Mode::Insert => "INSERT",
        Mode::Normal
            if client
                .panes
                .as_ref()
                .and_then(|p| p.focused())
                .is_some_and(|p| p.anchor.is_some()) =>
        {
            "VISUAL"
        }
        Mode::Normal => "NORMAL",
    };
    let to = client
        .focused_agent()
        .map(|r| {
            let name = client
                .slot(&r.session)
                .and_then(|s| s.agent(&r.agent))
                .map_or(r.agent.clone(), |a| a.name.clone());
            format!("→ {name}")
        })
        .unwrap_or_default();
    let which: String = if ui.which_key.is_empty() {
        String::new()
    } else {
        let next: Vec<String> = ui
            .which_key
            .iter()
            .map(|(k, h)| format!("{k}:{h}"))
            .collect();
        format!("{} … {}", ui.keys.typed(), next.join("  "))
    };
    let focus = client.focused_agent();
    let last = client
        .requests
        .iter()
        .rfind(|r| focus.as_ref().is_some_and(|to| r.session == to.session))
        .map(|r| match &r.outcome {
            rig_native_client::Outcome::Returned(value) => {
                let text = value
                    .get("fallback")
                    .and_then(serde_json::Value::as_str)
                    .or_else(|| value.as_str())
                    .map_or_else(|| value.to_string(), str::to_owned);
                format!("{} · {}", r.summary, text)
            }
            other => format!("{} {}", r.summary, other.label()),
        })
        .unwrap_or_default();
    let note = client.notes.last().cloned().unwrap_or_default();
    [mode.to_owned(), to, which, last, note]
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" │ ")
}
