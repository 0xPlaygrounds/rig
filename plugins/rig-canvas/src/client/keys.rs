//! Keyboard handling over plain values: the client, its UI state and the
//! real `rig-tui` editor. The Bevy glue only feeds keys in and applies the
//! [`Effect`]s, so every path here is testable without a window.

use std::collections::{BTreeMap, BTreeSet};

use rig_tui::Editor;
use rig_tui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use super::draft::Recipient;
use super::ops::{Action, CATALOG, Edit, KeySeq, Keyed};
use super::panes::Buffer;
use super::picker::{Accepted, PickItem, PickKey, PickSource, Picker};
use super::prompt::{Binding, LineInput, PromptKind, complete};
use super::{Client, CommandLine, Job, Mode, SendError, VoiceOp, project};

/// The window's keyboard state beside the client.
#[derive(bevy::prelude::Resource, Default)]
pub struct ClientUi {
    /// Actions that need the editor, queued by callers without it (voice),
    /// run on the next key-routing pass in order.
    pub deferred: Vec<(Action, String, Option<Recipient>)>,
    /// The Normal-mode sequence in progress.
    pub keys: KeySeq,
    /// Continuations of the sequence in progress (which-key).
    pub which_key: Vec<(String, &'static str)>,
    /// The `:` or `/` prompt, while open.
    pub prompt: Option<(PromptKind, LineInput)>,
    /// `:` completions offered for the prompt's first word.
    pub completions: Vec<String>,
    /// The open picker.
    pub picker: Option<Picker>,
    /// Owner pickers answered or closed here, by id, at the revision acted
    /// on, so they are not reopened while the owner catches up.
    pub answered: BTreeMap<String, u64>,
    /// A voice operation consumed the editor's draft outside the key pass.
    pub(crate) reset_editor: bool,
    /// The draft the editor mirrors, and the revision it last saw.
    pub bound: Option<(u64, u64)>,
    /// The last search and its direction.
    pub search: Option<(String, bool)>,
    /// The yank register: memory only, dropped with its session.
    pub register: Option<Register>,
    /// Undo and redo snapshots per draft: memory only.
    pub history: BTreeMap<u64, (Vec<String>, Vec<String>)>,
    /// Owner sessions whose text is held in the register.
    pub tainted: BTreeSet<String>,
    /// An overview `x` waiting for a second `x`: the agent and the turn
    /// the user saw. Any other key cancels.
    pub confirm_stop: Option<(Recipient, Option<String>)>,
}

/// Copied text and the session it came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Register {
    /// The text.
    pub text: String,
    /// The session whose buffer it was copied from, if any.
    pub session: Option<String>,
}

/// What the glue must do after a key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Effect {
    /// Leave the key for the `rig-tui` editor.
    Pass,
    /// Handled.
    Handled,
    /// Handled; put this text on the system clipboard (an explicit export).
    Copy(String),
}

const UNDO_DEPTH: usize = 100;

/// The lines of the focused pane, as drawn, as plain text.
pub fn focused_lines(client: &Client) -> Vec<String> {
    let Some(pane) = client.panes.as_ref().and_then(|p| p.focused()) else {
        return Vec::new();
    };
    pane_lines(client, pane)
        .iter()
        .map(ToString::to_string)
        .collect()
}

/// A pane's lines as drawn: transcripts and drafts wrapped to its width,
/// so the point and scrolling count the rows a person sees. Overview rows
/// stay one per agent.
pub fn pane_lines(client: &Client, pane: &super::panes::Pane) -> Vec<ratatui::text::Line<'static>> {
    let lines = buffer_lines(client, &pane.buffer);
    match pane.buffer {
        Buffer::Transcript { .. } | Buffer::Draft(_) if pane.width > 0 => {
            rig_tui::wrap::wrap_all(&lines, pane.width)
        }
        _ => lines,
    }
}

/// A buffer's lines.
pub fn buffer_lines(client: &Client, buffer: &Buffer) -> Vec<ratatui::text::Line<'static>> {
    use ratatui::text::Line;
    match buffer {
        Buffer::Transcript { session, agent } => client
            .slot(session)
            .and_then(|slot| slot.agent(agent))
            .map(project::agent_lines)
            .unwrap_or_else(|| vec![Line::from("(waiting for the owner)")]),
        Buffer::Draft(id) => client
            .drafts
            .get(*id)
            .map(|draft| project::draft_lines(client, draft))
            .unwrap_or_else(|| vec![Line::from("(draft sent or discarded)")]),
        Buffer::Sessions => super::overview::lines(client, now_ms()),
        // The live image is drawn over this pane once the agent has a desktop.
        Buffer::Desktop { session, agent }
            if client
                .desktops_shown
                .contains(&(session.clone(), agent.clone())) =>
        {
            Vec::new()
        }
        Buffer::Desktop { .. } => vec![Line::from(
            "No desktop yet. It appears here when this agent uses its desktop tool.",
        )],
    }
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

/// The session the focused pane's buffer belongs to.
fn focused_session(client: &Client) -> Option<String> {
    match &client.panes.as_ref()?.focused()?.buffer {
        Buffer::Transcript { session, .. } | Buffer::Desktop { session, .. } => {
            Some(session.clone())
        }
        Buffer::Draft(id) => client.drafts.get(*id).map(|d| d.recipient.session.clone()),
        Buffer::Sessions => None,
    }
}

impl ClientUi {
    /// Handles one key press.
    pub fn key(&mut self, key: &KeyEvent, client: &mut Client, editor: &mut Editor) -> Effect {
        if self.picker.is_some() {
            return self.picker_key(key, client, editor);
        }
        if self.prompt.is_some() {
            return self.prompt_key(key, client, editor);
        }
        // Ctrl-C keeps its ordinary meaning in every mode.
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
            return Effect::Pass;
        }
        match client.mode {
            Mode::Insert => self.insert_key(key, client, editor),
            Mode::Normal => self.normal_key(key, client, editor),
        }
    }

    /// Focus left the window: abandon partial sequences, keep everything else.
    pub fn focus_lost(&mut self) {
        self.keys.reset();
        self.which_key.clear();
    }

    fn insert_key(&mut self, key: &KeyEvent, client: &mut Client, editor: &mut Editor) -> Effect {
        match key.code {
            KeyCode::Char('/') if key.modifiers.is_empty() && editor.is_empty() => {
                self.prompt = Some((
                    PromptKind::Slash(Binding::current(client)),
                    LineInput::default(),
                ));
                self.completions.clear();
                Effect::Handled
            }
            KeyCode::Esc => {
                self.save_draft(client, editor);
                client.mode = Mode::Normal;
                Effect::Handled
            }
            KeyCode::Enter if key.modifiers.is_empty() => {
                self.send(client, editor);
                Effect::Handled
            }
            _ => Effect::Pass,
        }
    }

    /// Sends the editor's text as the focused recipient's draft.
    pub fn send(&mut self, client: &mut Client, editor: &mut Editor) {
        if editor.text().trim().is_empty() {
            return;
        }
        let Some(id) = self
            .bound
            .map(|(id, _)| id)
            .or_else(|| client.draft_for_focus())
        else {
            client.notes.push("no agent to send to".to_owned());
            return;
        };
        let revision = client.drafts.get(id).map_or(0, |d| d.revision);
        let sent = client
            .drafts
            .set_text(id, revision, editor.text())
            .map_err(SendError::Draft)
            .and_then(|revision| client.send_draft(id, revision));
        match sent {
            Ok(_) => {
                // `take`, not `clear`: the text is sent, not dropped to history.
                editor.take();
                self.history.remove(&id);
                self.bound = None;
            }
            Err(err) => client.notes.push(err.to_string()),
        }
    }

    /// Keys of the overview's rows, before global bindings: `RET`/`o` open,
    /// `d` desktop, `x` asks to stop and a second `x` stops. Only when no
    /// sequence is in progress, so `SPC`-prefixed keys still work.
    fn overview_key(&mut self, key: &KeyEvent, client: &mut Client) -> Option<Effect> {
        let confirm = self.confirm_stop.take();
        if !key.modifiers.is_empty() && key.modifiers != KeyModifiers::SHIFT {
            return None;
        }
        if !self.keys.typed().is_empty() {
            return None;
        }
        let row = client.overview_row()?;
        match key.code {
            KeyCode::Enter | KeyCode::Char('o') => {
                if !client.open_row(&row, false) {
                    client.notes.push("nothing to open yet".to_owned());
                }
            }
            KeyCode::Char('d') => {
                if !client.open_row(&row, true) {
                    client.notes.push("no agent on this row".to_owned());
                }
            }
            KeyCode::Char('x') => match (confirm, row.recipient()) {
                (Some((to, turn)), Some(now)) if &to == now => {
                    if let Err(err) = client.stop_agent(&to, turn) {
                        client.notes.push(err.to_string());
                    }
                }
                (_, Some(to)) => {
                    let agent = client
                        .slot(&to.session)
                        .and_then(|s| s.agent(&to.agent))
                        .map(|a| (a.name.clone(), a.working, a.turn.clone()));
                    match agent {
                        Some((name, true, turn)) => {
                            client.notes.push(format!(
                                "stop {name}'s turn? x again to stop, any other key keeps it"
                            ));
                            self.confirm_stop = Some((to.clone(), turn));
                        }
                        Some((name, false, _)) => client.notes.push(format!("{name} is idle")),
                        None => {}
                    }
                }
                (_, None) => client.notes.push("no agent on this row".to_owned()),
            },
            _ => {
                if confirm.is_some() {
                    client.notes.push("not stopped".to_owned());
                }
                return None;
            }
        }
        Some(Effect::Handled)
    }

    fn normal_key(&mut self, key: &KeyEvent, client: &mut Client, editor: &mut Editor) -> Effect {
        if let Some(effect) = self.overview_key(key, client) {
            return effect;
        }
        if key.code == KeyCode::Esc {
            self.keys.reset();
            self.which_key.clear();
            if let Some(panes) = &mut client.panes
                && panes.focused().is_some_and(|p| p.anchor.is_some())
            {
                panes.toggle_visual(0);
            }
            return Effect::Handled;
        }
        let Some(name) = key_name(key) else {
            return Effect::Handled;
        };
        match self.keys.feed(&name) {
            Keyed::Run(action) => {
                self.which_key.clear();
                self.run(action, "", client, editor)
            }
            Keyed::Pending(next) => {
                self.which_key = next;
                Effect::Handled
            }
            Keyed::Unbound => {
                self.which_key.clear();
                Effect::Handled
            }
        }
    }

    fn prompt_key(&mut self, key: &KeyEvent, client: &mut Client, editor: &mut Editor) -> Effect {
        let Some((kind, line)) = &mut self.prompt else {
            return Effect::Pass;
        };
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Esc => {
                self.prompt = None;
                self.completions.clear();
            }
            KeyCode::Enter => {
                let text = line.text().to_owned();
                let kind = kind.clone();
                self.prompt = None;
                self.completions.clear();
                match kind {
                    PromptKind::Command => return self.command(&text, client, editor),
                    PromptKind::Slash(bound) => {
                        if bound.is_none() || bound != Binding::current(client) {
                            client.notes.push(
                                "Session not ready or changed; type the command again".into(),
                            );
                        } else if !text.is_empty() {
                            let name = text.split_whitespace().next().unwrap_or_default();
                            if matches!(name, "login" | "logout")
                                && client
                                    .focused_agent()
                                    .and_then(|r| client.slot(&r.session))
                                    .is_some_and(super::Slot::is_remote)
                            {
                                client.notes.push("Sign in from a local session. For the remote host explicitly use :owner:login or :owner:logout".into());
                            } else {
                                return self.command(&format!("owner:{text}"), client, editor);
                            }
                        }
                    }
                    PromptKind::Arguments {
                        binding,
                        address,
                        field,
                    } => {
                        if Binding::current(client).as_ref() != Some(&binding) {
                            client
                                .notes
                                .push("Operation target changed; select it again".into());
                            return Effect::Handled;
                        }
                        let params = match field {
                            Some(key) => serde_json::json!({(key):text}).to_string(),
                            None => text,
                        };
                        return self.command(&format!("invoke {address} {params}"), client, editor);
                    }
                    PromptKind::Search { forward } => {
                        if !text.is_empty() {
                            self.search = Some((text, forward));
                        }
                        self.find(client, true);
                    }
                }
            }
            KeyCode::Tab if matches!(kind, PromptKind::Command | PromptKind::Slash(_)) => {
                let typed = line.text().to_owned();
                if !typed.contains(' ') {
                    let names = if matches!(kind, PromptKind::Slash(_)) {
                        client
                            .focused_state()
                            .into_iter()
                            .flat_map(|state| &state.commands)
                            .map(|cmd| cmd.name.clone())
                            .collect()
                    } else {
                        command_names(client)
                    };
                    let (common, matches) = complete(&typed, names.iter().map(String::as_str));
                    line.set(if matches.len() == 1 {
                        format!("{common} ")
                    } else {
                        common
                    });
                    self.completions = matches;
                }
            }
            KeyCode::Backspace => {
                if !line.backspace() {
                    self.prompt = None;
                }
                self.completions.clear();
            }
            // `/ ` and paths such as `/etc/hosts` are ordinary text, not commands.
            KeyCode::Char(c)
                if matches!(kind, PromptKind::Slash(_))
                    && !ctrl
                    && ((c == '/' && !line.text().contains(' '))
                        || (c == ' ' && line.text().is_empty())) =>
            {
                line.insert(c.encode_utf8(&mut [0; 4]));
                editor.insert(&format!("/{}", line.text()));
                self.prompt = None;
                self.completions.clear();
            }
            KeyCode::Char('w') if ctrl => line.delete_word(),
            KeyCode::Char('u') if ctrl => line.set(""),
            KeyCode::Delete => line.delete(),
            KeyCode::Left => line.left(),
            KeyCode::Right => line.right(),
            KeyCode::Home => line.home(),
            KeyCode::End => line.end(),
            KeyCode::Char(c) if !ctrl => {
                line.insert(c.encode_utf8(&mut [0; 4]));
                self.completions.clear();
            }
            _ => {}
        }
        Effect::Handled
    }

    /// Text pasted (or committed by an IME) while a prompt or picker is open.
    pub fn paste(&mut self, text: &str) -> bool {
        let one_line = text.replace(['\n', '\r'], " ");
        if let Some(picker) = &mut self.picker {
            picker.query.insert(&one_line);
            picker.refilter();
            return true;
        }
        if let Some((_, line)) = &mut self.prompt {
            line.insert(&one_line);
            return true;
        }
        false
    }

    fn picker_key(&mut self, key: &KeyEvent, client: &mut Client, editor: &mut Editor) -> Effect {
        let Some(picker) = &mut self.picker else {
            return Effect::Pass;
        };
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Esc => {
                let picker = self.picker.take();
                if let Some(Picker {
                    source:
                        PickSource::Owner {
                            session,
                            picker,
                            revision,
                        },
                    ..
                }) = picker
                {
                    self.answered.insert(picker.clone(), revision);
                    if let Err(err) = client.close_picker(&session, &picker, revision) {
                        client.notes.push(err.to_string());
                    }
                }
            }
            KeyCode::Enter => {
                let accepted = picker.accept();
                return self.accepted(accepted, client, editor);
            }
            KeyCode::Down => picker.step(1),
            KeyCode::Up => picker.step(-1),
            KeyCode::Char('n' | 'j') if ctrl => picker.step(1),
            KeyCode::Char('p' | 'k') if ctrl => picker.step(-1),
            KeyCode::Tab => picker.toggle(),
            KeyCode::Backspace => {
                picker.query.backspace();
                picker.refilter();
            }
            KeyCode::Char('w') if ctrl => {
                picker.query.delete_word();
                picker.refilter();
            }
            KeyCode::Char('u') if ctrl => {
                picker.query.set("");
                picker.refilter();
            }
            KeyCode::Char(c) if !ctrl => {
                picker.query.insert(c.encode_utf8(&mut [0; 4]));
                picker.refilter();
            }
            _ => {}
        }
        Effect::Handled
    }

    fn accepted(&mut self, accepted: Accepted, client: &mut Client, editor: &mut Editor) -> Effect {
        match accepted {
            Accepted::Nothing => return Effect::Handled,
            Accepted::Owner {
                session,
                picker,
                revision,
                items,
                text,
            } => {
                // Revalidate against what the owner shows now; never retarget.
                let current = client
                    .slot(&session)
                    .and_then(|s| s.state.as_ref())
                    .and_then(|s| s.pickers.iter().find(|p| p.id == picker))
                    .map(|p| p.revision);
                if current != Some(revision) {
                    client
                        .notes
                        .push("the question changed; look again".to_owned());
                    self.picker = None;
                    self.answered.remove(&picker);
                    return Effect::Handled;
                }
                self.answered.insert(picker.clone(), revision);
                self.picker = None;
                if let Err(err) = client.pick_in(&session, &picker, revision, items, text) {
                    client.notes.push(err.to_string());
                }
            }
            Accepted::Client(key) => {
                self.picker = None;
                match key {
                    PickKey::Session(id) => {
                        client.switch_session(&id);
                    }
                    PickKey::Agent { session, agent } => {
                        client.switch_session(&session);
                        client.show_agent(&agent);
                    }
                    PickKey::Buffer(buffer) => {
                        if let Some(panes) = &mut client.panes {
                            panes.visit(buffer);
                        }
                    }
                    PickKey::Draft(id) => {
                        if let Some(panes) = &mut client.panes {
                            panes.visit(Buffer::Draft(id));
                        }
                    }
                    PickKey::Command { name, owner } => {
                        let takes_text = owner
                            && client
                                .focused_state()
                                .and_then(|s| s.commands.iter().find(|c| c.name == name))
                                .is_some_and(|c| c.args == rig_session_protocol::CommandArgs::Text);
                        let name = if owner {
                            format!("owner:{name}")
                        } else {
                            format!("client:{name}")
                        };
                        if takes_text {
                            let mut line = LineInput::default();
                            line.set(format!("{name} "));
                            self.prompt = Some((PromptKind::Command, line));
                        } else {
                            return self.command(&name, client, editor);
                        }
                    }
                    PickKey::Operation { binding, address } => {
                        let op = client.focused_state().and_then(|state| {
                            state.operations.iter().find(|op| op.address() == address)
                        });
                        let Some(op) =
                            op.filter(|_| Binding::current(client).as_ref() == Some(&binding))
                        else {
                            client
                                .notes
                                .push("Operation changed; select it again".into());
                            return Effect::Handled;
                        };
                        if let Some(why) = &op.unavailable {
                            client.notes.push(format!("Unavailable: {why}"));
                            return Effect::Handled;
                        }
                        // A single string needs no JSON syntax. Other schemas use explicit JSON.
                        let field = op
                            .params
                            .get("properties")
                            .and_then(serde_json::Value::as_object)
                            .filter(|fields| fields.len() == 1)
                            .and_then(|fields| fields.iter().next())
                            .filter(|(_, schema)| {
                                schema.get("type").and_then(serde_json::Value::as_str)
                                    == Some("string")
                            })
                            .map(|(key, _)| key.clone());
                        self.prompt = Some((
                            PromptKind::Arguments {
                                binding,
                                address,
                                field,
                            },
                            LineInput::default(),
                        ));
                    }
                    PickKey::Utterance(id) => client.notes.push(format!("Utterance #{id}")),
                    PickKey::Owner(_) => {}
                }
            }
        }
        Effect::Handled
    }

    /// Retire only the matching editor mirror, never a background draft's neighbor.
    pub(crate) fn retire_draft(&mut self, id: u64) {
        self.history.remove(&id);
        if self.bound.is_some_and(|(bound, _)| bound == id) {
            self.bound = None;
            self.reset_editor = true;
        }
    }

    /// Back out of a window-local picker without answering an owner question.
    pub(crate) fn dismiss_local_picker(&mut self) -> bool {
        self.picker
            .take_if(|p| matches!(p.source, PickSource::Client))
            .is_some()
    }

    /// Runs a `:` line.
    pub fn command(&mut self, line: &str, client: &mut Client, editor: &mut Editor) -> Effect {
        match client.command_line(line) {
            Ok(CommandLine::Client(action, args)) => self.run(action, &args, client, editor),
            Ok(CommandLine::Owner(_)) => Effect::Handled,
            Err(SendError::Empty) => Effect::Handled,
            Err(err) => {
                client.notes.push(err.to_string());
                Effect::Handled
            }
        }
    }

    /// Opens the oldest open owner picker of the active session that was
    /// not answered here at its revision, or refreshes or closes the open one.
    pub fn sync_owner_picker(&mut self, client: &Client) {
        let Some(slot) = client.active() else {
            return;
        };
        let session = slot.info.id.clone();
        let pickers = slot
            .state
            .as_ref()
            .map(|s| s.pickers.as_slice())
            .unwrap_or_default();
        // Forget answers to pickers the owner no longer shows.
        self.answered
            .retain(|id, _| pickers.iter().any(|p| &p.id == id));
        if let Some(Picker {
            source:
                PickSource::Owner {
                    picker,
                    revision,
                    session: open_in,
                },
            query,
            ..
        }) = &self.picker
        {
            if open_in != &session {
                return;
            }
            match pickers.iter().find(|p| &p.id == picker) {
                None => self.picker = None,
                Some(now) if now.revision != *revision => {
                    let query = query.clone();
                    let mut fresh = owner_picker(&session, now);
                    if !fresh.secret {
                        fresh.query = query;
                    }
                    self.picker = Some(fresh);
                }
                Some(_) => {}
            }
            return;
        }
        if self.picker.is_some() || self.prompt.is_some() {
            return;
        }
        let next = pickers.iter().find(|p| {
            self.answered
                .get(&p.id)
                .is_none_or(|rev| *rev != p.revision)
        });
        if let Some(p) = next {
            self.picker = Some(owner_picker(&session, p));
        }
    }

    /// Runs a catalog action.
    pub fn run(
        &mut self,
        action: Action,
        args: &str,
        client: &mut Client,
        editor: &mut Editor,
    ) -> Effect {
        let len = focused_lines(client).len();
        let page = 10isize;
        let panes = |client: &mut Client, f: &mut dyn FnMut(&mut super::panes::Panes)| {
            if let Some(panes) = &mut client.panes {
                f(panes);
            }
        };
        match action {
            Action::Insert => {
                self.snapshot(client, editor);
                client.mode = Mode::Insert;
            }
            Action::Connect | Action::VoiceProvider if args.trim().is_empty() => {
                let mut line = LineInput::default();
                line.set(if action == Action::Connect {
                    "client:connect "
                } else {
                    "client:voice-provider "
                });
                self.prompt = Some((PromptKind::Command, line));
            }
            Action::CommandLine => {
                let mut line = LineInput::default();
                line.set(args);
                self.prompt = Some((PromptKind::Command, line));
            }
            Action::Search(forward) => {
                self.prompt = Some((PromptKind::Search { forward }, LineInput::default()));
            }
            Action::SearchNext => self.find(client, true),
            Action::SearchPrev => self.find(client, false),
            Action::ScrollUp => panes(client, &mut |p| p.move_point(-1, len)),
            Action::ScrollDown => panes(client, &mut |p| p.move_point(1, len)),
            Action::HalfPageUp => panes(client, &mut |p| p.move_point(-page, len)),
            Action::HalfPageDown => panes(client, &mut |p| p.move_point(page, len)),
            Action::Top => panes(client, &mut |p| p.set_point(Some(0))),
            Action::Bottom => panes(client, &mut |p| p.set_point(None)),
            Action::Visual => panes(client, &mut |p| p.toggle_visual(len)),
            Action::Yank => return self.yank(client),
            Action::Put => self.put(client, editor),
            Action::Edit(edit) => self.edit(edit, client, editor),
            Action::Undo => self.undo(client, editor, true),
            Action::Redo => self.undo(client, editor, false),
            Action::SessionPick if args.is_empty() => self.picker = Some(session_picker(client)),
            Action::WorkerModel => return self.command("owner:model", client, editor),
            Action::AgentPick if args.is_empty() => self.picker = Some(agent_picker(client)),
            Action::BufferPick => self.picker = Some(buffer_picker(client)),
            Action::DraftPick => self.picker = Some(draft_picker(client)),
            Action::CommandSearch => {
                self.picker = Some(command_picker(client, &self.keys.bindings))
            }
            Action::OwnerPicker => {
                self.answered.clear();
                self.sync_owner_picker(client);
                if self.picker.is_none() {
                    client.notes.push("no open question".to_owned());
                }
            }
            Action::DraftSend => {
                self.save_draft(client, editor);
                self.send(client, editor);
            }
            Action::DraftDiscard => {
                if let Some((id, _)) = self.bound.take() {
                    client.discard_draft(id);
                    self.history.remove(&id);
                    editor.take();
                }
            }
            Action::DraftNew => {
                self.save_draft(client, editor);
                if let Some(recipient) = client.focused_agent() {
                    let name = (!args.is_empty()).then(|| args.to_owned());
                    let id = client.drafts.create(recipient, name);
                    panes(client, &mut |p| p.visit(Buffer::Draft(id)));
                    self.bound = Some((id, 0));
                    editor.take();
                }
            }
            Action::Detach => {
                self.save_draft(client, editor);
                if let Some(id) =
                    focused_session(client).or_else(|| client.active().map(|s| s.info.id.clone()))
                {
                    let unsent = client
                        .drafts
                        .iter()
                        .filter(|draft| draft.recipient.session == id && !draft.text.is_empty())
                        .count();
                    if unsent > 0 && args.trim() != "discard" {
                        client.notes.push(format!(
                            "{unsent} unsent draft(s); :client:detach discard to discard and detach"
                        ));
                        return Effect::Handled;
                    }
                    let dropped = client.detach(&id);
                    if dropped > 0 {
                        client
                            .notes
                            .push(format!("discarded {dropped} unsent draft(s)"));
                    }
                    self.forget_session(&id, client);
                    self.bound = None;
                    editor.take();
                }
            }
            other => run_plain(other, args, client),
        }
        Effect::Handled
    }

    /// Drops window-local material that came from `session`.
    pub fn forget_session(&mut self, session: &str, client: &Client) {
        if self
            .register
            .as_ref()
            .is_some_and(|r| r.session.as_deref() == Some(session))
        {
            self.register = None;
        }
        if matches!(&self.prompt, Some((PromptKind::Arguments { binding,.. } | PromptKind::Slash(Some(binding)),_)) if binding.recipient.session == session)
        {
            self.prompt = None;
        }
        self.tainted.remove(session);
        self.search = None;
        self.completions.clear();
        self.deferred
            .retain(|(_, _, target)| target.as_ref().is_none_or(|r| r.session != session));
        self.history
            .retain(|id, _| client.drafts.get(*id).is_some());
        if let Some(Picker {
            source: PickSource::Owner { session: s, .. },
            ..
        }) = &self.picker
            && s == session
        {
            self.picker = None;
        }
    }

    fn find(&mut self, client: &mut Client, same: bool) {
        let Some((needle, forward)) = self.search.clone() else {
            return;
        };
        let forward = forward == same;
        let lines = focused_lines(client);
        let Some(panes) = &mut client.panes else {
            return;
        };
        let Some(pane) = panes.focused() else {
            return;
        };
        let from = pane.point(lines.len());
        let needle = needle.to_lowercase();
        let hit = |i: &usize| {
            lines
                .get(*i)
                .is_some_and(|l| l.to_lowercase().contains(&needle))
        };
        let len = lines.len();
        let order: Vec<usize> = if forward {
            (from + 1..len)
                .chain(0..=from.min(len.saturating_sub(1)))
                .collect()
        } else {
            (0..from).rev().chain((from..len).rev()).collect()
        };
        match order.iter().find(|i| hit(i)) {
            Some(&line) => panes.set_point(Some(line)),
            None => client.notes.push(format!("not found: {needle}")),
        }
    }

    fn yank(&mut self, client: &mut Client) -> Effect {
        let lines = focused_lines(client);
        let session = focused_session(client);
        let Some(panes) = &mut client.panes else {
            return Effect::Handled;
        };
        let Some(pane) = panes.focused() else {
            return Effect::Handled;
        };
        let (start, end) = pane.selection(lines.len()).unwrap_or_else(|| {
            let p = pane.point(lines.len());
            (p, p)
        });
        let text = lines
            .get(start..=end.min(lines.len().saturating_sub(1)))
            .map(|l| l.join("\n"))
            .unwrap_or_default();
        if pane.anchor.is_some() {
            panes.toggle_visual(lines.len());
        }
        if text.is_empty() {
            return Effect::Handled;
        }
        if let Some(session) = &session {
            self.tainted.insert(session.clone());
        }
        self.register = Some(Register {
            text: text.clone(),
            session,
        });
        client
            .notes
            .push(format!("copied {} line(s)", end.saturating_sub(start) + 1));
        Effect::Copy(text)
    }

    fn put(&mut self, client: &mut Client, editor: &mut Editor) {
        let Some(register) = self.register.clone() else {
            return;
        };
        // A remote quote only goes into a draft for that same session.
        if let (Some(from), Some(to)) =
            (&register.session, client.focused_agent().map(|r| r.session))
            && from != &to
        {
            client
                .notes
                .push("that copy belongs to another session; not put".to_owned());
            return;
        }
        self.snapshot(client, editor);
        editor.right();
        editor.insert(&register.text);
        self.save_draft(client, editor);
    }

    fn edit(&mut self, edit: Edit, client: &mut Client, editor: &mut Editor) {
        let changes = !matches!(
            edit,
            Edit::Left
                | Edit::Right
                | Edit::WordLeft
                | Edit::WordRight
                | Edit::LineStart
                | Edit::LineEnd
        );
        if changes {
            self.snapshot(client, editor);
        }
        match edit {
            Edit::Left => editor.left(),
            Edit::Right => editor.right(),
            Edit::WordRight => {
                // Vim's `w`: the start of the next word.
                editor.word_right();
                while editor
                    .text()
                    .get(editor.cursor()..)
                    .and_then(|tail| tail.chars().next())
                    .is_some_and(char::is_whitespace)
                {
                    editor.right();
                }
            }
            Edit::WordLeft => editor.word_left(),
            Edit::LineStart => editor.home(),
            Edit::LineEnd => editor.end(),
            Edit::DeleteChar => editor.delete(),
            Edit::Backspace => editor.backspace(),
            Edit::DeleteToEnd => editor.delete_to_line_end(),
            Edit::DeleteWord => editor.delete_word_after(),
            Edit::DeleteLine => delete_line(editor),
            Edit::ChangeWord => {
                editor.delete_word_after();
                client.mode = Mode::Insert;
            }
            Edit::ChangeInnerWord => {
                change_inner_word(editor);
                client.mode = Mode::Insert;
            }
            Edit::ChangeToEnd => {
                editor.delete_to_line_end();
                client.mode = Mode::Insert;
            }
            Edit::AppendEnd => {
                editor.end();
                client.mode = Mode::Insert;
            }
            Edit::InsertStart => {
                editor.home();
                client.mode = Mode::Insert;
            }
        }
        if changes {
            self.save_draft(client, editor);
        }
    }

    /// Records the editor's text as an undo point for the bound draft.
    fn snapshot(&mut self, client: &mut Client, editor: &Editor) {
        let Some(id) = self.bind(client, editor) else {
            return;
        };
        let (undo, redo) = self.history.entry(id).or_default();
        if undo.last().map(String::as_str) != Some(editor.text()) {
            undo.push(editor.text().to_owned());
            if undo.len() > UNDO_DEPTH {
                undo.remove(0);
            }
        }
        redo.clear();
    }

    fn undo(&mut self, client: &mut Client, editor: &mut Editor, back: bool) {
        let Some(id) = self.bind(client, editor) else {
            return;
        };
        let (undo, redo) = self.history.entry(id).or_default();
        let (from, to) = if back { (undo, redo) } else { (redo, undo) };
        let Some(text) = from.pop() else {
            client.notes.push(
                if back {
                    "already at oldest change"
                } else {
                    "already at newest change"
                }
                .to_owned(),
            );
            return;
        };
        to.push(editor.text().to_owned());
        editor.set(text);
        self.save_draft(client, editor);
    }

    /// The bound draft, binding the focused recipient's (made if none).
    fn bind(&mut self, client: &mut Client, editor: &Editor) -> Option<u64> {
        if let Some((id, _)) = self.bound
            && client.drafts.get(id).is_some()
        {
            return Some(id);
        }
        let id = client.draft_for_focus()?;
        let revision = client.drafts.get(id).map_or(0, |d| d.revision);
        let revision = client
            .drafts
            .set_text(id, revision, editor.text())
            .unwrap_or(revision);
        self.bound = Some((id, revision));
        Some(id)
    }

    /// Writes the editor's text into the bound draft at the revision it saw.
    pub fn save_draft(&mut self, client: &mut Client, editor: &Editor) {
        if let Some((id, revision)) = self.bound {
            match client.drafts.set_text(id, revision, editor.text()) {
                Ok(revision) => self.bound = Some((id, revision)),
                Err(err) => client.notes.push(err.to_string()),
            }
        } else if !editor.text().is_empty() {
            self.bind(client, editor);
        }
    }
}

fn delete_line(editor: &mut Editor) {
    let text = editor.text();
    let at = editor.cursor().min(text.len());
    let start = text
        .get(..at)
        .and_then(|head| head.rfind('\n'))
        .map_or(0, |i| i + 1);
    let end = text
        .get(at..)
        .and_then(|tail| tail.find('\n'))
        .map_or(text.len(), |i| at + i);
    let (remove_start, remove_end, cursor) = if end < text.len() {
        (start, end + 1, start)
    } else if start > 0 {
        let prev = text
            .get(..start - 1)
            .and_then(|head| head.rfind('\n'))
            .map_or(0, |i| i + 1);
        (start - 1, end, prev)
    } else {
        (0, text.len(), 0)
    };
    let mut new = String::with_capacity(text.len());
    new.push_str(text.get(..remove_start).unwrap_or_default());
    new.push_str(text.get(remove_end..).unwrap_or_default());
    editor.set(new);
    editor.set_cursor(cursor);
}

fn change_inner_word(editor: &mut Editor) {
    let text = editor.text();
    let at = editor.cursor().min(text.len());
    let is_word = |c: char| c.is_alphanumeric() || c == '_';
    let start = text
        .get(..at)
        .and_then(|head| head.char_indices().rev().find(|(_, c)| !is_word(*c)))
        .map_or(0, |(i, c)| i + c.len_utf8());
    let end = text
        .get(at..)
        .and_then(|tail| tail.char_indices().find(|(_, c)| !is_word(*c)))
        .map_or(text.len(), |(i, _)| at + i);
    let mut new = String::with_capacity(text.len());
    new.push_str(text.get(..start).unwrap_or_default());
    new.push_str(text.get(end..).unwrap_or_default());
    editor.set(new);
    editor.set_cursor(start);
}

fn command_names(client: &Client) -> Vec<String> {
    let owners = client
        .focused_state()
        .map(|s| s.commands.as_slice())
        .unwrap_or_default();
    let mut names = Vec::new();
    for op in CATALOG {
        if !owners.iter().any(|c| c.name == op.name) {
            names.push(op.name.to_owned());
        }
        names.push(format!("client:{}", op.name));
    }
    for op in owners {
        if super::ops::by_name(&op.name).is_none() {
            names.push(op.name.clone());
        }
        names.push(format!("owner:{}", op.name));
    }
    names
}

/// A crossterm key as a catalog key name: `SPC`, `C-o`, `g`, `Tab`.
pub fn key_name(key: &KeyEvent) -> Option<String> {
    let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
    let base = match key.code {
        KeyCode::Char(' ') => "SPC".to_owned(),
        KeyCode::Char(c) => c.to_string(),
        KeyCode::Tab => "Tab".to_owned(),
        KeyCode::Up => "Up".to_owned(),
        KeyCode::Down => "Down".to_owned(),
        KeyCode::Left => "Left".to_owned(),
        KeyCode::Right => "Right".to_owned(),
        KeyCode::Enter => "RET".to_owned(),
        _ => return None,
    };
    Some(if ctrl { format!("C-{base}") } else { base })
}

fn item(key: PickKey, label: String, detail: Option<String>) -> PickItem {
    PickItem {
        key,
        label,
        detail,
        checked: false,
        parent: None,
    }
}

fn session_picker(client: &Client) -> Picker {
    let items = client
        .slots()
        .iter()
        .map(|slot| {
            item(
                PickKey::Session(slot.info.id.clone()),
                slot.info.label.clone(),
                Some(format!(
                    "{} · {}",
                    slot.info.host,
                    project::status_word(slot)
                )),
            )
        })
        .collect();
    Picker::client("Switch session", items)
}

pub(super) fn agent_picker(client: &Client) -> Picker {
    let items = client
        .active()
        .and_then(|slot| {
            let session = slot.info.id.clone();
            Some(
                slot.state
                    .as_ref()?
                    .agents
                    .iter()
                    .map(|a| {
                        item(
                            PickKey::Agent {
                                session: session.clone(),
                                agent: a.id.clone(),
                            },
                            a.name.clone(),
                            Some(format!(
                                "{}{}",
                                if a.working { "working" } else { "idle" },
                                a.model
                                    .as_deref()
                                    .map(|m| format!(" · {m}"))
                                    .unwrap_or_default()
                            )),
                        )
                    })
                    .collect(),
            )
        })
        .unwrap_or_default();
    Picker::client("Show agent", items)
}

fn buffer_picker(client: &Client) -> Picker {
    let mut items = vec![item(
        PickKey::Buffer(Buffer::Sessions),
        "agents".to_owned(),
        Some("every agent of every session".to_owned()),
    )];
    for slot in client.slots() {
        for agent in slot.state.iter().flat_map(|s| &s.agents) {
            let buffer = Buffer::Transcript {
                session: slot.info.id.clone(),
                agent: agent.id.clone(),
            };
            items.push(item(
                PickKey::Buffer(buffer),
                format!("{} @ {}", agent.name, slot.info.label),
                None,
            ));
        }
    }
    for draft in client.drafts.iter() {
        items.push(item(
            PickKey::Draft(draft.id),
            draft_label(client, draft.id),
            None,
        ));
    }
    Picker::client("Visit buffer", items)
}

fn draft_label(client: &Client, id: u64) -> String {
    let Some(draft) = client.drafts.get(id) else {
        return format!("draft {id}");
    };
    let to = client
        .slot(&draft.recipient.session)
        .and_then(|s| s.agent(&draft.recipient.agent))
        .map_or(draft.recipient.agent.clone(), |a| a.name.clone());
    let name = draft.name.clone().unwrap_or_else(|| format!("draft {id}"));
    format!("{name} → {to}")
}

fn draft_picker(client: &Client) -> Picker {
    let items = client
        .drafts
        .iter()
        .map(|d| {
            let first = d
                .text
                .lines()
                .next()
                .unwrap_or_default()
                .chars()
                .take(60)
                .collect();
            item(PickKey::Draft(d.id), draft_label(client, d.id), Some(first))
        })
        .collect();
    Picker::client("Visit draft", items)
}

fn command_picker(client: &Client, bindings: &super::ops::Bindings) -> Picker {
    let mut items: Vec<PickItem> = CATALOG
        .iter()
        .map(|e| {
            item(
                PickKey::Command {
                    name: e.name.to_owned(),
                    owner: false,
                },
                format!("client:{}", e.name),
                Some(match bindings.keys(e).collect::<Vec<_>>().join(", ") {
                    keys if keys.is_empty() => e.help.to_owned(),
                    keys => format!("{} · {keys}", e.help),
                }),
            )
        })
        .collect();
    if let Some(state) = client.focused_state() {
        for c in &state.commands {
            items.push(item(
                PickKey::Command {
                    name: c.name.clone(),
                    owner: true,
                },
                format!("owner:{}", c.name),
                Some(format!("/{} · {}", c.name, c.help)),
            ));
        }
    }
    if let (Some(binding), Some(state)) = (Binding::current(client), client.focused_state()) {
        for op in &state.operations {
            let address = op.address();
            items.push(item(
                PickKey::Operation {
                    binding: binding.clone(),
                    address: address.clone(),
                },
                address,
                Some(
                    op.unavailable
                        .as_ref()
                        .map_or_else(|| op.help.clone(), |why| format!("unavailable: {why}")),
                ),
            ));
        }
    }
    Picker::client("Run command", items)
}

/// A picker for an owner's question, bound to its id and revision.
pub fn owner_picker(session: &str, p: &rig_session_protocol::Picker) -> Picker {
    let items = p
        .items
        .iter()
        .enumerate()
        .map(|(i, it)| PickItem {
            key: PickKey::Owner(i),
            label: it.label.clone(),
            detail: it.detail.clone(),
            checked: it.checked,
            parent: it.parent,
        })
        .collect();
    let mut picker = Picker::client(p.title.clone(), items);
    picker.source = PickSource::Owner {
        session: session.to_owned(),
        picker: p.id.clone(),
        revision: p.revision,
    };
    picker.body = p.body.clone();
    picker.multiple = p.multiple;
    picker.free_text = p.free_text;
    picker.secret = p.secret;
    picker.closed_only = p.truncated;
    picker.step(0);
    if !p.multiple {
        let at = picker
            .shown()
            .iter()
            .position(|&i| i == p.selected)
            .unwrap_or(0);
        picker.selected = at;
    }
    picker
}

/// Actions that touch neither the editor nor the keyboard state.
pub fn run_plain(action: Action, args: &str, client: &mut Client) {
    let panes = |client: &mut Client, f: &dyn Fn(&mut super::panes::Panes)| {
        if let Some(panes) = &mut client.panes {
            f(panes);
        }
    };
    match action {
        Action::Desktop => {
            if let Some(target) = client.focused_agent() {
                client.show_desktop(&target);
            } else {
                client.notes.push("no focused agent".into());
            }
        }
        Action::Overview => client.show_overview(),
        Action::SessionNext => client.cycle_session(1),
        Action::SessionPrev => client.cycle_session(-1),
        Action::SessionPick => {
            let matches: Vec<String> = client
                .slots()
                .iter()
                .filter(|s| s.info.id == args || s.info.label.contains(args))
                .map(|s| s.info.id.clone())
                .collect();
            match matches.as_slice() {
                [one] => {
                    client.switch_session(one);
                }
                [] => client.notes.push(format!("no session {args}")),
                _ => client
                    .notes
                    .push(format!("{args} matches several sessions")),
            }
        }
        Action::AgentPick => {
            let found: Vec<String> = client
                .active()
                .and_then(|slot| slot.state.as_ref())
                .map(|s| {
                    s.agents
                        .iter()
                        .filter(|a| a.id == args || a.name == args)
                        .map(|a| a.id.clone())
                        .collect()
                })
                .unwrap_or_default();
            match found.as_slice() {
                [one] => {
                    client.show_agent(one);
                }
                [] => client.notes.push(format!("no agent {args}")),
                _ => client.notes.push(format!("{args} names several agents")),
            }
        }
        Action::Split(axis) => panes(client, &|p| {
            p.split(axis);
        }),
        Action::Focus(dir) => panes(client, &|p| {
            p.move_focus(dir);
        }),
        Action::ClosePane => panes(client, &|p| {
            p.close();
        }),
        Action::JumpBack => panes(client, &|p| {
            p.jump_back();
        }),
        Action::JumpForward => panes(client, &|p| {
            p.jump_forward();
        }),
        Action::StopTurn => {
            if let Err(err) = client.stop_focused() {
                client.notes.push(err.to_string());
            }
        }
        Action::New => {
            let cwd = std::env::current_dir().unwrap_or_default();
            client.jobs.push(Job::spawn_from(args, &cwd));
            client.notes.push("starting a session…".to_owned());
        }
        Action::Connect => {
            if args.trim().is_empty() {
                client
                    .notes
                    .push("usage: :connect <key[@ip:port]|alias>".to_owned());
            } else {
                client.jobs.push(Job::Connect {
                    address: args.trim().to_owned(),
                });
                client.notes.push(format!("connecting to {}…", args.trim()));
            }
        }
        Action::Reload => match args.trim() {
            "" => client.reload = Some(true),
            "cancel" => client.reload = Some(false),
            _ => client.notes.push("usage: :client:reload [cancel]".into()),
        },
        Action::ReportTo => client.pin_developer(),
        Action::Report if client.report.is_none() => client.report = Some(args.to_owned()),
        Action::Report => client.notes.push("report already pending".into()),
        Action::VoiceToggle => match args.trim() {
            "" => client.voice.push(VoiceOp::Toggle),
            "on" => client.voice.push(VoiceOp::Listen(true)),
            "off" => client.voice.push(VoiceOp::Listen(false)),
            _ => client.notes.push("usage: :voice [on|off]".into()),
        },
        Action::VoiceProvider => {
            if args.trim().is_empty() {
                client
                    .notes
                    .push("usage: :voice-provider <gpt|gemini|grok|realtime>".to_owned());
            } else {
                client.voice.push(VoiceOp::Provider(args.trim().to_owned()));
            }
        }
        Action::RecentSpeech => client.voice.push(VoiceOp::RecentSpeech),
        Action::MarkSpeech => client.voice.push(VoiceOp::MarkSpeech),
        Action::Hush => client.voice.push(VoiceOp::Hush),
        _ => {}
    }
}
