//! What was heard, said and done by voice, kept beside the session (in
//! `voice/log.jsonl` of its directory, never in the agent's conversation),
//! and the panel that shows it.

use std::io::Write;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use rig_harness::prelude::*;
use rig_tui::ratatui::layout::Constraint;
use rig_tui::ratatui::style::Style;
use rig_tui::ratatui::text::{Line, Span};
use rig_tui::ratatui::widgets::Paragraph;
use rig_tui::{PanelCanvas, Placement, RequestRedraw, Theme, TuiPanel};
use serde::{Deserialize, Serialize};

/// What an entry of the log is.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// What the model heard the person say.
    Heard,
    /// What the model said.
    Said,
    /// A tool the model called.
    Call,
    /// Something rig told the model, such as a turn's end.
    Event,
    /// Something that went wrong with the voice session.
    Error,
}

/// One line of the log.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    /// When, in milliseconds since the Unix epoch.
    pub at_ms: u64,
    pub kind: Kind,
    pub text: String,
}

/// The file of the log within a session's directory.
pub const FILE: &str = "voice/log.jsonl";
/// How many entries are kept in memory; the file keeps all.
const KEPT: usize = 500;

/// The session's voice log.
#[derive(Resource, Default)]
pub struct VoiceLog {
    entries: Vec<Entry>,
    file: Option<PathBuf>,
}

impl VoiceLog {
    /// The entries, oldest first.
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// The last `count` entries.
    pub fn tail(&self, count: usize) -> &[Entry] {
        let from = self.entries.len().saturating_sub(count);
        self.entries.get(from..).unwrap_or_default()
    }

    /// Keeps the log in `file` from now on: what the file holds comes
    /// first, and what was logged with no file is written after it.
    fn attach(&mut self, file: Option<PathBuf>) {
        let unsaved = match self.file {
            Some(_) => Vec::new(),
            None => std::mem::take(&mut self.entries),
        };
        self.entries.clear();
        self.file = file;
        if let Some(text) = self
            .file
            .as_ref()
            .and_then(|file| std::fs::read_to_string(file).ok())
        {
            let read = text
                .lines()
                .filter_map(|line| serde_json::from_str(line).ok());
            self.entries.extend(read);
        }
        for entry in unsaved {
            self.write(&entry);
            self.entries.push(entry);
        }
        self.trim();
    }

    fn trim(&mut self) {
        let over = self.entries.len().saturating_sub(KEPT);
        self.entries.drain(..over);
    }

    fn write(&self, entry: &Entry) {
        let Some(file) = &self.file else {
            return;
        };
        let written = file
            .parent()
            .map_or(Ok(()), std::fs::create_dir_all)
            .and_then(|()| {
                let mut out = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(file)?;
                let line = serde_json::to_string(entry).map_err(std::io::Error::other)?;
                writeln!(out, "{line}")
            });
        // The log in memory goes on; the next entry tries the file again.
        drop(written);
    }

    /// Adds an entry now.
    pub fn push(&mut self, kind: Kind, text: impl Into<String>) {
        let text = text.into().trim().to_owned();
        if text.is_empty() {
            return;
        }
        let since = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let at_ms = u64::try_from(since.as_millis()).unwrap_or(u64::MAX);
        let entry = Entry { at_ms, kind, text };
        self.write(&entry);
        self.entries.push(entry);
        self.trim();
    }
}

/// Follows the session: its log is read when the session is known, and
/// again when another session takes its place.
pub fn follow_session(paths: Option<Res<SessionPaths>>, mut log: ResMut<VoiceLog>) {
    let dir = paths
        .as_ref()
        .map(|paths| paths.path())
        .filter(|dir| dir.is_dir());
    let file = dir.map(|dir| dir.join(FILE));
    if log.file != file {
        log.attach(file);
    }
}

/// The entity of the panel, which has a [`TuiPanel`] while it is shown.
#[derive(Component)]
pub struct VoicePanel;

/// What the panel's title says of the microphone, and whether it shows.
#[derive(Resource, Default, Clone, PartialEq, Eq)]
pub struct PanelState {
    pub shown: bool,
    pub width: u16,
    pub title: String,
}

pub fn spawn_panel(mut commands: Commands) {
    commands.spawn((Name::new("voice panel"), VoicePanel));
}

pub fn place_panel(
    state: Res<PanelState>,
    panels: Query<(Entity, Has<TuiPanel>), With<VoicePanel>>,
    mut commands: Commands,
) {
    for (panel, placed) in &panels {
        match (state.shown, placed) {
            (true, false) => {
                let placement = Placement::Right(Constraint::Length(state.width.max(24)));
                commands.entity(panel).insert(TuiPanel::new(placement));
            }
            (false, true) => {
                commands.entity(panel).remove::<TuiPanel>();
            }
            _ => {}
        }
    }
}

/// A frame for a changed log or microphone; the view watches neither.
pub fn redraw(mut redraw: MessageWriter<RequestRedraw>) {
    redraw.write(RequestRedraw);
}

/// `text` in rows of at most `width` characters, broken at spaces where it can be.
pub fn wrap(text: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let mut rows = Vec::new();
    for line in text.lines() {
        let mut row = String::new();
        for word in line.split_whitespace() {
            let mut word: Vec<char> = word.chars().collect();
            let used = row.chars().count();
            if used > 0 && used + 1 + word.len() > width {
                rows.push(std::mem::take(&mut row));
            } else if used > 0 {
                row.push(' ');
            }
            // A word longer than a row is cut across rows.
            while row.chars().count() + word.len() > width {
                let room = width - row.chars().count();
                row.extend(word.drain(..room.min(word.len())));
                rows.push(std::mem::take(&mut row));
            }
            row.extend(word);
        }
        rows.push(row);
    }
    rows
}

pub fn draw_panel(
    mut panels: Query<&mut PanelCanvas, With<VoicePanel>>,
    (log, state, theme): (Res<VoiceLog>, Res<PanelState>, Res<Theme>),
) {
    for mut canvas in &mut panels {
        let block = theme.panel(state.title.clone());
        let inner = block.inner(canvas.area());
        let (width, height) = (usize::from(inner.width), usize::from(inner.height));
        let mut rows: Vec<Line<'static>> = Vec::new();
        // No more entries than rows: each takes one at least.
        for entry in log.tail(height.max(1)) {
            let (who, style) = match entry.kind {
                Kind::Heard => ("you", Style::new().bold()),
                Kind::Said => ("voice", Style::new().cyan()),
                Kind::Call => ("did", Style::new().dim()),
                Kind::Event => ("rig", Style::new().dim()),
                Kind::Error => ("error", Style::new().red()),
            };
            if !rows.is_empty() {
                rows.push(Line::default());
            }
            let text = format!("{who}: {}", entry.text);
            let wrapped = wrap(&text, width);
            rows.extend(
                wrapped
                    .into_iter()
                    .map(|row| Line::from(Span::styled(row, style))),
            );
        }
        let from = rows.len().saturating_sub(height);
        let rows: Vec<Line<'static>> = rows.drain(from..).collect();
        canvas.render(Paragraph::new(rows).block(block));
    }
}
