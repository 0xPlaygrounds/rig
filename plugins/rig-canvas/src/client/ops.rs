//! The client's operations: one table gives each its name for `:`, its help
//! and its default Evil keys. Key dispatch, `:` lookup, completion and
//! which-key hints all derive from [`CATALOG`]; voice discovery can too.

use super::panes::{Axis, Dir};

/// A client-side operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// Next top-level session.
    SessionNext,
    /// Previous top-level session.
    SessionPrev,
    /// Choose a session.
    SessionPick,
    /// Ask the focused owner for its worker model picker.
    WorkerModel,
    /// Choose an agent of the session.
    AgentPick,
    /// Show every agent of every session (closes it when it is in focus).
    Overview,
    /// Watch the focused agent’s private desktop.
    Desktop,
    /// Choose a buffer.
    BufferPick,
    /// Split the pane.
    Split(Axis),
    /// Move focus.
    Focus(Dir),
    /// Close the pane, not what it shows.
    ClosePane,
    /// Back in jump history.
    JumpBack,
    /// Forward in jump history.
    JumpForward,
    /// Point up a line.
    ScrollUp,
    /// Point down a line.
    ScrollDown,
    /// Point up half a page.
    HalfPageUp,
    /// Point down half a page.
    HalfPageDown,
    /// Point to the start.
    Top,
    /// Point to the end, following output.
    Bottom,
    /// Search the focused pane forward (`/`) or backward (`?`).
    Search(bool),
    /// Next match in the search's direction.
    SearchNext,
    /// Previous match.
    SearchPrev,
    /// Start or end a line selection.
    Visual,
    /// Copy the selection (or the point's line) to the register and clipboard.
    Yank,
    /// Put the register into the draft after the editor's cursor.
    Put,
    /// Edit the draft in Normal mode.
    Edit(Edit),
    /// Undo the last change to the draft.
    Undo,
    /// Redo.
    Redo,
    /// Reopen the session's oldest open owner picker.
    OwnerPicker,
    /// Open the `:` line.
    CommandLine,
    /// Search operations and owner commands by name.
    CommandSearch,
    /// Enter Insert.
    Insert,
    /// A new draft to the focused agent.
    DraftNew,
    /// Choose a draft.
    DraftPick,
    /// Send the focused draft to its recipient.
    DraftSend,
    /// Discard the focused draft.
    DraftDiscard,
    /// Stop the focused agent's turn.
    StopTurn,
    /// Detach from the session, leaving it running.
    Detach,
    /// Start a session: `:new [path]` locally, `:new host:path` remotely.
    New,
    /// Attach every session on a host: `:connect <key[@ip:port]|alias>`.
    Connect,
    /// Rebuild and restart this front, not the selected owner.
    Reload,
    /// Pin a local development agent.
    ReportTo,
    /// Report a problem to the pinned development agent.
    Report,
    /// Turn listening on or off.
    VoiceToggle,
    /// Choose the live voice provider: `:voice-provider <name>`.
    VoiceProvider,
    /// Browse the voice runtime's retained, sealed utterances.
    RecentSpeech,
    /// Place a boundary after the last sealed utterance.
    MarkSpeech,
    /// Stop speaking now; work continues.
    Hush,
}

/// A Normal-mode edit of the draft in the editor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edit {
    /// `h`.
    Left,
    /// `l`.
    Right,
    /// `w`.
    WordRight,
    /// `b`.
    WordLeft,
    /// `0`.
    LineStart,
    /// `$`.
    LineEnd,
    /// `x`.
    DeleteChar,
    /// `X`.
    Backspace,
    /// `D`.
    DeleteToEnd,
    /// `dw`.
    DeleteWord,
    /// `dd`: the whole draft line.
    DeleteLine,
    /// `cw`, then Insert.
    ChangeWord,
    /// `ciw`, then Insert.
    ChangeInnerWord,
    /// `C`, then Insert.
    ChangeToEnd,
    /// `A`: Insert at the end.
    AppendEnd,
    /// `I`: Insert at the start.
    InsertStart,
}

/// One catalog entry.
#[derive(Clone, Copy, Debug)]
pub struct Entry {
    /// Its `:` name.
    pub name: &'static str,
    /// A line of help.
    pub help: &'static str,
    /// Default Normal-mode keys, space-separated, `SPC` for space.
    pub keys: &'static [&'static str],
    /// The operation.
    pub action: Action,
}

const fn e(
    name: &'static str,
    help: &'static str,
    keys: &'static [&'static str],
    action: Action,
) -> Entry {
    Entry {
        name,
        help,
        keys,
        action,
    }
}

/// Every client operation.
pub const CATALOG: &[Entry] = &[
    e(
        "session-next",
        "Next session",
        &["g t"],
        Action::SessionNext,
    ),
    e(
        "session-prev",
        "Previous session",
        &["g T"],
        Action::SessionPrev,
    ),
    e(
        "session",
        "Switch session",
        &["SPC s s"],
        Action::SessionPick,
    ),
    e(
        "worker-model",
        "Choose the focused agent's worker model",
        &["SPC m m"],
        Action::WorkerModel,
    ),
    e("agent", "Show an agent", &["SPC a a"], Action::AgentPick),
    e(
        "agents",
        "Overview of all agents (RET open · d desktop · x x stop)",
        &["SPC a o"],
        Action::Overview,
    ),
    e(
        "desktop",
        "Watch this agent’s private desktop",
        &["SPC d d", "SPC a d"],
        Action::Desktop,
    ),
    e("buffer", "Visit a buffer", &["SPC b b"], Action::BufferPick),
    e(
        "split-right",
        "Split right",
        &["SPC w v"],
        Action::Split(Axis::Columns),
    ),
    e(
        "split-below",
        "Split below",
        &["SPC w s"],
        Action::Split(Axis::Rows),
    ),
    e(
        "focus-left",
        "Focus left",
        &["SPC w h"],
        Action::Focus(Dir::Left),
    ),
    e(
        "focus-down",
        "Focus down",
        &["SPC w j"],
        Action::Focus(Dir::Down),
    ),
    e("focus-up", "Focus up", &["SPC w k"], Action::Focus(Dir::Up)),
    e(
        "focus-right",
        "Focus right",
        &["SPC w l"],
        Action::Focus(Dir::Right),
    ),
    e(
        "close-pane",
        "Close pane (work continues)",
        &["SPC w d"],
        Action::ClosePane,
    ),
    e("back", "Jump back", &["C-o"], Action::JumpBack),
    e(
        "forward",
        "Jump forward",
        &["C-i", "Tab"],
        Action::JumpForward,
    ),
    e("up", "Point up", &["k", "Up"], Action::ScrollUp),
    e("down", "Point down", &["j", "Down"], Action::ScrollDown),
    e("half-up", "Half a page up", &["C-u"], Action::HalfPageUp),
    e(
        "half-down",
        "Half a page down",
        &["C-d"],
        Action::HalfPageDown,
    ),
    e("top", "To the start", &["g g"], Action::Top),
    e("bottom", "To the end, following", &["G"], Action::Bottom),
    e("search", "Search forward", &["/"], Action::Search(true)),
    e(
        "search-back",
        "Search backward",
        &["?"],
        Action::Search(false),
    ),
    e("search-next", "Next match", &["n"], Action::SearchNext),
    e("search-prev", "Previous match", &["N"], Action::SearchPrev),
    e("visual", "Select lines", &["v", "V"], Action::Visual),
    e("yank", "Copy the selection or line", &["y"], Action::Yank),
    e("put", "Put the copy into the draft", &["p"], Action::Put),
    e(
        "left",
        "Draft: char left",
        &["h", "Left"],
        Action::Edit(Edit::Left),
    ),
    e(
        "right",
        "Draft: char right",
        &["l", "Right"],
        Action::Edit(Edit::Right),
    ),
    e(
        "word-right",
        "Draft: next word",
        &["w"],
        Action::Edit(Edit::WordRight),
    ),
    e(
        "word-left",
        "Draft: previous word",
        &["b"],
        Action::Edit(Edit::WordLeft),
    ),
    e(
        "line-start",
        "Draft: line start",
        &["0"],
        Action::Edit(Edit::LineStart),
    ),
    e(
        "line-end",
        "Draft: line end",
        &["$"],
        Action::Edit(Edit::LineEnd),
    ),
    e(
        "delete-char",
        "Draft: delete char",
        &["x"],
        Action::Edit(Edit::DeleteChar),
    ),
    e(
        "delete-back",
        "Draft: delete char before",
        &["X"],
        Action::Edit(Edit::Backspace),
    ),
    e(
        "delete-to-end",
        "Draft: delete to line end",
        &["D"],
        Action::Edit(Edit::DeleteToEnd),
    ),
    e(
        "delete-word",
        "Draft: delete word",
        &["d w"],
        Action::Edit(Edit::DeleteWord),
    ),
    e(
        "delete-line",
        "Draft: delete line",
        &["d d"],
        Action::Edit(Edit::DeleteLine),
    ),
    e(
        "change-word",
        "Draft: change word",
        &["c w"],
        Action::Edit(Edit::ChangeWord),
    ),
    e(
        "change-inner-word",
        "Draft: change inner word",
        &["c i w"],
        Action::Edit(Edit::ChangeInnerWord),
    ),
    e(
        "change-to-end",
        "Draft: change to line end",
        &["C"],
        Action::Edit(Edit::ChangeToEnd),
    ),
    e(
        "append-end",
        "Draft: insert at end",
        &["A"],
        Action::Edit(Edit::AppendEnd),
    ),
    e(
        "insert-start",
        "Draft: insert at start",
        &["I"],
        Action::Edit(Edit::InsertStart),
    ),
    e("undo", "Draft: undo", &["u"], Action::Undo),
    e("redo", "Draft: redo", &["C-r"], Action::Redo),
    e(
        "owner-picker",
        "Reopen the session's open question",
        &["SPC o o"],
        Action::OwnerPicker,
    ),
    e(
        "command-line",
        "Run a command by name",
        &[":"],
        Action::CommandLine,
    ),
    e(
        "commands",
        "Find a command",
        &["SPC SPC"],
        Action::CommandSearch,
    ),
    e("insert", "Type into the draft", &["i", "a"], Action::Insert),
    e(
        "draft-new",
        "New draft to the focused agent",
        &["SPC p n"],
        Action::DraftNew,
    ),
    e("draft", "Visit a draft", &["SPC p p"], Action::DraftPick),
    e(
        "send",
        "Send the draft to its recipient",
        &["SPC p s"],
        Action::DraftSend,
    ),
    e(
        "discard",
        "Discard the draft",
        &["SPC p d"],
        Action::DraftDiscard,
    ),
    e(
        "stop",
        "Stop the agent's turn",
        &["SPC a x"],
        Action::StopTurn,
    ),
    e(
        "detach",
        "Detach; add discard to drop unsent drafts (session keeps running)",
        &["SPC s d"],
        Action::Detach,
    ),
    e(
        "new",
        "New session: [path] or host:path",
        &["SPC s n"],
        Action::New,
    ),
    e(
        "connect",
        "Connect to a host: key[@ip:port] or alias",
        &["SPC s c"],
        Action::Connect,
    ),
    e(
        "reload",
        "Recompile this window (:client:reload cancel to cancel)",
        &[],
        Action::Reload,
    ),
    e(
        "report-to",
        "Pin the focused local Rig development agent",
        &[],
        Action::ReportTo,
    ),
    e(
        "report",
        "Send a GUI bug report to the pinned agent: [--no-shot] description",
        &[],
        Action::Report,
    ),
    e(
        "voice",
        "Toggle listening or set it with :voice on or :voice off",
        &["SPC v v"],
        Action::VoiceToggle,
    ),
    e(
        "voice-provider",
        "Choose the live voice provider",
        &["SPC v m"],
        Action::VoiceProvider,
    ),
    e(
        "utterances",
        "Browse recent speech",
        &["SPC r r"],
        Action::RecentSpeech,
    ),
    e(
        "mark-speech",
        "Mark this point in speech",
        &["SPC r m"],
        Action::MarkSpeech,
    ),
    e(
        "hush",
        "Stop speaking (work continues)",
        &["SPC v h"],
        Action::Hush,
    ),
];

/// The entry named `name`.
pub fn by_name(name: &str) -> Option<&'static Entry> {
    CATALOG.iter().find(|entry| entry.name == name)
}

/// The result of one key in Normal mode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Keyed {
    /// A whole binding: run it.
    Run(Action),
    /// A prefix: the next keys and their helps (which-key).
    Pending(Vec<(String, &'static str)>),
    /// Nothing bound; the sequence is reset.
    Unbound,
}

/// `[canvas_keys]` replaces all bindings of each named client action.
/// Validate the final map, not intermediate states, so swaps are possible.
#[derive(bevy::prelude::Resource, Clone, Debug, Default, serde::Deserialize)]
#[serde(try_from = "std::collections::BTreeMap<String, Vec<String>>")]
pub(crate) struct Bindings(std::collections::BTreeMap<String, Vec<String>>);

impl TryFrom<std::collections::BTreeMap<String, Vec<String>>> for Bindings {
    type Error = String;

    fn try_from(map: std::collections::BTreeMap<String, Vec<String>>) -> Result<Self, String> {
        for name in map.keys() {
            if by_name(name).is_none() {
                return Err(format!("unknown Canvas command {name}"));
            }
        }
        let bindings = Self(map);
        let mut seen = std::collections::BTreeSet::new();
        for entry in CATALOG {
            for binding in bindings.keys(entry) {
                for key in binding.split(' ') {
                    let base = key.strip_prefix("C-").unwrap_or(key);
                    if !matches!(
                        base,
                        "SPC" | "Tab" | "Up" | "Down" | "Left" | "Right" | "RET"
                    ) && (base.chars().count() != 1 || base.chars().any(char::is_control))
                    {
                        return Err(format!("invalid key {key:?} for {}", entry.name));
                    }
                }
                if !seen.insert(binding) {
                    return Err(format!("duplicate Canvas binding {binding}"));
                }
            }
        }
        for binding in &seen {
            for (at, _) in binding.match_indices(' ') {
                if let Some(prefix) = binding.get(..at)
                    && seen.contains(prefix)
                {
                    return Err(format!("{prefix} hides longer binding {binding}"));
                }
            }
        }
        Ok(bindings)
    }
}

impl Bindings {
    pub(super) fn keys(&self, entry: &'static Entry) -> impl Iterator<Item = &str> {
        let custom = self.0.get(entry.name);
        let defaults = if custom.is_none() { entry.keys } else { &[] };
        defaults
            .iter()
            .copied()
            .chain(custom.into_iter().flatten().map(String::as_str))
    }
}

/// A Normal-mode key sequence in progress.
#[derive(Clone, Debug, Default)]
pub struct KeySeq {
    pub(crate) bindings: Bindings,
    keys: Vec<String>,
}

impl KeySeq {
    /// Feeds `key` (such as `SPC`, `g`, `C-o`).
    pub fn feed(&mut self, key: &str) -> Keyed {
        self.keys.push(key.to_owned());
        let typed = self.keys.join(" ");
        let mut continuations = Vec::new();
        for entry in CATALOG {
            for binding in self.bindings.keys(entry) {
                if binding == typed {
                    self.keys.clear();
                    return Keyed::Run(entry.action);
                }
                if let Some(rest) = binding.strip_prefix(&typed)
                    && let Some(rest) = rest.strip_prefix(' ')
                {
                    let next = rest.split(' ').next().unwrap_or(rest).to_owned();
                    let help = if rest.contains(' ') {
                        "+prefix"
                    } else {
                        entry.help
                    };
                    if !continuations.iter().any(|(k, _)| *k == next) {
                        continuations.push((next, help));
                    }
                }
            }
        }
        if continuations.is_empty() {
            self.keys.clear();
            Keyed::Unbound
        } else {
            Keyed::Pending(continuations)
        }
    }

    /// Abandons the sequence (`Esc`).
    pub fn reset(&mut self) {
        self.keys.clear();
    }

    /// The keys typed so far.
    pub fn typed(&self) -> String {
        self.keys.join(" ")
    }
}
