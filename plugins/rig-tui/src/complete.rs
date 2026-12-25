//! Completion in the input.

use std::borrow::Cow;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bevy_ecs::entity_disabling::Disabled;
use bevy_ecs::prelude::*;
use bevy_ecs::query::Allow;
use bevy_ecs::system::SystemParam;
use bevy_log::warn;
use bevy_tasks::{IoTaskPool, TaskPool};

use super::editor::{Editor, MainEditor};
use super::keys::InputAction;
use super::panel::PanelCanvas;
use super::view::TuiView;
use rig_ecs::commands::SlashCommand;
use rig_ecs::tasks::{Running, Wake};
use rig_harness::main_agent::ShownAgent;
use rig_harness::services::{ProjectRoot, WorkDir};
use rig_harness::watch::{FileChanges, FileWatch};
use rig_harness::workspace::ProjectWorkspace;
use rig_tools::attach::Reference;
use rig_tools::blocking;
use rig_tools::workspace::{Listing, Local, Workspace};

/// Items a completion lists.
const SHOWN: usize = 50;

/// Candidates a plugin adds to completion, on an entity of its own: for
/// a word starting with a marker anywhere in the input, such as `#` for
/// issues ([`CompletionSource::marker`]), or for an argument of a slash
/// command, such as `/model`'s models ([`CompletionSource::arg`]). The
/// view itself completes `/` at the start to a command name and `@` to a
/// path of the [`ProjectRoot`] (walked off the main thread, honouring
/// `.gitignore`, until a [`FileWatch`] of the root sees a change).
///
/// A candidate matches when it contains the word typed, ignoring case; the
/// earlier the match, the higher it ranks. Several sources for one trigger
/// add up; keep one current by inserting it again, such as when a lookup
/// of what is typed ([`InputContext::typed`]) finished: an open list
/// follows.
///
/// ```
/// use rig_harness::prelude::*;
/// use rig_tui::CompletionSource;
///
/// fn offer(mut commands: Commands) {
///     let branches = CompletionSource::arg("checkout").candidate("main", "").candidate("dev", "2 ahead");
///     let issues = CompletionSource::marker('#').candidate("142", "Crash on empty input");
///     commands.spawn_batch([branches, issues]);
/// }
/// ```
///
/// [`InputContext::typed`]: crate::InputContext::typed
#[derive(Component, Clone, Debug, PartialEq, Eq)]
pub struct CompletionSource {
    /// What it completes.
    pub trigger: CompletionTrigger,
    /// The candidates, in the order they are listed when they match alike.
    pub candidates: Vec<Candidate>,
}

/// What a [`CompletionSource`] completes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompletionTrigger {
    /// A word starting with this marker anywhere in the input, such as
    /// `#`. `/` and `@` are the view's own (commands and paths): a source
    /// with either completes nothing.
    Marker(char),
    /// The argument at `position` (from 0) of the slash command `command`
    /// (with or without its `/`).
    Arg {
        /// The command.
        command: String,
        /// The argument, from 0 for the first word after the command.
        position: usize,
    },
}

impl CompletionSource {
    /// No candidates yet for a word starting with `marker`.
    pub fn marker(marker: char) -> Self {
        Self::new(CompletionTrigger::Marker(marker))
    }

    /// No candidates yet for `command`'s first argument.
    pub fn arg(command: impl Into<String>) -> Self {
        Self::new(CompletionTrigger::Arg {
            command: command.into(),
            position: 0,
        })
    }

    fn new(trigger: CompletionTrigger) -> Self {
        Self {
            trigger,
            candidates: Vec::new(),
        }
    }

    /// The same, completing the argument at `position` (from 0) instead;
    /// a marker's source is left as it is.
    pub fn at(mut self, at: usize) -> Self {
        if let CompletionTrigger::Arg { position, .. } = &mut self.trigger {
            *position = at;
        }
        self
    }

    /// The same, also offering `text`, described by `detail` (may be
    /// empty).
    pub fn candidate(mut self, text: impl Into<String>, detail: impl Into<String>) -> Self {
        self.candidates.push(Candidate {
            text: text.into(),
            detail: detail.into(),
        });
        self
    }

    /// Whether it completes the token `kind` of `command` (without its
    /// `/`).
    fn is_for(&self, kind: CompletionKind, command: &str) -> bool {
        match (&self.trigger, kind) {
            (CompletionTrigger::Marker(m), CompletionKind::Marker(t)) => m == &t,
            (
                CompletionTrigger::Arg {
                    command: c,
                    position,
                },
                CompletionKind::Arg(t),
            ) => c.trim_start_matches('/') == command && *position == t,
            _ => false,
        }
    }
}

/// What a [`Completion`] completes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CompletionKind {
    /// A command name after a leading `/`.
    Command,
    /// The argument at this position (from 0) of the command at the
    /// start, `/name`.
    Arg(usize),
    /// A path after `@`.
    Path,
    /// A word after a [`CompletionSource`]'s marker.
    Marker(char),
}

/// One candidate of a completion.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Candidate {
    /// What is shown and inserted, without the marker (`/`, `@`, `#`).
    pub text: String,
    /// A description shown after it.
    pub detail: String,
}

/// The open completion list of the input, as
/// [`InputContext::completion`](crate::InputContext::completion) gives it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Completion {
    /// What it completes.
    pub kind: CompletionKind,
    /// The byte offset in the input of the token it completes: its
    /// marker, or an argument's first character.
    pub start: usize,
    /// The text typed after the marker, or the argument typed.
    pub query: String,
    /// What it lists, best first.
    pub items: Vec<Candidate>,
    /// The item Tab inserts. Enter submits the original line on a help match.
    pub selected: usize,
    /// No command name matched. Only Tab accepts a suggestion from help.
    pub(crate) by_help: bool,
    /// A registry change must not turn an exact paste into a partial match.
    pasted: bool,
    /// Whether the items came from a finished walk.
    complete: bool,
    /// Whether the token is a quoted path not closed yet, which Enter
    /// completes and closes before it sends.
    open: bool,
    /// The input's text and cursor it was listed for.
    listed_for: (String, usize),
}

impl Completion {
    /// What accepting the selected item puts in place of the token: the
    /// marker, the item, and a space unless it is a directory. A path is
    /// written as a [`Reference`] reads it back, a directory's left open
    /// for the path below it.
    fn chosen(&self, sources: &Sources) -> Option<String> {
        let item = self.items.get(self.selected)?;
        // A plugin can disappear before Tab. Don't substitute the next row
        // or let Tab fall through to queue a message instead.
        if self.kind == CompletionKind::Command
            && !sources.commands.iter().any(|(name, cmd)| {
                name.as_str().strip_prefix('/') == Some(item.text.as_str())
                    && cmd.help == item.detail
            })
        {
            return None;
        }
        if self.kind == CompletionKind::Path {
            let reference = Reference::format(&item.text);
            return Some(match item.text.ends_with('/') {
                true => reference.strip_suffix('"').unwrap_or(&reference).to_owned(),
                false => format!("{reference} "),
            });
        }
        let space = if item.text.ends_with('/') { "" } else { " " };
        let marker = self.kind.marker().map(String::from).unwrap_or_default();
        Some(format!("{marker}{}{space}", item.text))
    }

    /// Whether the token already is the selected item exactly, so Enter
    /// sends rather than completes: for a path, as its [`Reference`]
    /// writes it.
    fn is_exact(&self) -> bool {
        let Some(item) = self.items.get(self.selected) else {
            return false;
        };
        match self.kind {
            CompletionKind::Path => {
                !self.open
                    && Reference::format(&item.text).strip_prefix('@') == Some(self.query.as_str())
            }
            _ => item.text == self.query,
        }
    }

    fn applies(&self, input: &Editor) -> bool {
        self.listed_for.0 == input.text() && self.listed_for.1 == input.cursor()
    }
}

impl CompletionKind {
    /// What the token starts with; an argument starts with no marker.
    pub fn marker(self) -> Option<char> {
        match self {
            Self::Command => Some('/'),
            Self::Arg(_) => None,
            Self::Path => Some('@'),
            Self::Marker(marker) => Some(marker),
        }
    }
}

/// The completion popup's state for the main editor.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum CompletionState {
    #[default]
    Idle,
    /// Shared with the filter snapshot until navigation changes the selection.
    Open(Arc<Completion>),
    DismissedAt(usize),
    /// No list until the text changes after a paste or a dismissed help match.
    Suppressed(String),
}

impl CompletionState {
    pub(crate) fn open(&self) -> Option<&Arc<Completion>> {
        match self {
            Self::Open(c) => Some(c),
            Self::Idle | Self::DismissedAt(_) | Self::Suppressed(_) => None,
        }
    }

    /// The open list, while `input` is still as it was listed for: text
    /// typed or a cursor moved since leaves it for another input, which no
    /// key acts on.
    pub(crate) fn open_for(&self, input: &Editor) -> Option<&Arc<Completion>> {
        self.open().filter(|open| open.applies(input))
    }

    /// Handles the main editor's action before it reaches a question or
    /// the editor itself. Exact names and help matches pass Enter through.
    pub(crate) fn handle(
        &mut self,
        action: InputAction,
        input: &mut Editor,
        sources: &Sources,
    ) -> bool {
        let Self::Open(list) = self else {
            return false;
        };
        if !list.applies(input) || (list.by_help && !sources.room_for_help()) {
            return false;
        }
        match action {
            InputAction::Up | InputAction::Down => {
                let step = if action == InputAction::Up { -1 } else { 1 };
                let last = list.items.len().saturating_sub(1);
                let selected = list.selected.saturating_add_signed(step).min(last);
                if selected != list.selected {
                    Arc::make_mut(list).selected = selected;
                }
            }
            InputAction::Stop if list.by_help => *self = Self::Suppressed(input.text().to_owned()),
            InputAction::Stop => *self = Self::DismissedAt(list.start),
            InputAction::Send if list.by_help || list.is_exact() => return false,
            InputAction::Tab | InputAction::Send => {
                if let Some(text) = list.chosen(sources) {
                    input.replace_before_cursor(list.start, &text);
                    *self = Self::Idle;
                } else {
                    *self = Self::Suppressed(input.text().to_owned());
                }
            }
            _ => return false,
        }
        true
    }

    pub(crate) fn close(&mut self) {
        if self.open().is_some() {
            *self = Self::Idle;
        }
    }
}

/// The project's paths for `@` completion.
#[derive(Resource, Default)]
pub(crate) struct FileIndex(Option<IndexedRoot>);

struct IndexedRoot {
    root: PathBuf,
    watch: Entity,
    paths: Arc<Vec<String>>,
    walk: Option<Entity>,
    fresh: bool,
}

/// The paths a walk found, or `None` when it failed, on the walk's entity.
#[derive(Component)]
pub(crate) struct WalkedPaths(Option<Arc<Vec<String>>>);

impl FileIndex {
    pub(crate) fn paths(&self) -> &[String] {
        self.0.as_ref().map_or(&[], |state| state.paths.as_slice())
    }

    pub(crate) fn root(&self) -> Option<&Path> {
        self.0.as_ref().map(|state| state.root.as_path())
    }

    /// Watches `root`, then starts a walk of it in `workspace` unless one
    /// runs or nothing changed since the last. Returns whether the root
    /// changed.
    fn refresh(
        &mut self,
        wake: &Wake,
        (workspace, root): (Arc<dyn Workspace>, PathBuf),
        commands: &mut Commands,
    ) -> bool {
        let switched = self.0.as_ref().is_some_and(|state| state.root != root);
        if switched && let Some(old) = self.0.take() {
            commands.entity(old.watch).try_despawn();
            if let Some(walk) = old.walk {
                commands.entity(walk).try_despawn();
            }
        }
        let state = self.0.get_or_insert_with(|| IndexedRoot {
            watch: commands
                .spawn((Name::new("rig-tui: @ paths"), FileWatch::tree(&root)))
                .id(),
            root: root.clone(),
            paths: Arc::default(),
            walk: None,
            fresh: false,
        });
        if state.walk.is_some() || state.fresh {
            return switched;
        }
        let walk = blocking(move || {
            walk(&*workspace, &root)
                .map_err(|failure| rig_core::tool::ToolExecutionError::other(failure.to_string()))
        });
        let walk = async move {
            let paths = walk.await.inspect_err(|failure| {
                warn!("could not list the project's files: {failure}");
            });
            WalkedPaths(paths.ok().map(Arc::new))
        };
        let pool = IoTaskPool::get_or_init(TaskPool::default);
        let walking = Running::spawn_into::<WalkedPaths, _>(pool, wake, walk);
        state.walk = Some(
            commands
                .spawn((Name::new("rig-tui: @ paths walk"), walking))
                .id(),
        );
        // A change seen from here on makes the walk stale.
        state.fresh = true;
        switched
    }
}

/// The files under `root` in `workspace` and the directories that hold
/// them, relative to it, directories ending in `/`, skipping what
/// `.gitignore` and hidden names leave out. A root it could not look into
/// fails.
fn walk(workspace: &dyn Workspace, root: &Path) -> std::io::Result<Vec<String>> {
    let listed = workspace.files(root, None, Listing::Visible)?;
    let mut failed = listed.failed.into_iter();
    if let Some((_, failure)) = failed.find(|(path, _)| root.starts_with(path)) {
        return Err(failure);
    }
    let files = listed.files;
    // `/` between directories; on Unix a `\` is part of a name. A first
    // name `~` or one with a `:` goes after `./`, so it is not read as the
    // home directory or as `HOST:PATH`.
    let text = |path: &Path| {
        let text = match cfg!(windows) {
            true => path.to_string_lossy().replace('\\', "/"),
            false => path.to_string_lossy().into_owned(),
        };
        let first = text.split('/').next().unwrap_or_default();
        match first == "~" || first.contains(':') {
            true => format!("./{text}"),
            false => text,
        }
    };
    let mut paths = Vec::new();
    let mut directories = HashSet::new();
    for file in &files {
        let Ok(relative) = file.strip_prefix(root) else {
            continue;
        };
        // A known directory already brought all its ancestors into the index.
        let start = paths.len();
        for directory in relative.ancestors().skip(1) {
            if directory.as_os_str().is_empty() || !directories.insert(directory) {
                break;
            }
            paths.push(format!("{}/", text(directory)));
        }
        if let Some(added) = paths.get_mut(start..) {
            added.reverse();
        }
        paths.push(text(relative));
    }
    Ok(paths)
}

/// The `/command`, argument, `@path` or marked token that ends at the
/// cursor, if any, given the markers sources add; an argument's with the
/// command's name and its position.
fn token<'a>(
    input: &'a Editor,
    sources: &Query<&CompletionSource>,
) -> Option<(CompletionKind, usize, Cow<'a, str>, &'a str, bool)> {
    let text = input.text();
    let before = text.get(..input.cursor())?;
    if let Some(reference) = Reference::typing(before) {
        return Some((
            CompletionKind::Path,
            reference.span.start,
            reference.path,
            "",
            reference.quoted,
        ));
    }
    let start = before
        .char_indices()
        .rfind(|(_, character)| character.is_whitespace())
        .map_or(0, |(index, character)| index + character.len_utf8());
    let word = before.get(start..)?;
    if let Some(query) = word.strip_prefix('/')
        && start == 0
    {
        return Some((CompletionKind::Command, start, query.into(), "", false));
    }
    if let Some(marker) = word.chars().next()
        && !matches!(marker, '/' | '@')
        && sources
            .iter()
            .any(|s| s.trigger == CompletionTrigger::Marker(marker))
    {
        let query = word.get(marker.len_utf8()..)?;
        let kind = CompletionKind::Marker(marker);
        return Some((kind, start, query.into(), "", false));
    }
    let command = text.strip_prefix('/')?.split_whitespace().next()?;
    let position = before
        .get(..start)?
        .split_whitespace()
        .count()
        .checked_sub(1)?;
    let kind = CompletionKind::Arg(position);
    Some((kind, start, word.into(), command, false))
}

/// What completion lists: the slash commands, and the candidates plugins
/// add ([`CompletionSource`]).
#[derive(SystemParam)]
pub(crate) struct Sources<'w, 's> {
    commands: Query<'w, 's, (&'static Name, &'static SlashCommand)>,
    editor: Query<'w, 's, &'static PanelCanvas, With<MainEditor>>,
    added: Query<'w, 's, &'static CompletionSource>,
    workspace: Option<Res<'w, ProjectWorkspace>>,
    root: Option<Res<'w, ProjectRoot>>,
    shown: Option<Res<'w, ShownAgent>>,
    dirs: Query<'w, 's, &'static WorkDir>,
}

impl Sources<'_, '_> {
    /// Room for the help title, at least one choice and the Tab hint.
    fn room_for_help(&self) -> bool {
        self.editor.single().is_ok_and(|canvas| {
            let area = canvas.area();
            area.y >= 3 && area.width >= 16 && area.height > 0
        })
    }

    /// Where the shown agent's references resolve from: its [`WorkDir`],
    /// else the project's root, else the working directory.
    fn project_root(&self) -> &Path {
        let shown = self.shown.as_ref().and_then(|shown| shown.0);
        let dir = shown.and_then(|agent| self.dirs.get(agent).ok());
        match (dir, self.root.as_ref()) {
            (Some(dir), _) => &dir.0,
            (None, Some(root)) => &root.0,
            (None, None) => Path::new("."),
        }
    }

    /// Where `@` paths are: the app's workspace, else this machine, and
    /// where the shown agent's references resolve from.
    fn project(&self) -> (Arc<dyn Workspace>, PathBuf) {
        let workspace = self.workspace.as_ref();
        let workspace =
            workspace.map_or_else(|| Arc::new(Local) as Arc<dyn Workspace>, |it| it.0.clone());
        (workspace, self.project_root().to_path_buf())
    }
}

/// The token at the cursor of `input` that completion completes, and what
/// is typed of it after its marker.
pub(crate) fn typed(
    input: &Editor,
    sources: &Query<&CompletionSource>,
) -> Option<(CompletionKind, String)> {
    let (kind, _, query, ..) = token(input, sources)?;
    Some((kind, query.into_owned()))
}

/// Opens, updates or closes the completion after the input, the paths or
/// the sources changed (`renewed`: an open list is listed again). A list
/// closed with Esc stays closed until the token moves (for a help match,
/// until the text changes). A recalled prompt opens no list while
/// unchanged, so Up and Down walk past it. After a
/// paste no list opens until the text changes, unless the word the paste
/// ends in already names the selected item, so the next Enter sends what was
/// pasted and at most closes its quote. A refused command put back in the
/// input opens none until its text changes, so Esc goes to the turn. An
/// open list notes the `input` it is for ([`CompletionState::open_for`]).
pub(crate) fn update(
    view: &mut TuiView,
    input: &Editor,
    index: &mut FileIndex,
    (sources, renewed): (&Sources, bool),
    wake: &Wake,
    commands: &mut Commands,
) {
    let pasted = std::mem::take(&mut view.pasted);
    let prev = std::mem::take(&mut view.completion);
    view.completion = (|| {
        if let CompletionState::Suppressed(ref text) = prev
            && text == input.text()
        {
            return prev;
        }
        if input.recalled() || view.refused.as_deref() == Some(input.text()) {
            return CompletionState::Idle;
        }
        let Some((kind, start, query, command, open)) = token(input, &sources.added) else {
            return CompletionState::Idle;
        };
        if prev == CompletionState::DismissedAt(start) {
            return prev;
        }
        let switched =
            kind == CompletionKind::Path && index.refresh(wake, sources.project(), commands);
        let complete = index.0.as_ref().is_none_or(|state| state.walk.is_none());
        // Only the list for this very input is kept: the same word after
        // another command or an opened quote lists other items, and a
        // paste is still to be judged.
        if let Some(current) = prev.open_for(input)
            && (kind != CompletionKind::Path || current.complete == complete)
            && !pasted
            && !renewed
            && !switched
        {
            return prev;
        }
        let pasted = pasted || prev.open_for(input).is_some_and(|c| c.pasted);
        let lower = query.to_lowercase();
        let mut by_help = false;
        let items = match kind {
            CompletionKind::Command => {
                let mut ranked: Vec<_> = sources
                    .commands
                    .iter()
                    .filter_map(|(name, cmd)| {
                        let name = name.as_str().trim_start_matches('/');
                        Some((match_at(&lower, name)?, name, &cmd.help))
                    })
                    .collect();
                if ranked.is_empty()
                    && !query.is_empty()
                    && !query.contains('/')
                    && input.cursor() == input.text().len()
                    && input.answering().is_none()
                    && !pasted
                    && sources.room_for_help()
                {
                    by_help = true;
                    ranked.extend(sources.commands.iter().filter_map(|(name, cmd)| {
                        let name = name.as_str().trim_start_matches('/');
                        Some((match_at(&lower, &cmd.help)?, name, &cmd.help))
                    }));
                }
                ranked.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
                ranked
                    .into_iter()
                    .map(|(_, text, detail)| Candidate {
                        text: text.to_owned(),
                        detail: detail.clone(),
                    })
                    .collect()
            }
            CompletionKind::Arg(_) | CompletionKind::Marker(_) => {
                let mut ranked: Vec<_> = sources
                    .added
                    .iter()
                    .filter(|s| s.is_for(kind, command))
                    .flat_map(|s| &s.candidates)
                    .filter_map(|item| Some((match_at(&lower, &item.text)?, item)))
                    .collect();
                ranked.sort_by_key(|(at, _)| *at);
                ranked.into_iter().map(|(_, item)| item.clone()).collect()
            }
            CompletionKind::Path => path_items(index.paths(), &lower),
        };
        // A list listed again keeps the item selected, where it still is.
        let selected = prev
            .open()
            .filter(|open| open.kind == kind && open.start == start && open.by_help == by_help)
            .and_then(|open| open.items.get(open.selected))
            .and_then(|was| {
                items.iter().position(|item| match kind {
                    CompletionKind::Command => item.text == was.text,
                    _ => item == was,
                })
            })
            .unwrap_or(0);
        let completion = (!items.is_empty()).then(|| Completion {
            kind,
            start,
            query: query.into_owned(),
            items,
            selected,
            by_help,
            pasted: pasted && kind == CompletionKind::Command,
            complete,
            open,
            listed_for: Default::default(),
        });
        // Enter on these sends the paste, or only closes its quote.
        let kept = |list: &Completion| {
            list.is_exact()
                || (list.open
                    && (list.items.get(list.selected)).is_some_and(|item| item.text == list.query))
        };
        if pasted && !completion.as_ref().is_some_and(kept) {
            return CompletionState::Suppressed(input.text().to_owned());
        }
        completion.map_or(CompletionState::Idle, |mut list| {
            list.listed_for = (input.text().to_owned(), input.cursor());
            CompletionState::Open(Arc::new(list))
        })
    })();
}

/// The best [`SHOWN`] paths for `query`: those whose file name matches
/// before those where only a directory does, then by where it matches,
/// shallower paths first.
fn path_items(paths: &[String], query: &str) -> Vec<Candidate> {
    let mut ranked: Vec<((bool, usize, usize), &String)> = paths
        .iter()
        .filter_map(|path| {
            let trimmed = path.trim_end_matches('/');
            let name = trimmed.rsplit('/').next().unwrap_or(trimmed);
            let (in_directory, at) = match match_at(query, name) {
                Some(at) => (false, at),
                None => (true, match_at(query, path)?),
            };
            Some(((in_directory, at, trimmed.matches('/').count()), path))
        })
        .collect();
    // Equal keys include the entire path, so ties produce identical candidates.
    if ranked.len() > SHOWN {
        ranked.select_nth_unstable(SHOWN);
        ranked.truncate(SHOWN);
    }
    ranked.sort_unstable();
    ranked
        .into_iter()
        .map(|(_, path)| Candidate {
            text: path.clone(),
            detail: String::new(),
        })
        .collect()
}

/// Walks the project again once its watch saw a change while an `@` path
/// is typed, and takes a finished walk to update the completion with it.
pub(crate) fn receive_paths(
    mut index: ResMut<FileIndex>,
    mut changes: MessageReader<FileChanges>,
    walks: Query<(Entity, &WalkedPaths)>,
    mut view: ResMut<TuiView>,
    input: Query<&Editor, With<MainEditor>>,
    sources: Sources,
    (wake, mut commands): (Res<Wake>, Commands),
) {
    let Ok(input) = input.single() else {
        return;
    };
    let watch = index.0.as_ref().map(|state| state.watch);
    let changed = changes
        .read()
        .filter(|c| Some(c.watch) == watch && c.event.names_files())
        .count()
        > 0;
    if changed && let Some(state) = index.0.as_mut() {
        state.fresh = false;
    }
    let (mut walked, mut stale) = (false, false);
    for (walk, WalkedPaths(paths)) in &walks {
        commands.entity(walk).try_despawn();
        let Some(state) = index.0.as_mut().filter(|state| state.walk == Some(walk)) else {
            continue;
        };
        state.walk = None;
        // A failed walk stays fresh: only a change its watch sees, or
        // another root, walks again, not each key typed. One a change
        // overtook is walked again now.
        match paths {
            Some(paths) => {
                state.paths = paths.clone();
                walked = true;
            }
            None => stale |= !state.fresh,
        }
    }
    if changed || walked || stale {
        update(
            &mut view,
            input,
            &mut index,
            (&sources, walked),
            &wake,
            &mut commands,
        );
    }
}

/// Brings the completion up to date with the input once it changed, by a
/// key or a plugin, and lists it again once a plugin's sources changed.
pub(crate) fn follow_input(
    mut index: ResMut<FileIndex>,
    mut view: ResMut<TuiView>,
    input: Query<Ref<Editor>, With<MainEditor>>,
    sources: Sources,
    (changed, mut removed): (
        Query<(), Changed<CompletionSource>>,
        RemovedComponents<CompletionSource>,
    ),
    (commands_changed, mut gone, mut enabled, mut unnamed): (
        Query<
            (),
            (
                With<SlashCommand>,
                Allow<Disabled>,
                Or<(Changed<SlashCommand>, Changed<Name>, Added<Disabled>)>,
            ),
        >,
        RemovedComponents<SlashCommand>,
        RemovedComponents<Disabled>,
        RemovedComponents<Name>,
    ),
    mut room: bevy_ecs::system::Local<bool>,
    (wake, mut commands): (Res<Wake>, Commands),
) {
    let renewed = !changed.is_empty() || removed.read().count() > 0;
    let Ok(input) = input.single() else {
        return;
    };
    // Another root is walked while an `@` path is typed, with or without a
    // list open: a walk that failed left none.
    let root_changed = index
        .root()
        .is_some_and(|root| root != sources.project_root())
        && matches!(
            token(&input, &sources.added),
            Some((CompletionKind::Path, ..))
        );
    if root_changed {
        index.refresh(&wake, sources.project(), &mut commands);
    }
    let available = sources.room_for_help();
    let room_changed = std::mem::replace(&mut *room, available) != available;
    let registry_changed = gone.read().count() > 0
        || unnamed.read().count() > 0
        || enabled
            .read()
            .any(|entity| sources.commands.contains(entity));
    let renewed = renewed
        || root_changed
        || (input.text().starts_with('/')
            && (room_changed || registry_changed || !commands_changed.is_empty()));
    if input.is_changed() || renewed {
        update(
            &mut view,
            &input,
            &mut index,
            (&sources, renewed),
            &wake,
            &mut commands,
        );
    }
}

/// Where the lowercased query first appears in lowercased `text`.
fn match_at(lower: &str, text: &str) -> Option<usize> {
    text.to_lowercase().find(lower)
}

#[cfg(test)]
mod tests;
