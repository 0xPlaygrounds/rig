//! The native session views, for any front: [`SessionPicker`] lists saved
//! sessions, or the entries of one agent's conversation, in a plain
//! [`Picker`] that [`SessionPickerPlugin`] fills in place as items are
//! read off the main thread, newest first, and previews the highlighted item
//! ([`PickPreview`]). `/resume` and `/fork at` are this view; a program
//! without Bevy reads the same with `Home::saved_sessions`,
//! `SessionMeta::read` and `read_conversation`. A plugin opens one with its
//! own source, filter, labels and command:
//!
//! ```no_run
//! use rig_basics::session_picker::{SessionFilter, SessionPicker};
//! use rig_harness::prelude::*;
//!
//! fn delete_which(agent: Entity, mut commands: Commands) {
//!     commands.spawn((
//!         Picker::new("Delete which session?").for_agent(agent),
//!         SessionPicker {
//!             command: "delete {session}".into(),
//!             filter: SessionFilter { running: true, ..Default::default() },
//!             ..Default::default()
//!         },
//!     ));
//! }
//! ```

use std::fs;
use std::path::{self, Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use bevy_tasks::{AsyncComputeTaskPool, TaskPool};
use rig_core::conversation::{Conversation, MessageId};
use rig_ecs::prelude::{PollTasks, Running, Wake};
use rig_ecs::session_log::SessionStore;
use rig_harness::harness_protocol::{Home, SessionDir, SessionId};
use rig_memory::{SessionMeta, Store, excerpt, read_conversation, title_of};
use rig_tools::ago;

use rig_harness::host::session::{SessionPaths, StoreOpener};
use rig_harness::pick::{Highlighted, Pick, PickItem, PickPreview, Picker};
use rig_harness::services::RigHome;

/// How many sessions one task reads.
const BATCH: usize = 16;

/// A saved session as a listing shows it.
#[derive(Clone, Debug)]
pub struct SessionEntry {
    /// Its id.
    pub id: SessionId,
    /// The name the user gave it.
    pub name: Option<String>,
    /// What its store says about it; empty when it has no listing.
    pub meta: SessionMeta,
    /// The directory it runs in, if known.
    pub directory: Option<PathBuf>,
    /// When it last changed.
    pub updated: SystemTime,
    /// Whether a rig runs it now, this one or another.
    pub running: bool,
}

impl SessionEntry {
    /// The saved session in `dir`, read from its store as `stores` opens it
    /// and from its directory's files; `None` when it is not a saved
    /// session. Its logs are not read.
    pub fn read(dir: &SessionDir, stores: &StoreOpener) -> Option<Self> {
        let id = dir.id().filter(|_| dir.is_saved())?;
        let store = stores.open(dir).ok();
        Some(Self::of(id, dir, store.as_deref()))
    }

    /// The session `id` in `dir`, its listing read from `store`.
    fn of(id: SessionId, dir: &SessionDir, store: Option<&dyn Store>) -> Self {
        let meta = store.and_then(SessionMeta::read).unwrap_or_default();
        let updated = match meta.updated {
            0 => fs::metadata(dir.path()).and_then(|meta| meta.modified()),
            ms => Ok(UNIX_EPOCH + Duration::from_millis(ms)),
        };
        Self {
            name: dir.name().ok().flatten(),
            directory: dir.working_directory().ok().flatten(),
            updated: updated.unwrap_or(UNIX_EPOCH),
            running: dir.runs_elsewhere(),
            meta,
            id,
        }
    }

    /// One line: its name or title, its labels and its listed values.
    pub fn label(&self) -> String {
        let meta = &self.meta;
        let mut label = match (&self.name, meta.title.as_str()) {
            (Some(name), _) => name.clone(),
            (None, "") => format!("session {}", self.id),
            (None, title) => title.to_owned(),
        };
        let listed = meta.listed.values().map(|saved| match saved {
            serde_json::Value::String(text) => title_of(text),
            value => title_of(&value.to_string()),
        });
        let shown = meta.labels.values().cloned().chain(listed);
        for text in shown.filter(|text| !text.is_empty()) {
            label.push_str(&format!("  · {text}"));
        }
        label
    }

    /// What is shown beside the label: the last two parts of its
    /// directory, as `…/rig-drive/work` (the whole directory when that is
    /// no longer), and how long ago it changed.
    pub fn detail(&self) -> String {
        let ago = ago(self.updated.elapsed().unwrap_or_default());
        match &self.directory {
            Some(directory) => format!("{} · {ago}", compact(directory)),
            None => ago,
        }
    }

    /// What is shown when the user asks for more: its whole
    /// [`label`](Self::label), then its whole directory.
    pub fn more(&self) -> String {
        self.with_directory(self.label())
    }

    fn with_directory(&self, mut label: String) -> String {
        if let Some(directory) = &self.directory {
            label.push('\n');
            label.push_str(&tilde(directory));
        }
        label
    }
}

/// `path` as [`tilde`] shows it, cut to its last two parts after `…/` when
/// that is shorter.
fn compact(path: &Path) -> String {
    let shown = tilde(path);
    let mut parts = Path::new(&shown)
        .components()
        .filter_map(|part| match part {
            path::Component::Normal(part) => Some(part.to_string_lossy()),
            _ => None,
        });
    let (Some(last), Some(parent)) = (parts.next_back(), parts.next_back()) else {
        return shown;
    };
    let separator = path::MAIN_SEPARATOR;
    let compact = format!("…{separator}{parent}{separator}{last}");
    // `~/rig/work` says more than `…/rig/work`, in as many columns.
    match compact.chars().count() < shown.chars().count() {
        true => compact,
        false => shown,
    }
}

/// `path` with the home directory shown as `~`.
pub(crate) fn tilde(path: &Path) -> String {
    match std::env::home_dir().and_then(|home| path.strip_prefix(home).ok()) {
        Some(rest) if rest.as_os_str().is_empty() => "~".to_owned(),
        Some(rest) => format!("~{}{}", path::MAIN_SEPARATOR, rest.display()),
        None => path.display().to_string(),
    }
}

/// The native session picker: put it on an entity (it requires a
/// [`Picker`]) and, when [`SessionPickerPlugin`] is loaded, the picker is
/// filled in place as items are read, newest first, and previews the
/// highlighted one when `preview` is set. Picking runs `command` with
/// `{session}`, `{agent}` and `{entry}` replaced; with an empty `command`,
/// read `Picked` (the item's position is in `Chosen`) and [`SessionPicked`]
/// on the same entity. A session's label holds its labels and listed values
/// (rig-harness' `SavedAs::listed`). The items are the `Picker`'s, filled in
/// [`SessionPickerSystems`]: a system after it may change their labels,
/// details and more, but not add, remove or reorder them, as a pick names the
/// session at the item's position. A [`SessionFilter`] matches the text
/// the fill wrote, not a later system's.
#[derive(Component, Clone, Debug)]
#[require(Picker, SessionPicked, SessionView)]
pub struct SessionPicker {
    /// What it lists.
    pub source: SessionSource,
    /// Which of them.
    pub filter: SessionFilter,
    /// The command picking an item runs, its placeholders replaced.
    pub command: String,
    /// Whether the highlighted item is previewed.
    pub preview: bool,
}

/// The saved sessions, no filter, no command, and a preview.
impl Default for SessionPicker {
    fn default() -> Self {
        Self {
            source: SessionSource::Saved,
            filter: SessionFilter::default(),
            command: String::new(),
            preview: true,
        }
    }
}

/// What a [`SessionPicker`] lists.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum SessionSource {
    /// The saved sessions of this home.
    #[default]
    Saved,
    /// These sessions.
    Sessions(Vec<SessionId>),
    /// The entries of an agent's conversation, as one-line excerpts: pick
    /// a turn, a message.
    Entries {
        /// The session; this one with `None`.
        session: Option<SessionId>,
        /// The agent; the main one with `None`.
        agent: Option<String>,
    },
}

/// Which sessions a [`SessionPicker`] lists.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SessionFilter {
    /// Whether sessions a rig runs, this one included, are listed too.
    pub running: bool,
    /// Only the sessions that ran in this directory.
    pub project: Option<PathBuf>,
    /// Only the sessions whose label, detail or more holds this text.
    pub text: String,
}

/// What was picked from a [`SessionPicker`], as data, put on its entity
/// before `Picked` is triggered: the session, agent and entry it names.
#[derive(Component, Clone, Debug, Default, PartialEq, Eq)]
pub struct SessionPicked {
    /// The session; `None` for this one.
    pub session: Option<SessionId>,
    /// The agent, for an entry.
    pub agent: Option<String>,
    /// The entry.
    pub entry: Option<MessageId>,
}

impl SessionFilter {
    fn item(&self, session: &SessionEntry, current: bool) -> Option<PickItem> {
        if (!self.running && (session.running || current))
            || (self.project.is_some() && session.directory != self.project)
        {
            return None;
        }
        let label = session.label();
        let detail = session.detail();
        let more = session.with_directory(label.clone());
        if !self.text.is_empty() {
            let text = self.text.to_lowercase();
            if ![&label, &detail, &more]
                .iter()
                .any(|part| part.to_lowercase().contains(&text))
            {
                return None;
            }
        }
        Some(PickItem {
            label,
            detail: Some(detail),
            more: Some(more),
            ..Default::default()
        })
    }
}

/// What a [`SessionPicker`] read so far, on its entity, and what each of
/// its picker's items names.
#[derive(Component, Default)]
struct SessionView {
    /// Where the sessions it reads are.
    home: Option<Home>,
    /// The source it read, to start again when the picker's changes.
    source: Option<SessionSource>,
    read: Read,
    /// The running session if listed, which may live outside `home`.
    current: Option<SessionDir>,
    /// Only saved sessions need a row map. Entries retain conversation order.
    shown: Vec<Option<SessionId>>,
    /// Only session previews need a task. `None` names the running session.
    previews: Vec<(Option<SessionId>, PickPreview)>,
    previewing: Option<(Option<SessionId>, Entity)>,
}

/// What one task read for a [`SessionPicker`].
#[derive(Component)]
enum Read {
    /// Some saved sessions.
    Sessions(Vec<SessionEntry>),
    /// A session, its agent and the agent's conversation.
    Entries(SessionId, String, Conversation),
    Failed(String),
}

impl Default for Read {
    fn default() -> Self {
        Self::Sessions(Vec::new())
    }
}

impl SessionView {
    fn picked(&self, at: usize) -> Option<SessionPicked> {
        match &self.read {
            Read::Failed(_) => None,
            Read::Sessions(_) => Some(SessionPicked {
                session: self.shown.get(at)?.clone(),
                ..Default::default()
            }),
            Read::Entries(id, agent, conversation) => Some(SessionPicked {
                session: self.current.is_none().then(|| id.clone()),
                agent: Some(agent.clone()),
                entry: Some(conversation.id(at)?),
            }),
        }
    }
}

/// A task reading for the session picker it names.
#[derive(Component)]
#[relationship(relationship_target = Reading)]
struct ReadFor(Entity);

/// The tasks reading for a session picker: dropped with it.
#[derive(Component, Default)]
#[relationship_target(relationship = ReadFor, linked_spawn)]
struct Reading(Vec<Entity>);

/// What a preview task of [`Reading`] read: what it previews, and the
/// preview.
#[derive(Component)]
struct PreviewDone(Option<SessionId>, PickPreview);

/// Opens session stores off the main thread: the running session's as it
/// runs, any other as [`StoreOpener`] opens it.
#[derive(Clone)]
struct Opener {
    stores: StoreOpener,
    home: Home,
    running: Option<(SessionDir, Arc<dyn Store>)>,
}

impl Opener {
    /// The store of the session in `dir`.
    fn open(&self, dir: &SessionDir) -> Result<Arc<dyn Store>, String> {
        match &self.running {
            Some((running, store)) if running.path() == dir.path() => Ok(store.clone()),
            _ => self.stores.open(dir).map_err(|failure| failure.to_string()),
        }
    }

    fn entries(&self, session: Option<&SessionId>, agent: Option<&str>) -> Result<Read, String> {
        let dir = match session {
            Some(id) => self.home.session(id),
            None => self
                .running
                .as_ref()
                .map(|(dir, _)| dir.clone())
                .ok_or("there is no running session")?,
        };
        let id = dir.id().ok_or("the session has no id")?;
        let (agent, conversation) =
            read_conversation(&*self.open(&dir)?, agent).map_err(|why| why.to_string())?;
        Ok(Read::Entries(id, agent, conversation))
    }
}

/// What the systems of the session picker read of the app.
#[derive(bevy_ecs::system::SystemParam)]
struct Sessions<'w> {
    home: Option<Res<'w, RigHome>>,
    stores: Option<Res<'w, StoreOpener>>,
    paths: Option<Res<'w, SessionPaths>>,
    store: Option<Res<'w, SessionStore>>,
    wake: Option<Res<'w, Wake>>,
}

impl Sessions<'_> {
    fn opener(&self) -> Opener {
        let stores = self.stores.as_deref().cloned().unwrap_or_default();
        let running = self.paths.as_ref().and_then(|paths| {
            let store = self
                .store
                .as_ref()
                .map(|store| store.0.clone())
                .or_else(|| stores.open(&paths.0).ok())?;
            Some((paths.0.clone(), store))
        });
        Opener {
            home: self
                .home
                .as_ref()
                .map_or_else(Home::from_env, |home| home.0.clone()),
            stores,
            running,
        }
    }

    /// Runs `work` for the picker `picker`, ending as `C` on its entity.
    fn spawn<C: Component>(
        &self,
        picker: Entity,
        commands: &mut Commands,
        work: impl FnOnce() -> C + Send + 'static,
    ) -> Entity {
        let pool = AsyncComputeTaskPool::get_or_init(TaskPool::default);
        let wake = self.wake.as_deref().cloned().unwrap_or_default();
        let running = Running::spawn_into::<C, C>(pool, &wake, async move { work() });
        commands
            .spawn((Name::new("session picker"), ReadFor(picker), running))
            .id()
    }
}

/// Starts reading for each session picker added, or whose source changed;
/// one whose filter changed is filled again.
fn start(
    mut pickers: Query<(Entity, &SessionPicker, &mut SessionView), Changed<SessionPicker>>,
    sessions: Sessions,
    mut commands: Commands,
) {
    for (entity, picker, mut view) in &mut pickers {
        if view.source.as_ref() == Some(&picker.source) {
            view.set_changed();
            continue;
        }
        commands.entity(entity).despawn_related::<Reading>();
        let opener = sessions.opener();
        *view = SessionView {
            home: Some(opener.home.clone()),
            source: Some(picker.source.clone()),
            ..SessionView::default()
        };
        let dirs = match &picker.source {
            SessionSource::Saved => opener.home.saved_sessions(),
            SessionSource::Sessions(ids) => ids
                .iter()
                .filter_map(|id| {
                    let dir = opener.home.session(id);
                    dir.is_saved().then(|| (id.clone(), dir))
                })
                .collect(),
            SessionSource::Entries { session, agent } => {
                let (session, agent) = (session.clone(), agent.clone());
                sessions.spawn(entity, &mut commands, move || {
                    opener
                        .entries(session.as_ref(), agent.as_deref())
                        .unwrap_or_else(Read::Failed)
                });
                continue;
            }
        };
        let mut dirs = dirs.into_iter().peekable();
        while dirs.peek().is_some() {
            let batch: Vec<_> = dirs.by_ref().take(BATCH).collect();
            let opener = opener.clone();
            sessions.spawn(entity, &mut commands, move || {
                let read = batch.into_iter().map(|(id, dir)| {
                    let store = opener.open(&dir).ok();
                    SessionEntry::of(id, &dir, store.as_deref())
                });
                Read::Sessions(read.collect())
            });
        }
    }
}

/// Takes what a task read into its picker's view, to be filled in.
fn read_done(
    done: On<Insert<Read>>,
    mut tasks: Query<(&ReadFor, &mut Read)>,
    mut views: Query<&mut SessionView>,
    mut commands: Commands,
) {
    let Ok((ReadFor(picker), mut read)) = tasks.get_mut(done.entity) else {
        return;
    };
    let read = std::mem::take(&mut *read);
    commands.entity(done.entity).despawn();
    let Ok(mut view) = views.get_mut(*picker) else {
        return;
    };
    match (&mut view.read, read) {
        (Read::Sessions(sessions), Read::Sessions(batch)) => {
            sessions.extend(batch);
            sessions.sort_by_key(|session| std::cmp::Reverse(session.updated));
        }
        (read, batch) => *read = batch,
    }
}

/// Fills each session picker whose view or filter changed in place with
/// what its view read that it lists, and keeps in the view what each item
/// names.
fn fill(
    mut pickers: Query<
        (&SessionPicker, &mut SessionView, &mut Picker),
        Or<(Changed<SessionView>, Changed<SessionPicker>)>,
    >,
    paths: Option<Res<SessionPaths>>,
) {
    for (picker, mut view, mut items) in &mut pickers {
        fill_one(picker, &mut view, &mut items, paths.as_deref());
    }
}

/// Fills `items` in place with what `view` read that `picker` lists,
/// labelled as it says, and keeps in `view` what each item names.
fn fill_one(
    picker: &SessionPicker,
    view: &mut SessionView,
    items: &mut Mut<Picker>,
    paths: Option<&SessionPaths>,
) {
    let current = paths.and_then(|paths| paths.id());
    view.shown.clear();
    view.current = None;
    let mut new = Vec::new();
    match &view.read {
        Read::Failed(why) => {
            let body = format!("Could not read it: {why}");
            if items.body != body {
                items.body = body;
            }
        }
        Read::Entries(id, agent, conversation) => {
            view.current = paths
                .filter(|_| current.as_ref() == Some(id))
                .map(|paths| paths.0.clone());
            for entry in conversation.entries() {
                let detail = entry.id.to_string();
                let command = picker.command(id, agent, &detail);
                new.push(PickItem::new(excerpt(&entry), command).detail(detail));
            }
        }
        Read::Sessions(sessions) => {
            for session in sessions {
                let current = current.as_ref() == Some(&session.id);
                let Some(mut item) = picker.filter.item(session, current) else {
                    continue;
                };
                if current {
                    view.current = paths.map(|paths| paths.0.clone());
                }
                item.command = picker.command(&session.id, "", "");
                new.push(item);
                view.shown.push((!current).then(|| session.id.clone()));
            }
        }
    }
    if items.items != new {
        items.items = new;
    }
}

impl SessionPicker {
    fn command(&self, session: &SessionId, agent: &str, entry: &str) -> String {
        if self.command.is_empty() {
            return String::new();
        }
        self.command
            .replace("{session}", session.as_str())
            .replace("{agent}", agent)
            .replace("{entry}", entry)
    }
}

/// Previews the highlighted item of each session picker that previews:
/// from what was read already, else from a task reading its agent's
/// conversation.
fn preview(
    mut pickers: Query<
        (
            Entity,
            &SessionPicker,
            &Highlighted,
            &mut SessionView,
            Option<&PickPreview>,
        ),
        Or<(Changed<Highlighted>, Changed<SessionView>)>,
    >,
    sessions: Sessions,
    mut commands: Commands,
) {
    for (entity, picker, highlighted, mut view, shown) in &mut pickers {
        if !picker.preview {
            continue;
        }
        if let Read::Entries(_, _, conversation) = &view.read {
            if let Some(id) = conversation.id(highlighted.0) {
                let ready = PickPreview::Conversation {
                    conversation: conversation.clone(),
                    at: Some(id),
                };
                if shown != Some(&ready) {
                    commands.entity(entity).insert(ready);
                }
            }
            continue;
        }
        let Some(picked) = view.shown.get(highlighted.0) else {
            continue;
        };
        if let Some((_, ready)) = view.previews.iter().find(|(id, _)| id == picked) {
            if shown != Some(ready) {
                commands.entity(entity).insert(ready.clone());
            }
            continue;
        }
        if view
            .previewing
            .as_ref()
            .is_some_and(|(previewing, _)| previewing == picked)
        {
            continue;
        }
        let dir = match (picked, &view.home, &view.current) {
            (Some(id), Some(home), _) => home.session(id),
            (None, _, Some(dir)) => dir.clone(),
            _ => continue,
        };
        let picked = picked.clone();
        if let Some((_, task)) = view.previewing.take() {
            commands.entity(task).try_despawn();
        }
        let opener = sessions.opener();
        let asked = picked.clone();
        let task = sessions.spawn(entity, &mut commands, move || {
            let read = opener
                .open(&dir)
                .and_then(|store| read_conversation(&*store, None).map_err(|why| why.to_string()));
            let preview = match read {
                Ok((_, conversation)) => PickPreview::Conversation {
                    conversation,
                    at: None,
                },
                Err(why) => PickPreview::Text(format!("Cannot preview it: {why}")),
            };
            PreviewDone(asked, preview)
        });
        view.bypass_change_detection().previewing = Some((picked, task));
    }
}

/// Keeps a preview read, and shows it while its item is highlighted.
fn preview_done(
    done: On<Insert<PreviewDone>>,
    tasks: Query<(&ReadFor, &PreviewDone)>,
    mut pickers: Query<(&mut SessionView, &Highlighted)>,
    mut commands: Commands,
) {
    let Ok((ReadFor(picker), PreviewDone(picked, preview))) = tasks.get(done.entity) else {
        return;
    };
    commands.entity(done.entity).despawn();
    let Ok((mut view, highlighted)) = pickers.get_mut(*picker) else {
        return;
    };
    let view = view.bypass_change_detection();
    if view
        .previewing
        .as_ref()
        .is_some_and(|(previewing, _)| previewing == picked)
    {
        view.previewing = None;
    }
    view.previews.push((picked.clone(), preview.clone()));
    if view.shown.get(highlighted.0) == Some(picked) {
        commands.entity(*picker).insert(preview.clone());
    }
}

/// Puts what the item picked from a session picker names on it, before
/// the harness triggers `Picked`.
fn picked(pick: On<Pick>, mut pickers: Query<(&SessionView, &mut SessionPicked)>) {
    let Ok((view, mut picked)) = pickers.get_mut(pick.entity) else {
        return;
    };
    let first = pick
        .chosen
        .as_ref()
        .and_then(|chosen| chosen.items.iter().min());
    if let Some(named) = first.and_then(|at| view.picked(*at)) {
        *picked = named;
    }
}

/// Fills and previews every [`SessionPicker`]. A plugin that shows one
/// calls `app.ensure_plugin(SessionPickerPlugin)`.
#[derive(Default)]
pub struct SessionPickerPlugin;

/// Where [`SessionPickerPlugin`] fills session pickers' items, in
/// `Update`: order a system after it to change their labels.
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SessionPickerSystems;

impl Plugin for SessionPickerPlugin {
    fn build(&self, app: &mut App) {
        let fill = fill.in_set(SessionPickerSystems);
        app.add_systems(Update, (start, fill, preview).chain().after(PollTasks))
            .add_observer(read_done)
            .add_observer(preview_done)
            .add_observer(picked);
    }
}

#[cfg(test)]
mod tests;
