//! What each plugin added, as data in the world: one entity per plugin the
//! agent is built with ([`Loaded`], its `Name` and [`PluginSource`]), and
//! [`ProvidedBy`] on what that plugin spawned, such as its commands,
//! tools, prompt sections, observers and the plugins it loads. "What did
//! plugin X add" is a query for `ProvidedBy(x)`; which plugin added a
//! schedule's system is in [`PluginSystems`]; what it keeps with the
//! session is its [`Keeps`].
//!
//! Every named entity, observer and schedule system a plugin adds in its
//! `build`, `finish` and `cleanup` is attributed. What it spawns later, such as a
//! tool an MCP server lists, it attributes itself, with its entity from
//! [`PluginEntity<P>`]:
//!
//! ```no_run
//! use rig_harness::prelude::*;
//!
//! #[derive(Default)]
//! struct McpPlugin;
//!
//! impl Plugin for McpPlugin {
//!     fn build(&self, _app: &mut App) {}
//! }
//!
//! fn spawn_listed_tool(me: Option<Res<PluginEntity<McpPlugin>>>, mut commands: Commands) {
//!     let tool = commands.spawn(Name::new("listed tool")).id();
//!     if let Some(me) = me {
//!         commands.entity(tool).insert(ProvidedBy(me.entity()));
//!     }
//! }
//! ```

use std::collections::{HashMap, HashSet};
use std::marker::PhantomData;

use bevy_app::prelude::*;
use bevy_ecs::observer::Observer;
use bevy_ecs::prelude::*;
use bevy_ecs::schedule::{InternedScheduleLabel, Schedules, SystemKey};
use bevy_ecs::system::ScheduleSystem;
use bevy_log::error;
use bevy_reflect::prelude::*;
use rig_ecs::prelude::Notice;
use rig_ecs::restore::SavedKeys;
use rig_ecs::stage::AgentPass;

/// Where a plugin comes from, on the entity [`load`] spawns for it.
#[derive(Component, Reflect, Clone, Debug)]
#[reflect(Component, Clone, Debug)]
pub struct PluginSource {
    /// Its package, such as `rig-harness`.
    pub package: String,
    /// Where the package is built from, as the launcher names it, such
    /// as `path /home/me/.rig/plugins/viz` or `version 0.3`; empty for a
    /// plugin another plugin loaded.
    pub source: String,
}

/// The plugin that spawned this entity.
#[derive(Component, Reflect, Debug)]
#[reflect(Component)]
#[relationship(relationship_target = Provides)]
pub struct ProvidedBy(pub Entity);

/// What a plugin spawned.
#[derive(Component, Reflect, Debug)]
#[reflect(Component)]
#[relationship_target(relationship = ProvidedBy)]
pub struct Provides(Vec<Entity>);

/// The entity [`load`] spawned for the plugin `P`, for what `P` spawns
/// while the app runs.
#[derive(Resource)]
pub struct PluginEntity<P: Plugin> {
    entity: Entity,
    plugin: PhantomData<fn() -> P>,
}

impl<P: Plugin> PluginEntity<P> {
    /// The plugin's entity.
    pub fn entity(&self) -> Entity {
        self.entity
    }
}

/// Which plugin added each schedule system, by the system's name and its
/// schedule's label (such as `AgentPass`), as [`load`] saw it. Two plugins
/// that add a system of the same name to one schedule are told apart by
/// neither; a system a plugin adds later, while the app runs, is no
/// plugin's.
#[derive(Resource, Default, Debug)]
pub struct PluginSystems(HashMap<String, HashMap<String, Option<Entity>>>);

/// A display name is attributable only while every declaration agrees.
pub(crate) fn record_owner(
    owners: &mut HashMap<String, Option<Entity>>,
    name: String,
    plugin: Entity,
) {
    let by = owners.entry(name).or_insert(Some(plugin));
    if *by != Some(plugin) {
        *by = None;
    }
}

impl PluginSystems {
    /// The plugin that added the system `system` to the schedule labelled
    /// `schedule`, if one plugin did.
    pub fn plugin(&self, system: &str, schedule: &str) -> Option<Entity> {
        *self.0.get(schedule)?.get(system)?
    }

    /// Records each system added since `before` as `plugin`'s.
    fn record(
        world: &mut World,
        before: &HashSet<(InternedScheduleLabel, SystemKey)>,
        plugin: Entity,
    ) {
        let added: Vec<_> = systems(world)
            .filter(|(key, _)| !before.contains(key))
            .map(|((label, _), system)| (label, system.name().to_string()))
            .collect();
        let mut owners = world.get_resource_or_init::<PluginSystems>();
        for (label, name) in added {
            let schedule = owners.0.entry(format!("{label:?}")).or_default();
            record_owner(schedule, name, plugin);
        }
    }
}

/// Each pair of systems of one [`AgentPass`] stage that use the same data,
/// one writing it, with no order between them, so which runs first is
/// chance: one line each, naming their plugins (by type, or `the harness`
/// for the harness's, the kernel's and Bevy's own), the systems and the
/// data. It initializes the agent loop, as the loop's first run would; an
/// app without one has none. `rig plugin check --build` reports these for
/// the plugins the settings turn on, and a debug build at its start
/// ([`check_stages_at_start`]).
pub fn stage_conflicts(world: &mut World) -> Vec<String> {
    let label = format!("{AgentPass:?}");
    let conflicts = world.try_schedule_scope(AgentPass, |world, pass| {
        // Named before the build, which moves the systems out of the graph
        // into the schedule a run has.
        let built = pass.systems().into_iter().flatten();
        let names: HashMap<SystemKey, _> = (pass.graph().systems.iter())
            .map(|(key, system, _)| (key, system))
            .chain(built)
            .map(|(key, system)| (key, system.name()))
            .collect();
        let failure = pass.initialize(world).err();
        let graph = pass.graph();
        if let Some(failure) = failure
            && graph.conflicting_systems().is_empty()
        {
            return vec![format!(
                "the agent loop does not build: {}",
                failure.to_string(graph, world)
            )];
        }
        let systems = world.get_resource::<PluginSystems>();
        let plugin = |system: &str| {
            systems
                .and_then(|systems| systems.plugin(system, &label))
                .and_then(|plugin| world.get::<Name>(plugin))
                .map_or_else(|| "the harness".to_owned(), |name| format!("`{name}`"))
        };
        let name = |key| {
            names
                .get(key)
                .map_or("an unnamed system", std::ops::Deref::deref)
        };
        graph
            .conflicting_systems()
            .iter()
            .map(|(first, second, data)| {
                let (first, second) = (name(first), name(second));
                let mut on = data
                    .iter()
                    .filter_map(|id| world.components().get_name(*id))
                    .map(|name| name.to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                if first.is_empty() {
                    return format!("the agent loop does not build: {on}");
                }
                if on.is_empty() {
                    on = "the whole world".to_owned();
                }
                let plugins = match (plugin(first), plugin(second)) {
                    (one, other) if one == other => one,
                    (one, other) => format!("{one} and {other}"),
                };
                format!("{plugins}: {first} and {second}, on {on}")
            })
            .collect()
    });
    conflicts.unwrap_or_default()
}

/// Shows each of the app's [`stage_conflicts`] as a warning notice at its
/// start. The generated `main.rs` adds it to a debug build.
pub fn check_stages_at_start(app: &mut App) {
    app.add_systems(Startup, warn_stage_conflicts);
}

fn warn_stage_conflicts(world: &mut World) {
    for conflict in stage_conflicts(world) {
        world.write_message(Notice::warn(
            None,
            format!(
                "Agent-loop systems use the same data with no order between them, so which \
                 runs first is chance: {conflict}"
            ),
        ));
    }
}

/// Every system of every schedule, by its schedule's label.
fn systems(
    world: &World,
) -> impl Iterator<Item = ((InternedScheduleLabel, SystemKey), &ScheduleSystem)> {
    world
        .get_resource::<Schedules>()
        .into_iter()
        .flat_map(Schedules::iter)
        .flat_map(|(_, schedule)| {
            let label = schedule.label();
            schedule
                .graph()
                .systems
                .iter()
                .map(move |(key, system, _)| ((label, key), system))
        })
}

/// The plugin `P` added through [`load`], from `package` at `source`: how
/// the generated program's `PluginGroup` adds each plugin the settings turn
/// on, so each gets its entity and [`PluginSource`].
///
/// ```no_run
/// use rig_harness::prelude::*;
/// use rig_harness::{Loaded, PluginGroupBuilder};
///
/// #[derive(Default)]
/// struct MyPlugin;
///
/// impl Plugin for MyPlugin {
///     fn build(&self, _app: &mut App) {}
/// }
///
/// struct Chosen;
///
/// impl PluginGroup for Chosen {
///     fn build(self) -> PluginGroupBuilder {
///         PluginGroupBuilder::start::<Self>().add(Loaded::<MyPlugin>::new("my-plugin", "version 0.1"))
///     }
/// }
/// ```
pub struct Loaded<P> {
    name: Option<&'static str>,
    package: &'static str,
    source: &'static str,
    plugin: PhantomData<fn() -> P>,
}

impl<P> Loaded<P> {
    /// The plugin `P`, from `package` at `source`, as the launcher names
    /// it, such as `path /home/me/.rig/plugins/viz` or `version 0.3`.
    pub const fn new(package: &'static str, source: &'static str) -> Self {
        Self {
            name: None,
            package,
            source,
            plugin: PhantomData,
        }
    }

    /// Sets the `Name` component recorded on this plugin's entity instead of
    /// `Plugin::name`, keeping Bevy's `is_plugin_added::<P>()` lookup intact.
    pub const fn named(mut self, name: &'static str) -> Self {
        self.name = Some(name);
        self
    }
}

impl<P: Plugin + Default> Plugin for Loaded<P> {
    fn build(&self, app: &mut App) {
        match self.name {
            Some(name) => load_named::<P>(app, name, self.package, self.source),
            None => load::<P>(app, self.package, self.source),
        }
    }
}

/// Adds `P`, unless the app has it already (another plugin added it), as
/// [`Loaded`] adds each plugin the settings turn on: with an entity of its
/// own, named after it, from `package` at `source`. Loaded in another
/// plugin's `build`, its entity is [`ProvidedBy`] that plugin, which is how
/// a plugin adds one it needs so the running agent shows who added it.
pub fn load<P: Plugin + Default>(app: &mut App, package: &str, source: &str) {
    load_with::<P>(app, None, package, source);
}

/// Like [`load`], but records `name` as the plugin entity's `Name` while
/// leaving `Plugin::name` unchanged for Bevy's plugin registration checks.
pub fn load_named<P: Plugin + Default>(app: &mut App, name: &str, package: &str, source: &str) {
    load_with::<P>(app, Some(name), package, source);
}

fn load_with<P: Plugin + Default>(app: &mut App, name: Option<&str>, package: &str, source: &str) {
    if app.is_plugin_added::<P>() {
        return;
    }
    let plugin = P::default();
    let entity_name = name.unwrap_or_else(|| plugin.name()).to_owned();
    let source = PluginSource {
        package: package.to_owned(),
        source: source.to_owned(),
    };
    // A plugin loaded in another's `build` ends the other's attribution,
    // which resumes once this one is built.
    let outer = stop_attributing(app.world_mut());
    let mut entity = app.world_mut().spawn((Name::new(entity_name), source));
    if let Some(outer) = outer {
        entity.insert(ProvidedBy(outer));
    }
    let entity = entity.id();
    app.insert_resource(PluginEntity::<P> {
        entity,
        plugin: PhantomData,
    });
    // Bevy preserves registration order for all three callbacks, including
    // plugins added by the plugin itself.
    app.add_plugins(Attribute(Some(entity)));
    app.add_plugins(plugin);
    app.add_plugins(Attribute(outer));
}

/// What a plugin keeps with the session, on the entity [`load`] spawned for
/// it: the saved values it owns, by their saved key (the type path, such as
/// `my_plugin::Counter`, or a stable one such as `rig::model`), and its
/// folders of session files in
/// [`PluginData::session`](crate::prelude::PluginData::session), such as
/// `vim`. A plugin says so in `build`, `finish` or `cleanup`
/// ([`AppKeepsExt`]); nothing infers it. A saved value no plugin keeps is
/// the kernel's or the harness's, or one whose plugin did not say.
#[derive(Component, Reflect, Clone, Debug, Default, PartialEq, Eq)]
#[reflect(Component, Default, Clone, Debug)]
pub struct Keeps {
    /// The keys of the saved values it keeps.
    pub saved: Vec<String>,
    /// Its folders in the session's plugin files.
    pub files: Vec<String>,
}

impl Keeps {
    /// Whether the saved value of `key` is this plugin's.
    pub fn saved(&self, key: &str) -> bool {
        self.saved.iter().any(|saved| saved == key)
    }

    /// Whether the session file `name`, as `PluginData::session` names it
    /// (`vim/registers.json`), is in one of this plugin's folders.
    pub fn file(&self, name: &str) -> bool {
        self.files.iter().any(|folder| {
            name.strip_prefix(folder.as_str())
                .is_some_and(|rest| rest.starts_with('/'))
        })
    }
}

/// Saying what a plugin keeps with the session, in its `build`, `finish`
/// or `cleanup`, onto its [`Keeps`]. A plugin added without [`load`] has no
/// entity to say it on, and nothing is recorded.
pub trait AppKeepsExt {
    /// This plugin keeps the saved value `T` (`#[reflect(.., Saved)]`).
    fn keeps_saved<T: Component + TypePath>(&mut self) -> &mut Self;

    /// This plugin keeps the session files under `folder` in
    /// `PluginData::session`, such as `vim` for `vim/registers.json`.
    fn keeps_files(&mut self, folder: &str) -> &mut Self;

    /// This plugin's saved value `T` (an agent component or a resource) is
    /// logged and restored under `key`, such as `goals.goal`, rather than its
    /// type path, so a rename keeps it and a program without Bevy reads it
    /// by that key (rig-memory's `Session::value`). Keys are namespaced by
    /// the plugin; a key another type has, or a second key for `T`, is
    /// refused with an error in the log. [`SavedAs::listed`] also lists it.
    fn saved_as<T: TypePath>(&mut self, key: &'static str) -> SavedAs<'_>;
}

/// A saved value's key, as [`AppKeepsExt::saved_as`] recorded it.
#[must_use = "a saved key is recorded already; call `listed` to list its values too"]
pub struct SavedAs<'a> {
    app: &'a mut App,
    /// The key, or `None` when it was refused.
    key: Option<&'static str>,
}

impl<'a> SavedAs<'a> {
    /// The value is listed too: copied into the session's listing
    /// (rig-memory's `SessionMeta::listed`) whenever it changes, so a listing
    /// and a session picker show and filter by it without opening a log.
    /// Keep listed values small.
    pub fn listed(self) -> &'a mut App {
        if let Some(key) = self.key {
            self.app
                .world_mut()
                .get_resource_or_init::<SavedKeys>()
                .list(key);
        }
        self.app
    }
}

impl AppKeepsExt for App {
    fn keeps_saved<T: Component + TypePath>(&mut self) -> &mut Self {
        keep(self.world_mut(), |keeps| &mut keeps.saved, T::type_path());
        self
    }

    fn keeps_files(&mut self, folder: &str) -> &mut Self {
        let folder = folder.trim_end_matches('/');
        keep(self.world_mut(), |keeps| &mut keeps.files, folder);
        self
    }

    fn saved_as<T: TypePath>(&mut self, key: &'static str) -> SavedAs<'_> {
        let world = self.world_mut();
        let added = world
            .get_resource_or_init::<SavedKeys>()
            .add(T::type_path(), key);
        let key = match added {
            Ok(()) => {
                keep(world, |keeps| &mut keeps.saved, key);
                Some(key)
            }
            Err(failure) => {
                error!("not saving `{}` under `{key}`: {failure}", T::type_path());
                None
            }
        };
        SavedAs { app: self, key }
    }
}

/// Adds `what` to the list `of` of the [`Keeps`] of the plugin being
/// built, finished or cleaned up, once.
fn keep(world: &mut World, of: fn(&mut Keeps) -> &mut Vec<String>, what: &str) {
    let plugin = world.get_resource::<Attributing>().map(|it| it.plugin);
    let Some(mut plugin) = plugin.and_then(|plugin| world.get_entity_mut(plugin).ok()) else {
        return;
    };
    if !plugin.contains::<Keeps>() {
        plugin.insert(Keeps::default());
    }
    let Some(mut keeps) = plugin.get_mut::<Keeps>() else {
        return;
    };
    let list = of(&mut keeps);
    if !list.iter().any(|kept| kept == what) {
        list.push(what.to_owned());
    }
}

/// Marks each named entity and observer spawned from now on as
/// `plugin`'s, until [`stop_attributing`].
fn attribute(world: &mut World, plugin: Entity) -> Entity {
    world
        .add_observer(
            move |added: On<Add<(Name, Observer)>>, mut commands: Commands| {
                commands
                    .entity(added.entity)
                    .try_insert_if_new(ProvidedBy(plugin));
            },
        )
        .id()
}

/// Records the plugin's systems and flushes its queued spawns before
/// removing its observer. A nested load resumes the returned plugin.
fn stop_attributing(world: &mut World) -> Option<Entity> {
    let active = world.remove_resource::<Attributing>()?;
    PluginSystems::record(world, &active.before, active.plugin);
    world.flush();
    world.despawn(active.observer);
    Some(active.plugin)
}

/// Changes attribution at the same plugin boundary in all three phases.
struct Attribute(Option<Entity>);

/// The plugin being built, finished or cleaned up, the observer
/// attributing to it, and the systems before it.
#[derive(Resource)]
struct Attributing {
    plugin: Entity,
    observer: Entity,
    before: HashSet<(InternedScheduleLabel, SystemKey)>,
}

impl Plugin for Attribute {
    fn build(&self, app: &mut App) {
        let world = app.world_mut();
        stop_attributing(world);
        if let Some(plugin) = self.0 {
            let observer = attribute(world, plugin);
            let before = systems(world).map(|(key, _)| key).collect();
            world.insert_resource(Attributing {
                plugin,
                observer,
                before,
            });
        }
    }

    fn finish(&self, app: &mut App) {
        self.build(app);
    }

    fn cleanup(&self, app: &mut App) {
        self.build(app);
    }

    fn is_unique(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests;
