use bevy_app::PluginGroupBuilder;
use bevy_app::prelude::*;
use bevy_ecs::prelude::*;

use bevy_reflect::prelude::*;
use rig_ecs::session_log::ReflectSaved;

use super::{AppKeepsExt, Keeps, Loaded, PluginEntity, PluginSource, ProvidedBy, load, load_named};

/// Spawns a named entity in `build`, one in `finish`, and one at startup
/// that it attributes itself.
#[derive(Default)]
struct Spawner;

impl Plugin for Spawner {
    fn build(&self, app: &mut App) {
        app.world_mut().spawn(Name::new("built"));
        app.add_systems(
            Startup,
            |me: Res<PluginEntity<Spawner>>, mut commands: Commands| {
                commands.spawn((Name::new("later"), ProvidedBy(me.entity())));
                commands.spawn(Name::new("unattributed"));
            },
        );
    }

    fn finish(&self, app: &mut App) {
        app.world_mut().spawn(Name::new("finished"));
    }
}

/// Spawns a named entity in `finish`, after `Spawner`.
#[derive(Default)]
struct Other;

impl Plugin for Other {
    fn build(&self, _app: &mut App) {}

    fn finish(&self, app: &mut App) {
        app.world_mut().spawn(Name::new("other's"));
    }
}

#[test]
fn what_a_plugin_spawns_in_build_and_finish_is_its_own() {
    let mut app = App::new();
    load::<Spawner>(&mut app, "spawner", "path plugins/spawner");
    load::<Spawner>(&mut app, "spawner", "path plugins/spawner");
    load::<Other>(&mut app, "other", "version 1");
    app.finish();
    app.cleanup();
    app.update();
    let world = app.world_mut();
    let spawner = world.resource::<PluginEntity<Spawner>>().entity();
    let other = world.resource::<PluginEntity<Other>>().entity();
    assert_eq!(
        world
            .get::<PluginSource>(spawner)
            .map(|source| source.package.as_str()),
        Some("spawner")
    );
    let mut named = world.query::<(&Name, Option<&ProvidedBy>)>();
    let mut by = |name: &str| {
        named
            .iter(world)
            .find(|(named, _)| named.as_str() == name)
            .and_then(|(_, by)| by.map(|by| by.0))
    };
    assert_eq!(by("built"), Some(spawner));
    assert_eq!(by("finished"), Some(spawner));
    assert_eq!(by("later"), Some(spawner));
    assert_eq!(by("other's"), Some(other));
    assert_eq!(by("unattributed"), None);
}

/// Spawns and adds a system before and after loading `Nested` in the
/// middle of its build, then adds `Helper`, and spawns in its `finish` and
/// `cleanup`.
#[derive(Default)]
struct Host;

fn host_before() {}
fn host_after() {}
fn nested_system() {}

impl Plugin for Host {
    fn build(&self, app: &mut App) {
        app.world_mut().spawn(Name::new("host before"));
        app.add_systems(Update, host_before);
        load::<Nested>(app, "nested", "version 1");
        app.world_mut().spawn(Name::new("host after"));
        app.add_systems(Update, host_after);
        app.add_plugins(Helper);
    }

    fn finish(&self, app: &mut App) {
        app.world_mut().spawn(Name::new("host finished"));
    }

    fn cleanup(&self, app: &mut App) {
        app.world_mut().spawn(Name::new("host cleaned up"));
    }
}

/// Spawns in its `finish` and `cleanup`, added by `Host` after its nested
/// load.
struct Helper;

impl Plugin for Helper {
    fn build(&self, _app: &mut App) {}

    fn finish(&self, app: &mut App) {
        app.world_mut().spawn(Name::new("helper finished"));
    }

    fn cleanup(&self, app: &mut App) {
        app.world_mut().spawn(Name::new("helper cleaned up"));
    }
}

/// Spawns and adds a system in its build, and spawns in its `finish` and
/// `cleanup`, loaded by `Host`.
#[derive(Default)]
struct Nested;

impl Plugin for Nested {
    fn build(&self, app: &mut App) {
        app.world_mut().spawn(Name::new("nested"));
        app.add_systems(Update, nested_system);
    }

    fn finish(&self, app: &mut App) {
        app.world_mut().spawn(Name::new("nested finished"));
    }

    fn cleanup(&self, app: &mut App) {
        app.world_mut().spawn(Name::new("nested cleaned up"));
    }
}

/// Each of two nested plugins owns what it spawned and added, before,
/// inside and after the nested load, in build, `finish` and `cleanup`
/// (including through a plugin the outer adds after it), and nothing
/// spawned once the app runs is either's. The outer provides the nested
/// plugin's entity.
#[test]
fn a_plugin_loaded_in_another_build_is_attributed_and_the_outer_carries_on() {
    let mut app = App::new();
    load::<Host>(&mut app, "host", "version 1");
    app.finish();
    app.cleanup();
    app.update();
    let world = app.world_mut();
    world.spawn(Name::new("running"));
    world.flush();
    let host = world.resource::<PluginEntity<Host>>().entity();
    let nested = world.resource::<PluginEntity<Nested>>().entity();
    let mut named = world.query::<(&Name, Option<&ProvidedBy>)>();
    let mut by = |name: &str| {
        named
            .iter(world)
            .find(|(named, _)| named.as_str() == name)
            .and_then(|(_, by)| by.map(|by| by.0))
    };
    assert_eq!(by("host before"), Some(host));
    assert_eq!(by("nested"), Some(nested));
    assert_eq!(by("host after"), Some(host));
    assert_eq!(by("host finished"), Some(host));
    assert_eq!(by("nested finished"), Some(nested));
    assert_eq!(by("host cleaned up"), Some(host));
    assert_eq!(by("nested cleaned up"), Some(nested));
    assert_eq!(by("helper finished"), Some(host));
    assert_eq!(by("helper cleaned up"), Some(host));
    assert_eq!(by("running"), None);
    // The plugin that loaded another provides its entity.
    assert_eq!(world.get::<ProvidedBy>(nested).map(|by| by.0), Some(host));
    assert_eq!(world.get::<ProvidedBy>(host).map(|by| by.0), None);
    let systems = world.resource::<super::PluginSystems>();
    let of = |name: &str| {
        systems
            .0
            .values()
            .flatten()
            .find(|(system, _)| system.contains(name))
            .and_then(|(_, plugin)| *plugin)
    };
    assert_eq!(of("host_before"), Some(host));
    assert_eq!(of("nested_system"), Some(nested));
    assert_eq!(of("host_after"), Some(host));
}

/// A saved agent component under a stable key.
#[derive(Component, Reflect, Default)]
#[reflect(Component, Saved)]
#[type_path = "counter"]
#[type_name = "count"]
struct Count(u32);

/// A saved resource.
#[derive(Resource, Reflect, Default)]
#[reflect(Resource, Saved)]
struct Totals(u32);

/// Keeps a count and session files in `build`, says the folder twice, and
/// loads `Inner` in the middle of its build.
#[derive(Default)]
struct Outer;

impl Plugin for Outer {
    fn build(&self, app: &mut App) {
        app.keeps_saved::<Count>();
        load::<Inner>(app, "inner", "version 1");
        app.keeps_files("counter/").keeps_files("counter");
    }
}

/// Keeps a resource, said in `finish`.
#[derive(Default)]
struct Inner;

impl Plugin for Inner {
    fn build(&self, _app: &mut App) {}

    fn finish(&self, app: &mut App) {
        app.keeps_saved::<Totals>();
    }
}

#[test]
fn what_a_plugin_keeps_is_on_its_entity_under_the_saved_key() {
    let mut app = App::new();
    load::<Outer>(&mut app, "outer", "version 1");
    // Added without `load`: no entity to say it on.
    app.add_plugins(|app: &mut App| {
        app.keeps_saved::<Count>();
    });
    app.finish();
    app.cleanup();
    let world = app.world_mut();
    let outer = world.resource::<PluginEntity<Outer>>().entity();
    let inner = world.resource::<PluginEntity<Inner>>().entity();
    let keeps = |plugin| world.get::<Keeps>(plugin).cloned().unwrap_or_default();
    let (outer, inner) = (keeps(outer), keeps(inner));
    assert_eq!(outer.saved, ["counter::count"]);
    assert_eq!(outer.files, ["counter"]);
    assert_eq!(inner.saved, [Totals::type_path()]);
    assert!(inner.files.is_empty());
    assert!(outer.saved("counter::count") && !inner.saved("counter::count"));
    assert!(outer.file("counter/3.json") && outer.file("counter/a/b"));
    assert!(!outer.file("counters/3.json") && !outer.file("counter"));
    let mut kept = world.query::<&Keeps>();
    assert_eq!(kept.iter(world).count(), 2);
}

/// A saved value's stable key is recorded and listed; a key another type
/// has is refused, so the first type keeps it and nothing is listed.
#[test]
fn a_saved_key_is_recorded_once_and_a_taken_one_refused() {
    let mut app = App::new();
    app.saved_as::<Totals>("counter.totals").listed();
    let _ = app.saved_as::<Count>("counter.totals");
    let keys = app.world().resource::<rig_ecs::restore::SavedKeys>();
    assert_eq!(keys.key(Totals::type_path()), Some("counter.totals"));
    assert_eq!(keys.path("counter.totals"), Some(Totals::type_path()));
    assert_eq!(keys.key(Count::type_path()), None);
    assert!(keys.is_listed("counter.totals"));
}

/// What two plugins' agent-loop systems write.
#[derive(Component)]
struct Tally;

/// Counts in the agent loop.
#[derive(Default)]
struct Counter;

impl Plugin for Counter {
    fn build(&self, app: &mut App) {
        app.add_systems(rig_ecs::stage::AgentPass, |_: Query<&mut Tally>| {});
    }
}

/// Resets in the agent loop, with no order against `Counter`.
#[derive(Default)]
struct Resetter;

impl Plugin for Resetter {
    fn build(&self, app: &mut App) {
        app.add_systems(rig_ecs::stage::AgentPass, |_: Query<&mut Tally>| {});
    }
}

#[test]
fn unordered_agent_loop_systems_name_both_plugins() {
    let mut app = App::new();
    app.init_schedule(rig_ecs::stage::AgentPass);
    load::<Counter>(&mut app, "counter", "path plugins/counter");
    load::<Resetter>(&mut app, "resetter", "version 1");
    let conflicts = super::stage_conflicts(app.world_mut());
    assert!(
        matches!(conflicts.as_slice(), [conflict]
            if conflict.contains("Counter`")
                && conflict.contains("Resetter`")
                && conflict.contains("Tally")),
        "{conflicts:?}"
    );
}

/// Each system a plugin added is listed with that plugin.
#[test]
fn plugin_systems_list_each_system_with_its_plugin() {
    let mut app = App::new();
    app.init_schedule(rig_ecs::stage::AgentPass);
    load::<Counter>(&mut app, "counter", "path plugins/counter");
    let counter = app.world().resource::<PluginEntity<Counter>>().entity();
    let systems = app.world().resource::<super::PluginSystems>();
    let listed: Vec<_> = systems
        .0
        .iter()
        .flat_map(|(schedule, names)| {
            names
                .iter()
                .map(move |(system, plugin)| ((system, schedule), plugin))
        })
        .filter(|(_, plugin)| **plugin == Some(counter))
        .collect();
    assert!(!listed.is_empty());
    assert!(
        (listed.iter())
            .all(|((system, schedule), plugin)| systems.plugin(system, schedule) == **plugin)
    );
}

/// The plugins a generated program turns on, as its group adds them.
struct Chosen;

impl PluginGroup for Chosen {
    fn build(self) -> PluginGroupBuilder {
        PluginGroupBuilder::start::<Self>()
            .add(Loaded::<Spawner>::new("spawner", "path plugins/spawner"))
            .add(Loaded::<Other>::new("other", "version 1"))
    }
}

#[test]
fn a_plugin_group_adds_each_plugin_with_its_entity_and_source() {
    let mut app = App::new();
    app.add_plugins(Chosen);
    app.finish();
    app.cleanup();
    app.update();
    let world = app.world_mut();
    let spawner = world.resource::<PluginEntity<Spawner>>().entity();
    let other = world.resource::<PluginEntity<Other>>().entity();
    let source = |entity: Entity| {
        let source = world.get::<PluginSource>(entity);
        source.map(|source| (source.package.clone(), source.source.clone()))
    };
    assert_eq!(
        source(spawner),
        Some(("spawner".to_owned(), "path plugins/spawner".to_owned()))
    );
    assert_eq!(
        source(other),
        Some(("other".to_owned(), "version 1".to_owned()))
    );
    let mut named = world.query::<(&Name, &ProvidedBy)>();
    let mut by = |name: &str| {
        (named.iter(world))
            .find(|(named, _)| named.as_str() == name)
            .map(|(_, by)| by.0)
    };
    assert_eq!(by("finished"), Some(spawner));
    assert_eq!(by("other's"), Some(other));
}

#[test]
fn a_named_plugin_keeps_its_settings_name_and_deduplicates_by_type() {
    let mut app = App::new();
    app.add_plugins(Loaded::<Other>::new("rig-other", "version 1").named("rig_other::OtherPlugin"));
    // Second load with the same Rust type is a no-op, not a duplicate panic.
    load_named::<Other>(&mut app, "rig_other::OtherPlugin", "rig-other", "version 1");
    assert!(app.is_plugin_added::<Other>());
    let entity = app.world().resource::<PluginEntity<Other>>().entity();
    assert_eq!(
        app.world().get::<Name>(entity).map(Name::as_str),
        Some("rig_other::OtherPlugin")
    );
    assert_eq!(
        app.world()
            .get::<PluginSource>(entity)
            .map(|s| (s.package.as_str(), s.source.as_str())),
        Some(("rig-other", "version 1"))
    );
}
