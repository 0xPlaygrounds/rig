use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use bevy_reflect::TypePath;
use rig_core::message::Message;
use rig_ecs::prelude::{
    AgentId, AgentPlugin, App, Component, Conversation, Entity, In, Query, Reflect,
    ReflectComponent, ReflectResource, ReflectSaved, Resource, SessionLogPlugin, SessionRestored,
    SpawnedBy, Turn, World,
};
use rig_ecs::restore::project_session;
use rig_ecs::session_log::{Retire, SessionLog, SessionStore, open_session};
use rig_ecs::spawn::{AgentSpec, Origin, spawn, spawn_root};
use rig_memory::{AsyncStore, Files, LogRecord, Replica, SESSION, Session, history};
use rig_sqlite::SqliteSessionStore;
use tokio_rusqlite::Connection;

#[derive(Component, Reflect, Debug, PartialEq)]
#[reflect(Component, Saved)]
struct Timer(u64);

#[derive(Resource, Reflect, Debug, PartialEq)]
#[reflect(Resource, Saved)]
struct Round(u64);

fn app(replica: &Arc<Replica>) -> Result<App> {
    let mut app = App::new();
    app.add_plugins((AgentPlugin, SessionLogPlugin))
        .register_type::<Timer>()
        .register_type::<Round>();
    open_session(app.world_mut(), replica.clone())?;
    app.finish();
    Ok(app)
}

fn push(world: &mut World, agent: Entity, message: Message) -> Result<()> {
    world.run_system_cached_with(
        |In((agent, message)): In<(Entity, Message)>, mut agents: Query<&mut Conversation>| {
            agents.get_mut(agent)?.push(message);
            Ok::<(), bevy_ecs::query::QueryEntityError>(())
        },
        (agent, message),
    )??;
    Ok(())
}

fn agent(world: &mut World, id: &str) -> Result<Entity> {
    world
        .query::<(Entity, &AgentId)>()
        .iter(world)
        .find_map(|(entity, agent)| (agent.0 == id).then_some(entity))
        .with_context(|| format!("missing agent {id}"))
}

#[tokio::test]
async fn world_round_trips_and_projects_an_exclusive_cut_in_one_sqlite_database() -> Result<()> {
    let db = SqliteSessionStore::open(Connection::open_in_memory().await?).await?;
    let s1 = db.session("s1")?;
    let s2 = s1.session("s2")?;
    ensure!(db.session("bad/scope").is_err());
    db.write_file_async("s1/plugins/notes", b"legacy unscoped file")
        .await?;

    let replica = Arc::new(Replica::hydrate(&s1).await?);
    let mut first = app(&replica)?;
    let world = first.world_mut();
    let root = spawn_root(world, AgentId("main".into())).id();
    first.update();
    let world = first.world_mut();
    let child = spawn(world, Origin::ChildOf(root), AgentSpec::default())?;
    let grandchild = spawn(world, Origin::ChildOf(child), AgentSpec::default())?;
    let child_id = world.get::<AgentId>(child).context("child ID")?.0.clone();
    let grandchild_id = world
        .get::<AgentId>(grandchild)
        .context("grandchild ID")?
        .0
        .clone();
    for entity in [root, child, grandchild] {
        push(world, entity, Message::user("start"))?;
        push(world, entity, Message::assistant("ready"))?;
    }
    world.entity_mut(child).insert(Timer(42));
    world.insert_resource(Round(1));
    first.update();
    replica.append_file("plugins/notes", b"s1\0")?;
    ensure!(replica.drain(&s1).await? > 0);
    let initial = Session::read(&*replica)?;
    drop(first);
    drop(replica);

    let mut other = initial.clone();
    other.saved.clear();
    other.saved.insert("scope".to_owned(), serde_json::json!(2));
    other.save_async(&s2).await?;
    s2.append_file_async("plugins/notes", b"s2").await?;
    ensure!(s1.read_file_async("plugins/notes").await? == b"s1\0");
    ensure!(s2.read_file_async("plugins/notes").await? == b"s2");
    ensure!(db.files_async().await? == ["s1/plugins/notes"]);
    ensure!(db.logs_async().await?.is_empty());
    ensure!(Session::read_async(&s2).await?.saved == other.saved);

    let replica = Arc::new(Replica::hydrate(&db.session("s1")?).await?);
    ensure!(replica.pending() == 0);
    ensure!(Session::read(&*replica)? == initial);
    let mut restored = app(&replica)?;
    restored.update();
    let world = restored.world_mut();
    let root = agent(world, "main")?;
    let child = agent(world, &child_id)?;
    let grandchild = agent(world, &grandchild_id)?;
    ensure!(world.get::<SpawnedBy>(child).map(SpawnedBy::parent) == Some(root));
    ensure!(world.get::<SpawnedBy>(grandchild).map(SpawnedBy::parent) == Some(child));
    for entity in [root, child, grandchild] {
        let id = world.get::<AgentId>(entity).context("restored ID")?;
        let saved = initial.agent(&id.0).context("saved agent")?;
        ensure!(world.get::<Conversation>(entity).map(|c| &c.0) == Some(&saved.conversation));
    }
    ensure!(world.get::<Timer>(child) == Some(&Timer(42)));
    ensure!(world.get_resource::<Round>() == Some(&Round(1)));

    push(world, root, Message::user("later"))?;
    push(world, root, Message::assistant("later reply"))?;
    world.entity_mut(child).remove::<Timer>();
    world.remove_resource::<Round>();
    restored.update();
    let changed = history(&*replica, "main")?;
    let mid = changed
        .iter()
        .filter(|(_, record)| matches!(record, LogRecord::Change(_)))
        .nth(2)
        .context("later conversation change")?
        .0
        .n;
    let after_removal = [history(&*replica, SESSION)?, history(&*replica, &child_id)?]
        .into_iter()
        .flatten()
        .map(|(stamp, _)| stamp.n)
        .max()
        .context("saved removals")?
        + 1;
    let world = restored.world_mut();
    world.trigger(Retire { entity: child });
    let later = spawn_root(world, AgentId("later".into())).id();
    push(world, later, Message::user("new agent"))?;
    restored.update();
    replica.drain(&s1).await?;
    drop(restored);

    let replica = Replica::hydrate(&s1).await?;
    let cutoff = Session::as_of(&replica, mid)?;
    ensure!(Session::as_of(&replica, 0)?.agents.is_empty());
    ensure!(cutoff.agent("later").is_none());
    let removed = Session::as_of(&replica, after_removal)?;
    ensure!(removed.saved.is_empty());
    ensure!(
        removed
            .agent(&child_id)
            .is_some_and(|a| !a.saved.contains_key(Timer::type_path()) && !a.retired)
    );
    let latest = Session::read(&replica)?;
    ensure!(latest.agent("later").is_some());
    ensure!(latest.agent(&child_id).is_some_and(|a| a.retired));
    ensure!(latest.active_agents().count() == 2);

    let mut inspection = App::new();
    inspection.register_type::<Timer>().register_type::<Round>();
    let world = inspection.world_mut();
    let projected = project_session(world, &cutoff);
    ensure!(projected.len() == 3);
    let root = agent(world, "main")?;
    let child = agent(world, &child_id)?;
    ensure!(world.get::<SpawnedBy>(child).map(SpawnedBy::parent) == Some(root));
    ensure!(
        world
            .get::<Conversation>(root)
            .is_some_and(|c| c.messages().len() == 2)
    );
    ensure!(world.get::<Timer>(child) == Some(&Timer(42)));
    ensure!(world.get_resource::<Round>() == Some(&Round(1)));
    ensure!(!world.contains_resource::<SessionStore>());
    ensure!(!world.contains_resource::<SessionLog>());
    ensure!(!world.contains_resource::<SessionRestored>());
    ensure!(world.query::<&Turn>().iter(world).next().is_none());
    ensure!(project_session(&mut World::new(), &latest).len() == 2);
    ensure!(replica.pending() == 0);
    Ok(())
}
