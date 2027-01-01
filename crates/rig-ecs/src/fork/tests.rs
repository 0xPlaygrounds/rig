use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use bevy_ecs::reflect::AppTypeRegistry;
use bevy_reflect::prelude::*;
use rig_core::completion::Message;
use rig_core::conversation::Author;
use rig_memory::{MemoryStore, Store};

use super::{AgentForked, ForkAgent, ForkError, ForkResult, ForkedFrom};
use crate::AgentPlugin;
use crate::agent::{
    Agent, AgentId, CacheKey, ContextStale, Conversation, LastUsage, SystemPrompt, ToolAccess,
};
use crate::session_log::{Never, ReflectSaved, Reset, SessionLogPlugin, SessionStore};
use crate::spawn::spawn_root;
use crate::test_support::{edit, find_agent, need, push_message};

/// The forks made, in order.
#[derive(Resource, Default)]
struct Forks(Vec<AgentForked>);

/// An app on `store`, keeping the forks made, after its first frame
/// restored the session. Every agent, every fork again and every
/// [`Meter`] require a [`Duty`].
fn app(store: &MemoryStore) -> App {
    let mut app = App::new();
    app.set_error_handler(bevy_ecs::error::warn)
        .add_plugins((AgentPlugin, SessionLogPlugin))
        .register_required_components::<Agent, Duty>()
        .register_required_components::<ForkedFrom, Duty>()
        .register_required_components::<Meter, Duty>()
        .insert_resource(SessionStore::new(store.clone()))
        .init_resource::<Forks>()
        .add_observer(|forked: On<AgentForked>, mut forks: ResMut<Forks>| {
            forks.0.push(forked.clone());
        });
    app.finish();
    app.update();
    app
}

fn say_pair(app: &mut App, agent: Entity, asked: &str, answer: &str) {
    push_message(app.world_mut(), agent, Message::user(asked));
    push_message(app.world_mut(), agent, Message::assistant(answer));
}

fn fork_now(app: &mut App, agent: Entity) -> Option<Entity> {
    app.world_mut().spawn(ForkAgent::new(agent, None));
    app.update();
    app.world().resource::<Forks>().0.last().map(|f| f.fork)
}

/// A fork is a new agent with the source's conversation, saved components
/// and prompt cache, and comes back as it is after a restart.
#[test]
fn a_fork_keeps_the_conversation_the_saved_components_and_the_cache_and_is_restored() {
    let store = MemoryStore::default();
    let mut app = app(&store);
    let source = spawn_root(app.world_mut(), ()).id();
    say_pair(&mut app, source, "one?", "one.");
    app.world_mut().entity_mut(source).insert((
        SystemPrompt("be brief".to_owned()),
        ToolAccess::only(["read"]),
    ));
    app.update();
    app.world_mut().spawn(ForkAgent::new(source, None));
    app.update();
    let forks = &app.world().resource::<Forks>().0;
    let fork = forks.first().map(|forked| (forked.from, forked.fork));
    assert_eq!(fork.map(|(from, _)| from), Some(source));
    let (_, fork) = need!(fork);
    let world = app.world();
    let source_id = need!(world.get::<AgentId>(source).cloned());
    let fork_id = need!(world.get::<AgentId>(fork).cloned());
    assert_ne!(source_id, fork_id);
    let read = |entity: Entity| {
        let world = app.world();
        (
            world
                .get::<Conversation>(entity)
                .map(|c| c.messages().to_vec()),
            world.get::<SystemPrompt>(entity).map(|p| p.0.clone()),
            world.get::<ToolAccess>(entity).map(|t| t.allows("shell")),
            world.get::<CacheKey>(entity).cloned(),
        )
    };
    let (messages, prompt, tools, key) = read(fork);
    assert_eq!(messages, read(source).0);
    assert_eq!(prompt.as_deref(), Some("be brief"));
    assert_eq!(tools, Some(false));
    assert_eq!(key, Some(CacheKey(source_id.0.clone())));
    drop(app);

    let mut again = self::app(&store);
    let fork = need!(find_agent(again.world_mut(), &fork_id), "fork is restored");
    let source = need!(
        find_agent(again.world_mut(), &source_id),
        "source is restored"
    );
    let world = again.world();
    let messages = |entity| {
        world
            .get::<Conversation>(entity)
            .map(|c| c.messages().to_vec())
    };
    assert_eq!(messages(fork), messages(source));
    assert_eq!(
        world.get::<CacheKey>(fork).cloned(),
        Some(CacheKey(source_id.0))
    );
    let prompt = world.get::<SystemPrompt>(fork).map(|p| p.0.clone());
    assert_eq!(prompt.as_deref(), Some("be brief"));
}

/// A fork of a fork says which agent made each message it copied, after
/// a restart too, and none for its own.
#[test]
fn a_fork_of_a_fork_says_which_agent_made_each_message_it_copied() {
    let store = MemoryStore::default();
    let mut app = app(&store);
    let source = spawn_root(app.world_mut(), ()).id();
    say_pair(&mut app, source, "one?", "one.");
    app.update();
    let middle = need!(fork_now(&mut app, source), "the first fork is made");
    say_pair(&mut app, middle, "two?", "two.");
    app.update();
    let last = need!(fork_now(&mut app, middle), "the second fork is made");
    say_pair(&mut app, last, "three?", "three.");
    app.update();
    let world = app.world();
    let source_id = need!(world.get::<AgentId>(source).cloned());
    let middle_id = need!(world.get::<AgentId>(middle).cloned());
    let last_id = need!(world.get::<AgentId>(last).cloned());
    let made = |app: &mut App| {
        let last = find_agent(app.world_mut(), &last_id)?;
        let world = app.world();
        let (conversation, from) = (
            world.get::<Conversation>(last)?,
            world.get::<ForkedFrom>(last)?,
        );
        Some(
            conversation
                .entries()
                .map(|entry| from.made_by(entry.id).map(str::to_owned))
                .collect::<Vec<_>>(),
        )
    };
    let (source_id, middle_id) = (Some(source_id.0), Some(middle_id.0));
    let expected = [
        source_id.clone(),
        source_id,
        middle_id.clone(),
        middle_id,
        None,
        None,
    ];
    assert_eq!(made(&mut app).as_deref(), Some(expected.as_slice()));
    drop(app);

    let mut again = self::app(&store);
    assert_eq!(made(&mut again).as_deref(), Some(expected.as_slice()));
}

/// Without a type registry to copy the saved components with, a fork is
/// refused on its request, which goes, and no log is copied for it.
#[test]
fn a_fork_without_a_type_registry_is_refused_on_its_request_and_copies_no_log() {
    let store = MemoryStore::default();
    let mut app = app(&store);
    let source = spawn_root(app.world_mut(), ()).id();
    say_pair(&mut app, source, "one?", "one.");
    app.update();
    let logs = Store::logs(&store).map(|logs| logs.len()).ok();
    app.world_mut().remove_resource::<AppTypeRegistry>();
    app.init_resource::<Refused>();
    let refused =
        |made: On<Add<ForkResult>>, results: Query<&ForkResult>, mut refused: ResMut<Refused>| {
            let result = results.get(made.entity).map(|result| &result.0);
            refused.0 = matches!(result, Ok(Err(ForkError::NoRegistry)));
        };
    let request = app
        .world_mut()
        .spawn(ForkAgent::new(source, None))
        .observe(refused)
        .id();
    app.update();
    assert!(app.world().resource::<Forks>().0.is_empty());
    assert!(app.world().resource::<Refused>().0);
    assert!(app.world().get_entity(request).is_err());
    assert_eq!(Store::logs(&store).map(|logs| logs.len()).ok(), logs);
}

/// Whether a fork was refused for want of a type registry.
#[derive(Resource, Default)]
struct Refused(bool);

/// A plugin's setting, which a fork copies.
#[derive(Component, Reflect, Clone, Debug, Default, PartialEq)]
#[reflect(Component, Saved, Default)]
struct Setting(u32);

/// A plugin's meter, which a fork starts at zero.
#[derive(Component, Reflect, Clone, Debug, Default, PartialEq)]
#[reflect(Component, Saved(Reset), Default)]
struct Meter(u32);

/// A plugin's duty, which a fork never has.
#[derive(Component, Reflect, Clone, Debug, Default, PartialEq)]
#[reflect(Component, Saved(Never), Default)]
struct Duty(u32);

/// A fork copies a saved component, starts a `Reset` one at its default
/// and does not get a `Never` one, even one every agent requires, and so
/// it is restored, where the required `Never` one is back at its default.
#[test]
fn a_fork_copies_resets_or_leaves_out_each_saved_component_as_its_type_says() {
    let store = MemoryStore::default();
    let mut app = app(&store);
    let source = spawn_root(app.world_mut(), ()).id();
    say_pair(&mut app, source, "one?", "one.");
    app.world_mut()
        .entity_mut(source)
        .insert((Setting(1), Meter(2), Duty(3)));
    app.update();
    let fork = need!(fork_now(&mut app, source), "a fork is made");
    let read = |world: &World, entity: Entity| {
        (
            world.get::<Setting>(entity).cloned(),
            world.get::<Meter>(entity).cloned(),
            world.get::<Duty>(entity).cloned(),
            world
                .get::<ForkedFrom>(entity)
                .map(|from| from.agents().map(str::to_owned).collect::<Vec<_>>()),
        )
    };
    let source_id = need!(app.world().get::<AgentId>(source).cloned());
    let fork_id = need!(app.world().get::<AgentId>(fork).cloned());
    let from = Some(vec![source_id.0.clone()]);
    let forked = (Some(Setting(1)), Some(Meter(0)), None, from);
    assert_eq!(read(app.world(), fork), forked);
    assert_eq!(
        read(app.world(), source),
        (Some(Setting(1)), Some(Meter(2)), Some(Duty(3)), None)
    );
    drop(app);

    let mut again = self::app(&store);
    let fork = need!(
        find_agent(again.world_mut(), &fork_id),
        "the fork is restored"
    );
    // Restored, it has the duty every agent requires, not the source's.
    let restored = (forked.0, forked.1, Some(Duty(0)), forked.3);
    assert_eq!(read(again.world(), fork), restored);
}

/// A fork has its source's context figure only when it holds the source's
/// conversation as it is: one cut before a compaction, with as many
/// messages as the source has now, is stale.
#[test]
fn a_fork_keeps_the_context_figure_only_of_the_conversation_it_measured() {
    let store = MemoryStore::default();
    let mut app = app(&store);
    let source = spawn_root(app.world_mut(), ()).id();
    for (asked, answer) in [("one?", "one."), ("two?", "two."), ("three?", "three.")] {
        say_pair(&mut app, source, asked, answer);
    }
    app.update();
    let before = app
        .world()
        .get::<Conversation>(source)
        .and_then(|conversation| conversation.id(3));
    // A compaction, then a turn: four messages again, others.
    edit(app.world_mut(), source, |conversation| {
        conversation.splice(
            ..5,
            [Message::user("A summary.").into()],
            Author::plugin("c"),
        );
    });
    say_pair(&mut app, source, "four?", "four.");
    let measured = LastUsage(Some(rig_memory::Anchor {
        usage: rig_core::completion::Usage::new().input_tokens(40),
        through: rig_core::conversation::MessageId::default(),
    }));
    app.world_mut().entity_mut(source).insert(measured);
    app.update();
    for through in [before, None] {
        app.world_mut().spawn(ForkAgent::new(source, through));
        app.update();
    }
    let forks: Vec<Entity> = app
        .world()
        .resource::<Forks>()
        .0
        .iter()
        .map(|f| f.fork)
        .collect();
    assert_eq!(forks.len(), 2);
    let world = app.world();
    let figure = |fork: &Entity| {
        let count = world.get::<Conversation>(*fork).map(|c| c.messages().len());
        let context = world.get::<LastUsage>(*fork).and_then(LastUsage::context);
        (count, context, world.get::<ContextStale>(*fork).is_some())
    };
    let seen: Vec<_> = forks.iter().map(figure).collect();
    assert_eq!(seen, [(Some(4), None, true), (Some(4), Some(40), false)]);
}

#[test]
fn a_fork_keeps_nested_archives_when_the_source_resets_and_after_restore() {
    use crate::archive::Replaced;
    let store = MemoryStore::default();
    let mut first = app(&store);
    let source = spawn_root(first.world_mut(), ()).id();
    for text in ["first", "second"] {
        say_pair(&mut first, source, text, "reply");
        edit(first.world_mut(), source, move |conversation| {
            let all = conversation.messages().to_vec();
            assert!(rig_memory::apply_summary(conversation, &all, text).is_some());
        });
        first.update();
    }
    // A fork ends at a resting boundary, not the summary awaiting a reply.
    say_pair(&mut first, source, "after", "done");
    let fork = need!(fork_now(&mut first, source));
    let id = need!(first.world().get::<AgentId>(fork)).clone();
    let count = |app: &App, agent| app.world().get::<Replaced>(agent).map_or(0, |r| r.0.len());
    assert_eq!(count(&first, source), 2);
    assert_eq!(count(&first, fork), 2);
    first
        .world_mut()
        .entity_mut(source)
        .insert(Conversation::default());
    first.update();
    assert_eq!(count(&first, source), 0);
    assert_eq!(count(&first, fork), 2);
    drop(first);
    let mut restored = app(&store);
    let fork = need!(find_agent(restored.world_mut(), &id));
    assert_eq!(count(&restored, fork), 2);
}
