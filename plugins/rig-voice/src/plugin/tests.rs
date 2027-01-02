mod config;
mod line;
mod ordering;
mod pipeline;
mod settings;

use super::*;
use rig_basics::coding_tools::AttachPlugin;
use rig_basics::multiplexer::MultiplexerPlugin;
use rig_basics::orchestrator::OrchestratorPlugin;
use rig_harness::ask::AskPlugin;
use rig_harness::rig_core::Model;
use rig_harness_test_support::{MemoryStore, app_on, reply, run_until, scripted_models};
use serde_json::json;
use std::sync::mpsc::{Receiver, Sender};

/// The live model's end of the session.
#[derive(Resource)]
struct Line(Sender<Up>, Mutex<Receiver<Down>>);

/// The notes the live model was sent since last asked.
fn notes(world: &World) -> Vec<String> {
    let Ok(downs) = world.resource::<Line>().1.lock() else {
        return Vec::new();
    };
    let notes = downs.try_iter().filter_map(|down| match down {
        Down::Note(text) => Some(text),
        _ => None,
    });
    notes.collect()
}

/// A call of 33, which not every session here has.
fn call(world: &mut World, name: &str, arguments: &Value) -> String {
    let seated = orchestrator::find(world);
    let me = seated.unwrap_or_else(|| world.spawn(AgentId("orchestrator".into())).id());
    let output = tools::call(world, me, name, arguments);
    if seated.is_none() {
        world.despawn(me);
    }
    output
}

fn session(store: &MemoryStore, fresh: bool) -> (App, Receiver<()>) {
    open(store, fresh, false)
}

/// Gives `agent` every set of tools, as its person does.
fn give_controls(app: &mut App, agent: Entity) {
    app.insert_resource(orchestrator::Screen);
    for set in ["agents", "rig", "screen"] {
        let line = format!("controls {set} on");
        app.world_mut().trigger(RunCommand::new(agent, line));
        app.update();
    }
}

/// A session on a call, with agent 33 when `seated`.
fn open(store: &MemoryStore, fresh: bool, seated: bool) -> (App, Receiver<()>) {
    let (mut app, wakes) = app_on(store);
    let model = Model::from_stream_turns([reply("compiled cleanly")]);
    let boss = Model::from_stream_turns(
        ["typed answer", "typed again", "typed third", "typed last"].map(reply),
    );
    app.insert_resource(scripted_models([
        ("test/boss", &boss),
        ("test/model", &model),
        ("test/other", &model),
    ]))
    .add_plugins((
        AgentPlugin,
        SessionLogPlugin,
        CurrentAgentPlugin,
        CommandPlugin,
        AskPlugin,
        AttachPlugin,
    ))
    .register_type::<VoiceWanted>()
    .register_type::<Unwritten>();
    connect(&mut app);
    if seated {
        app.add_plugins(OrchestratorPlugin);
    } else {
        app.add_plugins(MultiplexerPlugin);
    }
    if fresh {
        spawn_root(
            app.world_mut(),
            (
                Name::new("main"),
                ModelChoice("test/model".into()),
                SystemPrompt("build it".into()),
                ToolAccess::only(["read"]),
            ),
        );
        if seated {
            let boss = ModelChoice("test/boss".into());
            spawn_root(app.world_mut(), (AgentId("orchestrator".into()), boss));
        }
    }
    app.finish();
    app.update();
    if seated && let Some(me) = orchestrator::find(app.world_mut()) {
        give_controls(&mut app, me);
    }
    let current = roster::selected(app.world());
    let (handle, ups, downs, _) = Handle::channels();
    app.insert_resource(Line(ups, Mutex::new(downs)));
    let mut live = app.world_mut().resource_mut::<Live>();
    live.session = Some((Provider::OpenAi, Mutex::new(handle)));
    live.phase = Phase::Listening;
    live.announced = current;
    (app, wakes)
}

fn create(world: &mut World, name: &str, number: usize) -> Result<Entity, String> {
    let result = call(world, "new_agent", &json!({"name":name}));
    assert!(
        result.contains(&format!("Created agent {number} ({name})")),
        "{result}"
    );
    roster::resolve(world, Some(number))
}

#[test]
fn keyboard_switch_emits_one_selection_note() -> Result<(), String> {
    let (mut app, _) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    let main = roster::resolve(world, None)?;
    create(world, "api", 2)?;
    rig_harness::rig_ecs::commands::run_chosen(main, "agent 2").apply(world);
    app.update();
    app.update();
    let told = notes(app.world());
    assert_eq!(told.len(), 1, "{told:?}");
    assert!(told.concat().contains("Selected: agent 2 (api)."));
    Ok(())
}

#[test]
fn closing_selected_agent_announces_only_the_fallback() -> Result<(), String> {
    let (mut app, _) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    let api = create(world, "api", 2)?;
    call(world, "switch_agent", &json!({"agent":2}));
    app.update();
    let world = app.world_mut();
    notes(world);
    world.trigger(Retire { entity: api });
    world.flush();
    assert_eq!(roster::selected(world), None);
    tell_changes(world);
    app.update();
    app.update();
    let told = notes(app.world());
    assert_eq!(told.len(), 1, "{told:?}");
    assert!(told.concat().contains("Selected: agent 1 (main)."));
    Ok(())
}

/// What came after a message the live model cannot take, such as one with a
/// file, does not pass it: both go to 33's own model, in order.
#[test]
fn a_message_behind_one_with_a_file_is_not_spoken_before_it() {
    let (mut app, _) = open(&MemoryStore::default(), true, true);
    let world = app.world_mut();
    let me = orchestrator::find(world).unwrap_or(Entity::PLACEHOLDER);
    let mut first = Incoming::new("FIRST_LINE", DeliveryMode::Steer);
    first.parts.push(MessagePart::Attachment(Attachment {
        label: "a.txt".to_owned(),
        content: message::UserContent::text("a file"),
    }));
    world.spawn((first, ForAgent(me)));
    let second = Incoming::new("SECOND_LINE", DeliveryMode::Steer);
    world.spawn((second, ForAgent(me)));
    app.update();
    assert!(!notes(app.world()).concat().contains("SECOND_LINE"));
    let conversation = app.world().get::<Conversation>(me);
    let said = format!("{:?}", conversation.map(|it| it.messages()));
    let at = |text: &str| said.find(text);
    assert!(
        at("FIRST_LINE").is_some() && at("FIRST_LINE") < at("SECOND_LINE"),
        "{said}"
    );
}

/// A message that names a file which could not be attached is spoken with the
/// reason, and the ordinary model is not asked.
#[test]
fn a_message_that_names_a_missing_file_is_spoken_with_the_reason() {
    let (mut app, _) = open(&MemoryStore::default(), true, true);
    let me = orchestrator::find(app.world_mut()).unwrap_or(Entity::PLACEHOLDER);
    let message = Deliver::new(me, "check @gone/x.rs", DeliveryMode::Steer);
    app.world_mut().trigger(message);
    app.update();
    let told = notes(app.world()).concat();
    assert!(told.contains("check @gone/x.rs"), "{told}");
    assert!(told.contains("@gone/x.rs: no such file"), "{told}");
    assert!(app.world().get::<ActiveTurn>(me).is_none());
}

/// Nothing is spoken in a pass one of whose gates failed.
#[test]
fn a_message_a_failed_gate_did_not_judge_is_not_spoken() {
    let (mut app, _) = open(&MemoryStore::default(), true, true);
    app.insert_resource(bevy_ecs::error::FallbackErrorHandler(bevy_ecs::error::warn));
    let broken = || -> Result<(), bevy_ecs::error::BevyError> { Err("broken".into()) };
    app.add_systems(AgentPass, broken.in_set(Stage::Gate));
    let me = orchestrator::find(app.world_mut()).unwrap_or(Entity::PLACEHOLDER);
    let message = Deliver::new(me, "UNJUDGED", DeliveryMode::Steer);
    app.world_mut().trigger(message);
    app.update();
    assert!(!notes(app.world()).concat().contains("UNJUDGED"));
}

/// A message a restart brought back is not spoken: 33 has it, unanswered.
#[test]
fn a_message_a_restart_brings_back_is_not_spoken() {
    let (mut app, _) = open(&MemoryStore::default(), true, true);
    let world = app.world_mut();
    let me = orchestrator::find(world).unwrap_or(Entity::PLACEHOLDER);
    let message = Incoming::new("BROUGHT_BACK", DeliveryMode::Steer);
    let message = message.with_author(Author::plugin("watch"));
    world.spawn((message, ForAgent(me), Restored));
    app.update();
    assert!(!notes(app.world()).concat().contains("BROUGHT_BACK"));
    let conversation = app.world().get::<Conversation>(me);
    let said = format!("{:?}", conversation.map(|it| it.messages()));
    assert_eq!(said.matches("BROUGHT_BACK").count(), 1, "{said}");
    assert!(app.world().get::<ActiveTurn>(me).is_none());
}

#[test]
fn restored_voice_preferences_do_not_open_the_microphone() {
    let store = MemoryStore::default();
    let (mut app, _) = open(&store, true, true);
    // Resource changes alone do not start a session log.
    let me = orchestrator::find(app.world_mut()).expect("33");
    let message = Incoming::new("save this session", DeliveryMode::Steer);
    app.world_mut().spawn((message, ForAgent(me), Restored));
    app.update();
    app.insert_resource(VoiceWanted {
        open: true,
        provider: Some("gemini".into()),
    });
    app.update();
    drop(app);
    let (app, _) = open(&store, false, true);
    let wanted = app.world().resource::<VoiceWanted>();
    assert_eq!(wanted.provider.as_deref(), Some("gemini"));
    assert!(!wanted.open);
}
