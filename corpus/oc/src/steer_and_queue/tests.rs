use std::sync::mpsc::Receiver;

use rig_core::Model;
use rig_core::test_utils::{MockRuntime, MockScript};
use rig_harness::pick::PickPlugin;
use rig_harness_test_support::{
    Collected, Ended, MemoryStore, app_on, calls, collect, first_agent, log_ended, press, reply,
    run_until, scripted_models, tui_view,
};

use bevy_ecs::system::SystemState;
use rig_tui::{Editor, MainEditor};

use super::*;

/// The `shell` calls the model made, which the test answers when it
/// likes: a command that runs as long as the test needs.
#[derive(Resource, Default)]
struct Shells(Vec<Entity>);

fn shell(called: On<ToolCalled<serde_json::Value>>, mut shells: ResMut<Shells>) {
    shells.0.push(called.call);
}

/// The kernel, the journal, the terminal view and the plugin on `store`,
/// with the scripted `model`, after the first frame; and the agent, shown.
fn start(
    store: &MemoryStore,
    model: &Model<MockScript, MockRuntime>,
) -> (App, Receiver<()>, Entity) {
    let (mut app, wakes) = app_on(store);
    app.insert_resource(scripted_models([("test/model", model)]))
        .add_plugins((AgentPlugin, SessionLogPlugin, PickPlugin, SteerQueuePlugin))
        .add_open_tool("shell", "Run a command.", ToolOptions::default(), shell)
        .init_resource::<Shells>()
        // A reply waits for its calls as long as they take, so only a
        // steering message can free the turn here.
        .insert_resource(Patience(None))
        .init_resource::<Thinking>()
        .add_systems(AgentPass, think.in_set(Stage::Gate))
        .init_resource::<Ended>()
        .add_observer(log_ended);
    collect::<Recalled>(&mut app);
    tui_view(&mut app);
    app.finish();
    app.update();
    let agent = first_agent(app.world_mut()).unwrap_or(Entity::PLACEHOLDER);
    let model = "test/model".to_owned();
    app.world_mut().trigger(SetModel {
        entity: agent,
        model,
        kind: ChoiceKind::ForThisRun,
    });
    app.world_mut().resource_mut::<ShownAgent>().0 = Some(agent);
    app.update();
    (app, wakes, agent)
}

/// The messages of the model's request `at`, as text.
fn request(model: &Model<MockScript, MockRuntime>, at: usize) -> Vec<String> {
    let requests = model.requests();
    let history = requests.get(at).map(|request| request.chat_history.clone());
    let messages = history.unwrap_or_default();
    messages
        .iter()
        .map(|message| format!("{message:?}"))
        .collect()
}

fn last(said: &[String]) -> &str {
    said.last().map(String::as_str).unwrap_or_default()
}

fn pending(app: &mut App, agent: Entity) -> Vec<(String, PendingKind)> {
    let mut state = SystemState::<PendingMessages>::new(app.world_mut());
    let items = state.get(app.world()).map(|p| p.of(agent));
    let items = items.unwrap_or_default();
    items
        .into_iter()
        .map(|item| (item.text, item.kind))
        .collect()
}

/// Answers the `shell` call `at` with "ok", as the command ending.
fn finish_shell(app: &mut App, at: usize) {
    let call = app.world().resource::<Shells>().0.get(at).copied();
    let decision = call.and_then(|call| app.world_mut().get_mut::<Decision>(call));
    if let Some(mut decision) = decision {
        decision.decide(Decider::plugin("shell"), ToolResult::success("ok".into()));
    }
}

/// Types `text` in the terminal view's input and presses `keys`.
fn type_and(app: &mut App, text: &str, keys: &str) {
    let world = app.world_mut();
    let mut main = world.query_filtered::<&mut Editor, With<MainEditor>>();
    let typed = main.single_mut(world).map(|mut input| input.set(text));
    assert!(typed.is_ok(), "the default screen has a main editor");
    press(app, keys);
}

/// The text in the terminal view's input.
fn typed(app: &mut App) -> String {
    let world = app.world_mut();
    let mut main = world.query_filtered::<&Editor, With<MainEditor>>();
    main.single(world)
        .map(|input| input.text().to_owned())
        .unwrap_or_default()
}

/// Whether the model is thinking: while it is, each of its calls is held
/// before it starts, as a reply that takes as long as the test needs.
#[derive(Resource, Default)]
struct Thinking(bool);

/// A hold [`think`] put on a model call.
#[derive(Component)]
struct Thought;

fn think(
    calls: Query<Entity, (ReadyToStart, With<TurnCall>, Without<Holds>)>,
    thinking: Res<Thinking>,
    mut commands: Commands,
) {
    for call in calls.iter().filter(|_| thinking.0) {
        commands.spawn((HoldOf(call), Thought));
    }
}

/// The model starts thinking (`true`), or answers what it was asked.
fn thinking(app: &mut App, on: bool) {
    let world = app.world_mut();
    world.resource_mut::<Thinking>().0 = on;
    if !on {
        let mut holds = world.query_filtered::<Entity, With<Thought>>();
        let holds: Vec<_> = holds.iter(world).collect();
        for hold in holds {
            world.despawn(hold);
        }
    }
}

/// Steering, queueing, editing, reordering, interrupting and restarting,
/// as the spec's scripted test runs them.
#[test]
fn steer_queue_edit_interrupt_and_restart() {
    let model = Model::from_stream_turns([
        calls("c1", "shell", serde_json::json!({})),
        reply("switching to v2"),
        reply("done 1"),
        calls("c2", "shell", serde_json::json!({})),
        reply("done 2"),
        reply("docs updated"),
        reply("version bumped"),
        reply("on it"),
        reply("done 5"),
        reply("kept"),
        calls("c3", "shell", serde_json::json!({})),
    ]);
    let store = MemoryStore::default();
    let (mut app, wakes, agent) = start(&store, &model);
    let shells = |n: usize| move |world: &World| world.resource::<Shells>().0.len() >= n;
    let ended = |n: usize| move |world: &World| world.resource::<Ended>().0.len() >= n;

    // Enter while the shell runs steers at once: nothing waits for the
    // shell. The next request ends with a receipt for the running call,
    // not its result, then the user's message, and the shell is not
    // stopped.
    type_and(&mut app, "start", "enter");
    run_until(&mut app, &wakes, shells(1));
    type_and(&mut app, "use the v2 API", "enter");
    run_until(&mut app, &wakes, ended(1));
    assert!(pending(&mut app, agent).is_empty());
    let said = request(&model, 1);
    let ends = said.join("\n");
    let receipt = ends.find("Not finished yet");
    let steered = ends.find("use the v2 API");
    assert!(receipt.zip(steered).is_some_and(|(r, s)| r < s), "{said:?}");
    assert!(!ends.contains("text: \"ok\""), "{said:?}");
    assert!(!ends.contains("interrupted"), "{said:?}");
    // The shell ends later: its result is a message of its own, which the
    // agent takes a turn to read.
    assert_eq!(model.request_count(), 2);
    finish_shell(&mut app, 0);
    run_until(&mut app, &wakes, ended(2));
    let said = request(&model, 2);
    assert!(
        last(&said).contains("finished") && last(&said).contains("ok"),
        "{said:?}"
    );

    // Alt+Enter queues: each queued message is a later turn of its own,
    // in order, after the turn's answer. Queueing frees nothing: the turn
    // waits for its shell.
    type_and(&mut app, "next task", "enter");
    run_until(&mut app, &wakes, shells(2));
    type_and(&mut app, "then update docs", "alt+enter");
    type_and(&mut app, "and bump version", "alt+enter");
    app.update();
    assert_eq!(pending(&mut app, agent).len(), 2);
    assert_eq!(model.request_count(), 4);
    finish_shell(&mut app, 1);
    run_until(&mut app, &wakes, ended(5));
    assert_eq!(model.request_count(), 7);
    let fourth = request(&model, 4);
    assert!(
        last(&fourth).contains("text: \"ok\""),
        "the turn ends first: {fourth:?}"
    );
    let fifth = request(&model, 5);
    assert!(last(&fifth).contains("then update docs"), "{fifth:?}");
    assert!(fifth.iter().all(|m| !m.contains("and bump version")));
    let sixth = request(&model, 6);
    assert!(last(&sixth).contains("and bump version"), "{sixth:?}");
    assert!(pending(&mut app, agent).is_empty());

    // Only the model's own reply makes a steering message wait. While it
    // thinks, a queued message selected in the strip, edited to "X" and
    // turned to steer is pending for the turn's next request.
    thinking(&mut app, true);
    type_and(&mut app, "long job", "enter");
    app.update();
    type_and(&mut app, "draft", "alt+enter");
    press(&mut app, "up e");
    assert_eq!(typed(&mut app), "draft");
    type_and(&mut app, "X", "enter");
    press(&mut app, "up t esc");
    app.update();
    assert_eq!(
        pending(&mut app, agent),
        [("X".to_owned(), PendingKind::Steer)]
    );
    // A second steering message moved before it: the kernel sends both,
    // in the new order.
    type_and(&mut app, "Y", "enter");
    app.update();
    press(&mut app, "up k esc");
    app.update();
    let steer = |text: &str| (text.to_owned(), PendingKind::Steer);
    assert_eq!(pending(&mut app, agent), [steer("Y"), steer("X")]);
    assert_eq!(model.request_count(), 7, "the model is still thinking");
    thinking(&mut app, false);
    run_until(&mut app, &wakes, ended(6));
    // The reply it was thinking of answers "long job" alone; the turn
    // carries on with the two, in the new order.
    assert_eq!(model.request_count(), 9);
    let asked = request(&model, 7);
    assert!(last(&asked).contains("long job"), "{asked:?}");
    assert!(asked.iter().all(|m| !m.contains("\"Y\"")), "{asked:?}");
    let said = request(&model, 8);
    let (y, x) = (last(&said).find("\"Y\""), last(&said).find("\"X\""));
    assert!(y.zip(x).is_some_and(|(y, x)| y < x), "{said:?}");
    assert!(pending(&mut app, agent).is_empty());

    // Esc with a steering message pending: it stays pending, not handed
    // back, and the next turn starts with it.
    let before = model.request_count();
    thinking(&mut app, true);
    type_and(&mut app, "again", "enter");
    app.update();
    type_and(&mut app, "keep this", "enter");
    app.update();
    press(&mut app, "esc");
    run_until(&mut app, &wakes, ended(7));
    app.update();
    assert_eq!(
        pending(&mut app, agent),
        [("keep this".to_owned(), PendingKind::Steer)]
    );
    assert!(app.world().resource::<Collected<Recalled>>().0.is_empty());
    assert!(typed(&mut app).is_empty());
    thinking(&mut app, false);
    type_and(&mut app, "go on", "enter");
    run_until(&mut app, &wakes, ended(8));
    assert_eq!(
        model.request_count(),
        before + 1,
        "the stopped turn asked nothing"
    );
    let said = request(&model, before);
    assert!(last(&said).contains("keep this\\n\\ngo on"), "{said:?}");
    assert!(pending(&mut app, agent).is_empty());

    // Queued during a turn, then the process dies: after the restart the
    // message is pending, and was never sent.
    type_and(&mut app, "final", "enter");
    run_until(&mut app, &wakes, shells(3));
    type_and(&mut app, "later", "alt+enter");
    app.update();
    drop(app);
    let (mut app, wakes, agent) = start(&store, &model);
    run_until(&mut app, &wakes, |world| {
        world
            .get::<Kept>(agent)
            .is_some_and(|kept| !kept.0.is_empty())
    });
    assert_eq!(
        pending(&mut app, agent),
        [("later".to_owned(), PendingKind::Queued)]
    );
    let sent = model.requests();
    assert!(
        sent.iter()
            .all(|request| !format!("{request:?}").contains("later"))
    );
}

/// A queued message waits for the turn's answer; turned to steer while the
/// tool still runs, it goes at once.
#[test]
fn a_queued_message_turned_to_steer_does_not_wait_for_the_tool() {
    let model = Model::from_stream_turns([
        calls("c1", "shell", serde_json::json!({})),
        reply("changed course"),
    ]);
    let store = MemoryStore::default();
    let (mut app, wakes, agent) = start(&store, &model);
    type_and(&mut app, "start", "enter");
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Shells>().0.is_empty()
    });
    type_and(&mut app, "other way", "alt+enter");
    app.update();
    assert_eq!(
        pending(&mut app, agent),
        [("other way".to_owned(), PendingKind::Queued)]
    );
    assert_eq!(model.request_count(), 1);
    press(&mut app, "up t esc");
    run_until(&mut app, &wakes, |world| {
        !world.resource::<Ended>().0.is_empty()
    });
    assert!(pending(&mut app, agent).is_empty());
    let said = request(&model, 1).join("\n");
    let receipt = said.find("Not finished yet");
    let steered = said.find("other way");
    assert!(receipt.zip(steered).is_some_and(|(r, s)| r < s), "{said}");
}

rig_defaults_test_support::stages_ordered_test!(SteerQueuePlugin);
