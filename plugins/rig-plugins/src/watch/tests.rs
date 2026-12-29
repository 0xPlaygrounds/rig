use std::fs;
use std::path::Path;
use std::sync::mpsc::Receiver;

use rig_core::Model;
use rig_core::test_utils::{MockRuntime, MockScript};
use rig_harness::rig_tools::Shell;
use rig_harness_test_support::{
    MemoryStore, app_on, calls, connect, pass_wall_clock, reply, run_until, scratch_dir,
};

use super::*;

/// The kernel and the plugin on `store`, after the first frame restored the
/// session, with its one agent answered by `model`.
fn start(
    store: &MemoryStore,
    model: &Model<MockScript, MockRuntime>,
) -> (App, Receiver<()>, Entity) {
    let (mut app, wakes) = app_on(store);
    app.add_plugins((AgentPlugin, SessionLogPlugin, WatchPlugin))
        .add_tool(Shell::default());
    app.finish();
    app.update();
    let world = app.world_mut();
    let agent = world.query_filtered::<Entity, With<Agent>>().single(world);
    let agent = agent.unwrap_or(Entity::PLACEHOLDER);
    if let Some(connection) = connect(model) {
        world.entity_mut(agent).insert(connection);
    }
    (app, wakes, agent)
}

/// Runs frames until `model` was asked `requests` times and `agent` is in
/// no turn.
#[track_caller]
fn settle(
    app: &mut App,
    wakes: &Receiver<()>,
    agent: Entity,
    model: &Model<MockScript, MockRuntime>,
    requests: usize,
) {
    run_until(app, wakes, |world| {
        model.request_count() >= requests && !world.entity(agent).contains::<ActiveTurn>()
    });
}

/// A `watch` call for the file `state` of `dir`: `finished` ends the wait.
fn adding(dir: &Path) -> serde_json::Value {
    let check = format!("cat '{}'", dir.join("state").display());
    json!({ "add": [{
        "label": "job", "check": check, "until": ["finished"], "while": ["running"],
    }] })
}

/// Asks `agent` to wait and runs its turn, of `requests` model calls.
fn asks(
    app: &mut App,
    wakes: &Receiver<()>,
    agent: Entity,
    model: &Model<MockScript, MockRuntime>,
    requests: usize,
) {
    let ask = Deliver::new(agent, "Wait for the job.", DeliveryMode::Queue);
    app.world_mut().trigger(ask);
    settle(app, wakes, agent, model, requests);
}

/// What was last heard of the one wait.
fn heard(app: &mut App) -> Option<Heard> {
    let world = app.world_mut();
    let waited = world.query::<&Waited>().single(world).ok()?;
    Some(waited.heard.clone())
}

/// The next check is due, and runs until `done` of what was heard.
fn check(app: &mut App, wakes: &Receiver<()>, done: impl Fn(&Heard) -> bool) {
    pass_wall_clock(app.world_mut(), Duration::from_secs(60));
    let started = std::time::Instant::now();
    while !heard(app).is_some_and(|heard| done(&heard)) {
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "{:?}",
            heard(app)
        );
        app.update();
        wakes.recv_timeout(Duration::from_millis(50)).ok();
    }
}

#[test]
fn a_long_wait_is_asked_less_often() {
    let pauses = [0, 60, 120, 450, 90_000].map(|waited| pause(waited).as_secs());
    assert_eq!(pauses, [5, 6, 12, 45, 45]);
}

#[cfg(unix)]
#[test]
fn a_wait_goes_on_after_a_restart_and_wakes_its_agent_once() {
    let dir = scratch_dir("rig-watch-wakes");
    let state = dir.join("state");
    assert!(fs::write(&state, "running\n").is_ok());
    let store = MemoryStore::default();
    let model = Model::from_stream_turns([
        calls("w1", NAME, adding(&dir)),
        reply("Waiting."),
        reply("Seen."),
    ]);
    let (mut app, wakes, agent) = start(&store, &model);
    asks(&mut app, &wakes, agent, &model, 2);
    check(
        &mut app,
        &wakes,
        |heard| matches!(heard, Heard::Said(_, line) if line == "running"),
    );
    assert_eq!(model.request_count(), 2, "waiting wakes nobody");

    drop(app);
    assert!(fs::write(&state, "finished\nwith 3 failures\n").is_ok());
    let (mut app, wakes, agent) = start(&store, &model);
    settle(&mut app, &wakes, agent, &model, 3);
    let asked = format!("{:?}", model.requests().last());
    assert!(
        asked.contains("job is over") && asked.contains("with 3 failures"),
        "{asked}"
    );
    app.update();
    assert_eq!(heard(&mut app), None);
    pass_wall_clock(app.world_mut(), Duration::from_secs(60));
    app.update();
    app.update();
    assert_eq!(model.request_count(), 3);
    fs::remove_dir_all(dir).ok();
}

#[cfg(unix)]
#[test]
fn a_failing_check_says_why_and_a_stop_ends_the_wait() {
    let dir = scratch_dir("rig-watch-stop");
    let store = MemoryStore::default();
    let model = Model::from_stream_turns([calls("w1", NAME, adding(&dir)), reply("Waiting.")]);
    let (mut app, wakes, agent) = start(&store, &model);
    asks(&mut app, &wakes, agent, &model, 2);
    check(
        &mut app,
        &wakes,
        |heard| matches!(heard, Heard::Failing(_, why) if why.contains("exit code 1")),
    );

    app.world_mut().trigger(StopTurn::new(agent));
    app.update();
    app.update();
    assert_eq!(heard(&mut app), None);
    assert_eq!(app.world().get::<Waits>(agent), Some(&Waits::default()));
    assert_eq!(model.request_count(), 2, "a stop wakes nobody");
    fs::remove_dir_all(dir).ok();
}

/// A wait that ends takes the check that runs for it with it.
#[test]
fn an_ended_wait_leaves_no_check_running() {
    let store = MemoryStore::default();
    let slow = json!({ "add": [{ "label": "job", "check": "sleep 30", "until": ["x"] }] });
    let model = Model::from_stream_turns([
        calls("w1", NAME, slow),
        reply("Waiting."),
        calls("w2", NAME, json!({ "end": ["job"] })),
        reply("Ended."),
    ]);
    let (mut app, wakes, agent) = start(&store, &model);
    asks(&mut app, &wakes, agent, &model, 2);
    let checks = |app: &mut App| {
        let world = app.world_mut();
        world.query::<&AskFor>().iter(world).count()
    };
    // A new wait is asked at once, in this turn's frames or the next ones.
    app.update();
    app.update();
    assert_eq!(checks(&mut app), 1);
    asks(&mut app, &wakes, agent, &model, 4);
    app.update();
    assert_eq!(checks(&mut app), 0);
}

/// The calls of `slow` still open, for the test to answer.
#[derive(Resource, Default)]
struct SlowCalls(Vec<Entity>);

#[derive(Deserialize, JsonSchema)]
struct Nothing {}

/// Keeps a `slow` call open, as a long shell command stays open.
fn slow(called: On<ToolCalled<Nothing>>, mut open: ResMut<SlowCalls>) {
    open.0.push(called.call);
}

/// Adding a wait runs nothing, so it does not wait behind a command the
/// agent left running.
#[test]
fn a_wait_is_added_beside_a_call_left_running_in_the_background() {
    let dir = scratch_dir("rig-watch-beside");
    let store = MemoryStore::default();
    let model = Model::from_stream_turns([
        calls("s1", "slow", json!({})),
        calls("w1", NAME, adding(&dir)),
        reply("Waiting."),
    ]);
    let (mut app, wakes, agent) = start(&store, &model);
    app.init_resource::<SlowCalls>()
        // As a shell command is: it may change anything.
        .add_open_tool("slow", "Slow.", ToolOptions::default(), slow);
    let after = Duration::ZERO;
    NudgePlugin { after }.install(app.world_mut());
    asks(&mut app, &wakes, agent, &model, 3);

    let open = app.world().resource::<SlowCalls>().0.clone();
    let runs = |call: &Entity| app.world().get::<Settled>(*call).is_none();
    assert!(!open.is_empty() && open.iter().all(runs));
    let read = format!("{:?}", model.requests().last());
    assert!(read.contains("Waiting on: job"), "{read}");
    fs::remove_dir_all(dir).ok();
}
