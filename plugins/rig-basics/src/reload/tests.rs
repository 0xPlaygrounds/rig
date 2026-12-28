use rig_core::Model;
use rig_core::test_utils::{MockRuntime, MockScript, MockStreamEvent};
use rig_harness_test_support::{
    MemoryStore, app_on, calls, hold_turn_calls, reply, run_until, scripted_models,
};

use super::*;
use crate::reload::update::UpdatePlugin;
use rig_ecs::spawn::spawn;

fn run_cmd(app: &mut App, agent: Entity, cmd: &str) {
    app.world_mut().trigger(RunCommand::new(agent, cmd));
    app.update();
}

#[test]
fn the_users_stop_cancels_the_build_only_on_an_idle_agent() {
    let (mut app, agent) = app_in_a_turn(ReloadPlugin);
    // Idle below it, so the stop reaches an idle agent either way.
    spawn(
        app.world_mut(),
        Origin::ChildOf(agent),
        AgentSpec::default(),
    )
    .ok();
    let building = ReloadStatus::Building { latest: None };
    app.world_mut().insert_resource(building.clone());

    app.world_mut().trigger(StopTurn::new(agent));
    app.update();
    assert_eq!(*app.world().resource::<ReloadStatus>(), building);

    app.world_mut().trigger(StopTurn::new(agent));
    app.update();
    assert_eq!(*app.world().resource::<ReloadStatus>(), ReloadStatus::Idle);
}

/// The text of every notice written since the last drain.
fn notices(world: &mut World) -> Vec<String> {
    let mut notices = world.resource_mut::<Messages<Notice>>();
    notices.drain().map(|notice| notice.text).collect()
}

/// A queued `/update` is refused and cancelled in its own words: they name
/// the update and `/update cancel`, never `/reload`.
#[test]
fn a_queued_update_is_refused_and_cancelled_as_an_update() {
    let (mut app, agent) = app_in_a_turn((ReloadPlugin, UpdatePlugin));
    let queued = ReloadStatus::Queued {
        agent,
        rebuild: Rebuild::Update(Channel::Installed),
    };
    app.world_mut().insert_resource(queued.clone());
    notices(app.world_mut());

    run_cmd(&mut app, agent, "update");
    let refused = notices(app.world_mut());
    assert_eq!(*app.world().resource::<ReloadStatus>(), queued);

    run_cmd(&mut app, agent, "update cancel");
    let cancelled = notices(app.world_mut());
    assert_eq!(*app.world().resource::<ReloadStatus>(), ReloadStatus::Idle);

    let about_the_update = |said: &[String]| {
        !said.is_empty()
            && said
                .iter()
                .all(|text| text.contains("update") && !text.contains("reload"))
    };
    // `/reload cancel` drops a queued update too, and says it was one.
    app.world_mut().insert_resource(queued);
    run_cmd(&mut app, agent, "reload cancel");
    let cancelled_by_reload = notices(app.world_mut());
    assert_eq!(*app.world().resource::<ReloadStatus>(), ReloadStatus::Idle);

    assert!(about_the_update(&refused), "{refused:?}");
    assert!(refused.iter().all(|text| text.contains("/update cancel")));
    assert!(about_the_update(&cancelled), "{cancelled:?}");
    assert_eq!(cancelled_by_reload, cancelled);
}

/// The slash commands the app has.
pub(super) fn slash_commands(world: &mut World) -> Vec<String> {
    let mut commands = world.query_filtered::<&Name, With<SlashCommand>>();
    commands.iter(world).map(ToString::to_string).collect()
}

/// An app with `rebuild` whose agent runs a turn, so a queued rebuild
/// waits, and the agent.
pub(super) fn app_in_a_turn<M>(rebuild: impl bevy_app::Plugins<M>) -> (App, Entity) {
    let model = Model::from_stream_turns(Vec::<Vec<MockStreamEvent>>::new());
    let (mut app, wakes) = app_on(&MemoryStore::default());
    app.insert_resource(scripted_models([("reload-main/m", &model)]))
        .add_plugins((AgentPlugin, SessionLogPlugin, rebuild))
        .add_systems(AgentPass, hold_turn_calls.in_set(Stage::Gate));
    let agent = spawn_root(app.world_mut(), ModelChoice("reload-main/m".to_owned())).id();
    app.finish();
    app.update();
    app.world_mut()
        .trigger(Deliver::new(agent, "go", DeliveryMode::Steer));
    run_until(&mut app, &wakes, |world| {
        world.get::<ActiveTurn>(agent).is_some()
    });
    (app, agent)
}

/// With the update plugin left out, `/reload` runs and `/update` is no
/// command, so `/update cancel` leaves a queued reload alone.
#[test]
fn without_the_update_plugin_reload_runs_and_update_is_no_command() {
    let (mut app, agent) = app_in_a_turn(ReloadPlugin);
    let commands = slash_commands(app.world_mut());
    assert!(
        commands.iter().any(|name| name == "/reload"),
        "{commands:?}"
    );
    assert!(
        !commands.iter().any(|name| name == "/update"),
        "{commands:?}"
    );

    let queued = ReloadStatus::Queued {
        agent,
        rebuild: Rebuild::Build,
    };
    app.world_mut().insert_resource(queued.clone());
    run_cmd(&mut app, agent, "update cancel");
    assert_eq!(*app.world().resource::<ReloadStatus>(), queued);

    run_cmd(&mut app, agent, "reload cancel");
    assert_eq!(*app.world().resource::<ReloadStatus>(), ReloadStatus::Idle);
}

#[test]
fn a_ready_reload_refusal_does_not_advertise_esc_cancel() {
    let (mut app, agent) = app_in_a_turn(ReloadPlugin);
    app.world_mut().insert_resource(ReloadStatus::Ready);
    notices(app.world_mut());

    run_cmd(&mut app, agent, "reload");
    let refused = notices(app.world_mut());
    assert_eq!(*app.world().resource::<ReloadStatus>(), ReloadStatus::Ready);
    assert_eq!(refused.len(), 1, "{refused:?}");
    let message = refused.first().map_or("", String::as_str);
    assert!(
        !message.contains("Esc") && !message.contains("cancel"),
        "Ready refusal must not promise cancellation: {message}"
    );
}

/// An app on `store` whose agent `model` answers, with an open tool `slow`
/// that never ends.
fn app_with_a_slow_tool(
    store: &MemoryStore,
    model: &Model<MockScript, MockRuntime>,
    fresh: bool,
) -> (App, std::sync::mpsc::Receiver<()>) {
    let (mut app, wakes) = app_on(store);
    app.insert_resource(scripted_models([("reload-now/m", model)]))
        .add_plugins((AgentPlugin, SessionLogPlugin, ReloadPlugin))
        .add_open_tool(
            "slow",
            "Never ends.",
            ToolOptions::default(),
            |_: On<ToolCalled<serde_json::Value>>| {},
        );
    if fresh {
        spawn_root(app.world_mut(), ModelChoice("reload-now/m".to_owned()));
    }
    app.finish();
    app.update();
    (app, wakes)
}

fn the_agent(world: &World) -> Option<Entity> {
    let agents = world.try_query_filtered::<Entity, With<Agent>>()?;
    agents.iter_manual(world).next()
}

/// What `model` was last asked, as text.
fn last_asked(model: &Model<MockScript, MockRuntime>) -> String {
    let requests = model.requests();
    requests
        .last()
        .map(|it| format!("{it:?}"))
        .unwrap_or_default()
}

/// `/reload now` cuts off a tool in a turn, and one that went on in the
/// background of an idle agent. Either way the agent is told and answers.
#[test]
fn an_agent_whose_tool_a_reload_cut_off_is_told_and_carries_on() {
    for in_background in [false, true] {
        let store = MemoryStore::default();
        let model = Model::from_stream_turns([
            calls("c1", "slow", serde_json::json!({})),
            reply("It runs."),
        ]);
        let (mut app, wakes) = app_with_a_slow_tool(&store, &model, true);
        if in_background {
            NudgePlugin {
                after: Duration::ZERO,
            }
            .install(app.world_mut());
        }
        let agent = the_agent(app.world()).unwrap_or(Entity::PLACEHOLDER);
        app.world_mut()
            .trigger(Deliver::new(agent, "go", DeliveryMode::Steer));
        run_until(&mut app, &wakes, |world| {
            let idle = world.get::<ActiveTurn>(agent).is_none();
            let mut started = world.try_query_filtered::<(), (With<ToolRequest>, With<Started>)>();
            let started = started
                .as_mut()
                .is_some_and(|it| it.iter(world).count() > 0);
            let background = rig_ecs::turn::BackgroundWork::owned_by(world, agent);
            started && (background && idle) == in_background
        });
        let world = app.world_mut();
        world.resource_mut::<now::Now>().0 = true;
        world.insert_resource(ReloadStatus::Ready);
        world.insert_resource(ExitReason::Reload);
        world.write_message(AppExit::Success);
        app.update();
        drop(app);

        let model = Model::from_stream_turns([reply("Carried on.")]);
        let (mut app, wakes) = app_with_a_slow_tool(&store, &model, false);
        run_until(&mut app, &wakes, |world| {
            the_agent(world).is_some_and(|agent| {
                let log = world.get::<Conversation>(agent);
                let ended = world.get::<ActiveTurn>(agent).is_none();
                ended && log.is_some_and(|log| format!("{log:?}").contains("Carried on."))
            })
        });
        assert_eq!(model.request_count(), 1, "it runs nothing twice");
        let asked = last_asked(&model);
        let told = match in_background {
            true => "cut off your background calls",
            false => "may have partly run",
        };
        assert!(asked.contains(told), "{asked}");
    }
}

#[test]
fn now_hurries_a_reload_that_waits_and_is_over_with_it() {
    let (mut app, agent) = app_in_a_turn(ReloadPlugin);
    let hurried = |app: &App| app.world().resource::<now::Now>().0;
    let building = ReloadStatus::Building { latest: None };
    app.world_mut().insert_resource(building.clone());
    run_cmd(&mut app, agent, "reload now");
    assert!(hurried(&app));
    assert_eq!(*app.world().resource::<ReloadStatus>(), building);
    run_cmd(&mut app, agent, "reload cancel");
    app.update();
    assert!(!hurried(&app));
}
