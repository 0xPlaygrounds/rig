use rig_core::Model;
use rig_core::test_utils::MockStreamEvent;
use rig_harness_test_support::{MemoryStore, app_on, hold_turn_calls, run_until, scripted_models};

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
        agent: Some(agent),
        rebuild: Rebuild::Update,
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
        agent: Some(agent),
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
