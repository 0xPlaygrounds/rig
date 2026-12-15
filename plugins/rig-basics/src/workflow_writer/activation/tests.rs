use super::*;
use rig_core::Model;
use rig_core::test_utils::MockStreamEvent;
use rig_harness_test_support::{MemoryStore, app_on, scratch_dir, scripted_models};

#[derive(Default, Resource)]
struct Deliveries(usize);

#[test]
fn stop_after_vote_prevents_continuation_even_when_install_succeeds() {
    for stop in [false, true] {
        let model = Model::from_stream_turns(Vec::<Vec<MockStreamEvent>>::new());
        let (mut app, _wakes) = app_on(&MemoryStore::default());
        app.insert_resource(scripted_models([("workflow/model", &model)]))
            .add_plugins((AgentPlugin, SessionLogPlugin, rig_harness::run::RunPlugin));
        add(&mut app);
        let agent = spawn_root(app.world_mut(), ModelChoice("workflow/model".into())).id();
        app.init_resource::<Deliveries>()
            .add_observer(|_: On<Deliver>, mut count: ResMut<Deliveries>| count.0 += 1);
        app.finish();
        app.update();
        let dir = scratch_dir("workflow-trial-stop-after-vote");
        assert!(fs::replace(&dir.join(trial::RESULT), b"").is_ok());
        let trial = app
            .world_mut()
            .spawn(IncomingTrial {
                dir: dir.clone(),
                stopped: false,
                voted: Some((Instant::now(), agent, "audit".into(), "version".into())),
            })
            .id();
        if stop {
            app.world_mut().trigger(StopTurn::new(agent));
        }
        app.update();
        fs::remove_dir_all(dir).ok();
        assert!(app.world().get::<IncomingTrial>(trial).is_none());
        assert_eq!(app.world().resource::<Deliveries>().0, usize::from(!stop));
    }
}

#[test]
fn a_name_collision_cannot_confirm_one_policy_and_run_another() {
    let mut app = App::new();
    for revision in ["old", "new"] {
        crate::workflow_writer::install(
            &mut app,
            "audit",
            revision,
            "Audit",
            |_, input| async move { Ok::<_, std::convert::Infallible>(input) },
        );
        let world = app.world_mut();
        let mut registered = world.query::<&Installed>();
        let selected = unique(registered.iter(world), "audit");
        assert_eq!(
            selected.map(|item| item.revision),
            (revision == "old").then_some("old")
        );
    }
}
