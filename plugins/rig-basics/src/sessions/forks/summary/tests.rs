use super::*;

#[test]
fn budget_retains_newest_contiguous_suffix_in_reading_order() {
    let entries = ["last", "previous", "older"].map(|text| Entry::new(Message::user(text)));
    let selected = newest(&entries, 36);
    assert_eq!(
        selected,
        [Message::user("previous"), Message::user("last")]
            .iter()
            .collect::<Vec<_>>()
    );
}

#[test]
fn a_summary_is_kept_without_a_model_turn_and_errors_leave_no_entry() {
    use rig_core::test_utils::{MockCompletionModel, MockStreamEvent};
    use rig_ecs::spawn::spawn_root;
    use rig_harness_test_support::{MemoryStore, app_on, connect, reply, run_until};
    for (events, success, cancel) in [
        (reply("carry this forward"), true, false),
        (reply("must not be appended"), false, true),
        (vec![MockStreamEvent::error("offline")], false, false),
    ] {
        let model = MockCompletionModel::from_stream_turns([events]);
        let connection = connect(&model);
        assert!(connection.is_some());
        let Some(connection) = connection else { return };
        let (mut app, wakes) = app_on(&MemoryStore::default());
        app.add_plugins((AgentPlugin, SessionLogPlugin));
        let agent = spawn_root(app.world_mut(), connection).id();
        app.update();
        start(
            app.world_mut(),
            agent,
            &[Entry::new(Message::assistant("abandoned answer"))],
        );
        assert!(app.world().get::<ActiveTurn>(agent).is_some());
        if cancel {
            app.world_mut().trigger(StopTurn::new(agent));
        }
        run_until(&mut app, &wakes, |world| {
            world.get::<ActiveTurn>(agent).is_none()
        });
        let c = app.world().get::<Conversation>(agent);
        assert_eq!(c.map(|c| c.messages().len()), Some(usize::from(success)));
        assert_eq!(c.and_then(|c| c.halted()), success.then_some(Halt::Kept));
        assert!(c.is_some_and(|c| !c.awaits_model()));
    }
}

#[test]
fn r1_summary_without_a_live_conversation_does_not_open_a_turn() {
    use rig_core::test_utils::MockCompletionModel;
    use rig_harness_test_support::{connect, reply};

    let model = MockCompletionModel::from_stream_turns([reply("unused")]);
    let mut world = World::new();
    let connection = connect(&model);
    assert!(connection.is_some());
    let Some(connection) = connection else { return };
    let agent = world.spawn(connection).id();
    start(
        &mut world,
        agent,
        &[Entry::new(Message::assistant("abandoned"))],
    );
    assert!(world.query::<&TurnOf>().iter(&world).next().is_none());
}

#[test]
fn r1_failed_summary_turn_reports_failure_not_cancellation() {
    let mut world = World::new();
    world.init_resource::<Messages<Notice>>();
    let conversation = Conversation::default();
    let version = (conversation.lineage(), conversation.revision());
    let agent = world.spawn(conversation).id();
    let turn = world
        .spawn(TurnOutcome::Failed(
            rig_ecs::agent::TurnFailure::final_failure("offline"),
        ))
        .id();
    let call = world
        .spawn((
            Transfer(version),
            ForAgent(agent),
            CallOf(turn),
            Outcome::refused("offline"),
        ))
        .observe(take)
        .id();
    world.entity_mut(call).insert(Settled);
    let notices = world.resource::<Messages<Notice>>();
    assert!(
        notices
            .get_cursor()
            .read(notices)
            .any(|notice| notice.text.contains("Branch summarization failed"))
    );
}
