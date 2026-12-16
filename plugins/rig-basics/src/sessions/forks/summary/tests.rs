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
    use rig_core::Model;
    use rig_core::test_utils::MockStreamEvent;
    use rig_ecs::spawn::spawn_root;
    use rig_harness_test_support::{MemoryStore, app_on, connect, reply, run_until};
    for (events, success, cancel) in [
        (reply("carry this forward"), true, false),
        (reply("must not be appended"), false, true),
        (vec![MockStreamEvent::error("offline")], false, false),
    ] {
        let model = Model::from_stream_turns([events]);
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
    use rig_core::Model;
    use rig_harness_test_support::{connect, reply};

    let model = Model::from_stream_turns([reply("unused")]);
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

#[test]
fn branch_summary_reuses_cold_admission_before_dispatch() {
    use rig_core::effect::{EffectKind, HandlerDescriptor};
    use rig_core::serve::{Dispatch, ErasedHandler, Projection, Reply, RequestFit, Serve};
    use rig_core::{Model, completion::CompletionRequest};
    use rig_ecs::spawn::spawn_root;
    use rig_harness_test_support::{MemoryStore, app_on, connect, reply, run_until};
    use std::sync::{Arc, Mutex};

    struct Capped(ErasedHandler, Arc<Mutex<Vec<usize>>>);

    impl Serve for Capped {
        fn descriptor(&self) -> HandlerDescriptor {
            self.0.descriptor()
        }

        fn request_fit(&self, request: &CompletionRequest, projection: Projection) -> RequestFit {
            assert_eq!(projection, Projection::Cold);
            let actual = serde_json::to_vec(&request.chat_history)
                .unwrap_or_default()
                .len();
            if let Ok(mut probes) = self.1.lock() {
                probes.push(actual);
            }
            if actual > 2_000 {
                RequestFit::Over {
                    actual: actual as u64,
                    limit: 2_000,
                    unit: "bytes",
                }
            } else {
                RequestFit::Fits
            }
        }

        async fn serve(&self, kind: EffectKind, dispatch: Dispatch) -> Reply {
            self.0.handle(kind, dispatch).await
        }
    }

    let model = Model::from_stream_turns([reply("constrained summary")]);
    let connection = connect(&model);
    assert!(connection.is_some());
    let Some(mut connection) = connection else {
        return;
    };
    let probes = Arc::new(Mutex::new(Vec::new()));
    connection.handler.0 = ErasedHandler::new(Capped(connection.handler.0.clone(), probes.clone()));
    let (mut app, wakes) = app_on(&MemoryStore::default());
    app.add_plugins((AgentPlugin, SessionLogPlugin));
    let agent = spawn_root(app.world_mut(), connection).id();
    app.update();
    start(
        app.world_mut(),
        agent,
        &[
            Entry::new(Message::assistant("keep newest")),
            Entry::new(Message::user(format!("old {}", "x".repeat(4_000)))),
        ],
    );
    run_until(&mut app, &wakes, |world| {
        world.get::<ActiveTurn>(agent).is_none()
    });
    let probes = probes.lock().map(|p| p.clone()).unwrap_or_default();
    assert!(
        matches!(probes.as_slice(), [rejected, admitted] if *rejected > 2_000 && *admitted <= 2_000)
    );
    let requests = model.requests();
    assert_eq!(requests.len(), 1);
    let sent = serde_json::to_string(&requests).unwrap_or_default();
    assert!(sent.contains("keep newest"));
    assert!(!sent.contains(&"x".repeat(20)));
}
