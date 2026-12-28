use super::*;

#[test]
fn a_parked_agent_stops_only_after_its_last_worker_and_releases_a_peer_wait() {
    // Choose one of three workers, then one of the two remaining workers.
    for (first, second) in (0..3).flat_map(|i| [(i, 0), (i, 1)]) {
        let mut session = Session::scripted();
        let peer = session.task("peer");
        let lead = session.task("lead");
        for name in ["a", "b", "c"] {
            let args = json!({"description": name, "prompt": "Research."});
            session.call(lead, TASK, name, args);
        }
        let mut pending = session.children(lead);
        assert_eq!(pending.len(), 3);
        session.answer(lead);
        assert!(matches!(
            session.app.world().get::<Lifecycle>(lead),
            Some(Lifecycle::WaitingOn(_))
        ));
        // The wait call can be reaped in the same frame as its outcome.
        #[derive(Component)]
        struct ReleasedWait;
        let wait = session.wait(peer, lead);
        session.app.world_mut().entity_mut(wait).observe(
            move |added: On<Add<Outcome>>, results: Query<&Outcome>, mut commands: Commands| {
                if results.get(added.entity).is_ok_and(|o| {
                    o.tool_result()
                        .output()
                        .render()
                        .contains("without a message")
                }) {
                    commands.entity(peer).insert(ReleasedWait);
                }
            },
        );
        for index in [first, second, 0] {
            let worker = pending.remove(index);
            session.app.world_mut().trigger(StopTurn::new(worker));
            session.advance();
            let world = session.app.world();
            let reports = session.to(session.parent);
            let state = world.get::<Lifecycle>(lead);
            let open = world.get::<Awaiting>(lead).into_iter().flat_map(|a| &a.0);
            let actual: Vec<_> = open.map(|request| &request.to).collect();
            let expected: Vec<_> = pending
                .iter()
                .filter_map(|agent| world.get::<AgentId>(*agent))
                .collect();
            assert_eq!(actual, expected, "after stopping {worker:?}");
            if pending.is_empty() {
                assert!(matches!(state, Some(Lifecycle::Finished(_))), "{state:?}");
                assert!(
                    matches!(reports.as_slice(), [("lead", DeliveryMode::Inform, text)] if text.starts_with("Stopped:")),
                    "{reports:?}"
                );
                assert!(world.get::<ReleasedWait>(peer).is_some(), "stranded peer");
            } else {
                assert!(
                    matches!(state, Some(Lifecycle::WaitingOn(on)) if pending.contains(on)),
                    "after stopping {worker:?}: {state:?}"
                );
                assert!(reports.is_empty(), "after stopping {worker:?}: {reports:?}");
                assert!(world.get::<Awaits>(wait).is_some());
            }
        }
    }
}
