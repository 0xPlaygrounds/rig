use super::*;

#[test]
fn a_shared_stop_cascades_once() {
    for order in [["b", "c"], ["c", "b"]] {
        let mut session = Session::scripted();
        let a = session.task("a");
        let [first, second] = order.map(|name| {
            let args = json!({"description": name, "prompt": "Research.", "peers": true});
            session.call(a, TASK, name, args);
            session.last_child(a)
        });
        let (b, c) = if order == ["b", "c"] {
            (first, second)
        } else {
            (second, first)
        };
        assert!(session.msg(b, c, "bc", "Check.").contains("Sent"));
        session.answer(a);
        session.answer(b);
        let world = session.app.world_mut();
        let parked = |agent| matches!(world.get::<Lifecycle>(agent), Some(Lifecycle::WaitingOn(_)));
        assert!(parked(a) && parked(b) && world.get::<ActiveTurn>(c).is_some());
        world.trigger(StopTurn::new(c));
        session.advance();
        let reports = session.to(session.parent);
        assert!(
            matches!(reports.as_slice(), [("a", DeliveryMode::Inform, text)] if text.starts_with("Stopped:")),
            "{order:?} {reports:?}"
        );
        for agent in [session.parent, a, b] {
            assert_eq!(session.awaiting_len(agent), 0, "{order:?} {agent:?}");
        }
    }
}

#[test]
fn taking_over_a_report_releases_both_kinds_of_wait() {
    for explicit in [false, true] {
        let mut session = Session::scripted();
        let lead = session.task("lead");
        session.call(
            lead,
            TASK,
            "child",
            json!({"description":"child","prompt":"Review."}),
        );
        let child = session.last_child(lead);
        session.advance();
        let wait = explicit.then(|| session.wait(lead, child));
        if !explicit {
            session.answer(lead);
        }
        let intercept =
            move |mut reports: Query<(&ForAgent, &mut Decision), (ReadyToStart, With<Report>)>| {
                for (of, mut decision) in &mut reports {
                    if of.0 == lead {
                        decision.decide(Decider::plugin("consumer"), Outcome::custom(json!(null)));
                    }
                }
            };
        session
            .app
            .add_systems(AgentPass, intercept.in_set(Stage::Gate));
        session.answer(child);
        let world = session.app.world();
        assert!(world.get::<Awaiting>(lead).is_some_and(|a| a.0.is_empty()));
        if let Some(wait) = wait {
            assert!(world.get::<Awaits>(wait).is_none());
        } else {
            let reports = session.to(session.parent);
            assert!(
                matches!(reports.as_slice(), [("lead", DeliveryMode::Inform, _)]),
                "{reports:?}"
            );
        }
    }
}
