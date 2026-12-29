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
                        decision
                            .decide(Decider::plugin("consumer"), Resolution::custom(json!(null)));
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

/// A stop note no pass has brought to its asker yet counts as that turn ends:
/// the asker waits for nothing more, and the one above hears of it at once,
/// before any pass, which a quit would leave out.
#[test]
fn a_stop_note_on_its_way_is_passed_on_as_the_askers_turn_ends() {
    let mut session = Session::scripted();
    let lead = session.task("lead");
    let args = json!({"description": "child", "prompt": "Review."});
    session.call(lead, TASK, "child", args);
    let child = session.last_child(lead);
    session.advance();
    let world = session.app.world_mut();
    world.trigger(StopTurn::new(child));
    world.flush();
    let mut notes = world.query_filtered::<&ForAgent, (With<Report>, Without<Started>)>();
    assert!(notes.iter(world).any(|to| to.0 == lead));
    world.trigger(StopTurn::plugin_alone(lead, "test", "done"));
    world.flush();
    let state = world.get::<Lifecycle>(lead);
    assert!(matches!(state, Some(Lifecycle::Finished(_))), "{state:?}");
    let reports = session.to(session.parent);
    assert!(
        matches!(reports.as_slice(), [("lead", DeliveryMode::Inform, text)] if text.starts_with("Stopped:")),
        "{reports:?}"
    );
}

/// A gate that takes over a message which settles no request ends the wait of
/// the agent it was for, while its sender works on, and no other agent's.
#[test]
fn taking_over_a_plain_message_ends_its_receivers_wait_alone() {
    let mut session = Session::scripted();
    let [sender, receiver, other] = ["sender", "receiver", "other"].map(|name| session.task(name));
    session.advance();
    let waits = [session.wait(receiver, sender), session.wait(other, sender)];
    let take =
        move |mut mail: Query<(&ForAgent, &mut Decision), (ReadyToStart, With<Incoming>)>| {
            for (of, mut decision) in &mut mail {
                if of.0 == receiver {
                    decision.decide(Decider::plugin("consumer"), Resolution::custom(json!(null)));
                }
            }
        };
    session.app.add_systems(AgentPass, take.in_set(Stage::Gate));
    assert!(
        session
            .msg(sender, receiver, "note", "Check.")
            .contains("Sent")
    );
    session.advance();
    let world = session.app.world();
    assert!(world.get::<ActiveTurn>(sender).is_some());
    let open = waits.map(|wait| world.get::<Awaits>(wait).is_some());
    assert_eq!(open, [false, true]);
}
