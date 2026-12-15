use super::*;

#[test]
fn a_shared_stop_cascades_once_but_cannot_overtake_an_answer_in_flight() {
    for order in [["b", "c"], ["c", "b"]] {
        for diamond in [true, false] {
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
            if diamond {
                let ask = json!({"agent": session.short(c), "text": "Check."});
                assert!(session.call(b, MESSAGE, "bc", ask).contains("Sent"));
            } else {
                // Keep B's answer on its way to A until A may run again.
                let gate = move |reports: Query<
                    (Entity, &Incoming, &ForAgent),
                    (ReadyToStart, With<Report>),
                >,
                                 answer: Res<AnswerInPlace>,
                                 mut commands: Commands| {
                    for (id, report, to) in &reports {
                        if to.0 == a && report.mode == DeliveryMode::Steer && answer.0 == Some(b) {
                            commands.spawn(HoldOf(id));
                        }
                    }
                };
                session.app.add_systems(AgentPass, gate.in_set(Stage::Gate));
            }
            session.answer(a);
            session.answer(b);
            let world = session.app.world_mut();
            let parked =
                |agent| matches!(world.get::<Lifecycle>(agent), Some(Lifecycle::WaitingOn(_)));
            assert!(parked(a) && world.get::<ActiveTurn>(c).is_some());
            if diamond {
                assert!(parked(b));
            } else {
                let mut held = world
                    .query_filtered::<&ForAgent, (With<Report>, With<Holds>, Without<Started>)>();
                assert!(held.iter(world).any(|to| to.0 == a));
            }
            world.trigger(StopTurn::new(c));
            session.advance();
            if !diamond {
                assert!(session.to(session.parent).is_empty());
                assert!(matches!(
                    session.app.world().get::<Lifecycle>(a),
                    Some(Lifecycle::WaitingOn(_))
                ));
                session.release::<Report>(a);
                session.answer(a);
            }
            let reports = session.to(session.parent);
            if diamond {
                assert!(
                    matches!(reports.as_slice(), [("a", DeliveryMode::Inform, text)] if text.starts_with("Stopped:")),
                    "{order:?} {reports:?}"
                );
            } else {
                assert_eq!(reports, [("a", DeliveryMode::Steer, "Waiting.")]);
            }
            for agent in [session.parent, a, b] {
                let open = session.app.world().get::<Awaiting>(agent);
                assert!(
                    open.is_none_or(|ledger| ledger.0.is_empty()),
                    "{order:?} {agent:?} {open:?}"
                );
            }
        }
    }
}

#[test]
fn a_stop_in_flight_before_parking_cannot_strand_the_asker() {
    let mut session = Session::scripted();
    let lead = session.task("lead");
    session.call(
        lead,
        TASK,
        "child",
        json!({"description":"child", "prompt":"Review."}),
    );
    let child = session.last_child(lead);
    let gate = move |notes: Query<(Entity, &ForAgent), (ReadyToStart, With<Report>)>,
                     mut commands: Commands| {
        for (note, of) in &notes {
            if of.0 == lead {
                commands.spawn(HoldOf(note));
            }
        }
    };
    session.app.add_systems(AgentPass, gate.in_set(Stage::Gate));
    session.app.update();
    session.app.world_mut().trigger(StopTurn::new(child));
    session.app.update();
    let world = session.app.world_mut();
    assert!(world.get::<ActiveTurn>(lead).is_some());
    assert!(
        world
            .query_filtered::<Entity, (With<Report>, With<Holds>)>()
            .iter(world)
            .next()
            .is_some()
    );
    session.answer(lead);
    let state = session.app.world().get::<Lifecycle>(lead);
    assert!(matches!(state, Some(Lifecycle::Finished(_))), "{state:?}");
    assert!(
        matches!(session.to(session.parent).as_slice(), [("lead", DeliveryMode::Inform, text)] if text.starts_with("Stopped:"))
    );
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

fn take_held_reports(session: &mut Session, recipient: Entity, worker: Entity) {
    let hold = move |mut reports: Query<
        (Entity, &ForAgent, &mut Decision),
        (ReadyToStart, With<Report>),
    >,
                     answer: Res<AnswerInPlace>,
                     mut commands: Commands| {
        for (report, of, mut decision) in &mut reports {
            if of.0 != recipient {
                continue;
            }
            if answer.0 == Some(worker) {
                commands.spawn(HoldOf(report));
            } else {
                decision.decide(Decider::plugin("consumer"), Outcome::custom(json!(null)));
            }
        }
    };
    session.app.add_systems(AgentPass, hold.in_set(Stage::Gate));
}

#[test]
fn taking_two_reports_releases_the_wait_in_either_order() {
    for reciprocal in [false, true] {
        for order in [["first", "second"], ["second", "first"]] {
            let mut session = Session::scripted();
            let asker = session.task("asker");
            let worker = session.task("worker");
            session.advance();
            take_held_reports(&mut session, asker, worker);
            for request in ["first", "second"] {
                let args = json!({"agent": session.short(worker), "text": "Check."});
                assert!(session.call(asker, MESSAGE, request, args).contains("Sent"));
                session.answer(worker);
                session.app.world_mut().resource_mut::<AnswerInPlace>().0 = None;
            }
            if reciprocal {
                session.app.world_mut().trigger(Deliver::new(
                    worker,
                    "New task",
                    DeliveryMode::Steer,
                ));
                session.advance();
                session.wait(worker, asker);
            }
            let wait = session.wait(asker, worker);
            for (index, request) in order.into_iter().enumerate() {
                let world = session.app.world_mut();
                let hold = world
                    .query::<(Entity, &HoldOf)>()
                    .iter(world)
                    .find_map(|(id, hold)| {
                        let message = world.get::<Incoming>(hold.0)?;
                        (message.author.request.as_ref()?.0 == request).then_some(id)
                    });
                assert!(hold.is_some_and(|id| world.despawn(id)), "{request}");
                session.advance();
                assert_eq!(
                    session.app.world().get::<Awaits>(wait).is_some(),
                    index == 0,
                    "{order:?}, reciprocal={reciprocal}"
                );
            }
        }
    }
}

#[test]
fn taking_the_only_message_rechecks_a_wait_for_a_newer_report() {
    for reciprocal in [false, true] {
        let mut session = Session::scripted();
        let asker = session.task("asker");
        let worker = session.task("worker");
        session.advance();
        take_held_reports(&mut session, asker, worker);
        let args = json!({"agent": session.short(worker), "text": "Check."});
        session.call(asker, MESSAGE, "first", args.clone());
        session.answer(worker);
        session.app.world_mut().resource_mut::<AnswerInPlace>().0 = None;
        session.call(asker, MESSAGE, "second", args);
        session.advance();
        if reciprocal {
            session.wait(worker, asker);
        }
        let wait = session.wait(asker, worker);
        session.release::<Report>(asker);
        session.advance();
        let world = session.app.world();
        assert_eq!(world.get::<Awaits>(wait).is_some(), !reciprocal);
        assert!(world.get::<Awaiting>(asker).is_some_and(|open| {
            matches!(open.0.as_slice(), [request] if request.id.0 == "second")
        }));
    }
}

#[test]
fn taking_an_older_report_does_not_end_an_unrelated_wait_on_a_new_turn() {
    let mut session = Session::scripted();
    let worker = session.task("worker");
    let peer = session.task("peer");
    let parent = session.parent;
    take_held_reports(&mut session, parent, worker);
    session.answer(worker);
    let world = session.app.world_mut();
    assert!(world.get::<ActiveTurn>(worker).is_none());
    world.resource_mut::<AnswerInPlace>().0 = None;
    world.trigger(Deliver::new(worker, "New task", DeliveryMode::Steer));
    session.advance();
    let wait = session.wait(peer, worker);
    session.release::<Report>(parent);
    session.advance();
    let world = session.app.world();
    assert!(world.get::<ActiveTurn>(worker).is_some());
    assert!(
        world
            .get::<Awaiting>(parent)
            .is_some_and(|a| a.0.len() == 1)
    );
    assert!(world.get::<Awaits>(wait).is_some());
}
