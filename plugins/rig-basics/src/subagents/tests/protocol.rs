use super::*;

/// Each pair has its own queue. A message back to an asker is a question,
/// not a request. A final answer consumes the whole queue in one delivery.
#[derive(Default)]
struct Protocol {
    queues: std::collections::HashMap<(Entity, Entity), Vec<&'static str>>,
}

impl Protocol {
    fn send(&mut self, from: Entity, to: Entity, id: &'static str) {
        if !self.queues.contains_key(&(to, from)) {
            self.queues.entry((from, to)).or_default().push(id);
        }
    }

    fn finish(&mut self, worker: Entity, asker: Entity) -> Option<&'static str> {
        self.queues.remove(&(asker, worker))?.pop()
    }

    #[track_caller]
    fn check(&self, session: &Session, agents: [Entity; 3]) {
        let world = session.app.world();
        for asker in agents {
            for worker in agents {
                let open = world.get::<Awaiting>(asker).into_iter().flat_map(|a| &a.0);
                let actual: Vec<_> = open
                    .filter(|r| Some(&r.to) == world.get::<AgentId>(worker))
                    .map(|r| r.id.0.as_str())
                    .collect();
                let queue = self.queues.get(&(asker, worker));
                let expected = queue.map(Vec::as_slice).unwrap_or_default();
                assert_eq!(actual, expected, "{asker:?} -> {worker:?}");
            }
        }
    }
}

#[test]
fn questions_and_corrections_before_a_shared_worker_finishes() {
    for stop in [false, true] {
        for corrections in 0..4 {
            let mut session = Session::scripted();
            let parent = session.parent;
            let worker = session.task("work");
            let peer = session.task("review");
            session.app.update();
            let agents = [parent, peer, worker];
            let mut spec = Protocol::default();
            spec.send(parent, worker, "work");
            spec.send(parent, peer, "review");
            spec.check(&session, agents);
            for (from, to, id, enabled) in [
                (peer, worker, "check", true),
                (worker, parent, "which file?", true),
                (worker, peer, "which case?", true),
                (parent, worker, "file", corrections & 1 != 0),
                (peer, worker, "case", corrections & 2 != 0),
            ] {
                if enabled {
                    let args = json!({ "agent": session.short(to), "text": id });
                    session.call(from, MESSAGE, id, args);
                    spec.send(from, to, id);
                    spec.check(&session, agents);
                }
            }

            if stop {
                run_until(&mut session.app, &session.wakes, |world| {
                    world.get::<ActiveTurn>(worker).is_some()
                });
                session.app.world_mut().trigger(StopTurn::new(worker));
            } else {
                session.answer(worker);
            }
            run_until(&mut session.app, &session.wakes, |world| {
                matches!(world.get::<Lifecycle>(worker), Some(Lifecycle::Finished(_)))
            });
            session.app.update();
            let world = session.app.world();
            let from = world.get::<AgentId>(worker).map(|id| id.0.as_str());
            for (asker, question) in [(parent, "which file?"), (peer, "which case?")] {
                let messages: Vec<_> = world
                    .resource::<Delivered>()
                    .0
                    .iter()
                    .filter(|(to, .., author)| *to == asker && author.from.as_deref() == from)
                    .map(|(_, id, mode, text, _)| (id.as_str(), *mode, text.as_str()))
                    .collect();
                assert_eq!(
                    messages.len(),
                    2,
                    "stop={stop}, corrections={corrections}: {messages:?}"
                );
                assert_eq!(messages.first(), Some(&("", DeliveryMode::Steer, question)));
                let last = spec.finish(worker, asker);
                assert_eq!(messages.last().map(|m| m.0), last);
                let answer = |&(_, mode, text): &(&str, DeliveryMode, &str)| match stop {
                    true => mode == DeliveryMode::Inform && text.starts_with("Stopped:"),
                    false => mode == DeliveryMode::Steer && text == "Waiting.",
                };
                assert!(messages.last().is_some_and(answer), "{messages:?}");
            }
            spec.check(&session, agents);
        }
    }
}

/// On three vertices every simple path is direct or has one intermediate.
/// Enumerate in edge-count order so a failure names a minimal graph.
#[test]
fn every_three_agent_request_and_wait_graph() {
    fn probe(In((a, b)): In<(Entity, Entity)>, agents: lifecycle::Agents) -> [bool; 2] {
        [agents.reaches(a, b, false), agents.reaches(a, b, true)]
    }
    let mut world = World::new();
    world.init_resource::<Wake>();
    let [a, b, c] = ["a", "b", "c"].map(|name| world.spawn(AgentId(name.into())).id());
    let edges = [(a, b), (a, c), (c, b), (b, a), (b, c), (c, a)];
    let mut graphs: Vec<_> = (0_u16..4096).collect();
    graphs.sort_by_key(|mask| mask.count_ones());
    for busy in [0_u16, 3, 4, 7] {
        let mut turns = Vec::new();
        if busy & 1 != 0 {
            turns.push(world.spawn(TurnOf(a)).id());
        }
        if busy & 4 != 0 {
            turns.push(world.spawn(TurnOf(c)).id());
        }
        for &mask in &graphs {
            let mut waits = Vec::new();
            for (i, (from, to)) in edges.into_iter().enumerate() {
                if mask & (1 << i) != 0 {
                    let id = world.get::<AgentId>(to).cloned().unwrap_or_default();
                    let request = Request {
                        to: id,
                        id: RequestId(i.to_string()),
                    };
                    world
                        .entity_mut(from)
                        .entry::<Awaiting>()
                        .or_default()
                        .get_mut()
                        .0
                        .push(request);
                }
                if mask & (64 << i) != 0 {
                    waits.push(world.spawn((ForAgent(from), Awaits(to))).id());
                }
            }
            // Least fixed point: B is blocked; propagate to turns waiting
            // for it and to reports that require it. An asker waiting on
            // its own worker needs a report, not just the end of a turn.
            let mut turns = HashSet::from([b]);
            let mut reports = turns.clone();
            loop {
                let before = turns.len() + reports.len();
                for (i, (from, to)) in edges.into_iter().enumerate() {
                    let owes = mask & (1 << i) != 0;
                    let running = (to == a && busy & 1 != 0) || (to == c && busy & 4 != 0);
                    let blocked = if running && !owes { &turns } else { &reports };
                    if mask & (64 << i) != 0 && blocked.contains(&to) {
                        turns.insert(from);
                    }
                    if turns.contains(&from) || (owes && reports.contains(&to)) {
                        reports.insert(from);
                    }
                }
                if before == turns.len() + reports.len() {
                    break;
                }
            }
            let blocked = if busy & 1 != 0 && mask & 8 == 0 {
                &turns
            } else {
                &reports
            };
            let either = mask | (mask >> 6);
            let expected = [blocked.contains(&a), either & 6 == 6 || mask & 1 != 0];
            let actual = world.run_system_cached_with(probe, (a, b));
            assert_eq!(
                actual.ok(),
                Some(expected),
                "edges {mask:012b}, busy {busy:03b}"
            );
            for call in waits {
                world.despawn(call);
            }
            for agent in [a, b, c] {
                world.entity_mut(agent).remove::<Awaiting>();
            }
        }
        for turn in turns {
            world.despawn(turn);
        }
    }
}

#[test]
fn an_asker_waits_for_a_report_not_just_the_end_of_a_busy_turn() {
    for pending in [false, true] {
        let mut session = Session::scripted();
        let (a, b, c) = (session.task("a"), session.task("b"), session.task("c"));
        if pending {
            session.advance();
            let hold = move |messages: Query<(Entity, &Incoming), ReadyToStart>,
                             mut commands: Commands| {
                for (message, incoming) in &messages {
                    if incoming
                        .author
                        .request
                        .as_ref()
                        .is_some_and(|id| id.0 == "bc")
                    {
                        commands.spawn(HoldOf(message));
                    }
                }
            };
            session.app.add_systems(AgentPass, hold.in_set(Stage::Gate));
        }
        for (from, to, id) in [(c, a, "ca"), (b, c, "bc")] {
            let ask = json!({"agent":session.short(to),"text":"Investigate."});
            assert!(session.call(from, MESSAGE, id, ask).contains("Sent"));
        }
        session.advance();
        session.wait(a, b);
        let world = session.app.world_mut();
        let held = world
            .query_filtered::<&Incoming, (With<Holds>, Without<Started>)>()
            .iter(world)
            .any(|msg| msg.author.request.as_ref().is_some_and(|id| id.0 == "bc"));
        assert_eq!(held, pending);
        let wait = json!({"agent":session.short(c)});
        let said = session.call(b, WAIT, "bc-wait", wait);
        assert!(
            said.contains("waiting for you"),
            "pending={pending}: {said}"
        );
    }
}

#[test]
fn a_late_report_cannot_consume_a_newer_or_unrelated_request() {
    let request = |to: &str, id: &str| Request {
        to: AgentId(to.into()),
        id: RequestId(id.into()),
    };
    let mut ledger = Awaiting(vec![
        request("a", "first"),
        request("b", "other"),
        request("a", "next"),
    ]);
    let first = Author::agent("a", Some(RequestId("first".into())));
    assert!(ledger.settle(&first));
    assert!(!ledger.settle(&first));
    assert!(!ledger.settle(&Author::agent("b", Some(RequestId("next".into())))));
    assert_eq!(ledger.0, [request("b", "other"), request("a", "next")]);
}

#[test]
fn a_message_names_the_wait_it_wakes() {
    let mut session = Session::scripted();
    let sender = session.task("sender");
    let receiver = session.task("receiver");
    session.advance();
    let wait = session.wait(receiver, sender);
    let args = json!({"agent": session.short(receiver), "text": "Check."});
    let sent = session.call(sender, MESSAGE, "check", args);
    assert!(sent.contains("it was waiting for you"), "{sent}");
    session.advance();
    assert!(session.app.world().get::<Awaits>(wait).is_none());
}

#[test]
fn a_report_wakes_the_loop_under_the_askers_effect() {
    let mut session = Session::scripted();
    let lead = session.task("lead");
    session.call(
        lead,
        TASK,
        "child",
        json!({"description":"child", "prompt":"Review."}),
    );
    let child = session.last_child(lead);
    session.answer(lead);
    let world = session.app.world_mut();
    assert!(matches!(
        world.get::<Lifecycle>(lead),
        Some(Lifecycle::WaitingOn(_))
    ));
    let expected = world.get::<EffectParent>(lead).map(|p| p.0);
    assert!(expected.is_some());
    let (tx, rx) = std::sync::mpsc::channel();
    world.insert_resource(Wake::new(move || {
        let _ = tx.send(());
    }));
    world
        .entity_mut(child)
        .insert(Lifecycle::Finished("Checked.".to_owned()));
    world.flush();
    let mut reports = world.query_filtered::<(&ForAgent, &Effect), With<Report>>();
    let report = reports.iter(world).find(|(of, _)| of.0 == lead);
    assert_eq!(report.and_then(|(_, effect)| effect.parent), expected);
    assert!(rx.try_recv().is_ok());
}
