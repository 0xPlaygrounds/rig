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
        // `a` reads `c`'s request before deciding to wait on `b`; otherwise `c`'s
        // unread steering message in `a`'s inbox would answer `wait(a, b)` at once.
        let world = session.app.world_mut();
        let read_ca: Vec<Entity> = world
            .query_filtered::<(Entity, &Incoming, &ForAgent), (With<Started>, Without<Outcome>)>()
            .iter(world)
            .filter(|(_, msg, of)| {
                of.0 == a && msg.author.request.as_ref().is_some_and(|id| id.0 == "ca")
            })
            .map(|(entity, ..)| entity)
            .collect();
        for entity in read_ca {
            world
                .entity_mut(entity)
                .insert(Outcome::custom(json!(null)));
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

/// Captures the rendered tool output when `call` gets its [`Outcome`].
fn watch_outcome(session: &mut Session, call: Entity) -> Arc<Mutex<Option<String>>> {
    let captured = Arc::new(Mutex::new(None));
    let slot = Arc::clone(&captured);
    session.app.world_mut().entity_mut(call).observe(
        move |added: On<Add<Outcome>>, results: Query<&Outcome>| {
            if let Ok(outcome) = results.get(added.entity)
                && let Ok(mut guard) = slot.lock()
            {
                *guard = Some(outcome.tool_result().output().render());
            }
        },
    );
    captured
}

fn outcome_of(slot: &Arc<Mutex<Option<String>>>) -> Option<String> {
    slot.lock().ok().and_then(|guard| guard.clone())
}

fn start_parent_turn(session: &mut Session) {
    let parent = session.parent;
    session
        .app
        .world_mut()
        .trigger(Deliver::new(parent, "go", DeliveryMode::Steer));
    session.advance();
    assert!(session.app.world().get::<ActiveTurn>(parent).is_some());
}

#[test]
fn sibling_report_releases_wait_without_settling_awaited_target() {
    let mut session = Session::scripted();
    start_parent_turn(&mut session);
    let x = session.task("arm-x");
    let y = session.task("arm-y");
    session.advance();
    let x_short = session.short(x);
    let y_short = session.short(y);

    let wait = session.wait(session.parent, x);
    let output = watch_outcome(&mut session, wait);

    session.answer(y);

    assert!(session.app.world().get::<Awaits>(wait).is_none());
    let text = outcome_of(&output).unwrap_or_default();
    assert!(
        text.contains(&y_short) && text.contains(&format!("while you waited on `{x_short}`")),
        "unexpected wait output: {text}"
    );
    assert!(session.app.world().get::<ActiveTurn>(x).is_some());
    let x_id = session.app.world().get::<AgentId>(x).cloned();
    let open: Vec<_> = session
        .app
        .world()
        .get::<Awaiting>(session.parent)
        .into_iter()
        .flat_map(|a| a.0.iter().map(|r| r.to.clone()))
        .collect();
    assert_eq!(open, x_id.into_iter().collect::<Vec<_>>());

    session.answer(x);
    let open_after = session
        .app
        .world()
        .get::<Awaiting>(session.parent)
        .map_or(0, |a| a.0.len());
    assert_eq!(open_after, 0);
}

#[test]
fn sibling_message_question_releases_wait() {
    let mut session = Session::scripted();
    start_parent_turn(&mut session);
    let x = session.task("arm-x");
    let y = session.task("arm-y");
    session.advance();
    let x_short = session.short(x);
    let y_short = session.short(y);

    let wait = session.wait(session.parent, x);
    let output = watch_outcome(&mut session, wait);

    let ask = json!({"agent": session.short(session.parent), "text": "Need a decision?"});
    let sent = session.call(y, MESSAGE, "q1", ask);
    assert!(sent.contains("Sent to"), "{sent}");
    session.advance();

    assert!(session.app.world().get::<Awaits>(wait).is_none());
    let text = outcome_of(&output).unwrap_or_default();
    assert!(
        text.contains(&y_short) && text.contains(&format!("while you waited on `{x_short}`")),
        "unexpected wait output: {text}"
    );
    assert!(session.app.world().get::<ActiveTurn>(x).is_some());
}

#[test]
fn user_steer_releases_wait_without_stopping_subagents() {
    let mut session = Session::scripted();
    start_parent_turn(&mut session);
    let x = session.task("arm-x");
    session.advance();
    let x_short = session.short(x);

    let wait = session.wait(session.parent, x);
    let output = watch_outcome(&mut session, wait);

    let parent = session.parent;
    session
        .app
        .world_mut()
        .trigger(Deliver::new(parent, "pivot", DeliveryMode::Steer));
    session.advance();

    assert!(session.app.world().get::<Awaits>(wait).is_none());
    let text = outcome_of(&output).unwrap_or_default();
    assert!(
        text.contains("The user sent you a message")
            && text.contains(&format!("while you waited on `{x_short}`")),
        "unexpected wait output: {text}"
    );
    assert!(session.app.world().get::<ActiveTurn>(x).is_some());
    assert_eq!(
        session
            .app
            .world()
            .get::<Awaiting>(parent)
            .map_or(0, |a| a.0.len()),
        1
    );
}

#[test]
fn queue_inform_and_gated_steer_do_not_release_wait() {
    let mut session = Session::scripted();
    let refuse_blocked = |mut incoming: Query<(&Incoming, &mut Decision), ReadyToStart>| {
        for (msg, mut decision) in &mut incoming {
            if msg.text() == "blocked" {
                decision.decide(Decider::plugin("gate"), Outcome::refused("blocked"));
            }
        }
    };
    session
        .app
        .add_systems(AgentPass, refuse_blocked.in_set(Stage::Gate));
    start_parent_turn(&mut session);
    let x = session.task("arm-x");
    let y = session.task("arm-y");
    session.advance();

    let wait = session.wait(session.parent, x);
    let output = watch_outcome(&mut session, wait);
    let parent = session.parent;

    // Tab-queued user message must not interrupt wait.
    session
        .app
        .world_mut()
        .trigger(Deliver::new(parent, "later", DeliveryMode::Queue));
    // Passive Inform note must not interrupt wait.
    session
        .app
        .world_mut()
        .trigger(Deliver::new(parent, "fyi", DeliveryMode::Inform));
    // Gated/refused Steer message (never Started) must not interrupt wait.
    session
        .app
        .world_mut()
        .trigger(Deliver::new(parent, "blocked", DeliveryMode::Steer));
    // Stopping an unrelated sibling sends an Inform report that must not interrupt wait(x).
    session.app.world_mut().trigger(StopTurn::new(y));
    session.advance();

    assert!(session.app.world().get::<Awaits>(wait).is_some());
    assert!(outcome_of(&output).is_none());

    // Stopping the awaited target itself still releases the wait so the caller is not stranded.
    session.app.world_mut().trigger(StopTurn::new(x));
    session.advance();
    assert!(session.app.world().get::<Awaits>(wait).is_none());
    assert!(outcome_of(&output).is_some());
}

#[test]
fn accepted_steer_in_inbox_answers_wait_immediately() {
    let mut session = Session::scripted();
    start_parent_turn(&mut session);
    let x = session.task("arm-x");
    let y = session.task("arm-y");
    session.advance();
    let x_short = session.short(x);
    let y_short = session.short(y);

    // y finishes first so its Steer report is already accepted in parent's inbox.
    session.answer(y);

    // Target's own accepted message still takes precedence and answers wait(y) directly.
    let target_res = session.call(session.parent, WAIT, "w-target", json!({"agent": y_short}));
    assert!(
        target_res.contains("sent you a message"),
        "target's own accepted message should still answer wait(y): {target_res}"
    );

    // Calling wait on busy x returns immediately because y's accepted Steer waits in inbox.
    let res = session.call(session.parent, WAIT, "w-x", json!({"agent": x_short}));
    assert!(
        res.contains(&y_short) && res.contains(&format!("while you waited on `{x_short}`")),
        "unexpected wait(x) output: {res}"
    );
    let mut open_waits = session.app.world_mut().query::<&Awaits>();
    assert_eq!(open_waits.iter(session.app.world()).count(), 0);

    // Calling wait on an idle target with nothing coming is still refused even with Steer in inbox.
    let mut idle_session = Session::scripted();
    let child = idle_session.task("worker");
    idle_session.advance();
    idle_session
        .app
        .world_mut()
        .trigger(Deliver::new(child, "heads up", DeliveryMode::Steer));
    idle_session.advance();
    let refused = idle_session.call(
        child,
        WAIT,
        "w-idle-parent",
        json!({"agent": idle_session.short(idle_session.parent)}),
    );
    assert!(
        refused.contains("is idle"),
        "expected idle refusal: {refused}"
    );

    // A plugin Steer message (author.from == None) also wakes wait cleanly.
    let mut plugin_session = Session::scripted();
    start_parent_turn(&mut plugin_session);
    let px = plugin_session.task("arm-px");
    plugin_session.advance();
    let px_short = plugin_session.short(px);
    let w_plugin = plugin_session.wait(plugin_session.parent, px);
    let out_plugin = watch_outcome(&mut plugin_session, w_plugin);
    let p_parent = plugin_session.parent;
    plugin_session.app.world_mut().trigger(
        Deliver::new(p_parent, "watch fired", DeliveryMode::Steer)
            .with_author(Author::plugin("watch")),
    );
    plugin_session.advance();
    assert!(plugin_session.app.world().get::<Awaits>(w_plugin).is_none());
    let plugin_text = outcome_of(&out_plugin).unwrap_or_default();
    assert!(
        plugin_text.contains("A message arrived")
            && plugin_text.contains(&format!("while you waited on `{px_short}`")),
        "unexpected plugin steer wait output: {plugin_text}"
    );
}

#[test]
fn parallel_waits_both_release_when_one_target_reports() {
    let mut session = Session::scripted();
    start_parent_turn(&mut session);
    let x = session.task("arm-x");
    let y = session.task("arm-y");
    session.advance();
    let x_short = session.short(x);
    let y_short = session.short(y);

    let w_x = session.wait(session.parent, x);
    let out_x = watch_outcome(&mut session, w_x);

    // Start a second parallel wait on y in the same turn.
    let world = session.app.world_mut();
    let turn = world
        .get::<ActiveTurn>(session.parent)
        .map(ActiveTurn::turn);
    let w_y = start_call(
        world,
        session.parent,
        (WAIT, "wait-y"),
        json!({"agent": y_short}),
    )
    .unwrap_or(Entity::PLACEHOLDER);
    world
        .entity_mut(w_y)
        .insert(CallOf(turn.unwrap_or(Entity::PLACEHOLDER)));
    session.passes(|world| world.get::<Awaits>(w_y).is_some());
    assert!(session.app.world().get::<Awaits>(w_y).is_some());
    let out_y = watch_outcome(&mut session, w_y);

    session.answer(y);

    assert!(session.app.world().get::<Awaits>(w_x).is_none());
    assert!(session.app.world().get::<Awaits>(w_y).is_none());
    let text_x = outcome_of(&out_x).unwrap_or_default();
    let text_y = outcome_of(&out_y).unwrap_or_default();
    assert!(
        text_y.contains(&format!("`{y_short}` sent you a message; it follows.")),
        "unexpected wait(y) output: {text_y}"
    );
    assert!(
        text_x.contains(&y_short) && text_x.contains(&format!("while you waited on `{x_short}`")),
        "unexpected wait(x) output: {text_x}"
    );
}

#[test]
fn two_simultaneous_steers_release_wait_once() {
    let mut session = Session::scripted();
    start_parent_turn(&mut session);
    let x = session.task("arm-x");
    session.advance();
    let x_short = session.short(x);

    let wait = session.wait(session.parent, x);
    let output = watch_outcome(&mut session, wait);
    let parent = session.parent;

    // Deliver two Steer messages in the same pass before advancing.
    session
        .app
        .world_mut()
        .trigger(Deliver::new(parent, "first", DeliveryMode::Steer));
    session.app.world_mut().trigger(
        Deliver::new(parent, "second", DeliveryMode::Steer).with_author(Author::plugin("watch")),
    );
    session.advance();

    assert!(session.app.world().get::<Awaits>(wait).is_none());
    let text = outcome_of(&output).unwrap_or_default();
    assert!(
        text.contains(&format!("while you waited on `{x_short}`")),
        "unexpected wait output: {text}"
    );
    let mut open_waits = session.app.world_mut().query::<&Awaits>();
    assert_eq!(open_waits.iter(session.app.world()).count(), 0);
}

#[test]
fn unrelated_steer_does_not_release_joined_task() {
    let mut session = Session::scripted();
    start_parent_turn(&mut session);
    let parent = session.parent;
    let world = session.app.world_mut();
    let turn = world.get::<ActiveTurn>(parent).map(ActiveTurn::turn);
    let joined = start_call(
        world,
        parent,
        (TASK, "joined"),
        json!({"description": "joined", "prompt": "Work.", "join": true}),
    )
    .unwrap_or(Entity::PLACEHOLDER);
    world
        .entity_mut(joined)
        .insert(CallOf(turn.unwrap_or(Entity::PLACEHOLDER)));
    session.passes(|world| world.get::<Awaits>(joined).is_some());
    assert!(session.app.world().get::<Awaits>(joined).is_some());
    let output = watch_outcome(&mut session, joined);

    // An unrelated user Steer must not abort a joined task call.
    session
        .app
        .world_mut()
        .trigger(Deliver::new(parent, "unrelated steer", DeliveryMode::Steer));
    session.advance();

    assert!(session.app.world().get::<Awaits>(joined).is_some());
    assert!(outcome_of(&output).is_none());
}
