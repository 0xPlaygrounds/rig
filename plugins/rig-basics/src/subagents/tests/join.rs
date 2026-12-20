use super::*;
use rig_harness_test_support::{ToolOutputs, log_tool_outputs};

fn joined() -> (Session, Entity) {
    let mut s = Session::scripted();
    s.app
        .init_resource::<ToolOutputs>()
        .add_observer(log_tool_outputs);
    let said = s.call(s.parent, TASK, "join", join_args("lead"));
    assert!(said.is_empty(), "task answered before a report: {said}");
    let lead = s.last_child(s.parent);
    s.advance();
    (s, lead)
}

fn join_args(description: &str) -> serde_json::Value {
    json!({"description": description, "prompt": "Review.", "join": true})
}

fn despawn_join(s: &mut Session) {
    let world = s.app.world_mut();
    let join = world
        .query_filtered::<Entity, With<super::super::join::Join>>()
        .single(world);
    assert!(join.is_ok_and(|call| world.despawn(call)));
}

fn result(s: &Session) -> Option<&str> {
    s.app
        .world()
        .resource::<ToolOutputs>()
        .0
        .get("join")
        .map(String::as_str)
}

#[test]
fn waits_and_joins_are_foreground_before_gate() {
    let mut s = Session::silent();
    let hold = |calls: Query<Entity, (With<ToolRequest>, Added<Admitted>)>,
                mut commands: Commands| {
        for call in &calls {
            commands.spawn(HoldOf(call));
        }
    };
    s.app.add_systems(AgentPass, hold.in_set(Stage::Gate));
    for (name, args, foreground) in [
        (WAIT, json!({"agent":"peer"}), true),
        (TASK, join_args("joined"), true),
        (TASK, json!({"description":"other", "prompt":"Go."}), false),
    ] {
        let world = s.app.world_mut();
        let call = start_call(world, s.parent, (name, name), args).unwrap_or(Entity::PLACEHOLDER);
        world.run_schedule(AgentPass);
        assert!(world.get::<Holds>(call).is_some());
        assert!(world.get::<Started>(call).is_none());
        assert_eq!(world.get::<Foreground>(call).is_some(), foreground);
    }
}

fn slow_session(store: &MemoryStore, model: &Model<MockScript, MockRuntime>) -> Session {
    Session::with(store, Some(model), |app| {
        app.add_plugins(NudgePlugin {
            after: std::time::Duration::ZERO,
        })
        .init_resource::<SlowCalls>()
        .init_resource::<ToolOutputs>()
        .add_observer(log_tool_outputs)
        .add_open_tool("slow", "Slow.", read_only(), slow);
    })
}

#[test]
fn quitting_with_an_idle_detached_worker_preserves_only_the_stop_note() {
    let store = MemoryStore::default();
    let model = Model::from_stream_turns([calls("child", "slow", json!({})), reply("WAITING")]);
    let mut s = slow_session(&store, &model);
    s.commit_user("Review.");
    s.call(s.parent, TASK, "join", join_args("worker"));
    let worker = s.last_child(s.parent);
    s.until(|world| model.request_count() == 2 && world.get::<ActiveTurn>(worker).is_none());
    assert_eq!(s.awaiting_len(s.parent), 1);
    s.quit();
    drop(s);

    let restored = Session::new(&store, None);
    let reports = restored.to(restored.parent);
    assert!(
        matches!(reports.as_slice(), [("join", DeliveryMode::Inform, text)] if text.starts_with("Stopped:")),
        "{reports:?}"
    );
    assert_eq!(restored.awaiting_len(restored.parent), 0);
}

#[test]
fn a_join_waits_for_the_workers_detached_result_not_the_roots() {
    use rig_core::error::{ErrorKind, ErrorReport};

    for end in [
        "complete",
        "stop",
        "cancel",
        "take",
        "supersede",
        "during",
        "held",
    ] {
        let root = Model::from_stream_turns([
            calls("root", "slow", json!({})),
            reply("Other work."),
            reply("Noted."),
        ]);
        let mut s = slow_session(&MemoryStore::default(), &root);
        let parent = s.parent;
        s.app
            .world_mut()
            .trigger(Deliver::new(parent, "go", DeliveryMode::Steer));
        s.until(|world| root.request_count() == 2 && world.get::<ActiveTurn>(parent).is_none());
        s.call(parent, TASK, "join", join_args("worker"));
        let worker = s.last_child(parent);
        let model = Model::from_stream_turns([
            calls("child", "slow", json!({})),
            reply("WAITING"),
            reply("Reviewed."),
        ]);
        s.answer_by(worker, &model);
        if end == "during" {
            // The worker's provisional answer is in review when cancellation arrives.
            s.app
                .add_observer(|added: On<Add<TurnOutcome>>, mut commands: Commands| {
                    commands.spawn(HoldOf(added.entity));
                });
            s.until(|world| {
                world
                    .get::<ActiveTurn>(worker)
                    .is_some_and(|turn| world.get::<Holds>(turn.turn()).is_some())
            });
        } else {
            s.until(|world| {
                model.request_count() == 2 && world.get::<ActiveTurn>(worker).is_none()
            });
        }
        let world = s.app.world();
        let calls = &world.resource::<SlowCalls>().0;
        assert_eq!(calls.len(), 2);
        let root_call = calls.first().copied().unwrap_or(Entity::PLACEHOLDER);
        let call = calls.last().copied().unwrap_or(Entity::PLACEHOLDER);
        assert!(
            world
                .get::<Detached>(call)
                .is_some_and(|d| d.agent() == worker)
        );
        assert_eq!(world.get::<Lifecycle>(worker), Some(&Lifecycle::Working));
        assert_eq!(s.awaiting_len(parent), 1);
        assert!(s.to(parent).iter().all(|(request, ..)| request.is_empty()));
        assert_eq!(result(&s), None);

        if end == "held" {
            s.app.add_observer(
                |result: On<Add<rig_ecs::turn::BackgroundResult>>, mut commands: Commands| {
                    commands.spawn(HoldOf(result.entity));
                },
            );
        } else if end == "take" {
            let take = |mut results: Query<
                &mut Decision,
                (With<rig_ecs::turn::BackgroundResult>, ReadyToStart),
            >| {
                for mut decision in &mut results {
                    decision.decide(Decider::plugin("consumer"), Outcome::custom(json!(null)));
                }
            };
            s.app.add_systems(AgentPass, take.in_set(Stage::Gate));
        } else if end == "supersede" {
            let replace = |results: Query<
                (Entity, &ForAgent),
                (With<rig_ecs::turn::BackgroundResult>, ReadyToStart),
            >,
                           mut commands: Commands| {
                for (result, agent) in &results {
                    let next = commands
                        .spawn((
                            Incoming::new("Handled.", DeliveryMode::Inform),
                            ForAgent(agent.0),
                        ))
                        .id();
                    commands.entity(result).insert(SupersededBy(next));
                }
            };
            s.app.add_systems(AgentPass, replace.in_set(Stage::Gate));
        }
        let world = s.app.world_mut();
        if end == "stop" {
            world.trigger(StopTurn::new(worker));
        } else {
            let outcome = if matches!(end, "cancel" | "during") {
                Outcome(Err(ErrorReport::new(ErrorKind::Cancelled, "cancelled")))
            } else {
                answered("evidence".into())
            };
            world.entity_mut(call).insert(outcome);
        }
        if end == "held" {
            s.advance();
            assert_eq!(result(&s), None);
            s.app.world_mut().trigger(StopTurn::new(worker));
            s.advance();
            assert!(result(&s).is_some(), "stop must not wait on a held result");
        }
        if end == "during" {
            s.advance();
            s.release::<TurnOutcome>(worker);
        }
        s.until(|world| world.resource::<ToolOutputs>().0.contains_key("join"));
        s.advance();
        let reports: Vec<_> = s
            .to(parent)
            .into_iter()
            .filter(|(id, ..)| *id == "join")
            .collect();
        if end == "complete" {
            assert_eq!(reports, [("join", DeliveryMode::Steer, "Reviewed.")]);
            assert_eq!(result(&s), Some("Reviewed."));
            assert!(format!("{:?}", model.requests().last()).contains("evidence"));
        } else {
            assert!(
                matches!(reports.as_slice(), [(_, DeliveryMode::Inform, text)] if text.starts_with("Stopped:")),
                "{end}: {reports:?}"
            );
            assert_eq!(model.request_count(), 2);
            assert_eq!(root.request_count(), 2);
        }
        assert_eq!(s.awaiting_len(parent), 0);
        assert!(s.app.world().get::<Detached>(root_call).is_some());
        assert!(s.app.world().get::<Lifecycle>(parent).is_none());
    }
}

#[test]
fn joining_requires_a_report_not_a_question_or_a_turn_end() {
    let (mut s, lead) = joined();
    // A busy parent could normally answer at its next step. The joined
    // task blocks that step even while the worker's question is pending.
    s.app.world_mut().trigger(Deliver::new(
        s.parent,
        "Review the results.",
        DeliveryMode::Steer,
    ));
    s.advance();
    assert!(s.app.world().get::<ActiveTurn>(s.parent).is_some());
    assert!(s.msg(lead, s.parent, "ask", "Which case?").contains("Sent"));
    let world = s.app.world_mut();
    let mut pending = world.query_filtered::<(&Incoming, &ForAgent), Without<Outcome>>();
    assert!(
        pending
            .iter(world)
            .any(|(message, of)| { of.0 == s.parent && message.text() == "Which case?" })
    );
    let wait = json!({"agent":s.short(s.parent)});
    let refusal = s.call(lead, WAIT, "back", wait);
    assert!(refusal.contains("waiting for you"), "{refusal}");
    s.call(
        lead,
        TASK,
        "nested",
        json!({"description":"nested","prompt":"Check."}),
    );
    let nested = s.last_child(lead);
    s.answer(lead);
    assert!(matches!(
        s.app.world().get::<Lifecycle>(lead),
        Some(Lifecycle::WaitingOn(_))
    ));
    assert_eq!(result(&s), None);
    s.answer(nested);
    s.answer(lead);
    assert_eq!(result(&s), Some("Waiting."));
}

#[test]
fn joined_result_respects_report_gates() {
    for take in [false, true] {
        let (mut s, lead) = joined();
        let gate = move |mut messages: Query<
            (&mut Incoming, &mut Decision),
            (With<Report>, ReadyToStart),
        >| {
            for (mut message, mut decision) in &mut messages {
                if take {
                    decision.decide(Decider::plugin("consumer"), Outcome::custom(json!(null)));
                } else {
                    *message.text_mut() = "edited".into();
                    message.parts.push(MessagePart::Text("appendix".into()));
                }
            }
        };
        s.app.add_systems(AgentPass, gate.in_set(Stage::Gate));
        s.answer(lead);
        if take {
            assert!(
                result(&s)
                    .is_some_and(|text| text.contains("unavailable") && !text.contains("Waiting.")),
                "{:?}",
                result(&s)
            );
        } else {
            assert_eq!(result(&s), Some("edited\nappendix"));
        }
    }
}

#[test]
fn a_non_waking_brief_cannot_orphan_the_join() {
    let mut s = Session::scripted();
    let gate = |mut briefs: Query<&mut Incoming, (ReadyToStart, Without<Report>)>| {
        for mut brief in &mut briefs {
            brief.mode = DeliveryMode::Inform;
        }
    };
    s.app
        .init_resource::<ToolOutputs>()
        .add_observer(log_tool_outputs)
        .add_systems(AgentPass, gate.in_set(Stage::Gate));
    s.call(s.parent, TASK, "join", join_args("lead"));
    s.advance();
    assert!(
        result(&s).is_some_and(|text| text.contains("unavailable")),
        "{:?}",
        result(&s)
    );
    assert_eq!(s.awaiting_len(s.parent), 0);
}

#[test]
fn changed_correlation_cannot_strand_the_original_debt() {
    let (mut s, lead) = joined();
    let gate = |mut messages: Query<&mut Incoming, (With<Report>, ReadyToStart)>| {
        for mut message in &mut messages {
            message.author.request = None;
        }
    };
    s.app.add_systems(AgentPass, gate.in_set(Stage::Gate));
    s.answer(lead);
    assert!(result(&s).is_some_and(|text| text.contains("unavailable")));
    assert_eq!(s.awaiting_len(s.parent), 0);
}

#[test]
fn joined_report_waits_for_spawn_review_in_either_order() {
    for early in [false, true] {
        let mut s = Session::scripted();
        let hold = |requests: Query<Entity, (Added<Outcome>, With<SpawnSubagent>)>,
                    mut commands: Commands| {
            for request in &requests {
                commands.spawn(HoldOf(request));
            }
        };
        s.app
            .init_resource::<ToolOutputs>()
            .add_observer(log_tool_outputs)
            .add_systems(AgentPass, hold.in_set(Stage::Review));
        s.call(s.parent, TASK, "join", join_args("reviewer"));
        let worker = s.last_child(s.parent);
        s.advance();
        if early {
            s.answer(worker);
        }
        assert!(result(&s).is_none());
        s.release::<SpawnSubagent>(s.parent);
        s.advance();
        if !early {
            assert!(result(&s).is_none());
            s.answer(worker);
        }
        assert_eq!(result(&s), Some("Waiting."));
    }
}

#[test]
fn ending_the_call_does_not_lose_the_parents_report() {
    let (mut s, worker) = joined();
    despawn_join(&mut s);
    s.answer(worker);
    assert_eq!(result(&s), None);
    assert_eq!(s.to(s.parent), [("join", DeliveryMode::Steer, "Waiting.")]);
    assert_eq!(s.awaiting_len(s.parent), 0);
}

#[test]
fn an_unrecognized_report_cannot_answer_a_join() {
    let (mut s, worker) = joined();
    let world = s.app.world_mut();
    let id = world.get::<AgentId>(worker).cloned().unwrap_or_default();
    let author = Author::agent(id, Some(RequestId("unrelated".into())));
    world.spawn((
        Incoming::new("wrong", DeliveryMode::Inform).with_author(author),
        ForAgent(s.parent),
        Report,
    ));
    s.advance();
    assert_eq!(result(&s), None);
    s.answer(worker);
    assert_eq!(result(&s), Some("Waiting."));
}

#[test]
fn retirement_while_joined_cannot_leave_the_asker_in_debt() {
    let (mut s, worker) = joined();
    s.app.world_mut().trigger(Retire { entity: worker });
    s.advance();
    assert!(
        result(&s).is_some_and(|text| text.contains("gone")),
        "{:?}",
        result(&s)
    );
    assert_eq!(s.awaiting_len(s.parent), 0);
}

#[test]
fn a_question_with_a_request_id_is_not_a_joined_report() {
    let (mut s, worker) = joined();
    let recipient = s.parent;
    s.app.add_systems(
        AgentPass,
        (move |mut letters: Query<(&mut Incoming, &ForAgent), (ReadyToStart, Without<Report>)>| {
            for (mut letter, of) in &mut letters {
                if of.0 == recipient {
                    letter.author.request = Some(RequestId("join".into()));
                }
            }
        })
        .in_set(Stage::Gate),
    );
    s.msg(worker, recipient, "q", "Question.");
    s.advance();
    assert_eq!(s.awaiting_len(recipient), 1);
    s.answer(worker);
    assert_eq!(result(&s), Some("Waiting."));
}

#[test]
fn a_joined_spawn_cannot_be_reassigned_before_start() {
    let mut s = Session::scripted();
    let other = s.task("other");
    let reassign = move |calls: Query<Entity, (With<SpawnSubagent>, Added<Admitted>)>,
                         mut commands: Commands| {
        for call in &calls {
            commands.entity(call).insert(ForAgent(other));
        }
    };
    s.app
        .add_systems(AgentPass, reassign.in_set(Stage::Prepare));
    let response = s.call(s.parent, TASK, "join", join_args("reviewer"));
    assert!(response.contains("parent"), "{response}");
    assert!(s.children(other).is_empty());
}

#[test]
fn an_unrelated_answer_cannot_complete_a_join_before_the_brief() {
    let mut s = Session::scripted();
    s.app
        .init_resource::<ToolOutputs>()
        .add_observer(log_tool_outputs);
    let gate = |mut mail: Query<(Entity, &mut Incoming), ReadyToStart>, mut cmds: Commands| {
        for (id, mut msg) in &mut mail {
            if msg.mode == DeliveryMode::Queue && msg.author.from.is_some() {
                msg.mode = DeliveryMode::Inform;
                cmds.spawn(HoldOf(id));
            }
        }
    };
    s.app.add_systems(AgentPass, gate.in_set(Stage::Gate));
    s.call(s.parent, TASK, "join", join_args("reviewer"));
    let worker = s.last_child(s.parent);
    s.advance();
    let world = s.app.world_mut();
    assert!(world.get::<ActiveTurn>(worker).is_none());
    world.trigger(Deliver::new(
        worker,
        "Separate question",
        DeliveryMode::Steer,
    ));
    s.advance();
    s.answer(worker);
    assert_eq!(result(&s), None);
    assert_eq!(s.awaiting_len(s.parent), 1);
}

#[test]
fn losing_a_brief_after_program_exit_releases_a_parked_parent() {
    for sent in [false, true] {
        let mut s = Session::scripted();
        let parent = s.task("parent");
        s.advance();
        let intercept = |mut messages: Query<(Entity, &Incoming, &mut Decision), ReadyToStart>,
                         answer: Res<AnswerInPlace>,
                         mut commands: Commands| {
            for (id, msg, mut decision) in &mut messages {
                if msg.mode == DeliveryMode::Queue && msg.author.from.is_some() {
                    if answer.0.is_none() {
                        commands.spawn(HoldOf(id));
                    } else {
                        decision
                            .decide(Decider::plugin("interceptor"), Outcome::custom(json!(null)));
                    }
                }
            }
        };
        s.app.add_systems(AgentPass, intercept.in_set(Stage::Gate));
        s.call(parent, TASK, "join", join_args("reviewer"));
        let child = s.last_child(parent);
        if sent {
            s.advance();
        }
        despawn_join(&mut s);
        if !sent {
            s.advance();
        }
        s.answer(parent);
        assert_eq!(
            s.app.world().get::<Lifecycle>(parent),
            Some(&Lifecycle::WaitingOn(child))
        );
        s.release::<Incoming>(child);
        s.advance();
        assert!(matches!(
            s.to(s.parent).as_slice(),
            [("parent", DeliveryMode::Inform, _)]
        ));
    }
}
