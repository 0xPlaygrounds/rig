use super::*;
use rig_harness_test_support::{ToolOutputs, log_tool_outputs};

fn joined() -> (Session, Entity) {
    let mut s = Session::scripted();
    s.app
        .init_resource::<ToolOutputs>()
        .add_observer(log_tool_outputs);
    let args = json!({"description":"lead", "prompt":"Review.", "join":true});
    let said = s.call(s.parent, TASK, "join", args);
    assert!(said.is_empty(), "task answered before a report: {said}");
    let lead = s.last_child(s.parent);
    s.advance();
    (s, lead)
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
    let ask = json!({"agent":s.short(s.parent), "text":"Which case?"});
    assert!(s.call(lead, MESSAGE, "ask", ask).contains("Sent"));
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
    let args = json!({"description":"lead", "prompt":"Review.", "join":true});
    s.call(s.parent, TASK, "join", args);
    s.advance();
    assert!(
        result(&s).is_some_and(|text| text.contains("unavailable")),
        "{:?}",
        result(&s)
    );
    assert!(
        s.app
            .world()
            .get::<Awaiting>(s.parent)
            .is_some_and(|a| a.0.is_empty())
    );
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
    assert!(
        s.app
            .world()
            .get::<Awaiting>(s.parent)
            .is_some_and(|a| a.0.is_empty())
    );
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
        let args = json!({"description":"reviewer", "prompt":"Review.", "join":true});
        s.call(s.parent, TASK, "join", args);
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
    let world = s.app.world_mut();
    let join = world
        .query_filtered::<Entity, With<super::super::join::Join>>()
        .single(world);
    assert!(join.is_ok_and(|call| world.despawn(call)));
    s.answer(worker);
    assert_eq!(result(&s), None);
    assert_eq!(s.to(s.parent), [("join", DeliveryMode::Steer, "Waiting.")]);
    assert!(
        s.app
            .world()
            .get::<Awaiting>(s.parent)
            .is_some_and(|a| a.0.is_empty())
    );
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
    assert!(
        s.app
            .world()
            .get::<Awaiting>(s.parent)
            .is_some_and(|a| a.0.is_empty())
    );
}

#[test]
fn public_inputs_are_local_to_one_program_even_for_the_same_parent() {
    use crate::agent_picker::TeamFact;
    let mut s = Session::scripted();
    let parent = s.parent;
    let program = |world: &mut World| {
        let run = start_call(world, parent, ("look", "program"), json!({}))
            .unwrap_or(Entity::PLACEHOLDER);
        world.spawn(HoldOf(run));
        run
    };
    let first = program(s.app.world_mut());
    let other = program(s.app.world_mut());
    let invoke = |s: &mut Session, run: Entity, id: &str, inputs: Vec<&str>| {
        let args = json!({"description":"same title","prompt":"Review.","join":true,"public_inputs":inputs});
        let call =
            start_call(s.app.world_mut(), parent, (TASK, id), args).unwrap_or(Entity::PLACEHOLDER);
        s.app.world_mut().entity_mut(call).insert(ChildOf(run));
        s.passes(|_| false);
        call
    };
    invoke(&mut s, first, "source", vec![]);
    let source = s.last_child(parent);
    s.answer(source);
    let refused = invoke(&mut s, other, "different", vec!["source"]);
    assert!(
        s.app
            .world()
            .get::<Outcome>(refused)
            .is_some_and(|o| !o.tool_result().is_success())
    );
    assert_eq!(s.children(parent), [source]);
    invoke(&mut s, first, "consumer", vec!["source", "source"]);
    let consumer = s.last_child(parent);
    let w = s.app.world_mut();
    let mut links = w.query::<&TeamFact>();
    assert!(
        links
            .single(w)
            .is_ok_and(|edge| edge.to == source && edge.from == consumer)
    );
    w.despawn(source);
    w.flush();
    assert_eq!(links.iter(w).count(), 0);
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
    let ask = json!({"agent":s.short(recipient),"text":"Question."});
    s.call(worker, MESSAGE, "q", ask);
    s.advance();
    assert!(
        s.app
            .world()
            .get::<Awaiting>(recipient)
            .is_some_and(|a| a.0.len() == 1)
    );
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
    let args = json!({"description":"reviewer", "prompt":"Review.", "join":true});
    let response = s.call(s.parent, TASK, "join", args);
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
    let args = json!({"description":"reviewer", "prompt":"Review.", "join":true});
    s.call(s.parent, TASK, "join", args);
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
    assert!(
        s.app
            .world()
            .get::<Awaiting>(s.parent)
            .is_some_and(|a| a.0.len() == 1)
    );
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
        let args = json!({"description":"reviewer", "prompt":"Review.", "join":true});
        s.call(parent, TASK, "join", args);
        let child = s.last_child(parent);
        if sent {
            s.advance();
        }
        let world = s.app.world_mut();
        let join = world
            .query_filtered::<Entity, With<super::super::join::Join>>()
            .single(world);
        assert!(join.is_ok_and(|call| world.despawn(call)));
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
