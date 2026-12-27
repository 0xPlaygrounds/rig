use super::*;
use crate::agent::{Agent, StopReached};
use crate::tasks::Draining;
use crate::tools::{Keyed, ToolDef};
use crate::turn::BackgroundResult;

#[test]
fn receipt_does_not_detach_the_next_two_reads() {
    use bevy_time::TimeUpdateStrategy::ManualDuration;

    let call = |id: &str, name: &str| {
        vec![
            MockStreamEvent::tool_call(id, name, serde_json::json!({})),
            MockStreamEvent::final_response_with_default_usage(),
        ]
    };
    let model = Model::from_stream_turns([
        call("s", "shell"),
        call("a", "read"),
        call("b", "read"),
        text_turn("done"),
    ]);
    let mut h = need!(with_patience(&model, Some(Duration::from_secs(15))));
    h.app.insert_resource(ManualDuration(Duration::ZERO));
    for name in ["shell", "read"] {
        h.app
            .add_open_tool(name, name, ToolOptions::default(), step_tool);
    }
    h.start_first("run shell");
    h.deliver("also read both files", DeliveryMode::Steer);
    h.run_until_started(2);
    let shell = need!(h.started_entity(0));
    assert!(h.app.world().get::<Detached>(shell).is_some());

    // Let the shell report at 0 ms. If read A got a receipt, let its result
    // arrive during B too, so a regression exhibits both links of the chain.
    h.finish_started(0, "shell result");
    h.app.update();
    let a = need!(h.started_entity(1));
    let first = h.app.world().get::<Detached>(a).is_some();
    if first {
        h.run_until_started(3);
    }
    h.finish_started(1, "file A");
    h.run_until_started(3);
    h.app
        .insert_resource(ManualDuration(Duration::from_millis(1)));
    h.app.update();
    let b = need!(h.started_entity(2));
    let second = h.app.world().get::<Detached>(b).is_some();
    assert_eq!([first, second], [false, false]);
    h.finish_started(2, "file B");
    h.run_until_ended();
    assert_eq!(h.saved_text("a").as_deref(), Some("file A"));
    assert_eq!(h.saved_text("b").as_deref(), Some("file B"));
    assert_eq!(h.count_user_text("shell result"), 1);
    assert_eq!(model.request_count(), 4);
}

#[test]
fn detached_images_reach_vision_as_images() {
    check_images(true);
}

#[test]
fn detached_images_reach_text_only_as_labels() {
    check_images(false);
}

fn check_images(vision: bool) {
    use crate::inbox::MessageRecord;
    use crate::model::Connection;
    use crate::session_log::ConversationChanged;
    use rig_core::conversation::Change;
    use rig_core::message::ImageMediaType;
    use rig_core::tool::ToolOutput;

    let data = "QUJD".repeat(4096);
    for mixed in [true, false] {
        let model = Model::from_stream_turns([
            step_turn(&["picture"]),
            step_turn(&["other"]),
            text_turn("done"),
        ]);
        let mut h = need!(TurnHarness::new(&model));
        h.app
            .init_resource::<RecordedEffects>()
            .add_systems(Last, capture_recorded);
        let mut connection = need!(h.app.world_mut().get_mut::<Connection>(h.agent));
        Arc::make_mut(&mut connection.spec).input.image = vision;
        h.start_first("get picture");
        h.deliver("keep going", DeliveryMode::Steer);
        h.run_until_started(2);
        let image = ToolResultContent::image_base64(data.clone(), Some(ImageMediaType::PNG), None);
        let mut parts = vec![image];
        if mixed {
            parts.insert(0, ToolResultContent::text("    before  "));
            parts.push(ToolResultContent::json(serde_json::json!({"after":1})));
        }
        let output = need!(ToolOutput::content(parts).ok());
        h.decide_unsettled("picture", "step", ToolResult::success(output));
        h.app.update();
        let changes = h.app.world().resource::<Messages<ConversationChanged>>();
        let author = Author::rig().titled("step");
        let report = need!(changes.get_cursor().read(changes).find_map(|event| {
            let Change::Aside {
                aside: Some(aside), ..
            } = &event.change.change
            else {
                return None;
            };
            aside
                .read::<Incoming>("rig.inbox")
                .filter(|msg| msg.author == author)
        }));
        assert!(report.literal && report.text().contains("Background call"));
        assert!(
            !report.joined_text().contains(&data),
            "payload in saved inbox text"
        );
        h.finish_started(1, "other done");
        h.app.update();
        let changes = h.app.world().resource::<Messages<ConversationChanged>>();
        let mut reports = changes.get_cursor();
        let mut reports = reports.read(changes).filter_map(|event| {
            let Change::Push { entries } = &event.change.change else {
                return None;
            };
            let entry = entries
                .iter()
                .find(|e| e.author.as_ref() == Some(&author))?;
            let Message::User { content } = entry.message.as_ref() else {
                return None;
            };
            Some(content.clone())
        });
        let saved = need!(reports.next());
        assert!(reports.next().is_none());
        let notices = h.app.world().resource::<Messages<crate::Notice>>();
        assert_eq!(
            notices
                .get_cursor()
                .read(notices)
                .any(|n| n.text.contains("does not read images")),
            !vision
        );
        h.run_until_ended();
        let messages = &h.app.world().resource::<RecordedEffects>().0;
        let record = need!(
            messages
                .iter()
                .filter_map(|r| MessageRecord::read(&r.kind))
                .find(|r| r.author == author)
        );
        assert!(!record.text.contains(&data));
        let requests = model.requests();
        let request = need!(requests.get(2));
        assert!(user_texts_in(request).iter().all(|s| !s.contains(&data)));
        // A wire may join adjacent user entries, including the tool results.
        assert!(matches!(request.chat_history.last().map(AsRef::as_ref),
            Some(Message::User { content }) if content.ends_with(&saved)));
        let body = need!(saved.get(1..));
        let expected = if vision {
            UserContent::image_base64(data.clone(), Some(ImageMediaType::PNG), None)
        } else {
            UserContent::text("[image]")
        };
        if mixed {
            assert!(
                body == [
                    UserContent::text("    before  "),
                    expected,
                    UserContent::text(r#"{"after":1}"#)
                ]
            );
        } else {
            assert!(body == [expected]);
        }
    }
}

/// A held call is left behind like any other: the turn goes on with a
/// receipt for it, and whoever holds it still decides it.
#[test]
fn a_held_call_is_left_behind_like_any_other() {
    let model = Model::from_stream_turns([
        step_turn(&["a", "b"]),
        text_turn("carrying on"),
        text_turn("heard"),
        text_turn("heard"),
    ]);
    let mut h = need!(with_patience(&model, Some(Duration::ZERO)));
    h.app.add_systems(
        AgentPass,
        (|calls: Query<(Entity, &ToolRequest), Added<Admitted>>, mut commands: Commands| {
            for (call, request) in &calls {
                if request.call.id.to_string() == "b" {
                    commands.spawn(HoldOf(call));
                }
            }
        })
        .in_set(Stage::Prepare),
    );
    h.start_first("start");
    h.run_until_ended();
    let held = need!(h.unsettled_call("b"));
    assert!(h.app.world().get::<Detached>(held).is_some());
    assert!(need!(h.saved_text("b")).contains("has not started"));
    assert_eq!(model.request_count(), 2);

    h.decide_unsettled("b", "approval", ToolResult::skipped("declined"));
    h.app
        .world_mut()
        .entity_mut(held)
        .despawn_related::<crate::stage::Holds>();
    let agent = h.agent;
    h.run_until(|world| conversation_mentions(world, agent, "declined"));
    assert_eq!(h.started_ids(), ["a"]);
}

/// A steer to an idle agent changes nothing about the calls its last reply
/// left behind: the one that waited still runs when its turn comes.
#[test]
fn a_steer_to_an_idle_agent_leaves_its_waiting_call_to_run() {
    let model = Model::from_stream_turns([
        step_turn(&["a", "b"]),
        text_turn("waiting"),
        text_turn("heard"),
        text_turn("heard"),
        text_turn("heard"),
    ]);
    let mut h = need!(with_patience(&model, Some(Duration::ZERO)));
    h.start_first("start");
    h.run_until_ended();
    assert!(need!(h.saved_text("b")).contains("has not started"));
    assert!(h.app.world().get::<ActiveTurn>(h.agent).is_none());
    h.finish_started(0, "finished a");
    h.deliver("and then the docs", DeliveryMode::Steer);
    h.run_until_started(2);
    assert_eq!(h.started_ids(), ["a", "b"]);
}

#[derive(Resource, Default)]
struct Reports(Vec<(Entity, String, DeliveryMode)>);

fn observe_reports(
    added: On<Add<Incoming>>,
    incoming: Query<(&ForAgent, &Incoming), With<BackgroundResult>>,
    mut reports: ResMut<Reports>,
) {
    if let Ok((&ForAgent(agent), message)) = incoming.get(added.entity) {
        reports.0.push((agent, message.joined_text(), message.mode));
    }
}

#[test]
fn coalesced_receipts_follow_a_chain_even_when_the_winner_settled() {
    for settled in [false, true] {
        let model = Model::from_stream_turns([
            step_turn(&["a", "b"]),
            text_turn("waiting"),
            text_turn("heard"),
        ]);
        let mut h = need!(with_patience(&model, Some(Duration::ZERO)));
        h.app
            .init_resource::<Reports>()
            .add_observer(observe_reports);
        h.start_first("start");
        h.run_until_ended();
        let a = need!(h.unsettled_call("a"));
        let b = need!(h.unsettled_call("b"));
        let mut tags = Vec::new();
        for (id, call) in [("a", a), ("b", b)] {
            let effect = need!(h.app.world().get::<Effect>(call)).id();
            let tag = format!("`{effect}`");
            assert!(need!(h.saved_text(id)).contains(&tag));
            tags.push(tag);
        }
        let world = h.app.world_mut();
        let request = need!(world.get::<ToolRequest>(a)).clone();
        let winner = world.spawn((request.clone(), ForAgent(h.agent))).id();
        let middle = world
            .spawn((request, ForAgent(h.agent), SupersededBy(winner)))
            .id();
        world.entity_mut(a).insert(SupersededBy(middle));
        world.entity_mut(b).insert(SupersededBy(winner));
        if settled {
            world
                .entity_mut(winner)
                .insert((ok_outcome("payload"), Settled));
        } else {
            h.app.update();
            assert_eq!(
                need!(h.app.world().get::<Detached>(winner)).agent(),
                h.agent
            );
            h.app
                .world_mut()
                .entity_mut(winner)
                .insert(ok_outcome("payload"));
        }
        h.run_until(|world| world.resource::<Ended>().0.len() >= 2);
        h.app.update();
        let reports = &h.app.world().resource::<Reports>().0;
        for tag in tags {
            let matching: Vec<_> = reports
                .iter()
                .filter(|(_, text, _)| text.contains(&tag))
                .collect();
            assert_eq!(matching.len(), 1, "{reports:?}");
            let (agent, text, mode) = need!(matching.first());
            assert_eq!(*agent, h.agent);
            assert_eq!(*mode, DeliveryMode::Steer);
            assert!(text.contains("payload"));
        }
        assert!(h.app.world().get_entity(winner).is_err());
    }
}

#[derive(Resource, Default)]
struct Idle(Vec<bool>);

#[test]
fn a_gate_cannot_redirect_a_queued_call_that_already_owes_a_receipt() {
    let model = Model::from_stream_turns([step_turn(&["a", "b"]), text_turn("waiting")]);
    let mut h = need!(with_patience(&model, Some(Duration::ZERO)));
    h.start_first("start");
    h.run_until_ended();
    let queued = need!(h.unsettled_call("b"));
    let world = h.app.world_mut();
    assert!(world.get::<Detached>(queued).is_some());
    assert!(world.get::<Started>(queued).is_none());
    let other = spawn_root(world, ()).id();
    world.entity_mut(queued).insert(ForAgent(other));
    world.flush();
    assert_eq!(need!(world.get::<ForAgent>(queued)).0, h.agent);
}

#[test]
fn only_a_full_stop_silences_a_held_result_without_losing_it() {
    let model = Model::from_stream_turns([
        step_turn(&["a"]),
        text_turn("waiting"),
        text_turn("not requested"),
    ]);
    let mut h = need!(with_patience(&model, Some(Duration::ZERO)));
    h.app
        .init_resource::<Idle>()
        .add_observer(|stop: On<StopReached>, mut idle: ResMut<Idle>| idle.0.push(stop.idle()))
        .add_observer(|added: On<Add<BackgroundResult>>, mut commands: Commands| {
            commands.spawn(HoldOf(added.entity));
        });
    h.start_first("start");
    h.run_until_ended();
    h.finish_started(0, "held payload");
    h.app.update();
    let world = h.app.world_mut();
    let (message, report) = need!(
        world
            .query::<(Entity, &BackgroundResult)>()
            .iter(world)
            .next()
    );
    assert_eq!(report.agent(), h.agent);
    assert!(world.get::<Started>(message).is_none());
    world.trigger(StopTurn::plugin_alone(h.agent, "test", "not the agent"));
    world.flush();
    assert_eq!(
        need!(world.get::<Incoming>(message)).mode,
        DeliveryMode::Steer
    );
    world.trigger(StopTurn::new(h.agent));
    world.flush();
    assert_eq!(world.resource::<Idle>().0, [false]);
    assert_eq!(
        need!(world.get::<Incoming>(message)).mode,
        DeliveryMode::Inform
    );
    world
        .entity_mut(message)
        .despawn_related::<crate::stage::Holds>();
    h.app.update();
    h.app.update();
    assert!(conversation_mentions(
        h.app.world(),
        h.agent,
        "held payload"
    ));
    assert!(h.app.world().get::<ActiveTurn>(h.agent).is_none());
    assert_eq!(model.request_count(), 2);
}

#[test]
fn stopping_a_shared_replacement_reports_each_receipt_once_without_waking() {
    let model = Model::from_stream_turns([step_turn(&["a", "b"]), text_turn("waiting")]);
    let mut h = need!(with_patience(&model, Some(Duration::ZERO)));
    h.app
        .init_resource::<Reports>()
        .add_observer(observe_reports)
        .init_resource::<Idle>()
        .add_observer(|stop: On<StopReached>, mut idle: ResMut<Idle>| idle.0.push(stop.idle()));
    h.start_first("start");
    h.run_until_ended();
    let a = need!(h.unsettled_call("a"));
    let b = need!(h.unsettled_call("b"));
    let world = h.app.world_mut();
    let tags = [
        need!(world.get::<Effect>(a)).id(),
        need!(world.get::<Effect>(b)).id(),
    ];
    let request = need!(world.get::<ToolRequest>(a)).clone();
    let winner = world
        .spawn((request, ForAgent(h.agent), IfStopped(ok_outcome("partial"))))
        .add_related::<SupersededBy>(&[a, b])
        .id();
    h.stop();
    h.stop();
    // StopTurn observers queue the stop commit. Flush both before Commit reports it.
    h.app.world_mut().flush();
    assert!(h.app.world().get::<Settled>(winner).is_some());
    assert_eq!(h.app.world().resource::<Idle>().0.first(), Some(&false));
    h.app.update();
    h.app.update();
    let reports = &h.app.world().resource::<Reports>().0;
    for id in tags {
        let tag = format!("`{id}`");
        assert_eq!(
            reports
                .iter()
                .filter(|(_, text, mode)| {
                    text.contains(&tag) && text.contains("partial") && *mode == DeliveryMode::Inform
                })
                .count(),
            1,
            "{reports:?}"
        );
    }
    assert_eq!(model.request_count(), 2);
}

#[test]
fn stop_never_adopts_or_cancels_a_foreign_winner() {
    let model = Model::from_stream_turns([step_turn(&["a"]), text_turn("waiting")]);
    let mut h = need!(with_patience(&model, Some(Duration::ZERO)));
    h.app
        .init_resource::<Reports>()
        .add_observer(observe_reports);
    h.start_first("start");
    h.run_until_ended();
    let a = need!(h.unsettled_call("a"));
    let world = h.app.world_mut();
    let request = need!(world.get::<ToolRequest>(a)).clone();
    let owner = world.spawn(Agent::new()).id();
    let turn = world.spawn_empty().id();
    let foreign = world
        .spawn((
            request,
            ForAgent(owner),
            CallOf(turn),
            IfStopped(ok_outcome("private")),
        ))
        .id();
    world.spawn(HoldOf(foreign));
    world.entity_mut(a).insert(SupersededBy(foreign));
    h.stop();
    h.app.update();
    let world = h.app.world();
    assert_eq!(need!(world.get::<CallOf>(foreign)).0, turn);
    assert!(world.get::<Settled>(foreign).is_none());
    assert!(world.get::<Detached>(foreign).is_none());
    let reports = &world.resource::<Reports>().0;
    let (recipient, text, mode) = need!(reports.first());
    assert_eq!(*recipient, h.agent);
    assert_eq!(*mode, DeliveryMode::Inform);
    assert!(!text.contains("private"));
}

/// The nudges posted so far.
#[derive(Resource, Default)]
struct Nudges(usize);

fn count_nudges(_: On<Add<crate::nudge::Nudge>>, mut nudges: ResMut<Nudges>) {
    nudges.0 += 1;
}

/// A reply answered in time gets no nudge, so no model call is made with
/// nothing to read; and one nudge frees a reply, however many of its calls
/// are unfinished.
#[test]
fn an_answered_reply_is_never_nudged_and_an_unanswered_one_once() {
    let model = Model::from_stream_turns([
        vec![
            MockStreamEvent::tool_call("q1", "quick", serde_json::json!({})),
            MockStreamEvent::final_response_with_default_usage(),
        ],
        text_turn("done"),
    ]);
    // On a clock the test moves, so a slow machine cannot make the call late.
    let after = Duration::from_secs(3600);
    let clock = |by| bevy_time::TimeUpdateStrategy::ManualDuration(by);
    let mut h = need!(with_patience(&model, Some(after)));
    h.app.init_resource::<Nudges>().add_observer(count_nudges);
    h.app.add_tool(Quick).insert_resource(clock(Duration::ZERO));
    h.deliver("start", DeliveryMode::Steer);
    h.run_until_ended();
    let world = h.app.world_mut();
    let mut time = world.resource_mut::<bevy_time::Time<bevy_time::Virtual>>();
    time.set_max_delta(after * 2);
    h.app.insert_resource(clock(after * 2));
    h.app.update();
    h.app.insert_resource(clock(Duration::ZERO));
    for _ in 0..8 {
        h.app.update();
    }
    assert_eq!(h.app.world().resource::<Nudges>().0, 0);
    assert_eq!(model.request_count(), 2);
    assert!(h.app.world().get::<ActiveTurn>(h.agent).is_none());

    let model = Model::from_stream_turns([step_turn(&["a", "b"]), text_turn("carrying on")]);
    let mut h = need!(with_patience(&model, Some(Duration::ZERO)));
    h.app.init_resource::<Nudges>().add_observer(count_nudges);
    h.start_first("start");
    h.run_until_ended();
    for _ in 0..8 {
        h.app.update();
    }
    assert_eq!(h.app.world().resource::<Nudges>().0, 1);
    assert_eq!(model.request_count(), 2);
}

/// Leaving a held call behind releases nothing: it has not been approved,
/// and starts only once whoever holds it lets go.
#[test]
fn a_held_call_left_behind_starts_only_when_released() {
    let model = Model::from_stream_turns([
        step_turn(&["a"]),
        text_turn("carrying on"),
        text_turn("heard"),
    ]);
    let mut h = need!(with_patience(&model, Some(Duration::ZERO)));
    h.app.add_systems(
        AgentPass,
        (|calls: Query<Entity, (With<ToolRequest>, Added<Admitted>)>, mut commands: Commands| {
            for call in &calls {
                commands.spawn(HoldOf(call));
            }
        })
        .in_set(Stage::Prepare),
    );
    h.deliver("start", DeliveryMode::Steer);
    h.run_until_ended();
    for _ in 0..8 {
        h.app.update();
    }
    let held = need!(h.unsettled_call("a"));
    assert!(h.app.world().get::<Detached>(held).is_some());
    assert!(h.app.world().get::<crate::stage::Holds>(held).is_some());
    assert!(h.started_ids().is_empty());

    h.app
        .world_mut()
        .entity_mut(held)
        .despawn_related::<crate::stage::Holds>();
    h.run_until_started(1);
    assert_eq!(h.started_ids(), ["a"]);
}

/// The report of the first call waits in the inbox while the model, which has not read it,
/// asks for the same again. That is no wish of its own, and does not run.
#[test]
fn a_repeat_the_model_makes_before_it_read_the_report_does_not_run() {
    let again = |id: &str| {
        vec![
            MockStreamEvent::tool_call(id, "step", serde_json::json!({"pay": 10})),
            MockStreamEvent::final_response_with_default_usage(),
        ]
    };
    let model = Model::from_stream_turns([
        again("c1"),
        again("c2"),
        text_turn("done"),
        again("c3"),
        text_turn("done again"),
    ]);
    let mut h = need!(TurnHarness::new(&model));
    h.start_first("pay");
    h.deliver("and hurry", DeliveryMode::Steer);
    h.run_until(|world| {
        let asks = |entity: EntityRef| {
            let request = entity.get::<ToolRequest>();
            request.is_some_and(|request| request.call.id.wire() == "c2")
        };
        world.iter_entities().any(asks)
    });
    h.finish_started(0, "paid once");
    h.run_until_ended();
    assert_eq!(h.started_ids(), ["c1"]);
    let said = h.saved_text("c2");
    assert!(said.is_some_and(|said| said.contains("did nothing new")));
    // Once both are read, one more is a wish.
    h.deliver("pay again", DeliveryMode::Steer);
    h.run_until_started(2);
    assert_eq!(h.started_ids(), ["c1", "c3"]);
}

/// A tool that takes a key: the model is offered it, the tool never sees it, and an equal call
/// in a later reply runs only with the key of the latest, however surely the first was read.
#[test]
fn a_keyed_tool_runs_again_only_for_its_key() {
    let asks = |id: &str, args: serde_json::Value| {
        vec![
            MockStreamEvent::tool_call(id, "step", args),
            MockStreamEvent::final_response_with_default_usage(),
        ]
    };
    let plain = || serde_json::json!({"pay": 10});
    let quoting = |key: &str| serde_json::json!({"pay": 10, "rig_after": key});
    let model = Model::from_stream_turns([
        asks("c1", plain()),
        asks("c2", plain()),
        asks("c3", quoting("k1")),
        asks("c4", quoting("k1")),
        text_turn("done"),
    ]);
    let mut h = need!(TurnHarness::new(&model));
    let world = h.app.world_mut();
    let tools: Vec<Entity> = world
        .query_filtered::<Entity, With<ToolDef>>()
        .iter(world)
        .collect();
    for tool in tools {
        let mut tool = world.entity_mut(tool);
        if let Some(mut def) = tool.get_mut::<ToolDef>() {
            let schema = serde_json::json!({"type": "object", "additionalProperties": true});
            Arc::make_mut(&mut def.0).parameters = schema;
        }
        tool.insert(Keyed);
    }
    h.start_first("pay");
    h.finish_started(0, "paid once");
    h.run_until_started(2);
    assert_eq!(h.started_ids(), ["c1", "c3"]);
    let said = h.saved_text("c1");
    assert!(said.is_some_and(|said| said.contains("key: k1")));
    let seen = h.app.world().get::<ToolRequest>(need!(h.started_entity(1)));
    let seen = seen.map(|request| serde_json::json!(request.call.function.arguments));
    assert_eq!(seen, Some(plain()));
    h.finish_started(1, "paid twice");
    h.run_until_ended();
    assert_eq!(h.started_ids(), ["c1", "c3"], "a key counts once");
    // The conversation keeps what the model quoted, and the request offers it.
    let kept = serde_json::to_string(
        &h.app
            .world()
            .get::<Conversation>(h.agent)
            .map(|it| it.messages()),
    );
    assert!(kept.is_ok_and(|kept| kept.contains("rig_after")));
    let offered = model.requests().last().map(|request| {
        let tools = request.tools.iter();
        tools
            .map(|tool| tool.parameters.to_string())
            .collect::<String>()
    });
    assert!(offered.is_some_and(|tools| tools.contains("rig_after")));
}

/// Nobody knows what became of a call that takes longer than it may. The model is told so and
/// goes on, and a late end is told too, once.
#[test]
fn an_overdue_call_is_unknown_and_its_late_end_is_told() {
    use crate::limit::TimeLimit;
    use bevy_time::TimeUpdateStrategy::ManualDuration;

    // In a reply that waits for it, and once it is in the background.
    for steered in [false, true] {
        let model = Model::from_stream_turns([
            step_turn(&["c1"]),
            text_turn("going on"),
            text_turn("nobody knows"),
            text_turn("it was done"),
        ]);
        let mut h = need!(TurnHarness::new(&model));
        let world = h.app.world_mut();
        let mut tools = world.query_filtered::<Entity, With<ToolDef>>();
        let tools: Vec<Entity> = tools.iter(world).collect();
        for tool in tools {
            let limit = TimeLimit(Duration::from_secs(9));
            world.entity_mut(tool).insert(limit);
        }
        h.app.insert_resource(ManualDuration(Duration::ZERO));
        h.start_first("start work");
        if steered {
            h.deliver("and hurry", DeliveryMode::Steer);
            h.run_until_ended();
        }
        let world = h.app.world_mut();
        let mut time = world.resource_mut::<bevy_time::Time<bevy_time::Virtual>>();
        time.set_max_delta(Duration::from_secs(60));
        h.app
            .insert_resource(ManualDuration(Duration::from_secs(10)));
        h.app.update();
        h.app.insert_resource(ManualDuration(Duration::ZERO));
        let agent = h.agent;
        let unknown = |h: &TurnHarness| {
            let answered = h
                .saved_text("c1")
                .is_some_and(|text| text.contains("unknown"));
            answered || conversation_mentions(h.app.world(), agent, "unknown")
        };
        for _ in 0..200 {
            h.app.update();
            if unknown(&h) {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(unknown(&h), "steered: {steered}");
        h.finish_started(0, "done after all");
        h.run_until(|world| conversation_mentions(world, agent, "done after all"));
        assert_eq!(h.count_user_text("done after all"), 1);
    }
}

/// Makes the tool `name` of `h` a keyed one.
fn key(h: &mut TurnHarness, name: &str) {
    let world = h.app.world_mut();
    let mut tools = world.query::<(Entity, &ToolDef)>();
    let named = |(tool, def): (Entity, &ToolDef)| (def.0.name == *name).then_some(tool);
    if let Some(tool) = tools.iter(world).find_map(named) {
        world.entity_mut(tool).insert(Keyed);
    }
}

fn asks(id: &str, tool: &str, args: serde_json::Value) -> Vec<MockStreamEvent> {
    vec![
        MockStreamEvent::tool_call(id, tool, args),
        MockStreamEvent::final_response_with_default_usage(),
    ]
}

/// What is asked for last lands last, also when the first change outlived its reply. One that
/// was given up holds nothing back.
#[test]
fn a_change_of_a_keyed_tool_waits_for_the_one_left_running() {
    for overdue in [false, true] {
        let set = |at: u64| serde_json::json!({ "at": at });
        let model = Model::from_stream_turns([
            asks("c1", "step", set(5)),
            asks("c2", "step", set(6)),
            text_turn("both are under way"),
            text_turn("heard of one"),
            text_turn("heard of the other"),
        ]);
        let mut h = need!(with_patience(&model, Some(Duration::ZERO)));
        key(&mut h, "step");
        h.start_first("start work");
        h.run_until_ended();
        h.app.update();
        assert_eq!(h.started_ids(), ["c1"]);
        if overdue {
            let first = need!(h.started_entity(0));
            h.app
                .world_mut()
                .entity_mut(first)
                .insert(crate::limit::Overdue);
        } else {
            h.finish_started(0, "c1 ok");
        }
        h.run_until_started(2);
        assert_eq!(h.started_ids(), ["c1", "c2"]);
    }
}

/// A stop does not undo what a tool did. The call of a tool that says so, or is keyed, goes on,
/// and the model reads how it ended without being woken for it. Any other is dropped at once.
#[test]
fn a_stopped_change_that_ends_after_all_is_told() {
    let tools = [(true, true), (true, false), (false, false)];
    for ((goes_on, keyed), left) in tools.into_iter().flat_map(|it| [(it, false), (it, true)]) {
        let mut turns = vec![asks("s1", "slow", serde_json::json!({"n": 1}))];
        turns.extend(left.then(|| text_turn("goes on")));
        turns.push(text_turn("heard"));
        let before = turns.len() - 1;
        let model = Model::from_stream_turns(turns);
        let (release, released) = async_channel::bounded(1);
        let mut h = need!(with_patience(&model, left.then_some(Duration::ZERO)));
        h.app.add_tool(Slow(released));
        if keyed {
            key(&mut h, "slow");
        }
        if goes_on && !keyed {
            h.app.finishes_after_stop("slow");
        }
        h.deliver("start work", DeliveryMode::Steer);
        let running = |it: bevy_ecs::world::EntityRef| {
            it.contains::<ToolRequest>() && it.contains::<crate::tasks::Running>()
        };
        h.run_until(|world| world.iter_entities().any(running));
        if left {
            h.run_until_ended();
        }
        h.stop();
        h.app.update();
        assert!(release.try_send(()).is_ok());
        for _ in 0..20 {
            std::thread::sleep(Duration::from_millis(5));
            h.app.update();
        }
        assert_eq!(model.request_count(), before, "nobody is woken for it");
        h.deliver("what now", DeliveryMode::Steer);
        h.run_until(|_| model.request_count() == before + 1);
        let world = h.app.world();
        let told = |text: &str| conversation_mentions(world, h.agent, text);
        assert_eq!(told("went on after the stop"), goes_on);
        assert_eq!(told("and finished: payload"), goes_on);
        assert_eq!(told("(key: k1)"), goes_on && keyed);
        assert!(!told("before it finished"));
    }
}

/// So it is for any tool that finishes after a stop, and for no other.
#[test]
fn a_later_change_waits_for_the_one_of_its_tool_that_was_left_running() {
    for finishes in [true, false] {
        let model = Model::from_stream_turns([
            asks("s1", "slow", serde_json::json!({"n": 1})),
            asks("s2", "slow", serde_json::json!({"n": 2})),
            text_turn("both are under way"),
            text_turn("heard of one"),
            text_turn("heard of the other"),
        ]);
        let (release, released) = async_channel::bounded(1);
        let mut h = need!(with_patience(&model, Some(Duration::ZERO)));
        h.app.add_tool(Slow(released));
        if finishes {
            h.app.finishes_after_stop("slow");
        }
        h.deliver("start work", DeliveryMode::Steer);
        h.run_until_ended();
        h.app.update();
        let begun = |world: &World| {
            let calls = world.iter_entities().filter(|it| it.contains::<Started>());
            calls.filter(|it| it.contains::<ToolRequest>()).count()
        };
        assert_eq!(begun(h.app.world()), if finishes { 1 } else { 2 });
        assert!(release.try_send(()).is_ok());
        let agent = h.agent;
        h.run_until(|world| conversation_mentions(world, agent, "payload"));
        assert!(release.try_send(()).is_ok());
        h.run_until(|world| {
            let running = |it: bevy_ecs::world::EntityRef| {
                it.contains::<ToolRequest>() && it.contains::<crate::tasks::Running>()
            };
            !world.iter_entities().any(running)
        });
    }
}

/// A call that finishes after a stop is not lost by one more.
#[test]
fn a_second_stop_does_not_drop_a_call_that_finishes() {
    let model = Model::from_stream_turns([
        asks("s1", "slow", serde_json::json!({})),
        text_turn("heard"),
    ]);
    let (release, released) = async_channel::bounded(1);
    let mut h = need!(with_patience(&model, None));
    h.app.add_tool(Slow(released)).finishes_after_stop("slow");
    h.deliver("start work", DeliveryMode::Steer);
    h.run_until(|world| world.iter_entities().any(is_running));
    for _ in 0..3 {
        h.stop();
        h.app.update();
    }
    assert!(release.try_send(()).is_ok());
    h.run_until(|world| !world.iter_entities().any(|it| it.contains::<Draining>()));
    h.deliver("what now", DeliveryMode::Steer);
    h.run_until(|_| model.request_count() == 2);
    assert!(conversation_mentions(h.app.world(), h.agent, "payload"));
}

fn is_running(it: bevy_ecs::world::EntityRef) -> bool {
    it.contains::<ToolRequest>() && it.contains::<crate::tasks::Running>()
}

/// Nor does it go on for ever. After the limit of its tool, or a minute where that has none, it
/// is dropped, and the model reads that nobody knows. Until then a later call of the tool waits:
/// what was asked for last lands last.
#[test]
fn a_stopped_call_has_its_time_and_a_later_one_waits_for_it() {
    use crate::limit::{FINISH_WITHIN, TimeLimit};
    use bevy_time::TimeUpdateStrategy::ManualDuration;

    for (limit, over) in [
        (Some(Duration::from_secs(9)), Duration::from_secs(9)),
        (None, FINISH_WITHIN),
    ] {
        let model = Model::from_stream_turns([
            asks("s1", "slow", serde_json::json!({"to": 5})),
            asks("s2", "slow", serde_json::json!({"to": 6})),
            text_turn("heard"),
            text_turn("heard"),
        ]);
        let (_release, released) = async_channel::bounded(1);
        let mut h = need!(with_patience(&model, None));
        h.app.add_tool(Slow(released)).finishes_after_stop("slow");
        let world = h.app.world_mut();
        let mut tools = world.query::<(Entity, &ToolDef)>();
        let slow = tools.iter(world).find(|(_, def)| def.0.name == *"slow");
        let slow = need!(slow.map(|(tool, _)| tool));
        if let Some(limit) = limit {
            world.entity_mut(slow).insert(TimeLimit(limit));
        }
        let mut time = world.resource_mut::<bevy_time::Time<bevy_time::Virtual>>();
        time.set_max_delta(Duration::from_secs(600));
        h.app.insert_resource(ManualDuration(Duration::ZERO));
        h.deliver("set it to 5", DeliveryMode::Steer);
        h.run_until(|world| world.iter_entities().any(is_running));
        h.stop();
        h.app.update();
        h.deliver("set it to 6", DeliveryMode::Steer);
        h.run_until(|_| model.request_count() == 2);
        let asked = |world: &World| {
            let calls = world
                .iter_entities()
                .filter(|it| it.contains::<ToolRequest>());
            calls.filter(|it| !it.contains::<Settled>()).count() == 1
        };
        h.run_until(asked);
        for _ in 0..5 {
            h.app.update();
        }
        assert!(
            !h.app.world().iter_entities().any(is_running),
            "6 waits for 5"
        );
        h.app.insert_resource(ManualDuration(over));
        h.app.update();
        h.app.insert_resource(ManualDuration(Duration::ZERO));
        h.run_until(|world| world.iter_entities().any(is_running));
        let world = h.app.world();
        assert!(!world.iter_entities().any(|it| it.contains::<Draining>()));
        let kept = world.iter_entities().any(|it| {
            let message = it.get::<Incoming>();
            message.is_some_and(|message| message.joined_text().contains("did not end in time"))
        });
        let agent = h.agent;
        assert!(kept || conversation_mentions(world, agent, "did not end in time"));
    }
}

/// Why a repeat did not run waits in the inbox while the key that it names is used. The model
/// reads how things are, and not how they were.
#[test]
fn a_refusal_that_waited_is_told_as_things_are() {
    let pay = |key: Option<&str>| match key {
        Some(key) => serde_json::json!({"pay": 10, "rig_after": key}),
        None => serde_json::json!({"pay": 10}),
    };
    let model = Model::from_stream_turns([
        asks("c1", "step", pay(None)),
        asks("c2", "step", pay(None)),
        text_turn("both are under way"),
        asks("c3", "step", pay(Some("k1"))),
        text_turn("heard"),
        text_turn("heard"),
        text_turn("heard"),
    ]);
    let mut h = need!(with_patience(&model, Some(Duration::ZERO)));
    key(&mut h, "step");
    h.start_first("pay twice");
    h.run_until_ended();
    h.finish_started(0, "paid once");
    h.run_until_started(2);
    assert_eq!(h.started_ids(), ["c1", "c3"]);
    h.finish_started(1, "paid twice");
    let agent = h.agent;
    h.run_until(|world| conversation_mentions(world, agent, "did nothing new"));
    let world = h.app.world();
    assert!(conversation_mentions(world, agent, "Done so far: 2"));
    assert!(!conversation_mentions(world, agent, "Done so far: 1"));
}
