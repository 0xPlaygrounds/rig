use super::*;
use crate::agent::{Agent, StopReached};
use crate::turn::BackgroundResult;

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
