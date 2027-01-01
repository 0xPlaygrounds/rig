use super::*;
use crate::agent::{Agent, StopReached};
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
        // It names the call that it is about.
        let about = |it: &Author| {
            let names = it.request.as_ref().map(|it| it.0.as_str());
            let plain = Author {
                request: None,
                ..it.clone()
            };
            names.is_some_and(|it| it.starts_with("background m")) && plain == author
        };
        let report = need!(changes.get_cursor().read(changes).find_map(|event| {
            let Change::Aside {
                aside: Some(aside), ..
            } = &event.change.change
            else {
                return None;
            };
            aside
                .read::<Incoming>("rig.inbox")
                .filter(|msg| about(&msg.author))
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
                .find(|e| e.author.as_ref().is_some_and(about))?;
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
                .find(|r| about(&r.author))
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
                .insert((Outcome::answered(ok_outcome("payload")), Settled));
        } else {
            h.app.update();
            assert_eq!(
                need!(h.app.world().get::<Detached>(winner)).agent(),
                h.agent
            );
            h.app
                .world_mut()
                .entity_mut(winner)
                .insert(Outcome::answered(ok_outcome("payload")));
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
            assert_eq!(*mode, DeliveryMode::AfterCalls);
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
fn only_a_full_stop_silences_a_result_on_its_way_without_losing_it() {
    for full in [false, true] {
        let model =
            Model::from_stream_turns([step_turn(&["a"]), text_turn("waiting"), text_turn("heard")]);
        let mut h = need!(with_patience(&model, Some(Duration::ZERO)));
        let stop = move |added: On<Add<BackgroundResult>>,
                         results: Query<&BackgroundResult>,
                         mut commands: Commands| {
            if let Ok(result) = results.get(added.entity) {
                commands.trigger(match full {
                    true => StopTurn::new(result.agent()),
                    false => StopTurn::plugin_alone(result.agent(), "test", "not the agent"),
                });
            }
        };
        h.app
            .init_resource::<Idle>()
            .add_observer(|stop: On<StopReached>, mut idle: ResMut<Idle>| idle.0.push(stop.idle()))
            .add_observer(stop);
        h.start_first("start");
        h.run_until_ended();
        h.finish_started(0, "late payload");
        let agent = h.agent;
        h.run_until(|world| conversation_mentions(world, agent, "late payload"));
        if !full {
            h.run_until(|_| model.request_count() == 3);
            continue;
        }
        h.app.update();
        h.app.update();
        assert_eq!(h.app.world().resource::<Idle>().0, [false]);
        assert!(h.app.world().get::<ActiveTurn>(agent).is_none());
        assert_eq!(model.request_count(), 2);
    }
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

/// The mode alone says whether a message interrupts, for the report of a
/// background call too: one a plugin makes a steer leaves the running call
/// behind, unstopped, and is not told again with that call's own report.
#[test]
fn a_report_a_plugin_makes_a_steer_leaves_the_running_call_behind() {
    let model = Model::from_stream_turns([
        step_turn(&["older"]),
        step_turn(&["newer"]),
        text_turn("seen"),
        text_turn("done"),
    ]);
    let mut h = need!(TurnHarness::new(&model));
    h.app.add_systems(
        AgentPass,
        (|mut reports: Query<&mut Incoming, (Added<Admitted>, With<BackgroundResult>)>,
          mut done: Local<bool>| {
            for mut report in &mut reports {
                if !std::mem::replace(&mut *done, true) {
                    report.mode = DeliveryMode::Steer;
                }
            }
        })
        .in_set(Stage::Prepare),
    );
    h.start_first("begin");
    h.deliver("go on", DeliveryMode::Steer);
    h.run_until_started(2);
    assert_eq!(model.request_count(), 2);
    h.finish_started(0, "urgent hit");
    h.run_until_ended();
    // Request 3 came while `newer` ran, with its receipt before the report.
    let newer = need!(h.unsettled_call("newer"));
    assert!(h.app.world().get::<Detached>(newer).is_some());
    let requests = model.requests();
    assert_eq!(requests.len(), 3);
    let third = need!(requests.last());
    let results = tool_results_in(third);
    let (id, _, receipt) = need!(results.last());
    assert!(
        id == "newer" && receipt.contains("Not finished yet"),
        "{results:?}"
    );
    assert_sent_in_order(third, &["go on", receipt, "urgent hit"]);

    h.finish_started(1, "eventual hit");
    h.run_until(|world| world.resource::<Ended>().0.len() == 2);
    let requests = model.requests();
    assert_eq!(requests.len(), 4);
    let fourth = need!(requests.last());
    assert_sent_in_order(fourth, &["urgent hit", "seen", "eventual hit"]);
}
