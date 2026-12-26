use super::*;
use crate::multiplexer;
use rig_harness::rig_ecs::commands::run_chosen;

fn close(world: &mut World, number: usize) -> String {
    tools::call(world, "close_agent", &json!({"agent":number}))
}

#[test]
fn close_preserves_history_and_never_reassigns_the_address() -> Result<(), String> {
    let store = MemoryStore::default();
    let (mut app, wakes) = session(&store, true);
    let world = app.world_mut();
    let main = roster::resolve(world, None)?;
    let api = create(world, "api", 2)?;
    let id = world.get::<AgentId>(api).ok_or("missing id")?.clone();
    tools::call(
        world,
        "send_prompt",
        &json!({"agent":2,"text":"check build"}),
    );
    run_until(&mut app, &wakes, |world| {
        tools::conversation(world, api).len() >= 2 && world.get::<ActiveTurn>(api).is_none()
    });
    let world = app.world_mut();
    let result = close(world, 2);
    assert!(result.contains("Closed agent 2"), "{result}");
    assert!(world.get_entity(api).is_err());
    assert_eq!(roster::selected(world), Some(main));
    assert!(world.resource::<Live>().phase == Phase::Listening);
    assert!(!roster::roster(world).contains("Agent 2 (api)"));
    app.update();
    drop(app);
    let saved = rig_harness::rig_memory::Session::read(&store).map_err(|e| e.to_string())?;
    let archived = saved.agent(&id.0).ok_or("history missing")?;
    assert!(archived.retired);
    assert_eq!(archived.conversation.messages().len(), 2);
    let (mut app, _) = session(&store, false);
    let world = app.world_mut();
    assert_eq!(multiplexer::roots(world).len(), 1);
    let replacement = create(world, "api", 3)?;
    for action in ["send_prompt", "stop_turn", "switch_agent", "close_agent"] {
        let reply = tools::call(world, action, &json!({"agent":2,"text":"never"}));
        assert!(reply.contains("Unknown or closed"), "{reply}");
    }
    assert_eq!(multiplexer::resolve(world, 3), Some(replacement));
    assert!(tools::conversation(world, replacement).is_empty());
    Ok(())
}

#[test]
fn replay_without_voice_keeps_closed_numbers_and_skips_children() -> Result<(), String> {
    let store = MemoryStore::default();
    let (mut app, _) = session(&store, true);
    let world = app.world_mut();
    create(world, "old", 2)?;
    let api = create(world, "api", 3)?;
    let id = world.get::<AgentId>(api).ok_or("missing id")?.clone();
    let child =
        spawn(world, Origin::ChildOf(api), AgentSpec::default()).map_err(|e| e.to_string())?;
    world
        .get_mut::<Conversation>(child)
        .ok_or("missing child conversation")?
        .push(message::Message::user("review"));
    multiplexer::close(world, 2)?;
    app.update();
    drop(app);

    let (mut app, _) = app_on(&store);
    app.add_plugins((
        AgentPlugin,
        SessionLogPlugin,
        rig_harness::roster::RosterPlugin,
    ));
    app.finish();
    app.update();
    let world = app.world_mut();
    assert_eq!(world.query::<&SpawnedBy>().iter(world).count(), 1);
    let next = AgentId("next".into());
    spawn_root(world, next.clone());
    let seats = world.resource::<Seats>();
    assert_eq!(seats.id(2), None);
    assert_eq!(seats.id(3), Some(&id));
    assert_eq!(seats.id(4), Some(&next));
    Ok(())
}

#[test]
fn close_selected_tree_moves_right_then_left_and_protects_last_root() -> Result<(), String> {
    let (mut app, _) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    let first = roster::resolve(world, None)?;
    let second = create(world, "api", 2)?;
    let third = create(world, "docs", 3)?;
    let child =
        spawn(world, Origin::ChildOf(second), AgentSpec::default()).map_err(|e| e.to_string())?;
    world.resource_mut::<ShownAgent>().0 = Some(child);
    let turn = world.spawn(TurnOf(child)).id();
    let refused = close(world, 2);
    assert!(
        refused.contains("stop") && refused.contains("2"),
        "{refused}"
    );
    assert!(world.get_entity(turn).is_ok());
    assert_eq!(world.resource::<ShownAgent>().0, Some(child));
    world.despawn(turn);
    let ask = world.spawn((Ask::yes_no("allow?"), ForAgent(child))).id();
    assert!(close(world, 2).contains("question"));
    world.despawn(ask);
    run_chosen(child, "agent close 2").apply(world);
    assert_eq!(roster::selected(world), Some(third));
    for gone in [child, second] {
        assert!(world.get_entity(gone).is_err());
    }
    assert!(close(world, 3).contains("Selected: agent 1"));
    assert!(close(world, 1).contains("last"));
    assert_eq!(roster::selected(world), Some(first));
    Ok(())
}

#[test]
fn close_rejects_missing_stale_and_in_flight_requests_without_switching() -> Result<(), String> {
    let (mut app, _) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    let first = roster::resolve(world, None)?;
    let other = create(world, "api", 2)?;
    for args in [
        json!({}),
        json!({"agent":null}),
        json!({"agent":0}),
        json!({"agent":"2"}),
    ] {
        let reply = tools::call(world, "close_agent", &args);
        assert!(!reply.starts_with("Closed"), "{reply}");
        assert_eq!(multiplexer::roots(world).len(), 2);
    }
    // A close asked for earlier and run late names its agent by number.
    let delayed = "agent close 2";
    let prompt = tools::call(world, "send_prompt", &json!({"agent":2,"text":"work"}));
    assert!(prompt.starts_with("Sent"));
    assert!(close(world, 2).contains("stop"));
    assert_eq!(multiplexer::resolve(world, 2), Some(other));
    let incoming = world
        .query::<(Entity, &Incoming)>()
        .single(world)
        .map_err(|e| e.to_string())?
        .0;
    world.despawn(incoming);
    let turn = world.spawn(TurnOf(first)).id();
    assert!(close(world, 2).starts_with("Closed"));
    let replacement = create(world, "api", 3)?;
    run_chosen(first, delayed).apply(world);
    assert_eq!(multiplexer::resolve(world, 3), Some(replacement));
    assert!(world.get_entity(turn).is_ok());
    assert_eq!(roster::selected(world), Some(first));
    Ok(())
}

#[test]
fn close_cannot_cancel_a_tool_that_outlived_its_turn() -> Result<(), String> {
    use rig_harness_test_support::calls;
    let (mut app, wakes) = session(&MemoryStore::default(), true);
    let model = Model::from_stream_turns([calls("slow", "read", json!({})), reply("waiting")]);
    NudgePlugin {
        after: Duration::ZERO,
    }
    .install(app.world_mut());
    app.insert_resource(scripted_models([("test/slow", &model)]))
        .add_open_tool(
            "read",
            "Wait for a decision.",
            ToolOptions::default(),
            |_: On<ToolCalled<Value>>| {},
        );
    let world = app.world_mut();
    let other = multiplexer::create(world, "", "api", "test/slow")?;
    multiplexer::send(world, other, "work")?;
    run_until(&mut app, &wakes, |world| {
        multiplexer::background(world, other) && world.get::<ActiveTurn>(other).is_none()
    });
    let world = app.world_mut();
    assert!(close(world, 2).contains("stop"));
    assert!(multiplexer::background(world, other));
    tools::call(world, "stop_turn", &json!({"agent":2}));
    app.update();
    app.update();
    assert!(close(app.world_mut(), 2).starts_with("Closed"));
    Ok(())
}

#[test]
fn even_reusing_a_log_id_cannot_reopen_a_closed_seat() -> Result<(), String> {
    let (mut app, _) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    let old = create(world, "api", 2)?;
    let id = world.get::<AgentId>(old).ok_or("no id")?.clone();
    multiplexer::close(world, 2)?;
    let replacement = spawn_root(world, id).id();
    assert_eq!(multiplexer::resolve(world, 2), None);
    assert_eq!(multiplexer::resolve(world, 3), Some(replacement));
    assert!(close(world, 2).contains("Unknown or closed"));
    assert!(world.get_entity(replacement).is_ok());
    Ok(())
}
