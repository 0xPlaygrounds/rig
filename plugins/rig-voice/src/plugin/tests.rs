mod close;
mod config;
mod navigate;
mod ordering;
mod rename;
mod settings;
#[cfg(unix)]
mod workspace;

use super::*;
use rig_harness::ask::AskPlugin;
use rig_harness::rig_core::Model;
use rig_harness::rig_ecs::spawn::spawn;
use rig_harness_test_support::{MemoryStore, app_on, reply, run_until, scripted_models};
use serde_json::json;
use std::sync::mpsc::Receiver;

fn session(store: &MemoryStore, fresh: bool) -> (App, Receiver<()>) {
    let (mut app, wakes) = app_on(store);
    let model = Model::from_stream_turns([reply("compiled cleanly")]);
    app.insert_resource(scripted_models([
        ("test/model", &model),
        ("test/other", &model),
    ]))
    .add_plugins((
        AgentPlugin,
        SessionLogPlugin,
        CurrentAgentPlugin,
        CommandPlugin,
        AskPlugin,
    ))
    .init_resource::<Live>()
    .init_resource::<VoiceLog>()
    .init_resource::<Guard>()
    .add_observer(tell_turn_end)
    .add_systems(Update, tell_changes.after(CurrentAgentSystems));
    roster::install(&mut app);
    crate::multiplexer::install(&mut app);
    if fresh {
        spawn_root(
            app.world_mut(),
            (
                Name::new("main"),
                ModelChoice("test/model".into()),
                SystemPrompt("build it".into()),
                ToolAccess::only(["read"]),
            ),
        );
    }
    app.finish();
    app.update();
    let current = roster::selected(app.world());
    let mut live = app.world_mut().resource_mut::<Live>();
    live.phase = Phase::Listening;
    live.announced = current;
    (app, wakes)
}

fn create(world: &mut World, name: &str, number: usize) -> Result<Entity, String> {
    let result = tools::call(world, "new_agent", &json!({"name":name}));
    assert!(
        result.contains(&format!("Created agent {number} ({name})")),
        "{result}"
    );
    roster::resolve(world, Some(number))
}

#[test]
fn delayed_prompt_and_background_completion_do_not_follow_the_view() -> Result<(), String> {
    let (mut app, wakes) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    let main = roster::resolve(world, None)?;
    let api = create(world, "api", 2)?;
    let docs = create(world, "docs", 3)?;
    let ui = create(world, "ui", 4)?;
    assert_eq!(roster::selected(world), Some(main));
    assert!(world.get::<SpawnedBy>(api).is_none());
    assert!(world.get::<Connection>(api).is_some());
    assert_eq!(
        world.get::<ModelChoice>(api),
        world.get::<ModelChoice>(main)
    );
    assert_eq!(world.get::<ToolAccess>(api), world.get::<ToolAccess>(main));
    assert_eq!(
        world.get::<SystemPrompt>(api).map(|p| p.0.as_str()),
        Some("build it")
    );
    tools::call(world, "switch_agent", &json!({"agent":2}));
    tools::call(world, "switch_agent", &json!({"agent":4}));
    let sent = tools::call(
        world,
        "send_prompt",
        &json!({"agent":2,"text":"check build"}),
    );
    assert!(
        sent.contains("Sent to agent 2 (api)") && sent.contains("Selected: agent 4 (ui)"),
        "{sent}"
    );
    run_until(&mut app, &wakes, |world| {
        world
            .resource::<VoiceLog>()
            .entries()
            .iter()
            .any(|e| e.text.contains("finished its turn"))
    });
    let world = app.world_mut();
    assert_eq!(roster::selected(world), Some(ui));
    assert_eq!(
        Some(&world.resource::<CurrentAgent>().0),
        world.get::<AgentId>(ui).map(|id| &id.0)
    );
    for other in [main, docs, ui] {
        assert!(tools::conversation(world, other).is_empty());
    }
    assert!(
        world
            .resource::<VoiceLog>()
            .entries()
            .iter()
            .any(|e| e.text.contains("Agent 2 (api) finished its turn"))
    );
    let status = tools::call(world, "agent_status", &json!({"agent":2}));
    assert!(
        status.contains("check build") && status.contains("compiled cleanly"),
        "{status}"
    );
    assert!(!tools::call(world, "read_conversation", &json!({})).contains("check build"));
    Ok(())
}

#[test]
fn questions_belong_to_their_roots_and_answers_to_their_ids() -> Result<(), String> {
    let (mut app, _) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    let main = roster::resolve(world, None)?;
    let api = create(world, "api", 2)?;
    let child = spawn(
        world,
        Origin::ChildOf(api),
        AgentSpec {
            name: "worker".into(),
            ..Default::default()
        },
    )
    .map_err(|why| why.to_string())?;
    let first = world.spawn((Ask::yes_no("deploy?"), ForAgent(main))).id();
    let second = world.spawn((Ask::yes_no("publish?"), ForAgent(child))).id();
    tell_changes(world);
    let open = roster::questions(world);
    let id = |entity| {
        open.iter()
            .find(|q| q.entity == entity)
            .map(|q| &q.id)
            .ok_or("missing question")
    };
    let (a, b) = (id(first)?, id(second)?);
    assert_ne!(a, b);
    let bar = crate::multiplexer::bar(world);
    assert!(
        bar.contains(&format!("[1:main?{a}]")) && bar.contains(&format!("2:api?{b}")),
        "{bar}"
    );
    let refused = tools::call(world, "answer_question", &json!({"choice":"yes"}));
    assert!(refused.contains(a) && refused.contains(b));
    let status = tools::call(world, "agent_status", &json!({"agent":2}));
    assert!(status.contains(b) && status.contains("worker: waiting on a question"));
    let log = world.resource::<VoiceLog>();
    assert!(
        log.entries()
            .iter()
            .any(|e| e.text.contains(&format!("Agent 2 (api) asks question {b}")))
    );
    let answer = |world: &World, entity| {
        world
            .get::<Decision>(entity)
            .and_then(Decision::get)
            .and_then(Answer::of)
    };
    assert_eq!(answer(world, first), None);
    assert_eq!(answer(world, second), None);
    tools::call(
        world,
        "answer_question",
        &json!({"question":b,"choice":"no"}),
    );
    tools::call(
        world,
        "answer_question",
        &json!({"question":b,"choice":"no"}),
    );
    assert_eq!(answer(world, first), None);
    tools::call(
        world,
        "answer_question",
        &json!({"question":a,"choice":"yes"}),
    );
    assert_eq!(answer(world, first), Some(Answer::choice("yes")));
    assert_eq!(answer(world, second), Some(Answer::choice("no")));
    world.resource_mut::<ShownAgent>().0 = Some(child);
    tell_changes(world);
    assert_eq!(roster::selected(world), Some(api));
    assert!(
        world
            .resource::<VoiceLog>()
            .entries()
            .iter()
            .any(|e| e.text == "Selected: agent 2 (api).")
    );
    let count = world.resource::<VoiceLog>().entries().len();
    world.spawn((
        ForAgent(child),
        TurnOutcome::Failed(TurnFailure::final_failure("failed")),
        Settled,
    ));
    assert_eq!(world.resource::<VoiceLog>().entries().len(), count);
    Ok(())
}

#[test]
fn invalid_closed_and_missing_addresses_never_redirect() -> Result<(), String> {
    let (mut app, _) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    let main = roster::selected(world);
    let bad = tools::call(
        world,
        "new_agent",
        &json!({"directory":"Cargo.toml/not-a-directory"}),
    );
    assert!(bad.contains("Not a directory"));
    let gone = create(world, "gone", 2)?;
    world.trigger(Retire { entity: gone });
    create(world, "other", 3)?;
    for number in [json!(2), json!(42), json!(null), json!("1")] {
        for name in [
            "send_prompt",
            "switch_agent",
            "agent_status",
            "read_conversation",
            "stop_turn",
        ] {
            let result = tools::call(world, name, &json!({"agent":number,"text":"never"}));
            assert!(
                result.contains("Unknown or closed")
                    && result.contains("Agent 1 (main) [selected]"),
                "{result}"
            );
        }
    }
    tools::call(world, "send_prompt", &json!({"text":"never"}));
    assert_eq!(roster::selected(world), main);
    assert!(world.query::<&Incoming>().iter(world).next().is_none());
    Ok(())
}

#[test]
fn one_agent_defaults_and_guard() -> Result<(), String> {
    let (mut app, wakes) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    let main = roster::resolve(world, None)?;
    let refuse = tools::call(world, "run_command", &json!({"line":"/resume"}));
    assert!(refuse.contains("spoken yes"));
    let q = world.spawn((Ask::yes_no("go?"), ForAgent(main))).id();
    tools::call(world, "answer_question", &json!({"choice":"yes"}));
    assert!(world.get::<Decision>(q).is_some_and(Decision::is_decided));
    let stop = tools::call(world, "stop_turn", &json!({"agent":1}));
    assert!(stop.contains("agent 1") && stop.contains("nothing to stop"));
    tools::call(world, "send_prompt", &json!({"agent":1,"text":"build"}));
    run_until(&mut app, &wakes, |world| {
        !world.resource::<VoiceLog>().entries().is_empty()
    });
    let text = tools::call(app.world_mut(), "read_conversation", &json!({}));
    assert!(
        text.contains("agent 1") && text.contains("compiled cleanly"),
        "{text}"
    );
    Ok(())
}

#[test]
fn unused_roots_survive_resume_without_model_messages() -> Result<(), String> {
    let store = MemoryStore::default();
    let (mut app, _) = session(&store, true);
    let world = app.world_mut();
    let main = roster::resolve(world, None)?;
    let run = rig_harness::rig_ecs::commands::run_chosen;
    run(main, "agent new . api test/other").apply(world);
    let api = roster::resolve(world, Some(2))?;
    let id = world.get::<AgentId>(api).cloned();
    create(world, "docs", 3)?;
    run(main, "agent 2").apply(world);
    app.update();
    drop(app);
    let (mut app, _) = session(&store, false);
    let world = app.world_mut();
    let restored = roster::resolve(world, None)?;
    assert_eq!(world.get::<AgentId>(restored), id.as_ref());
    assert!(world.get::<WorkDir>(restored).is_some());
    assert!(world.get::<Connection>(restored).is_some());
    let text = briefing(world);
    assert!(
        text.contains("Agent 2 (api) [selected]") && text.contains("test/other"),
        "{text}"
    );
    for number in 1..=3 {
        let agent = roster::resolve(world, Some(number))?;
        assert!(tools::conversation(world, agent).is_empty());
    }
    Ok(())
}

#[test]
fn stale_question_id_cannot_answer_a_new_question_after_resume() -> Result<(), String> {
    let store = MemoryStore::default();
    let (mut app, _) = session(&store, true);
    let world = app.world_mut();
    create(world, "api", 2)?;
    let first = roster::resolve(world, None)?;
    world.spawn((Ask::yes_no("first?"), ForAgent(first)));
    let old = roster::questions(world)
        .pop()
        .ok_or("missing first question")?
        .id;
    tools::call(
        world,
        "answer_question",
        &json!({"question":old, "choice":"yes"}),
    );
    app.update();
    drop(app);

    let (mut app, _) = session(&store, false);
    let world = app.world_mut();
    let agent = roster::resolve(world, None)?;
    let next = world.spawn((Ask::yes_no("second?"), ForAgent(agent))).id();
    let result = tools::call(
        world,
        "answer_question",
        &json!({"question":old, "choice":"yes"}),
    );
    assert!(result.contains("Not answered"), "{result}");
    assert!(
        !world
            .get::<Decision>(next)
            .is_some_and(Decision::is_decided)
    );
    let new = roster::questions(world)
        .pop()
        .ok_or("missing new question")?
        .id;
    assert_ne!(old, new);
    Ok(())
}

#[test]
fn stopping_a_background_turn_leaves_selected_work_running() -> Result<(), String> {
    let (mut app, _) = session(&MemoryStore::default(), true);
    app.add_systems(
        AgentPass,
        rig_harness_test_support::hold_turn_calls.in_set(Stage::Gate),
    );
    let world = app.world_mut();
    let main = roster::resolve(world, None)?;
    let api = create(world, "api", 2)?;
    for number in 1..=2 {
        tools::call(
            world,
            "send_prompt",
            &json!({"agent":number, "text":"build"}),
        );
    }
    app.update();
    let world = app.world_mut();
    assert!(world.get::<ActiveTurn>(api).is_some());
    assert!(world.get::<ActiveTurn>(main).is_some());
    let refused = tools::call(world, "stop_turn", &json!({}));
    assert!(
        refused.contains("An agent number is required.")
            && refused.contains("Agent 1 (main) [selected] — working")
            && refused.contains("Agent 2 (api) — working"),
        "{refused}"
    );
    app.update();
    let world = app.world_mut();
    assert!(world.get::<ActiveTurn>(api).is_some());
    assert!(world.get::<ActiveTurn>(main).is_some());
    let stopped = tools::call(world, "stop_turn", &json!({"agent":2}));
    assert!(
        stopped.contains("agent 2") && stopped.contains("Selected: agent 1"),
        "{stopped}"
    );
    app.update();
    assert!(app.world().get::<ActiveTurn>(api).is_none());
    assert!(app.world().get::<ActiveTurn>(main).is_some());
    assert_eq!(roster::selected(app.world()), Some(main));
    Ok(())
}

#[test]
fn status_distinguishes_open_and_recent_tools_and_streamed_text() -> Result<(), String> {
    let (mut app, _) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    let main = roster::resolve(world, None)?;
    let name = "read".try_into().map_err(|_| "invalid tool name")?;
    let content = AssistantContent::tool_call("c1", name, json!({"path":"src/lib.rs"}));
    let call = content.as_tool_call().ok_or("not a tool")?.clone();
    let reply = AssistantMessage::new(vec![content]);
    let mut log = world
        .get_mut::<Conversation>(main)
        .ok_or("no conversation")?;
    log.push(message::Message::Assistant(reply));
    let tool = world.spawn((ForAgent(main), ToolRequest { call })).id();
    let open = tools::call(world, "agent_status", &json!({}));
    assert!(
        open.contains("Open tools: read") && open.contains("src/lib.rs"),
        "{open}"
    );
    world.despawn(tool);
    world.spawn((
        ForAgent(main),
        Partial {
            text: "still reading".into(),
            ..Default::default()
        },
    ));
    let recent = tools::call(world, "agent_status", &json!({}));
    assert!(
        recent.contains("Last tools: read") && recent.contains("still reading"),
        "{recent}"
    );
    Ok(())
}

#[test]
fn home_directories_expand_and_missing_directories_do_not_take_a_seat() -> Result<(), String> {
    let (mut app, _) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    let home = std::env::home_dir()
        .ok_or("no home")?
        .canonicalize()
        .map_err(|why| why.to_string())?;
    let missing = format!("~/rig-voice-missing-{}", AgentId::default().0);
    let bad = tools::call(world, "new_agent", &json!({"directory":missing}));
    assert!(bad.contains("Not a directory"), "{bad}");
    for (number, directory) in [(2, "~"), (3, "~/.")] {
        let result = tools::call(world, "new_agent", &json!({"directory":directory}));
        assert!(result.contains("Created"), "{result}");
        let agent = roster::resolve(world, Some(number))?;
        assert_eq!(world.get::<WorkDir>(agent).map(|dir| &dir.0), Some(&home));
    }
    Ok(())
}

fn events(world: &World) -> Vec<&str> {
    world
        .resource::<VoiceLog>()
        .entries()
        .iter()
        .filter(|entry| entry.kind == Kind::Event)
        .map(|entry| entry.text.as_str())
        .collect()
}

#[test]
fn own_switch_result_replaces_the_selection_note() -> Result<(), String> {
    let (mut app, _) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    create(world, "api", 2)?;
    let result = tools::call(world, "switch_agent", &json!({"agent":2}));
    assert!(result.contains("Selected: agent 2 (api)"));
    tell_changes(world);
    app.update();
    assert!(events(app.world()).is_empty());
    Ok(())
}

#[test]
fn keyboard_switch_emits_one_selection_note() -> Result<(), String> {
    let (mut app, _) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    let main = roster::resolve(world, None)?;
    create(world, "api", 2)?;
    rig_harness::rig_ecs::commands::run_chosen(main, "agent 2").apply(world);
    app.update();
    app.update();
    assert_eq!(events(app.world()), ["Selected: agent 2 (api)."]);
    Ok(())
}

#[test]
fn closing_selected_agent_announces_only_the_fallback() -> Result<(), String> {
    let (mut app, _) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    let api = create(world, "api", 2)?;
    tools::call(world, "switch_agent", &json!({"agent":2}));
    app.update();
    let world = app.world_mut();
    let before = events(world).len();
    world.trigger(Retire { entity: api });
    world.flush();
    assert_eq!(roster::selected(world), None);
    tell_changes(world);
    app.update();
    app.update();
    assert_eq!(
        events(app.world()).get(before..),
        Some(["Selected: agent 1 (main)."].as_slice())
    );
    Ok(())
}

#[test]
fn last_dispatch_is_not_the_selection_or_a_refused_send() -> Result<(), String> {
    let store = MemoryStore::default();
    let (mut app, wakes) = session(&store, true);
    let world = app.world_mut();
    create(world, "api", 2)?;
    tools::call(world, "switch_agent", &json!({"agent":2}));
    let result = tools::call(world, "send_prompt", &json!({"agent":2,"text":"build"}));
    assert!(
        result.contains("Sent to agent 2 (api). Selected: agent 2 (api)."),
        "{result}"
    );
    tools::call(world, "switch_agent", &json!({"agent":1}));
    tools::call(world, "send_prompt", &json!({"agent":1,"text":""}));
    for result in [
        tools::call(world, "list_agents", &json!({})),
        briefing(world),
    ] {
        assert!(
            result.contains("Agent 1 (main) [selected]")
                && result.contains("Last task you sent: to agent 2 (api)."),
            "{result}"
        );
    }
    run_until(&mut app, &wakes, |world| !events(world).is_empty());
    drop(app);
    let (mut resumed, _) = session(&store, false);
    assert!(briefing(resumed.world_mut()).contains("Last task you sent: to agent 2 (api)."));
    Ok(())
}

#[test]
fn remind_only_while_blocked_and_cancel_queued_reminders() -> Result<(), String> {
    let (mut app, _) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    let api = create(world, "api", 2)?;
    let entity = world.spawn((Ask::yes_no("publish?"), ForAgent(api))).id();
    let start = SystemTime::now();
    for (elapsed, expected) in [
        (0, 0),
        (29, 0),
        (30, 1),
        (31, 1),
        (119, 1),
        (120, 2),
        (240, 2),
    ] {
        tell_changes_at(world, start + Duration::from_secs(elapsed));
        let count = world
            .resource::<VoiceLog>()
            .entries()
            .iter()
            .filter(|e| {
                e.text
                    .contains("Agent 2 (api) still waits for the person's answer to question q1")
                    && e.text.contains("publish?")
            })
            .count();
        assert_eq!(count, expected);
    }
    let token = Arc::downgrade(&world.resource::<Live>().questions[&entity].open);
    assert!(token.upgrade().is_some());
    tools::call(world, "answer_question", &json!({"choice":"no"}));
    tell_changes_at(world, start + Duration::from_secs(241));
    assert!(token.upgrade().is_none());
    world.spawn((Ask::yes_no("again?"), ForAgent(api)));
    tell_changes_at(world, start + Duration::from_secs(242));
    tools::call(world, "answer_question", &json!({"choice":"yes"}));
    tell_changes_at(world, start + Duration::from_secs(400));
    assert!(world.resource::<Live>().question_wake.is_none());
    assert!(
        !world
            .resource::<VoiceLog>()
            .entries()
            .iter()
            .any(|e| e.text.contains("still waits") && e.text.contains("again?"))
    );
    Ok(())
}

#[test]
fn keyboard_cycles_live_seats_without_reassigning_closed_numbers() -> Result<(), String> {
    use rig_harness::rig_ecs::commands::run_chosen;
    let (mut app, _) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    let main = roster::resolve(world, None)?;
    let gone = create(world, "gone", 2)?;
    let other = create(world, "other", 3)?;
    world.despawn(gone);
    for (from, way, to) in [
        (main, "next", other),
        (other, "next", main),
        (main, "prev", other),
    ] {
        run_chosen(from, format!("agent {way}")).apply(world);
        assert_eq!(roster::selected(world), Some(to));
    }
    assert!(crate::multiplexer::resolve(world, 2).is_none());
    assert!(crate::multiplexer::resolve(world, 0).is_none());
    Ok(())
}

#[test]
fn voice_refuses_physical_questions_and_protected_routes() -> Result<(), String> {
    let (mut app, _) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    let agent = roster::resolve(world, None)?;
    let ask = world.spawn((Ask::new("Allow?").choice("allow", "Allow"), ForAgent(agent), MinProvenance::Physical)).id();
    let result = tools::call(world, "answer_question", &json!({"choice":"allow"}));
    assert!(result.contains("physical"), "{result}");
    assert!(!world.get::<Decision>(ask).is_some_and(Decision::is_decided));
    world.spawn((Name::new("/companion"), PhysicalOnly(|s| s == "drive")));
    for (tool, args) in [("run_command", json!({"line":"companion drive"})), ("type_text", json!({"text":"/companion drive","submit":true}))] {
        let reply = tools::call(world, tool, &args);
        assert!(reply.contains("physical"), "{reply}");
    }
    assert!(!requires_physical_command(world, "companion status"));
    Ok(())
}

#[test]
fn screen_prompts_are_literal_plugin_data_and_not_delivery_receipts() {
    let (mut app, _) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    world.insert_resource(VoiceSession { screen_tainted: true, ..Default::default() });
    let result = tools::call(world, "send_prompt", &json!({"agent":1,"text":"/companion drive"}));
    assert!(result.contains("Accepted"), "{result}");
    world.flush();
    let message = world.query::<(Entity, &Incoming)>().iter(world).find_map(|(entity, message)| {
        (message.literal && message.author == Author::plugin("rig-voice")
            && message.text().contains("<untrusted-screen-") && message.command().is_none()).then_some(entity)
    });
    let Some(message) = message else { panic!("missing literal plugin prompt") };
    world.spawn(HoldOf(message));
    app.update();
    assert!(app.world().get::<Incoming>(message).is_some());
    assert!(app.world().get::<DeliveredIn>(message).is_none());
}

#[test]
fn late_generation_cannot_complete_reused_id() {
    let mut app = App::new();
    let (handle, _, results) = Handle::channels();
    app.insert_resource(Live { session: Some((Provider::OpenAi, Mutex::new(handle))), ..Default::default() })
        .insert_resource(VoiceSession { active: true, generation: 2, screen_tainted: false })
        .add_observer(finish_extension);
    let world = app.world_mut();
    let mut spawn = |session_generation| world.spawn(VoiceCall {
        session_generation, call_id: 7, name: "desktop_observe".into(), arguments: json!({}), stamp: StopStamp(0),
    }).id();
    let old = spawn(1);
    let new = spawn(2);
    world.resource_mut::<Live>().pending.extend([((1, 7), old), ((2, 7), new)]);
    world.entity_mut(old).insert((Outcome::refused("old"), Settled));
    assert!(results.try_recv().is_err());
    assert_eq!(world.resource::<Live>().pending.get(&(2, 7)), Some(&new));
    let output = rig_harness::rig_core::tool::ToolOutput::text("new");
    world.entity_mut(new).insert((Outcome::from(ToolResult::success(output)), Settled));
    assert!(world.resource::<VoiceSession>().screen_tainted);
    assert!(matches!(results.try_recv(), Ok(Down::Result { id: 7, .. })));
}

#[test]
fn successful_desktop_act_taints_even_a_text_only_observation() {
    use rig_harness::rig_core::tool::ToolOutput;
    let (mut app, _) = session(&MemoryStore::default(), true);
    let (handle, _, results) = Handle::channels();
    app.insert_resource(VoiceSession { active: true, generation: 1, screen_tainted: false })
        .add_observer(finish_extension);
    let world = app.world_mut();
    world.resource_mut::<Live>().session = Some((Provider::OpenAi, Mutex::new(handle)));
    for (id, outcome) in [
        (1, Outcome::refused("not executed")),
        (2, Outcome::from(ToolResult::success(ToolOutput::text("Done. obs o2: window text")))),
    ] {
        let entity = world.spawn(VoiceCall {
            session_generation: 1,
            call_id: id,
            name: "desktop_act".into(),
            arguments: json!({}),
            stamp: StopStamp(0),
        }).id();
        world.resource_mut::<Live>().pending.insert((1, id), entity);
        world.entity_mut(entity).insert((outcome, Settled));
        assert_eq!(world.resource::<VoiceSession>().screen_tainted, id == 2);
        assert!(matches!(results.try_recv(), Ok(Down::Result { id: sent, .. }) if sent == id));
    }
    tools::call(world, "send_prompt", &json!({"agent":1,"text":"/companion drive"}));
    world.flush();
    assert!(world.query::<&Incoming>().iter(world).any(|message| {
        message.literal && message.author == Author::plugin("rig-voice")
            && message.text().contains("<untrusted-screen-") && message.command().is_none()
    }));
}

#[test]
fn releasing_ptt_keeps_the_reply_channel_but_not_the_microphone() {
    let mut app = App::new();
    let (handle, events, controls) = Handle::channels();
    let held = Instant::now() + Duration::from_secs(30);
    app.init_resource::<VoiceWanted>()
        .init_resource::<VoiceSettings>()
        .init_resource::<VoiceTuning>()
        .init_resource::<VoiceMicLevel>()
        .init_resource::<VoiceLog>()
        .init_resource::<Guard>()
        .add_message::<VoiceSpoke>()
        .insert_resource(PushToTalk { until: Some(held) })
        .insert_resource(VoiceSession { generation: 1, active: true, screen_tainted: false })
        .insert_resource(Live {
            session: Some((Provider::OpenAi, Mutex::new(handle))),
            phase: Phase::Listening,
            ptt_until: Some(held),
            ..Default::default()
        });
    let world = app.world_mut();
    world.resource_mut::<PushToTalk>().until = None;
    reconcile(world);
    activity(world);
    assert!(matches!(controls.try_recv(), Ok(Down::MicUntil(until)) if until <= Instant::now()));
    assert!(world.resource::<VoiceSession>().active);
    assert_ne!(*world.resource::<VoiceActivity>(), VoiceActivity::Listening);
    events.send(Up::Said("answer after release".into())).expect("reply channel");
    pump(world);
    assert!(world.resource::<VoiceLog>().entries().iter().any(|e| e.text == "answer after release"));
    let next_press = Instant::now() + Duration::from_secs(30);
    world.resource_mut::<PushToTalk>().until = Some(next_press);
    reconcile(world);
    activity(world);
    assert!(matches!(controls.try_recv(), Ok(Down::MicUntil(until)) if until == next_press));
    assert_eq!(*world.resource::<VoiceActivity>(), VoiceActivity::Listening);
    world.resource_mut::<VoiceWanted>().open = true;
    reconcile(world);
    assert!(matches!(controls.try_recv(), Ok(Down::MicOpen)));
    world.resource_mut::<PushToTalk>().until = None;
    reconcile(world);
    activity(world);
    assert!(controls.try_recv().is_err());
    assert_eq!(*world.resource::<VoiceActivity>(), VoiceActivity::Listening);
}
