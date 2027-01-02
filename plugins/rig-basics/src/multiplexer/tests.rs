#![allow(clippy::panic_in_result_fn)]

mod close;
mod navigate;
mod rename;
#[cfg(unix)]
mod workspace;

use super::*;
use crate::multiplexer;
use crate::orchestrator::tools;
use rig_harness::ask::AskPlugin;
use rig_harness::pick::Picker;
use rig_harness::rig_core::Model;
use rig_harness::rig_core::message::{self, AssistantContent, AssistantMessage};
use rig_harness::settings::Settings;
use rig_harness_test_support::{MemoryStore, app_on, reply, run_until, scripted_models};
use serde_json::{Value, json};
use std::sync::mpsc::Receiver;

/// The sender exists only for this call.
fn call(world: &mut World, name: &str, arguments: &Value) -> String {
    let me = world.spawn(AgentId("sender".into())).id();
    let output = tools::call(world, me, name, arguments);
    world.despawn(me);
    output
}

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
        MultiplexerPlugin,
    ));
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
    (app, wakes)
}

fn create(world: &mut World, name: &str, number: usize) -> Result<Entity, String> {
    let result = call(world, "new_agent", &json!({"name":name}));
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
    call(world, "switch_agent", &json!({"agent":2}));
    call(world, "switch_agent", &json!({"agent":4}));
    let sent = call(
        world,
        "send_prompt",
        &json!({"agent":2,"text":"check build"}),
    );
    assert!(
        sent.contains("Sent to agent 2 (api)") && sent.contains("Selected: agent 4 (ui)"),
        "{sent}"
    );
    run_until(&mut app, &wakes, |world| {
        tools::conversation(world, api).len() >= 2 && world.get::<ActiveTurn>(api).is_none()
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
    let status = call(world, "agent_status", &json!({"agent":2}));
    assert!(
        status.contains("check build") && status.contains("compiled cleanly"),
        "{status}"
    );
    assert!(!call(world, "read_conversation", &json!({})).contains("check build"));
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
    let open = roster::questions(world);
    let id = |entity| {
        open.iter()
            .find(|q| q.entity == entity)
            .map(|q| &q.id)
            .ok_or("missing question")
    };
    let (a, b) = (id(first)?, id(second)?);
    assert_ne!(a, b);
    let bar = multiplexer::bar(world);
    assert!(
        bar.contains(&format!("[1:main?{a}]")) && bar.contains(&format!("2:api?{b}")),
        "{bar}"
    );
    let refused = call(world, "answer_question", &json!({"choice":"yes"}));
    assert!(refused.contains(a) && refused.contains(b));
    let status = call(world, "agent_status", &json!({"agent":2}));
    assert!(status.contains(b) && status.contains("worker: waiting on a question"));
    let answer = |world: &World, entity| {
        world
            .get::<Decision>(entity)
            .and_then(Decision::get)
            .and_then(Answer::of)
    };
    assert_eq!(answer(world, first), None);
    assert_eq!(answer(world, second), None);
    call(
        world,
        "answer_question",
        &json!({"question":b,"choice":"no"}),
    );
    call(
        world,
        "answer_question",
        &json!({"question":b,"choice":"no"}),
    );
    assert_eq!(answer(world, first), None);
    call(
        world,
        "answer_question",
        &json!({"question":a,"choice":"yes"}),
    );
    assert_eq!(answer(world, first), Some(Answer::choice("yes")));
    assert_eq!(answer(world, second), Some(Answer::choice("no")));
    world.resource_mut::<ShownAgent>().0 = Some(child);
    assert_eq!(roster::selected(world), Some(api));
    Ok(())
}

#[test]
fn invalid_closed_and_missing_addresses_never_redirect() -> Result<(), String> {
    let (mut app, _) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    let main = roster::selected(world);
    let bad = call(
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
            let result = call(world, name, &json!({"agent":number,"text":"never"}));
            assert!(
                result.contains("Unknown or closed")
                    && result.contains("Agent 1 (main) [selected]"),
                "{result}"
            );
        }
    }
    call(world, "send_prompt", &json!({"text":"never"}));
    assert_eq!(roster::selected(world), main);
    assert!(world.query::<&Incoming>().iter(world).next().is_none());
    Ok(())
}

#[test]
fn one_agent_defaults() -> Result<(), String> {
    let (mut app, wakes) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    let main = roster::resolve(world, None)?;
    let q = world.spawn((Ask::yes_no("go?"), ForAgent(main))).id();
    call(world, "answer_question", &json!({"choice":"yes"}));
    assert!(world.get::<Decision>(q).is_some_and(Decision::is_decided));
    let stop = call(world, "stop_turn", &json!({"agent":1}));
    assert!(stop.contains("agent 1") && stop.contains("nothing to stop"));
    call(world, "send_prompt", &json!({"agent":1,"text":"build"}));
    run_until(&mut app, &wakes, |world| {
        tools::conversation(world, main).len() >= 2
    });
    let text = call(app.world_mut(), "read_conversation", &json!({}));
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
    let text = roster::roster(world);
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
    call(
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
    let result = call(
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
        call(
            world,
            "send_prompt",
            &json!({"agent":number, "text":"build"}),
        );
    }
    app.update();
    let world = app.world_mut();
    assert!(world.get::<ActiveTurn>(api).is_some());
    assert!(world.get::<ActiveTurn>(main).is_some());
    let refused = call(world, "stop_turn", &json!({}));
    assert!(
        refused.contains("An agent number is required.")
            && refused.contains("Agent 1 (main) [selected] — thinking")
            && refused.contains("Agent 2 (api) — thinking"),
        "{refused}"
    );
    app.update();
    let world = app.world_mut();
    assert!(world.get::<ActiveTurn>(api).is_some());
    assert!(world.get::<ActiveTurn>(main).is_some());
    let stopped = call(world, "stop_turn", &json!({"agent":2}));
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
    let asked = content.as_tool_call().ok_or("not a tool")?.clone();
    let reply = AssistantMessage::new(vec![content]);
    let mut log = world
        .get_mut::<Conversation>(main)
        .ok_or("no conversation")?;
    log.push(message::Message::Assistant(reply));
    let tool = world
        .spawn((ForAgent(main), ToolRequest { call: asked }))
        .id();
    let open = call(world, "agent_status", &json!({}));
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
    let recent = call(world, "agent_status", &json!({}));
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
    let bad = call(world, "new_agent", &json!({"directory":missing}));
    assert!(bad.contains("Not a directory"), "{bad}");
    for (number, directory) in [(2, "~"), (3, "~/.")] {
        let result = call(world, "new_agent", &json!({"directory":directory}));
        assert!(result.contains("Created"), "{result}");
        let agent = roster::resolve(world, Some(number))?;
        assert_eq!(world.get::<WorkDir>(agent).map(|dir| &dir.0), Some(&home));
    }
    Ok(())
}

#[test]
fn last_dispatch_is_not_the_selection_or_a_refused_send() -> Result<(), String> {
    let store = MemoryStore::default();
    let (mut app, wakes) = session(&store, true);
    let world = app.world_mut();
    let api = create(world, "api", 2)?;
    call(world, "switch_agent", &json!({"agent":2}));
    let result = call(world, "send_prompt", &json!({"agent":2,"text":"build"}));
    assert!(
        result.contains("Sent to agent 2 (api). Selected: agent 2 (api)."),
        "{result}"
    );
    call(world, "switch_agent", &json!({"agent":1}));
    call(world, "send_prompt", &json!({"agent":1,"text":""}));
    let result = call(world, "list_agents", &json!({}));
    assert!(
        result.contains("Agent 1 (main) [selected]")
            && result.contains("Last task you sent: to agent 2 (api)."),
        "{result}"
    );
    run_until(&mut app, &wakes, |world| {
        tools::conversation(world, api).len() >= 2
    });
    drop(app);
    let (mut resumed, _) = session(&store, false);
    let resumed = roster::roster(resumed.world_mut());
    assert!(resumed.contains("Last task you sent: to agent 2 (api)."));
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
    assert!(multiplexer::resolve(world, 2).is_none());
    assert!(multiplexer::resolve(world, 0).is_none());
    Ok(())
}

#[test]
fn the_settings_form_knows_the_actual_bindings_even_when_a_key_is_disabled() {
    let mut app = App::new();
    app.insert_resource(Settings::from_toml("[multiplexer]\nnext=''"))
        .add_setting::<Keys>("multiplexer");
    let settings = app.world().resource::<Settings>();
    let fields: Vec<_> = settings
        .sections(settings)
        .into_iter()
        .flat_map(|s| s.fields)
        .collect();
    assert_eq!(fields.len(), 9);
    assert!(fields.iter().all(|f| !f.description.is_empty()));
    assert!(fields.iter().any(|f| f.path == ["multiplexer", "next"]
        && f.value == Some(json!(""))
        && f.default == "f7"));
    assert!(
        fields
            .iter()
            .any(|f| f.path == ["multiplexer", "notify"] && f.default == true && f.value.is_none())
    );
    assert_eq!(app.world().resource::<Keys>().next, "");
}

#[test]
fn standing_first_survives_resume_without_switching_or_renumbering() -> Result<(), String> {
    use rig_harness::rig_ecs::commands::run_chosen;
    let store = MemoryStore::default();
    let (mut app, _) = session(&store, true);
    let world = app.world_mut();
    let main = roster::resolve(world, Some(1))?;
    let api = create(world, "api", 2)?;
    run_chosen(main, "agent first 2").apply(world);
    assert_eq!(roots(world), [(2, api), (1, main)]);
    assert_eq!(selected(world), Some(main));
    app.update();
    drop(app);

    let (mut app, _) = session(&store, false);
    let world = app.world_mut();
    let main = roster::resolve(world, Some(1))?;
    let api = roster::resolve(world, Some(2))?;
    assert_eq!(roots(world), [(2, api), (1, main)]);
    assert_eq!(rig_harness::roster::first_ordinary(world), Some(main));
    run_chosen(main, "agent first off").apply(world);
    assert_eq!(roots(world), [(1, main), (2, api)]);
    Ok(())
}
