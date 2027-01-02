#![allow(clippy::panic_in_result_fn)]

use super::*;
use rig_harness::ask::AskPlugin;
use rig_harness::rig_core::Model;
use rig_harness::rig_core::test_utils::MockStreamEvent;
use rig_harness::rig_ecs::spawn::spawn;
use rig_harness_test_support::{
    MemoryStore, ToolOutputs, app_on, calls, log_tool_outputs, reply, run_until, scripted_models,
    start_call,
};
use serde_json::json;
use std::sync::mpsc::Receiver;

/// The tools each agent's last request offered.
#[derive(Resource, Default)]
struct Offered(std::collections::HashMap<Entity, Vec<String>>);

#[derive(Resource, Default)]
struct Reloads(usize);

/// A session whose second agent answers with `boss` and first agent with `coder`.
fn session(
    store: &MemoryStore,
    start: StartReason,
    boss: Vec<Vec<MockStreamEvent>>,
    coder: Vec<Vec<MockStreamEvent>>,
) -> (App, Receiver<()>) {
    let (mut app, wakes) = app_on(store);
    let (boss, coder) = (
        Model::from_stream_turns(boss),
        Model::from_stream_turns(coder),
    );
    let models = scripted_models([("test/boss", &boss), ("test/coder", &coder)]);
    app.insert_resource(models)
        .insert_resource(AppStart(start))
        .init_resource::<Offered>()
        .init_resource::<Reloads>()
        .add_plugins((
            AgentPlugin,
            SessionLogPlugin,
            CurrentAgentPlugin,
            CommandPlugin,
            AskPlugin,
        ))
        .add_command(
            "reload",
            "test",
            |_: In<CommandArgs>, mut reloads: ResMut<Reloads>| reloads.0 += 1,
        )
        .add_systems(
            AgentPass,
            (|requests: Query<(&ForAgent, &ModelRequest), Added<Admitted>>,
              mut offered: ResMut<Offered>| {
                for (agent, request) in &requests {
                    let tools = request.request.tools.iter();
                    let names = tools.map(|tool| tool.name.to_string()).collect();
                    offered.0.insert(agent.0, names);
                }
            })
            .after(PrepareSystems::Edit)
            .in_set(Stage::Prepare),
        );
    app.add_plugins(MultiplexerPlugin);
    install(&mut app);
    if start == StartReason::New {
        spawn_root(
            app.world_mut(),
            (Name::new("main"), ModelChoice("test/coder".into())),
        );
        spawn_root(
            app.world_mut(),
            (
                Name::new("lead"),
                AgentId("lead".into()),
                ModelChoice("test/boss".into()),
                Controls {
                    agents: true,
                    rig: true,
                    screen: false,
                },
            ),
        );
    }
    app.finish();
    app.update();
    (app, wakes)
}

fn boss(world: &mut World) -> Result<Entity, String> {
    roster::resolve(world, Some(2))
}

/// What was said to and by `agent`, joined.
fn said(world: &World, agent: Entity) -> String {
    let said = tools::conversation(world, agent);
    let lines: Vec<_> = said
        .iter()
        .map(|(who, text)| format!("{who}: {text}"))
        .collect();
    lines.join("\n")
}

#[test]
fn controls_are_independent_and_a_granted_agent_can_close() -> Result<(), String> {
    let (mut app, _) = session(&MemoryStore::default(), StartReason::New, vec![], vec![]);
    let world = app.world_mut();
    let me = boss(world)?;
    assert!(find(world).is_none());
    let api = multiplexer::create(world, "", "api", "")?;
    assert!(!allowed(world, api, "send_prompt"));
    let apply = |world: &mut World, args: &str| {
        controls(
            In(CommandArgs {
                agent: api,
                args: args.into(),
                mode: DeliveryMode::Steer,
            }),
            world,
        )
    };
    apply(world, "agents on");
    assert!(allowed(world, api, "send_prompt"));
    assert!(!allowed(world, api, "run_command"));
    apply(world, "screen on");
    assert!(!allowed(world, api, "look"));
    world.insert_resource(Screen);
    assert!(allowed(world, api, "look"));
    apply(world, "agents off");
    assert!(!allowed(world, api, "send_prompt"));
    assert!(allowed(world, api, "look"));
    multiplexer::close(world, 2)?;
    assert_ne!(roster::selected(world), Some(me));
    Ok(())
}

#[test]
fn legacy_grants_are_not_repeated_after_revocation() {
    let mut world = World::new();
    world.insert_resource(AppStart(StartReason::Resumed));
    world.init_resource::<Resuming>();
    let old = spawn_root(&mut world, AgentId("orchestrator".into())).id();
    resume(&mut world);
    assert!(
        world
            .get::<Controls>(old)
            .is_some_and(|s| s.agents && s.rig && s.screen)
    );
    world.entity_mut(old).insert(Controls::default());
    resume(&mut world);
    assert!(
        world
            .get::<Controls>(old)
            .is_some_and(|s| !s.agents && !s.rig && !s.screen)
    );
}

#[test]
fn commands_cannot_change_grants_on_either_agent() -> Result<(), String> {
    let store = MemoryStore::default();
    let (mut app, _) = session(&store, StartReason::New, vec![], vec![]);
    let world = app.world_mut();
    let me = boss(world)?;
    let worker = roster::resolve(world, Some(1))?;
    world.insert_resource(Screen);
    for args in [
        json!({"line":" /controls screen on"}),
        json!({"line":"controls agents on", "agent":1}),
    ] {
        assert!(call(world, me, "run_command", &args).contains("Only the user"));
    }
    assert!(!allowed(world, me, "look"));
    assert!(!allowed(world, worker, "send_prompt"));
    for group in ["agents", "rig"] {
        controls(
            In(CommandArgs {
                agent: me,
                args: format!("{group} off"),
                mode: DeliveryMode::Steer,
            }),
            world,
        );
    }
    app.update();
    drop(app);
    let (mut app, _) = session(&store, StartReason::Resumed, vec![], vec![]);
    let me = boss(app.world_mut())?;
    assert!(
        app.world()
            .get::<Controls>(me)
            .is_some_and(|s| !s.agents && !s.rig && !s.screen)
    );
    Ok(())
}

#[test]
fn it_gives_work_and_is_told_how_it_ends() -> Result<(), String> {
    let order = calls("a", "send_prompt", json!({"agent": 1, "text": "build it"}));
    let (mut app, wakes) = session(
        &MemoryStore::default(),
        StartReason::New,
        vec![order, reply("on it"), reply("all done")],
        vec![reply("compiled cleanly")],
    );
    let me = boss(app.world_mut())?;
    let main = roster::resolve(app.world_mut(), Some(1))?;
    app.world_mut()
        .trigger(Deliver::new(me, "get it built", DeliveryMode::Steer));
    run_until(&mut app, &wakes, |world| {
        said(world, me).contains("compiled cleanly")
            && world.get::<ActiveTurn>(me).is_none()
            && world.get::<Directed>(main).is_none()
    });
    let world = app.world_mut();
    let news = said(world, me);
    assert!(news.contains("Agent 1 (main) finished its turn"), "{news}");
    let work = said(world, main);
    assert!(work.starts_with("agent lead"), "{work}");
    assert!(work.contains("build it"), "{work}");
    let status = roster::status(world, main);
    assert!(status.contains("Last task: build it"), "{status}");

    let mut sections = world.query::<(&PromptSection, &SectionOf)>();
    let told = sections
        .iter(world)
        .filter(|(section, of)| of.0 == main && section.tag == NAME);
    assert_eq!(told.count(), 0);

    let offered = &world.resource::<Offered>().0;
    let has = |agent, tool: &str| {
        offered
            .get(agent)
            .is_some_and(|tools: &Vec<String>| tools.iter().any(|name| name == tool))
    };
    assert!(has(&me, "send_prompt") && has(&me, "run_command"));
    assert!(!has(&main, "send_prompt") && !has(&main, "run_command"));
    Ok(())
}

#[test]
fn it_can_write_to_itself() -> Result<(), String> {
    let order = calls("a", "send_prompt", json!({"agent": 2, "text": "a riddle"}));
    let (mut app, wakes) = session(
        &MemoryStore::default(),
        StartReason::New,
        vec![order, reply("a fixed point"), reply("never said")],
        vec![],
    );
    let me = boss(app.world_mut())?;
    app.world_mut()
        .trigger(Deliver::new(me, "write to yourself", DeliveryMode::Steer));
    run_until(&mut app, &wakes, |world| {
        said(world, me).contains("a fixed point") && world.get::<ActiveTurn>(me).is_none()
    });
    app.update();
    let world = app.world_mut();
    let all = said(world, me);
    assert!(all.contains("agent lead"), "{all}");
    assert!(all.contains("a riddle"), "{all}");
    // The end of its own turn is no news to it.
    assert!(!all.contains("finished its turn"), "{all}");
    assert!(world.get::<ActiveTurn>(me).is_none(), "{all}");
    Ok(())
}

#[test]
fn no_other_agent_can_use_its_tools() -> Result<(), String> {
    let (mut app, wakes) = session(&MemoryStore::default(), StartReason::New, vec![], vec![]);
    let main = roster::resolve(app.world_mut(), Some(1))?;
    app.init_resource::<ToolOutputs>()
        .add_observer(log_tool_outputs);
    let line = json!({"line": "reload"});
    start_call(app.world_mut(), main, ("run_command", "x"), line).ok_or("no call")?;
    run_until(&mut app, &wakes, |world| {
        !world.resource::<ToolOutputs>().0.is_empty()
    });
    let outputs = &app.world().resource::<ToolOutputs>().0;
    let refused = |output: &String| output.contains("does not have this tool");
    assert!(outputs.values().all(refused), "{outputs:?}");
    assert_eq!(app.world().resource::<Reloads>().0, 0);
    Ok(())
}

#[test]
fn it_carries_on_after_the_reload_it_asked_for() -> Result<(), String> {
    let store = MemoryStore::default();
    let reload = calls("a", "run_command", json!({"line": "/reload"}));
    let boss_turns = vec![reload, reply("reloading")];
    let (mut app, wakes) = session(&store, StartReason::New, boss_turns, vec![]);
    let me = boss(app.world_mut())?;
    app.world_mut()
        .trigger(Deliver::new(me, "change yourself", DeliveryMode::Steer));
    run_until(&mut app, &wakes, |world| {
        said(world, me).contains("Agent: reloading") && world.get::<ActiveTurn>(me).is_none()
    });
    app.update();
    assert_eq!(app.world().resource::<Reloads>().0, 1);
    drop(app);

    let (mut app, wakes) = session(
        &store,
        StartReason::Reloaded,
        vec![reply("back again")],
        vec![],
    );
    let me = boss(app.world_mut())?;
    // The agent nobody talked to is still there.
    roster::resolve(app.world_mut(), Some(1))?;
    run_until(&mut app, &wakes, |world| {
        said(world, me).contains("Agent: back again") && world.get::<ActiveTurn>(me).is_none()
    });
    app.update();
    let before = said(app.world(), me);
    assert!(
        before.contains("Rig restarted on the new build"),
        "{before}"
    );
    drop(app);

    // A reload it did not ask for does not wake it.
    let (mut app, _) = session(&store, StartReason::Reloaded, vec![], vec![]);
    let me = boss(app.world_mut())?;
    app.update();
    assert_eq!(said(app.world(), me), before);
    Ok(())
}

#[test]
fn it_is_woken_when_its_rebuild_fails() -> Result<(), String> {
    let (mut app, wakes) = session(
        &MemoryStore::default(),
        StartReason::New,
        vec![reply("mending it")],
        vec![],
    );
    let me = boss(app.world_mut())?;
    app.world_mut().resource_mut::<Resuming>().0 = Some(AgentId("lead".into()));
    let failure = Deliver::new(me, "error: no such type", DeliveryMode::Inform);
    app.world_mut()
        .trigger(failure.with_author(Author::plugin(launcher::BUILD_ORIGIN)));
    run_until(&mut app, &wakes, |world| {
        said(world, me).contains("mending it")
    });
    let news = said(app.world(), me);
    let (error, woken) = (
        news.find("no such type"),
        news.find("rebuild you asked for failed"),
    );
    assert!(error.zip(woken).is_some_and(|(a, b)| a < b), "{news}");
    assert!(app.world().resource::<Resuming>().0.is_none());
    Ok(())
}

#[test]
fn a_rebuild_is_its_own_whatever_agent_it_names() -> Result<(), String> {
    let (mut app, _) = session(&MemoryStore::default(), StartReason::New, vec![], vec![]);
    let world = app.world_mut();
    let me = boss(world)?;
    #[derive(Resource)]
    struct For(Option<Entity>);
    world.insert_resource(For(None));
    app.add_command(
        "update",
        "test",
        |In(args): In<CommandArgs>, mut asked: ResMut<For>| asked.0 = Some(args.agent),
    );
    for agent in [1, 999] {
        let world = app.world_mut();
        world.resource_mut::<For>().0 = None;
        let named = json!({"line": "/update", "agent": agent});
        call(world, me, "run_command", &named);
        assert_eq!(world.resource::<For>().0, Some(me));
        assert!(world.resource::<Resuming>().0.is_some());
    }
    Ok(())
}

#[test]
fn startup_controls_belong_to_an_ordinary_agent() {
    for (table, expected) in [
        ("", "test/coder"),
        ("controls = true", "test/coder"),
        ("model = 'test/boss'", "test/boss"),
        ("model = 'test/unknown'", "test/coder"),
        ("model = 'test/boss'\ncontrols = false", "test/coder"),
    ] {
        let enabled = !table.contains("false");
        let settings = if table.is_empty() {
            String::new()
        } else {
            format!("[orchestrator]\n{table}")
        };
        let (mut app, _) = app_on(&MemoryStore::default());
        let model = Model::from_stream_turns(vec![reply("ready")]);
        app.insert_resource(scripted_models([
            ("test/coder", &model),
            ("test/boss", &model),
        ]))
        .insert_resource(AppStart(StartReason::New))
        .insert_resource(rig_harness::settings::Settings::from_toml(&settings))
        .add_plugins((
            AgentPlugin,
            SessionLogPlugin,
            CurrentAgentPlugin,
            CommandPlugin,
            OrchestratorPlugin,
        ));
        let root = spawn_root(
            app.world_mut(),
            (AgentId("cedar".into()), ModelChoice("test/coder".into())),
        )
        .id();
        app.finish();
        app.update();
        let world = app.world_mut();
        assert_eq!(multiplexer::roots(world), vec![(1, root)]);
        assert_eq!(
            world.get::<ModelChoice>(root).map(|m| m.0.as_str()),
            Some(expected)
        );
        let told = |world: &mut World| {
            world
                .query::<(&PromptSection, &SectionOf)>()
                .iter(world)
                .any(|(s, of)| of.0 == root && s.text.contains("send_prompt"))
        };
        assert_eq!(told(world), enabled);
        assert_eq!(allowed(world, root, "send_prompt"), enabled);
        assert_eq!(allowed(world, root, "run_command"), enabled);
        world.insert_resource(Screen);
        assert_eq!(allowed(world, root, "look"), enabled);
        controls(
            In(CommandArgs {
                agent: root,
                args: "agents off".into(),
                mode: DeliveryMode::Steer,
            }),
            world,
        );
        app.update();
        assert!(!told(app.world_mut()));
        assert!(!allowed(app.world(), root, "send_prompt"));
    }
}

#[test]
fn without_it_no_agent_is_told_of_it() {
    let (mut app, _) = app_on(&MemoryStore::default());
    app.add_plugins((
        AgentPlugin,
        SessionLogPlugin,
        CurrentAgentPlugin,
        CommandPlugin,
    ));
    app.add_plugins(MultiplexerPlugin);
    install(&mut app);
    spawn_root(app.world_mut(), Name::new("main"));
    app.finish();
    app.update();
    let world = app.world_mut();
    let mut sections = world.query::<&PromptSection>();
    assert!(sections.iter(world).all(|section| section.tag != NAME));
}

#[test]
fn it_reaches_sub_agents_and_hears_their_questions_once() -> Result<(), String> {
    let (mut app, wakes) = session(
        &MemoryStore::default(),
        StartReason::New,
        vec![reply("I will ask")],
        vec![],
    );
    let world = app.world_mut();
    let me = boss(world)?;
    let main = roster::resolve(world, Some(1))?;
    let spec = AgentSpec {
        name: "Fix the parser".into(),
        ..Default::default()
    };
    let child = spawn(world, Origin::ChildOf(main), spec).map_err(|why| why.to_string())?;
    let id = world.get::<AgentId>(child).cloned().ok_or("no id")?;
    let status = |world: &mut World, sub: &str| {
        let args = json!({"agent": 1, "sub_agent": sub});
        tools::call(world, me, "agent_status", &args)
    };
    for name in ["fix the parser", id.short()] {
        let said = status(world, name);
        assert!(
            said.starts_with("Sub-agent Fix the parser of agent 1 (main)"),
            "{said}"
        );
    }
    assert!(status(world, "nobody").contains("Fix the parser (id "));

    let sender = world.get::<AgentId>(me).cloned().into_iter().collect();
    world.entity_mut(main).insert(Directed(sender));
    world.spawn((Ask::yes_no("rewrite it?"), ForAgent(child)));
    run_until(&mut app, &wakes, |world| {
        said(world, me).contains("I will ask")
    });
    for _ in 0..3 {
        app.update();
    }
    let world = app.world_mut();
    assert_eq!(said(world, me).matches("rewrite it?").count(), 1);
    let answer = json!({"choice": "yes"});
    let answered = tools::call(world, me, "answer_question", &answer);
    assert!(answered.contains("Answered."), "{answered}");
    Ok(())
}

#[test]
fn a_command_runs_for_the_caller_unless_an_agent_is_named() -> Result<(), String> {
    #[derive(Resource, Default)]
    struct Ran(Vec<Entity>);
    let (mut app, _) = session(&MemoryStore::default(), StartReason::New, vec![], vec![]);
    app.init_resource::<Ran>().add_command(
        "mark",
        "test",
        |args: In<CommandArgs>, mut ran: ResMut<Ran>| ran.0.push(args.agent),
    );
    let world = app.world_mut();
    let me = boss(world)?;
    let api = multiplexer::create(world, "", "api", "")?;
    // The agent on screen is not taken for the one meant.
    multiplexer::select(world, 1);
    let mine = tools::call(world, me, "run_command", &json!({"line": "mark"}));
    assert!(mine.contains("for agent 2 ("), "{mine}");
    let named = json!({"line": "mark", "agent": 3});
    let named = tools::call(world, me, "run_command", &named);
    assert!(named.contains("for agent 3 (api)"), "{named}");
    assert_eq!(world.resource::<Ran>().0, [me, api]);
    Ok(())
}

#[test]
fn only_a_rebuild_is_carried_on_from() {
    let asks = |line: &str| rebuilds(&json!({ "line": line }));
    assert_eq!(asks("/reload"), Some(true));
    assert_eq!(asks(" update"), Some(true));
    assert_eq!(asks("reload cancel"), Some(false));
    assert_eq!(asks("reloading"), None);
    assert_eq!(asks(""), None);
}
