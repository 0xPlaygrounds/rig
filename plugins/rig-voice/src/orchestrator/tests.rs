use super::*;
use rig_harness::ask::AskPlugin;
use rig_harness::rig_core::Model;
use rig_harness::rig_core::test_utils::MockStreamEvent;
use rig_harness::rig_ecs::StartupSystems;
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

/// A session whose 33 answers with `boss` and first agent with `coder`.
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
        .insert_resource(OrchestratorSettings {
            model: Some("test/boss".into()),
        })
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
        .add_systems(Startup, seat.after(StartupSystems::FirstAgent))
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
    roster::install(&mut app);
    multiplexer::install(&mut app);
    install(&mut app);
    if start == StartReason::New {
        spawn_root(
            app.world_mut(),
            (Name::new("main"), ModelChoice("test/coder".into())),
        );
    }
    app.finish();
    app.update();
    (app, wakes)
}

fn boss(world: &mut World) -> Result<Entity, String> {
    find(world).ok_or_else(|| "no orchestrator".to_owned())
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
fn it_comes_first_is_shown_and_stays() -> Result<(), String> {
    let (mut app, _) = session(&MemoryStore::default(), StartReason::New, vec![], vec![]);
    let world = app.world_mut();
    let me = boss(world)?;
    assert_eq!(world.resource::<ShownAgent>().0, Some(me));
    assert_eq!(multiplexer::bar(world), "[33:orchestrator] 1:main");
    let model = |world: &World, agent| world.get::<ModelChoice>(agent).map(|model| model.0.clone());
    assert_eq!(model(world, me).as_deref(), Some("test/boss"));

    // A new agent is like the first one, not like 33.
    let api = multiplexer::create(world, "", "api", "")?;
    assert_eq!(multiplexer::number(world, api), Some(2));
    assert_eq!(model(world, api).as_deref(), Some("test/coder"));

    // It stays open, and the agent beside a closed one is shown.
    let refused = tools::call(world, me, "close_agent", &json!({"agent": 33}));
    assert!(refused.contains("stays open"), "{refused}");
    multiplexer::select(world, 1);
    multiplexer::close(world, 1)?;
    assert_eq!(roster::selected(world), Some(api));
    multiplexer::close(world, 2)?;
    assert_eq!(roster::selected(world), Some(me));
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
    assert!(work.starts_with("agent orchestrator"), "{work}");
    assert!(work.contains("build it"), "{work}");
    let status = roster::status(world, main);
    assert!(status.contains("Last task: build it"), "{status}");

    // The coding agent is told that 33 speaks for the user.
    let mut sections = world.query::<(&PromptSection, &SectionOf)>();
    let told = sections
        .iter(world)
        .filter(|(section, of)| of.0 == main && section.text == FOR_THE_USER);
    assert_eq!(told.count(), 1);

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
    let order = calls("a", "send_prompt", json!({"agent": 33, "text": "a riddle"}));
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
    assert!(all.contains("agent orchestrator"), "{all}");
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
    let refused = |output: &String| output.contains("Only the orchestrator");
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
    app.world_mut().resource_mut::<Resuming>().0 = true;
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
    assert!(!app.world().resource::<Resuming>().0);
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
        assert!(world.resource::<Resuming>().0);
    }
    Ok(())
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
    roster::install(&mut app);
    multiplexer::install(&mut app);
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

    world.entity_mut(main).insert(Directed);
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
fn a_command_runs_for_33_unless_an_agent_is_named() -> Result<(), String> {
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
    assert!(mine.contains("for agent 33 ("), "{mine}");
    let named = json!({"line": "mark", "agent": 2});
    let named = tools::call(world, me, "run_command", &named);
    assert!(named.contains("for agent 2 (api)"), "{named}");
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
