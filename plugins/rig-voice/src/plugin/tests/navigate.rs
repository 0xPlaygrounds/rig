use super::*;
use crate::workspaces::{self, Unseen};
use rig_harness::rig_ecs::commands::run_chosen;

fn labels(tabs: &[workspaces::Tab]) -> Vec<(&str, bool)> {
    tabs.iter()
        .map(|tab| (tab.label.as_str(), tab.current))
        .collect()
}

#[test]
fn the_view_returns_to_the_last_workspace_and_goes_where_it_is_needed() -> Result<(), String> {
    let (mut app, wakes) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    let main = roster::resolve(world, None)?;
    let api = create(world, "api", 2)?;
    let docs = create(world, "docs", 3)?;
    app.update();
    let world = app.world_mut();
    assert!(workspaces::last(world).is_err(), "nowhere was shown before");
    assert!(
        workspaces::attention(world).is_err(),
        "nobody needs anything"
    );

    workspaces::select(world, 3);
    app.update();
    assert_eq!(workspaces::last(app.world_mut())?, main);
    app.update();
    assert_eq!(workspaces::last(app.world_mut())?, docs);
    app.update();

    // A workspace that finishes off screen is marked until it is looked at.
    tools::call(
        app.world_mut(),
        "send_prompt",
        &json!({"agent":2,"text":"check build"}),
    );
    run_until(&mut app, &wakes, |world| {
        tools::conversation(world, api).len() >= 2 && world.get::<ActiveTurn>(api).is_none()
    });
    app.update();
    let world = app.world_mut();
    assert!(world.get::<Unseen>(api).is_some());
    assert!(world.get::<Unseen>(docs).is_none());
    let bar = workspaces::bar(world);
    assert!(bar.contains("2:api*") && bar.contains("[3:docs]"), "{bar}");

    // A question comes before a finished turn.
    let ask = world.spawn((Ask::yes_no("deploy?"), ForAgent(main))).id();
    assert_eq!(workspaces::attention(world)?, main);
    world.despawn(ask);
    app.update();
    assert_eq!(workspaces::attention(app.world_mut())?, api);
    app.update();
    let world = app.world_mut();
    assert!(world.get::<Unseen>(api).is_none(), "seen once shown");
    assert!(!workspaces::bar(world).contains('*'));
    assert!(workspaces::attention(world).is_err());

    // A closed workspace is not returned to.
    workspaces::select(world, 3);
    app.update();
    let closed = tools::call(app.world_mut(), "close_agent", &json!({"agent": 2}));
    assert!(closed.starts_with("Closed"), "{closed}");
    assert!(workspaces::last(app.world_mut()).is_err());
    assert_eq!(roster::selected(app.world()), Some(docs));
    Ok(())
}

#[test]
fn the_agents_of_a_workspace_are_its_tabs() -> Result<(), String> {
    let (mut app, _) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    let main = roster::resolve(world, None)?;
    let api = create(world, "api", 2)?;
    let spec = |name: &str| AgentSpec {
        name: name.into(),
        ..Default::default()
    };
    let lint = spawn(world, Origin::ChildOf(api), spec("lint")).map_err(|e| e.to_string())?;
    let test = spawn(world, Origin::ChildOf(api), spec("test")).map_err(|e| e.to_string())?;
    let deep = spawn(world, Origin::ChildOf(lint), spec("deep")).map_err(|e| e.to_string())?;

    // A workspace with no sub-agent has no tabs to move between.
    assert!(workspaces::cycle_tab(world, true).is_err());
    assert!(workspaces::agent_tabs(world).is_empty());

    // Each parent before the agents it spawned, in the order it spawned them.
    workspaces::select(world, 2);
    assert_eq!(workspaces::tree(world, api), [api, lint, deep, test]);
    for expected in [lint, deep, test, api] {
        assert_eq!(workspaces::cycle_tab(world, true)?, expected);
        assert_eq!(world.resource::<ShownAgent>().0, Some(expected));
        assert_eq!(roster::selected(world), Some(api), "the workspace stays");
    }
    assert_eq!(workspaces::cycle_tab(world, false)?, test);

    // The row shows the orchestrator, the agent on screen and who asks;
    // the idle rest is counted.
    let ask = world.spawn((Ask::yes_no("ship?"), ForAgent(deep))).id();
    let tabs = workspaces::agent_tabs(world);
    let shown = labels(&tabs);
    assert_eq!(shown.first(), Some(&("api", false)));
    assert!(shown.iter().any(|(label, _)| label.starts_with("deep?q")));
    assert!(shown.contains(&("test", true)), "{shown:?}");
    assert_eq!(shown.last(), Some(&("+1 idle", false)));
    world.despawn(ask);
    assert_eq!(roster::selected(world), Some(api));
    assert_ne!(roster::selected(world), Some(main));
    Ok(())
}

#[test]
fn the_command_sends_to_a_numbered_workspace_without_moving_the_view() -> Result<(), String> {
    let (mut app, wakes) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    let main = roster::resolve(world, None)?;
    let api = create(world, "api", 2)?;
    run_chosen(main, "orchestrator send 2 check   the build").apply(world);
    run_until(&mut app, &wakes, |world| {
        tools::conversation(world, api).len() >= 2 && world.get::<ActiveTurn>(api).is_none()
    });
    let world = app.world_mut();
    let said = tools::conversation(world, api);
    let first = said.first().map(|(_, text)| text.as_str());
    assert_eq!(first, Some("check   the build"), "{said:?}");
    assert_eq!(roster::selected(world), Some(main));
    assert!(tools::conversation(world, main).is_empty());

    // A number that is not a live workspace sends nothing anywhere.
    run_chosen(main, "orchestrator send 9 hello").apply(world);
    app.update();
    assert_eq!(tools::conversation(app.world_mut(), api).len(), 2);
    Ok(())
}

/// The terminal view with the workspace controls, drawn to a test screen.
fn screen(width: u16, height: u16) -> App {
    let (mut app, _) = app_on(&MemoryStore::default());
    let model = Model::from_stream_turns([reply("received")]);
    app.insert_resource(scripted_models([("test/model", &model)]))
        .insert_resource(Invoked::default())
        .add_plugins((
            AgentPlugin,
            SessionLogPlugin,
            CurrentAgentPlugin,
            CommandPlugin,
            AskPlugin,
            rig_harness::pick::PickPlugin,
            rig_tui::TuiPlugin,
            rig_tui::status::StatusLinePlugin,
        ))
        .init_resource::<Live>()
        .init_resource::<VoiceLog>()
        .init_resource::<workspaces::Keys>();
    roster::install(&mut app);
    workspaces::install(&mut app);
    workspaces::install_bar(&mut app);
    spawn_root(
        app.world_mut(),
        (Name::new("main"), ModelChoice("test/model".into())),
    );
    app.finish();
    rig_tui::add_view(&mut app);
    app.insert_resource(rig_tui::TuiTestScreen::new(width, height));
    app.update();
    app
}

/// The screen's rows after the frames that settle a change.
fn rows(app: &mut App) -> Vec<String> {
    app.update();
    app.update();
    app.world().resource::<rig_tui::TuiTestScreen>().rows()
}

/// The rows that show `label`.
fn rows_with(rows: &[String], label: &str) -> Vec<usize> {
    let found = rows
        .iter()
        .enumerate()
        .filter(|(_, row)| row.contains(label));
    found.map(|(at, _)| at).collect()
}

#[test]
fn the_bar_is_drawn_in_rows_of_its_own_under_the_input() -> Result<(), String> {
    let mut app = screen(72, 20);
    let drawn = rows(&mut app);
    let none: [usize; 0] = [];
    assert_eq!(
        rows_with(&drawn, "1:main"),
        none,
        "one workspace: {drawn:?}"
    );

    let api = create(app.world_mut(), "api", 2)?;
    let drawn = rows(&mut app);
    let last = drawn.len().saturating_sub(1);
    // One row, the bottom one, and nothing of it in the status line above.
    assert_eq!(rows_with(&drawn, "1:main"), [last], "{drawn:?}");
    assert_eq!(rows_with(&drawn, "2:api"), [last], "{drawn:?}");

    // A sub-agent on screen adds the agents' row under the workspaces' row.
    let spec = AgentSpec {
        name: "reviewer".into(),
        ..Default::default()
    };
    let child = spawn(app.world_mut(), Origin::ChildOf(api), spec).map_err(|e| e.to_string())?;
    workspaces::select(app.world_mut(), 2);
    app.world_mut().resource_mut::<ShownAgent>().0 = Some(child);
    let drawn = rows(&mut app);
    let last = drawn.len().saturating_sub(1);
    assert_eq!(
        rows_with(&drawn, "2:api/child"),
        [last.saturating_sub(1)],
        "{drawn:?}"
    );
    assert_eq!(rows_with(&drawn, "reviewer"), [last], "{drawn:?}");

    // Back to one workspace, the bar goes away.
    workspaces::select(app.world_mut(), 1);
    let closed = tools::call(app.world_mut(), "close_agent", &json!({"agent": 2}));
    assert!(closed.starts_with("Closed"), "{closed}");
    let drawn = rows(&mut app);
    assert_eq!(rows_with(&drawn, "1:main"), none, "{drawn:?}");
    Ok(())
}

#[test]
fn a_bar_wider_than_the_terminal_keeps_the_current_workspace_in_view() -> Result<(), String> {
    let mut app = screen(40, 20);
    for number in 2..=9 {
        create(app.world_mut(), &format!("workspace-{number}"), number)?;
    }
    for (number, cut_before, cut_after) in [(1, false, true), (5, true, true), (9, true, false)] {
        workspaces::select(app.world_mut(), number);
        let drawn = rows(&mut app);
        let bar = drawn.last().cloned().unwrap_or_default();
        let current = match number {
            1 => "1:main".to_owned(),
            _ => format!("{number}:workspace-{number}"),
        };
        assert!(bar.contains(&current), "{number}: {bar:?}");
        assert_eq!(bar.contains('‹'), cut_before, "{number}: {bar:?}");
        assert_eq!(bar.contains('›'), cut_after, "{number}: {bar:?}");
    }
    Ok(())
}

#[test]
fn the_terminal_is_asked_to_notify_once_for_a_background_question() -> Result<(), String> {
    let mut app = screen(72, 20);
    let api = create(app.world_mut(), "api", 2)?;
    let asked = |app: &App| {
        let written = app.world().resource::<rig_tui::TuiTestScreen>().written();
        String::from_utf8_lossy(written)
            .matches("\u{1b}]9;")
            .count()
    };
    rows(&mut app);
    assert_eq!(asked(&app), 0);
    let ask = app
        .world_mut()
        .spawn((Ask::yes_no("deploy?"), ForAgent(api)))
        .id();
    rows(&mut app);
    rows(&mut app);
    assert_eq!(asked(&app), 1, "once, however many frames pass");
    // A question of the workspace on screen needs no notification.
    app.world_mut().despawn(ask);
    let main = roster::resolve(app.world_mut(), Some(1))?;
    app.world_mut()
        .spawn((Ask::yes_no("here?"), ForAgent(main)));
    rows(&mut app);
    assert_eq!(asked(&app), 1);
    Ok(())
}
