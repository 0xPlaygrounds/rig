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
