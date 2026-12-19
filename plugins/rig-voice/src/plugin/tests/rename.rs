use super::*;
use crate::workspaces;
use rig_harness::rig_ecs::commands::run_chosen;

fn rename(world: &mut World, number: usize, name: &str) -> String {
    tools::call(
        world,
        "rename_agent",
        &json!({"agent": number, "name": name}),
    )
}

fn name(world: &World, agent: Entity) -> String {
    world
        .get::<Name>(agent)
        .map(Name::to_string)
        .unwrap_or_default()
}

#[test]
fn a_rename_keeps_the_address_and_survives_a_restart() -> Result<(), String> {
    let store = MemoryStore::default();
    let (mut app, _) = session(&store, true);
    let world = app.world_mut();
    let main = roster::resolve(world, None)?;
    let api = create(world, "api", 2)?;
    let id = world.get::<AgentId>(api).cloned().ok_or("missing id")?;

    // A background orchestrator is renamed without moving the view.
    let said = rename(world, 2, "  billing   api ");
    assert_eq!(said, "Renamed agent 2 to billing api.");
    assert_eq!(name(world, api), "billing api");
    assert_eq!(workspaces::resolve(world, 2), Some(api));
    assert_eq!(world.get::<AgentId>(api), Some(&id));
    assert_eq!(roster::selected(world), Some(main));
    assert!(roster::roster(world).contains("Agent 2 (billing api)"));
    assert!(workspaces::bar(world).contains("2:billing api"));
    app.update();
    drop(app);

    let (mut app, _) = session(&store, false);
    let world = app.world_mut();
    let restored = roster::resolve(world, Some(2))?;
    assert_eq!(world.get::<AgentId>(restored), Some(&id));
    assert_eq!(name(world, restored), "billing api");
    Ok(())
}

#[test]
fn the_command_renames_the_shown_agent_or_a_numbered_one() -> Result<(), String> {
    let (mut app, _) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    let main = roster::resolve(world, None)?;
    let api = create(world, "api", 2)?;
    let child =
        spawn(world, Origin::ChildOf(api), AgentSpec::default()).map_err(|e| e.to_string())?;

    // With no number, the agent on screen: here an orchestrator.
    run_chosen(main, "orchestrator rename front desk").apply(world);
    assert_eq!(name(world, main), "front desk");

    // A sub-agent on screen is renamed itself, not its orchestrator.
    world.resource_mut::<ShownAgent>().0 = Some(child);
    run_chosen(child, "orchestrator rename reviewer").apply(world);
    assert_eq!(name(world, child), "reviewer");
    assert_eq!(name(world, api), "api");
    assert!(roster::roster(world).contains("Sub-agent reviewer"));

    // A number before the name addresses that orchestrator instead.
    run_chosen(child, "orchestrator rename 1 lobby").apply(world);
    assert_eq!(name(world, main), "lobby");
    assert_eq!(name(world, child), "reviewer");
    assert_eq!(world.resource::<ShownAgent>().0, Some(child));
    Ok(())
}

#[test]
fn a_refused_rename_changes_nothing() -> Result<(), String> {
    let (mut app, _) = session(&MemoryStore::default(), true);
    let world = app.world_mut();
    let main = roster::resolve(world, None)?;
    let api = create(world, "api", 2)?;
    let long = "x".repeat(41);
    for (bad, why) in [
        ("", "Give the new name"),
        (" \t\n", "Give the new name"),
        ("7", "agent number"),
        (long.as_str(), "at most 40"),
    ] {
        let said = rename(world, 2, bad);
        assert!(said.contains(why), "{bad:?}: {said}");
        assert_eq!(name(world, api), "api");
    }
    assert!(rename(world, 9, "ghost").contains("Unknown or closed"));
    let said = tools::call(world, "rename_agent", &json!({"name": "nobody"}));
    assert!(said.contains("number is required"), "{said}");

    // A lone number is not a name for the shown agent either.
    run_chosen(main, "orchestrator rename 2").apply(world);
    assert_eq!(
        (name(world, main), name(world, api)),
        ("main".into(), "api".into())
    );

    // A closed number is never renamed, and no later agent inherits it.
    let closed = tools::call(world, "close_agent", &json!({"agent": 2}));
    assert!(closed.starts_with("Closed"), "{closed}");
    assert!(rename(world, 2, "revived").contains("Unknown or closed"));
    Ok(())
}
