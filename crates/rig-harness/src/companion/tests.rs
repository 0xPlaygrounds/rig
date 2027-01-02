use super::*;
use crate::roster::RosterPlugin;
use rig_ecs::spawn::spawn_root;

fn id(name: &str) -> AgentId {
    AgentId(name.to_owned())
}

fn app(agents: &[&str]) -> App {
    let mut app = App::new();
    app.add_plugins(RosterPlugin);
    add_near(&mut app);
    for name in agents {
        spawn_root(app.world_mut(), id(name));
    }
    app.update();
    app
}

fn near(app: &mut App) -> Option<String> {
    let mut agents = app
        .world_mut()
        .query_filtered::<(Entity, &AgentId), With<Agent>>();
    let companion = app.world().resource::<Companion>();
    let near = companion.near(agents.iter(app.world()))?;
    app.world().get::<AgentId>(near).map(|id| id.0.clone())
}

#[test]
fn the_first_agent_is_near_and_the_one_of_an_old_session_before_it() {
    assert_eq!(near(&mut app(&["a", "b"])).as_deref(), Some("a"));
    let old = near(&mut app(&["a", "orchestrator"]));
    assert_eq!(old.as_deref(), Some("orchestrator"));
    assert_eq!(near(&mut app(&[])), None);
}

/// What is said to the one before is for it, whoever comes after.
#[test]
fn another_near_agent_is_a_turn_and_the_one_before_keeps_its_words() {
    let mut app = app(&["a", "b"]);
    let begun = app.world().resource::<Companion>().clone();
    let mut agents = app.world_mut().query::<(Entity, &AgentId)>();
    let first = id("a").find_in(agents.iter(app.world()));
    let Some(first) = first else {
        return assert!(first.is_some());
    };
    app.world_mut().despawn(first);
    app.update();
    assert_eq!(near(&mut app).as_deref(), Some("b"));
    let now = app.world().resource::<Companion>().clone();
    assert!(!now.is_still(&begun));
    assert!(begun.is_near(&id("a")) && !begun.is_near(&id("b")));
}
