use super::*;
use bevy_app::TaskPoolPlugin;
use bevy_reflect::TypePath;

#[test]
fn keeps_the_original_multiplexer_key() {
    assert_eq!(Seats::type_path(), "rig_voice::roster::Seats");
}

#[test]
fn numbering_joins_only_live_seats_in_address_order() {
    let [first, absent, last, child] =
        ["first", "absent", "last", "child"].map(|s| AgentId(s.into()));
    let seats = Seats(vec![
        Some(first.clone()),
        None,
        Some(absent),
        Some(last.clone()),
    ]);
    let rows = [(&last, "z"), (&child, "skip"), (&first, "a")];
    assert_eq!(
        seats.numbered(rows).collect::<Vec<_>>(),
        [(1, "a"), (4, "z")]
    );
}

#[test]
fn retirement_reserves_the_number_even_when_the_id_is_reused() {
    let mut app = App::new();
    let id = AgentId("first".into());
    let first = spawn_root(app.world_mut(), id.clone()).id();
    app.add_plugins((TaskPoolPlugin::default(), AgentPlugin, RosterPlugin));
    app.update();
    let world = app.world_mut();
    assert_eq!(world.resource::<Seats>().id(1), Some(&id));
    world.trigger(Retire { entity: first });
    world.flush();
    spawn_root(world, id.clone());
    let seats = world.resource::<Seats>();
    assert_eq!(seats.id(0), None);
    assert_eq!(seats.id(1), None);
    assert_eq!(seats.id(2), Some(&id));
    assert_eq!(seats.number(&id), Some(2));
}

#[test]
fn no_reserved_number_or_special_root() {
    let mut app = App::new();
    let first = spawn_root(app.world_mut(), AgentId("first".into())).id();
    let old = spawn_root(app.world_mut(), AgentId("orchestrator".into())).id();
    app.add_plugins((TaskPoolPlugin::default(), AgentPlugin, RosterPlugin));
    app.update();
    let world = app.world_mut();
    assert_eq!(first_ordinary(world), Some(first));
    world.trigger(Retire { entity: first });
    world.flush();
    assert_eq!(first_ordinary(world), Some(old));
    for n in 3..=34 {
        let id = AgentId(format!("agent-{n}"));
        spawn_root(world, id.clone());
        assert_eq!(world.resource::<Seats>().number(&id), Some(n));
    }
}
