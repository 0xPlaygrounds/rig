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
fn the_orchestrator_comes_first_and_its_number_goes_to_nobody_else() {
    let mut seats = Seats::default();
    let ids: Vec<_> = (1..=34).map(|n| AgentId(format!("agent-{n}"))).collect();
    seats.assign(&ORCHESTRATOR_ID);
    assert!(seats.0.is_empty());
    for id in &ids {
        seats.assign(id);
    }
    let numbers: Vec<_> = ids.iter().filter_map(|id| seats.number(id)).collect();
    assert_eq!(numbers, (1..=32).chain([34, 35]).collect::<Vec<_>>());
    assert_eq!(seats.id(ORCHESTRATOR_SEAT), Some(&*ORCHESTRATOR_ID));
    let live = ids.iter().take(2).chain([&*ORCHESTRATOR_ID]);
    let listed: Vec<_> = seats.numbered(live.map(|id| (id, ()))).collect();
    assert_eq!(listed, [(33, ()), (1, ()), (2, ())]);
}

#[test]
fn a_root_saved_on_the_orchestrators_number_moves_to_a_free_one() {
    let ids: Vec<_> = (1..=33).map(|n| AgentId(format!("agent-{n}"))).collect();
    let mut seats = Seats(ids.iter().cloned().map(Some).collect());
    seats.clear_orchestrator_seat();
    assert_eq!(ids.last().and_then(|id| seats.number(id)), Some(34));
    seats.clear_orchestrator_seat();
    assert_eq!(ids.last().and_then(|id| seats.number(id)), Some(34));
}
