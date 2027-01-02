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
    let seats = Seats {
        slots: vec![Some(first.clone()), None, Some(absent), Some(last.clone())],
        ..Default::default()
    };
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

#[test]
fn restored_implicit_seat_is_ordinary_and_unused_addresses_are_not_retired() {
    use rig_ecs::restore::project_session;
    use rig_memory::{SavedAgent, Session};
    for length in [23, 53] {
        let kept = [
            1, 2, 4, 5, 6, 7, 8, 11, 13, 28, 34, 41, 42, 44, 45, 46, 47, 48, 52, 53,
        ];
        let slots: Vec<_> = (1..=length)
            .map(|n| kept.contains(&n).then(|| format!("agent{n}")))
            .collect();
        let mut session = Session::default();
        let key = Seats::type_path().to_owned();
        session.saved.insert(key.clone(), serde_json::json!(slots));
        for id in slots.into_iter().flatten().chain(["orchestrator".into()]) {
            session.agents.push(SavedAgent {
                id,
                ..Default::default()
            });
        }
        for _ in 0..2 {
            let mut app = App::new();
            app.add_plugins(RosterPlugin);
            project_session(app.world_mut(), &session);
            app.update();
            let world = app.world_mut();
            let mut roots = world.query_filtered::<&AgentId, With<Agent>>();
            let seats = world.resource::<Seats>();
            let order = seats
                .numbered(roots.iter(world).map(|id| (id, ())))
                .map(|(n, _)| n)
                .collect::<Vec<_>>();
            let expected = std::iter::once(33)
                .chain(kept.iter().copied().filter(|n| *n <= length))
                .collect::<Vec<_>>();
            assert_eq!(order, expected);
            assert_eq!(seats.id(33), Some(&AgentId("orchestrator".into())));
            assert_eq!(seats.id(3), None);
            session.saved.insert(key.clone(), serde_json::json!(seats));
            let mut seats = world.resource_mut::<Seats>();
            assert!(seats.stand_first(Some(8)));
            assert!(!seats.stand_first(Some(3)));
            let ids = [AgentId("agent1".into()), AgentId("agent8".into())];
            assert_eq!(
                seats.numbered(ids.iter().map(|id| (id, ()))).next(),
                Some((8, ()))
            );
            assert!(seats.stand_first(None));
            for n in (length + 1..=55).filter(|n| *n != 33) {
                let id = AgentId(format!("next{n}"));
                seats.assign(&id);
                assert_eq!(seats.number(&id), Some(n));
            }
        }
    }
}
