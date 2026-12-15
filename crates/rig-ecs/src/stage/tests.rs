use std::sync::mpsc::channel;
use std::time::Duration;

use bevy_ecs::prelude::*;

use super::{
    Admitted, Due, IncomingMessages, ModelCalls, PluginEffects, ReadyToSettle, ReadyToStart,
    Settled, ToolCalls, Waiting, end_open,
};

#[test]
fn stage_filters_keep_exact_query_lengths() {
    fn check<F: bevy_ecs::query::ArchetypeFilter>(world: &mut World, expected: usize) {
        let mut query = world.query_filtered::<Entity, F>();
        let matches = query.iter(world);
        assert_eq!(matches.len(), expected);
        assert_eq!(matches.count(), expected);
    }

    let mut world = World::new();
    world.spawn(Admitted);
    world.spawn((Admitted, Waiting));
    world.spawn((Admitted, Settled));
    check::<ReadyToStart>(&mut world, 1);
    check::<ReadyToSettle>(&mut world, 0);
    check::<ToolCalls>(&mut world, 0);
    check::<ModelCalls>(&mut world, 0);
    check::<IncomingMessages>(&mut world, 0);
    check::<PluginEffects>(&mut world, 0);
    check::<Due>(&mut world, 0);
}

#[test]
fn ending_a_child_settled_since_its_parent_settled_keeps_it() {
    let mut world = World::new();
    let child = world.spawn(Settled).id();
    end_open(&mut world, child);
    assert!(world.get_entity(child).is_ok());
}

#[test]
fn ending_a_child_whose_children_loop_back_to_it_ends() {
    let mut world = World::new();
    let child = world.spawn_empty().id();
    let below = world.spawn(ChildOf(child)).id();
    world.entity_mut(child).insert(ChildOf(below));
    let (done, ended) = channel();
    std::thread::spawn(move || {
        end_open(&mut world, child);
        done.send(world.get_entity(child).is_err()).ok();
    });
    assert_eq!(ended.recv_timeout(Duration::from_secs(5)), Ok(true));
}
