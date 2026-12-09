use std::sync::mpsc::channel;
use std::time::Duration;

use bevy_ecs::prelude::*;

use super::{Settled, end_open};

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
