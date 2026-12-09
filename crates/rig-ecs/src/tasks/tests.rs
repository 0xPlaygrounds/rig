use std::sync::Mutex;
use std::time::{Duration, Instant};

use bevy_ecs::prelude::*;
use bevy_tasks::TaskPool;
use rig_core::tool::CancelScope;

use super::{Draining, Running, STREAM_ITEMS, Wake, poll_drains};

/// The warnings logged, such as a command's on an entity gone.
struct Warnings(Mutex<Vec<String>>);

static WARNINGS: Warnings = Warnings(Mutex::new(Vec::new()));

impl log::Log for Warnings {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.level() <= log::Level::Warn
    }

    fn log(&self, record: &log::Record) {
        if self.enabled(record.metadata())
            && let Ok(mut warnings) = self.0.lock()
        {
            warnings.push(record.args().to_string());
        }
    }

    fn flush(&self) {}
}

#[test]
fn a_stream_that_filled_its_channel_ends_while_it_drains() {
    let pool = TaskPool::new();
    let items = futures::stream::iter(0..STREAM_ITEMS * 2);
    let mut running = Running::stream(&pool, &Wake::default(), items);
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut ended = running.ended();
    while !ended && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
        ended = running.ended();
    }
    assert!(ended);
}

#[test]
fn a_drain_another_despawned_this_frame_is_left_gone_quietly() {
    log::set_logger(&WARNINGS).ok();
    log::set_max_level(log::LevelFilter::Warn);
    let pool = TaskPool::new();
    let task = Running::finishing(
        &pool,
        &Wake::default(),
        std::future::pending::<()>(),
        |_, ()| {},
    );
    let mut world = World::new();
    let drain = world
        .spawn(Draining {
            agent: None,
            task,
            scope: CancelScope::new(),
        })
        .id();
    // As a stop forcing it does, before `poll_drains` sees its guard gone.
    let stop = move |mut commands: Commands| commands.entity(drain).try_despawn();
    let mut schedule = Schedule::default();
    schedule.add_systems((stop, poll_drains).chain_ignore_deferred());
    schedule.run(&mut world);
    assert!(world.get_entity(drain).is_err());
    let named = drain.to_string();
    let warned = WARNINGS
        .0
        .lock()
        .map(|warnings| warnings.iter().any(|warning| warning.contains(&named)))
        .unwrap_or_default();
    assert!(!warned);
}
