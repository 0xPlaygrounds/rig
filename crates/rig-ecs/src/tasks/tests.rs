use std::sync::Mutex;
use std::time::{Duration, Instant};

use bevy_ecs::prelude::*;
use bevy_tasks::TaskPool;
use rig_core::tool::CancelScope;

use super::{Done, Draining, Running, STREAM_ITEMS, Wake, finish, poll_drains};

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
fn stream_items_precede_removal_but_a_task_output_follows_it() {
    #[derive(Resource, Default)]
    struct Seen(Vec<(u8, bool)>);
    let mut world = World::new();
    world.init_resource::<Seen>();
    world.add_observer(
        |item: On<Insert<Done<u8>>>,
         jobs: Query<(&Done<u8>, Has<Running>)>,
         mut seen: ResMut<Seen>| {
            if let Ok((done, running)) = jobs.get(item.entity) {
                seen.0.push((done.0, running));
            }
        },
    );
    let pool = TaskPool::new();
    let wake = Wake::default();
    let task = world
        .spawn(Running::spawn(&pool, &wake, async { 1_u8 }))
        .id();
    let stream = world
        .spawn(Running::stream(
            &pool,
            &wake,
            futures::stream::iter([2_u8, 3]),
        ))
        .id();
    let deadline = Instant::now() + Duration::from_secs(10);
    while [task, stream]
        .iter()
        .any(|&id| world.get::<Running>(id).is_some())
    {
        assert!(Instant::now() < deadline);
        assert!(world.run_system_cached(finish::<()>).is_ok());
        std::thread::sleep(Duration::from_millis(1));
    }
    let mut seen = world.resource_mut::<Seen>();
    seen.0.sort_unstable();
    assert_eq!(seen.0, [(1, false), (2, true), (3, true)]);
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
            late: None,
            guarded: true,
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
