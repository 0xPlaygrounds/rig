use std::sync::mpsc;
use std::time::{Duration, Instant};

use bevy::time::{DelayedCommandsExt, TimePlugin};
use bevy_app::prelude::*;
use bevy_ecs::prelude::*;

use super::{IDLE, RunnerPlugin};

/// Runs an app on the loop with nothing to do but a command delayed by
/// `delay`, which exits it. How long after the start the command ran.
fn delayed_exit(delay: Duration) -> Option<Duration> {
    let (sender, ran) = mpsc::channel();
    let started = Instant::now();
    let mut app = App::new();
    app.add_plugins((TimePlugin, RunnerPlugin)).add_systems(
        Startup,
        move |mut commands: Commands| {
            let sender = sender.clone();
            commands
                .delayed()
                .duration(delay)
                .queue(move |world: &mut World| {
                    sender.send(Instant::now()).ok();
                    world.write_message(AppExit::Success);
                });
        },
    );
    app.run();
    ran.try_recv().ok().map(|at| at.duration_since(started))
}

#[test]
fn the_loop_wakes_for_a_delayed_command_within_a_frame() {
    let delay = Duration::from_millis(300);
    let ran = delayed_exit(delay);
    // Without its deadline the loop would sleep a whole `IDLE`.
    assert!(
        ran.is_some_and(|ran| ran >= delay && ran < delay + Duration::from_millis(200)),
        "{ran:?}"
    );
}

#[test]
fn a_wait_across_idle_frames_ends_on_time() {
    // Two idle frames pass first: Bevy's own 250 ms cap on a frame's time
    // would make this wait about four times as long.
    let delay = 2 * IDLE;
    let ran = delayed_exit(delay);
    assert!(
        ran.is_some_and(|ran| ran >= delay && ran < delay + Duration::from_millis(500)),
        "{ran:?}"
    );
}

#[test]
fn the_loop_wakes_at_a_wall_clock_time() {
    let delay = Duration::from_millis(300);
    let (sender, ran) = mpsc::channel();
    let started = Instant::now();
    let mut app = App::new();
    app.add_plugins((TimePlugin, RunnerPlugin, crate::clock::ClockPlugin))
        .add_systems(Startup, move |mut commands: Commands| {
            commands.spawn(crate::clock::WakeAt::after(delay));
        })
        .add_observer(
            move |_: On<Add<crate::clock::Due>>, mut exit: MessageWriter<AppExit>| {
                sender.send(Instant::now()).ok();
                exit.write(AppExit::Success);
            },
        );
    app.run();
    let ran = ran.try_recv().ok().map(|at| at.duration_since(started));
    // Without the alarm the loop would sleep a whole `IDLE` first.
    assert!(
        ran.is_some_and(|ran| ran >= delay && ran < delay + Duration::from_millis(200)),
        "{ran:?}"
    );
}

#[test]
fn an_app_says_how_long_the_loop_may_sleep() {
    use crate::clock::{KeepAwake, LongestSleep};
    let mut world = World::new();
    let mut due = super::NextFrame::from_world(&mut world);
    assert_eq!(due.after(&world), IDLE);
    world.insert_resource(LongestSleep(Duration::from_secs(30)));
    assert_eq!(due.after(&world), Duration::from_secs(30));
    let awake = world.spawn(KeepAwake(Duration::from_secs(4))).id();
    assert_eq!(due.after(&world), Duration::from_secs(4));
    world.insert_resource(LongestSleep(Duration::from_secs(900)));
    world.despawn(awake);
    assert_eq!(due.after(&world), super::MAX_FRAME_GAP);
}

#[test]
fn a_wake_from_a_thread_ends_a_long_sleep_at_once() {
    use crate::clock::LongestSleep;
    let (sender, woke) = mpsc::channel();
    let mut app = App::new();
    app.add_plugins((TimePlugin, RunnerPlugin))
        .insert_resource(LongestSleep(Duration::from_secs(30)))
        .add_systems(Startup, move |wake: Res<rig_ecs::tasks::Wake>| {
            let (wake, sender) = (wake.clone(), sender.clone());
            std::thread::spawn(move || {
                // Well after the frames that follow the start.
                std::thread::sleep(Duration::from_millis(700));
                sender.send(Instant::now()).ok();
                wake.wake();
            });
        })
        .add_systems(
            Update,
            |mut frames: Local<Option<Instant>>, mut exit: MessageWriter<AppExit>| {
                let last = frames.replace(Instant::now());
                if last.is_some_and(|last| last.elapsed() > Duration::from_millis(300)) {
                    exit.write(AppExit::Success);
                }
            },
        );
    app.run();
    let late = woke.try_recv().map(|woke| woke.elapsed());
    assert!(
        late.is_ok_and(|late| late < Duration::from_millis(300)),
        "{late:?}"
    );
}
