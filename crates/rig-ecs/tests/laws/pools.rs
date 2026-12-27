//! Bevy's task pools without threads, run by hand on the test thread.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use bevy_tasks::futures_lite::future::yield_now;
use bevy_tasks::{AsyncComputeTaskPool, ComputeTaskPool, IoTaskPool, TaskPool, TaskPoolBuilder};
use rig_ecs::prelude::App;

/// How often [`drain`] goes over both pools, for a task of one that wakes a task of the other.
const PASSES: usize = 2;
/// How many times a pass polls whatever is ready in a pool, for a task that wakes another.
const ROUNDS: usize = 8;

/// How many threads the pools have: none, unless `RIG_LAWS_THREADS` says so.
pub(crate) fn threads() -> usize {
    let asked = std::env::var("RIG_LAWS_THREADS").ok();
    asked.and_then(|asked| asked.parse().ok()).unwrap_or(0)
}

/// Makes Bevy's pools without threads, once, and takes them for one test
/// until the guard is dropped: two tests draining one pool would run each
/// other's tasks. The first caller in a process decides, and the kernel's
/// own fallback has threads.
pub(crate) fn take_pools() -> MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
    let one = ONE.lock().unwrap_or_else(PoisonError::into_inner);
    let threadless = || TaskPoolBuilder::new().num_threads(threads()).build();
    let made = [
        ComputeTaskPool::get_or_init(threadless).thread_num(),
        AsyncComputeTaskPool::get_or_init(threadless).thread_num(),
        IoTaskPool::get_or_init(threadless).thread_num(),
    ];
    assert_eq!(made, [threads(); 3], "a pool was made before `take_pools`");
    one
}

/// Runs the ready tasks of the model and tool pools on this thread. It waits for no other
/// thread, and a task that waits on something stays as it is.
pub(crate) fn drain() {
    let pools: [&TaskPool; 2] = [IoTaskPool::get(), AsyncComputeTaskPool::get()];
    for _ in 0..PASSES {
        for pool in pools {
            pool.scope(|scope| {
                scope.spawn(async {
                    for _ in 0..ROUNDS {
                        yield_now().await;
                    }
                });
            });
        }
    }
}

/// Runs the exit frame while another thread runs the pools: the kernel waits in that frame
/// for the tasks it cancelled, and only a pool drops them.
pub(crate) fn update_exiting(app: &mut App) {
    // Set when dropped, so a frame that panics ends the other thread too.
    let done = Arc::new(AtomicBool::new(false));
    std::thread::scope(|threads| {
        let _done = Flag(done.clone());
        threads.spawn(|| {
            while !done.load(Ordering::SeqCst) {
                drain();
                std::thread::yield_now();
            }
        });
        app.update();
    });
}

/// Sets its flag when dropped.
struct Flag(Arc<AtomicBool>);

impl Drop for Flag {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}
