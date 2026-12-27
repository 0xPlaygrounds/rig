//! Work that runs off the main thread: a [`Running`] task on an entity
//! becomes a [`Done`] component when it finishes, through one `finish`
//! system, so observers of that component carry on; on an effect, such as
//! an open tool call, it becomes the effect's
//! [`Outcome`](super::stage::Outcome) in
//! [`Stage::Arrive`](super::stage::Stage::Arrive). A long-lived source,
//! such as a socket or a thread's channel, is a [`Running::stream`] whose
//! every item becomes a [`Done`] on the entity, in order. Each finished
//! task and each item also calls [`Wake`], so a loop that sleeps while
//! nothing happens runs a frame for it. A cancelled effect's task whose
//! work asked to clean up runs on as [`Draining`] for a bounded time.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use async_channel::Receiver;
use bevy_ecs::prelude::*;
use bevy_ecs::query::QueryFilter;
use bevy_tasks::futures::check_ready;
use bevy_tasks::{ConditionalSend, ConditionalSendFuture, Task, TaskPool};
use bevy_time::DelayedCommandsExt;
use futures::{Stream, StreamExt};
use rig_core::conversation::CallRef;
use rig_core::effect::EffectId;
use rig_core::message::ToolCall;
use rig_core::tool::{CancelScope, Touches};

use super::{limit, stage};

/// Frames run right after a woken one (see [`run_settle_frames`]).
const SETTLE_FRAMES: u32 = 4;

/// The most items of a [`Running::stream`] that wait for a frame: a frame
/// that falls behind holds the source back rather than growing memory.
const STREAM_ITEMS: usize = 256;

/// Wakes the app's loop from another thread: a finished call, a streamed
/// fragment, terminal input or a signal. The runner that sleeps between
/// frames inserts its own; the default does nothing, for a loop that never
/// sleeps for long. A windowed app inserts its own too.
///
/// A woken frame often leaves work for the next, such as a command's
/// notice or a task that finished just after it woke the loop, so the
/// kernel asks for a few more frames after each wake, in `Last`, whatever
/// the loop.
#[derive(Resource, Clone)]
pub struct Wake {
    wake: Arc<dyn Fn() + Send + Sync>,
    woken: Arc<AtomicBool>,
}

impl Wake {
    /// A wake that calls `wake`, which asks the loop for a frame from any
    /// thread.
    pub fn new(wake: impl Fn() + Send + Sync + 'static) -> Self {
        Self {
            wake: Arc::new(wake),
            woken: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Asks the loop for a frame soon.
    pub fn wake(&self) {
        self.woken.store(true, Ordering::Release);
        (self.wake)();
    }
}

impl Default for Wake {
    fn default() -> Self {
        Self::new(|| {})
    }
}

/// Runs [`SETTLE_FRAMES`] more frames after a frame some [`Wake`] woke,
/// in `Last`, by asking the loop for each without counting it as a wake.
pub(crate) fn run_settle_frames(wake: Res<Wake>, mut left: Local<u32>) {
    if wake.woken.swap(false, Ordering::AcqRel) {
        *left = SETTLE_FRAMES;
    }
    if *left > 0 {
        *left -= 1;
        (wake.wake)();
    }
}

/// Work running off the main thread for its entity, such as a tool call's
/// work: when
/// it finishes, the kernel replaces it with its output in [`PollTasks`], as a
/// [`Done<T>`] or the component [`Running::spawn_into`] names, and
/// observers of that component carry on. Bevy's own pattern
/// (`examples/async_tasks/async_compute.rs`): one task component for every
/// kind of output, so no plugin registers a system for its own. Dropping
/// it, or the entity, cancels the task; so does the app's exit.
#[derive(Component)]
pub struct Running {
    /// Queued items apply before removal, a terminal output after it.
    items: Option<Receiver<Box<dyn FnOnce(EntityWorldMut) + Send>>>,
    task: Task<Option<Box<dyn FnOnce(EntityWorldMut) + Send>>>,
}

/// Takes only the items already queued, so a busy producer cannot hold the frame.
pub(crate) fn arrived<T>(items: &Receiver<T>) -> impl Iterator<Item = T> + '_ {
    std::iter::from_fn(move || items.try_recv().ok()).take(items.len())
}

impl Running {
    /// Spawns `work` on `pool`; it ends as a [`Done<T>`] on the entity, and
    /// wakes the loop.
    pub fn spawn<T: Send + Sync + 'static>(
        pool: &TaskPool,
        wake: &Wake,
        work: impl ConditionalSendFuture<Output = T> + 'static,
    ) -> Self {
        Self::spawn_into::<Done<T>, T>(pool, wake, work)
    }

    /// [`Running::spawn`], ending as the component `C` made from the
    /// output.
    pub fn spawn_into<C: Component + From<T>, T: Send + 'static>(
        pool: &TaskPool,
        wake: &Wake,
        work: impl ConditionalSendFuture<Output = T> + 'static,
    ) -> Self {
        Self::finishing(pool, wake, work, |mut entity, output| {
            entity.insert(C::from(output));
        })
    }

    /// Spawns `work` on `pool` for the effect it goes on, such as an open
    /// tool call's `ToolResult`; it ends as the effect's
    /// [`stage::Outcome`], unless something answered it first.
    pub fn answering<T: Into<stage::Outcome> + Send + 'static>(
        pool: &TaskPool,
        wake: &Wake,
        work: impl ConditionalSendFuture<Output = T> + 'static,
    ) -> Self {
        Self::finishing(pool, wake, work, |mut entity, output| {
            let outcome: stage::Outcome = output.into();
            entity.insert_if_new(outcome);
        })
    }

    /// Spawns a task on `pool` that runs `items` to their end, such as a
    /// socket's messages or a thread's channel: each item is inserted on
    /// the entity as a [`Done<T>`], in order, and wakes the loop; once the
    /// last one is in, `Running` is removed. Several items may come in one
    /// frame, so a reader observes `Insert<Done<T>>`, which sees each. At
    /// most 256 wait; the task waits for room before it reads the next.
    pub fn stream<T: Send + Sync + 'static>(
        pool: &TaskPool,
        wake: &Wake,
        items: impl Stream<Item = T> + ConditionalSend + 'static,
    ) -> Self {
        let (sender, received) =
            async_channel::bounded::<Box<dyn FnOnce(EntityWorldMut) + Send>>(STREAM_ITEMS);
        let wake = wake.clone();
        let task = pool.spawn(async move {
            let mut items = std::pin::pin!(items);
            while let Some(item) = items.next().await {
                let insert = move |mut entity: EntityWorldMut| {
                    entity.insert(Done(item));
                };
                // Dropped with its entity: nothing reads the rest.
                if sender.send(Box::new(insert)).await.is_err() {
                    break;
                }
                wake.wake();
            }
            wake.wake();
            None
        });
        Self {
            items: Some(received),
            task,
        }
    }

    /// Spawns `work` on `pool`; `finish` puts its output on the entity.
    pub(crate) fn finishing<T: Send + 'static>(
        pool: &TaskPool,
        wake: &Wake,
        work: impl ConditionalSendFuture<Output = T> + 'static,
        finish: fn(EntityWorldMut, T),
    ) -> Self {
        let wake = wake.clone();
        let task = pool.spawn(async move {
            let output = work.await;
            wake.wake();
            let insert = move |entity: EntityWorldMut| finish(entity, output);
            Some(Box::new(insert) as Box<dyn FnOnce(EntityWorldMut) + Send>)
        });
        Self { items: None, task }
    }

    /// Whether it is a [`Running::stream`], a source that may never end,
    /// rather than work that finishes.
    pub fn is_stream(&self) -> bool {
        self.items.is_some()
    }

    /// Whether the task ended; its output, if any, is dropped, as are the
    /// items a stream sent so far, so a full channel never holds it back.
    fn ended(&mut self) -> bool {
        if let Some(items) = &self.items {
            arrived(items).for_each(drop);
        }
        check_ready(&mut self.task).is_some()
    }

    /// Cancels the task, once awaited.
    pub(crate) async fn cancel(self) {
        self.task.cancel().await;
    }
}

/// A finished task's output, or a [`Running::stream`]'s latest item. On a
/// hold or a plugin's own entity it moves no effect, so no stage runs for
/// it: react with an `On<Insert<Done<T>>>` observer, such as one that
/// releases the hold, not with a stage system.
#[derive(Component)]
pub struct Done<T: Send + Sync + 'static>(pub T);

impl<T: Send + Sync + 'static> From<T> for Done<T> {
    fn from(output: T) -> Self {
        Self(output)
    }
}

/// How long a cancelled task that holds a
/// [`CleanupGuard`](rig_core::tool::CleanupGuard) may run on ([`Draining`]),
/// on Bevy's clock.
pub const DRAIN_GRACE: Duration = Duration::from_secs(5);

/// The task of an effect cancelled while its work held a
/// [`CleanupGuard`](rig_core::tool::CleanupGuard), on an entity of its own:
/// it is no effect and no agent's work, so its output and a stream's items
/// are dropped and it holds no turn open. It is despawned, dropping the
/// task, once the task ends, its work drops its last guard, [`DRAIN_GRACE`]
/// passed, a later [`StopTurn`](super::agent::StopTurn) reaches its agent,
/// or the app exits. The exit waits for it at most one second, and only
/// while it holds its guard; on wasm, where the tasks run on the exiting
/// thread, it polls it once.
///
/// A stopped call of a tool that
/// [`FinishesAfterStop`](super::tools::FinishesAfterStop) needs no guard. Its agent is told how
/// it ended, no later stop drops it, and it has the time that its tool has.
#[derive(Component)]
#[component(on_remove = stage::moved::<Draining>)]
pub struct Draining {
    agent: Option<Entity>,
    task: Running,
    scope: CancelScope,
    late: Option<Late>,
}

/// What names a stopped call whose end its agent is still to be told.
pub(crate) struct Late {
    /// The effect that was stopped, and its id: later calls that conflict with it wait.
    pub(crate) of: Entity,
    pub(crate) id: EffectId,
    pub(crate) touches: Touches,
    pub(crate) call: ToolCall,
    pub(crate) asked: Vec<CallRef>,
}

impl Draining {
    /// The agent the cancelled effect worked for.
    pub fn agent(&self) -> Option<Entity> {
        self.agent
    }

    /// The stopped call that it is, if its end is still to be told. No later stop drops it.
    pub(crate) fn late(&self) -> Option<&Late> {
        self.late.as_ref()
    }
}

/// A task the app's exit waits for, until it is done or the exit's grace
/// runs out.
pub(crate) enum Leaving {
    /// Cleaning up after its cancel, holding a guard of `CancelScope`: it
    /// runs to its end, or is cancelled once it drops its last guard.
    Cleaning(Running, CancelScope),
    /// Being cancelled.
    Cancelling(Pin<Box<dyn Future<Output = ()>>>),
}

impl Leaving {
    /// `task`, cleaning up while `scope`, fired already, has a guard, else
    /// cancelled.
    pub(crate) fn new(task: Running, scope: Option<CancelScope>) -> Self {
        match scope.filter(CancelScope::has_active_grace) {
            Some(scope) => Self::Cleaning(task, scope),
            None => Self::Cancelling(Box::pin(task.cancel())),
        }
    }

    /// What is left of it after one poll; `None` once it is done.
    pub(crate) fn poll(self) -> Option<Self> {
        match self {
            Self::Cleaning(mut task, scope) => match (task.ended(), scope.has_active_grace()) {
                (true, _) => None,
                (false, true) => Some(Self::Cleaning(task, scope)),
                (false, false) => Self::new(task, None).poll(),
            },
            Self::Cancelling(mut cancel) => check_ready(&mut cancel)
                .is_none()
                .then_some(Self::Cancelling(cancel)),
        }
    }
}

impl From<Draining> for Leaving {
    fn from(drain: Draining) -> Self {
        Self::new(drain.task, Some(drain.scope))
    }
}

/// Drops `task`, whose `scope` was just cancelled, unless its work holds a cleanup guard or its
/// end is told `late`: then it drains on a new entity ([`Draining`]), until [`DRAIN_GRACE`]
/// passed, or as long as its tool may take.
pub(crate) fn drain_or_drop(
    world: &mut World,
    agent: Option<Entity>,
    task: Running,
    scope: CancelScope,
    late: Option<Late>,
) {
    if !scope.has_active_grace() && late.is_none() {
        return;
    }
    let of = late.as_ref().map(|late| late.of);
    // The limit of a tool counts from the start of the call, and is watched already.
    let limit = late
        .as_ref()
        .and_then(|late| limit::of(world, late.call.function.name.as_str()));
    let drain = Draining {
        agent,
        task,
        scope,
        late,
    };
    let drain = world.spawn(drain).id();
    if limit.is_some() {
        return;
    }
    let within = of.map_or(DRAIN_GRACE, |_| limit::FINISH_WITHIN);
    let over = move |world: &mut World| match of {
        Some(of) => time_is_up(world, of, within),
        None => {
            if let Ok(drain) = world.get_entity_mut(drain) {
                drain.despawn();
            }
        }
    };
    world.commands().delayed().duration(within).queue(over);
}

/// Drops the stopped call `of` if it still goes on after the `limit` that it had, and tells its
/// agent that nobody knows.
pub(crate) fn time_is_up(world: &mut World, of: Entity, limit: Duration) {
    let mut drains = world.query::<(Entity, &Draining)>();
    let stopped = |drain: &Draining| drain.late.as_ref().is_some_and(|late| late.of == of);
    let found = drains.iter(world).find(|(_, drain)| stopped(drain));
    let Some(entity) = found.map(|(entity, _)| entity) else {
        return;
    };
    let drain = world.entity_mut(entity).take::<Draining>();
    world.despawn(entity);
    if let Some((agent, late)) = drain.and_then(|drain| drain.agent.zip(drain.late)) {
        super::turn::tell_lost(world, agent, limit, &late);
    }
}

/// Despawns each [`Draining`] whose task ended or whose work dropped its
/// last cleanup guard.
pub(crate) fn poll_drains(mut drains: Query<(Entity, &mut Draining)>, mut commands: Commands) {
    for (entity, mut drain) in &mut drains {
        let drain = drain.bypass_change_detection();
        if drain.late.is_some()
            && let Some(output) = check_ready(&mut drain.task.task)
        {
            let told = drain.agent.zip(drain.late.take());
            commands.queue(move |world: &mut World| {
                if let (Some(finish), Ok(drain)) = (output, world.get_entity_mut(entity)) {
                    finish(drain);
                }
                if let Some((agent, late)) = told {
                    super::turn::tell_late(world, agent, entity, &late);
                }
                world.despawn(entity);
            });
        } else if drain.late.is_none() && (!drain.scope.has_active_grace() || drain.task.ended()) {
            commands.entity(entity).try_despawn();
        }
    }
}

/// The system polling running work, in `Update`: a system that reads what
/// finished this frame runs after it.
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PollTasks;

/// Replaces each finished task among `tasks` with its output, and puts a
/// stream's items on its entity in order, removing it once it ended. It
/// runs twice: `finish::<Without<Effect>>` in `Update`, and for effects,
/// whose output is their outcome, `finish::<With<Effect>>` in
/// [`Stage::Arrive`](stage::Stage::Arrive).
pub(crate) fn finish<F: QueryFilter>(
    mut tasks: Query<(Entity, &mut Running), F>,
    mut commands: Commands,
) {
    for (entity, mut running) in &mut tasks {
        let running = running.bypass_change_detection();
        // Check completion first so the final batch includes every send.
        let ended = check_ready(&mut running.task);
        if let Some(items) = &running.items {
            let mut entity = commands.entity(entity);
            for insert in arrived(items) {
                entity.queue(insert);
            }
        }
        if let Some(output) = ended {
            let mut entity = commands.entity(entity);
            entity.remove::<Running>();
            if let Some(finish) = output {
                entity.queue(finish);
            }
        }
    }
}

#[cfg(test)]
mod tests;
