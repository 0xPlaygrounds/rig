//! The calls of a desktop's tool: what they share of an agent's desk, and answering them.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use bevy_tasks::IoTaskPool;
use rig_harness::prelude::*;
use rig_harness::rig_core::tool::ToolOutput;

use crate::act::{ActArgs, Seen, answer};
use crate::desk::Place;
use crate::screen::lock;

/// What an agent holds between its calls: the desk, once there is one, and what it saw on it.
pub struct Hold<T>(Arc<Inner<T>>);

struct Inner<T> {
    /// Held for a whole call, so an agent's calls take turns.
    turn: Mutex<()>,
    /// Held only to read or replace it, so it is watched while a call acts.
    place: Mutex<Option<Arc<T>>>,
    seen: Mutex<Option<Seen>>,
    /// The turn it was for is over. Set while `place` is held.
    ended: AtomicBool,
    /// The call that last pointed at something.
    pointed: Mutex<Option<CallRef>>,
}

impl<T> Clone for Hold<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<T> Default for Hold<T> {
    fn default() -> Self {
        Self(Arc::new(Inner {
            turn: Mutex::default(),
            place: Mutex::default(),
            ended: AtomicBool::new(false),
            seen: Mutex::default(),
            pointed: Mutex::default(),
        }))
    }
}

impl<T: Place> Hold<T> {
    /// The desk, if there is one.
    pub fn place(&self) -> Option<Arc<T>> {
        lock(&self.0.place).clone()
    }

    /// Puts another in its place, or none, and gives the one there was.
    pub fn replace(&self, place: Option<Arc<T>>) -> Option<Arc<T>> {
        std::mem::replace(&mut *lock(&self.0.place), place)
    }

    /// Puts one in its place, unless the turn it is for is over; whether it did.
    pub fn install(&self, place: Arc<T>) -> bool {
        let mut there = lock(&self.0.place);
        let open = !self.has_ended();
        if open {
            *there = Some(place);
        }
        open
    }

    /// The turn is over: a call that still goes on puts nothing in its place any more. Gives the one
    /// there was.
    pub fn end(&self) -> Option<Arc<T>> {
        let mut there = lock(&self.0.place);
        self.0.ended.store(true, Ordering::Relaxed);
        there.take()
    }

    pub fn has_ended(&self) -> bool {
        self.0.ended.load(Ordering::Relaxed)
    }

    /// Waits for the agent's other calls.
    pub fn turn(&self) -> MutexGuard<'_, ()> {
        lock(&self.0.turn)
    }

    /// Carries out `args` on `place`. `by` goes into the answer.
    pub fn answer(&self, place: &T, args: &ActArgs, by: &str) -> Result<ToolOutput, String> {
        answer(place, args, &self.0.seen, by)
    }

    /// Why the call `args` at `at` in its reply may not go on: it points, and another of that reply
    /// did, so what it points at was never seen.
    pub fn refuses(&self, args: &ActArgs, at: Option<CallRef>) -> Option<String> {
        if !args.points() {
            return None;
        }
        let same = |a: CallRef, b: CallRef| a.reply == b.reply && a.index != b.index;
        let mut pointed = lock(&self.0.pointed);
        if pointed.zip(at).is_some_and(|(last, now)| same(last, now)) {
            let why =
                "only one click, drag, move or scroll fits in a reply: see what the first did";
            return Some(why.to_owned());
        }
        *pointed = at;
        None
    }
}

/// How the tools here are offered.
pub fn options() -> ToolOptions {
    ToolOptions {
        // In the order the reply has them: text goes where the click before it put the focus.
        footprint: Some(Touches::Writes(Scope::Anything)),
    }
}

/// Answers `call` with why it may not go on.
pub fn refuse(decisions: &mut Query<&mut Decision>, call: Entity, why: String) {
    if let Ok(mut decision) = decisions.get_mut(call) {
        decision.decide(
            Decider::plugin("rig-computer-use"),
            Resolution::refused(why),
        );
    }
}

/// Answers `call` with what `work` gives, done on a thread of its own.
pub fn run(
    commands: &mut Commands,
    call: Entity,
    wake: &Wake,
    work: impl FnOnce() -> Result<ToolOutput, String> + Send + 'static,
) {
    let task = async move {
        match blocking(move || work().map_err(ToolExecutionError::other)).await {
            Ok(output) => ToolResult::success(output),
            Err(error) => ToolResult::failed(error),
        }
    };
    let running = Running::answering(IoTaskPool::get(), wake, task);
    // A nudge would send the agent on before it saw what it did.
    commands.entity(call).insert((running, Foreground));
}
