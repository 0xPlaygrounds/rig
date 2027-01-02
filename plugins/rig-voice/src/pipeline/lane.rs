//! One request at a time to a server that does one after the other. Such a server finishes
//! what was given up, so the next one is sent only once that is over, and one that was
//! given up before its turn is never sent.

use std::cell::Cell;
use std::rc::Rc;
use std::sync::Arc;

use futures::future::LocalBoxFuture;
use futures::stream::FuturesUnordered;
use futures::{FutureExt, StreamExt};
use tokio::sync::Mutex;

/// Something asked for, and whether it was sent.
pub(super) struct Asked<T> {
    pub answer: LocalBoxFuture<'static, T>,
    sent: Rc<Cell<bool>>,
}

pub(super) struct Lane {
    turn: Arc<Mutex<()>>,
    /// Whether the server takes one at a time.
    single: bool,
    given_up: FuturesUnordered<LocalBoxFuture<'static, ()>>,
}

impl Lane {
    pub fn new(single: bool) -> Self {
        Self {
            turn: Arc::default(),
            single,
            given_up: FuturesUnordered::new(),
        }
    }

    /// Does `work` once it is its turn.
    pub fn ask<T: 'static>(&self, work: LocalBoxFuture<'static, T>) -> Asked<T> {
        let sent = Rc::new(Cell::new(false));
        let (turn, goes) = (self.single.then(|| self.turn.clone()), sent.clone());
        let answer = async move {
            let _turn = match turn {
                Some(turn) => Some(turn.lock_owned().await),
                None => None,
            };
            goes.set(true);
            work.await
        };
        Asked {
            answer: answer.boxed_local(),
            sent,
        }
    }

    /// Nobody needs the answer any more.
    pub fn give_up<T: 'static>(&self, asked: Asked<T>) {
        if self.single && asked.sent.get() {
            self.given_up.push(asked.answer.map(|_| ()).boxed_local());
        }
    }

    /// Resolves as one that was given up is over, and never when there is none. What was
    /// given up goes on only while this is awaited.
    pub async fn clears(&mut self) {
        if self.given_up.next().await.is_none() {
            std::future::pending().await
        }
    }
}

#[cfg(test)]
mod tests;
