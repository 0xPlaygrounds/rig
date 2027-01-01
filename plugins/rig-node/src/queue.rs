//! The bounded queue from the links to the session's loop.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use rig_harness::prelude::*;
use rig_nodes::{PairedNode, Reject, Reply, Request};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, oneshot};

/// How many reads can wait at once.
const READS: usize = 32;
/// The places no read can take, so that a stop is never turned away for them.
const COMMANDS: usize = 8;
/// What can wait, and so the most that one frame takes.
pub(crate) const PLACES: usize = READS + COMMANDS;
/// The loop is woken once in this time, however many ask.
const BEAT: Duration = Duration::from_millis(5);

pub(crate) struct Asked {
    /// Says who asks what, or why it may not. It is called as the session takes
    /// the request, so a right that went while the request waited is gone.
    pub(crate) admit: Box<dyn FnOnce() -> Result<(String, Request), Reject> + Send>,
    pub(crate) reply: oneshot::Sender<Reply>,
    /// Given back as the session takes it.
    place: Option<OwnedSemaphorePermit>,
}

impl Asked {
    /// Takes it from the queue: who asks what, and where the answer goes.
    pub(crate) fn take(self) -> (Result<(String, Request), Reject>, oneshot::Sender<Reply>) {
        drop(self.place);
        ((self.admit)(), self.reply)
    }
}

/// Wakes the loop on a beat.
struct Beat {
    began: Instant,
    last: AtomicU64,
    wake: Wake,
}

impl Beat {
    /// Wakes the loop for the beat `at`, unless another did.
    fn wake(&self, at: u64) -> bool {
        let first = self.last.fetch_max(at, Ordering::SeqCst) < at;
        if first {
            self.wake.wake();
        }
        first
    }

    /// Has a frame run soon for what was queued. At once after a pause, else
    /// at the next beat.
    async fn ask(&self) {
        let beat = BEAT.as_micros();
        let now = self.began.elapsed().as_micros() / beat + 1;
        let now = u64::try_from(now).unwrap_or(u64::MAX);
        if !self.wake(now) {
            let next = BEAT.saturating_mul(u32::try_from(now).unwrap_or(u32::MAX));
            tokio::time::sleep(next.saturating_sub(self.began.elapsed())).await;
            self.wake(now.saturating_add(1));
        }
    }
}

/// Whose messages that wait may still be taken into a turn.
#[derive(Resource, Clone)]
pub(crate) enum Senders {
    /// Each machine that is or was let in, by what this Rig itself did since.
    Here(Arc<Mutex<HashMap<String, bool>>>),
    /// What is saved in this folder of the node, as another Rig has the links and can
    /// take a machine out at any time.
    Saved(PathBuf),
}

impl Senders {
    fn here(&self) -> Option<MutexGuard<'_, HashMap<String, bool>>> {
        match self {
            Self::Here(here) => Some(here.lock().unwrap_or_else(PoisonError::into_inner)),
            Self::Saved(_) => None,
        }
    }

    /// Whether what the machine `peer` sent may be taken. None if that cannot be told
    /// now, which means not yet.
    pub(crate) fn may(&self, peer: &str) -> Option<bool> {
        match self {
            Self::Here(_) => Some(self.here()?.get(peer) == Some(&true)),
            Self::Saved(dir) => {
                let known = PairedNode::known(dir).ok()?.unwrap_or_default();
                Some(known.iter().any(|known| known == peer))
            }
        }
    }

    /// That `peer` was let in to ask. One that was taken out stays out, as it has
    /// another name once it is paired again.
    pub(crate) fn let_in(&self, peer: &str) {
        if let Some(mut here) = self.here() {
            here.entry(peer.to_owned()).or_insert(true);
        }
    }
}

/// Asks the session. Clones share one queue.
#[derive(Clone)]
pub struct Client {
    queue: SyncSender<Asked>,
    reads: Arc<Semaphore>,
    beat: Arc<Beat>,
    senders: Senders,
    /// Who waits for what a machine had waiting to be gone.
    removed: Arc<Mutex<Vec<oneshot::Sender<()>>>>,
}

impl Client {
    /// Takes the machine `peer` out. Nothing that it sent is taken into a turn once
    /// this returns, whatever else fails, and what an agent began goes on. Then take
    /// its right to ask, which is the transport's. The answer comes once what it had
    /// waiting is gone for good, and none if that cannot be saved.
    pub fn remove(&self, peer: impl Into<String>) -> oneshot::Receiver<()> {
        let (done, gone) = oneshot::channel();
        if let Some(mut here) = self.senders.here() {
            here.insert(peer.into(), false);
        }
        let mut removed = self.removed.lock().unwrap_or_else(PoisonError::into_inner);
        removed.push(done);
        drop(removed);
        self.beat.wake.wake();
        gone
    }

    pub(crate) fn senders(&self) -> Senders {
        self.senders.clone()
    }

    pub(crate) fn removed(&self) -> Vec<oneshot::Sender<()>> {
        let mut removed = self.removed.lock().unwrap_or_else(PoisonError::into_inner);
        std::mem::take(&mut *removed)
    }

    /// Has the session answer what `admit` lets through. `read` says what kind
    /// of place it waits in. Needs a Tokio runtime with its clock.
    pub async fn ask(
        &self,
        read: bool,
        admit: Box<dyn FnOnce() -> Result<(String, Request), Reject> + Send>,
    ) -> Reply {
        let place = match read.then(|| self.reads.clone().try_acquire_owned()) {
            None => None,
            Some(Ok(place)) => Some(place),
            Some(Err(_)) => return Reply::Rejected(Reject::Busy),
        };
        let (reply, answer) = oneshot::channel();
        let asked = Asked {
            admit,
            reply,
            place,
        };
        match self.queue.try_send(asked) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => return Reply::Rejected(Reject::Busy),
            Err(TrySendError::Disconnected(_)) => return Reply::Rejected(Reject::Uncertain),
        }
        self.beat.ask().await;
        answer.await.unwrap_or(Reply::Rejected(Reject::Uncertain))
    }

    /// Asks for `peer`, which the caller knows and lets do this.
    pub async fn request(&self, peer: String, request: Request) -> Reply {
        let read = request.op.reads();
        self.ask(read, Box::new(move || Ok((peer, request)))).await
    }
}

/// A queue whose requests wake the loop of `wake`. Only what the machines `known` sent
/// before may still be taken.
pub(crate) fn queue(wake: Wake, known: Vec<String>) -> (Client, Receiver<Asked>) {
    let (queue, asked) = sync_channel(PLACES);
    let known = known.into_iter().map(|peer| (peer, true));
    let client = Client {
        queue,
        reads: Arc::new(Semaphore::new(READS)),
        beat: Arc::new(Beat {
            began: Instant::now(),
            last: AtomicU64::new(0),
            wake,
        }),
        senders: Senders::Here(Arc::new(Mutex::new(known.collect()))),
        removed: Arc::default(),
    };
    (client, asked)
}
