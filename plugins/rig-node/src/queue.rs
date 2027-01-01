//! The bounded queue from the links to the session's loop.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use rig_harness::prelude::*;
use rig_nodes::{Reject, Reply, Request};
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

/// A machine that was taken out, and who waits for what it had to be gone.
pub(crate) struct Removed(pub(crate) String, pub(crate) oneshot::Sender<()>);

/// Asks the session. Clones share one queue.
#[derive(Clone)]
pub struct Client {
    queue: SyncSender<Asked>,
    reads: Arc<Semaphore>,
    beat: Arc<Beat>,
    /// The machines whose waiting messages are to be dropped.
    removed: Arc<Mutex<Vec<Removed>>>,
}

impl Client {
    /// Has the session drop what the machine `peer` sent. First take its right to
    /// ask, which is the transport's. All that no agent has begun by the time the
    /// session gets to this is dropped, and what an agent began goes on. The
    /// answer comes once that is saved, and none if it cannot be.
    pub fn remove(&self, peer: impl Into<String>) -> oneshot::Receiver<()> {
        let (done, gone) = oneshot::channel();
        let mut removed = self.removed.lock().unwrap_or_else(PoisonError::into_inner);
        removed.push(Removed(peer.into(), done));
        drop(removed);
        self.beat.wake.wake();
        gone
    }

    pub(crate) fn removed(&self) -> Vec<Removed> {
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

/// A queue whose requests wake the loop of `wake`.
pub(crate) fn queue(wake: Wake) -> (Client, Receiver<Asked>) {
    let (queue, asked) = sync_channel(PLACES);
    let client = Client {
        queue,
        reads: Arc::new(Semaphore::new(READS)),
        beat: Arc::new(Beat {
            began: Instant::now(),
            last: AtomicU64::new(0),
            wake,
        }),
        removed: Arc::default(),
    };
    (client, asked)
}
