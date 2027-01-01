//! Bounded attachment queue. Only the supervisor owns the session lifetime.

use std::io;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, SyncSender, TryRecvError, TrySendError, sync_channel};
use std::time::Duration;

use rig_nodes_transport::{Op, Reject, Reply, Request};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, oneshot};

use crate::Session;

/// How many reads can wait at once.
const READS: usize = 32;
/// The places no read can take, so that a stop is never turned away for them.
const COMMANDS: usize = 8;

struct Dispatch {
    peer: String,
    request: Request,
    reply: oneshot::Sender<Reply>,
    /// Given back as the owner takes it.
    place: Option<OwnedSemaphorePermit>,
}

/// Clone for each authenticated attachment. Keep one in the supervisor.
#[derive(Clone)]
pub struct Client(SyncSender<Dispatch>, Arc<Semaphore>);

/// The local half stays on the app thread. There is exactly one receiver.
pub struct Owner(Receiver<Dispatch>);

/// Create an empty queue before starting the session thread.
pub fn channel() -> (Client, Owner) {
    let (tx, rx) = sync_channel(READS + COMMANDS);
    (Client(tx, Arc::new(Semaphore::new(READS))), Owner(rx))
}

impl Client {
    /// `peer` must come from the authenticated connection, not the frame.
    pub async fn request(&self, peer: String, request: Request) -> Reply {
        let place = match request.op {
            Op::Read { .. } => match self.1.clone().try_acquire_owned() {
                Ok(place) => Some(place),
                Err(_) => return Reply::Rejected(Reject::Busy),
            },
            _ => None,
        };
        let (reply, receive) = oneshot::channel();
        match self.0.try_send(Dispatch {
            peer,
            request,
            reply,
            place,
        }) {
            Ok(()) => receive.await.unwrap_or(Reply::Rejected(Reject::Uncertain)),
            Err(TrySendError::Full(_)) => Reply::Rejected(Reject::Busy),
            Err(TrySendError::Disconnected(_)) => Reply::Rejected(Reject::Uncertain),
        }
    }
}

impl Owner {
    /// Run until the supervisor and all attachments release their clients.
    /// An idle session sleeps. Active calls still progress without clients.
    pub fn run(self, mut session: Session) -> io::Result<()> {
        let period = Duration::from_millis(5);
        let mut due = std::time::Instant::now() + period;
        loop {
            if !session.log.running() {
                let Ok(item) = self.0.recv() else {
                    return Ok(());
                };
                drop(item.place);
                let read = matches!(item.request.op, Op::Read { .. });
                let _ = item.reply.send(session.request(item.peer, item.request));
                if !read {
                    session.tick()?;
                }
                due = std::time::Instant::now() + period;
                continue;
            }
            std::thread::sleep(due.saturating_duration_since(std::time::Instant::now()));
            for _ in 0..READS + COMMANDS {
                match self.0.try_recv() {
                    Ok(item) => {
                        drop(item.place);
                        let _ = item.reply.send(session.request(item.peer, item.request));
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => return Ok(()),
                }
            }
            session.tick()?;
            while due <= std::time::Instant::now() {
                due += period;
            }
        }
    }
}
