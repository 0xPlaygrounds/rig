//! Bounded attachment queue. Only the supervisor owns the session lifetime.

use std::io;
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TrySendError, sync_channel};
use std::time::Duration;

use rig_nodes_transport::{Reject, Reply, Request};
use tokio::sync::oneshot;

use crate::Session;

struct Dispatch {
    peer: String,
    request: Request,
    reply: oneshot::Sender<Reply>,
}

/// Clone for each authenticated attachment. Keep one in the supervisor.
#[derive(Clone)]
pub struct Client(SyncSender<Dispatch>);

/// The local half stays on the app thread. There is exactly one receiver.
pub struct Owner(Receiver<Dispatch>);

/// Create an empty queue before starting the session thread.
pub fn channel() -> (Client, Owner) {
    let (tx, rx) = sync_channel(32);
    (Client(tx), Owner(rx))
}

impl Client {
    /// `peer` must come from the authenticated connection, not the frame.
    pub async fn request(&self, peer: String, request: Request) -> Reply {
        let (reply, receive) = oneshot::channel();
        match self.0.try_send(Dispatch {
            peer,
            request,
            reply,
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
        loop {
            let item = if session.log.running() {
                self.0.recv_timeout(Duration::from_millis(5))
            } else {
                self.0.recv().map_err(|_| RecvTimeoutError::Disconnected)
            };
            match item {
                Ok(item) => {
                    let mutation = !matches!(item.request.op, rig_nodes_transport::Op::Read { .. });
                    let response = session.request(item.peer, item.request);
                    let _ = item.reply.send(response);
                    if !mutation && !session.log.running() {
                        continue;
                    }
                }
                Err(RecvTimeoutError::Disconnected) => return Ok(()),
                Err(RecvTimeoutError::Timeout) => {}
            }
            session.tick()?;
        }
    }
}
