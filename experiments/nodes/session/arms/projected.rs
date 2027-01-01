//! Bounded attachment queue. Only the supervisor owns the session lifetime.

use std::collections::HashMap;
use std::io;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TrySendError, sync_channel};
use std::time::Duration;

use rig_nodes_transport::{Event, Op, Reject, Reply, Request, Target};
use tokio::sync::{oneshot, watch};

use crate::Session;

struct Projection {
    agents: HashMap<(String, Target), View>,
}

struct View {
    plugins: Vec<String>,
    events: Arc<Vec<Event>>,
}

impl Projection {
    fn read(&self, peer: String, target: Target, after: Option<u64>) -> Reply {
        let Some(view) = self.agents.get(&(peer, target)) else {
            return Reply::Rejected(Reject::Denied);
        };
        let through = view.events.len() as u64;
        match after {
            None => Reply::Snapshot {
                through,
                events: (*view.events).clone(),
                plugins: view.plugins.clone(),
            },
            Some(n) if n <= through => Reply::Delta {
                through,
                events: view.events.iter().skip(n as usize).cloned().collect(),
            },
            _ => Reply::Rejected(Reject::Stale),
        }
    }

    fn publish(session: &mut Session, output: &watch::Sender<Option<Arc<Self>>>) {
        let previous = output.borrow().clone();
        let keys: Vec<_> = session.grants.keys().cloned().collect();
        let mut agents = HashMap::new();
        for (peer, agent) in keys {
            let target = session.log.target(&agent);
            let key = (peer.clone(), target.clone());
            if let Some(old) = previous.as_ref().and_then(|p| p.agents.get(&key)) {
                let after = Some(old.events.len() as u64);
                let read = Request {
                    target: target.clone(),
                    op: Op::Read { after },
                };
                let Reply::Delta { through, events } = session.request(peer.clone(), read) else {
                    continue;
                };
                if events.is_empty() && Some(through) == after {
                    let Some(&(entity, _)) = session.grants.get(&(peer.clone(), agent)) else {
                        continue;
                    };
                    let world = session.world_mut();
                    let mut tools = world.query::<&rig_harness::prelude::ToolDef>();
                    let Some(access) = world.get::<rig_harness::prelude::ToolAccess>(entity) else {
                        continue;
                    };
                    let mut plugins: Vec<_> = tools
                        .iter(world)
                        .map(|t| t.0.name.as_str())
                        .filter(|name| access.allows(name))
                        .map(str::to_owned)
                        .collect();
                    plugins.sort();
                    agents.insert(
                        key,
                        View {
                            plugins,
                            events: old.events.clone(),
                        },
                    );
                    continue;
                }
            }
            let request = Request {
                target: target.clone(),
                op: Op::Read { after: None },
            };
            if let Reply::Snapshot {
                events, plugins, ..
            } = session.request(peer.clone(), request)
            {
                agents.insert(
                    (peer, target),
                    View {
                        plugins,
                        events: Arc::new(events),
                    },
                );
            }
        }
        output.send_replace(Some(Arc::new(Self { agents })));
    }
}

struct Dispatch {
    peer: String,
    request: Request,
    reply: oneshot::Sender<Reply>,
}

/// Clone for each authenticated attachment. Keep one in the supervisor.
#[derive(Clone)]
pub struct Client(
    SyncSender<Dispatch>,
    watch::Receiver<Option<Arc<Projection>>>,
);

/// The local half stays on the app thread. There is exactly one receiver.
pub struct Owner(Receiver<Dispatch>, watch::Sender<Option<Arc<Projection>>>);

/// Create an empty queue before starting the session thread.
pub fn channel() -> (Client, Owner) {
    let (tx, rx) = sync_channel(32);
    let (output, view) = watch::channel(None);
    (Client(tx, view), Owner(rx, output))
}

impl Client {
    /// `peer` must come from the authenticated connection, not the frame.
    pub async fn request(&self, peer: String, request: Request) -> Reply {
        if let Op::Read { after } = request.op {
            let mut view = self.1.clone();
            let waiting = view.borrow().is_none();
            if waiting && view.changed().await.is_err() {
                return Reply::Rejected(Reject::Uncertain);
            }
            let projection = view.borrow().clone();
            if view.has_changed().is_err() {
                return Reply::Rejected(Reject::Uncertain);
            }
            return match projection {
                Some(projection) => projection.read(peer, request.target, after),
                None => Reply::Rejected(Reject::Uncertain),
            };
        }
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
        Projection::publish(&mut session, &self.1);
        loop {
            let item = if session.log.running() {
                self.0.recv_timeout(Duration::from_millis(5))
            } else {
                self.0.recv().map_err(|_| RecvTimeoutError::Disconnected)
            };
            match item {
                Ok(item) => {
                    let response = session.request(item.peer, item.request);
                    Projection::publish(&mut session, &self.1);
                    let _ = item.reply.send(response);
                }
                Err(RecvTimeoutError::Disconnected) => return Ok(()),
                Err(RecvTimeoutError::Timeout) => {}
            }
            session.tick()?;
            Projection::publish(&mut session, &self.1);
        }
    }
}
