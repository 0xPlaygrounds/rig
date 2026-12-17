//! The seam between the window and a live session owner.
//!
//! `rig_native_client::Connection` implements [`OwnerLink`]. Tests use
//! [`FakeLink`]. The window never blocks on a link: it sends and drains.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

pub use rig_session_protocol::{Op, State};

pub use rig_native_client::{
    Connection, Event, HostId, Outcome, RequestId, SessionId, SessionInfo,
};

/// A live connection to one session's owner.
pub trait OwnerLink: Send + Sync + 'static {
    /// Queues `op` for the owner without blocking; the id correlates its
    /// [`Event::Outcome`]s.
    fn send(&self, op: Op) -> RequestId;
    /// The next event, without blocking.
    fn try_recv(&self) -> Option<Event>;
}

impl OwnerLink for Connection {
    fn send(&self, op: Op) -> RequestId {
        Connection::send(self, op)
    }

    fn try_recv(&self) -> Option<Event> {
        Connection::try_recv(self)
    }
}

/// An in-memory link for tests: records sends, replays queued events.
#[derive(Clone, Default)]
pub struct FakeLink {
    inner: Arc<Mutex<FakeInner>>,
}

#[derive(Default)]
struct FakeInner {
    sent: Vec<(RequestId, Op)>,
    events: VecDeque<Event>,
}

impl FakeLink {
    /// Queues `event` for the client.
    pub fn push(&self, event: Event) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.events.push_back(event);
        }
    }

    /// What the client sent, in order.
    pub fn sent(&self) -> Vec<(RequestId, Op)> {
        self.inner
            .lock()
            .map(|inner| inner.sent.clone())
            .unwrap_or_default()
    }
}

impl OwnerLink for FakeLink {
    fn send(&self, op: Op) -> RequestId {
        let Ok(mut inner) = self.inner.lock() else {
            return String::new();
        };
        let id = format!("r{}", inner.sent.len() + 1);
        inner.sent.push((id.clone(), op));
        id
    }

    fn try_recv(&self) -> Option<Event> {
        self.inner.lock().ok()?.events.pop_front()
    }
}
