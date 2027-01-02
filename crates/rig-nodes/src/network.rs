use crate::{MAX_REQUEST, Op, Reject, Reply, Request, Target};
use anyhow::{Context, Result, ensure};
use iroh::{
    Endpoint,
    endpoint::{Connection, RecvStream, SendStream},
};
#[cfg(any(test, feature = "test-utils"))]
use iroh::{
    EndpointAddr, RelayMode,
    endpoint::{Builder, presets},
};
#[cfg(any(test, feature = "test-utils"))]
use std::net::Ipv4Addr;
use std::{
    collections::HashMap,
    future::poll_fn,
    pin::Pin,
    sync::{Arc, Mutex, MutexGuard, PoisonError, Weak},
    task::Poll,
    time::Duration,
};
use tokio::{
    task::JoinSet,
    time::{Instant, timeout, timeout_at},
};

#[cfg(all(unix, feature = "pairing"))]
pub(crate) mod pairing;
#[cfg(test)]
mod tests;

#[cfg(any(test, feature = "test-utils"))]
const ALPN: &[u8] = b"rig/nodes/1";
const DEADLINE: Duration = Duration::from_secs(10);
const MAX_CONNECTIONS: usize = 20;
const MAX_STREAMS: usize = 8;
const MAX_REPLY: usize = 512 * 1024;

#[cfg(any(test, feature = "test-utils", all(unix, feature = "pairing")))]
fn transport() -> iroh::endpoint::QuicTransportConfig {
    iroh::endpoint::QuicTransportConfig::builder()
        .max_concurrent_uni_streams(0u32.into())
        .max_concurrent_bidi_streams((MAX_STREAMS as u32).into())
        .stream_receive_window((MAX_REPLY as u32).into())
        .receive_window(((MAX_REPLY * MAX_STREAMS) as u32).into())
        .send_window((MAX_REPLY * MAX_STREAMS) as u64)
        .build()
}

#[cfg(any(test, feature = "test-utils"))]
fn endpoint() -> Builder {
    Endpoint::builder(presets::Minimal)
        .transport_config(transport())
        .clear_ip_transports()
        .alpns(vec![ALPN.to_vec()])
}

/// An out-of-band pairing for one target. A writer may also read.
/// The handler must separately authorize the precise mutation and any effects.
pub struct Grant {
    pub peer: String,
    pub target: Target,
    pub write: bool,
}

// Only the table owns strong references. Queued requests never upgrade their
// weak references, so removing then regranting cannot revive an old request.
#[derive(Default)]
struct Access {
    read: Arc<()>,
    write: Option<Arc<()>>,
}

fn stand(rights: &HashMap<(String, String), Weak<()>>) -> bool {
    rights.values().all(|right| right.strong_count() > 0)
}

/// Live grants shared by a server and its supervisor. Starts empty.
#[derive(Clone, Default)]
pub struct Grants(Arc<Mutex<HashMap<String, HashMap<Target, Access>>>>);

impl Grants {
    fn peers(&self) -> MutexGuard<'_, HashMap<String, HashMap<Target, Access>>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Insert or replace one peer's access to one target. Retained rights keep
    /// their queued requests, including reads when write access is withdrawn.
    pub fn set(&self, grant: Grant) {
        let mut peers = self.peers();
        let access = peers
            .entry(grant.peer)
            .or_default()
            .entry(grant.target)
            .or_default();
        if grant.write {
            access.write.get_or_insert_with(Arc::default);
        } else {
            access.write = None;
        }
    }

    /// Invalidate pending reads and mutations without closing any links.
    pub fn remove(&self, peer: &str, target: &Target) {
        let mut peers = self.peers();
        if let Some(targets) = peers.get_mut(peer) {
            targets.remove(target);
            if targets.is_empty() {
                peers.remove(peer);
            }
        }
    }

    fn pending(&self, peer: String, request: Request) -> Option<Pending> {
        let peers = self.peers();
        let targets = peers.get(&peer)?;
        let (asked, mut rights) = (&request.target, HashMap::new());
        if matches!(request.op, Op::List | Op::ListAbout) {
            let listed = targets.iter().filter(|(it, _)| it.node == asked.node);
            rights.extend(
                listed.map(|(it, access)| ((it.session.clone(), it.agent.clone()), &access.read)),
            );
        } else {
            let access = targets.get(asked)?;
            let right = match request.op.reads() {
                true => &access.read,
                false => access.write.as_ref()?,
            };
            rights.insert((asked.session.clone(), asked.agent.clone()), right);
        }
        let rights = rights.into_iter();
        let rights: HashMap<(String, String), Weak<()>> = rights
            .map(|(it, right)| (it, Arc::downgrade(right)))
            .collect();
        (!rights.is_empty()).then_some(Pending {
            peer,
            request,
            rights,
        })
    }
}

/// A routed request, not yet accepted. Queue this value intact until the owner
/// is ready to take responsibility for execution.
pub struct Pending {
    peer: String,
    request: Request,
    /// The agents it is about, by session and id, and the right to each.
    rights: HashMap<(String, String), Weak<()>>,
}

impl Pending {
    /// Inspect the destination and operation for routing only.
    pub fn request(&self) -> &Request {
        &self.request
    }

    /// Accept at the owner dequeue boundary, immediately before dispatch.
    /// Revocation before this check returns `Denied`. Later changes do not cancel work.
    pub fn accept(self) -> Result<(String, Request), Reject> {
        if !stand(&self.rights) {
            return Err(Reject::Denied);
        }
        Ok((self.peer, self.request))
    }
}

/// A shared endpoint and its ephemeral machine identity.
#[derive(Clone)]
pub struct Node {
    endpoint: Endpoint,
    #[cfg(all(unix, feature = "pairing"))]
    pairing: Option<Arc<pairing::Pairing>>,
    #[cfg(test)]
    disconnected: Arc<tokio::sync::Notify>,
}

impl Node {
    #[cfg(any(test, feature = "test-utils", all(unix, feature = "pairing")))]
    fn new(endpoint: Endpoint) -> Self {
        Self {
            endpoint,
            #[cfg(all(unix, feature = "pairing"))]
            pairing: None,
            #[cfg(test)]
            disconnected: Arc::default(),
        }
    }

    #[cfg(any(test, feature = "test-utils"))]
    /// Bind only IPv4 localhost, with neither discovery nor public relays.
    pub async fn loopback() -> Result<Self> {
        let endpoint = endpoint()
            .relay_mode(RelayMode::Disabled)
            .bind_addr((Ipv4Addr::LOCALHOST, 0))?
            .bind()
            .await?;
        Ok(Self::new(endpoint))
    }

    pub fn id(&self) -> String {
        self.endpoint.id().to_string()
    }

    #[cfg(any(test, feature = "test-utils"))]
    pub fn address(&self) -> EndpointAddr {
        self.endpoint.addr()
    }

    #[cfg(any(test, feature = "test-utils"))]
    /// Authenticate the owner identified by a trusted pairing address.
    pub async fn connect(&self, address: EndpointAddr) -> Result<Link> {
        let conn = timeout(DEADLINE, self.endpoint.connect(address, ALPN)).await??;
        Ok(Link(conn))
    }

    /// Serve with live grants. Run one server per endpoint. Forward `Pending`
    /// to an independent owner and return its admission result, not turn completion.
    pub async fn serve<H, F>(&self, grants: Grants, handler: H)
    where
        H: Fn(Pending) -> F + Send + Sync + 'static,
        F: Future<Output = Reply> + Send + 'static,
    {
        let handler = Arc::new(handler);
        let mut connections = JoinSet::new();
        while let Some(incoming) = self.endpoint.accept().await {
            while connections.try_join_next().is_some() {}
            if connections.len() >= MAX_CONNECTIONS {
                incoming.refuse();
                continue;
            }
            let grants = grants.clone();
            let handler = handler.clone();
            let node = self.clone();
            #[cfg(all(unix, feature = "pairing"))]
            let pairing = self.pairing.clone();

            connections.spawn(async move {
                let Ok(Ok(conn)) = timeout(DEADLINE, incoming).await else {
                    return;
                };
                let peer = conn.remote_id().to_string();
                // A paired machine goes by its pairing, here and in the session.
                #[cfg(all(unix, feature = "pairing"))]
                let peer = match &pairing {
                    None => peer,
                    Some(pairing) => {
                        let limit = match conn.alpn() == pairing::PAIRED {
                            true => DEADLINE,
                            false => pairing::CONFIRM_LIMIT,
                        };
                        match timeout(limit, pairing.admit(&conn)).await {
                            Ok(Ok(Some(peer))) => peer,
                            _ => return,
                        }
                    }
                };
                node.serve_link(conn, peer, grants, handler).await;
            });
        }
    }

    async fn serve_link<H, F>(
        &self,
        conn: Connection,
        peer: String,
        grants: Grants,
        handler: Arc<H>,
    ) where
        H: Fn(Pending) -> F + Send + Sync + 'static,
        F: Future<Output = Reply> + Send + 'static,
    {
        let owner = self.id();
        let authorized = || {
            #[cfg(all(unix, feature = "pairing"))]
            if let Some(pairing) = &self.pairing {
                return pairing.stands(&peer);
            }
            grants.peers().contains_key(&peer)
        };
        if !authorized() {
            conn.close(1u32.into(), b"denied");
            return;
        }
        let mut streams = JoinSet::new();
        let mut recheck = Instant::now() + DEADLINE;
        loop {
            while streams.try_join_next().is_some() {}
            // Reclaim a fully revoked peer's slot even if it keeps sending.
            if Instant::now() >= recheck {
                if !authorized() {
                    break;
                }
                recheck = Instant::now() + DEADLINE;
            }
            if streams.len() == MAX_STREAMS {
                let _ = timeout_at(recheck, streams.join_next()).await;
                continue;
            }
            let (send, recv) = match timeout_at(recheck, conn.accept_bi()).await {
                Ok(Ok(stream)) => stream,
                Ok(Err(_)) => break,
                Err(_) => continue,
            };
            let grants = grants.clone();
            let handler = handler.clone();
            let peer = peer.clone();
            let owner = owner.clone();
            streams.spawn(async move {
                let Ok(Ok(request)) = timeout(DEADLINE, receive(recv)).await else {
                    return;
                };
                let pending = grants.pending(peer, request);
                let (reply, read) = match pending {
                    Some(pending) if pending.request.target.node == owner => {
                        let reads = pending.request.op.reads();
                        let read = reads.then(|| pending.rights.clone());
                        let mut reply = handler(pending).await;
                        if let (Reply::Agents { session, agents }, Some(rights)) =
                            (&mut reply, &read)
                        {
                            agents.retain(|row| {
                                let of = (session.clone(), row.agent.clone());
                                rights.contains_key(&of)
                            });
                        }
                        (reply, read)
                    }
                    _ => (Reply::Rejected(Reject::Denied), None),
                };
                let _ = timeout(DEADLINE, respond(send, reply, read, &grants)).await;
            });
        }
        #[cfg(test)]
        self.disconnected.notify_one();
        // Losing the connection must not cancel an admitted command.
        while streams.join_next().await.is_some() {}
    }
}

async fn receive(mut recv: RecvStream) -> Result<Request> {
    let bytes = recv.read_to_end(MAX_REQUEST).await?;
    Ok(serde_json::from_slice(&bytes)?)
}

async fn respond(
    mut send: SendStream,
    reply: Reply,
    read: Option<HashMap<(String, String), Weak<()>>>,
    grants: &Grants,
) -> Result<()> {
    let bytes = serde_json::to_vec(&reply)?;
    ensure!(bytes.len() <= MAX_REPLY, "reply exceeds frame budget");
    if let Some(rights) = read {
        let mut remaining = bytes.as_slice();
        while !remaining.is_empty() {
            // Serialize each nonblocking handoff with revocation, never the wait
            // for flow control. A partial JSON frame cannot become a denial.
            let written = poll_fn(|cx| {
                let _guard = grants.peers();
                if !stand(&rights) {
                    return Poll::Ready(None);
                }
                Pin::new(&mut send).poll_write(cx, remaining).map(Some)
            })
            .await;
            let Some(written) = written else {
                if remaining.len() != bytes.len() {
                    send.reset(1u32.into())?;
                    return Ok(());
                }
                let denied = serde_json::to_vec(&Reply::Rejected(Reject::Denied))?;
                send.write_all(&denied).await?;
                break;
            };
            let n = written?;
            ensure!(n > 0, "empty write");
            remaining = remaining.get(n..).context("invalid write")?;
        }
    } else {
        send.write_all(&bytes).await?;
    }
    send.finish()?;
    Ok(())
}

/// A version-negotiated session with one authenticated remote node. Clones are one.
#[derive(Clone)]
pub struct Link(Connection);

impl Link {
    /// Use one bidirectional stream per call. A transport error is not evidence
    /// that the owner rejected the operation. Re-read or retry the identical ID.
    /// A paired read closes the link after four seconds without incoming traffic.
    pub async fn request(&self, request: Request) -> Result<Reply> {
        ensure!(
            request.target.node == self.0.remote_id().to_string(),
            "wrong owner"
        );
        let bytes = serde_json::to_vec(&request)?;
        ensure!(bytes.len() <= MAX_REQUEST, "request exceeds frame budget");
        let exchange = async {
            let (mut send, mut recv) = self.0.open_bi().await?;
            send.write_all(&bytes).await?;
            send.finish()?;
            let response = recv.read_to_end(MAX_REPLY).await?;
            Ok(serde_json::from_slice(&response)?)
        };
        #[cfg(all(unix, feature = "pairing"))]
        if request.op.reads() && self.0.alpn() == pairing::PAIRED {
            // An acknowledgement without a reply still distinguishes a slow peer
            // from a silent path. Give a slow exchange its full deadline.
            let received = || self.0.stats().udp_rx.datagrams;
            let before = received();
            let end = Instant::now() + DEADLINE;
            tokio::pin!(exchange);
            match timeout(Duration::from_secs(4), &mut exchange).await {
                Ok(reply) => return reply,
                Err(error) if received() == before => {
                    self.close();
                    return Err(error.into());
                }
                Err(_) => return timeout_at(end, exchange).await?,
            }
        }
        timeout(DEADLINE, exchange).await?
    }

    /// The id of the machine at the other end, which the targets there name.
    pub fn peer(&self) -> String {
        self.0.remote_id().to_string()
    }

    /// Disconnect all streams on this link without issuing a turn cancellation.
    pub fn close(&self) {
        self.0.close(0u32.into(), b"disconnect");
    }
}
