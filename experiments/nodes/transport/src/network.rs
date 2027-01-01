use crate::{Op, Reject, Reply, Request, StatusReply, StatusRequest, StatusRow, Target};
use anyhow::{Context, Result, ensure};
use iroh::{
    Endpoint, EndpointAddr, RelayMode,
    endpoint::{Builder, Connection, QuicTransportConfig, RecvStream, SendStream, presets},
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{
    collections::{BTreeMap, HashMap},
    future::poll_fn,
    net::Ipv4Addr,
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
mod status;
pub use status::PendingStatus;
use status::Scans;

#[cfg(test)]
mod tests;

const ALPN: &[u8] = b"rig/nodes/1";
const STATUS_ALPN: &[u8] = b"rig/nodes/2";
const MAX_STATUS: usize = 64 * 1024;
const DEADLINE: Duration = Duration::from_secs(10);
const MAX_CONNECTIONS: usize = 20;
const MAX_STREAMS: usize = 8;
const MAX_REQUEST: usize = 64 * 1024;
const MAX_REPLY: usize = 512 * 1024;

fn transport() -> QuicTransportConfig {
    QuicTransportConfig::builder()
        .max_concurrent_uni_streams(0u32.into())
        .max_concurrent_bidi_streams((MAX_STREAMS as u32).into())
        .stream_receive_window((MAX_REPLY as u32).into())
        .receive_window(((MAX_REPLY * MAX_STREAMS) as u32).into())
        .send_window((MAX_REPLY * MAX_STREAMS) as u64)
        .build()
}

fn endpoint() -> Builder {
    Endpoint::builder(presets::Minimal)
        .transport_config(transport())
        .clear_ip_transports()
        .alpns(vec![ALPN.to_vec(), STATUS_ALPN.to_vec()])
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

type Sessions = HashMap<(String, String), BTreeMap<String, Access>>;
type Peers = HashMap<String, Sessions>;

/// Live grants shared by a server and its supervisor. Starts empty.
#[derive(Clone, Default)]
pub struct Grants(Arc<Mutex<Peers>>);

impl Grants {
    fn peers(&self) -> MutexGuard<'_, Peers> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Insert or replace one peer's access to one target. Retained rights keep
    /// their queued requests, including reads when write access is withdrawn.
    pub fn set(&self, grant: Grant) {
        let mut peers = self.peers();
        let access = peers
            .entry(grant.peer)
            .or_default()
            .entry((grant.target.node, grant.target.session))
            .or_default()
            .entry(grant.target.agent)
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
        let key = (target.node.clone(), target.session.clone());
        if let Some(sessions) = peers.get_mut(peer)
            && let Some(agents) = sessions.get_mut(&key)
        {
            agents.remove(&target.agent);
            if agents.is_empty() {
                sessions.remove(&key);
            }
            if sessions.is_empty() {
                peers.remove(peer);
            }
        }
    }

    fn pending(&self, peer: String, request: Request) -> Option<Pending> {
        let peers = self.peers();
        let key = (request.target.node.clone(), request.target.session.clone());
        let access = peers.get(&peer)?.get(&key)?.get(&request.target.agent)?;
        let right = match request.op {
            Op::Read { .. } => &access.read,
            _ => access.write.as_ref()?,
        };
        Some(Pending {
            peer,
            request,
            right: Arc::downgrade(right),
        })
    }
}

/// A routed request, not yet accepted. Queue this value intact until the owner
/// is ready to take responsibility for execution.
pub struct Pending {
    peer: String,
    request: Request,
    right: Weak<()>,
}

impl Pending {
    /// Inspect the destination and operation for routing only.
    pub fn request(&self) -> &Request {
        &self.request
    }

    /// Accept at the owner dequeue boundary, immediately before dispatch.
    /// Revocation before this check returns `Denied`. Later changes do not cancel work.
    pub fn accept(self) -> Result<(String, Request), Reject> {
        if self.right.strong_count() == 0 {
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
    fn new(endpoint: Endpoint) -> Self {
        Self {
            endpoint,
            #[cfg(all(unix, feature = "pairing"))]
            pairing: None,
            #[cfg(test)]
            disconnected: Arc::default(),
        }
    }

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

    pub fn address(&self) -> EndpointAddr {
        self.endpoint.addr()
    }

    /// Authenticate the owner identified by a trusted pairing address.
    pub async fn connect(&self, address: EndpointAddr) -> Result<Link> {
        let conn = timeout(DEADLINE, self.endpoint.connect(address, ALPN)).await??;
        Ok(Link(conn))
    }

    /// Negotiate version two for session status and ordinary agent requests.
    pub async fn connect_status(&self, address: EndpointAddr) -> Result<Link> {
        let conn = timeout(DEADLINE, self.endpoint.connect(address, STATUS_ALPN)).await??;
        Ok(Link(conn))
    }

    /// Serve with live grants and no status access. Run one server per endpoint. Forward `Pending`
    /// to an independent owner and return its admission result, not turn completion.
    pub async fn serve<H, F>(&self, grants: Grants, handler: H)
    where
        H: Fn(Pending) -> F + Send + Sync + 'static,
        F: Future<Output = Reply> + Send + 'static,
    {
        self.serve_with_status(grants, handler, |_| async { Err(Reject::Denied) })
            .await;
    }

    /// Serve agent requests and session status. The status handler takes one
    /// owner queue slot per page and returns only the authorized summary rows.
    pub async fn serve_with_status<H, F, S, R>(&self, grants: Grants, handler: H, status: S)
    where
        H: Fn(Pending) -> F + Send + Sync + 'static,
        F: Future<Output = Reply> + Send + 'static,
        S: Fn(PendingStatus) -> R + Send + Sync + 'static,
        R: Future<Output = Result<Vec<StatusRow>, Reject>> + Send + 'static,
    {
        let handler = Arc::new(handler);
        let status = Arc::new(status);
        let mut connections = JoinSet::new();
        while let Some(incoming) = self.endpoint.accept().await {
            while connections.try_join_next().is_some() {}
            if connections.len() >= MAX_CONNECTIONS {
                incoming.refuse();
                continue;
            }
            let grants = grants.clone();
            let handler = handler.clone();
            let status = status.clone();
            let owner = self.id();
            #[cfg(all(unix, feature = "pairing"))]
            let pairing = self.pairing.clone();
            #[cfg(test)]
            let disconnected = self.disconnected.clone();
            connections.spawn(async move {
                let Ok(Ok(conn)) = timeout(DEADLINE, incoming).await else {
                    return;
                };
                #[cfg(all(unix, feature = "pairing"))]
                if let Some(pairing) = &pairing {
                    let limit = if conn.alpn() == pairing::PAIRED {
                        DEADLINE
                    } else {
                        pairing::CONFIRM_LIMIT
                    };
                    if !matches!(timeout(limit, pairing.admit(&conn)).await, Ok(Ok(true))) {
                        return;
                    }
                }
                let peer = conn.remote_id().to_string();
                let authorized = || {
                    #[cfg(all(unix, feature = "pairing"))]
                    if let Some(pairing) = &pairing {
                        return pairing.pinned(conn.remote_id());
                    }
                    grants.peers().contains_key(&peer)
                };
                if !authorized() {
                    conn.close(1u32.into(), b"denied");
                    return;
                }
                let scans = Arc::new(Mutex::new(Scans::default()));
                let v2 = supports_status(&conn);
                let paired = conn.alpn() != STATUS_ALPN && v2;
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
                    let status = status.clone();
                    let scans = scans.clone();
                    let peer = peer.clone();
                    let owner = owner.clone();
                    streams.spawn(async move {
                        let Ok(Ok(frame)) = timeout(DEADLINE, receive(recv, v2)).await else {
                            return;
                        };
                        let request = match frame {
                            Frame::Agent(request) => request,
                            Frame::Status(query) => {
                                let result = async {
                                    let pending = grants.status(peer, owner, &query)?;
                                    let rights = pending.rights.clone();
                                    let rows = status(pending).await?;
                                    scans
                                        .lock()
                                        .unwrap_or_else(PoisonError::into_inner)
                                        .page(query, rows, &rights)
                                }
                                .await;
                                let (page, rights) = result.unwrap_or_else(|reason| {
                                    (StatusReply::Rejected(reason), Vec::new())
                                });
                                let response = respond(send, &page, &rights, &grants, MAX_STATUS);
                                let _ = timeout(DEADLINE, response).await;
                                return;
                            }
                        };
                        let pending = if paired && matches!(request.op, Op::Approve { .. }) {
                            None
                        } else {
                            grants.pending(peer, request)
                        };
                        let (reply, read) = match pending {
                            Some(pending) if pending.request.target.node == owner => {
                                let read = matches!(pending.request.op, Op::Read { .. })
                                    .then(|| pending.right.clone());
                                (handler(pending).await, read)
                            }
                            _ => (Reply::Rejected(Reject::Denied), None),
                        };
                        let response = respond(send, &reply, read.as_slice(), &grants, MAX_REPLY);
                        let _ = timeout(DEADLINE, response).await;
                    });
                }
                #[cfg(test)]
                disconnected.notify_one();
                // Losing the connection must not cancel an admitted command.
                while streams.join_next().await.is_some() {}
            });
        }
    }
}

fn supports_status(conn: &Connection) -> bool {
    #[cfg(all(unix, feature = "pairing"))]
    if conn.alpn() == pairing::PAIRED {
        return true;
    }
    conn.alpn() == STATUS_ALPN
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Frame {
    Agent(Request),
    Status(StatusRequest),
}

async fn receive(mut recv: RecvStream, v2: bool) -> Result<Frame> {
    let bytes = recv.read_to_end(MAX_REQUEST).await?;
    if v2 {
        Ok(serde_json::from_slice(&bytes)?)
    } else {
        Ok(Frame::Agent(serde_json::from_slice(&bytes)?))
    }
}

async fn respond(
    mut send: SendStream,
    reply: &impl Serialize,
    reads: &[Weak<()>],
    grants: &Grants,
    limit: usize,
) -> Result<()> {
    let bytes = serde_json::to_vec(reply)?;
    ensure!(bytes.len() <= limit, "reply exceeds frame budget");
    if !reads.is_empty() {
        let mut remaining = bytes.as_slice();
        while !remaining.is_empty() {
            // Serialize each nonblocking handoff with revocation, never the wait
            // for flow control. A partial JSON frame cannot become a denial.
            let written = poll_fn(|cx| {
                let _guard = grants.peers();
                if reads.iter().any(|right| right.strong_count() == 0) {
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

/// A version-negotiated session with one authenticated remote node.
pub struct Link(Connection);

impl Link {
    /// Use one bidirectional stream per call. A transport error is not evidence
    /// that the owner rejected the operation. Re-read or retry the identical ID.
    pub async fn request(&self, request: Request) -> Result<Reply> {
        ensure!(
            request.target.node == self.0.remote_id().to_string(),
            "wrong owner"
        );
        self.exchange(&request, MAX_REPLY).await
    }

    /// Read one authorized status page over a link opened by `Node::connect_status`.
    pub async fn status(&self, request: StatusRequest) -> Result<StatusReply> {
        ensure!(supports_status(&self.0), "status requires version two");
        ensure!(
            request.node == self.0.remote_id().to_string(),
            "wrong owner"
        );
        self.exchange(&request, MAX_STATUS).await
    }

    async fn exchange<T: DeserializeOwned>(
        &self,
        request: &impl Serialize,
        limit: usize,
    ) -> Result<T> {
        let bytes = serde_json::to_vec(request)?;
        ensure!(bytes.len() <= MAX_REQUEST, "request exceeds frame budget");
        timeout(DEADLINE, async {
            let (mut send, mut recv) = self.0.open_bi().await?;
            send.write_all(&bytes).await?;
            send.finish()?;
            let response = recv.read_to_end(limit).await?;
            Ok(serde_json::from_slice(&response)?)
        })
        .await?
    }

    /// Disconnect all streams on this link without issuing a turn cancellation.
    pub fn close(&self) {
        self.0.close(0u32.into(), b"disconnect");
    }
}
