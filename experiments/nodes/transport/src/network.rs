use crate::{Op, Reject, Reply, Request, Target};
use anyhow::{Result, ensure};
use iroh::{
    Endpoint, EndpointAddr, RelayMode,
    endpoint::{Builder, Connection, QuicTransportConfig, RecvStream, SendStream, presets},
};
use std::{net::Ipv4Addr, sync::Arc, time::Duration};
use tokio::{task::JoinSet, time::timeout};

#[cfg(test)]
mod tests;

const ALPN: &[u8] = b"rig/nodes/1";
const DEADLINE: Duration = Duration::from_secs(10);
const MAX_CONNECTIONS: usize = 16;
const MAX_STREAMS: usize = 8;
const MAX_REQUEST: usize = 64 * 1024;
const MAX_REPLY: usize = 512 * 1024;

fn endpoint() -> Builder {
    let transport = QuicTransportConfig::builder()
        .max_concurrent_uni_streams(0u32.into())
        .max_concurrent_bidi_streams((MAX_STREAMS as u32).into())
        .stream_receive_window((MAX_REPLY as u32).into())
        .receive_window(((MAX_REPLY * MAX_STREAMS) as u32).into())
        .send_window((MAX_REPLY * MAX_STREAMS) as u64)
        .build();
    Endpoint::builder(presets::Minimal)
        .transport_config(transport)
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

/// A shared endpoint and its ephemeral machine identity.
#[derive(Clone)]
pub struct Node {
    endpoint: Endpoint,
    #[cfg(test)]
    disconnected: Arc<tokio::sync::Notify>,
}

impl Node {
    fn new(endpoint: Endpoint) -> Self {
        Self {
            endpoint,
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

    /// Serve a fixed set of grants until stopped. Run one server per endpoint.
    /// The handler receives the authenticated peer ID and must hand work off to
    /// an independent owner. It must not wait for execution or human approval.
    pub async fn serve<H, F>(&self, grants: Vec<Grant>, handler: H)
    where
        H: Fn(String, Request) -> F + Send + Sync + 'static,
        F: Future<Output = Reply> + Send + 'static,
    {
        let grants = Arc::new(grants);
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
            let owner = self.id();
            #[cfg(test)]
            let disconnected = self.disconnected.clone();
            connections.spawn(async move {
                let Ok(Ok(conn)) = timeout(DEADLINE, incoming).await else {
                    return;
                };
                let peer = conn.remote_id().to_string();
                if !grants.iter().any(|grant| grant.peer == peer) {
                    conn.close(1u32.into(), b"denied");
                    return;
                }
                let mut streams = JoinSet::new();
                loop {
                    while streams.try_join_next().is_some() {}
                    if streams.len() == MAX_STREAMS {
                        streams.join_next().await;
                    }
                    let Ok((send, recv)) = conn.accept_bi().await else {
                        break;
                    };
                    let grants = grants.clone();
                    let handler = handler.clone();
                    let peer = peer.clone();
                    let owner = owner.clone();
                    streams.spawn(async move {
                        let Ok(Ok(request)) = timeout(DEADLINE, receive(recv)).await else {
                            return;
                        };
                        let allowed = request.target.node == owner
                            && grants.iter().any(|g| {
                                g.peer == peer
                                    && g.target == request.target
                                    && (g.write || matches!(request.op, Op::Read { .. }))
                            });
                        let reply = if allowed {
                            handler(peer, request).await
                        } else {
                            Reply::Rejected(Reject::Denied)
                        };
                        let _ = timeout(DEADLINE, respond(send, reply)).await;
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

async fn receive(mut recv: RecvStream) -> Result<Request> {
    let bytes = recv.read_to_end(MAX_REQUEST).await?;
    Ok(serde_json::from_slice(&bytes)?)
}

async fn respond(mut send: SendStream, reply: Reply) -> Result<()> {
    let bytes = serde_json::to_vec(&reply)?;
    ensure!(bytes.len() <= MAX_REPLY, "reply exceeds frame budget");
    send.write_all(&bytes).await?;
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
        let bytes = serde_json::to_vec(&request)?;
        ensure!(bytes.len() <= MAX_REQUEST, "request exceeds frame budget");
        timeout(DEADLINE, async {
            let (mut send, mut recv) = self.0.open_bi().await?;
            send.write_all(&bytes).await?;
            send.finish()?;
            let response = recv.read_to_end(MAX_REPLY).await?;
            Ok(serde_json::from_slice(&response)?)
        })
        .await?
    }

    /// Disconnect all streams on this link without issuing a turn cancellation.
    pub fn close(&self) {
        self.0.close(0u32.into(), b"disconnect");
    }
}
