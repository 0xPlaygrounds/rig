//! The laptop side.

use std::io;
use std::path::Path;
use std::pin::Pin;
use std::task::{Context, Poll};

use iroh::endpoint::{Connection, ConnectionError, RecvStream, SendStream};
use iroh::{Endpoint, EndpointAddr, SecretKey};
use serde_json::Value;
use tokio::io::{AsyncRead, AsyncWrite, BufReader, ReadBuf};
use tokio::sync::Mutex;

use crate::gateway::bind_endpoint;
use crate::wire::{Envelope, Refusal, RefusalCode, Request, Response, read_line, write_json};
use crate::{
    ALPN, CLOSE_REVOKED, CLOSE_UNAUTHORIZED, CLOSE_VERSION, LinkError, PROTOCOL_VERSION, PeerKey,
    SessionId, SessionInfo,
};

/// A reconnectable link to one gateway.
///
/// Each call uses a fresh stream on the current connection, dialing again if
/// the previous connection closed. Nothing is retried automatically: a
/// [`LinkError::Transport`] from `launch` means the outcome is unknown; list
/// sessions before launching again.
pub struct LinkClient {
    endpoint: Endpoint,
    gateway: EndpointAddr,
    conn: Mutex<Option<Connection>>,
}

impl LinkClient {
    /// Binds a client endpoint with `secret` as its identity. With `relay`,
    /// uses n0 relays and DNS lookup; otherwise direct addresses in `gateway` only.
    pub async fn new(
        secret: SecretKey,
        gateway: EndpointAddr,
        relay: bool,
    ) -> Result<Self, LinkError> {
        let endpoint = bind_endpoint(secret, relay, None, Vec::new(), None).await?;
        Ok(Self {
            endpoint,
            gateway,
            conn: Mutex::new(None),
        })
    }

    pub fn id(&self) -> PeerKey {
        PeerKey(self.endpoint.id())
    }

    pub fn gateway(&self) -> PeerKey {
        PeerKey(self.gateway.id)
    }

    /// Whether a connection is currently open (it may still be found dead on use).
    pub async fn is_connected(&self) -> bool {
        self.conn
            .lock()
            .await
            .as_ref()
            .is_some_and(|c| c.close_reason().is_none())
    }

    /// Whether the current connection uses a relay path rather than a direct one.
    /// `None` when not connected.
    pub async fn is_relayed(&self) -> Option<bool> {
        let guard = self.conn.lock().await;
        let conn = guard.as_ref().filter(|c| c.close_reason().is_none())?;
        let paths = conn.paths();
        // A direct candidate need not carry any application traffic.
        let selected = paths.iter().find(|path| path.is_selected())?;
        (selected.is_ip() || selected.is_relay()).then(|| selected.is_relay())
    }

    pub async fn list(&self) -> Result<Vec<SessionInfo>, LinkError> {
        let (_, _, value) = self.request(Request::List).await?;
        serde_json::from_value(value).map_err(|e| LinkError::Transport(e.to_string()))
    }

    /// Asks the gateway to launch an owner for `project` (which must be on the
    /// host's allowed list).
    pub async fn launch(&self, project: &Path) -> Result<SessionInfo, LinkError> {
        let (_, _, value) = self
            .request(Request::Launch {
                project: project.to_owned(),
            })
            .await?;
        serde_json::from_value(value).map_err(|e| LinkError::Transport(e.to_string()))
    }

    /// Opens a raw byte stream to the session owner. The first line written must
    /// be the owner hello; the gateway prefixes its `client` with this peer's key.
    pub async fn attach(&self, session: &SessionId) -> Result<SessionStream, LinkError> {
        let (send, recv, _) = self
            .request(Request::Attach {
                session: session.clone(),
            })
            .await?;
        Ok(SessionStream { send, recv })
    }

    /// Opens the session's desktop media stream (relayed at lower priority).
    pub async fn desktop(&self, session: &SessionId) -> Result<SessionStream, LinkError> {
        let (send, recv, _) = self
            .request(Request::Desktop {
                session: session.clone(),
            })
            .await?;
        Ok(SessionStream { send, recv })
    }

    /// Closes the connection; the next call dials again.
    pub async fn disconnect(&self) {
        if let Some(conn) = self.conn.lock().await.take() {
            conn.close(0u32.into(), b"detach");
        }
    }

    pub async fn close(self) {
        self.disconnect().await;
        self.endpoint.close().await;
    }

    async fn connection(&self) -> Result<Connection, LinkError> {
        let mut guard = self.conn.lock().await;
        if let Some(conn) = guard.as_ref().filter(|c| c.close_reason().is_none()) {
            return Ok(conn.clone());
        }
        let conn = self
            .endpoint
            .connect(self.gateway.clone(), ALPN)
            .await
            .map_err(|e| match e {
                iroh::endpoint::ConnectError::Connecting {
                    source: iroh::endpoint::ConnectingError::ConnectionError { source, .. },
                    ..
                } => classify(&source).unwrap_or_else(|| LinkError::Transport(source.to_string())),
                other => classify_connect_message(&other.to_string())
                    .unwrap_or_else(|| LinkError::Transport(other.to_string())),
            })?;
        *guard = Some(conn.clone());
        Ok(conn)
    }

    async fn request(
        &self,
        request: Request,
    ) -> Result<(SendStream, BufReader<RecvStream>, Value), LinkError> {
        let conn = self.connection().await?;
        let exchange = async {
            let (mut send, recv) = conn.open_bi().await.map_err(|e| e.to_string())?;
            write_json(
                &mut send,
                &Envelope {
                    v: PROTOCOL_VERSION,
                    request,
                },
            )
            .await
            .map_err(|e| e.to_string())?;
            let mut recv = BufReader::new(recv);
            let line = read_line(&mut recv)
                .await
                .map_err(|e| e.to_string())?
                .ok_or_else(|| "gateway closed the stream without answering".to_owned())?;
            let response: Response = serde_json::from_slice(&line).map_err(|e| e.to_string())?;
            Ok::<_, String>((send, recv, response))
        };
        match exchange.await {
            Ok((send, recv, Response::Ok(value))) => Ok((send, recv, value)),
            Ok((_, _, Response::Err(refusal))) => Err(LinkError::Refused(refusal)),
            Err(message) => {
                // A stream failure caused by the gateway closing us says why.
                let reason = match conn.close_reason() {
                    Some(reason) => Some(reason),
                    None => {
                        tokio::time::timeout(std::time::Duration::from_millis(200), conn.closed())
                            .await
                            .ok()
                    }
                };
                Err(reason
                    .as_ref()
                    .and_then(classify)
                    .unwrap_or(LinkError::Transport(message)))
            }
        }
    }
}

fn classify(error: &ConnectionError) -> Option<LinkError> {
    if let ConnectionError::ApplicationClosed(close) = error {
        let code = match u32::try_from(u64::from(close.error_code)).ok()? {
            CLOSE_UNAUTHORIZED => RefusalCode::Unauthorized,
            CLOSE_REVOKED => RefusalCode::Revoked,
            CLOSE_VERSION => RefusalCode::Version,
            _ => return None,
        };
        return Some(LinkError::Refused(Refusal {
            code,
            message: String::from_utf8_lossy(&close.reason).into_owned(),
        }));
    }
    classify_connect_message(&error.to_string())
}

fn classify_connect_message(message: &str) -> Option<LinkError> {
    let lower = message.to_ascii_lowercase();
    if lower.contains("no application protocol")
        || lower.contains("application protocol")
        || lower.contains("known protocol")
        || lower.contains("error 120")
        || lower.contains("alpn")
    {
        return Some(LinkError::Refused(Refusal {
            code: RefusalCode::Version,
            message: format!(
                "client and host speak different rig-native-link protocols ({message})"
            ),
        }));
    }
    None
}

/// A bidirectional byte stream to an owner or desktop socket.
#[derive(Debug)]
pub struct SessionStream {
    send: SendStream,
    recv: BufReader<RecvStream>,
}

impl SessionStream {
    pub fn into_split(self) -> (BufReader<RecvStream>, SendStream) {
        (self.recv, self.send)
    }
}

impl AsyncRead for SessionStream {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.recv).poll_read(cx, buf)
    }
}

impl AsyncWrite for SessionStream {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        AsyncWrite::poll_write(Pin::new(&mut self.send), cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        AsyncWrite::poll_flush(Pin::new(&mut self.send), cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        AsyncWrite::poll_shutdown(Pin::new(&mut self.send), cx)
    }
}
