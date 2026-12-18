//! The host side: admission, session listing, launch and stream bridging.

use std::collections::HashMap;
use std::future::Future;
use std::io;
use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use iroh::endpoint::{
    AfterHandshakeOutcome, Connection, EndpointHooks, RecvStream, SendStream, VarInt, presets,
};
use iroh::{Endpoint, EndpointAddr, RelayMode, SecretKey};
use serde_json::Value;
use tokio::io::{AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::task::JoinHandle;

use crate::access::{AccessList, create_private_dir, load_or_generate_secret};
use crate::wire::{
    Envelope, Refusal, RefusalCode, Request, Response, read_line, rewrite_hello, write_json,
};
use crate::{
    ALPN, CLOSE_REVOKED, CLOSE_SHUTDOWN, CLOSE_UNAUTHORIZED, CLOSE_VERSION, LinkError,
    PROTOCOL_VERSION, PeerKey, SessionId, SessionInfo,
};

/// How often the gateway rereads `allowed_peers` for edits made by another process.
const ACCESS_POLL: Duration = Duration::from_millis(250);
/// Priority of owner streams; desktop media streams use a lower one.
const OWNER_PRIORITY: i32 = 1;
const DESKTOP_PRIORITY: i32 = -1;

pub type LaunchFuture<'a> = Pin<Box<dyn Future<Output = Result<SessionId, String>> + Send + 'a>>;

/// Starts an owner session for an allowed project.
///
/// The gateway only calls it with a canonical path equal to one of
/// [`GatewayConfig::allowed_projects`]. Resolve once `<sessions>/<id>.sock`
/// accepts connections; the gateway verifies that before answering.
pub trait SessionLauncher: Send + Sync + 'static {
    fn launch<'a>(&'a self, project: &'a Path) -> LaunchFuture<'a>;
}

pub struct GatewayConfig {
    /// Holds `gateway.key` and `allowed_peers`.
    pub link_dir: PathBuf,
    /// Holds `<id>.sock` owner sockets and `<id>.sock.desktop` media sockets.
    pub sessions_dir: PathBuf,
    /// The only projects a remote launch may name. Canonicalized at start.
    pub allowed_projects: Vec<PathBuf>,
    pub launcher: Option<Arc<dyn SessionLauncher>>,
    /// Local UDP address; default all interfaces on a random port.
    pub bind: Option<SocketAddr>,
    /// Use n0 relays and DNS address lookup. Off means direct addresses only.
    pub relay: bool,
}

impl GatewayConfig {
    pub fn new(link_dir: impl Into<PathBuf>, sessions_dir: impl Into<PathBuf>) -> Self {
        Self {
            link_dir: link_dir.into(),
            sessions_dir: sessions_dir.into(),
            allowed_projects: Vec::new(),
            launcher: None,
            bind: None,
            relay: false,
        }
    }
}

pub struct Gateway {
    endpoint: Endpoint,
    inner: Arc<Inner>,
    tasks: Vec<JoinHandle<()>>,
}

struct Inner {
    access: AccessList,
    sessions_dir: PathBuf,
    projects: Vec<PathBuf>,
    launcher: Option<Arc<dyn SessionLauncher>>,
    live: Mutex<HashMap<PeerKey, Vec<Connection>>>,
}

/// Rejects unknown peers right after the TLS handshake, before any stream.
#[derive(Debug)]
struct Admission {
    access: AccessList,
}

impl EndpointHooks for Admission {
    async fn after_handshake<'a>(&'a self, conn: &'a Connection) -> AfterHandshakeOutcome {
        // Outgoing connections from this endpoint are not expected; only gate incoming.
        if conn.side() == iroh::endpoint::Side::Client {
            return AfterHandshakeOutcome::accept();
        }
        if conn.alpn() != ALPN {
            return AfterHandshakeOutcome::Reject {
                error_code: VarInt::from_u32(CLOSE_VERSION),
                reason: b"incompatible protocol version".to_vec(),
            };
        }
        if self.access.is_allowed(&PeerKey(conn.remote_id())) {
            AfterHandshakeOutcome::accept()
        } else {
            AfterHandshakeOutcome::Reject {
                error_code: VarInt::from_u32(CLOSE_UNAUTHORIZED),
                reason: b"unauthorized".to_vec(),
            }
        }
    }
}

pub(crate) async fn bind_endpoint(
    secret: SecretKey,
    relay: bool,
    bind: Option<SocketAddr>,
    alpns: Vec<Vec<u8>>,
    admission: Option<AccessList>,
) -> Result<Endpoint, LinkError> {
    let mut builder = if relay {
        Endpoint::builder(presets::N0)
    } else {
        Endpoint::builder(presets::Minimal).relay_mode(RelayMode::Disabled)
    };
    builder = builder.secret_key(secret).alpns(alpns);
    if let Some(addr) = bind {
        builder = builder
            .bind_addr(addr)
            .map_err(|e| LinkError::Usage(format!("bind {addr}: {e}")))?;
    }
    if let Some(access) = admission {
        builder = builder.hooks(Admission { access });
    }
    builder
        .bind()
        .await
        .map_err(|e| LinkError::Transport(e.to_string()))
}

impl Gateway {
    pub async fn start(config: GatewayConfig) -> Result<Self, LinkError> {
        create_private_dir(&config.link_dir)?;
        create_private_dir(&config.sessions_dir)?;
        let secret = load_or_generate_secret(&config.link_dir.join("gateway.key"))?;
        let access = AccessList::load(config.link_dir.join("allowed_peers"))?;
        let projects = config
            .allowed_projects
            .iter()
            .filter_map(|p| std::fs::canonicalize(p).ok())
            .collect();
        let endpoint = bind_endpoint(
            secret,
            config.relay,
            config.bind,
            vec![ALPN.to_vec()],
            Some(access.clone()),
        )
        .await?;
        let inner = Arc::new(Inner {
            access,
            sessions_dir: config.sessions_dir,
            projects,
            launcher: config.launcher,
            live: Mutex::new(HashMap::new()),
        });
        let accept = tokio::spawn(accept_loop(endpoint.clone(), inner.clone()));
        let poll = tokio::spawn(poll_access(inner.clone()));
        Ok(Self {
            endpoint,
            inner,
            tasks: vec![accept, poll],
        })
    }

    pub fn id(&self) -> PeerKey {
        PeerKey(self.endpoint.id())
    }

    /// The address iroh advertises (may include relay and discovered addresses).
    pub fn addr(&self) -> EndpointAddr {
        self.endpoint.addr()
    }

    /// Directly dialable addresses of the bound sockets; unspecified binds map to loopback.
    pub fn local_addr(&self) -> EndpointAddr {
        let mut addr = EndpointAddr::new(self.endpoint.id());
        for mut sock in self.endpoint.bound_sockets() {
            if sock.ip().is_unspecified() {
                sock.set_ip(if sock.is_ipv4() {
                    Ipv4Addr::LOCALHOST.into()
                } else {
                    Ipv6Addr::LOCALHOST.into()
                });
            }
            addr = addr.with_ip_addr(sock);
        }
        addr
    }

    pub fn access(&self) -> &AccessList {
        &self.inner.access
    }

    /// Removes `peer` from the persisted list and closes its live connections now.
    pub fn revoke(&self, peer: &PeerKey) -> io::Result<bool> {
        let listed = self.inner.access.revoke(peer)?;
        self.inner.enforce();
        Ok(listed)
    }

    /// Number of live admitted connections from `peer`.
    pub fn live_connections(&self, peer: &PeerKey) -> usize {
        self.inner.live().get(peer).map_or(0, Vec::len)
    }

    pub async fn shutdown(self) {
        for task in &self.tasks {
            task.abort();
        }
        for conns in self.inner.live().drain().map(|(_, c)| c) {
            for conn in conns {
                conn.close(VarInt::from_u32(CLOSE_SHUTDOWN), b"shutdown");
            }
        }
        self.endpoint.close().await;
    }

    /// Runs until the endpoint closes.
    pub async fn closed(&self) {
        self.endpoint.closed().await;
    }
}

impl Inner {
    fn live(&self) -> MutexGuard<'_, HashMap<PeerKey, Vec<Connection>>> {
        self.live.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Closes every live connection whose peer is no longer allowed.
    fn enforce(&self) {
        let mut live = self.live();
        live.retain(|peer, conns| {
            if self.access.is_allowed(peer) {
                return true;
            }
            for conn in conns.drain(..) {
                conn.close(VarInt::from_u32(CLOSE_REVOKED), b"revoked");
            }
            false
        });
    }

    fn unregister(&self, peer: &PeerKey, stable_id: usize) {
        let mut live = self.live();
        if let Some(conns) = live.get_mut(peer) {
            conns.retain(|c| c.stable_id() != stable_id);
            if conns.is_empty() {
                live.remove(peer);
            }
        }
    }
}

async fn poll_access(inner: Arc<Inner>) {
    let mut tick = tokio::time::interval(ACCESS_POLL);
    loop {
        tick.tick().await;
        if let Ok(true) = inner.access.reload_if_changed() {
            inner.enforce();
        }
    }
}

async fn accept_loop(endpoint: Endpoint, inner: Arc<Inner>) {
    while let Some(incoming) = endpoint.accept().await {
        let inner = inner.clone();
        tokio::spawn(async move {
            let Ok(accepting) = incoming.accept() else {
                return;
            };
            let Ok(conn) = accepting.await else {
                return;
            };
            serve_connection(inner, conn).await;
        });
    }
}

async fn serve_connection(inner: Arc<Inner>, conn: Connection) {
    let peer = PeerKey(conn.remote_id());
    inner.live().entry(peer).or_default().push(conn.clone());
    // Revocation may have landed between the handshake hook and registration.
    if !inner.access.is_allowed(&peer) {
        inner.enforce();
    }
    while let Ok((send, recv)) = conn.accept_bi().await {
        tokio::spawn(serve_stream(inner.clone(), peer, send, recv));
    }
    inner.unregister(&peer, conn.stable_id());
}

fn refusal(code: RefusalCode, message: impl Into<String>) -> Response {
    Response::Err(Refusal {
        code,
        message: message.into(),
    })
}

async fn serve_stream(inner: Arc<Inner>, peer: PeerKey, mut send: SendStream, recv: RecvStream) {
    let mut reader = BufReader::new(recv);
    let Ok(Some(line)) = read_line(&mut reader).await else {
        return;
    };
    let response = if !inner.access.is_allowed(&peer) {
        refusal(RefusalCode::Revoked, "access revoked")
    } else {
        match parse_request(&line) {
            Err(response) => response,
            Ok(Request::List) => list_sessions(&inner.sessions_dir)
                .await
                .and_then(|s| serde_json::to_value(s).map_err(io::Error::other))
                .map_or_else(
                    |e| refusal(RefusalCode::BadRequest, e.to_string()),
                    Response::Ok,
                ),
            Ok(Request::Launch { project }) => launch(&inner, &project).await,
            Ok(Request::Attach { session }) => {
                let path = owner_socket(&inner.sessions_dir, &session);
                return bridge(send, reader, &path, Some(peer), OWNER_PRIORITY).await;
            }
            Ok(Request::Desktop { session }) => {
                let path = desktop_socket(&inner.sessions_dir, &session);
                return bridge(send, reader, &path, None, DESKTOP_PRIORITY).await;
            }
        }
    };
    let _ = write_json(&mut send, &response).await;
    let _ = send.finish();
}

fn parse_request(line: &[u8]) -> Result<Request, Response> {
    let value: Value = serde_json::from_slice(line)
        .map_err(|e| refusal(RefusalCode::BadRequest, e.to_string()))?;
    match value.get("v").and_then(Value::as_u64) {
        Some(PROTOCOL_VERSION) => {}
        other => {
            return Err(refusal(
                RefusalCode::Version,
                format!("gateway speaks v{PROTOCOL_VERSION}, request has {other:?}"),
            ));
        }
    }
    serde_json::from_value::<Envelope>(value)
        .map(|e| e.request)
        .map_err(|e| refusal(RefusalCode::BadRequest, e.to_string()))
}

pub(crate) fn owner_socket(dir: &Path, id: &SessionId) -> PathBuf {
    dir.join(format!("{id}.sock"))
}

fn desktop_socket(dir: &Path, id: &SessionId) -> PathBuf {
    dir.join(format!("{id}.sock.desktop"))
}

/// Sessions whose owner socket currently accepts connections.
///
/// Liveness is probed by connecting and immediately closing; owners must treat
/// a connection that closes before its hello as nothing.
pub(crate) async fn list_sessions(dir: &Path) -> io::Result<Vec<SessionInfo>> {
    let mut out = Vec::new();
    let mut entries = match tokio::fs::read_dir(dir).await {
        Ok(e) => e,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(out),
        Err(e) => return Err(e),
    };
    while let Some(entry) = entries.next_entry().await? {
        let name = entry.file_name();
        let Some(stem) = name.to_str().and_then(|n| n.strip_suffix(".sock")) else {
            continue;
        };
        let Ok(id) = SessionId::new(stem) else {
            continue;
        };
        if UnixStream::connect(entry.path()).await.is_ok() {
            let desktop = tokio::fs::symlink_metadata(desktop_socket(dir, &id))
                .await
                .is_ok();
            out.push(SessionInfo { id, desktop });
        }
    }
    out.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(out)
}

fn expand_tilde(path: &Path) -> PathBuf {
    let Some(text) = path.to_str() else {
        return path.to_owned();
    };
    if text == "~" {
        return std::env::var_os("HOME").map_or_else(|| path.to_owned(), PathBuf::from);
    }
    if let Some(rest) = text.strip_prefix("~/")
        && let Some(home) = std::env::var_os("HOME")
    {
        return PathBuf::from(home).join(rest);
    }
    path.to_owned()
}

async fn launch(inner: &Inner, project: &Path) -> Response {
    if inner.projects.is_empty() {
        return refusal(
            RefusalCode::ProjectNotAllowed,
            "no projects are allowed for remote launch; restart the host gateway with --project DIR",
        );
    }
    let expanded = expand_tilde(project);
    let allowed = match tokio::fs::canonicalize(&expanded).await {
        Ok(p)
            if inner
                .projects
                .iter()
                .any(|root| p == *root || p.starts_with(root)) =>
        {
            p
        }
        Ok(_) => {
            return refusal(
                RefusalCode::ProjectNotAllowed,
                format!(
                    "{} is not under an allowed project (restart the host gateway with --project DIR)",
                    project.display()
                ),
            );
        }
        Err(_) => {
            return refusal(
                RefusalCode::ProjectNotAllowed,
                format!("{} does not exist on the host", project.display()),
            );
        }
    };
    let Some(launcher) = &inner.launcher else {
        return refusal(
            RefusalCode::NoLauncher,
            "this gateway cannot launch sessions",
        );
    };
    match launcher.launch(&allowed).await {
        Err(message) => refusal(RefusalCode::LaunchFailed, message),
        Ok(id) => {
            let path = owner_socket(&inner.sessions_dir, &id);
            if UnixStream::connect(&path).await.is_err() {
                return refusal(
                    RefusalCode::LaunchFailed,
                    format!("launched {id} but its owner socket is not live"),
                );
            }
            let desktop = tokio::fs::symlink_metadata(desktop_socket(&inner.sessions_dir, &id))
                .await
                .is_ok();
            serde_json::to_value(SessionInfo { id, desktop }).map_or_else(
                |e| refusal(RefusalCode::LaunchFailed, e.to_string()),
                Response::Ok,
            )
        }
    }
}

/// Answers the attach and then copies bytes both ways until either side ends.
/// With `hello_peer`, the client's first line must be a hello, which is
/// rewritten to the peer's namespace before reaching the owner.
async fn bridge(
    mut send: SendStream,
    mut reader: BufReader<RecvStream>,
    path: &Path,
    hello_peer: Option<PeerKey>,
    priority: i32,
) {
    let uds = match UnixStream::connect(path).await {
        Ok(s) => s,
        Err(e) => {
            let _ = write_json(
                &mut send,
                &refusal(RefusalCode::UnknownSession, format!("no live session: {e}")),
            )
            .await;
            let _ = send.finish();
            return;
        }
    };
    let _ = send.set_priority(priority);
    if write_json(&mut send, &Response::Ok(Value::Null))
        .await
        .is_err()
    {
        return;
    }
    let (mut owner_read, mut owner_write) = uds.into_split();
    let up = async {
        if let Some(peer) = hello_peer {
            let Some(line) = read_line(&mut reader).await? else {
                return Ok(());
            };
            let hello = rewrite_hello(&line, &peer).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "first line must be a hello")
            })?;
            owner_write.write_all(&hello).await?;
        }
        tokio::io::copy(&mut reader, &mut owner_write).await?;
        owner_write.shutdown().await
    };
    let down = async {
        tokio::io::copy(&mut owner_read, &mut send).await?;
        send.finish().map_err(io::Error::other)
    };
    if tokio::try_join!(up, down).is_err() {
        let _ = send.reset(VarInt::from_u32(1));
    }
}
