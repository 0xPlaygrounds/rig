//! Presentation-side session handles. No session store or prompt history.
pub mod preview;
use rig_native_link as link;
use rig_session_protocol::{self as wire, ClientLine, Op, OwnerLine, Status, Versioned};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, VecDeque},
    fs,
    io::{self, Read as _, Write as _},
    os::unix::fs::{DirBuilderExt, FileTypeExt, OpenOptionsExt, PermissionsExt},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader},
    net::UnixStream,
    sync::mpsc,
    time::timeout,
};
use uuid::Uuid;
pub type SessionId = String;
pub type RequestId = String;
pub type HostId = String;
const LOCAL: &str = "local";
const WAIT: Duration = Duration::from_secs(15);
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionInfo {
    pub id: SessionId,
    pub label: String,
    pub project: PathBuf,
    pub host: HostId,
    pub attachable: bool,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Outcome {
    Accepted,
    Delivered,
    Completed,
    Returned(serde_json::Value),
    Stopped,
    Unknown,
    Refused(String),
    Failed(String),
}
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    Welcome {
        session: String,
        incarnation: String,
    },
    State {
        incarnation: String,
        seq: u64,
        state: wire::State,
    },
    Outcome {
        request: RequestId,
        result: Outcome,
    },
    Stale {
        reason: String,
    },
    Resynced,
    Path {
        relayed: Option<bool>,
    },
}
fn root() -> io::Result<PathBuf> {
    let home = std::env::var_os("RIG_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::home_dir().map(|p| p.join(".rig")))
        .ok_or_else(|| io::Error::other("no Rig home"))?;
    Ok(home.join("native"))
}
fn private_dir(dir: PathBuf) -> io::Result<PathBuf> {
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(&dir)?;
    let meta = dir.symlink_metadata()?;
    if !meta.is_dir() || meta.permissions().mode() & 0o077 != 0 {
        return Err(io::Error::other(
            "native session directory must be private (0700)",
        ));
    }
    Ok(dir)
}
fn sessions() -> io::Result<PathBuf> {
    private_dir(root()?.join("sessions"))
}
fn socket(id: &str) -> io::Result<PathBuf> {
    let id = link::SessionId::new(id).map_err(io::Error::other)?;
    Ok(sessions()?.join(format!("{id}.sock")))
}
fn local(id: String, project: PathBuf) -> SessionInfo {
    let label = project
        .file_name()
        .and_then(|s| s.to_str())
        .map_or_else(|| id.clone(), |s| format!("{s} · {id}"));
    SessionInfo {
        id,
        label,
        host: LOCAL.to_owned(),
        project,
        attachable: true,
    }
}
pub fn discover() -> io::Result<Vec<SessionInfo>> {
    let mut list = Vec::new();
    for entry in fs::read_dir(sessions()?)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension() != Some("sock".as_ref()) || !entry.file_type()?.is_socket() {
            continue;
        }
        let Some(id) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if link::SessionId::new(id).is_ok()
            && std::os::unix::net::UnixStream::connect(&path).is_ok()
        {
            let project = fs::read_link(path.with_extension("project")).unwrap_or_default();
            list.push(local(id.to_owned(), project));
        }
    }
    list.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(list)
}
/// Spawn the launcher (not its generated agent) in a separate POSIX session.
pub fn spawn_session(project: &Path) -> io::Result<SessionInfo> {
    let project = project.canonicalize()?;
    let launcher =
        std::env::var_os("RIG_LAUNCHER").ok_or_else(|| io::Error::other("No RIG_LAUNCHER"))?;
    // 16 hex chars (64 bits of entropy) keep Unix socket paths comfortably under
    // Linux's 108-byte sun_path limit even with longer RIG_HOME directories.
    let id: String = Uuid::new_v4().simple().to_string().chars().take(16).collect();
    let path = socket(&id)?;
    if path.as_os_str().len() + 8 > 107 {
        return Err(io::Error::other(
            "RIG_HOME path is too long for private Unix sockets; use a shorter RIG_HOME",
        ));
    }
    let mut command = Command::new("setsid");
    command
        .arg(launcher)
        .arg("--native-owner")
        .current_dir(&project)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    for name in rig_harness_protocol::env::AGENT_ONLY
        .iter()
        .copied()
        .chain([
            "RIG_SESSION",
            "RIG_START",
            "RIG_RUN",
            "RIG_LAUNCHER",
            "RIG_LAUNCHER_STAMP",
            "WAYLAND_DISPLAY",
            "DISPLAY",
            "SWAYSOCK",
            "DBUS_SESSION_BUS_ADDRESS",
        ])
    {
        command.env_remove(name);
    }
    let mut child = command.env(wire::SOCKET_ENV, &path).spawn()?;
    let stderr_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let stderr_reader = child.stderr.take().map(|mut stderr| {
        let buf = Arc::clone(&stderr_buf);
        std::thread::spawn(move || {
            const LIMIT: usize = 4096;
            let mut chunk = [0u8; 512];
            while let Ok(n) = stderr.read(&mut chunk) {
                if n == 0 {
                    break;
                }
                if let Ok(mut captured) = buf.lock()
                    && captured.len() < LIMIT
                {
                    let take = (LIMIT - captured.len()).min(n);
                    if let Some(slice) = chunk.get(..take) {
                        captured.extend_from_slice(slice);
                    }
                }
            }
        })
    });
    let start = Instant::now();
    while !path
        .symlink_metadata()
        .is_ok_and(|m| m.file_type().is_socket())
    {
        if let Some(status) = child.try_wait()? {
            if let Some(handle) = stderr_reader {
                let _ = handle.join();
            }
            let captured = stderr_buf
                .lock()
                .ok()
                .map(|b| String::from_utf8_lossy(&b).trim().to_owned())
                .unwrap_or_default();
            return Err(classify_owner_exit(status, &captured));
        }
        if start.elapsed() > Duration::from_secs(90) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "Owner did not bind socket within 90s",
            ));
        }
        std::thread::sleep(Duration::from_millis(40));
    }
    let marker = path.with_extension("project");
    let _ = std::os::unix::fs::symlink(&project, &marker);
    std::thread::spawn(move || {
        let _ = child.wait();
        let _ = fs::remove_file(marker);
    });
    Ok(local(id, project))
}

fn classify_owner_exit(status: std::process::ExitStatus, stderr: &str) -> io::Error {
    let lower = stderr.to_ascii_lowercase();
    if lower.contains("unknown option `--native-owner`")
        || (lower.contains("unknown option") && lower.contains("native-owner"))
    {
        return io::Error::other(
            "host build is missing rig_owner::OwnerPlugin; add \"rig_owner::OwnerPlugin\" to [plugins].enable in settings.toml and run `rig build`",
        );
    }
    let summary = stderr
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .take(3)
        .collect::<Vec<_>>()
        .join("; ");
    if summary.is_empty() {
        io::Error::other(format!(
            "owner launcher exited ({status}); check that rig_owner::OwnerPlugin is enabled in settings.toml and `rig build` succeeded"
        ))
    } else {
        io::Error::other(format!("owner launcher exited ({status}): {summary}"))
    }
}

impl Outcome {
    pub fn is_final(&self) -> bool {
        !matches!(self, Self::Accepted | Self::Delivered)
    }
    pub fn label(&self) -> &'static str {
        match self {
            Self::Accepted => "accepted",
            Self::Delivered => "delivered",
            Self::Completed | Self::Returned(_) => "completed",
            Self::Refused(_) => "refused",
            Self::Failed(_) => "failed",
            Self::Stopped => "stopped",
            Self::Unknown => "unknown",
        }
    }
}
pub struct Launcher;
impl link::SessionLauncher for Launcher {
    fn launch<'a>(&'a self, project: &'a Path) -> link::LaunchFuture<'a> {
        let project = project.to_owned();
        Box::pin(async move {
            let session = tokio::task::spawn_blocking(move || spawn_session(&project))
                .await
                .map_err(|e| e.to_string())?
                .map_err(|e| e.to_string())?;
            link::SessionId::new(session.id).map_err(|e| e.to_string())
        })
    }
}
pub fn host(args: Vec<String>) -> io::Result<String> {
    runtime()?
        .block_on(link::cli_with_launcher(args, Some(Arc::new(Launcher))))
        .map_err(io::Error::other)
}
fn runtime() -> io::Result<tokio::runtime::Runtime> {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
}
/// Result of pairing this machine with a remote host under an alias.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PairResult {
    pub alias: String,
    pub host_key: String,
    pub local_key: String,
    pub allow_command: String,
}

/// Ensures this machine's iroh identity key exists and returns its z-base-32 public key.
pub fn local_peer_key() -> io::Result<String> {
    let secret =
        link::load_or_generate_secret(&private_dir(root()?.join("link"))?.join("gateway.key"))?;
    Ok(link::PeerKey(secret.public()).to_string())
}

fn validate_address(address: &str) -> io::Result<String> {
    let address = address.trim();
    let (key, ip) = address
        .split_once('@')
        .map_or((address, None), |(key, ip)| (key, Some(ip)));
    let key = key.parse::<link::PeerKey>().map_err(io::Error::other)?;
    if let Some(ip) = ip {
        let addr: std::net::SocketAddr = ip
            .parse()
            .map_err(|e| io::Error::other(format!("invalid host socket address {ip:?}: {e}")))?;
        Ok(format!("{key}@{addr}"))
    } else {
        Ok(key.to_string())
    }
}

fn resolve(address: &str) -> io::Result<String> {
    let address = address.trim();
    if address
        .split('@')
        .next()
        .and_then(|k| k.parse::<link::PeerKey>().ok())
        .is_some()
    {
        return validate_address(address);
    }
    let id = link::SessionId::new(address).map_err(|_| {
        io::Error::other(format!(
            "invalid host key or alias {address:?}; pass a z-base-32 host key or an alias saved with `rig host pair`"
        ))
    })?;
    let path = root()?.join("peers").join(id.as_str());
    let key = fs::read_to_string(&path).map_err(|e| {
        if e.kind() == io::ErrorKind::NotFound {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!(
                    "unknown host alias {address:?}; run `rig host pair {address} <host-key>` first (or pass a z-base-32 host key)"
                ),
            )
        } else {
            e
        }
    })?;
    Ok(key.trim().to_owned())
}

pub fn remember_peer(alias: &str, key: &str) -> io::Result<()> {
    if alias == LOCAL {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "alias \"local\" is reserved for local sessions",
        ));
    }
    let id = link::SessionId::new(alias).map_err(io::Error::other)?;
    let validated = validate_address(key)?;
    let path = private_dir(root()?.join("peers"))?.join(id.as_str());
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(&path)?;
    file.write_all(validated.as_bytes())?;
    file.sync_all()
}

/// Removes a remembered remote host alias. Returns whether it existed.
pub fn forget_peer(alias: &str) -> io::Result<bool> {
    let id = link::SessionId::new(alias).map_err(io::Error::other)?;
    let path = root()?.join("peers").join(id.as_str());
    match fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}

/// Lists remembered remote host aliases sorted by alias.
pub fn known_peers() -> io::Result<Vec<(String, String)>> {
    let dir = root()?.join("peers");
    let entries = match fs::read_dir(&dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };
    let mut peers = Vec::new();
    for entry in entries {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if link::SessionId::new(&name).is_err() {
            continue;
        }
        if let Ok(key) = fs::read_to_string(entry.path()) {
            let key = key.trim().to_owned();
            if !key.is_empty() {
                peers.push((name, key));
            }
        }
    }
    peers.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(peers)
}

fn default_local_label() -> String {
    let raw = std::env::var("HOSTNAME")
        .ok()
        .or_else(|| fs::read_to_string("/etc/hostname").ok())
        .unwrap_or_default();
    let short = raw.trim().split('.').next().unwrap_or_default();
    let clean: String = short
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(32)
        .collect();
    if clean.is_empty() {
        "laptop".to_owned()
    } else {
        clean
    }
}

/// Remembers `host_key` under `alias`, ensures this machine's own key exists,
/// and returns the exact `rig host allow` command to run on the remote host.
pub fn pair_peer(
    alias: &str,
    host_key: &str,
    local_label: Option<&str>,
) -> io::Result<PairResult> {
    let validated_host = validate_address(host_key)?;
    remember_peer(alias, &validated_host)?;
    let local_key = local_peer_key()?;
    let label = local_label
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or_else(default_local_label, str::to_owned);
    let allow_command = format!("rig host allow {local_key} {label}");
    Ok(PairResult {
        alias: alias.to_owned(),
        host_key: validated_host,
        local_key,
        allow_command,
    })
}

fn format_link_error(err: link::LinkError, local_key: &str, target: &str) -> io::Error {
    match err {
        link::LinkError::Refused(refusal) => match refusal.code {
            link::RefusalCode::Unauthorized => io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "peer not allowed by host {target:?}; on the host run: rig host allow {local_key}"
                ),
            ),
            link::RefusalCode::Revoked => io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "peer access was revoked by host {target:?}; on the host run: rig host allow {local_key}"
                ),
            ),
            link::RefusalCode::Version => io::Error::other(format!(
                "incompatible protocol version with {target:?} ({}); rebuild client and host from the same rig version",
                refusal.message
            )),
            link::RefusalCode::ProjectNotAllowed => io::Error::new(
                io::ErrorKind::PermissionDenied,
                refusal.message,
            ),
            link::RefusalCode::LaunchFailed => io::Error::other(refusal.message),
            link::RefusalCode::UnknownSession => io::Error::new(
                io::ErrorKind::NotFound,
                format!("session not found on {target:?}: {}", refusal.message),
            ),
            link::RefusalCode::NoLauncher => io::Error::other(format!(
                "host {target:?} cannot launch sessions: {}",
                refusal.message
            )),
            link::RefusalCode::BadRequest => io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid request to {target:?}: {}", refusal.message),
            ),
        },
        link::LinkError::Transport(message) => io::Error::new(
            io::ErrorKind::NotConnected,
            format!(
                "host {target:?} unreachable ({message}); check that the gateway is running (`rig host status`) and both machines can reach the iroh relay"
            ),
        ),
        link::LinkError::Io(e) => e,
        link::LinkError::Usage(msg) => io::Error::new(io::ErrorKind::InvalidInput, msg),
    }
}

fn format_timeout(target: &str, secs: u64) -> io::Error {
    io::Error::new(
        io::ErrorKind::TimedOut,
        format!(
            "host {target:?} unreachable (timed out after {secs}s); check that `rig host start` or `rig host serve --relay` is running on the host"
        ),
    )
}

async fn dial(address: &str) -> io::Result<link::LinkClient> {
    let (key, ip) = address
        .split_once('@')
        .map_or((address, None), |(key, ip)| (key, Some(ip)));
    let mut addr =
        link::EndpointAddr::new(key.parse::<link::PeerKey>().map_err(io::Error::other)?.0);
    if let Some(ip) = ip {
        addr = addr.with_ip_addr(ip.parse().map_err(io::Error::other)?);
    }
    let secret =
        link::load_or_generate_secret(&private_dir(root()?.join("link"))?.join("gateway.key"))?;
    let local_key = link::PeerKey(secret.public()).to_string();
    link::LinkClient::new(secret, addr, ip.is_none())
        .await
        .map_err(|e| format_link_error(e, &local_key, address))
}

fn remote(display_host: &str, resolved_addr: &str, id: link::SessionId) -> SessionInfo {
    let host = if display_host == LOCAL {
        resolved_addr
    } else {
        display_host
    };
    SessionInfo {
        id: format!("{resolved_addr}/{id}"),
        label: id.to_string(),
        project: PathBuf::new(),
        host: host.into(),
        attachable: true,
    }
}

pub fn remote_sessions(address: &str) -> io::Result<Vec<SessionInfo>> {
    let display = address.trim();
    let resolved = resolve(display)?;
    runtime()?.block_on(async {
        let client = dial(&resolved).await?;
        let local_key = client.id().to_string();
        let result = match timeout(WAIT, client.list()).await {
            Ok(Ok(ids)) => Ok(ids
                .into_iter()
                .map(|s| remote(display, &resolved, s.id))
                .collect()),
            Ok(Err(e)) => Err(format_link_error(e, &local_key, display)),
            Err(_) => Err(format_timeout(display, WAIT.as_secs())),
        };
        client.close().await;
        result
    })
}

pub fn remote_spawn(address: &str, project: &Path) -> io::Result<SessionInfo> {
    let display = address.trim();
    let resolved = resolve(display)?;
    runtime()?.block_on(async {
        let client = dial(&resolved).await?;
        let local_key = client.id().to_string();
        const SPAWN_WAIT: Duration = Duration::from_secs(100);
        let result = match timeout(SPAWN_WAIT, client.launch(project)).await {
            Ok(Ok(s)) => Ok(remote(display, &resolved, s.id)),
            Ok(Err(e)) => Err(format_link_error(e, &local_key, display)),
            Err(_) => Err(format_timeout(display, SPAWN_WAIT.as_secs())),
        };
        client.close().await;
        result
    })
}
trait Stream: AsyncRead + AsyncWrite + Unpin + Send {}
impl<T: AsyncRead + AsyncWrite + Unpin + Send> Stream for T {}
struct Transport {
    stream: Box<dyn Stream>,
    _client: Option<link::LinkClient>,
}
async fn attach(id: &str, media: bool) -> io::Result<Transport> {
    if let Some((addr, name)) = id.split_once('/') {
        let resolved = resolve(addr)?;
        let session = link::SessionId::new(name).map_err(io::Error::other)?;
        let client = dial(&resolved).await?;
        let local_key = client.id().to_string();
        let stream = match if media {
            client.desktop(&session).await
        } else {
            client.attach(&session).await
        } {
            Ok(stream) => stream,
            Err(e) => {
                client.close().await;
                return Err(format_link_error(e, &local_key, addr));
            }
        };
        Ok(Transport {
            stream: Box::new(stream),
            _client: Some(client),
        })
    } else {
        let path = socket(id)?;
        let path = if media {
            path.with_extension("sock.desktop")
        } else {
            path
        };
        Ok(Transport {
            stream: Box::new(UnixStream::connect(path).await?),
            _client: None,
        })
    }
}
/// A request handed to the owner with no final outcome yet, and the owner
/// run it was meant for.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingRequest {
    pub id: RequestId,
    pub incarnation: String,
}
/// What a link must hand to the next process so its requests stay
/// answerable: the client identity the owner's ledger keys them by, the
/// unresolved ones, and the outcomes not yet drained. Resuming asks only
/// [`ClientLine::Status`]; it never sends a request again.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Checkpoint {
    pub session: SessionId,
    pub client: String,
    /// Possibly in flight or carried out; ordered by id.
    pub pending: Vec<PendingRequest>,
    /// Outcome events still queued for `try_recv`, oldest first.
    pub outcomes: Vec<(RequestId, Outcome)>,
}
#[derive(Default)]
struct Mailbox {
    queue: VecDeque<Event>,
    live: Option<String>,
    /// Requests handed to the transport without a final outcome, by id.
    pending: BTreeMap<RequestId, String>,
}
impl Mailbox {
    fn checkpoint(&self, session: &SessionId, client: &str) -> Checkpoint {
        Checkpoint {
            session: session.clone(),
            client: client.to_owned(),
            pending: self
                .pending
                .iter()
                .map(|(id, incarnation)| PendingRequest {
                    id: id.clone(),
                    incarnation: incarnation.clone(),
                })
                .collect(),
            outcomes: self
                .queue
                .iter()
                .filter_map(|event| match event {
                    Event::Outcome { request, result } => Some((request.clone(), result.clone())),
                    _ => None,
                })
                .collect(),
        }
    }
    fn restore(checkpoint: Checkpoint) -> Self {
        Self {
            queue: checkpoint
                .outcomes
                .into_iter()
                .map(|(request, result)| Event::Outcome { request, result })
                .collect(),
            live: None,
            pending: checkpoint
                .pending
                .into_iter()
                .map(|p| (p.id, p.incarnation))
                .collect(),
        }
    }
}
type Wake = Arc<dyn Fn() + Send + Sync>;
struct Receiver {
    mail: Arc<Mutex<Mailbox>>,
    wake: Wake,
}
impl Receiver {
    fn emit(&self, event: Event) {
        if let Ok(mut m) = self.mail.lock() {
            // Settled in the same critical section as it is queued, so a
            // checkpoint sees a request either pending or with its outcome.
            if let Event::Outcome { request, result } = &event
                && result.is_final()
            {
                m.pending.remove(request);
            }
            match &event {
                Event::State { .. } => m.queue.retain(|e| !matches!(e, Event::State { .. })),
                Event::Stale { .. } => {
                    m.live = None;
                    m.queue.retain(|e| !matches!(e, Event::Stale { .. }));
                }
                Event::Outcome { request, .. } => m
                    .queue
                    .retain(|e| !matches!(e,Event::Outcome{request:id,..} if id==request)),
                _ => {}
            }
            m.queue.push_back(event);
        }
        (self.wake)();
    }
    fn result(&self, id: String, result: Outcome) {
        self.emit(Event::Outcome {
            request: id,
            result,
        })
    }
    /// Reports `id` unknown while the link is down, keeping it pending so
    /// the next connection asks after it.
    fn lost(&self, id: String) {
        if let Ok(mut m) = self.mail.lock() {
            m.queue
                .retain(|e| !matches!(e, Event::Outcome { request, .. } if *request == id));
            m.queue.push_back(Event::Outcome {
                request: id,
                result: Outcome::Unknown,
            });
        }
        (self.wake)();
    }
    fn pending(&self) -> Vec<(RequestId, String)> {
        self.mail
            .lock()
            .map(|m| {
                m.pending
                    .iter()
                    .map(|(id, inc)| (id.clone(), inc.clone()))
                    .collect()
            })
            .unwrap_or_default()
    }
}
pub struct Connection {
    id: String,
    client: String,
    mail: Arc<Mutex<Mailbox>>,
    tx: mpsc::Sender<ClientLine>,
    _stop: tokio::sync::oneshot::Sender<()>,
    wake: Wake,
}
impl Connection {
    pub fn session(&self) -> &SessionId {
        &self.id
    }
    pub fn try_recv(&self) -> Option<Event> {
        self.mail.lock().ok()?.queue.pop_front()
    }
    pub fn send(&self, op: Op) -> RequestId {
        let id = Uuid::new_v4().to_string();
        let mut m = self.mail.lock().unwrap_or_else(|e| e.into_inner());
        let sent = m.live.clone().filter(|incarnation| {
            self.tx
                .try_send(ClientLine::Request {
                    id: id.clone(),
                    incarnation: incarnation.clone(),
                    op,
                })
                .is_ok()
        });
        if let Some(incarnation) = sent {
            m.pending.insert(id.clone(), incarnation);
        } else {
            m.queue.push_back(Event::Outcome {
                request: id.clone(),
                result: Outcome::Refused("Not connected or busy; not sent".into()),
            });
            drop(m);
            (self.wake)();
        }
        id
    }
    /// The link's identity, unresolved requests and undrained outcomes, taken
    /// atomically. Leaves the link running and its queue untouched; the
    /// caller stops dispatch before taking it for a handoff.
    pub fn checkpoint(&self) -> Checkpoint {
        let m = self.mail.lock().unwrap_or_else(|e| e.into_inner());
        m.checkpoint(&self.id, &self.client)
    }
    pub fn connect(session: &SessionId, waker: Wake) -> io::Result<Self> {
        let client = Uuid::new_v4().to_string();
        Self::start(session.clone(), client, Mailbox::default(), waker)
    }
    /// Reconnects as the checkpointed client: its undrained outcomes come
    /// first, then each pending request meant for the welcoming owner run is
    /// asked after by status; one meant for another run is [`Outcome::Unknown`].
    /// Nothing is resent. Sending waits for a fresh state as usual.
    pub fn resume(checkpoint: Checkpoint, waker: Wake) -> io::Result<Self> {
        let sized = |s: &str| !s.is_empty() && s.len() <= wire::ID_LIMIT;
        if !sized(&checkpoint.client) || !checkpoint.pending.iter().all(|p| sized(&p.id)) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "checkpoint client and request ids must have 1 to {} bytes",
                    wire::ID_LIMIT
                ),
            ));
        }
        let session = checkpoint.session.clone();
        let client = checkpoint.client.clone();
        let restored = !checkpoint.outcomes.is_empty();
        let connection = Self::start(session, client, Mailbox::restore(checkpoint), waker)?;
        if restored {
            (connection.wake)();
        }
        Ok(connection)
    }
    fn start(id: SessionId, client: String, mail: Mailbox, waker: Wake) -> io::Result<Self> {
        let mail = Arc::new(Mutex::new(mail));
        let (tx, mut rx) = mpsc::channel(32);
        let (stop, quit) = tokio::sync::oneshot::channel();
        let sink = Receiver {
            mail: mail.clone(),
            wake: waker.clone(),
        };
        let address = id.clone();
        let me = client.clone();
        let rt = runtime()?;
        std::thread::Builder::new()
            .name("native-session".into())
            .spawn(move || {
                rt.block_on(async {
                    tokio::select! {_=quit=>{},_=supervise(&address,&me,&sink,&mut rx)=>{}}
                });
            })?;
        Ok(Self {
            id,
            client,
            mail,
            tx,
            _stop: stop,
            wake: waker,
        })
    }
}
async fn supervise(id: &str, client: &str, sink: &Receiver, rx: &mut mpsc::Receiver<ClientLine>) {
    let mut delay = 1;
    loop {
        let why = match timeout(WAIT, attach(id, false)).await {
            Ok(Ok(transport)) => {
                delay = 1;
                exchange(transport, sink, rx, client)
                    .await
                    .err()
                    .map_or_else(|| "disconnected".into(), |e| e.to_string())
            }
            Ok(Err(e)) => e.to_string(),
            Err(_) => format!(
                "host unreachable (dial timed out after {}s); check that the host gateway is running",
                WAIT.as_secs()
            ),
        };
        sink.emit(Event::Stale { reason: why });
        while let Ok(line) = rx.try_recv() {
            if let ClientLine::Request { id, .. } = line {
                sink.result(id, Outcome::Refused("disconnected before send".into()));
            }
        }
        for (req, _) in sink.pending() {
            sink.lost(req);
        }
        tokio::time::sleep(Duration::from_secs(delay)).await;
        delay = (delay * 2).min(15);
    }
}
async fn send_line(writer: &mut (impl AsyncWrite + Unpin), line: ClientLine) -> io::Result<()> {
    let mut bytes = serde_json::to_vec(&Versioned::new(line))?;
    if bytes.len() > wire::CLIENT_LINE_LIMIT {
        return Err(io::Error::other("request too large"));
    }
    bytes.push(b'\n');
    timeout(WAIT, writer.write_all(&bytes)).await??;
    Ok(())
}
async fn exchange(
    mut transport: Transport,
    sink: &Receiver,
    rx: &mut mpsc::Receiver<ClientLine>,
    client: &str,
) -> io::Result<()> {
    let (rd, mut wr) = tokio::io::split(&mut transport.stream);
    let mut rd = BufReader::new(rd).take((wire::OWNER_LINE_LIMIT + 1) as u64);
    send_line(
        &mut wr,
        ClientLine::Hello {
            client: client.into(),
            renderers: vec![wire::JSON_RESULT.into()],
        },
    )
    .await?;
    let mut bytes = Vec::new();
    let mut generation = None;
    let mut seq_seen = None;
    let mut last_path = None;
    let mut check = tokio::time::interval(Duration::from_secs(2));
    check.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        tokio::select! {
        _ = check.tick(), if transport._client.is_some() => {
            if let Some(link) = &transport._client {
                let relayed = link.is_relayed().await;
                if last_path != Some(relayed) {
                    sink.emit(Event::Path { relayed });
                    last_path = Some(relayed);
                }
            }
        },
        line=rx.recv()=>{
        let Some(line)=line else{return Ok(())};
        send_line(&mut wr,line).await?;
        },
        read=rd.read_until(b'\n',&mut bytes)=>{
        if read?==0||bytes.last()!=Some(&b'\n'){return Err(io::Error::other("session closed or oversized response"));}
        let msg:Versioned<OwnerLine>=serde_json::from_slice(&bytes)?;bytes.clear();rd.set_limit((wire::OWNER_LINE_LIMIT+1) as u64);
        if msg.v != wire::VERSION {
            return Err(io::Error::other(format!(
                "incompatible owner protocol version (client expects v{}, host sent v{}); rebuild client and host from the same rig version",
                wire::VERSION,
                msg.v
            )));
        }
        match msg.line {
        OwnerLine::Welcome{session,incarnation,renderers}=>{
        if generation.is_some() || renderers.iter().any(|r| r != wire::JSON_RESULT) {
            return Err(io::Error::other("unexpected owner handshake"));
        }
        generation=Some(incarnation.clone());sink.emit(Event::Welcome{session,incarnation:incarnation.clone()});
        for (id, meant) in sink.pending() {
            if meant == incarnation {
                send_line(&mut wr, ClientLine::Status { id }).await?;
            } else {
                // Another owner run kept that ledger; this one cannot know.
                sink.result(id, Outcome::Unknown);
            }
        }
        },
        OwnerLine::State{incarnation,seq,state}=>{
        if generation.as_ref()!=Some(&incarnation)||seq_seen.is_some_and(|old|seq<=old){return Err(io::Error::other("out of order owner state"));}
        if seq_seen.is_none(){if let Ok(mut m)=sink.mail.lock(){m.live=Some(incarnation.clone());}sink.emit(Event::Resynced);}
        seq_seen=Some(seq);sink.emit(Event::State{incarnation,seq,state});
        },
        OwnerLine::Outcome(o)=>{
        let detail=o.detail.unwrap_or_default();let result=match o.status{Status::Accepted=>Outcome::Accepted,Status::Delivered=>Outcome::Delivered,Status::Completed=>o.result.map_or(Outcome::Completed,Outcome::Returned),Status::Failed=>Outcome::Failed(detail),Status::Refused=>Outcome::Refused(detail),Status::Stopped=>Outcome::Stopped,Status::Unknown=>Outcome::Unknown};sink.result(o.id,result);
        },
        OwnerLine::Error{id:Some(id),message,..}=>sink.result(id,Outcome::Refused(message)),
        OwnerLine::Error{id:None,message,..}=>return Err(io::Error::other(message)),
        }
        }
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::panic_in_result_fn
    )]

    use super::*;

    #[test]
    fn error_formatting_covers_all_remote_failure_modes() {
        let local_key = link::PeerKey(link::SecretKey::generate().public()).to_string();

        let unauth = format_link_error(
            link::LinkError::Refused(link::Refusal {
                code: link::RefusalCode::Unauthorized,
                message: "unauthorized".into(),
            }),
            &local_key,
            "coder",
        );
        assert_eq!(unauth.kind(), io::ErrorKind::PermissionDenied);
        assert!(unauth.to_string().contains("peer not allowed"));
        assert!(unauth.to_string().contains(&format!("rig host allow {local_key}")));

        let version = format_link_error(
            link::LinkError::Refused(link::Refusal {
                code: link::RefusalCode::Version,
                message: "gateway speaks v1, request has Some(99)".into(),
            }),
            &local_key,
            "coder",
        );
        assert!(version.to_string().contains("incompatible protocol version"));
        assert!(version.to_string().contains("rebuild client and host"));

        let unreachable = format_link_error(
            link::LinkError::Transport("timed out".into()),
            &local_key,
            "coder",
        );
        assert_eq!(unreachable.kind(), io::ErrorKind::NotConnected);
        assert!(unreachable.to_string().contains("unreachable"));
        assert!(unreachable.to_string().contains("rig host status"));

        let timed = format_timeout("coder", 15);
        assert_eq!(timed.kind(), io::ErrorKind::TimedOut);
        assert!(timed.to_string().contains("unreachable"));
    }

    #[test]
    fn classify_owner_exit_detects_missing_owner_plugin() {
        let status = Command::new("false").status().unwrap();
        let err = classify_owner_exit(
            status,
            "rig: unknown option `--native-owner`; this build's plugins take:\n  --print",
        );
        assert!(err.to_string().contains("rig_owner::OwnerPlugin"), "{err}");
        assert!(err.to_string().contains("rig build"), "{err}");
    }

    #[test]
    fn remember_peer_rejects_reserved_local_alias() {
        let key = link::PeerKey(link::SecretKey::generate().public()).to_string();
        let err = remember_peer("local", &key).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(err.to_string().contains("reserved"));
    }

    fn bare(live: Option<&str>) -> (Connection, mpsc::Receiver<ClientLine>, Receiver) {
        let mail = Arc::new(Mutex::new(Mailbox {
            live: live.map(str::to_owned),
            ..Mailbox::default()
        }));
        let (tx, rx) = mpsc::channel(4);
        let (stop, _) = tokio::sync::oneshot::channel();
        let wake: Wake = Arc::new(|| {});
        let sink = Receiver {
            mail: mail.clone(),
            wake: wake.clone(),
        };
        let connection = Connection {
            id: "s1".into(),
            client: "c1".into(),
            mail,
            tx,
            _stop: stop,
            wake,
        };
        (connection, rx, sink)
    }

    fn op() -> Op {
        Op::Command {
            agent: "main".into(),
            line: "/x".into(),
        }
    }

    #[test]
    fn checkpoint_keeps_unresolved_and_undrained_without_consuming() {
        let (connection, mut rx, sink) = bare(Some("inc1"));
        let done = connection.send(op());
        let running = connection.send(op());
        let sent: Vec<_> = std::iter::from_fn(|| rx.try_recv().ok()).collect();
        assert_eq!(sent.len(), 2);
        sink.result(done.clone(), Outcome::Completed);
        sink.result(running.clone(), Outcome::Delivered);

        let checkpoint = connection.checkpoint();
        assert_eq!(checkpoint.client, "c1");
        assert_eq!(
            checkpoint.pending,
            vec![PendingRequest {
                id: running.clone(),
                incarnation: "inc1".into()
            }]
        );
        assert_eq!(
            checkpoint.outcomes,
            vec![
                (done.clone(), Outcome::Completed),
                (running.clone(), Outcome::Delivered)
            ]
        );
        // Not consuming: the link still drains what it had.
        assert_eq!(
            connection.try_recv(),
            Some(Event::Outcome {
                request: done,
                result: Outcome::Completed
            })
        );

        let json = serde_json::to_string(&checkpoint).unwrap();
        let back: Checkpoint = serde_json::from_str(&json).unwrap();
        assert_eq!(back, checkpoint);
    }

    #[test]
    fn unsent_requests_are_refused_and_never_pending() {
        let (connection, _rx, _sink) = bare(None);
        let id = connection.send(op());
        let checkpoint = connection.checkpoint();
        assert!(checkpoint.pending.is_empty());
        assert!(matches!(
            checkpoint.outcomes.as_slice(),
            [(r, Outcome::Refused(_))] if *r == id
        ));
    }

    async fn say(wr: &mut (impl AsyncWrite + Unpin), line: OwnerLine) {
        let mut bytes = serde_json::to_vec(&Versioned::new(line)).unwrap();
        bytes.push(b'\n');
        wr.write_all(&bytes).await.unwrap();
    }

    #[tokio::test]
    async fn resume_asks_status_for_its_run_and_never_resends() {
        let checkpoint = Checkpoint {
            session: "s1".into(),
            client: "c1".into(),
            pending: vec![
                PendingRequest {
                    id: "long".into(),
                    incarnation: "inc1".into(),
                },
                PendingRequest {
                    id: "old".into(),
                    incarnation: "inc0".into(),
                },
            ],
            outcomes: vec![("seen".into(), Outcome::Completed)],
        };
        let mail = Arc::new(Mutex::new(Mailbox::restore(checkpoint)));
        let sink = Receiver {
            mail: mail.clone(),
            wake: Arc::new(|| {}),
        };
        let (_tx, mut rx) = mpsc::channel(4);
        let (near, far) = tokio::io::duplex(1 << 16);
        let transport = Transport {
            stream: Box::new(near),
            _client: None,
        };
        let owner = async move {
            let (rd, mut wr) = tokio::io::split(far);
            let mut lines = BufReader::new(rd).lines();
            let mut heard = Vec::new();
            let hello = lines.next_line().await.unwrap().unwrap();
            heard.push(serde_json::from_str::<Versioned<ClientLine>>(&hello).unwrap().line);
            say(
                &mut wr,
                OwnerLine::Welcome {
                    session: "s1".into(),
                    incarnation: "inc1".into(),
                    renderers: Vec::new(),
                },
            )
            .await;
            let asked = lines.next_line().await.unwrap().unwrap();
            heard.push(serde_json::from_str::<Versioned<ClientLine>>(&asked).unwrap().line);
            // The worker is still running across the reload, then finishes.
            for status in ["delivered", "completed"] {
                let outcome = serde_json::from_value(serde_json::json!({
                    "id": "long",
                    "status": status,
                }))
                .unwrap();
                say(&mut wr, OwnerLine::Outcome(outcome)).await;
            }
            heard
        };
        let (exchanged, heard) = tokio::join!(exchange(transport, &sink, &mut rx, "c1"), owner);
        assert!(exchanged.is_err(), "owner hung up");
        assert_eq!(
            heard,
            vec![
                ClientLine::Hello {
                    client: "c1".into(),
                    renderers: vec![wire::JSON_RESULT.into()],
                },
                ClientLine::Status { id: "long".into() },
            ]
        );
        let m = mail.lock().unwrap();
        assert!(m.pending.is_empty());
        let outcomes: Vec<_> = m
            .queue
            .iter()
            .filter_map(|e| match e {
                Event::Outcome { request, result } => Some((request.as_str(), result.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(
            outcomes,
            vec![
                ("seen", Outcome::Completed),
                ("old", Outcome::Unknown),
                ("long", Outcome::Completed),
            ]
        );
    }

    #[test]
    fn remote_info_preserves_display_alias_while_keying_id() {
        let key = link::PeerKey(link::SecretKey::generate().public()).to_string();
        let sid = link::SessionId::new("abc123").unwrap();
        let info = remote("coder", &key, sid);
        assert_eq!(info.host, "coder");
        assert_eq!(info.id, format!("{key}/abc123"));
        assert_eq!(info.label, "abc123");
    }
}
