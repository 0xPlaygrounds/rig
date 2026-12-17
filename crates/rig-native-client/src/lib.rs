//! Presentation-side session handles. No session store or prompt history.
pub mod preview;
use rig_native_link as link;
use rig_session_protocol::{self as wire, ClientLine, Op, OwnerLine, Status, Versioned};
use std::{
    collections::{HashSet, VecDeque},
    fs, io,
    os::unix::fs::{DirBuilderExt, FileTypeExt, PermissionsExt},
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
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionInfo {
    pub id: SessionId,
    pub label: String,
    pub project: PathBuf,
    pub host: HostId,
    pub attachable: bool,
}
#[derive(Debug, Clone, PartialEq, Eq)]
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
    let id = Uuid::new_v4().simple().to_string();
    let path = socket(&id)?;
    if path.as_os_str().len() + 8 > 107 {
        return Err(io::Error::other(
            "RIG_HOME too long for private Unix sockets",
        ));
    }
    let mut command = Command::new("setsid");
    command
        .arg(launcher)
        .arg("--native-owner")
        .current_dir(&project)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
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
    let start = Instant::now();
    while !path
        .symlink_metadata()
        .is_ok_and(|m| m.file_type().is_socket())
    {
        if let Some(status) = child.try_wait()? {
            return Err(io::Error::other(format!(
                "Owner launcher exited ({status}); check that rig-owner is enabled"
            )));
        }
        if start.elapsed() > Duration::from_secs(90) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "Owner did not bind socket",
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
fn resolve(address: &str) -> io::Result<String> {
    if address
        .split('@')
        .next()
        .and_then(|k| k.parse::<link::PeerKey>().ok())
        .is_some()
    {
        return Ok(address.to_owned());
    }
    let id = link::SessionId::new(address).map_err(io::Error::other)?;
    let key = fs::read_to_string(root()?.join("peers").join(id.as_str()))?;
    Ok(key.trim().to_owned())
}
pub fn remember_peer(alias: &str, key: &str) -> io::Result<()> {
    let id = link::SessionId::new(alias).map_err(io::Error::other)?;
    let key = key.parse::<link::PeerKey>().map_err(io::Error::other)?;
    fs::write(
        private_dir(root()?.join("peers"))?.join(id.as_str()),
        key.to_string(),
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
    link::LinkClient::new(secret, addr, ip.is_none())
        .await
        .map_err(io::Error::other)
}
fn remote(addr: &str, id: link::SessionId) -> SessionInfo {
    SessionInfo {
        id: format!("{addr}/{id}"),
        label: id.to_string(),
        project: PathBuf::new(),
        host: addr.into(),
        attachable: true,
    }
}
pub fn remote_sessions(address: &str) -> io::Result<Vec<SessionInfo>> {
    let address = resolve(address)?;
    runtime()?.block_on(async {
        let client = dial(&address).await?;
        let ids = timeout(WAIT, client.list())
            .await?
            .map_err(io::Error::other)?;
        client.close().await;
        Ok(ids.into_iter().map(|s| remote(&address, s.id)).collect())
    })
}
pub fn remote_spawn(address: &str, project: &Path) -> io::Result<SessionInfo> {
    let address = resolve(address)?;
    runtime()?.block_on(async {
        let client = dial(&address).await?;
        let s = timeout(Duration::from_secs(100), client.launch(project))
            .await?
            .map_err(io::Error::other)?;
        client.close().await;
        Ok(remote(&address, s.id))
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
        let session = link::SessionId::new(name).map_err(io::Error::other)?;
        let client = dial(addr).await?;
        let stream = if media {
            client.desktop(&session).await
        } else {
            client.attach(&session).await
        }
        .map_err(io::Error::other)?;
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
#[derive(Default)]
struct Mailbox {
    queue: VecDeque<Event>,
    live: Option<String>,
}
type Wake = Arc<dyn Fn() + Send + Sync>;
struct Receiver {
    mail: Arc<Mutex<Mailbox>>,
    wake: Wake,
}
impl Receiver {
    fn emit(&self, event: Event) {
        if let Ok(mut m) = self.mail.lock() {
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
}
pub struct Connection {
    id: String,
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
        let sent = m.live.as_ref().is_some_and(|incarnation| {
            self.tx
                .try_send(ClientLine::Request {
                    id: id.clone(),
                    incarnation: incarnation.clone(),
                    op,
                })
                .is_ok()
        });
        if !sent {
            m.queue.push_back(Event::Outcome {
                request: id.clone(),
                result: Outcome::Refused("Not connected or busy; not sent".into()),
            });
            drop(m);
            (self.wake)();
        }
        id
    }
    pub fn connect(session: &SessionId, waker: Wake) -> io::Result<Self> {
        let id = session.clone();
        let mail = Arc::new(Mutex::new(Mailbox::default()));
        let (tx, mut rx) = mpsc::channel(32);
        let (stop, quit) = tokio::sync::oneshot::channel();
        let sink = Receiver {
            mail: mail.clone(),
            wake: waker.clone(),
        };
        let address = id.clone();
        let rt = runtime()?;
        std::thread::Builder::new()
            .name("native-session".into())
            .spawn(move || {
                rt.block_on(async {
                    tokio::select! {_=quit=>{},_=supervise(&address,&sink,&mut rx)=>{}}
                });
            })?;
        Ok(Self {
            id,
            mail,
            tx,
            _stop: stop,
            wake: waker,
        })
    }
}
async fn supervise(id: &str, sink: &Receiver, rx: &mut mpsc::Receiver<ClientLine>) {
    let client = Uuid::new_v4().to_string();
    let mut pending = HashSet::new();
    let mut delay = 1;
    loop {
        let why = match timeout(WAIT, attach(id, false)).await {
            Ok(Ok(transport)) => {
                delay = 1;
                exchange(transport, sink, rx, &client, &mut pending)
                    .await
                    .err()
                    .map_or_else(|| "disconnected".into(), |e| e.to_string())
            }
            Ok(Err(e)) => e.to_string(),
            Err(_) => "dial timed out".into(),
        };
        sink.emit(Event::Stale { reason: why });
        while let Ok(line) = rx.try_recv() {
            if let ClientLine::Request { id, .. } = line {
                sink.result(id, Outcome::Refused("disconnected before send".into()));
            }
        }
        for req in &pending {
            sink.result(req.clone(), Outcome::Unknown);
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
    pending: &mut HashSet<String>,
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
        if let ClientLine::Request{id,..}=&line{pending.insert(id.clone());}
        send_line(&mut wr,line).await?;
        },
        read=rd.read_until(b'\n',&mut bytes)=>{
        if read?==0||bytes.last()!=Some(&b'\n'){return Err(io::Error::other("session closed or oversized response"));}
        let msg:Versioned<OwnerLine>=serde_json::from_slice(&bytes)?;bytes.clear();rd.set_limit((wire::OWNER_LINE_LIMIT+1) as u64);
        if msg.v!=wire::VERSION{return Err(io::Error::other("incompatible owner"));}
        match msg.line {
        OwnerLine::Welcome{session,incarnation,renderers}=>{
        if generation.is_some() || renderers.iter().any(|r| r != wire::JSON_RESULT) {
            return Err(io::Error::other("unexpected owner handshake"));
        }
        generation=Some(incarnation.clone());sink.emit(Event::Welcome{session,incarnation});
        for id in pending.iter(){send_line(&mut wr,ClientLine::Status{id:id.clone()}).await?;}
        },
        OwnerLine::State{incarnation,seq,state}=>{
        if generation.as_ref()!=Some(&incarnation)||seq_seen.is_some_and(|old|seq<=old){return Err(io::Error::other("out of order owner state"));}
        if seq_seen.is_none(){if let Ok(mut m)=sink.mail.lock(){m.live=Some(incarnation.clone());}sink.emit(Event::Resynced);}
        seq_seen=Some(seq);sink.emit(Event::State{incarnation,seq,state});
        },
        OwnerLine::Outcome(o)=>{
        if o.status.is_final(){pending.remove(&o.id);}
        let detail=o.detail.unwrap_or_default();let result=match o.status{Status::Accepted=>Outcome::Accepted,Status::Delivered=>Outcome::Delivered,Status::Completed=>o.result.map_or(Outcome::Completed,Outcome::Returned),Status::Failed=>Outcome::Failed(detail),Status::Refused=>Outcome::Refused(detail),Status::Stopped=>Outcome::Stopped,Status::Unknown=>Outcome::Unknown};sink.result(o.id,result);
        },
        OwnerLine::Error{id:Some(id),message,..}=>{pending.remove(&id);sink.result(id,Outcome::Refused(message));},
        OwnerLine::Error{id:None,message,..}=>return Err(io::Error::other(message)),
        }
        }
        }
    }
}
