//! One task per session on the harness HTTP runtime. Dropping the session
//! cancels the handshake, reader and writer together, even under backpressure.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use async_channel::{Receiver, Sender, bounded};
use rig_harness::rig_ecs::tasks::Wake;
use rig_hold::encode_data_frame;
use tokio::sync::{Notify, watch};
#[cfg(unix)]
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::UnixStream,
    time::timeout,
};

use crate::protocol::{
    FrameDecoder, MAX_JSON_LINE, OpenReply, PeerInfo, ServerFrame, WorkspaceTarget,
    control_socket_path, encode_open_request, encode_peers_request, encode_resize,
    encode_services_request, parse_local_socket_name, parse_open_reply, parse_peers_reply,
    parse_remote_service_name, parse_services_reply, services_dir,
};

#[cfg(test)]
mod tests;

/// Bounded capacity for incoming server events.
pub(super) const CHANNEL_CAPACITY: usize = 256;

/// Bound input bytes across the pending buffer and any in-flight write.
pub(super) const INPUT_BYTES: usize = 8 * 1024 * 1024;

/// Maximum wait for a single JSON line from `control.sock`.
const CONTROL_TIMEOUT: Duration = Duration::from_secs(5);

/// Maximum number of concurrent discovery queries and replies applied per frame.
pub(super) const DISCOVERY_WINDOW: usize = 8;

/// Timeout for listing discovery queries on `control.sock`.
const DISCOVERY_TIMEOUT: Duration = Duration::from_secs(2);

/// Maximum bytes read from the socket in one `read()` call.
const READ_CHUNK: usize = 8192;

/// Events delivered from a background workspace session thread to the main thread.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SessionEvent {
    /// Connected to the held terminal (after `control.sock` handshake for remote targets).
    Connected {
        /// `true` for local sockets and direct remote links; `false` for relayed links.
        direct: bool,
    },
    /// Ordered terminal bytes. A large frame may span several events.
    Output(Vec<u8>),
    /// The held program exited cleanly with this status (`0x02` frame).
    Exited(i32),
    /// The target is invalid or the link daemon rejected the `open` request.
    OpenError(String),
    /// The transport failed, closed unexpectedly, or sent an invalid frame.
    Disconnected(String),
}

#[derive(Default)]
struct Input {
    pending: Mutex<Pending>,
    ready: Notify,
}

#[derive(Default)]
struct Pending {
    bytes: Vec<u8>,
    in_flight: usize,
    overflow: bool,
}

impl Input {
    fn push(&self, bytes: Vec<u8>) -> bool {
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // A missing key could change the meaning of every subsequent command.
        if pending.overflow || bytes.len() > INPUT_BYTES - pending.in_flight - pending.bytes.len() {
            pending.overflow = true;
            return false;
        }
        if pending.bytes.is_empty() {
            // A caller may have truncated a very large paste to one key.
            pending.bytes = if bytes.capacity() > INPUT_BYTES {
                bytes.into_boxed_slice().into_vec()
            } else {
                bytes
            };
            self.ready.notify_one();
        } else {
            let queued = &mut pending.bytes;
            if queued.len() + bytes.len() > queued.capacity() && queued.capacity() > INPUT_BYTES / 2
            {
                queued.reserve_exact(INPUT_BYTES - queued.len());
            }
            queued.extend(bytes);
        }
        true
    }

    fn take(&self) -> Vec<u8> {
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        pending.in_flight = pending.bytes.len();
        std::mem::take(&mut pending.bytes)
    }
}

/// Handle to a live workspace connection. Dropping it cancels all socket I/O.
pub struct WorkspaceSession {
    target: WorkspaceTarget,
    input: Arc<Input>,
    size: watch::Sender<(u16, u16)>,
    in_rx: Receiver<SessionEvent>,
    task: Option<tokio::task::JoinHandle<()>>,
}

impl WorkspaceSession {
    /// Starts connecting without blocking, sending the initial resize first.
    pub fn connect(
        rig_home: PathBuf,
        target: WorkspaceTarget,
        cols: u16,
        rows: u16,
        wake: Wake,
    ) -> Self {
        Self::connect_bound(rig_home, target, cols, rows, wake, Arc::default())
    }

    pub(super) fn connect_bound(
        rig_home: PathBuf,
        target: WorkspaceTarget,
        cols: u16,
        rows: u16,
        wake: Wake,
        binding: Arc<OnceLock<String>>,
    ) -> Self {
        let input = Arc::new(Input::default());
        let keys = input.clone();
        let (in_tx, in_rx) = bounded(CHANNEL_CAPACITY);
        let initial = (cols.max(1), rows.max(1));
        let (size, sizes) = watch::channel(initial);
        let task = match rig_http::runtime::handle() {
            Ok(handle) => {
                let target = target.clone();
                Some(handle.spawn(async move {
                    let events = Events(in_tx, wake);
                    let result =
                        run_session(&rig_home, &target, initial, keys, sizes, &events, &binding)
                            .await;
                    let end = result.unwrap_or_else(|e| SessionEvent::Disconnected(e.to_string()));
                    // The socket halves have been dropped. Even the final notification
                    // waits for space: losing it would prevent automatic reconnect.
                    let _ = events.post(end).await;
                }))
            }
            Err(error) => {
                let _ = in_tx.try_send(SessionEvent::Disconnected(error.to_string()));
                wake.wake();
                None
            }
        };
        Self {
            target,
            input,
            size,
            in_rx,
            task,
        }
    }

    /// The workspace target this session connects to.
    pub fn target(&self) -> &WorkspaceTarget {
        &self.target
    }

    /// Queues a whole input event. Once an event would exceed the byte limit,
    /// input stays closed until the user opens a new session. Admitted bytes
    /// drain normally but are never replayed on reconnect.
    #[must_use]
    pub fn send_input(&self, bytes: Vec<u8>) -> bool {
        bytes.is_empty() || (!self.size.is_closed() && self.input.push(bytes))
    }

    /// After disconnect the writer is gone. Any queued or unfinished write
    /// leaves the remote editor's contents uncertain, so don't resume typing.
    pub(super) fn unfinished_input(&self) -> bool {
        let pending = self.input.pending.lock().unwrap_or_else(|e| e.into_inner());
        pending.in_flight != 0 || !pending.bytes.is_empty()
    }

    /// Publishes the latest valid size independently of the input queue.
    pub fn send_resize(&self, cols: u16, rows: u16) {
        if cols > 0 && rows > 0 {
            let _ = self.size.send((cols, rows));
        }
    }

    /// Drains currently queued events from the background task without blocking.
    pub fn drain_events(&self) -> Vec<SessionEvent> {
        // Drain one full queue even when wakes coalesce, not an unbounded refill.
        std::iter::from_fn(|| self.in_rx.try_recv().ok())
            .take(CHANNEL_CAPACITY)
            .collect()
    }
}

impl Drop for WorkspaceSession {
    fn drop(&mut self) {
        if let Some(task) = &self.task {
            task.abort();
        }
    }
}

/// Discovered terminals for one remote peer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemotePeerWorkspaces {
    /// Peer metadata returned by `{"peers":{}}`.
    pub peer: PeerInfo,
    /// Terminal workspace names (without the `term-` prefix), sorted.
    pub names: Vec<String>,
    /// Error querying `services` for this peer, if any.
    pub error: Option<String>,
}

/// Result of a background remote-discovery pass over `control.sock`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RemoteDiscovery {
    /// Peers and their `term-*` services.
    pub peers: Vec<RemotePeerWorkspaces>,
    /// Error reaching `control.sock` or decoding `peers`, if any.
    pub error: Option<String>,
}

/// Lists locally held terminals in `$RIG_HOME/link/services/term-*.sock`, sorted.
pub fn list_local_workspaces(rig_home: &Path) -> Vec<String> {
    let dir = services_dir(rig_home);
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .filter_map(Result::ok)
        .filter_map(|entry| {
            #[cfg(unix)]
            use std::os::unix::fs::FileTypeExt;
            #[cfg(unix)]
            if !entry.file_type().ok()?.is_socket() {
                return None;
            }
            #[cfg(not(unix))]
            if entry.file_type().ok()?.is_dir() {
                return None;
            }
            parse_local_socket_name(entry.file_name().to_str()?).map(str::to_owned)
        })
        .collect();
    names.sort();
    names.dedup();
    names
}

/// Starts an off-thread query of `$RIG_HOME/link/control.sock` for peers and
/// their `term-*` services, waking the app once with the sorted result.
pub fn discover_remote_async(rig_home: PathBuf, wake: Wake) -> Receiver<RemoteDiscovery> {
    let mut peers = Vec::new();
    discover(rig_home, wake, move |update| match update {
        DiscoveryUpdate::Peer(peer) => {
            peers.push(peer);
            None
        }
        DiscoveryUpdate::Done(error) => {
            peers.sort_by(|a, b| a.peer.alias.cmp(&b.peer.alias));
            Some(RemoteDiscovery {
                peers: std::mem::take(&mut peers),
                error,
            })
        }
    })
}

pub(super) enum DiscoveryUpdate {
    Peer(RemotePeerWorkspaces),
    Done(Option<String>),
}

// Pickers consume peer arrivals. The public one-shot API collects the same
// stream without allocating a second queue or waking once per peer.
pub(super) fn discover<T: Send + 'static>(
    home: PathBuf,
    wake: Wake,
    mut emit: impl FnMut(DiscoveryUpdate) -> Option<T> + Send + 'static,
) -> Receiver<T> {
    let (tx, rx) = bounded(DISCOVERY_WINDOW);
    match rig_http::runtime::handle() {
        Ok(handle) => {
            handle.spawn(async move {
                tokio::select! {
                    _ = tx.closed() => (),
                    result = discover_remote(&home, &tx, &wake, &mut emit) => {
                        if let Some(value) = emit(DiscoveryUpdate::Done(result.err())) {
                            let _ = tx.send(value).await;
                            wake.wake();
                        }
                    }
                }
            });
        }
        Err(error) => {
            if let Some(value) = emit(DiscoveryUpdate::Done(Some(error.to_string()))) {
                let _ = tx.try_send(value);
                wake.wake();
            }
        }
    }
    rx
}

struct Events(Sender<SessionEvent>, Wake);

impl Events {
    async fn post(&self, event: SessionEvent) -> io::Result<()> {
        self.0
            .send(event)
            .await
            .map_err(|_| io::ErrorKind::BrokenPipe)?;
        self.1.wake();
        Ok(())
    }
}

#[cfg(unix)]
async fn run_session(
    home: &Path,
    target: &WorkspaceTarget,
    (cols, rows): (u16, u16),
    keys: Arc<Input>,
    mut sizes: watch::Receiver<(u16, u16)>,
    events: &Events,
    binding: &OnceLock<String>,
) -> io::Result<SessionEvent> {
    if let Err(error) = target.validate() {
        return Ok(SessionEvent::OpenError(error.to_string()));
    }
    let (mut stream, direct) = match target {
        WorkspaceTarget::Local { .. } => {
            let path = target
                .local_socket_path(home)
                .ok_or(io::ErrorKind::InvalidInput)?;
            let socket = timeout(CONTROL_TIMEOUT, UnixStream::connect(&path))
                .await?
                .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
            (BufReader::new(socket), true)
        }
        WorkspaceTarget::Remote { peer, .. } => {
            let request = match binding.get() {
                Some(id) => encode_open_request(
                    serde_json::json!({"alias":peer,"id":id}),
                    &target.service_name(),
                ),
                None => encode_open_request(peer.as_str(), &target.service_name()),
            }?;
            let (line, stream) =
                control(&control_socket_path(home), &request, CONTROL_TIMEOUT).await?;
            match parse_open_reply(&line) {
                Ok(OpenReply::Ok { direct, id }) => {
                    if binding.get_or_init(|| id.clone()) != &id {
                        return Ok(SessionEvent::OpenError(
                            "peer identity changed; list workspaces again".into(),
                        ));
                    }
                    (stream, direct)
                }
                Ok(OpenReply::Error(message)) | Err(message) => {
                    return Ok(SessionEvent::OpenError(message));
                }
            }
        }
    };
    timeout(
        CONTROL_TIMEOUT,
        stream.get_mut().write_all(&encode_resize(cols, rows)),
    )
    .await??;
    events.post(SessionEvent::Connected { direct }).await?;

    // Split the buffered reader, not its inner socket: a coalesced open reply
    // can already contain the first bytes of terminal output.
    let (mut reader, mut writer) = tokio::io::split(stream);
    let (failed, mut failure) = tokio::sync::oneshot::channel();
    let read = async {
        use futures::FutureExt as _;
        let mut decoder = FrameDecoder::new();
        let mut chunk = [0u8; READ_CHUNK];
        let mut stopped = None;
        loop {
            // Never cancel a pending event or a buffered exit. After a write
            // failure, drain only immediately available output. Bound both
            // short frames and partial reads so a busy peer cannot hide failure.
            let next = reader.read(&mut chunk);
            let n = if let Some((error, remaining)) = stopped.take() {
                if remaining == 0 {
                    return error;
                }
                // Don't mistake a cooperative yield for an empty socket.
                let Some(n) = tokio::task::unconstrained(next).now_or_never() else {
                    return error;
                };
                stopped = Some((error, remaining - 1));
                n?
            } else {
                tokio::select! {
                    biased;
                    result = &mut failure => {
                        stopped = Some((result.map_err(|_| io::ErrorKind::BrokenPipe)?, CHANNEL_CAPACITY));
                        continue;
                    }
                    result = next => result?,
                }
            };
            if n == 0 {
                return Err(io::Error::other("connection closed by remote"));
            }
            decoder.push(chunk.split_at(n).0);
            while let Some(frame) = decoder.next_server_frame().map_err(io::Error::other)? {
                if let Some((_, remaining)) = &mut stopped {
                    *remaining = remaining.saturating_sub(1);
                }
                match frame {
                    // The event count also bounds the UI queue to 2 MiB, even
                    // for peers using frames larger than the holder's reads.
                    ServerFrame::Output(bytes) if bytes.len() > READ_CHUNK => {
                        for part in bytes.chunks(READ_CHUNK) {
                            events.post(SessionEvent::Output(part.to_vec())).await?;
                        }
                    }
                    ServerFrame::Output(bytes) => events.post(SessionEvent::Output(bytes)).await?,
                    ServerFrame::Exit(code) => return Ok(SessionEvent::Exited(code)),
                }
            }
        }
    };
    let write = async move {
        let mut encoded = Vec::new();
        loop {
            tokio::select! {
                result = sizes.changed() => {
                    result.map_err(|_| io::ErrorKind::BrokenPipe)?;
                    let (cols, rows) = *sizes.borrow_and_update();
                    timeout(CONTROL_TIMEOUT, writer.write_all(&encode_resize(cols, rows))).await??;
                }
                _ = keys.ready.notified() => {
                    // Reuse one frame of scratch, not the largest paste so far.
                    for part in keys.take().chunks(rig_hold::MAX_FRAME_LEN) {
                        encoded.clear();
                        encoded.reserve_exact(5 + part.len());
                        encode_data_frame(part, &mut encoded);
                        timeout(CONTROL_TIMEOUT, writer.write_all(&encoded)).await??;
                    }
                    keys.pending.lock().unwrap_or_else(|e| e.into_inner()).in_flight = 0;
                }
            }
        }
    };
    tokio::pin!(read);
    tokio::select! {
        result = &mut read => result,
        error = write => {
            let _ = failed.send(error);
            read.await
        }
    }
}

#[cfg(not(unix))]
async fn run_session(
    _: &Path,
    _: &WorkspaceTarget,
    _: (u16, u16),
    _: Arc<Input>,
    _: watch::Receiver<(u16, u16)>,
    _: &Events,
    _: &OnceLock<String>,
) -> io::Result<SessionEvent> {
    Err(io::Error::other(
        "Unix domain sockets are not supported on this platform",
    ))
}

#[cfg(unix)]
async fn control(
    path: &Path,
    request: &str,
    limit: Duration,
) -> io::Result<(String, BufReader<UnixStream>)> {
    timeout(limit, async {
        let mut socket = UnixStream::connect(path).await?;
        socket.write_all(request.as_bytes()).await?;
        let mut stream = BufReader::new(socket);
        let mut line = String::new();
        (&mut stream)
            .take(MAX_JSON_LINE as u64)
            .read_line(&mut line)
            .await?;
        if !line.ends_with('\n') {
            return Err(io::Error::other("truncated or oversized control reply"));
        }
        Ok((line, stream))
    })
    .await?
}

#[cfg(unix)]
async fn control_roundtrip(path: &Path, request: &str) -> Result<String, String> {
    control(path, request, DISCOVERY_TIMEOUT)
        .await
        .map(|(line, _)| line)
        .map_err(|e| e.to_string())
}

#[cfg(unix)]
async fn discover_remote<T>(
    rig_home: &Path,
    tx: &Sender<T>,
    wake: &Wake,
    emit: &mut impl FnMut(DiscoveryUpdate) -> Option<T>,
) -> Result<(), String> {
    let control = control_socket_path(rig_home);
    if !control.exists() {
        return Ok(());
    }
    let line = control_roundtrip(&control, encode_peers_request()).await?;
    let peers = parse_peers_reply(&line)?;
    // A slow dial must neither hide ready terminals nor block the next dial.
    use futures::{StreamExt, stream};
    let mut replies = stream::iter(peers)
        .map(|peer| discover_peer(&control, peer))
        .buffer_unordered(DISCOVERY_WINDOW);
    while let Some(peer) = replies.next().await {
        if let Some(value) = emit(DiscoveryUpdate::Peer(peer)) {
            if tx.send(value).await.is_err() {
                break;
            }
            wake.wake();
        }
    }
    Ok(())
}

#[cfg(unix)]
async fn discover_peer(control: &Path, mut peer: PeerInfo) -> RemotePeerWorkspaces {
    let services = async {
        let req = encode_services_request(serde_json::json!({"alias":peer.alias,"id":peer.id}))
            .map_err(|e| e.to_string())?;
        let line = control_roundtrip(control, &req).await?;
        parse_services_reply(&line, &mut peer)
    }
    .await;
    let mut names = Vec::new();
    if let Ok(services) = &services {
        names.extend(
            services
                .iter()
                .filter_map(|svc| parse_remote_service_name(svc).map(str::to_owned)),
        );
        names.sort();
        names.dedup();
    }
    RemotePeerWorkspaces {
        peer,
        names,
        error: services.err(),
    }
}

#[cfg(not(unix))]
async fn discover_remote<T>(
    _: &Path,
    _: &Sender<T>,
    _: &Wake,
    _: &mut impl FnMut(DiscoveryUpdate) -> Option<T>,
) -> Result<(), String> {
    Ok(())
}
