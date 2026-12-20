//! Off-thread Unix socket transport for held terminals and `control.sock`
//! discovery.
//!
//! Every blocking socket operation runs on a background thread with bounded
//! channels and short poll timeouts so the main Bevy loop never stalls and
//! dropping a session tears down promptly even if a remote peer is silent.

use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, SendTimeoutError, Sender, bounded};
use rig_harness::rig_ecs::tasks::Wake;

use crate::protocol::{
    FrameDecoder, OpenReply, PeerInfo, ServerFrame, WorkspaceTarget, control_socket_path,
    encode_input, encode_open_request, encode_peers_request, encode_resize,
    encode_services_request, parse_local_socket_name, parse_open_reply, parse_peers_reply,
    parse_remote_service_name, parse_services_reply, services_dir, take_json_line,
};

#[cfg(test)]
mod tests;

/// Bounded capacity for outgoing client frames and incoming server events.
const CHANNEL_CAPACITY: usize = 256;

/// Maximum incoming events drained in one frame so a chatty server cannot starve UI updates.
const MAX_DRAIN_PER_FRAME: usize = 256;

/// Read poll granularity so background threads observe cancellation promptly.
const IO_POLL: Duration = Duration::from_millis(50);

/// Maximum wait for a single JSON line from `control.sock`.
const CONTROL_TIMEOUT: Duration = Duration::from_secs(5);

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
    /// Raw terminal output bytes decoded from a `0x00` frame.
    Output(Vec<u8>),
    /// The held program exited cleanly with this status (`0x02` frame).
    Exited(i32),
    /// The link daemon rejected the `open` request with `{"error": ...}`.
    OpenError(String),
    /// The transport failed, closed unexpectedly, or sent an invalid frame.
    Disconnected(String),
}

enum Outgoing {
    Input(Vec<u8>),
    Resize { cols: u16, rows: u16 },
    Close,
}

/// Handle to one live background workspace connection.
///
/// Dropping this handle signals the background threads to shut down without
/// blocking the caller.
pub struct WorkspaceSession {
    target: WorkspaceTarget,
    out_tx: Sender<Outgoing>,
    in_rx: Receiver<SessionEvent>,
    stop: Arc<AtomicBool>,
}

impl WorkspaceSession {
    /// Starts connecting to `target` on a background thread, sending an initial
    /// resize frame `(cols, rows)` as the first frame once open.
    pub fn connect(
        rig_home: PathBuf,
        target: WorkspaceTarget,
        cols: u16,
        rows: u16,
        wake: Wake,
    ) -> Self {
        let (out_tx, out_rx) = bounded(CHANNEL_CAPACITY);
        let (in_tx, in_rx) = bounded(CHANNEL_CAPACITY);
        let stop = Arc::new(AtomicBool::new(false));
        let thread_stop = Arc::clone(&stop);
        let thread_target = target.clone();
        let thread_tx = in_tx.clone();
        let spawn = std::thread::Builder::new()
            .name(format!("rig-ws-{target}"))
            .spawn(move || {
                run_session(
                    rig_home,
                    thread_target,
                    cols.max(1),
                    rows.max(1),
                    out_rx,
                    thread_tx,
                    wake,
                    thread_stop,
                );
            });
        if let Err(err) = spawn {
            let _ = in_tx.try_send(SessionEvent::Disconnected(format!(
                "failed to spawn workspace thread: {err}"
            )));
        }
        Self {
            target,
            out_tx,
            in_rx,
            stop,
        }
    }

    /// The workspace target this session connects to.
    pub fn target(&self) -> &WorkspaceTarget {
        &self.target
    }

    /// Queues raw input bytes to send as a `0x00` frame without blocking.
    pub fn send_input(&self, bytes: Vec<u8>) {
        if !bytes.is_empty() {
            let _ = self.out_tx.try_send(Outgoing::Input(bytes));
        }
    }

    /// Queues a `0x01` resize frame without blocking.
    pub fn send_resize(&self, cols: u16, rows: u16) {
        if cols > 0 && rows > 0 {
            let _ = self.out_tx.try_send(Outgoing::Resize { cols, rows });
        }
    }

    /// Drains currently queued events from the background thread without blocking.
    pub fn drain_events(&self) -> Vec<SessionEvent> {
        let mut events = Vec::new();
        for _ in 0..MAX_DRAIN_PER_FRAME {
            match self.in_rx.try_recv() {
                Ok(event) => events.push(event),
                Err(_) => break,
            }
        }
        events
    }
}

impl Drop for WorkspaceSession {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let _ = self.out_tx.try_send(Outgoing::Close);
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
            let file_type = entry.file_type().ok()?;
            if file_type.is_dir() {
                return None;
            }
            let file_name = entry.file_name();
            let file_name = file_name.to_str()?;
            parse_local_socket_name(file_name).map(str::to_owned)
        })
        .collect();
    names.sort();
    names.dedup();
    names
}

/// Starts an off-thread query of `$RIG_HOME/link/control.sock` for peers and
/// their `term-*` services, waking the app when finished.
pub fn discover_remote_async(rig_home: PathBuf, wake: Wake) -> Receiver<RemoteDiscovery> {
    let (tx, rx) = bounded(1);
    let thread_tx = tx.clone();
    let spawn = std::thread::Builder::new()
        .name("rig-ws-discover".to_owned())
        .spawn(move || {
            let result = discover_remote_blocking(&rig_home);
            let _ = thread_tx.try_send(result);
            wake.wake();
        });
    if let Err(err) = spawn {
        let _ = tx.try_send(RemoteDiscovery {
            peers: Vec::new(),
            error: Some(format!("failed to start discovery thread: {err}")),
        });
    }
    rx
}

fn send_event(
    tx: &Sender<SessionEvent>,
    wake: &Wake,
    stop: &AtomicBool,
    event: SessionEvent,
) -> bool {
    let mut pending = event;
    loop {
        if stop.load(Ordering::Acquire) {
            return false;
        }
        match tx.send_timeout(pending, IO_POLL) {
            Ok(()) => {
                wake.wake();
                return true;
            }
            Err(SendTimeoutError::Timeout(returned)) => {
                pending = returned;
            }
            Err(SendTimeoutError::Disconnected(_)) => return false,
        }
    }
}

#[cfg(unix)]
fn run_session(
    rig_home: PathBuf,
    target: WorkspaceTarget,
    cols: u16,
    rows: u16,
    out_rx: Receiver<Outgoing>,
    in_tx: Sender<SessionEvent>,
    wake: Wake,
    stop: Arc<AtomicBool>,
) {
    use std::net::Shutdown;
    use std::os::unix::net::UnixStream;

    let (mut stream, direct, leftover) = match &target {
        WorkspaceTarget::Local { .. } => {
            let Some(path) = target.local_socket_path(&rig_home) else {
                return;
            };
            match UnixStream::connect(&path) {
                Ok(stream) => (stream, true, Vec::new()),
                Err(err) => {
                    let _ = send_event(
                        &in_tx,
                        &wake,
                        &stop,
                        SessionEvent::Disconnected(format!("{}: {err}", path.display())),
                    );
                    return;
                }
            }
        }
        WorkspaceTarget::Remote { peer, .. } => {
            let control = control_socket_path(&rig_home);
            let mut stream = match UnixStream::connect(&control) {
                Ok(stream) => stream,
                Err(err) => {
                    let _ = send_event(
                        &in_tx,
                        &wake,
                        &stop,
                        SessionEvent::Disconnected(format!("{}: {err}", control.display())),
                    );
                    return;
                }
            };
            let _ = stream.set_read_timeout(Some(IO_POLL));
            let _ = stream.set_write_timeout(Some(CONTROL_TIMEOUT));
            let request = match encode_open_request(peer, &target.service_name()) {
                Ok(req) => req,
                Err(err) => {
                    let _ = send_event(
                        &in_tx,
                        &wake,
                        &stop,
                        SessionEvent::Disconnected(format!("failed to encode open: {err}")),
                    );
                    return;
                }
            };
            if let Err(err) = stream
                .write_all(request.as_bytes())
                .and_then(|()| stream.flush())
            {
                let _ = send_event(
                    &in_tx,
                    &wake,
                    &stop,
                    SessionEvent::Disconnected(format!("failed to write open request: {err}")),
                );
                return;
            }
            let mut buf = Vec::new();
            let line = match read_json_line(&mut stream, &mut buf, CONTROL_TIMEOUT, &stop) {
                Ok(Some(line)) => line,
                Ok(None) => return,
                Err(err) => {
                    let _ = send_event(&in_tx, &wake, &stop, SessionEvent::Disconnected(err));
                    return;
                }
            };
            match parse_open_reply(&line) {
                Ok(OpenReply::Ok { direct }) => (stream, direct, buf),
                Ok(OpenReply::Error(message)) => {
                    let _ = send_event(&in_tx, &wake, &stop, SessionEvent::OpenError(message));
                    return;
                }
                Err(err) => {
                    let _ = send_event(&in_tx, &wake, &stop, SessionEvent::Disconnected(err));
                    return;
                }
            }
        }
    };

    if stop.load(Ordering::Acquire) {
        return;
    }

    // Protocol contract: the first frame sent to the holder must be a resize.
    let _ = stream.set_write_timeout(Some(CONTROL_TIMEOUT));
    let initial_resize = encode_resize(cols, rows);
    if let Err(err) = stream
        .write_all(&initial_resize)
        .and_then(|()| stream.flush())
    {
        let _ = send_event(
            &in_tx,
            &wake,
            &stop,
            SessionEvent::Disconnected(format!("failed to send initial resize: {err}")),
        );
        return;
    }

    if !send_event(&in_tx, &wake, &stop, SessionEvent::Connected { direct }) {
        return;
    }

    let mut writer_stream = match stream.try_clone() {
        Ok(clone) => clone,
        Err(err) => {
            let _ = send_event(
                &in_tx,
                &wake,
                &stop,
                SessionEvent::Disconnected(format!("failed to clone socket: {err}")),
            );
            return;
        }
    };
    let writer_stop = Arc::clone(&stop);
    let writer = std::thread::Builder::new()
        .name(format!("rig-ws-tx-{target}"))
        .spawn(move || {
            while !writer_stop.load(Ordering::Acquire) {
                match out_rx.recv_timeout(IO_POLL) {
                    Ok(Outgoing::Input(bytes)) => {
                        let frame = encode_input(&bytes);
                        if writer_stream.write_all(&frame).is_err()
                            || writer_stream.flush().is_err()
                        {
                            break;
                        }
                    }
                    Ok(Outgoing::Resize { cols, rows }) => {
                        let frame = encode_resize(cols, rows);
                        if writer_stream.write_all(&frame).is_err()
                            || writer_stream.flush().is_err()
                        {
                            break;
                        }
                    }
                    Ok(Outgoing::Close)
                    | Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                        break;
                    }
                    Err(crossbeam_channel::RecvTimeoutError::Timeout) => {}
                }
            }
            let _ = writer_stream.shutdown(Shutdown::Both);
        });

    let _ = stream.set_read_timeout(Some(IO_POLL));
    let mut decoder = FrameDecoder::with_initial(leftover);
    let mut chunk = [0u8; READ_CHUNK];
    let mut exited = false;
    let mut disconnect_reason: Option<String> = None;

    'read: loop {
        loop {
            match decoder.next_frame() {
                Ok(Some(ServerFrame::Output(bytes))) => {
                    if !send_event(&in_tx, &wake, &stop, SessionEvent::Output(bytes)) {
                        break 'read;
                    }
                }
                Ok(Some(ServerFrame::Exit(code))) => {
                    let _ = send_event(&in_tx, &wake, &stop, SessionEvent::Exited(code));
                    exited = true;
                    break 'read;
                }
                Ok(None) => break,
                Err(err) => {
                    disconnect_reason = Some(format!("protocol error: {err}"));
                    break 'read;
                }
            }
        }
        if stop.load(Ordering::Acquire) {
            break;
        }
        match stream.read(&mut chunk) {
            Ok(0) => {
                disconnect_reason = Some("connection closed by remote".to_owned());
                break;
            }
            Ok(n) => {
                if let Some(slice) = chunk.get(..n) {
                    decoder.push(slice);
                }
            }
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::WouldBlock
                        | io::ErrorKind::TimedOut
                        | io::ErrorKind::Interrupted
                ) => {}
            Err(err) => {
                disconnect_reason = Some(err.to_string());
                break;
            }
        }
    }

    stop.store(true, Ordering::Release);
    let _ = stream.shutdown(Shutdown::Both);
    if let Ok(handle) = writer {
        let _ = handle.join();
    }
    if !exited && let Some(reason) = disconnect_reason {
        // Only notify disconnection if the main thread did not drop the receiver.
        let _ = in_tx.try_send(SessionEvent::Disconnected(reason));
        wake.wake();
    }
}

#[cfg(not(unix))]
fn run_session(
    _rig_home: PathBuf,
    _target: WorkspaceTarget,
    _cols: u16,
    _rows: u16,
    _out_rx: Receiver<Outgoing>,
    in_tx: Sender<SessionEvent>,
    wake: Wake,
    stop: Arc<AtomicBool>,
) {
    let _ = send_event(
        &in_tx,
        &wake,
        &stop,
        SessionEvent::Disconnected(
            "Unix domain sockets are not supported on this platform".to_owned(),
        ),
    );
}

#[cfg(unix)]
fn read_json_line(
    stream: &mut std::os::unix::net::UnixStream,
    buf: &mut Vec<u8>,
    timeout: Duration,
    stop: &AtomicBool,
) -> Result<Option<String>, String> {
    let deadline = Instant::now() + timeout;
    let mut chunk = [0u8; 1024];
    loop {
        if let Some(line) = take_json_line(buf)? {
            return Ok(Some(line));
        }
        if stop.load(Ordering::Acquire) {
            return Ok(None);
        }
        if Instant::now() >= deadline {
            return Err("timed out waiting for control socket reply".to_owned());
        }
        match stream.read(&mut chunk) {
            Ok(0) => return Err("control socket closed before replying".to_owned()),
            Ok(n) => {
                if let Some(slice) = chunk.get(..n) {
                    buf.extend_from_slice(slice);
                }
            }
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::WouldBlock
                        | io::ErrorKind::TimedOut
                        | io::ErrorKind::Interrupted
                ) => {}
            Err(err) => return Err(format!("control socket read failed: {err}")),
        }
    }
}

#[cfg(unix)]
fn control_roundtrip(control_path: &Path, request: &str) -> Result<String, String> {
    use std::os::unix::net::UnixStream;

    let mut stream = UnixStream::connect(control_path)
        .map_err(|err| format!("{}: {err}", control_path.display()))?;
    let _ = stream.set_read_timeout(Some(IO_POLL));
    let _ = stream.set_write_timeout(Some(DISCOVERY_TIMEOUT));
    stream
        .write_all(request.as_bytes())
        .and_then(|()| stream.flush())
        .map_err(|err| format!("failed to write control request: {err}"))?;
    let mut buf = Vec::new();
    let never_stop = AtomicBool::new(false);
    match read_json_line(&mut stream, &mut buf, DISCOVERY_TIMEOUT, &never_stop)? {
        Some(line) => Ok(line),
        None => Err("control socket request cancelled".to_owned()),
    }
}

#[cfg(unix)]
fn discover_remote_blocking(rig_home: &Path) -> RemoteDiscovery {
    let control = control_socket_path(rig_home);
    if !control.exists() {
        return RemoteDiscovery::default();
    }
    let peers_line = match control_roundtrip(&control, encode_peers_request()) {
        Ok(line) => line,
        Err(err) => {
            return RemoteDiscovery {
                peers: Vec::new(),
                error: Some(err),
            };
        }
    };
    let mut peers = match parse_peers_reply(&peers_line) {
        Ok(peers) => peers,
        Err(err) => {
            return RemoteDiscovery {
                peers: Vec::new(),
                error: Some(err),
            };
        }
    };
    peers.sort_by(|a, b| a.alias.cmp(&b.alias));

    let mut out = Vec::with_capacity(peers.len());
    for peer in peers {
        if !peer.connected {
            out.push(RemotePeerWorkspaces {
                peer,
                names: Vec::new(),
                error: None,
            });
            continue;
        }
        let req = match encode_services_request(&peer.alias) {
            Ok(req) => req,
            Err(err) => {
                out.push(RemotePeerWorkspaces {
                    peer,
                    names: Vec::new(),
                    error: Some(err.to_string()),
                });
                continue;
            }
        };
        match control_roundtrip(&control, &req).and_then(|line| parse_services_reply(&line)) {
            Ok(services) => {
                let mut names: Vec<String> = services
                    .iter()
                    .filter_map(|svc| parse_remote_service_name(svc).map(str::to_owned))
                    .collect();
                names.sort();
                names.dedup();
                out.push(RemotePeerWorkspaces {
                    peer,
                    names,
                    error: None,
                });
            }
            Err(err) => {
                out.push(RemotePeerWorkspaces {
                    peer,
                    names: Vec::new(),
                    error: Some(err),
                });
            }
        }
    }
    RemoteDiscovery {
        peers: out,
        error: None,
    }
}

#[cfg(not(unix))]
fn discover_remote_blocking(_rig_home: &Path) -> RemoteDiscovery {
    RemoteDiscovery::default()
}
