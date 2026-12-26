//! One task per session on the harness HTTP runtime. Dropping the session
//! cancels the connection, reader and writer together, even under backpressure.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
#[cfg(unix)]
use std::time::Duration;

#[cfg(unix)]
use crate::hold::encode_data_frame;
use async_channel::{Receiver, Sender, bounded};
use rig_harness::rig_ecs::tasks::Wake;
use tokio::sync::{Notify, watch};
#[cfg(unix)]
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::UnixStream,
    time::timeout,
};

use crate::plugin::protocol::WorkspaceTarget;
#[cfg(unix)]
use crate::plugin::protocol::{FrameDecoder, ServerFrame, encode_resize};

#[cfg(test)]
mod tests;

/// Bounded capacity for incoming server events.
pub(super) const CHANNEL_CAPACITY: usize = 256;

/// Bound input bytes across the pending buffer and any in-flight write.
pub(super) const INPUT_BYTES: usize = 8 * 1024 * 1024;

/// Maximum wait for connecting or sending a frame to the holder.
#[cfg(unix)]
const IO_TIMEOUT: Duration = Duration::from_secs(5);

/// Maximum bytes read from the socket in one `read()` call.
#[cfg(unix)]
const READ_CHUNK: usize = 8192;

/// Events delivered from a background workspace session thread to the main thread.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SessionEvent {
    /// Connected to the held terminal.
    Connected,
    /// Ordered terminal bytes. A large frame may span several events.
    Output(Vec<u8>),
    /// The held program exited cleanly with this status (`0x02` frame).
    Exited(i32),
    /// The target is invalid.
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

    #[cfg(unix)]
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
                        run_session(&rig_home, &target, initial, keys, sizes, &events).await;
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
    /// leaves the held editor's contents uncertain, so don't resume typing.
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

/// Lists locally held terminals in `$RIG_HOME/hold/term-*.sock`, sorted.
pub fn list_local_workspaces(rig_home: &Path) -> Vec<String> {
    let dir = crate::hold::HoldLayout::new(rig_home).hold_dir();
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
            crate::hold::parse_socket_name(entry.file_name().to_str()?).map(str::to_owned)
        })
        .collect();
    names.sort();
    names.dedup();
    names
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
) -> io::Result<SessionEvent> {
    let Some(path) = target.local_socket_path(home) else {
        return Ok(SessionEvent::OpenError(format!(
            "invalid terminal name `{target}`"
        )));
    };
    let mut stream = timeout(IO_TIMEOUT, UnixStream::connect(&path))
        .await?
        .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
    timeout(IO_TIMEOUT, stream.write_all(&encode_resize(cols, rows))).await??;
    events.post(SessionEvent::Connected).await?;

    let (mut reader, mut writer) = stream.split();
    let (failed, mut failure) = tokio::sync::oneshot::channel();
    let read = async {
        use futures::FutureExt as _;
        let mut decoder = FrameDecoder::new();
        let mut chunk = [0u8; READ_CHUNK];
        let mut stopped = None;
        loop {
            // Never cancel a pending event or a buffered exit. After a write
            // failure, drain only immediately available output. Bound both
            // short frames and partial reads so a busy holder cannot hide failure.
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
                return Err(io::Error::other("connection closed by holder"));
            }
            decoder.push(chunk.split_at(n).0);
            while let Some(frame) = decoder.next_server_frame().map_err(io::Error::other)? {
                if let Some((_, remaining)) = &mut stopped {
                    *remaining = remaining.saturating_sub(1);
                }
                match frame {
                    // The event count also bounds the UI queue to 2 MiB, even
                    // for frames larger than a single socket read.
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
                    timeout(IO_TIMEOUT, writer.write_all(&encode_resize(cols, rows))).await??;
                }
                _ = keys.ready.notified() => {
                    // Reuse one frame of scratch, not the largest paste so far.
                    for part in keys.take().chunks(crate::hold::MAX_FRAME_LEN) {
                        encoded.clear();
                        encoded.reserve_exact(5 + part.len());
                        encode_data_frame(part, &mut encoded);
                        timeout(IO_TIMEOUT, writer.write_all(&encoded)).await??;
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
) -> io::Result<SessionEvent> {
    Err(io::Error::other(
        "Unix domain sockets are not supported on this platform",
    ))
}
