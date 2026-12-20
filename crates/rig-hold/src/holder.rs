//! PTY holder event loop and detached launcher.
//!
//! Runs a child program inside a PTY, accepts multiple clients over a Unix
//! socket, fans out output with per-client bounded queues, forces a full
//! screen repaint on every newly attached client's first resize, discards
//! output while detached, survives `SIGHUP`, and delivers the child's exit
//! code before removing the socket.

use std::ffi::OsString;
use std::path::PathBuf;
use std::time::Duration;

pub(crate) const READY_FLAG: &str = "--notify-ready";

/// Default maximum queued outbound bytes per client before eviction (256 KiB).
pub const DEFAULT_CLIENT_QUEUE_LIMIT: usize = 256 * 1024;

/// Default grace period between `SIGHUP` and `SIGKILL` during `stop`.
pub const DEFAULT_STOP_GRACE: Duration = Duration::from_secs(2);

/// Default interval between the temporary and target `TIOCSWINSZ` during a
/// same-size repaint bounce so full-screen programs (including ratatui/crossterm)
/// observe the intermediate size and redraw completely.
pub const DEFAULT_BOUNCE_DELAY: Duration = Duration::from_millis(50);

/// Configuration for running or starting a held terminal.
#[derive(Clone, Debug)]
pub struct HolderConfig {
    /// Session name (`[a-z0-9-]{1,59}`).
    pub name: String,
    /// Program to execute in the PTY.
    pub program: OsString,
    /// Arguments passed to `program`.
    pub args: Vec<OsString>,
    /// Optional working directory for `program`.
    pub cwd: Option<PathBuf>,
    /// Maximum outbound bytes queued per client before dropping that client.
    pub client_queue_limit: usize,
    /// Grace period between `SIGHUP` and `SIGKILL` on stop.
    pub stop_grace: Duration,
    /// Delay between intermediate and final `TIOCSWINSZ` on same-size repaint bounce.
    pub bounce_delay: Duration,
}

impl HolderConfig {
    /// Construct a configuration with default queue, grace, and bounce settings.
    pub fn new(name: impl Into<String>, program: impl Into<OsString>, args: Vec<OsString>) -> Self {
        Self {
            name: name.into(),
            program: program.into(),
            args,
            cwd: None,
            client_queue_limit: DEFAULT_CLIENT_QUEUE_LIMIT,
            stop_grace: DEFAULT_STOP_GRACE,
            bounce_delay: DEFAULT_BOUNCE_DELAY,
        }
    }

    /// Set the working directory for the held program.
    pub fn with_cwd(mut self, cwd: impl Into<PathBuf>) -> Self {
        self.cwd = Some(cwd.into());
        self
    }
}

#[cfg(unix)]
mod unix {
    use std::collections::VecDeque;
    use std::io::{self, BufRead as _, BufReader, Read as _, Write as _};
    use std::os::fd::{AsRawFd as _, RawFd};
    use std::os::unix::net::UnixStream;
    use std::os::unix::process::CommandExt as _;
    use std::path::Path;
    use std::process::{Child, Command, Stdio};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    use signal_hook::SigId;
    use signal_hook::consts::{SIGCHLD, SIGHUP, SIGINT, SIGTERM};

    use crate::HoldError;
    use crate::paths::{HoldLayout, validate_name};
    use crate::poll::{slot, wait};
    use crate::protocol::{
        ClientFrame, FrameDecoder, ServerFrame, encode_data_frame, encode_server_frame,
    };
    use crate::pty::PtyChild;
    use crate::state::{Binding, Control};

    use super::HolderConfig;

    /// Maximum bytes read from the PTY per poll turn so busy output never
    /// starves client input, accepts, or shutdown signals.
    const PTY_READ_BUDGET: usize = 64 * 1024;

    /// Pause reads at this threshold. One read can complete at most one buffered
    /// frame plus the new bytes, so the queue stays below threshold + 1 MiB + 8 KiB.
    const PTY_INPUT_HIGH_WATER: usize = 256 * 1024;

    /// Maximum time to drain lingering PTY output after child exit if a
    /// background grandchild kept the slave descriptor open.
    const EXIT_DRAIN_TIMEOUT: Duration = Duration::from_millis(100);

    /// Maximum time to flush queued exit frames to clients before closing.
    const EXIT_FLUSH_TIMEOUT: Duration = Duration::from_millis(500);

    /// RAII guard that unregisters all `signal-hook` handlers on drop.
    struct SignalGuard {
        ids: Vec<SigId>,
        read_end: UnixStream,
        stop_requested: Arc<AtomicBool>,
    }

    impl SignalGuard {
        fn install() -> io::Result<Self> {
            let (read_end, write_end) = UnixStream::pair()?;
            read_end.set_nonblocking(true)?;
            write_end.set_nonblocking(true)?;

            let stop_requested = Arc::new(AtomicBool::new(false));
            let mut ids = Vec::with_capacity(6);

            ids.push(signal_hook::flag::register(
                SIGTERM,
                Arc::clone(&stop_requested),
            )?);
            ids.push(signal_hook::flag::register(
                SIGINT,
                Arc::clone(&stop_requested),
            )?);

            for sig in [SIGCHLD, SIGTERM, SIGINT, SIGHUP] {
                let writer = write_end.try_clone()?;
                ids.push(signal_hook::low_level::pipe::register(sig, writer)?);
            }

            Ok(Self {
                ids,
                read_end,
                stop_requested,
            })
        }

        fn fd(&self) -> RawFd {
            self.read_end.as_raw_fd()
        }

        fn drain_pipe(&mut self) {
            let mut buf = [0u8; 64];
            loop {
                match self.read_end.read(&mut buf) {
                    Ok(0) => break,
                    Ok(_) => continue,
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
        }
    }

    impl Drop for SignalGuard {
        fn drop(&mut self) {
            for id in self.ids.drain(..) {
                signal_hook::low_level::unregister(id);
            }
        }
    }

    #[derive(PartialEq, Eq)]
    enum ClientState {
        Handshake,
        Attached,
        Draining,
        Closed,
    }

    struct Client {
        stream: UnixStream,
        state: ClientState,
        decoder: FrameDecoder,
        out_queue: VecDeque<u8>,
    }

    impl Client {
        fn new(stream: UnixStream) -> Self {
            Self {
                stream,
                state: ClientState::Handshake,
                decoder: FrameDecoder::new(),
                out_queue: VecDeque::new(),
            }
        }

        fn can_read(&self, queued: usize) -> bool {
            self.state == ClientState::Handshake || queued < PTY_INPUT_HIGH_WATER
        }

        /// A client can disconnect with input still in its kernel send buffer.
        fn hang_up(&mut self) {
            self.out_queue.clear();
            let mut probe = [std::mem::MaybeUninit::uninit()];
            self.state = match socket2::SockRef::from(&self.stream).peek(&mut probe) {
                Ok(1) => ClientState::Draining,
                _ => ClientState::Closed,
            };
        }

        /// Attempt to write buffered outbound bytes without blocking.
        fn flush_nonblocking(&mut self) {
            if flush(&mut self.out_queue, |bytes| self.stream.write(bytes)).is_err() {
                self.hang_up();
            }
        }

        /// Enqueue an already-encoded wire frame, dropping this client if its
        /// queue would overflow `limit`.
        fn enqueue_encoded(&mut self, frame: &[u8], limit: usize) {
            if self.out_queue.len().saturating_add(frame.len()) > limit {
                self.flush_nonblocking();
            }
            if self.state != ClientState::Attached {
                return;
            }
            if self.out_queue.len().saturating_add(frame.len()) > limit {
                self.state = ClientState::Closed;
                return;
            }
            self.out_queue.extend(frame);
            self.flush_nonblocking();
        }
    }

    // Store entry times, not absolute deadlines. Even Duration::MAX can
    // be compared against elapsed time without overflowing Instant.
    #[derive(Clone, Copy)]
    enum Phase {
        Running,
        Grace(Instant),
        Killed,
        Draining(i32, Instant),
        Flushing(i32, Instant),
    }

    /// Pending same-size repaint bounce target.
    struct PendingBounce {
        started: Instant,
        cols: u16,
        rows: u16,
    }

    /// Launch `executable` (a trusted `rig-hold` binary) in its own session and
    /// wait until the holder is ready. The caller owns reaping the returned child.
    ///
    /// # Errors
    ///
    /// Returns an error if `name` is invalid, another live holder already owns
    /// `name`, the working directory or program is invalid, a delay exceeds
    /// `u64::MAX` nanoseconds, or the holder exits before reporting readiness.
    pub fn start_detached(
        layout: &HoldLayout,
        config: &HolderConfig,
        executable: &Path,
    ) -> Result<Child, HoldError> {
        validate_name(&config.name)?;
        let nanos = |delay: Duration| {
            u64::try_from(delay.as_nanos()).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("holder delay {delay:?} exceeds u64 nanoseconds"),
                )
            })
        };
        let mut cmd = Command::new(executable);
        cmd.arg(super::READY_FLAG)
            .arg(config.client_queue_limit.to_string())
            .arg(nanos(config.stop_grace)?.to_string())
            .arg(nanos(config.bounce_delay)?.to_string())
            .arg("run")
            .arg(&config.name);
        if let Some(dir) = &config.cwd {
            cmd.arg("--cwd").arg(dir);
        }
        cmd.arg("--").arg(&config.program).args(&config.args);
        cmd.env(crate::paths::RIG_HOME_ENV, layout.rig_home());
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());

        // SAFETY: runs in the forked child before `exec` and only calls
        // async-signal-safe `setsid` so the holder detaches from the calling
        // terminal and session.
        unsafe {
            cmd.pre_exec(|| {
                if libc::setsid() == -1 {
                    return Err(io::Error::last_os_error());
                }
                Ok(())
            });
        }

        let mut child = cmd.spawn()?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| io::Error::other("missing readiness pipe"))?;
        let mut msg = String::new();
        BufReader::new(stdout).read_line(&mut msg)?;
        let trimmed = msg.trim();
        if trimmed == "OK" {
            return Ok(child);
        }
        let _ = child.wait();
        if let Some(detail) = trimmed.strip_prefix("ERR:") {
            if detail == "ALREADY_HELD" {
                return Err(HoldError::AlreadyHeld(config.name.clone()));
            }
            return Err(HoldError::StartupFailed(detail.to_owned()));
        }
        Err(HoldError::StartupFailed(
            "holder exited before socket became ready".to_owned(),
        ))
    }

    /// Run a holder in the foreground (`rig-hold run`), returning the held
    /// program's exit code.
    ///
    /// If `on_ready` is provided, it is invoked once the socket is bound,
    /// permissions are set, and the child process is spawned. The caller must
    /// not automatically reap children or wait on this holder's PTY child.
    ///
    /// # Errors
    ///
    /// Returns [`HoldError::InvalidName`], [`HoldError::AlreadyHeld`], or
    /// [`HoldError::Io`] on setup failure.
    pub fn run_holder(
        layout: &HoldLayout,
        config: &HolderConfig,
        on_ready: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<i32, HoldError> {
        validate_name(&config.name)?;
        let mut control = Control::default();
        let code = run_holder_inner(layout, config, &mut control, on_ready)?;
        // Acknowledgement is a barrier: both listeners and the name lock have dropped.
        control.finish();
        Ok(code)
    }

    fn run_holder_inner(
        layout: &HoldLayout,
        config: &HolderConfig,
        control: &mut Control,
        on_ready: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<i32, HoldError> {
        layout.ensure_dirs()?;
        let lock = Binding::acquire(layout, &config.name)?;
        let admin = lock.bind(layout.control_path(&config.name)?, &config.name)?;
        let listener = lock.bind(layout.socket_path(&config.name)?, &config.name)?;
        let mut signals = SignalGuard::install()?;
        let mut pty = PtyChild::spawn(&config.program, &config.args, config.cwd.as_deref())?;

        if let Some(cb) = on_ready {
            cb();
        }

        let mut clients: Vec<Client> = Vec::new();
        let mut pty_in_buf: VecDeque<u8> = VecDeque::new();
        let mut pending_bounce: Option<PendingBounce> = None;
        use Phase::{Draining, Flushing, Grace, Killed, Running};
        let mut phase = Running;
        let mut pty_eof = false;
        let mut fds = Vec::new();

        loop {
            let now = Instant::now();

            // Apply scheduled same-size repaint bounce restoration.
            if let Some(bounce) = &pending_bounce
                && now.duration_since(bounce.started) >= config.bounce_delay
            {
                let (cols, rows) = (bounce.cols, bounce.rows);
                pending_bounce = None;
                let _ = pty.resize(cols, rows);
            }

            if let Grace(started) = phase
                && now.duration_since(started) >= config.stop_grace
            {
                pty.kill_all();
                phase = Killed;
            }
            // During grace the unreaped leader pins the session ID even if it
            // exits before a job that ignored SIGHUP.
            let can_reap = match phase {
                Running | Killed => true,
                Grace(_) => pty_eof && !pty.has_jobs(),
                Draining(..) | Flushing(..) => false,
            };
            if can_reap && let Some(code) = pty.try_wait_code()? {
                phase = Draining(code, now);
            }
            if let Draining(code, started) = phase
                && (pty_eof || now.duration_since(started) >= EXIT_DRAIN_TIMEOUT)
            {
                let mut exit_wire = Vec::with_capacity(5);
                encode_server_frame(&ServerFrame::Exit(code), &mut exit_wire);
                for client in &mut clients {
                    if client.state == ClientState::Attached {
                        client.enqueue_encoded(&exit_wire, config.client_queue_limit);
                    } else {
                        client.state = ClientState::Closed;
                    }
                }
                phase = Flushing(code, now);
            }
            clients.retain(|c| c.state != ClientState::Closed);
            if let Flushing(code, started) = phase
                && (now.duration_since(started) >= EXIT_FLUSH_TIMEOUT
                    || clients.iter().all(|c| c.out_queue.is_empty()))
            {
                return Ok(code);
            }
            let accepting = !matches!(phase, Flushing(..));
            let live = matches!(phase, Running | Grace(_) | Killed);

            // A closed sender with unread input must stay until the PTY drains.
            // Backpressure new connections too while such senders are waiting.
            let draining = pty_in_buf.len() >= PTY_INPUT_HIGH_WATER
                && clients
                    .iter()
                    .filter(|c| c.state == ClientState::Draining)
                    .count()
                    >= 16;
            let listen = accepting && !draining;
            let poll_pty = !pty_eof && accepting;
            fds.clear();
            fds.extend([
                slot(Some(signals.fd()), true, false),
                slot(listen.then_some(listener.handle.as_raw_fd()), true, false),
                slot(
                    poll_pty.then_some(pty.master_fd()),
                    true,
                    !pty_in_buf.is_empty() && live,
                ),
            ]);
            fds.extend(clients.iter().map(|client| {
                let read = accepting && client.can_read(pty_in_buf.len());
                let write = !client.out_queue.is_empty();
                // Observe a hangup even while paused, but only once.
                let watch = read || write || client.state != ClientState::Draining;
                slot(watch.then_some(client.stream.as_raw_fd()), read, write)
            }));
            control.poll(&admin, &mut fds);

            let timeout = [
                pending_bounce
                    .as_ref()
                    .map(|b| (b.started, config.bounce_delay)),
                match phase {
                    Running | Killed => None,
                    Grace(at) => Some((at, config.stop_grace)),
                    Draining(_, at) => Some((at, EXIT_DRAIN_TIMEOUT)),
                    Flushing(_, at) => Some((at, EXIT_FLUSH_TIMEOUT)),
                },
            ]
            .into_iter()
            .flatten()
            .map(|(at, delay)| delay.saturating_sub(now.duration_since(at)))
            .min();
            if !wait(&mut fds, timeout)? {
                continue;
            }
            let [signal, incoming, pfd, rest @ ..] = fds.as_slice() else {
                return Err(io::Error::other("missing holder poll slots").into());
            };
            // Split before accepting: a new client has no events this turn.
            let (client_fds, control_fds) = rest.split_at(clients.len());
            if signal.revents & libc::POLLIN != 0 {
                signals.drain_pipe();
            }
            let stop = control_fds.iter().any(|p| p.revents != 0)
                && control.serve(
                    &admin,
                    clients.iter().any(|c| c.state == ClientState::Attached),
                );
            if matches!(phase, Running) && (stop || signals.stop_requested.load(Ordering::SeqCst)) {
                pty.hang_up();
                phase = Grace(Instant::now());
            }

            // Accept new clients.
            if incoming.revents & libc::POLLIN != 0
                && let Ok((stream, _)) = listener.handle.accept()
                && stream.set_nonblocking(true).is_ok()
            {
                clients.push(Client::new(stream));
            }

            // Read PTY output and fan out to attached clients (or discard if detached).
            if (pfd.revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR)) != 0 {
                let mut read_total = 0usize;
                let mut buf = [0u8; 8192];
                let max_chunk = buf
                    .len()
                    .min(config.client_queue_limit.saturating_sub(5).max(1));
                while read_total < PTY_READ_BUDGET {
                    let Some(slice) = buf.get_mut(..max_chunk) else {
                        break;
                    };
                    match pty.read_nonblocking(slice) {
                        Ok(0) => {
                            pty_eof = true;
                            break;
                        }
                        Ok(n) => {
                            read_total = read_total.saturating_add(n);
                            let chunk = buf.get(..n).unwrap_or_default();
                            if clients.iter().any(|c| c.state == ClientState::Attached) {
                                let mut wire = Vec::with_capacity(5 + chunk.len());
                                encode_data_frame(chunk, &mut wire);
                                for client in &mut clients {
                                    if client.state == ClientState::Attached {
                                        client.enqueue_encoded(&wire, config.client_queue_limit);
                                    }
                                }
                            }
                        }
                        Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                        Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                        Err(_) => {
                            // EIO on Linux once every slave fd has closed.
                            pty_eof = true;
                            break;
                        }
                    }
                }
            }
            if (pfd.revents & libc::POLLOUT) != 0 && !pty_in_buf.is_empty() {
                flush_pty_input(&mut pty, &mut pty_in_buf);
            }

            for (client, pfd) in clients.iter_mut().zip(client_fds) {
                if (pfd.revents & libc::POLLOUT) != 0 {
                    client.flush_nonblocking();
                }
                if (pfd.revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR)) != 0
                    && client.state != ClientState::Closed
                    && client.can_read(pty_in_buf.len())
                {
                    handle_client_read(client, &mut pty, &mut pty_in_buf, &mut pending_bounce);
                }
                // On Linux closing with unread output can report POLLERR as
                // well as POLLHUP while the peer's input is still readable.
                if pfd.revents & (libc::POLLHUP | libc::POLLERR) != 0
                    && client.state == ClientState::Attached
                {
                    client.hang_up();
                }
                if pfd.revents & libc::POLLNVAL != 0 {
                    client.state = ClientState::Closed;
                }
            }

            if !pty_in_buf.is_empty() && live {
                flush_pty_input(&mut pty, &mut pty_in_buf);
            }
        }
    }

    fn handle_client_read(
        client: &mut Client,
        pty: &mut PtyChild,
        pty_in_buf: &mut VecDeque<u8>,
        pending_bounce: &mut Option<PendingBounce>,
    ) {
        let mut buf = [0u8; 8192];
        // Keep the initial resize independent of PTY backpressure. Never let a
        // new client smuggle input into a full queue with its handshake.
        let limit = if pty_in_buf.len() < PTY_INPUT_HIGH_WATER {
            buf.len()
        } else {
            5
        };
        match client.stream.read(buf.get_mut(..limit).unwrap_or_default()) {
            Ok(0) => {
                client.state = ClientState::Closed;
                return;
            }
            Ok(n) => {
                if client.state == ClientState::Handshake
                    && !client.decoder.has_buffered_bytes()
                    && buf.first() != Some(&crate::protocol::TAG_RESIZE)
                {
                    client.state = ClientState::Closed;
                    return;
                }
                client.decoder.push(buf.get(..n).unwrap_or_default());
            }
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::Interrupted | io::ErrorKind::WouldBlock
                ) =>
            {
                return;
            }
            Err(_) => {
                client.state = ClientState::Closed;
                return;
            }
        }

        loop {
            match client.decoder.next_client_frame() {
                Ok(Some(ClientFrame::Resize { cols, rows })) => {
                    let cols = cols.max(1);
                    let rows = rows.max(1);
                    if client.state == ClientState::Handshake {
                        client.state = ClientState::Attached;
                        apply_first_resize(pty, cols, rows, pending_bounce);
                    } else {
                        *pending_bounce = None;
                        if pty.size() != (cols, rows) {
                            let _ = pty.resize(cols, rows);
                        }
                    }
                }
                Ok(Some(ClientFrame::Input(bytes))) => {
                    pty_in_buf.extend(bytes);
                }
                Ok(None) => break,
                Err(_) => {
                    client.state = ClientState::Closed;
                    return;
                }
            }
        }
    }

    /// Apply a newly attached client's first resize, bouncing through an
    /// adjacent row count when the size matches the PTY's current size so
    /// full-screen programs observe a real size transition and repaint.
    fn apply_first_resize(
        pty: &mut PtyChild,
        cols: u16,
        rows: u16,
        pending_bounce: &mut Option<PendingBounce>,
    ) {
        if pending_bounce
            .as_ref()
            .is_some_and(|b| b.cols == cols && b.rows == rows)
        {
            return;
        }
        if pty.size() != (cols, rows) {
            *pending_bounce = None;
            let _ = pty.resize(cols, rows);
            return;
        }
        let alt_rows = if rows > 1 {
            rows - 1
        } else {
            rows.saturating_add(1)
        };
        let _ = pty.resize(cols, alt_rows);
        *pending_bounce = Some(PendingBounce {
            started: Instant::now(),
            cols,
            rows,
        });
    }

    fn flush_pty_input(pty: &mut PtyChild, queue: &mut VecDeque<u8>) {
        if let Err(err) = flush(queue, |bytes| pty.write_nonblocking(bytes))
            && err.kind() != io::ErrorKind::WriteZero
        {
            queue.clear();
        }
    }

    fn flush(
        queue: &mut VecDeque<u8>,
        mut write: impl FnMut(&[u8]) -> io::Result<usize>,
    ) -> io::Result<()> {
        while !queue.is_empty() {
            let (front, back) = queue.as_slices();
            match write(if front.is_empty() { back } else { front }) {
                Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
                Ok(n) => {
                    queue.drain(..n);
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }
}

#[cfg(unix)]
pub use unix::{run_holder, start_detached};

/// Start a detached holder in its own session.
///
/// # Errors
///
/// Always returns [`HoldError::UnsupportedPlatform`] on non-Unix targets.
#[cfg(not(unix))]
pub fn start_detached(
    _layout: &crate::paths::HoldLayout,
    _config: &HolderConfig,
    _executable: &std::path::Path,
) -> Result<std::process::Child, crate::HoldError> {
    Err(crate::HoldError::UnsupportedPlatform)
}

/// Run a holder in the foreground.
///
/// # Errors
///
/// Always returns [`HoldError::UnsupportedPlatform`] on non-Unix targets.
#[cfg(not(unix))]
pub fn run_holder(
    _layout: &crate::paths::HoldLayout,
    _config: &HolderConfig,
    _on_ready: Option<Box<dyn FnOnce() + Send>>,
) -> Result<i32, crate::HoldError> {
    Err(crate::HoldError::UnsupportedPlatform)
}
