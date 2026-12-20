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
    use std::fs::{self, File};
    use std::io::{self, Read as _, Write as _};
    use std::os::fd::{AsRawFd as _, FromRawFd as _, OwnedFd, RawFd};
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::os::unix::process::CommandExt as _;
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    use signal_hook::SigId;
    use signal_hook::consts::{SIGCHLD, SIGHUP, SIGINT, SIGTERM};

    use crate::HoldError;
    use crate::paths::{HoldLayout, set_private_file_mode, validate_name};
    use crate::protocol::{
        ClientFrame, FrameDecoder, ServerFrame, encode_data_frame, encode_server_frame,
    };
    use crate::pty::{PtyChild, READY_FD_ENV, set_cloexec};
    use crate::state::{HolderState, LockGuard, SocketProbe, probe_socket};

    use super::HolderConfig;

    /// Maximum bytes read from the PTY per poll turn so busy output never
    /// starves client input, accepts, or shutdown signals.
    const PTY_READ_BUDGET: usize = 64 * 1024;

    /// Maximum buffered input bytes waiting to be written into the PTY.
    const PTY_INPUT_LIMIT: usize = 256 * 1024;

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

        fn stop_requested(&self) -> bool {
            self.stop_requested.load(Ordering::SeqCst)
        }
    }

    impl Drop for SignalGuard {
        fn drop(&mut self) {
            for id in self.ids.drain(..) {
                signal_hook::low_level::unregister(id);
            }
        }
    }

    /// Cleanup guard ensuring the bound socket and state file are removed on exit.
    struct SocketCleanup {
        socket_path: PathBuf,
        state_path: PathBuf,
    }

    impl Drop for SocketCleanup {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.socket_path);
            let _ = fs::remove_file(&self.state_path);
        }
    }

    struct Client {
        stream: UnixStream,
        attached: bool,
        decoder: FrameDecoder,
        out_queue: VecDeque<u8>,
        drop_me: bool,
    }

    impl Client {
        fn new(stream: UnixStream) -> Self {
            Self {
                stream,
                attached: false,
                decoder: FrameDecoder::new(),
                out_queue: VecDeque::new(),
                drop_me: false,
            }
        }

        fn fd(&self) -> RawFd {
            self.stream.as_raw_fd()
        }

        /// Attempt to write buffered outbound bytes without blocking.
        fn flush_nonblocking(&mut self) {
            while !self.out_queue.is_empty() {
                let (front, _) = self.out_queue.as_slices();
                if front.is_empty() {
                    self.out_queue.make_contiguous();
                    continue;
                }
                match self.stream.write(front) {
                    Ok(0) => {
                        self.drop_me = true;
                        break;
                    }
                    Ok(written) => {
                        self.out_queue.drain(..written);
                    }
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                    Err(_) => {
                        self.drop_me = true;
                        break;
                    }
                }
            }
        }

        /// Enqueue an already-encoded wire frame, dropping this client if its
        /// queue would overflow `limit`.
        fn enqueue_encoded(&mut self, frame: &[u8], limit: usize) {
            if self.drop_me {
                return;
            }
            if self.out_queue.len().saturating_add(frame.len()) > limit {
                self.flush_nonblocking();
            }
            if self.drop_me || self.out_queue.len().saturating_add(frame.len()) > limit {
                self.drop_me = true;
                return;
            }
            self.out_queue.extend(frame);
            self.flush_nonblocking();
        }
    }

    /// Pending same-size repaint bounce target.
    struct PendingBounce {
        deadline: Instant,
        cols: u16,
        rows: u16,
    }

    /// Start a detached holder in its own session (`rig-hold start`) and block
    /// until its socket is bound and listening or startup fails.
    ///
    /// # Errors
    ///
    /// Returns an error if `name` is invalid, another live holder already owns
    /// `name`, the working directory or program is invalid, or the holder exits
    /// before reporting readiness.
    pub fn start_detached(layout: &HoldLayout, config: &HolderConfig) -> Result<(), HoldError> {
        validate_name(&config.name)?;
        if let Some(dir) = &config.cwd
            && !dir.is_dir()
        {
            return Err(HoldError::Io(io::Error::new(
                io::ErrorKind::NotFound,
                format!("working directory does not exist: {}", dir.display()),
            )));
        }

        let (read_fd, write_fd) = create_ready_pipe()?;
        let exe = std::env::current_exe()?;

        let mut cmd = Command::new(exe);
        cmd.arg("run").arg(&config.name);
        if let Some(dir) = &config.cwd {
            cmd.arg("--cwd").arg(dir);
        }
        cmd.arg("--").arg(&config.program).args(&config.args);
        cmd.env(crate::paths::RIG_HOME_ENV, layout.rig_home());
        cmd.env(READY_FD_ENV, write_fd.as_raw_fd().to_string());
        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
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
        // Close our copy of the write end so EOF arrives immediately if `run` crashes.
        drop(write_fd);

        let mut reader = File::from(read_fd);
        let mut msg = String::new();
        reader.read_to_string(&mut msg)?;
        drop(reader);

        let trimmed = msg.trim();
        if trimmed == "OK" {
            return Ok(());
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
    /// permissions are set, and the child process is spawned.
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
        let mut ready_pipe = take_ready_pipe_from_env();

        let result = run_holder_inner(layout, config, &mut ready_pipe, on_ready);
        if let Err(ref err) = result
            && let Some(mut pipe) = ready_pipe.take()
        {
            let line = match err {
                HoldError::AlreadyHeld(_) => "ERR:ALREADY_HELD\n".to_owned(),
                other => format!("ERR:{other}\n"),
            };
            let _ = pipe.write_all(line.as_bytes());
            let _ = pipe.flush();
        }
        result
    }

    fn run_holder_inner(
        layout: &HoldLayout,
        config: &HolderConfig,
        ready_pipe: &mut Option<File>,
        on_ready: Option<Box<dyn FnOnce() + Send>>,
    ) -> Result<i32, HoldError> {
        layout.ensure_dirs()?;
        let lock_path = layout.lock_path(&config.name)?;
        let socket_path = layout.socket_path(&config.name)?;
        let state_path = layout.state_path(&config.name)?;

        let _lock = LockGuard::acquire(lock_path, &config.name)?;

        match probe_socket(&socket_path)? {
            SocketProbe::Live(_) => return Err(HoldError::AlreadyHeld(config.name.clone())),
            SocketProbe::Stale => {
                let _ = fs::remove_file(&socket_path);
            }
            SocketProbe::Missing => {}
        }

        let listener = UnixListener::bind(&socket_path)?;
        set_private_file_mode(&socket_path)?;
        listener.set_nonblocking(true)?;

        let _cleanup = SocketCleanup {
            socket_path: socket_path.clone(),
            state_path: state_path.clone(),
        };

        let mut signals = SignalGuard::install()?;
        let mut pty = PtyChild::spawn(&config.program, &config.args, config.cwd.as_deref())?;

        let holder_pid = std::process::id();
        let child_pid = pty.pid();
        write_state(&state_path, holder_pid, child_pid, 0);

        if let Some(mut pipe) = ready_pipe.take() {
            let _ = pipe.write_all(b"OK\n");
            let _ = pipe.flush();
        }
        if let Some(cb) = on_ready {
            cb();
        }

        let mut clients: Vec<Client> = Vec::new();
        let mut pty_in_buf: VecDeque<u8> = VecDeque::new();
        let mut pending_bounce: Option<PendingBounce> = None;
        let mut stop_kill_deadline: Option<Instant> = None;
        let mut stop_killed = false;
        let mut child_exit: Option<i32> = None;
        let mut pty_eof = false;
        let mut exit_drain_deadline: Option<Instant> = None;
        let mut exit_broadcast_sent = false;
        let mut flush_deadline: Option<Instant> = None;
        let mut last_attached_count: usize = 0;

        let listener_fd = listener.as_raw_fd();
        let sig_fd = signals.fd();

        loop {
            let now = Instant::now();

            // 1. Apply scheduled same-size repaint bounce restoration.
            if let Some(bounce) = &pending_bounce
                && now >= bounce.deadline
            {
                let (cols, rows) = (bounce.cols, bounce.rows);
                pending_bounce = None;
                let _ = pty.resize(cols, rows);
            }

            // 2. Escalate graceful stop from SIGHUP to SIGKILL after grace.
            if let Some(deadline) = stop_kill_deadline
                && !stop_killed
                && child_exit.is_none()
                && now >= deadline
            {
                pty.kill_all();
                stop_killed = true;
            }

            // 3. Reap child if it exited.
            if child_exit.is_none()
                && let Ok(Some(code)) = pty.try_wait_code()
            {
                child_exit = Some(code);
                exit_drain_deadline = Some(now + EXIT_DRAIN_TIMEOUT);
            }

            // 4. Once child has exited and PTY is drained (EOF or drain deadline),
            //    broadcast the exit frame to attached clients and flush.
            if let Some(code) = child_exit
                && !exit_broadcast_sent
                && (pty_eof || exit_drain_deadline.is_some_and(|d| now >= d))
            {
                let mut exit_wire = Vec::with_capacity(5);
                encode_server_frame(&ServerFrame::Exit(code), &mut exit_wire);
                for client in &mut clients {
                    if client.attached {
                        client.enqueue_encoded(&exit_wire, config.client_queue_limit);
                    } else {
                        client.drop_me = true;
                    }
                }
                exit_broadcast_sent = true;
                flush_deadline = Some(now + EXIT_FLUSH_TIMEOUT);
            }

            // 5. Remove dropped clients and keep state file attached count fresh.
            clients.retain(|c| !c.drop_me);
            let attached_count = clients.iter().filter(|c| c.attached).count();
            if attached_count != last_attached_count {
                last_attached_count = attached_count;
                write_state(&state_path, holder_pid, child_pid, attached_count);
            }

            // 6. Finish once exit frame has been broadcast and flushed (or timed out).
            if exit_broadcast_sent {
                let any_pending = clients.iter().any(|c| !c.out_queue.is_empty());
                if !any_pending || flush_deadline.is_some_and(|d| now >= d) {
                    return Ok(child_exit.unwrap_or(0));
                }
            }

            // 7. Build pollfd array.
            let mut pollfds = Vec::with_capacity(3 + clients.len());
            pollfds.push(libc::pollfd {
                fd: sig_fd,
                events: libc::POLLIN,
                revents: 0,
            });
            let listen_idx = if !exit_broadcast_sent {
                let idx = pollfds.len();
                pollfds.push(libc::pollfd {
                    fd: listener_fd,
                    events: libc::POLLIN,
                    revents: 0,
                });
                Some(idx)
            } else {
                None
            };
            let pty_idx = if !pty_eof && !exit_broadcast_sent {
                let mut events = libc::POLLIN;
                if !pty_in_buf.is_empty() && child_exit.is_none() {
                    events |= libc::POLLOUT;
                }
                let idx = pollfds.len();
                pollfds.push(libc::pollfd {
                    fd: pty.master_fd(),
                    events,
                    revents: 0,
                });
                Some(idx)
            } else {
                None
            };
            let client_base = pollfds.len();
            for client in &clients {
                let mut events = 0;
                if !exit_broadcast_sent {
                    events |= libc::POLLIN;
                }
                if !client.out_queue.is_empty() {
                    events |= libc::POLLOUT;
                }
                pollfds.push(libc::pollfd {
                    fd: client.fd(),
                    events,
                    revents: 0,
                });
            }

            let timeout_ms = next_poll_timeout_ms(
                now,
                pending_bounce.as_ref().map(|b| b.deadline),
                if !stop_killed && child_exit.is_none() {
                    stop_kill_deadline
                } else {
                    None
                },
                if !exit_broadcast_sent {
                    exit_drain_deadline
                } else {
                    None
                },
                flush_deadline,
            );

            let nfds = libc::nfds_t::try_from(pollfds.len()).unwrap_or(libc::nfds_t::MAX);
            // SAFETY: `pollfds` is a valid mutable slice of `pollfd` structs.
            let rc = unsafe { libc::poll(pollfds.as_mut_ptr(), nfds, timeout_ms) };
            if rc == -1 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(HoldError::Io(err));
            }

            // 8. Handle signals (SIGCHLD, SIGTERM, SIGINT, SIGHUP).
            if pollfds
                .first()
                .is_some_and(|p| (p.revents & libc::POLLIN) != 0)
            {
                signals.drain_pipe();
                if signals.stop_requested() && stop_kill_deadline.is_none() && child_exit.is_none()
                {
                    pty.hang_up();
                    stop_kill_deadline = Some(Instant::now() + config.stop_grace);
                }
            }

            // 9. Accept new clients.
            if let Some(idx) = listen_idx
                && pollfds
                    .get(idx)
                    .is_some_and(|p| (p.revents & libc::POLLIN) != 0)
            {
                loop {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            if stream.set_nonblocking(true).is_ok() {
                                clients.push(Client::new(stream));
                            }
                        }
                        Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                        Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                        Err(_) => break,
                    }
                }
            }

            // 10. Read PTY output and fan out to attached clients (or discard if detached).
            if let Some(idx) = pty_idx
                && let Some(pfd) = pollfds.get(idx)
            {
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
                                if clients.iter().any(|c| c.attached && !c.drop_me) {
                                    let mut wire = Vec::with_capacity(5 + chunk.len());
                                    encode_data_frame(chunk, &mut wire);
                                    for client in &mut clients {
                                        if client.attached {
                                            client
                                                .enqueue_encoded(&wire, config.client_queue_limit);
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
            }

            // 11. Process client reads and writes.
            for (offset, client) in clients.iter_mut().enumerate() {
                let Some(pfd) = pollfds.get(client_base + offset) else {
                    continue;
                };
                if (pfd.revents & libc::POLLOUT) != 0 {
                    client.flush_nonblocking();
                }
                if (pfd.revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR)) != 0
                    && !client.drop_me
                {
                    handle_client_read(
                        client,
                        &mut pty,
                        &mut pty_in_buf,
                        &mut pending_bounce,
                        config.bounce_delay,
                    );
                }
                if (pfd.revents & (libc::POLLERR | libc::POLLNVAL)) != 0 {
                    client.drop_me = true;
                }
            }

            if !pty_in_buf.is_empty() && child_exit.is_none() {
                flush_pty_input(&mut pty, &mut pty_in_buf);
            }
        }
    }

    fn handle_client_read(
        client: &mut Client,
        pty: &mut PtyChild,
        pty_in_buf: &mut VecDeque<u8>,
        pending_bounce: &mut Option<PendingBounce>,
        bounce_delay: Duration,
    ) {
        let mut buf = [0u8; 8192];
        let mut eof = false;
        loop {
            match client.stream.read(&mut buf) {
                Ok(0) => {
                    eof = true;
                    break;
                }
                Ok(n) => {
                    let chunk = buf.get(..n).unwrap_or_default();
                    client.decoder.push(chunk);
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(_) => {
                    client.drop_me = true;
                    return;
                }
            }
        }

        loop {
            match client.decoder.next_client_frame() {
                Ok(Some(ClientFrame::Resize { cols, rows })) => {
                    let cols = cols.max(1);
                    let rows = rows.max(1);
                    if !client.attached {
                        client.attached = true;
                        apply_first_resize(pty, cols, rows, pending_bounce, bounce_delay);
                    } else {
                        *pending_bounce = None;
                        if pty.size() != (cols, rows) {
                            let _ = pty.resize(cols, rows);
                        }
                    }
                }
                Ok(Some(ClientFrame::Input(bytes))) => {
                    if !client.attached {
                        // Contract: the first frame a client sends must be a resize.
                        client.drop_me = true;
                        return;
                    }
                    let space = PTY_INPUT_LIMIT.saturating_sub(pty_in_buf.len());
                    let take = bytes.len().min(space);
                    if let Some(slice) = bytes.get(..take) {
                        pty_in_buf.extend(slice);
                    }
                }
                Ok(None) => break,
                Err(_) => {
                    client.drop_me = true;
                    return;
                }
            }
        }

        if eof {
            client.drop_me = true;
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
        bounce_delay: Duration,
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
            deadline: Instant::now() + bounce_delay,
            cols,
            rows,
        });
    }

    fn flush_pty_input(pty: &mut PtyChild, pty_in_buf: &mut VecDeque<u8>) {
        while !pty_in_buf.is_empty() {
            let (front, _) = pty_in_buf.as_slices();
            if front.is_empty() {
                pty_in_buf.make_contiguous();
                continue;
            }
            match pty.write_nonblocking(front) {
                Ok(0) => break,
                Ok(n) => {
                    pty_in_buf.drain(..n);
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(_) => {
                    pty_in_buf.clear();
                    break;
                }
            }
        }
    }

    fn next_poll_timeout_ms(
        now: Instant,
        a: Option<Instant>,
        b: Option<Instant>,
        c: Option<Instant>,
        d: Option<Instant>,
    ) -> libc::c_int {
        let earliest = [a, b, c, d].into_iter().flatten().min();
        match earliest {
            None => -1,
            Some(deadline) => {
                let dur = deadline.saturating_duration_since(now);
                let ms = dur.as_millis();
                if ms == 0 && deadline > now {
                    1
                } else {
                    libc::c_int::try_from(ms).unwrap_or(libc::c_int::MAX)
                }
            }
        }
    }

    fn write_state(path: &Path, holder_pid: u32, child_pid: u32, attached: usize) {
        let state = HolderState {
            holder_pid,
            child_pid,
            attached,
        };
        let _ = state.write_atomic(path);
    }

    fn create_ready_pipe() -> io::Result<(OwnedFd, OwnedFd)> {
        let mut fds = [0 as RawFd; 2];
        // SAFETY: `pipe` initializes the two-element array `fds`.
        if unsafe { libc::pipe(fds.as_mut_ptr()) } == -1 {
            return Err(io::Error::last_os_error());
        }
        let read_raw = fds.first().copied().unwrap_or(-1);
        let write_raw = fds.get(1).copied().unwrap_or(-1);
        // SAFETY: both descriptors were freshly created by `pipe`.
        let read_fd = unsafe { OwnedFd::from_raw_fd(read_raw) };
        // SAFETY: both descriptors were freshly created by `pipe`.
        let write_fd = unsafe { OwnedFd::from_raw_fd(write_raw) };
        set_cloexec(read_fd.as_raw_fd())?;
        Ok((read_fd, write_fd))
    }

    fn take_ready_pipe_from_env() -> Option<File> {
        let raw = std::env::var_os(READY_FD_ENV)?;
        let fd: RawFd = raw.to_str()?.parse().ok()?;
        if fd <= 2 {
            return None;
        }
        // Mark CLOEXEC immediately so the spawned PTY child never inherits it.
        let _ = set_cloexec(fd);
        // SAFETY: `start_detached` intentionally passed this open pipe write fd.
        Some(unsafe { File::from_raw_fd(fd) })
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
) -> Result<(), crate::HoldError> {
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
