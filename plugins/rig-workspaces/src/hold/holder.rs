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

/// The first argument of a program that [`start_detached`] runs as a holder. It
/// must call the matching entry point in [`cli`](crate::hold::cli).
pub const READY_FLAG: &str = "--notify-ready-v2";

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
    use std::io::{self, Read, Write as _};
    use std::os::fd::{AsFd, AsRawFd, OwnedFd};
    use std::os::unix::net::UnixStream;
    use std::os::unix::process::CommandExt as _;
    use std::path::Path;
    use std::process::{Child, Command, Stdio};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    use rustix::process::{Pid, Signal, kill_process};
    use signal_hook::consts::{SIGCHLD, SIGHUP, SIGINT, SIGTERM};

    use crate::hold::HoldError;
    use crate::hold::paths::{HoldLayout, validate_name};
    use crate::hold::poll::{Signals, flush, slot, wait};
    use crate::hold::protocol::{ClientFrame, FrameDecoder, data_header, encode_exit};
    use crate::hold::pty::PtyChild;
    use crate::hold::state::{Binding, Control};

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
        paste: bool,
        matched: usize,
        question: Vec<u8>,
    }

    impl Client {
        fn new(stream: UnixStream) -> Self {
            Self {
                stream,
                state: ClientState::Handshake,
                decoder: FrameDecoder::new(),
                out_queue: VecDeque::new(),
                paste: false,
                matched: 0,
                question: Vec::new(),
            }
        }

        fn input(&mut self, bytes: &[u8]) {
            for &byte in bytes {
                let marker = if self.paste {
                    b"\x1b[201~"
                } else {
                    b"\x1b[200~"
                };
                if marker.get(self.matched) == Some(&byte) {
                    self.matched += 1;
                    if self.matched == marker.len() {
                        self.paste = !self.paste;
                        self.matched = 0;
                    }
                } else {
                    self.matched = usize::from(byte == 27);
                }
            }
        }

        // Only one terminal should reply. Questions can straddle PTY reads.
        fn mirror(&mut self, bytes: &[u8], limit: usize, active: bool) {
            const QUERIES: &[&[u8]] =
                &[b"\x1b[0c", b"\x1b[c", b"\x1b]11;?\x07", b"\x1b]11;?\x1b\\"];
            let mut data = Vec::with_capacity(bytes.len());
            for &byte in bytes {
                self.question.push(byte);
                if active {
                    data.append(&mut self.question);
                } else if QUERIES.contains(&self.question.as_slice()) {
                    self.question.clear();
                } else {
                    while !QUERIES.iter().any(|q| q.starts_with(&self.question)) {
                        data.push(self.question.remove(0));
                    }
                }
            }
            if !data.is_empty() {
                let mut frame = Vec::new();
                crate::hold::protocol::encode_data_frame(&data, &mut frame);
                self.enqueue_encoded(&frame, limit);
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
                // The launch channel has another descriptor on standard input.
                let _ = self.stream.shutdown(std::net::Shutdown::Both);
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
    /// `u64::MAX` nanoseconds, or the holder fails its ten-second readiness handshake.
    pub fn start_detached(
        layout: &HoldLayout,
        config: &HolderConfig,
        executable: &Path,
    ) -> Result<Child, HoldError> {
        start_linked(layout, config, executable).map(|(child, _)| child)
    }

    /// Starts a holder and retains the launch channel for the initial view.
    ///
    /// # Errors
    /// As for [`start_detached`].
    pub fn start_linked(
        layout: &HoldLayout,
        config: &HolderConfig,
        executable: &Path,
    ) -> Result<(Child, UnixStream), HoldError> {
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
        cmd.env(crate::hold::paths::RIG_HOME_ENV, layout.rig_home());
        let (mut link, input) = UnixStream::pair()?;
        cmd.stdin(Stdio::from(OwnedFd::from(input)))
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

        #[allow(
            clippy::disallowed_methods,
            reason = "the standalone holder detaches from its launcher and outlives it"
        )]
        let mut child = cmd.spawn()?;
        let result = handshake(&mut child, &mut link, &config.name);
        drop(child.stdout.take());
        if let Err(error) = result {
            // EOF before ACK tells the holder to reap its own PTY session.
            drop(link);
            // Confirmation may have crossed the timeout. Ask the unreaped
            // holder to stop its own jobs before resorting to a hard kill.
            if child.try_wait()?.is_some() {
                return Err(error);
            }
            let _ = kill_process(Pid::from_child(&child), Signal::TERM);
            let cleanup = config.stop_grace.min(Duration::from_secs(10)) + Duration::from_secs(2);
            let start = Instant::now();
            while start.elapsed() < cleanup {
                if child.try_wait()?.is_some() {
                    return Err(error);
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            // A wedged holder may have spawned a separate PTY session.
            child.kill()?;
            child.wait()?;
            return Err(HoldError::StartupFailed(format!(
                "{error}; holder did not terminate, check for a surviving program before retrying"
            )));
        }
        Ok((child, link))
    }

    // Use an absolute deadline across partial reads and signal interruptions.
    fn launch_read(
        input: &mut (impl Read + AsRawFd),
        buf: &mut [u8],
        start: Instant,
    ) -> io::Result<usize> {
        loop {
            let remaining = Duration::from_secs(10).saturating_sub(start.elapsed());
            if remaining.is_zero() {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "holder readiness timed out",
                ));
            }
            let mut fd = slot(Some(input.as_raw_fd()), true, false);
            if wait(std::slice::from_mut(&mut fd), Some(remaining))? && fd.revents != 0 {
                return input.read(buf);
            }
        }
    }

    fn handshake(child: &mut Child, input: &mut UnixStream, name: &str) -> Result<(), HoldError> {
        let Some(output) = &mut child.stdout else {
            return Err(io::Error::other("missing readiness pipe").into());
        };
        let start = Instant::now();
        let mut reply = Vec::new();
        let mut buf = [0; 1024];
        loop {
            let n = launch_read(output, &mut buf, start)?;
            if n == 0 {
                break;
            }
            reply.extend_from_slice(buf.get(..n).unwrap_or_default());
            if reply == b"OK\n" {
                input.write_all(b"+")?;
                // A late ACK can succeed just as the holder times out. Only the
                // holder can confirm that it accepted the launch.
                let mut confirm = [0];
                if launch_read(output, &mut confirm, start)? == 1 && confirm == *b"+" {
                    return Ok(());
                }
                return Err(HoldError::StartupFailed(
                    "holder did not confirm launch".into(),
                ));
            }
            if reply.len() > 64 * 1024 {
                return Err(HoldError::StartupFailed("oversized readiness reply".into()));
            }
        }
        // Only errors end at EOF. Preserve embedded newlines in diagnostics.
        match std::str::from_utf8(&reply)
            .ok()
            .and_then(|s| s.strip_prefix("ERR:")?.strip_suffix('\n'))
        {
            Some("ALREADY_HELD") => Err(HoldError::AlreadyHeld(name.to_owned())),
            Some(detail) => Err(HoldError::StartupFailed(detail.to_owned())),
            None => Err(HoldError::StartupFailed(
                "holder exited before socket became ready".into(),
            )),
        }
    }

    pub(crate) fn run_launched(
        layout: &HoldLayout,
        config: &HolderConfig,
    ) -> Result<i32, HoldError> {
        run_with_ready(layout, config, |leader| {
            let mut output = io::stdout().lock();
            writeln!(output, "OK")?;
            output.flush()?;
            let mut ack = [0];
            if launch_read(&mut io::stdin(), &mut ack, Instant::now())? != 1 || ack != *b"+" {
                return Err(io::Error::other("missing launch acknowledgement"));
            }
            let view = if layout.is_launcher() {
                let mut link = UnixStream::from(io::stdin().as_fd().try_clone_to_owned()?);
                link.write_all(&leader.to_le_bytes())?;
                link.set_nonblocking(true)?;
                Some(link)
            } else {
                None
            };
            output.write_all(b"+")?;
            output.flush()?;
            Ok(view)
        })
        .inspect_err(|err| {
            let detail = match err {
                HoldError::AlreadyHeld(_) => "ALREADY_HELD".to_owned(),
                other => other.to_string(),
            };
            let _ = writeln!(io::stdout(), "ERR:{detail}");
        })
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
        run_with_ready(layout, config, |_| {
            if let Some(cb) = on_ready {
                cb();
            }
            Ok(None)
        })
    }

    fn run_with_ready(
        layout: &HoldLayout,
        config: &HolderConfig,
        ready: impl FnOnce(u32) -> io::Result<Option<UnixStream>>,
    ) -> Result<i32, HoldError> {
        validate_name(&config.name)?;
        let mut control = Control::default();
        let code = run_holder_inner(layout, config, &mut control, ready)?;
        // Acknowledgement is a barrier: both listeners and the name lock have dropped.
        control.finish();
        Ok(code)
    }

    fn run_holder_inner(
        layout: &HoldLayout,
        config: &HolderConfig,
        control: &mut Control,
        ready: impl FnOnce(u32) -> io::Result<Option<UnixStream>>,
    ) -> Result<i32, HoldError> {
        layout.ensure_dirs()?;
        let lock = Binding::acquire(layout, &config.name)?;
        let admin = lock.bind(layout.control_path(&config.name)?, &config.name)?;
        let listener = lock.bind(layout.socket_path(&config.name)?, &config.name)?;
        let stop_requested = Arc::new(AtomicBool::new(false));
        let mut signals = Signals::install(&[
            (SIGCHLD, None),
            (SIGTERM, Some(&stop_requested)),
            (SIGINT, Some(&stop_requested)),
            (SIGHUP, None),
        ])?;
        let mut pty = PtyChild::spawn(&config.program, &config.args, config.cwd.as_deref())?;

        let mut clients = Vec::new();
        match ready(pty.leader()) {
            Ok(Some(link)) => {
                let mut initial = Client::new(link);
                initial.state = ClientState::Attached;
                clients.push(initial);
            }
            Ok(None) => {}
            Err(error) => {
                pty.abort()?;
                return Err(error.into());
            }
        }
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
                let exit_wire = encode_exit(code);
                for client in &mut clients {
                    if client.state == ClientState::Attached {
                        client.enqueue_encoded(&exit_wire, config.client_queue_limit);
                    } else {
                        client.state = ClientState::Closed;
                    }
                }
                phase = Flushing(code, now);
            }
            clients.retain(|c| {
                if c.state == ClientState::Closed && c.paste {
                    pty_in_buf.extend(b"\x1b[201~");
                }
                c.state != ClientState::Closed
            });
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
                let read = live && client.can_read(pty_in_buf.len());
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
                    pty.leader(),
                    !matches!(phase, Running),
                    clients.iter().any(|c| c.state == ClientState::Attached),
                    layout.is_launcher() && config.name.starts_with("window-"),
                );
            if matches!(phase, Running) && (stop || stop_requested.load(Ordering::SeqCst)) {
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
                // Leave space for the header so fan-out needs no staging copy.
                let mut wire = [0u8; 5 + 8192];
                let max_chunk = config.client_queue_limit.saturating_sub(5).max(1);
                while read_total < PTY_READ_BUDGET {
                    let (header, buf) = wire.split_at_mut(5);
                    let (slice, _) = buf.split_at_mut(max_chunk.min(buf.len()));
                    match pty.read_nonblocking(slice) {
                        Ok(0) => {
                            pty_eof = true;
                            break;
                        }
                        Ok(n) => {
                            read_total = read_total.saturating_add(n);
                            header.copy_from_slice(&data_header(n));
                            let (frame, _) = wire.split_at(5 + n);
                            let views = clients
                                .iter_mut()
                                .rev()
                                .filter(|c| c.state == ClientState::Attached);
                            for (index, client) in views.enumerate() {
                                if layout.is_launcher()
                                    && (index != 0 || !client.question.is_empty())
                                {
                                    client.mirror(
                                        frame.get(5..).unwrap_or_default(),
                                        config.client_queue_limit,
                                        index == 0,
                                    );
                                } else {
                                    client.enqueue_encoded(frame, config.client_queue_limit);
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
                    && live
                    && client.state != ClientState::Closed
                    && client.can_read(pty_in_buf.len())
                {
                    handle_client_read(
                        client,
                        &mut pty,
                        &mut pty_in_buf,
                        &mut pending_bounce,
                        layout.is_launcher(),
                    );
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
        launcher: bool,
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
                    && buf.first() != Some(&crate::hold::protocol::TAG_RESIZE)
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
                        if launcher && pty.size() == (cols, rows) {
                            pty.repaint();
                        } else {
                            apply_first_resize(pty, cols, rows, pending_bounce);
                        }
                    } else {
                        *pending_bounce = None;
                        if pty.size() != (cols, rows) {
                            let _ = pty.resize(cols, rows);
                        }
                    }
                }
                Ok(Some(ClientFrame::Input(bytes))) => {
                    if launcher {
                        client.input(&bytes);
                    }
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
}

#[cfg(unix)]
pub(crate) use unix::run_launched;
#[cfg(unix)]
pub use unix::{run_holder, start_detached, start_linked};

/// Start a detached holder in its own session.
///
/// # Errors
///
/// Always returns [`crate::hold::HoldError::UnsupportedPlatform`] on non-Unix targets.
#[cfg(not(unix))]
pub fn start_detached(
    _layout: &crate::hold::HoldLayout,
    _config: &HolderConfig,
    _executable: &std::path::Path,
) -> Result<std::process::Child, crate::hold::HoldError> {
    Err(crate::hold::HoldError::UnsupportedPlatform)
}

/// Run a holder in the foreground.
///
/// # Errors
///
/// Always returns [`crate::hold::HoldError::UnsupportedPlatform`] on non-Unix targets.
#[cfg(not(unix))]
pub fn run_holder(
    _layout: &crate::hold::HoldLayout,
    _config: &HolderConfig,
    _on_ready: Option<Box<dyn FnOnce() + Send>>,
) -> Result<i32, crate::hold::HoldError> {
    Err(crate::hold::HoldError::UnsupportedPlatform)
}
