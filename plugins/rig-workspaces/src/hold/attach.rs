//! Interactive terminal attach client (`rig-hold attach NAME`).
//!
//! Connects to `$RIG_HOME/hold/term-<name>.sock`, switches the local
//! terminal to raw mode with an RAII restoration guard, sends the terminal
//! size as the first frame, forwards `SIGWINCH` as resize frames, streams
//! stdin/stdout, and detaches cleanly on `Ctrl+\` (`0x1c`) twice within one
//! second.

/// Outcome of an [`attach`] session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttachOutcome {
    /// The user detached via double-`Ctrl+\`; the held program is still running.
    Detached,
    /// A later Rig view took over this terminal.
    Moved,
    /// The held program exited with this exit code (or `128 + signal`).
    Exited(i32),
}

#[cfg(unix)]
mod unix {
    use std::collections::VecDeque;
    use std::io::{self, Read as _, Write as _};
    use std::os::fd::{AsRawFd as _, RawFd};
    use std::os::unix::net::UnixStream;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    use signal_hook::consts::{SIGHUP, SIGINT, SIGTERM, SIGWINCH};

    use crate::hold::HoldError;
    use crate::hold::detach::{DetachFilter, FilterOutcome};
    use crate::hold::paths::{HoldLayout, validate_name};
    use crate::hold::poll::{Signals, flush, slot, wait};
    use crate::hold::protocol::{FrameDecoder, ServerFrame, data_header, encode_resize};

    use super::AttachOutcome;

    /// Terminal mode reset emitted on detach (or unexpected disconnect) so a
    /// full-screen held program does not leave the caller's shell stuck in
    /// alternate screen, mouse reporting, bracketed paste, or hidden cursor.
    const DETACH_TERMINAL_RESET: &[u8] =
        b"\x1b[=0;1u\x1b[?1006l\x1b[?1002l\x1b[?1000l\x1b[?2004l\x1b[?1004l\x1b[?1049l\x1b[?25h\x1b[0m";

    /// Restores original `termios` (and optionally terminal modes) on every exit path.
    struct RawModeGuard {
        fd: RawFd,
        orig: libc::termios,
        reset_modes_on_drop: bool,
    }

    impl RawModeGuard {
        fn enter(fd: RawFd) -> io::Result<Option<Self>> {
            // SAFETY: `isatty` checks whether `fd` refers to a terminal.
            if unsafe { libc::isatty(fd) } != 1 {
                return Ok(None);
            }
            let mut orig: libc::termios = // SAFETY: `termios` is a plain C struct initialized by `tcgetattr`.
                unsafe { std::mem::zeroed() };
            // SAFETY: `tcgetattr` populates `orig` from valid TTY `fd`.
            if unsafe { libc::tcgetattr(fd, &mut orig) } == -1 {
                return Err(io::Error::last_os_error());
            }
            let mut raw = orig;
            // SAFETY: `cfmakeraw` mutates `raw` in place.
            unsafe {
                libc::cfmakeraw(&mut raw);
            }
            // SAFETY: `tcsetattr` applies `raw` to valid TTY `fd`.
            if unsafe { libc::tcsetattr(fd, libc::TCSANOW, &raw) } == -1 {
                return Err(io::Error::last_os_error());
            }
            Ok(Some(Self {
                fd,
                orig,
                reset_modes_on_drop: true,
            }))
        }

        fn program_exited_cleanly(&mut self) {
            self.reset_modes_on_drop = false;
        }
    }

    impl Drop for RawModeGuard {
        fn drop(&mut self) {
            if self.reset_modes_on_drop {
                let mut stdout = io::stdout();
                let _ = stdout.write_all(DETACH_TERMINAL_RESET);
                let _ = stdout.flush();
            }
            // SAFETY: restores the saved `termios` on the original TTY fd.
            unsafe {
                libc::tcsetattr(self.fd, libc::TCSAFLUSH, &self.orig);
            }
        }
    }

    const WRITE_TIMEOUT: Duration = Duration::from_secs(2);

    #[derive(PartialEq, Eq)]
    enum Input {
        Open,
        Detaching,
        Broken,
    }

    /// Attach the current process's terminal to the held session `name`.
    ///
    /// Two seconds without socket write progress, or two seconds flushing
    /// input after recognizing a detach, returns a timed-out I/O error. An
    /// unknown prefix may still reach the program; input is not retried.
    ///
    /// # Errors
    ///
    /// Returns [`HoldError::InvalidName`], [`HoldError::NotFound`] if the
    /// session socket does not exist or is stale, [`HoldError::Disconnected`]
    /// if the holder drops the connection unexpectedly, or [`HoldError::Io`].
    pub fn attach(layout: &HoldLayout, name: &str) -> Result<AttachOutcome, HoldError> {
        validate_name(name)?;
        let sock_path = layout.socket_path(name)?;
        let stream = crate::hold::paths::check_socket(&sock_path)
            .and_then(|()| UnixStream::connect(&sock_path))
            .map_err(|err| {
                if matches!(
                    err.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::ConnectionRefused
                ) {
                    HoldError::NotFound(name.to_owned())
                } else {
                    HoldError::Io(err)
                }
            })?;
        // An immediate pipe can be readable before the first resize gets its reply.
        let enabled = layout.is_launcher()
            && crate::hold::state::Held::contact(layout, name)?
                .is_some_and(|held| held.input_enabled);
        present(stream, layout.is_launcher(), enabled, || false)
    }

    /// Presents the initial Rig view on its existing launch connection.
    /// `started` reads this launcher's ready mark before its next poll.
    ///
    /// # Errors
    /// Returns transport and terminal errors as for [`attach`].
    pub fn initial(
        stream: UnixStream,
        started: impl Fn() -> bool,
    ) -> Result<AttachOutcome, HoldError> {
        present(stream, true, false, started)
    }

    fn present(
        mut stream: UnixStream,
        launcher: bool,
        enabled: bool,
        started: impl Fn() -> bool,
    ) -> Result<AttachOutcome, HoldError> {
        stream.set_nonblocking(true)?;

        let stdin_fd = io::stdin().as_raw_fd();
        let stdout_fd = io::stdout().as_raw_fd();
        let mut raw_guard = RawModeGuard::enter(stdin_fd)?;
        let winch = Arc::new(AtomicBool::new(false));
        let terminate = Arc::new(AtomicBool::new(false));
        let mut signals = Signals::install(&[
            (SIGWINCH, Some(&winch)),
            (SIGTERM, Some(&terminate)),
            (SIGINT, Some(&terminate)),
            (SIGHUP, Some(&terminate)),
        ])?;

        let (cols, rows) = query_terminal_size(stdout_fd, stdin_fd);
        let mut out_queue = VecDeque::from(encode_resize(cols, rows));

        let mut decoder = FrameDecoder::new();
        let mut filter = if launcher {
            DetachFilter::reserved()
        } else {
            DetachFilter::new()
        };
        let mut ready = !launcher || enabled;
        let mut discarding = false;
        let mut startup = VecDeque::new();
        let mut stdin_eof = false;
        let mut input = Input::Open;
        let mut deadline = None;
        let mut stdout = io::stdout();
        if launcher {
            // Ask for bracketed input before the user can paste into the first frame.
            stdout.write_all(b"\x1b[?1049h\x1b[?2004h")?;
            if !ready {
                stdout.write_all(
                    b"Rig is starting. Input is ignored. Ctrl+C leaves this view.\r\n",
                )?;
            }
            stdout.flush()?;
        }

        loop {
            if terminate.load(Ordering::SeqCst) {
                return Ok(AttachOutcome::Detached);
            }
            let now = Instant::now();
            if deadline.is_some_and(|end| now >= end) {
                if input == Input::Broken {
                    return Err(HoldError::Disconnected);
                }
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "socket write timed out; some input may still reach the program",
                )
                .into());
            }
            if input == Input::Open {
                let expired = filter.flush_expired(now);
                if ready && !discarding && !expired.is_empty() {
                    out_queue.extend(data_header(expired.len()));
                    out_queue.extend(expired);
                }
            }
            if !out_queue.is_empty() {
                let pending = out_queue.len();
                if flush(&mut out_queue, |bytes| stream.write(bytes)).is_err() {
                    // A broken write side does not invalidate queued output or
                    // Exit. Drain one read per poll turn, with a fixed deadline.
                    input = Input::Broken;
                    out_queue.clear();
                    deadline = Some(now + WRITE_TIMEOUT);
                } else if out_queue.is_empty() {
                    deadline = None;
                } else if deadline.is_none() || (input == Input::Open && out_queue.len() < pending)
                {
                    deadline = Some(now + WRITE_TIMEOUT);
                }
            }
            if out_queue.is_empty() {
                if input == Input::Detaching {
                    return Ok(AttachOutcome::Detached);
                }
                if input == Input::Open && winch.swap(false, Ordering::SeqCst) {
                    let (cols, rows) = query_terminal_size(stdout_fd, stdin_fd);
                    out_queue.extend(encode_resize(cols, rows));
                    deadline = Some(now + WRITE_TIMEOUT);
                }
            }

            let read_stdin = input == Input::Open && !stdin_eof && out_queue.is_empty();
            let mut fds = [
                slot(Some(signals.fd()), true, false),
                slot(Some(stream.as_raw_fd()), true, !out_queue.is_empty()),
                slot(read_stdin.then_some(stdin_fd), true, false),
            ];
            let now = Instant::now();
            let filter_timeout = if input == Input::Open {
                filter.next_timeout(now)
            } else {
                None
            };
            let write_timeout = deadline.map(|end| end.saturating_duration_since(now));
            let timeout = filter_timeout
                .into_iter()
                .chain(write_timeout)
                .min()
                .map(|d| d.max(Duration::from_millis(1)));
            if !wait(&mut fds, timeout)? {
                continue;
            }
            let [signal, socket, stdin] = fds;
            if signal.revents & libc::POLLIN != 0 {
                signals.drain_pipe();
            }

            if !ready && stdin.revents & libc::POLLIN != 0 && started() {
                ready = true;
            }
            let was_ready = ready;
            if socket.revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR) != 0 {
                let mut buf = [0u8; 8192];
                match stream.read(&mut buf) {
                    Ok(0) => return Err(HoldError::Disconnected),
                    Ok(n) => decoder.push(buf.get(..n).unwrap_or_default()),
                    Err(err)
                        if matches!(
                            err.kind(),
                            io::ErrorKind::Interrupted | io::ErrorKind::WouldBlock
                        ) =>
                    {
                        continue;
                    }
                    Err(_) => return Err(HoldError::Disconnected),
                }

                while let Some(frame) = decoder.next_server_frame().map_err(HoldError::Protocol)? {
                    match frame {
                        ServerFrame::Output(bytes) => {
                            // Only the holder can send an empty frame, never a PTY program.
                            if !ready && bytes.is_empty() {
                                ready = true;
                                startup.clear();
                                continue;
                            }
                            if !ready {
                                startup.extend(bytes.iter().copied());
                                startup.drain(..startup.len().saturating_sub(4096));
                            }
                            stdout.write_all(&bytes)?;
                            stdout.flush()?;
                        }
                        ServerFrame::Exit(crate::hold::holder::MOVED) if launcher => {
                            return Ok(AttachOutcome::Moved);
                        }
                        ServerFrame::Exit(code) => {
                            if !launcher && let Some(guard) = &mut raw_guard {
                                guard.program_exited_cleanly();
                            }
                            if !ready && code != 0 {
                                drop(raw_guard);
                                let text = String::from_utf8_lossy(startup.make_contiguous());
                                if let Some(line) =
                                    text.lines().rev().find(|line| !line.trim().is_empty())
                                {
                                    eprintln!("{}", line.replace(char::is_control, ""));
                                }
                            }
                            return Ok(AttachOutcome::Exited(code));
                        }
                    }
                }
            }

            if stdin.revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR) != 0 {
                let mut buf = [0u8; 4096];
                // SAFETY: `read` into `buf` on valid `stdin_fd` after `poll` indicated readiness.
                let n = unsafe { libc::read(stdin_fd, buf.as_mut_ptr().cast(), buf.len()) };
                if n < 0 {
                    let err = io::Error::last_os_error();
                    if err.kind() != io::ErrorKind::Interrupted
                        && err.kind() != io::ErrorKind::WouldBlock
                    {
                        stdin_eof = true;
                    }
                } else if n == 0 {
                    stdin_eof = true;
                } else {
                    let count = usize::try_from(n).unwrap_or(0);
                    let chunk = buf.get(..count).unwrap_or_default();
                    let bytes = match filter.feed(chunk, Instant::now()) {
                        FilterOutcome::Forward(bytes) => bytes,
                        FilterOutcome::Detach(prefix) => {
                            input = Input::Detaching;
                            prefix
                        }
                    };
                    if !was_ready || !ready || discarding {
                        if bytes.contains(&3) {
                            return Ok(AttachOutcome::Detached);
                        }
                        for marker in bytes.windows(6) {
                            match marker {
                                b"\x1b[200~" => discarding = true,
                                b"\x1b[201~" => discarding = false,
                                _ => {}
                            }
                        }
                    } else if !bytes.is_empty() {
                        out_queue.reserve(5 + bytes.len());
                        out_queue.extend(data_header(bytes.len()));
                        out_queue.extend(bytes);
                    }
                }
            }
        }
    }

    fn query_terminal_size(stdout_fd: RawFd, stdin_fd: RawFd) -> (u16, u16) {
        for fd in [stdout_fd, stdin_fd] {
            let mut ws = libc::winsize {
                ws_row: 0,
                ws_col: 0,
                ws_xpixel: 0,
                ws_ypixel: 0,
            };
            // SAFETY: `TIOCGWINSZ` writes a `winsize` struct into `&mut ws`.
            if unsafe { libc::ioctl(fd, libc::TIOCGWINSZ, &mut ws) } == 0
                && ws.ws_col > 0
                && ws.ws_row > 0
            {
                return (ws.ws_col, ws.ws_row);
            }
        }
        (80, 24)
    }
}

#[cfg(unix)]
pub use unix::{attach, initial};

/// Attach the current terminal to the held session `name`.
///
/// # Errors
///
/// Always returns [`crate::hold::HoldError::UnsupportedPlatform`] on non-Unix targets.
#[cfg(not(unix))]
pub fn attach(
    _layout: &crate::hold::HoldLayout,
    _name: &str,
) -> Result<AttachOutcome, crate::hold::HoldError> {
    Err(crate::hold::HoldError::UnsupportedPlatform)
}
