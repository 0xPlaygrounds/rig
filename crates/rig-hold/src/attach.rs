//! Interactive terminal attach client (`rig-hold attach NAME`).
//!
//! Connects to `$RIG_HOME/link/services/term-<name>.sock`, switches the local
//! terminal to raw mode with an RAII restoration guard, sends the terminal
//! size as the first frame, forwards `SIGWINCH` as resize frames, streams
//! stdin/stdout, and detaches cleanly on `Ctrl+\` (`0x1c`) twice within one
//! second.

/// Outcome of an [`attach`] session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttachOutcome {
    /// The user detached via double-`Ctrl+\`; the held program is still running.
    Detached,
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
    use std::time::Instant;

    use signal_hook::SigId;
    use signal_hook::consts::{SIGHUP, SIGINT, SIGTERM, SIGWINCH};

    use crate::HoldError;
    use crate::detach::{DetachFilter, FilterOutcome};
    use crate::paths::{HoldLayout, validate_name};
    use crate::protocol::{
        ClientFrame, FrameDecoder, ServerFrame, encode_client_frame, encode_data_frame,
    };

    use super::AttachOutcome;

    /// Terminal mode reset emitted on detach (or unexpected disconnect) so a
    /// full-screen held program does not leave the caller's shell stuck in
    /// alternate screen, mouse reporting, bracketed paste, or hidden cursor.
    const DETACH_TERMINAL_RESET: &[u8] =
        b"\x1b[?1006l\x1b[?1002l\x1b[?1000l\x1b[?2004l\x1b[?1004l\x1b[?1049l\x1b[?25h\x1b[0m";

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
            if unsafe { libc::tcsetattr(fd, libc::TCSAFLUSH, &raw) } == -1 {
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

    struct AttachSignals {
        ids: Vec<SigId>,
        read_end: UnixStream,
        winch: Arc<AtomicBool>,
        terminate: Arc<AtomicBool>,
    }

    impl AttachSignals {
        fn install() -> io::Result<Self> {
            let (read_end, write_end) = UnixStream::pair()?;
            read_end.set_nonblocking(true)?;
            write_end.set_nonblocking(true)?;

            let winch = Arc::new(AtomicBool::new(false));
            let terminate = Arc::new(AtomicBool::new(false));
            let mut ids = Vec::with_capacity(8);

            ids.push(signal_hook::flag::register(SIGWINCH, Arc::clone(&winch))?);
            for sig in [SIGTERM, SIGINT, SIGHUP] {
                ids.push(signal_hook::flag::register(sig, Arc::clone(&terminate))?);
            }
            for sig in [SIGWINCH, SIGTERM, SIGINT, SIGHUP] {
                let writer = write_end.try_clone()?;
                ids.push(signal_hook::low_level::pipe::register(sig, writer)?);
            }

            Ok(Self {
                ids,
                read_end,
                winch,
                terminate,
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

    impl Drop for AttachSignals {
        fn drop(&mut self) {
            for id in self.ids.drain(..) {
                signal_hook::low_level::unregister(id);
            }
        }
    }

    /// Attach the current process's terminal to the held session `name`.
    ///
    /// # Errors
    ///
    /// Returns [`HoldError::InvalidName`], [`HoldError::NotFound`] if the
    /// session socket does not exist or is stale, [`HoldError::Disconnected`]
    /// if the holder drops the connection unexpectedly, or [`HoldError::Io`].
    pub fn attach(layout: &HoldLayout, name: &str) -> Result<AttachOutcome, HoldError> {
        validate_name(name)?;
        let sock_path = layout.socket_path(name)?;
        let mut stream = UnixStream::connect(&sock_path).map_err(|err| {
            if matches!(
                err.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::ConnectionRefused
            ) {
                HoldError::NotFound(name.to_owned())
            } else {
                HoldError::Io(err)
            }
        })?;
        stream.set_nonblocking(true)?;

        let stdin_fd = io::stdin().as_raw_fd();
        let stdout_fd = io::stdout().as_raw_fd();
        let mut raw_guard = RawModeGuard::enter(stdin_fd)?;
        let mut signals = AttachSignals::install()?;

        let mut out_queue: VecDeque<u8> = VecDeque::new();
        let (cols, rows) = query_terminal_size(stdout_fd, stdin_fd);
        enqueue_client_frame(&ClientFrame::Resize { cols, rows }, &mut out_queue);
        flush_socket(&mut stream, &mut out_queue)?;

        let mut decoder = FrameDecoder::new();
        let mut filter = DetachFilter::new();
        let mut stdin_eof = false;
        let mut stdout = io::stdout();

        loop {
            let now = Instant::now();
            if let Some(byte) = filter.flush_expired(now) {
                let mut wire = Vec::with_capacity(6);
                encode_data_frame(&[byte], &mut wire);
                out_queue.extend(wire);
                flush_socket(&mut stream, &mut out_queue)?;
            }

            if signals.terminate.load(Ordering::SeqCst) {
                return Ok(AttachOutcome::Detached);
            }

            if signals.winch.swap(false, Ordering::SeqCst) {
                let (cols, rows) = query_terminal_size(stdout_fd, stdin_fd);
                enqueue_client_frame(&ClientFrame::Resize { cols, rows }, &mut out_queue);
                flush_socket(&mut stream, &mut out_queue)?;
            }

            let mut pollfds = Vec::with_capacity(3);
            pollfds.push(libc::pollfd {
                fd: signals.fd(),
                events: libc::POLLIN,
                revents: 0,
            });
            let mut sock_events = libc::POLLIN;
            if !out_queue.is_empty() {
                sock_events |= libc::POLLOUT;
            }
            pollfds.push(libc::pollfd {
                fd: stream.as_raw_fd(),
                events: sock_events,
                revents: 0,
            });
            let stdin_idx = if !stdin_eof {
                let idx = pollfds.len();
                pollfds.push(libc::pollfd {
                    fd: stdin_fd,
                    events: libc::POLLIN,
                    revents: 0,
                });
                Some(idx)
            } else {
                None
            };

            let timeout_ms = match filter.next_timeout(Instant::now()) {
                None => -1,
                Some(dur) => {
                    let ms = dur.as_millis();
                    if ms == 0 {
                        1
                    } else {
                        libc::c_int::try_from(ms).unwrap_or(libc::c_int::MAX)
                    }
                }
            };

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

            if pollfds
                .first()
                .is_some_and(|p| (p.revents & libc::POLLIN) != 0)
            {
                signals.drain_pipe();
            }

            if let Some(sock_pfd) = pollfds.get(1) {
                if (sock_pfd.revents & libc::POLLOUT) != 0 {
                    flush_socket(&mut stream, &mut out_queue)?;
                }
                if (sock_pfd.revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR)) != 0 {
                    let mut buf = [0u8; 8192];
                    let mut eof = false;
                    loop {
                        match stream.read(&mut buf) {
                            Ok(0) => {
                                eof = true;
                                break;
                            }
                            Ok(n) => {
                                decoder.push(buf.get(..n).unwrap_or_default());
                            }
                            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                            Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                            Err(_) => return Err(HoldError::Disconnected),
                        }
                    }

                    while let Some(frame) =
                        decoder.next_server_frame().map_err(HoldError::Protocol)?
                    {
                        match frame {
                            ServerFrame::Output(bytes) => {
                                stdout.write_all(&bytes)?;
                                stdout.flush()?;
                            }
                            ServerFrame::Exit(code) => {
                                if let Some(guard) = &mut raw_guard {
                                    guard.program_exited_cleanly();
                                }
                                return Ok(AttachOutcome::Exited(code));
                            }
                        }
                    }

                    if eof {
                        return Err(HoldError::Disconnected);
                    }
                }
            }

            if let Some(idx) = stdin_idx
                && let Some(pfd) = pollfds.get(idx)
                && (pfd.revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR)) != 0
            {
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
                    match filter.feed(chunk, Instant::now()) {
                        FilterOutcome::Forward(bytes) => {
                            if !bytes.is_empty() {
                                let mut wire = Vec::with_capacity(5 + bytes.len());
                                encode_data_frame(&bytes, &mut wire);
                                out_queue.extend(wire);
                                flush_socket(&mut stream, &mut out_queue)?;
                            }
                        }
                        FilterOutcome::Detach(prefix) => {
                            if !prefix.is_empty() {
                                let mut wire = Vec::with_capacity(5 + prefix.len());
                                encode_data_frame(&prefix, &mut wire);
                                out_queue.extend(wire);
                                let _ = flush_socket(&mut stream, &mut out_queue);
                            }
                            return Ok(AttachOutcome::Detached);
                        }
                    }
                }
            }
        }
    }

    fn enqueue_client_frame(frame: &ClientFrame, out_queue: &mut VecDeque<u8>) {
        let mut wire = Vec::new();
        encode_client_frame(frame, &mut wire);
        out_queue.extend(wire);
    }

    fn flush_socket(
        stream: &mut UnixStream,
        out_queue: &mut VecDeque<u8>,
    ) -> Result<(), HoldError> {
        while !out_queue.is_empty() {
            let (front, _) = out_queue.as_slices();
            if front.is_empty() {
                out_queue.make_contiguous();
                continue;
            }
            match stream.write(front) {
                Ok(0) => return Err(HoldError::Disconnected),
                Ok(n) => {
                    out_queue.drain(..n);
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(_) => return Err(HoldError::Disconnected),
            }
        }
        Ok(())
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
pub use unix::attach;

/// Attach the current terminal to the held session `name`.
///
/// # Errors
///
/// Always returns [`HoldError::UnsupportedPlatform`] on non-Unix targets.
#[cfg(not(unix))]
pub fn attach(
    _layout: &crate::paths::HoldLayout,
    _name: &str,
) -> Result<AttachOutcome, crate::HoldError> {
    Err(crate::HoldError::UnsupportedPlatform)
}
