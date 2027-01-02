//! Pseudo-terminal allocation and child process management on Unix.
//!
//! The child starts in its own session with the PTY slave as its controlling
//! terminal and its own process group.

#[cfg(unix)]
mod unix {
    use std::ffi::OsString;
    use std::fs::File;
    use std::io::{self, Read as _, Write as _};
    use std::os::fd::{AsRawFd as _, RawFd};
    use std::os::unix::process::{CommandExt as _, ExitStatusExt as _};
    use std::path::Path;
    use std::process::{Child, Command, Stdio};

    use rustix::fs::{Mode, OFlags, open};
    use rustix::process::{Pid, Signal};
    use rustix::{process, pty, stdio, termios};

    /// Default `TERM` value when the holder's environment has none.
    pub(crate) const DEFAULT_TERM: &str = "xterm-256color";

    /// Default initial PTY width before a client attaches.
    pub(crate) const DEFAULT_COLS: u16 = 80;

    /// Default initial PTY height before a client attaches.
    pub(crate) const DEFAULT_ROWS: u16 = 24;

    /// A program running inside a pseudo-terminal.
    pub(crate) struct PtyChild {
        master: File,
        child: Child,
        size: (u16, u16),
    }

    impl PtyChild {
        /// Allocate a PTY pair and spawn `program` with `args` inside it.
        pub(crate) fn spawn(
            program: &OsString,
            args: &[OsString],
            cwd: Option<&Path>,
        ) -> io::Result<Self> {
            // Open both ends close-on-exec, including during concurrent spawns.
            let flags = OFlags::RDWR | OFlags::NOCTTY | OFlags::CLOEXEC;
            let master = File::from(open("/dev/ptmx", flags | OFlags::NONBLOCK, Mode::empty())?);
            pty::grantpt(&master)?;
            pty::unlockpt(&master)?;
            #[cfg(target_os = "netbsd")]
            let path = {
                // rustix exposes grantpt/unlockpt but not ptsname on NetBSD.
                let mut bytes = [0u8; 128];
                // SAFETY: bytes is writable for the full length passed to ptsname_r.
                let rc = unsafe {
                    libc::ptsname_r(master.as_raw_fd(), bytes.as_mut_ptr().cast(), bytes.len())
                };
                if rc != 0 {
                    return Err(io::Error::from_raw_os_error(rc));
                }
                std::ffi::CStr::from_bytes_until_nul(&bytes)
                    .map_err(io::Error::other)?
                    .to_owned()
            };
            #[cfg(not(target_os = "netbsd"))]
            let path = pty::ptsname(&master, Vec::new())?;
            let slave = File::from(open(path, flags, Mode::empty())?);
            apply_winsize(&master, DEFAULT_COLS, DEFAULT_ROWS)?;

            let mut cmd = Command::new(program);
            cmd.args(args);
            if let Some(dir) = cwd {
                cmd.current_dir(dir);
            }
            let has_term = std::env::var_os("TERM").is_some_and(|v| !v.is_empty());
            if !has_term {
                cmd.env("TERM", DEFAULT_TERM);
            }

            cmd.stdin(Stdio::from(slave.try_clone()?))
                .stdout(Stdio::from(slave.try_clone()?))
                .stderr(Stdio::from(slave));

            // SAFETY: after fork, reset signals and make the slave installed
            // on fd 0 our controlling terminal without allocating or locking.
            unsafe {
                cmd.pre_exec(|| {
                    let mut empty: libc::sigset_t = std::mem::zeroed();
                    libc::sigemptyset(&mut empty);
                    libc::sigprocmask(libc::SIG_SETMASK, &empty, std::ptr::null_mut());
                    for sig in [
                        libc::SIGHUP,
                        libc::SIGINT,
                        libc::SIGQUIT,
                        libc::SIGTERM,
                        libc::SIGWINCH,
                        libc::SIGTSTP,
                        libc::SIGTTIN,
                        libc::SIGTTOU,
                    ] {
                        libc::signal(sig, libc::SIG_DFL);
                    }
                    process::setsid()?;
                    process::ioctl_tiocsctty(stdio::stdin())?;
                    Ok(())
                });
            }

            #[allow(
                clippy::disallowed_methods,
                reason = "the holder owns and reaps the PTY session leader, not an agent call"
            )]
            let child = cmd.spawn()?;
            // Drop the command (and its slave fd clones) immediately so the
            // holder keeps no open slave descriptors.
            drop(cmd);

            Ok(Self {
                master,
                child,
                size: (DEFAULT_COLS, DEFAULT_ROWS),
            })
        }

        pub(crate) fn leader(&self) -> u32 {
            self.child.id()
        }

        /// Raw file descriptor of the non-blocking PTY master.
        pub(crate) fn master_fd(&self) -> RawFd {
            self.master.as_raw_fd()
        }

        /// Current PTY dimensions `(cols, rows)`.
        pub(crate) fn size(&self) -> (u16, u16) {
            self.size
        }

        /// Set the PTY window size via `TIOCSWINSZ`.
        pub(crate) fn resize(&mut self, cols: u16, rows: u16) -> io::Result<()> {
            let cols = cols.max(1);
            let rows = rows.max(1);
            apply_winsize(&self.master, cols, rows)?;
            self.size = (cols, rows);
            Ok(())
        }

        /// Read available output bytes from the non-blocking PTY master.
        pub(crate) fn read_nonblocking(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.master.read(buf)
        }

        /// Write input bytes to the non-blocking PTY master.
        pub(crate) fn write_nonblocking(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.master.write(buf)
        }

        /// Non-blocking check for child exit; returns the exit code or `128 + signal`.
        pub(crate) fn try_wait_code(&mut self) -> io::Result<Option<i32>> {
            let Some(status) = self.child.try_wait()? else {
                return Ok(None);
            };
            let code = status
                .code()
                .or_else(|| status.signal().map(|sig| 128 + sig))
                .unwrap_or(1);
            Ok(Some(code))
        }

        pub(crate) fn has_jobs(&self) -> bool {
            #[cfg(target_os = "linux")]
            {
                jobs(Pid::from_child(&self.child)).next().is_some()
            }
            #[cfg(not(target_os = "linux"))]
            {
                false
            }
        }

        pub(crate) fn repaint(&self) {
            let _ = process::kill_process_group(Pid::from_child(&self.child), Signal::WINCH);
        }

        pub(crate) fn hang_up(&self) {
            self.signal(&[Signal::HUP, Signal::CONT]);
        }

        pub(crate) fn abort(mut self) -> io::Result<()> {
            self.kill_all();
            self.child.wait().map(|_| ())
        }

        pub(crate) fn kill_all(&self) {
            self.signal(&[Signal::KILL]);
        }

        /// Only called before reaping the child, which pins its process group ID.
        fn signal(&self, signals: &[Signal]) {
            let own = Pid::from_child(&self.child);
            #[cfg(any(
                target_os = "linux",
                target_vendor = "apple",
                target_os = "freebsd",
                target_os = "netbsd"
            ))]
            let foreground = {
                // SAFETY: only inspect the open master. An orphaned PTY can report zero.
                let raw = unsafe { libc::tcgetpgrp(self.master_fd()) };
                if raw > 1 && raw != own.as_raw_pid() {
                    Pid::from_raw(raw)
                } else {
                    None
                }
            };
            #[cfg(target_os = "linux")]
            signal_jobs(own, foreground, signals);
            for &signal in signals {
                #[cfg(any(target_vendor = "apple", target_os = "freebsd", target_os = "netbsd"))]
                if foreground.is_some() {
                    #[cfg(target_os = "netbsd")]
                    let request = libc::_IO(b't'.into(), 95); // TIOCSIG from sys/ttycom.h
                    #[cfg(not(target_os = "netbsd"))]
                    let request = libc::TIOCSIG as libc::c_ulong;
                    // SAFETY: TIOCSIG targets the PTY's current foreground group, not a saved PID.
                    unsafe {
                        libc::ioctl(self.master_fd(), request, signal.as_raw());
                    }
                }
                let _ = process::kill_process_group(own, signal);
            }
        }
    }

    // Linux kernel threads in /proc can have session ID 0. That is not a
    // rustix Pid, so compare the raw result without constructing one.
    #[cfg(target_os = "linux")]
    fn in_session(pid: Pid, session: Pid) -> bool {
        // SAFETY: getsid only inspects the supplied numeric process ID.
        unsafe { libc::getsid(pid.as_raw_pid()) == session.as_raw_pid() }
    }

    #[cfg(target_os = "linux")]
    fn jobs(session: Pid) -> impl Iterator<Item = Pid> {
        std::fs::read_dir("/proc")
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(move |entry| {
                let pid = Pid::from_raw(entry.file_name().to_str()?.parse().ok()?)?;
                (pid != session && in_session(pid, session)).then_some(pid)
            })
    }

    /// Pin each candidate, then recheck membership before signalling. The leader's
    /// process group is already covered, even when pidfds are unavailable.
    #[cfg(target_os = "linux")]
    fn signal_jobs(session: Pid, foreground: Option<Pid>, signals: &[Signal]) {
        let all = signals.contains(&Signal::KILL);
        if !all && foreground.is_none() {
            return;
        }
        for pid in jobs(session) {
            let Ok(fd) = process::pidfd_open(pid, process::PidfdFlags::empty()) else {
                continue;
            };
            // SAFETY: as with getsid, a numeric result need not be a valid Pid.
            let group = unsafe { libc::getpgid(pid.as_raw_pid()) };
            if group <= 0
                || group == session.as_raw_pid()
                || (!all && group != Pid::as_raw(foreground))
                || !in_session(pid, session)
            {
                continue;
            }
            for &signal in signals {
                let _ = process::pidfd_send_signal(&fd, signal);
            }
        }
    }

    fn apply_winsize(master: &File, cols: u16, rows: u16) -> io::Result<()> {
        let size = termios::Winsize {
            ws_row: rows,
            ws_col: cols,
            ws_xpixel: 0,
            ws_ypixel: 0,
        };
        termios::tcsetwinsize(master, size)?;
        Ok(())
    }
}

#[cfg(unix)]
pub(crate) use unix::*;
