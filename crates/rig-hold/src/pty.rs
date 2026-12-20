//! Pseudo-terminal allocation and child process management on Unix.
//!
//! Uses `libc` directly (matching the workspace's existing PTY and process
//! helpers) so the child starts in its own session with the PTY slave as its
//! controlling terminal and its own process group.

#[cfg(unix)]
mod unix {
    use std::ffi::OsString;
    use std::fs::{self, File, OpenOptions};
    use std::io::{self, Read as _, Write as _};
    use std::os::fd::{AsRawFd as _, RawFd};
    use std::os::unix::fs::OpenOptionsExt as _;
    use std::os::unix::process::{CommandExt as _, ExitStatusExt as _};
    use std::path::Path;
    use std::process::{Child, Command, Stdio};

    /// Internal environment variable passed from `start` to `run` for readiness
    /// signaling; always stripped before spawning the held program.
    pub(crate) const READY_FD_ENV: &str = "RIG_HOLD_READY_FD";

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
        pid: u32,
        size: (u16, u16),
    }

    impl PtyChild {
        /// Allocate a PTY pair and spawn `program` with `args` inside it.
        pub(crate) fn spawn(
            program: &OsString,
            args: &[OsString],
            cwd: Option<&Path>,
        ) -> io::Result<Self> {
            let master = OpenOptions::new()
                .read(true)
                .write(true)
                .custom_flags(libc::O_NOCTTY)
                .open("/dev/ptmx")?;
            let slave_path = slave_of(&master)?;
            apply_winsize(&master, DEFAULT_COLS, DEFAULT_ROWS)?;

            let slave = OpenOptions::new()
                .read(true)
                .write(true)
                .custom_flags(libc::O_NOCTTY)
                .open(&slave_path)?;

            let mut cmd = Command::new(program);
            cmd.args(args);
            if let Some(dir) = cwd {
                cmd.current_dir(dir);
            }
            cmd.env_remove(READY_FD_ENV);
            let has_term = std::env::var_os("TERM").is_some_and(|v| !v.is_empty());
            if !has_term {
                cmd.env("TERM", DEFAULT_TERM);
            }

            cmd.stdin(Stdio::from(slave.try_clone()?))
                .stdout(Stdio::from(slave.try_clone()?))
                .stderr(Stdio::from(slave));

            // SAFETY: runs in the forked child before `exec` and calls only
            // async-signal-safe libc functions (`sigemptyset`, `sigprocmask`,
            // `signal`, `setsid`, `ioctl(TIOCSCTTY)`).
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
                    if libc::setsid() == -1 {
                        return Err(io::Error::last_os_error());
                    }
                    if libc::ioctl(0, libc::TIOCSCTTY, 0) == -1 {
                        return Err(io::Error::last_os_error());
                    }
                    Ok(())
                });
            }

            let child = cmd.spawn()?;
            // Drop the command (and its slave fd clones) immediately so the
            // holder keeps no open slave descriptors.
            drop(cmd);

            set_nonblocking(master.as_raw_fd())?;
            let pid = child.id();

            Ok(Self {
                master,
                child,
                pid,
                size: (DEFAULT_COLS, DEFAULT_ROWS),
            })
        }

        /// Child PID (also its session ID and initial process group ID).
        pub(crate) fn pid(&self) -> u32 {
            self.pid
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

        /// Send `SIGHUP` (and `SIGCONT`) to the program's process group and
        /// the PTY foreground process group.
        pub(crate) fn hang_up(&self) {
            // SAFETY: `tcgetpgrp` reads the foreground pgrp of an open PTY fd.
            let foreground = unsafe { libc::tcgetpgrp(self.master.as_raw_fd()) };
            let own = i32::try_from(self.pid).unwrap_or(0);
            for group in [foreground, own] {
                if group > 0 {
                    // SAFETY: `kill` takes plain integers; negative pid signals the group.
                    unsafe {
                        libc::kill(-group, libc::SIGHUP);
                        libc::kill(-group, libc::SIGCONT);
                    }
                }
            }
        }

        /// Send `SIGKILL` to the program's process group, foreground group,
        /// and any remaining processes in its session.
        pub(crate) fn kill_all(&self) {
            // SAFETY: `tcgetpgrp` reads the foreground pgrp of an open PTY fd.
            let foreground = unsafe { libc::tcgetpgrp(self.master.as_raw_fd()) };
            let own = i32::try_from(self.pid).unwrap_or(0);
            for group in [foreground, own] {
                if group > 0 {
                    // SAFETY: `kill` takes plain integers; negative pid signals the group.
                    unsafe {
                        libc::kill(-group, libc::SIGKILL);
                    }
                }
            }
            if own > 0 {
                for pid in processes_in_session(own) {
                    // SAFETY: `kill` takes plain integers.
                    unsafe {
                        libc::kill(pid, libc::SIGKILL);
                    }
                }
            }
        }
    }

    /// Unlock `master` and resolve the path to its slave device.
    fn slave_of(master: &File) -> io::Result<String> {
        let fd = master.as_raw_fd();
        let mut name = [0 as libc::c_char; 128];
        // SAFETY: `grantpt` and `unlockpt` operate on an open PTY master fd;
        // `ptsname_r` writes a NUL-terminated path into `name`.
        let failed = unsafe {
            libc::grantpt(fd) != 0
                || libc::unlockpt(fd) != 0
                || libc::ptsname_r(fd, name.as_mut_ptr(), name.len()) != 0
        };
        if failed {
            return Err(io::Error::last_os_error());
        }
        let bytes: Vec<u8> = name
            .iter()
            .take_while(|&&byte| byte != 0)
            .map(|&byte| byte.to_ne_bytes().first().copied().unwrap_or_default())
            .collect();
        String::from_utf8(bytes).map_err(io::Error::other)
    }

    /// Apply `TIOCSWINSZ` to `master`.
    fn apply_winsize(master: &File, cols: u16, rows: u16) -> io::Result<()> {
        let ws = libc::winsize {
            ws_row: rows,
            ws_col: cols,
            ws_xpixel: 0,
            ws_ypixel: 0,
        };
        // SAFETY: `TIOCSWINSZ` reads a single `winsize` from `&ws`.
        if unsafe { libc::ioctl(master.as_raw_fd(), libc::TIOCSWINSZ, &ws) } == -1 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    /// Mark an open file descriptor non-blocking.
    pub(crate) fn set_nonblocking(fd: RawFd) -> io::Result<()> {
        // SAFETY: `fcntl(F_GETFL/F_SETFL)` on a valid open descriptor.
        unsafe {
            let flags = libc::fcntl(fd, libc::F_GETFL);
            if flags == -1 {
                return Err(io::Error::last_os_error());
            }
            if libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) == -1 {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(())
    }

    /// Set `FD_CLOEXEC` on an open file descriptor.
    pub(crate) fn set_cloexec(fd: RawFd) -> io::Result<()> {
        // SAFETY: `fcntl(F_GETFD/F_SETFD)` on a valid open descriptor.
        unsafe {
            let flags = libc::fcntl(fd, libc::F_GETFD);
            if flags == -1 {
                return Err(io::Error::last_os_error());
            }
            if libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC) == -1 {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(())
    }

    /// Find all processes belonging to session `session` via `/proc` on Linux.
    fn processes_in_session(session: i32) -> Vec<i32> {
        let Ok(entries) = fs::read_dir("/proc") else {
            return Vec::new();
        };
        entries
            .flatten()
            .filter_map(|entry| {
                let pid: u32 = entry.file_name().to_str()?.parse().ok()?;
                let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
                let (_, rest) = stat.rsplit_once(')')?;
                // Field 3 after `)` is session ID (0: state, 1: ppid, 2: pgrp, 3: sid).
                let sid: i64 = rest.split_whitespace().nth(3)?.parse().ok()?;
                (sid == i64::from(session)).then_some(i32::try_from(pid).ok()?)
            })
            .collect()
    }
}

#[cfg(unix)]
pub(crate) use unix::*;
