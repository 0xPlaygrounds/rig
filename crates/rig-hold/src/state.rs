//! Holder lockfiles, state files, liveness probes, `list`, and `stop`.
//!
//! Each held session keeps its exclusive lock (`<name>.lock`) and runtime
//! metadata (`<name>.state`) under `$RIG_HOME/link/hold/` so
//! `$RIG_HOME/link/services/` contains only `term-<name>.sock` sockets.

use std::time::Duration;

#[cfg(not(unix))]
use crate::HoldError;
#[cfg(not(unix))]
use crate::paths::HoldLayout;

/// Summary of one live held terminal returned by [`list_sessions`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionInfo {
    /// Validated session name.
    pub name: String,
    /// PID of the holder process.
    pub pid: u32,
    /// Whether at least one client is currently attached.
    pub attached: bool,
}

/// Default grace window passed to [`stop_session`] when waiting for a holder
/// to terminate its held program after `SIGTERM`.
pub const DEFAULT_STOP_WAIT: Duration = Duration::from_secs(5);

#[cfg(unix)]
mod unix {
    use std::fs::{self, File, OpenOptions};
    use std::io::{self, Write as _};
    use std::os::fd::AsRawFd as _;
    use std::os::unix::fs::{MetadataExt as _, OpenOptionsExt as _};
    use std::os::unix::net::UnixStream;
    use std::path::{Path, PathBuf};
    use std::thread;
    use std::time::{Duration, Instant};

    use crate::HoldError;
    use crate::paths::{HoldLayout, parse_socket_name, set_private_file_mode, validate_name};

    use super::SessionInfo;

    /// Runtime metadata written atomically by the holder.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct HolderState {
        pub(crate) holder_pid: u32,
        pub(crate) child_pid: u32,
        pub(crate) attached: usize,
    }

    impl HolderState {
        pub(crate) fn write_atomic(&self, path: &Path) -> io::Result<()> {
            let tmp = path.with_extension(format!("state.{}.tmp", std::process::id()));
            let mut file = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .mode(0o600)
                .open(&tmp)?;
            writeln!(file, "holder_pid={}", self.holder_pid)?;
            writeln!(file, "child_pid={}", self.child_pid)?;
            writeln!(file, "attached={}", self.attached)?;
            file.flush()?;
            drop(file);
            set_private_file_mode(&tmp)?;
            fs::rename(&tmp, path)?;
            Ok(())
        }

        pub(crate) fn read(path: &Path) -> Option<Self> {
            let text = fs::read_to_string(path).ok()?;
            let mut holder_pid = None;
            let mut child_pid = None;
            let mut attached = None;
            for line in text.lines() {
                let Some((key, val)) = line.split_once('=') else {
                    continue;
                };
                match key {
                    "holder_pid" => holder_pid = val.parse().ok(),
                    "child_pid" => child_pid = val.parse().ok(),
                    "attached" => attached = val.parse().ok(),
                    _ => {}
                }
            }
            Some(Self {
                holder_pid: holder_pid?,
                child_pid: child_pid?,
                attached: attached.unwrap_or(0),
            })
        }
    }

    /// Exclusive non-blocking advisory lock on `$RIG_HOME/link/hold/<name>.lock`.
    ///
    /// Verifies inode identity after `flock` so unlinking on clean exit is race-free.
    pub(crate) struct LockGuard {
        _file: File,
        path: PathBuf,
    }

    impl LockGuard {
        pub(crate) fn acquire(path: PathBuf, name: &str) -> Result<Self, HoldError> {
            loop {
                let file = OpenOptions::new()
                    .create(true)
                    .truncate(false)
                    .read(true)
                    .write(true)
                    .mode(0o600)
                    .open(&path)?;
                // SAFETY: `flock` operates on a valid open file descriptor.
                let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
                if rc == -1 {
                    let err = io::Error::last_os_error();
                    if err.kind() == io::ErrorKind::WouldBlock
                        || err.raw_os_error() == Some(libc::EWOULDBLOCK)
                    {
                        return Err(HoldError::AlreadyHeld(name.to_owned()));
                    }
                    return Err(HoldError::Io(err));
                }
                let fd_meta = file.metadata()?;
                let Ok(path_meta) = fs::metadata(&path) else {
                    continue;
                };
                if fd_meta.ino() == path_meta.ino() && fd_meta.dev() == path_meta.dev() {
                    return Ok(Self { _file: file, path });
                }
            }
        }
    }

    impl Drop for LockGuard {
        fn drop(&mut self) {
            // Unlink while the lock is still held so no concurrent opener can
            // lock the same inode after removal.
            let _ = fs::remove_file(&self.path);
        }
    }

    /// Result of probing an existing Unix domain socket path.
    pub(crate) enum SocketProbe {
        /// No socket file exists at the path.
        Missing,
        /// A socket file exists, but nobody is listening on it.
        Stale,
        /// A live process accepted the connection; carries peer PID if known.
        Live(Option<u32>),
    }

    /// Probe `path` without sending any protocol frames.
    ///
    /// A real holder treats a connection that closes before sending a resize
    /// frame as a no-op, so probing never disturbs the held program.
    pub(crate) fn probe_socket(path: &Path) -> io::Result<SocketProbe> {
        if fs::symlink_metadata(path).is_err() {
            return Ok(SocketProbe::Missing);
        }
        match UnixStream::connect(path) {
            Ok(stream) => {
                let pid = peer_pid(&stream);
                drop(stream);
                Ok(SocketProbe::Live(pid))
            }
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::ConnectionRefused | io::ErrorKind::NotFound
                ) =>
            {
                Ok(SocketProbe::Stale)
            }
            Err(err) => Err(err),
        }
    }

    /// Read the listening peer's PID via `SO_PEERCRED` on Linux.
    #[cfg(target_os = "linux")]
    fn peer_pid(stream: &UnixStream) -> Option<u32> {
        let mut cred = libc::ucred {
            pid: 0,
            uid: 0,
            gid: 0,
        };
        let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
        // SAFETY: `getsockopt(SO_PEERCRED)` writes a `libc::ucred` into `cred`.
        let rc = unsafe {
            libc::getsockopt(
                stream.as_raw_fd(),
                libc::SOL_SOCKET,
                libc::SO_PEERCRED,
                (&raw mut cred).cast(),
                &raw mut len,
            )
        };
        if rc == 0 && cred.pid > 0 {
            u32::try_from(cred.pid).ok()
        } else {
            None
        }
    }

    /// Fallback peer PID lookup on non-Linux Unix platforms.
    #[cfg(not(target_os = "linux"))]
    fn peer_pid(_stream: &UnixStream) -> Option<u32> {
        None
    }

    /// List live held sessions in `layout`, sorted by name.
    ///
    /// Stale sockets whose holder died are skipped.
    ///
    /// # Errors
    ///
    /// Returns [`HoldError::Io`] if the services directory exists but cannot be
    /// read.
    pub fn list_sessions(layout: &HoldLayout) -> Result<Vec<SessionInfo>, HoldError> {
        let services = layout.services_dir();
        let entries = match fs::read_dir(&services) {
            Ok(entries) => entries,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(err) => return Err(HoldError::Io(err)),
        };

        let mut sessions = Vec::new();
        for entry in entries.flatten() {
            let file_name = entry.file_name();
            let Some(file_str) = file_name.to_str() else {
                continue;
            };
            let Some(name) = parse_socket_name(file_str) else {
                continue;
            };
            let path = entry.path();
            let Ok(SocketProbe::Live(cred_pid)) = probe_socket(&path) else {
                continue;
            };
            let state = layout
                .state_path(name)
                .ok()
                .and_then(|p| HolderState::read(&p));
            let pid = state.map(|s| s.holder_pid).or(cred_pid).unwrap_or(0);
            let attached = state.is_some_and(|s| s.attached > 0);
            sessions.push(SessionInfo {
                name: name.to_owned(),
                pid,
                attached,
            });
        }
        sessions.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(sessions)
    }

    /// Stop a held session by name, waiting up to `wait_timeout` for graceful
    /// shutdown before falling back to `SIGKILL` and removing the socket.
    ///
    /// # Errors
    ///
    /// Returns [`HoldError::InvalidName`] for invalid names,
    /// [`HoldError::NotFound`] if no socket exists for `name`, or
    /// [`HoldError::Io`] on filesystem or signaling errors.
    pub fn stop_session(
        layout: &HoldLayout,
        name: &str,
        wait_timeout: Duration,
    ) -> Result<(), HoldError> {
        validate_name(name)?;
        let sock_path = layout.socket_path(name)?;
        let state_path = layout.state_path(name)?;
        let state = HolderState::read(&state_path);

        match probe_socket(&sock_path)? {
            SocketProbe::Missing => Err(HoldError::NotFound(name.to_owned())),
            SocketProbe::Stale => {
                let _ = fs::remove_file(&sock_path);
                let _ = fs::remove_file(&state_path);
                Ok(())
            }
            SocketProbe::Live(cred_pid) => {
                let holder_pid = cred_pid.or_else(|| state.map(|s| s.holder_pid));
                if let Some(pid) = holder_pid
                    && let Ok(raw) = i32::try_from(pid)
                {
                    // SAFETY: `kill` takes plain integers; SIGTERM triggers the
                    // holder's SIGHUP -> grace -> SIGKILL shutdown path.
                    unsafe {
                        libc::kill(raw, libc::SIGTERM);
                    }
                    let deadline = Instant::now() + wait_timeout;
                    while Instant::now() < deadline {
                        if !process_exists(raw) && !sock_path.exists() {
                            return Ok(());
                        }
                        if matches!(probe_socket(&sock_path), Ok(SocketProbe::Missing))
                            && !process_exists(raw)
                        {
                            return Ok(());
                        }
                        thread::sleep(Duration::from_millis(10));
                    }
                    // Holder wedged past wait timeout: force-kill child group and holder.
                    if let Some(st) = state
                        && let Ok(child) = i32::try_from(st.child_pid)
                    {
                        // SAFETY: `kill` takes plain integers.
                        unsafe {
                            libc::kill(-child, libc::SIGKILL);
                        }
                    }
                    // SAFETY: `kill` takes plain integers.
                    unsafe {
                        libc::kill(raw, libc::SIGKILL);
                    }
                }
                let _ = fs::remove_file(&sock_path);
                let _ = fs::remove_file(&state_path);
                Ok(())
            }
        }
    }

    fn process_exists(pid: i32) -> bool {
        // SAFETY: `kill(pid, 0)` checks process existence without sending a signal.
        let rc = unsafe { libc::kill(pid, 0) };
        rc == 0 || io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
    }
}

#[cfg(unix)]
pub(crate) use unix::{HolderState, LockGuard, SocketProbe, probe_socket};
#[cfg(unix)]
pub use unix::{list_sessions, stop_session};

/// List live held sessions in `layout`.
///
/// # Errors
///
/// Always returns [`HoldError::UnsupportedPlatform`] on non-Unix targets.
#[cfg(not(unix))]
pub fn list_sessions(_layout: &HoldLayout) -> Result<Vec<SessionInfo>, HoldError> {
    Err(HoldError::UnsupportedPlatform)
}

/// Stop a held session by name.
///
/// # Errors
///
/// Always returns [`HoldError::UnsupportedPlatform`] on non-Unix targets.
#[cfg(not(unix))]
pub fn stop_session(
    _layout: &HoldLayout,
    _name: &str,
    _wait_timeout: Duration,
) -> Result<(), HoldError> {
    Err(HoldError::UnsupportedPlatform)
}
