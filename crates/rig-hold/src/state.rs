//! Per-session ownership and the local-only control socket for `list` and `stop`.
//!
//! The control socket is outside the forwarded services directory. A stop request
//! and its completion stay on the same connection, even across a name reuse.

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

/// Default timeout for a stop request, including the held program's grace period.
pub const DEFAULT_STOP_WAIT: Duration = Duration::from_secs(5);

#[cfg(unix)]
mod unix {
    use std::fs::{self, File, TryLockError};
    use std::io::{self, Read as _, Write as _};
    use std::os::fd::{AsRawFd as _, OwnedFd};
    use std::os::unix::fs::{FileTypeExt as _, MetadataExt as _, OpenOptionsExt as _};
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    use socket2::{Domain, SockAddr, Socket, Type};

    use crate::HoldError;
    use crate::paths::{HoldLayout, parse_socket_name, set_private_file_mode};

    use super::SessionInfo;

    const PROBE_TIMEOUT: Duration = Duration::from_millis(250);
    const STATUS: u8 = b'?';
    const STOP: u8 = b'!';
    const DONE: u8 = b'.';

    fn connect(path: &Path, timeout: Duration) -> io::Result<UnixStream> {
        let socket = Socket::new(Domain::UNIX, Type::STREAM, None)?;
        socket.connect_timeout(&SockAddr::unix(path)?, timeout)?;
        socket.set_read_timeout(Some(timeout))?;
        socket.set_write_timeout(Some(timeout))?;
        Ok(UnixStream::from(OwnedFd::from(socket)))
    }

    /// A path owned by this open lock or listener. The name lock serializes
    /// cleanup. Check identity too, in case a path was replaced out of band.
    pub(crate) struct Binding<T> {
        pub(crate) handle: T,
        path: PathBuf,
        identity: (u64, u64),
    }

    fn identity(path: &Path) -> io::Result<(u64, u64)> {
        let meta = fs::symlink_metadata(path)?;
        Ok((meta.dev(), meta.ino()))
    }

    impl<T> Drop for Binding<T> {
        fn drop(&mut self) {
            if identity(&self.path).ok() == Some(self.identity) {
                let _ = fs::remove_file(&self.path);
            }
        }
    }

    pub(crate) type LockGuard = Binding<File>;
    type Listener = Binding<UnixListener>;

    impl LockGuard {
        pub(crate) fn acquire(layout: &HoldLayout, name: &str) -> Result<Self, HoldError> {
            let path = layout.lock_path(name)?;
            loop {
                let file = File::options()
                    .create(true)
                    .truncate(false)
                    .read(true)
                    .write(true)
                    .mode(0o600)
                    .custom_flags(libc::O_NOFOLLOW)
                    .open(&path)?;
                match file.try_lock() {
                    Ok(()) => {}
                    Err(TryLockError::WouldBlock) => {
                        return Err(HoldError::AlreadyHeld(name.to_owned()));
                    }
                    Err(TryLockError::Error(err)) => return Err(err.into()),
                }
                // A holder may have unlinked the old inode between open and lock.
                let current = match identity(&path) {
                    Ok(meta) => meta,
                    Err(err) if err.kind() == io::ErrorKind::NotFound => continue,
                    Err(err) => return Err(err.into()),
                };
                let locked = file.metadata()?;
                if (locked.dev(), locked.ino()) == current {
                    return Ok(Self {
                        handle: file,
                        path,
                        identity: current,
                    });
                }
            }
        }

        fn reclaim(&self, path: &Path, name: &str) -> Result<bool, HoldError> {
            match connect(path, PROBE_TIMEOUT) {
                Ok(_) => return Err(HoldError::AlreadyHeld(name.to_owned())),
                Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(false),
                Err(err) if err.kind() == io::ErrorKind::ConnectionRefused => {}
                Err(err) => return Err(err.into()),
            }
            if !fs::symlink_metadata(path)?.file_type().is_socket() {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    path.display().to_string(),
                )
                .into());
            }
            fs::remove_file(path)?;
            Ok(true)
        }

        pub(crate) fn bind(&self, path: PathBuf, name: &str) -> Result<Listener, HoldError> {
            self.reclaim(&path, name)?;
            let handle = UnixListener::bind(&path)?;
            let listener = Listener {
                handle,
                identity: identity(&path)?,
                path,
            };
            set_private_file_mode(&listener.path)?;
            listener.handle.set_nonblocking(true)?;
            Ok(listener)
        }
    }

    #[derive(Default)]
    pub(crate) struct Control {
        pending: Vec<UnixStream>,
        stopping: Vec<UnixStream>,
    }

    impl Control {
        pub(crate) fn poll(&self, listener: &Listener, fds: &mut Vec<libc::pollfd>) {
            let incoming = std::iter::once(listener.handle.as_raw_fd());
            fds.extend(
                incoming
                    .chain(self.pending.iter().map(|s| s.as_raw_fd()))
                    .map(|fd| libc::pollfd {
                        fd,
                        events: libc::POLLIN,
                        revents: 0,
                    }),
            );
        }

        pub(crate) fn serve(&mut self, listener: &Listener, attached: bool) -> bool {
            if let Ok((stream, _)) = listener.handle.accept()
                && stream.set_nonblocking(true).is_ok()
            {
                self.pending.push(stream);
            }
            for i in (0..self.pending.len()).rev() {
                let mut stream = self.pending.swap_remove(i);
                let mut command = [0];
                match stream.read(&mut command) {
                    Ok(1) if command == [STATUS] => {
                        let _ = stream.write_all(&std::process::id().to_le_bytes());
                        let _ = stream.write_all(&[u8::from(attached)]);
                    }
                    Ok(1) if command == [STOP] => self.stopping.push(stream),
                    Err(err)
                        if matches!(
                            err.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                        ) =>
                    {
                        self.pending.push(stream)
                    }
                    _ => {}
                }
            }
            !self.stopping.is_empty()
        }

        pub(crate) fn finish(self) {
            for mut stream in self.stopping {
                let _ = stream.write_all(&[DONE]);
            }
        }
    }

    fn query(layout: &HoldLayout, name: &str) -> Result<SessionInfo, HoldError> {
        let mut stream = connect(&layout.control_path(name)?, PROBE_TIMEOUT)?;
        stream.write_all(&[STATUS])?;
        let mut pid = [0; 4];
        let mut attached = [0];
        stream.read_exact(&mut pid)?;
        stream.read_exact(&mut attached)?;
        Ok(SessionInfo {
            name: name.to_owned(),
            pid: u32::from_le_bytes(pid),
            attached: attached == [1],
        })
    }

    /// List responsive held sessions in `layout`, sorted by name.
    ///
    /// # Errors
    ///
    /// Returns [`HoldError::Io`] if the services directory exists but cannot be read.
    pub fn list_sessions(layout: &HoldLayout) -> Result<Vec<SessionInfo>, HoldError> {
        let entries = match fs::read_dir(layout.services_dir()) {
            Ok(entries) => entries,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(err) => return Err(err.into()),
        };
        let mut sessions: Vec<_> = entries
            .flatten()
            .filter_map(|entry| {
                let file = entry.file_name();
                let name = parse_socket_name(file.to_str()?)?;
                query(layout, name).ok()
            })
            .collect();
        sessions.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(sessions)
    }

    /// Ask the current holder to stop and wait for it to release the session name.
    ///
    /// # Errors
    ///
    /// Returns [`HoldError::InvalidName`] for invalid names, [`HoldError::NotFound`]
    /// for missing sessions, [`HoldError::AlreadyHeld`] if the holder has no control
    /// socket, or [`HoldError::Io`] if the request times out or fails.
    pub fn stop_session(
        layout: &HoldLayout,
        name: &str,
        wait_timeout: Duration,
    ) -> Result<(), HoldError> {
        let control = layout.control_path(name)?;
        let mut stream = match connect(&control, wait_timeout) {
            Ok(stream) => stream,
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::ConnectionRefused
                ) =>
            {
                let terminal = layout.socket_path(name)?;
                if !terminal.try_exists()? && !control.try_exists()? {
                    return Err(HoldError::NotFound(name.to_owned()));
                }
                layout.ensure_dirs()?;
                let lock = LockGuard::acquire(layout, name)?;
                let reclaimed = lock.reclaim(&control, name)? | lock.reclaim(&terminal, name)?;
                return if reclaimed {
                    Ok(())
                } else {
                    Err(HoldError::NotFound(name.to_owned()))
                };
            }
            Err(err) => return Err(err.into()),
        };
        stream.write_all(&[STOP])?;
        let mut reply = [0];
        stream.read_exact(&mut reply)?;
        if reply != [DONE] {
            return Err(HoldError::Disconnected);
        }
        Ok(())
    }
}

#[cfg(unix)]
pub(crate) use unix::{Control, LockGuard};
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
