//! Per-session ownership and the local-only control socket for `list` and `stop`.
//!
//! A stop request and its completion stay on the same connection, even across
//! a name reuse.

use std::time::Duration;

#[cfg(not(unix))]
use crate::hold::HoldError;
#[cfg(not(unix))]
use crate::hold::paths::HoldLayout;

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
    use std::os::unix::fs::{
        FileTypeExt as _, MetadataExt as _, OpenOptionsExt as _, PermissionsExt as _,
    };
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    use socket2::{Domain, SockAddr, Socket, Type};

    use crate::hold::HoldError;
    use crate::hold::paths::{HoldLayout, parse_socket_name};
    use crate::hold::poll::slot;

    use super::SessionInfo;

    const PROBE_TIMEOUT: Duration = Duration::from_millis(250);
    const STATUS: u8 = b'?';
    const INPUT: u8 = b'i';
    const WATCH: u8 = b'w';
    const STOP: u8 = b'!';
    const DONE: u8 = b'.';

    fn connect(path: &Path, timeout: Duration) -> io::Result<UnixStream> {
        crate::hold::paths::check_socket(path)?;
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

    impl Binding<File> {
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

        pub(crate) fn bind(
            &self,
            path: PathBuf,
            name: &str,
        ) -> Result<Binding<UnixListener>, HoldError> {
            self.reclaim(&path, name)?;
            let handle = UnixListener::bind(&path)?;
            let listener = Binding {
                handle,
                identity: identity(&path)?,
                path,
            };
            fs::set_permissions(&listener.path, fs::Permissions::from_mode(0o600))?;
            listener.handle.set_nonblocking(true)?;
            Ok(listener)
        }
    }

    #[derive(Default)]
    pub(crate) struct Control {
        pub(crate) input: bool,
        pending: Vec<UnixStream>,
        stopping: Vec<UnixStream>,
        window: Option<UnixStream>,
        view: Option<(UnixStream, bool)>,
        closed: bool,
        showing: Vec<UnixStream>,
    }

    impl Control {
        pub(crate) fn presence(&mut self, attached: bool) {
            if let Some((stream, was)) = &mut self.view
                && attached != *was
            {
                if stream.write_all(if attached { b"+" } else { b"-" }).is_ok() {
                    *was = attached;
                } else {
                    self.view = None;
                }
            }
        }

        pub(crate) fn poll(&self, listener: &Binding<UnixListener>, fds: &mut Vec<libc::pollfd>) {
            let incoming = std::iter::once(listener.handle.as_raw_fd());
            fds.extend(
                incoming
                    .chain(
                        self.pending
                            .iter()
                            .chain(&self.window)
                            .map(|s| s.as_raw_fd()),
                    )
                    .map(|fd| slot(Some(fd), true, false)),
            );
        }

        pub(crate) fn serve(
            &mut self,
            listener: &Binding<UnixListener>,
            leader: u32,
            stopping: bool,
            attached: bool,
            launcher: bool,
            desktop: Option<&str>,
        ) -> bool {
            // The window agent reports visibility on its own control connection.
            // Keep the last choice across a reload, even when no agent is connected.
            if let Some(mut view) = self.window.take() {
                loop {
                    let mut reply = [0];
                    match view.read(&mut reply) {
                        Ok(1) if reply == *b"-" => self.closed = true,
                        Ok(1) if reply == *b"+" => {
                            self.closed = false;
                            for mut client in self.showing.drain(..) {
                                let _ = client.write_all(&[DONE]);
                            }
                        }
                        Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                            self.window = Some(view);
                            break;
                        }
                        _ => break,
                    }
                }
            }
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
                    Ok(1) if command == [WATCH] => {
                        let flags = u8::from(stopping)
                            | (u8::from(desktop.is_some()) << 1)
                            | (u8::from(self.input) << 2);
                        let mut reply = leader.to_le_bytes().to_vec();
                        reply.push(flags);
                        if let Some(display) = desktop {
                            let Ok(len) = u16::try_from(display.len()) else {
                                continue;
                            };
                            reply.extend(len.to_le_bytes());
                            reply.extend(display.as_bytes());
                        }
                        if stream.write_all(&reply).is_ok() {
                            self.pending.push(stream);
                        }
                    }
                    Ok(1) if launcher && desktop.is_none() && command == *b"V" => {
                        self.view = Some((stream, !attached));
                        self.presence(attached);
                    }
                    Ok(1) if desktop.is_some() && command == *b"W" => {
                        let hidden = self.closed && self.showing.is_empty();
                        if stream.write_all(&[u8::from(hidden)]).is_ok() {
                            if !self.showing.is_empty() {
                                let _ = stream.write_all(b"S");
                            }
                            self.window = Some(stream);
                        }
                    }
                    Ok(1) if desktop.is_some() && !stopping && command == *b"S" => {
                        if self.showing.is_empty()
                            && let Some(view) = &mut self.window
                        {
                            let _ = view.write_all(b"S");
                        }
                        self.showing.push(stream);
                    }
                    Ok(1) if launcher && !stopping && command == [INPUT] => {
                        self.input = true;
                        let _ = stream.write_all(&[DONE]);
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

    /// A control connection to one holder, even if its name is reused.
    pub struct Held {
        stream: UnixStream,
        /// The program on the PTY. For finding its run directory, not signaling it.
        pub leader: u32,
        /// Whether the holder was winding down when contacted.
        pub stopping: bool,
        /// Whether this holder already forwards terminal input, including across reloads.
        pub input_enabled: bool,
        /// Where the resident window runs, or `None` for a terminal.
        pub desktop: Option<String>,
    }

    impl Held {
        /// Contact the holder. `None` means its name is free.
        ///
        /// # Errors
        /// Returns an error for an invalid name or an unresponsive holder.
        pub fn contact(layout: &HoldLayout, name: &str) -> Result<Option<Self>, HoldError> {
            let mut stream = match connect(&layout.control_path(name)?, PROBE_TIMEOUT) {
                Ok(stream) => stream,
                Err(err)
                    if matches!(
                        err.kind(),
                        io::ErrorKind::NotFound | io::ErrorKind::ConnectionRefused
                    ) =>
                {
                    if layout.lock_path(name)?.try_exists()? {
                        Binding::acquire(layout, name)?;
                    }
                    return Ok(None);
                }
                Err(err) => return Err(err.into()),
            };
            stream.write_all(&[WATCH])?;
            let mut leader = [0; 4];
            let mut flags = [0];
            stream.read_exact(&mut leader)?;
            stream.read_exact(&mut flags)?;
            let [flags] = flags;
            let desktop = if flags & 2 != 0 {
                let mut len = [0; 2];
                stream.read_exact(&mut len)?;
                let mut display = vec![0; usize::from(u16::from_le_bytes(len))];
                stream.read_exact(&mut display)?;
                Some(String::from_utf8_lossy(&display).into_owned())
            } else {
                None
            };
            Ok(Some(Self {
                stream,
                leader: u32::from_le_bytes(leader),
                stopping: flags & 1 != 0,
                input_enabled: flags & 4 != 0,
                desktop,
            }))
        }

        /// Ask this instance to show its primary window and wait for confirmation.
        ///
        /// # Errors
        /// Fails if the holder disconnects or does not answer before the timeout.
        pub fn show(mut self, timeout: Duration) -> Result<(), HoldError> {
            self.stream.set_read_timeout(Some(timeout))?;
            self.stream.write_all(b"S")?;
            let mut answer = [0];
            self.stream.read_exact(&mut answer)?;
            if answer != [DONE] {
                return Err(HoldError::Disconnected);
            }
            Ok(())
        }

        /// Give the window agent a wake channel across which it reports closing.
        ///
        /// # Errors
        /// Refuses a different launcher or a holder that is stopping.
        pub fn window(mut self) -> Result<UnixStream, HoldError> {
            if self.leader != std::process::id() || self.stopping {
                return Err(HoldError::Disconnected);
            }
            self.stream.write_all(b"W")?;
            self.stream.set_read_timeout(None)?;
            Ok(self.stream)
        }

        /// Enable input after the launcher or its starter observed readiness.
        /// `leader` is the launcher PID from the start handshake.
        ///
        /// # Errors
        /// Returns an error on a different launcher or a broken control connection.
        pub fn enable_input(mut self, leader: u32) -> Result<(), HoldError> {
            if self.leader != leader || self.stopping || self.desktop.is_some() {
                return Err(HoldError::Disconnected);
            }
            self.stream.write_all(&[INPUT])?;
            let mut answer = [0];
            self.stream.read_exact(&mut answer)?;
            if answer != [DONE] {
                return Err(HoldError::Disconnected);
            }
            Ok(())
        }

        /// Ask only this holder to stop and wait for its name to be released.
        ///
        /// # Errors
        /// Fails if it disconnected or did not acknowledge within `timeout`.
        pub fn stop(self, timeout: Duration) -> Result<(), HoldError> {
            self.stream.set_read_timeout(Some(timeout))?;
            request_stop(self.stream)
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
    /// Returns [`HoldError::Io`] if the hold directory exists but cannot be read.
    pub fn list_sessions(layout: &HoldLayout) -> Result<Vec<SessionInfo>, HoldError> {
        let entries = match fs::read_dir(layout.hold_dir()) {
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
        let stream = match connect(&control, wait_timeout) {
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
                let lock = Binding::acquire(layout, name)?;
                let reclaimed = lock.reclaim(&control, name)? | lock.reclaim(&terminal, name)?;
                return if reclaimed {
                    Ok(())
                } else {
                    Err(HoldError::NotFound(name.to_owned()))
                };
            }
            Err(err) => return Err(err.into()),
        };
        request_stop(stream)
    }

    fn request_stop(mut stream: UnixStream) -> Result<(), HoldError> {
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
pub(crate) use unix::{Binding, Control};
#[cfg(unix)]
pub use unix::{Held, list_sessions, stop_session};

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
