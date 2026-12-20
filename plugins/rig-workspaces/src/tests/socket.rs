//! A bounded Unix socket peer for transport and workspace tests.

use std::io::{self, BufRead, BufReader};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use crate::protocol::services_dir;

pub(crate) const TIMEOUT: Duration = Duration::from_secs(3);

macro_rules! need_ok {
    ($expr:expr $(,)?) => {{
        let result = $expr;
        assert!(
            result.is_ok(),
            "{}: {:?}",
            stringify!($expr),
            result.as_ref().err()
        );
        let Ok(value) = result else { return };
        value
    }};
}

pub(crate) use need_ok;

pub(crate) struct TempHome(PathBuf);

impl TempHome {
    pub(crate) fn new(tag: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("rw-{tag}-{}-{id}", std::process::id()));
        let created = std::fs::create_dir(&path);
        assert!(created.is_ok(), "create {}: {created:?}", path.display());
        let home = Self(path);
        let services = std::fs::create_dir_all(services_dir(home.path()));
        assert!(services.is_ok(), "{services:?}");
        home
    }

    pub(crate) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempHome {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

// Drive the view when it owns connection setup, otherwise yield to the transport.
pub(crate) fn accept(
    mut progress: impl FnMut(),
    listener: &UnixListener,
) -> io::Result<UnixStream> {
    listener.set_nonblocking(true)?;
    let deadline = Instant::now() + TIMEOUT;
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                stream.set_nonblocking(false)?;
                stream.set_read_timeout(Some(TIMEOUT))?;
                stream.set_write_timeout(Some(TIMEOUT))?;
                return Ok(stream);
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                if Instant::now() >= deadline {
                    return Err(io::ErrorKind::TimedOut.into());
                }
                progress();
            }
            Err(e) => return Err(e),
        }
    }
}

pub(crate) fn request(
    progress: impl FnMut(),
    listener: &UnixListener,
    expected: serde_json::Value,
) -> io::Result<UnixStream> {
    let stream = accept(progress, listener)?;
    let mut line = String::new();
    BufReader::new(&stream).read_line(&mut line)?;
    if serde_json::from_str::<serde_json::Value>(&line)? != expected {
        return Err(io::Error::other(format!("expected {expected}, got {line}")));
    }
    Ok(stream)
}
