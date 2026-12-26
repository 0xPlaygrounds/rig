//! Bounded waits for real CLI children, including failure before connection.

use std::io::{self, Read};
use std::os::fd::AsFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::process::{Child, ExitStatus};
use std::thread;
use std::time::{Duration, Instant};

pub struct Process(pub Child);

impl Drop for Process {
    fn drop(&mut self) {
        if !matches!(self.0.try_wait(), Ok(Some(_))) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
}

impl Process {
    pub fn accept(&mut self, listener: UnixListener, timeout: Duration) -> io::Result<UnixStream> {
        listener.set_nonblocking(true)?;
        until(timeout, || match listener.accept() {
            Ok((peer, _)) => {
                peer.set_nonblocking(false)?;
                peer.set_read_timeout(Some(timeout))?;
                peer.set_write_timeout(Some(timeout))?;
                Ok(Some(peer))
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => match self.0.try_wait()? {
                Some(status) => Err(io::Error::other(format!(
                    "attach exited before connecting: {status}"
                ))),
                None => Ok(None),
            },
            Err(e) if e.kind() == io::ErrorKind::Interrupted => Ok(None),
            Err(e) => Err(e),
        })
    }

    pub fn wait(&mut self, timeout: Duration) -> io::Result<ExitStatus> {
        until(timeout, || self.0.try_wait())
    }
}

pub fn until<T>(
    timeout: Duration,
    mut probe: impl FnMut() -> io::Result<Option<T>>,
) -> io::Result<T> {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Some(value) = probe()? {
            return Ok(value);
        }
        thread::sleep(Duration::from_millis(5));
    }
    Err(io::ErrorKind::TimedOut.into())
}

// Read at most one chunk per probe so even continuous output cannot hide a deadline.
pub fn drain(pipe: &mut (impl Read + AsFd), bytes: &mut Vec<u8>) -> io::Result<bool> {
    use rustix::fs::{OFlags, fcntl_getfl, fcntl_setfl};
    fcntl_setfl(&*pipe, fcntl_getfl(&*pipe)? | OFlags::NONBLOCK)?;
    let mut buf = [0; 64 * 1024];
    match pipe.read(&mut buf) {
        Ok(0) => Ok(true),
        Ok(n) => {
            bytes.extend_from_slice(buf.get(..n).unwrap_or_default());
            Ok(false)
        }
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
            ) =>
        {
            Ok(false)
        }
        Err(e) => Err(e),
    }
}
