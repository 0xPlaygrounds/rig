//! Fixed poll slots: disabling a descriptor never shifts a later slot.

use std::collections::VecDeque;
use std::io::{self, BufRead};
use std::os::fd::RawFd;
use std::time::Duration;

/// `None` ignores even hangups. A present fd with no interests still reports them.
pub(crate) fn slot(fd: Option<RawFd>, read: bool, write: bool) -> libc::pollfd {
    let mut events = 0;
    if read {
        events |= libc::POLLIN;
    }
    if write {
        events |= libc::POLLOUT;
    }
    // Darwin registers no kqueue filter for events=0. POLLPRI watches
    // paused Unix sockets for hangup without requesting ordinary data.
    #[cfg(target_vendor = "apple")]
    if fd.is_some() && events == 0 {
        events = libc::POLLPRI;
    }
    libc::pollfd {
        fd: fd.unwrap_or(-1),
        events,
        revents: 0,
    }
}

/// On interruption restart the outer loop so it recomputes the remaining timeout.
pub(crate) fn wait(fds: &mut [libc::pollfd], timeout: Option<Duration>) -> io::Result<bool> {
    let ms = timeout.map_or(-1, |d| {
        if d.is_zero() {
            return 0;
        }
        libc::c_int::try_from(d.as_millis().max(1)).unwrap_or(libc::c_int::MAX)
    });
    let n = libc::nfds_t::try_from(fds.len()).map_err(io::Error::other)?;
    // SAFETY: the mutable slice covers exactly n initialized descriptors.
    if unsafe { libc::poll(fds.as_mut_ptr(), n, ms) } == -1 {
        let err = io::Error::last_os_error();
        if err.kind() != io::ErrorKind::Interrupted {
            return Err(err);
        }
        return Ok(false);
    }
    Ok(true)
}

pub(crate) fn flush(
    queue: &mut VecDeque<u8>,
    mut write: impl FnMut(&[u8]) -> io::Result<usize>,
) -> io::Result<()> {
    while !queue.is_empty() {
        match write(queue.fill_buf()?) {
            Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
            Ok(n) => queue.consume(n),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
            Err(err) => return Err(err),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
