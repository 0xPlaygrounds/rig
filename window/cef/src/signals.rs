//! Being told to end from outside, by a signal: the window closes as by hand.

use std::io::Read;
use std::os::fd::IntoRawFd;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicI32, Ordering};
use std::time::Duration;

/// Where the handler writes, as it may do little else.
static WAKE: AtomicI32 = AtomicI32::new(-1);

extern "C" fn heard(_signal: libc::c_int) {
    // SAFETY: `write` may be called in a handler, and the byte outlives the call.
    unsafe { libc::write(WAKE.load(Ordering::Relaxed), c"!".as_ptr().cast(), 1) };
}

/// Calls `close` once one of the signals that end a program arrives. A window that is still
/// there five seconds later ends all the same, and its mark in `profile` with it. Call it after
/// Chromium has started, which sets handlers of its own.
///
/// # Errors
///
/// When the system has no more files or threads to give.
pub fn on_end(profile: PathBuf, close: fn()) -> std::io::Result<()> {
    let (mut wakes, wake) = UnixStream::pair()?;
    std::thread::Builder::new()
        .name("signals".to_owned())
        .spawn(move || {
            if wakes.read_exact(&mut [0]).is_ok() {
                close();
                std::thread::sleep(Duration::from_secs(5));
                crate::lock::leave(&profile);
                // SAFETY: it ends this process at once and touches nothing of it.
                unsafe { libc::_exit(1) };
            }
        })?;
    WAKE.store(wake.into_raw_fd(), Ordering::Relaxed);
    for signal in [libc::SIGTERM, libc::SIGINT, libc::SIGHUP] {
        // SAFETY: `heard` only loads an atomic and writes a byte.
        unsafe { libc::signal(signal, heard as *const () as libc::sighandler_t) };
    }
    Ok(())
}
