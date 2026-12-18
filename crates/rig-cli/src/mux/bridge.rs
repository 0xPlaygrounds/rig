//! The bytes between a client and a session's owner: what the client
//! writes goes to the owner's socket and what the owner writes goes to the
//! client, unread and unframed. The bridge ends with either side and takes
//! nothing down with it.

use std::io::{ErrorKind, Read, Write};
use std::net::Shutdown;
use std::os::unix::net::UnixStream;
use std::sync::mpsc;
use std::time::Duration;

/// How long the owner's last bytes are waited for once the client's input
/// ended.
pub(super) const DRAIN: Duration = Duration::from_secs(1);

/// Which side ended.
enum Done {
    /// The client's input, or the owner stopped taking it.
    Input,
    /// The owner's output, or the client stopped taking it.
    Owner(std::io::Result<()>),
}

/// Passes `input` to the owner at `stream` and the owner's bytes to
/// `output`, until the owner closes, or `input` ends and the owner's
/// output with it, waited for no longer than [`DRAIN`]. A side that went
/// away is an end, not an error.
///
/// # Errors
///
/// When the socket cannot be shared between the two directions, or reading
/// the owner or writing the client fails otherwise than by its going away.
pub(super) fn pass(
    stream: &UnixStream,
    mut input: impl Read + Send + 'static,
    mut output: impl Write + Send + 'static,
) -> std::io::Result<()> {
    let mut to_owner = stream.try_clone()?;
    let mut from_owner = stream.try_clone()?;
    let (done, ended) = mpsc::channel();
    let input_done = done.clone();
    std::thread::spawn(move || {
        // Whether the input ended or the owner refused it, the owner's
        // output decides how the bridge ends.
        copy(&mut input, &mut to_owner).ok();
        input_done.send(Done::Input).ok();
    });
    std::thread::spawn(move || {
        let copied = copy(&mut from_owner, &mut output);
        done.send(Done::Owner(copied)).ok();
    });
    let owner = match ended.recv() {
        Ok(Done::Owner(copied)) => copied,
        Ok(Done::Input) => {
            // The owner reads the end of the input and may still answer.
            stream.shutdown(Shutdown::Write).ok();
            match ended.recv_timeout(DRAIN) {
                Ok(Done::Owner(copied)) => copied,
                _ => Ok(()),
            }
        }
        Err(_) => Ok(()),
    };
    match owner {
        Err(gone)
            if matches!(
                gone.kind(),
                ErrorKind::BrokenPipe | ErrorKind::ConnectionReset | ErrorKind::ConnectionAborted
            ) =>
        {
            Ok(())
        }
        other => other,
    }
}

/// Writes everything `from` gives to `to` as it comes, until `from` ends.
fn copy(from: &mut impl Read, to: &mut impl Write) -> std::io::Result<()> {
    let mut buffer = vec![0_u8; 16 * 1024];
    loop {
        let read = match from.read(&mut buffer) {
            Ok(0) => return Ok(()),
            Ok(read) => read,
            Err(again) if again.kind() == ErrorKind::Interrupted => continue,
            Err(failure) => return Err(failure),
        };
        let Some(chunk) = buffer.get(..read) else {
            return Ok(());
        };
        to.write_all(chunk)?;
        to.flush()?;
    }
}
