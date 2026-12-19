//! The in-memory handoff of a native window across a reload: bytes the
//! window's agent sends its launcher before it exits to reload, which the
//! launcher keeps in its own memory alone and offers the next agent it
//! starts. Never a file, a variable's value or an argument: the bytes
//! travel over a Unix socket in the launcher's [`RunDir`], which only a
//! launcher running a native window ([`Keeper`]) listens on.
//!
//! The next agent takes the bytes ([`receive`]) and says it is ready only
//! once it applied them: being ready is accepting them, and the launcher
//! then forgets them. A new build that stops before it is ready is rolled
//! back to the previous one, which is offered the same bytes. A start told
//! to expect a handoff ([`expected`]) fails closed: [`receive`] is an error
//! when the bytes cannot be had, never a fresh start.
//!
//! ```no_run
//! # fn main() -> std::io::Result<()> {
//! use rig_harness_protocol::handoff;
//!
//! // Starting: apply what the last window left, before saying ready.
//! if let Some(bytes) = handoff::receive()? {
//!     # drop(bytes);
//! }
//! // Reloading: hand over first; reload only once the launcher holds it.
//! handoff::send(b"window state")?;
//! # Ok(())
//! # }
//! ```

use std::io::{self, Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use crate::{RunDir, env, fs};

/// The most bytes one handoff holds.
pub const MAX_BYTES: usize = 8 << 20;

/// The name of the socket in the run directory.
pub(crate) const SOCKET: &str = "handoff";

/// The version of the exchange over the socket, the first byte of each
/// request.
const VERSION: u8 = 1;
/// A request to keep the bytes that follow.
const SEND: u8 = b'S';
/// A request for the bytes offered.
const RECEIVE: u8 = b'R';
/// The answer: done, or the bytes follow.
const OK: u8 = 0;
/// The answer to a receive when nothing is offered.
const NONE: u8 = 1;
/// The answer to a request the launcher does not take.
const REFUSED: u8 = 2;

/// How long either side waits on the other's bytes.
const IO_WAIT: Duration = Duration::from_secs(5);

/// Whether the launcher told this agent that it holds a handoff for it
/// ([`env::HANDOFF`]).
pub fn expected() -> bool {
    std::env::var_os(env::HANDOFF).is_some_and(|value| value == "1")
}

/// Hands `bytes` to the launcher, which keeps them for the agent it starts
/// next when this one ends with a reload or switch; a later send replaces
/// them. Returns once the launcher holds them.
///
/// # Errors
///
/// When there are more than [`MAX_BYTES`], when this agent has no launcher
/// that keeps a handoff, or when the launcher refused or did not answer:
/// then reloading would lose them.
pub fn send(bytes: &[u8]) -> io::Result<()> {
    send_to(&from_env()?, bytes)
}

/// The bytes the previous agent handed over, when the launcher said it
/// holds some ([`expected`]); else `None`, without asking. They stay with
/// the launcher until this agent says it is ready.
///
/// # Errors
///
/// When a handoff is expected but cannot be had: the launcher cannot be
/// reached or holds none.
pub fn receive() -> io::Result<Option<Vec<u8>>> {
    if !expected() {
        return Ok(None);
    }
    match receive_from(&from_env()?)? {
        Some(bytes) => Ok(Some(bytes)),
        None => Err(io::Error::new(
            io::ErrorKind::NotFound,
            "the launcher said it holds a handoff, but has none",
        )),
    }
}

/// [`send`] to the launcher of `run`.
///
/// # Errors
///
/// As [`send`].
pub fn send_to(run: &RunDir, bytes: &[u8]) -> io::Result<()> {
    if bytes.len() > MAX_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "a handoff holds at most {MAX_BYTES} bytes, not {}",
                bytes.len()
            ),
        ));
    }
    let length = u32::try_from(bytes.len()).map_err(io::Error::other)?;
    let mut stream = connect(run)?;
    stream.write_all(&[VERSION, SEND])?;
    stream.write_all(&length.to_be_bytes())?;
    stream.write_all(bytes)?;
    match answer(&mut stream)? {
        OK => Ok(()),
        _ => Err(refused()),
    }
}

/// What the launcher of `run` offers, asked whether or not a handoff is
/// [`expected`].
///
/// # Errors
///
/// When the launcher cannot be reached, refused or answered wrongly.
pub fn receive_from(run: &RunDir) -> io::Result<Option<Vec<u8>>> {
    let mut stream = connect(run)?;
    stream.write_all(&[VERSION, RECEIVE])?;
    match answer(&mut stream)? {
        NONE => Ok(None),
        OK => read_bytes(&mut stream).map(Some),
        _ => Err(refused()),
    }
}

/// The run directory the launcher named.
fn from_env() -> io::Result<RunDir> {
    RunDir::from_env().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::NotFound,
            "no launcher keeps a handoff for this agent",
        )
    })
}

fn connect(run: &RunDir) -> io::Result<UnixStream> {
    let path = run.path().join(SOCKET);
    let stream = UnixStream::connect(&path).map_err(fs::named("connect to", &path))?;
    stream.set_read_timeout(Some(IO_WAIT))?;
    stream.set_write_timeout(Some(IO_WAIT))?;
    Ok(stream)
}

fn answer(stream: &mut UnixStream) -> io::Result<u8> {
    let mut status = [0; 1];
    stream.read_exact(&mut status)?;
    let [status] = status;
    Ok(status)
}

fn refused() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "the launcher refused the handoff",
    )
}

/// A length, then that many bytes, at most [`MAX_BYTES`].
fn read_bytes(stream: &mut UnixStream) -> io::Result<Vec<u8>> {
    let mut length = [0; 4];
    stream.read_exact(&mut length)?;
    let length = usize::try_from(u32::from_be_bytes(length)).map_err(io::Error::other)?;
    if length > MAX_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("a handoff of {length} bytes is over {MAX_BYTES}"),
        ));
    }
    let mut bytes = vec![0; length];
    stream.read_exact(&mut bytes)?;
    Ok(bytes)
}

/// What a [`Keeper`] holds.
#[derive(Debug, Default)]
struct Held {
    /// What the agent running now is offered.
    offer: Option<Vec<u8>>,
    /// What the agent running now sent, for the next.
    sent: Option<Vec<u8>>,
}

/// The launcher's side: listens on its run directory's socket while it
/// lives and holds the bytes, in memory only. The launcher tells it what
/// each agent did, and it moves the bytes as the handoff's rules say.
/// Dropping it stops listening, removes the socket and forgets the bytes.
#[derive(Debug)]
pub struct Keeper {
    held: Arc<Mutex<Held>>,
    closed: Arc<AtomicBool>,
    socket: PathBuf,
}

impl Keeper {
    /// Listens on `run`'s socket, replacing one an earlier launcher of the
    /// same process id left, readable by its owner alone.
    ///
    /// # Errors
    ///
    /// When the socket cannot be made or the thread that answers on it
    /// cannot be started.
    pub fn listen(run: &RunDir) -> io::Result<Self> {
        let socket = run.path().join(SOCKET);
        fs::optional(fs::remove_file(&socket))?;
        let listener = UnixListener::bind(&socket).map_err(fs::named("listen on", &socket))?;
        fs::set_permissions(&socket, std::fs::Permissions::from_mode(0o600))?;
        let held = Arc::new(Mutex::new(Held::default()));
        let closed = Arc::new(AtomicBool::new(false));
        let (served, stop) = (Arc::clone(&held), Arc::clone(&closed));
        std::thread::Builder::new()
            .name("rig-handoff".to_owned())
            .spawn(move || {
                for stream in listener.incoming() {
                    if stop.load(Ordering::Acquire) {
                        break;
                    }
                    if let Ok(stream) = stream {
                        serve(stream, &served).ok();
                    }
                }
            })?;
        Ok(Self {
            held,
            closed,
            socket,
        })
    }

    /// Whether the next agent is offered a handoff, so it is told to
    /// expect one ([`env::HANDOFF`]).
    pub fn offers(&self) -> bool {
        self.held().offer.is_some()
    }

    /// Whether the agent running now sent a handoff.
    pub fn sent(&self) -> bool {
        self.held().sent.is_some()
    }

    /// An agent starts: it has sent nothing yet.
    pub fn starting(&self) {
        self.held().sent = None;
    }

    /// The agent said it is ready, so it accepted what it was offered.
    pub fn accepted(&self) {
        self.held().offer = None;
    }

    /// The launcher starts the next agent after a reload or switch: what
    /// this one sent is offered to it. One that sent nothing leaves the
    /// offer it did not accept, if any.
    pub fn restarting(&self) {
        let mut held = self.held();
        if let Some(sent) = held.sent.take() {
            held.offer = Some(sent);
        }
    }

    /// A trial that stopped before it was ready is rolled back: the
    /// previous build is offered what the trial was, not what it sent.
    pub fn rolling_back(&self) {
        self.held().sent = None;
    }

    /// The launcher's runs end, or go on in another launcher: the bytes
    /// are forgotten.
    pub fn forget(&self) {
        *self.held() = Held::default();
    }

    fn held(&self) -> MutexGuard<'_, Held> {
        self.held.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Drop for Keeper {
    fn drop(&mut self) {
        self.forget();
        self.closed.store(true, Ordering::Release);
        // Wakes the thread from its wait for a connection, so it sees it
        // is closed and drops the listener.
        UnixStream::connect(&self.socket).ok();
        fs::remove_file(&self.socket).ok();
    }
}

/// Answers one request on `stream`.
fn serve(mut stream: UnixStream, held: &Mutex<Held>) -> io::Result<()> {
    stream.set_read_timeout(Some(IO_WAIT))?;
    stream.set_write_timeout(Some(IO_WAIT))?;
    let mut request = [0; 2];
    stream.read_exact(&mut request)?;
    let lock = move || held.lock().unwrap_or_else(PoisonError::into_inner);
    match request {
        [VERSION, SEND] => {
            let bytes = read_bytes(&mut stream);
            let Ok(bytes) = bytes else {
                return stream.write_all(&[REFUSED]);
            };
            lock().sent = Some(bytes);
            stream.write_all(&[OK])
        }
        [VERSION, RECEIVE] => {
            let offer = lock().offer.clone();
            match offer {
                None => stream.write_all(&[NONE]),
                Some(bytes) => {
                    let length = u32::try_from(bytes.len()).map_err(io::Error::other)?;
                    stream.write_all(&[OK])?;
                    stream.write_all(&length.to_be_bytes())?;
                    stream.write_all(&bytes)
                }
            }
        }
        _ => stream.write_all(&[REFUSED]),
    }
}

#[cfg(test)]
mod tests;
