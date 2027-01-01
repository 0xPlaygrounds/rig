//! How `rig node` speaks with the Rig that holds this machine's links to the
//! others: over a socket in [`Home::node`], one request for each connection.
//! Either side only needs blocking reads and writes.
//!
//! ```no_run
//! use rig_harness_protocol::{Home, node::{Line, Kind}};
//!
//! let mut line = Line::connect(&Home::from_env())?;
//! line.say(Kind::Ask, "status")?;
//! println!("{}", line.hear()?.1);
//! # Ok::<(), std::io::Error>(())
//! ```

use std::io::{Error, ErrorKind, Read, Result, Write};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::time::Duration;

use crate::Home;

/// The name `rig node` holds its Rig under.
pub const HELD: &str = "node";
/// The option that tells a Rig that it is held, and by which start.
pub const HELD_FLAG: &str = "held";

/// The most bytes of one message.
const LONGEST: usize = 64 * 1024;
/// How long a person has for an answer, and a pairing in all.
const PATIENCE: Duration = Duration::from_secs(15 * 60);

/// What a message is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    /// The request: `status`, `held`, `invite`, `pair`, `open`, `open built-in`
    /// or `unpair NAME`.
    /// `held` is answered with the start that holds the Rig and how many agents
    /// work, and fails for a Rig that is not held.
    Ask,
    /// To be shown.
    Say,
    /// The person is asked for a line that is not echoed.
    Secret,
    /// The person is asked a question. Anything but `y` is a no.
    Confirm,
    /// What the person answered.
    Answer,
    /// The last one: it is done.
    Done,
    /// The last one: it is not, and why.
    Failed,
}

/// All of them, for the first byte of a message.
const KINDS: [Kind; 7] = [
    Kind::Ask,
    Kind::Say,
    Kind::Secret,
    Kind::Confirm,
    Kind::Answer,
    Kind::Done,
    Kind::Failed,
];

impl Home {
    /// The private directory of this machine's identity, of who is paired with
    /// it, and of the socket.
    pub fn node(&self) -> PathBuf {
        self.root().join("node")
    }

    /// The socket of the Rig that holds the links.
    pub fn node_socket(&self) -> PathBuf {
        self.node().join("control.sock")
    }
}

/// One connection, from either side.
pub struct Line(UnixStream);

impl Line {
    /// Reaches the Rig that holds the links of `home`.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::NotFound`] or [`ErrorKind::ConnectionRefused`] when none
    /// does.
    pub fn connect(home: &Home) -> Result<Self> {
        Self::new(UnixStream::connect(home.node_socket())?)
    }

    /// The side of `stream` that a listener accepted.
    ///
    /// # Errors
    ///
    /// When its time limit cannot be set.
    pub fn new(stream: UnixStream) -> Result<Self> {
        stream.set_read_timeout(Some(PATIENCE))?;
        stream.set_write_timeout(Some(PATIENCE))?;
        Ok(Self(stream))
    }

    /// Sends one message.
    ///
    /// # Errors
    ///
    /// When it is too long, or the other side is gone.
    pub fn say(&mut self, kind: Kind, text: &str) -> Result<()> {
        let size = u32::try_from(text.len()).ok();
        let size = size.filter(|_| text.len() <= LONGEST);
        let size = size.ok_or_else(|| Error::new(ErrorKind::InvalidInput, "too long"))?;
        let mut message = vec![kind as u8];
        message.extend(size.to_be_bytes());
        message.extend(text.as_bytes());
        self.0.write_all(&message)
    }

    /// Waits for one message.
    ///
    /// # Errors
    ///
    /// When the other side is gone or silent, or says what is none.
    pub fn hear(&mut self) -> Result<(Kind, String)> {
        let broken = || Error::new(ErrorKind::InvalidData, "not understood");
        let mut tag = [0];
        self.0.read_exact(&mut tag)?;
        let mut kinds = KINDS.into_iter();
        let kind = kinds.find(|kind| [*kind as u8] == tag);
        let kind = kind.ok_or_else(broken)?;
        let mut size = [0; 4];
        self.0.read_exact(&mut size)?;
        let size = usize::try_from(u32::from_be_bytes(size)).map_err(|_| broken())?;
        if size > LONGEST {
            return Err(broken());
        }
        let mut text = vec![0; size];
        self.0.read_exact(&mut text)?;
        let text = String::from_utf8(text).map_err(|_| broken())?;
        Ok((kind, text))
    }
}

#[cfg(test)]
mod tests;
