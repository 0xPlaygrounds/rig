//! PTY holder and terminal attach client for Rig workspaces.
//!
//! `rig-hold` runs a program inside a pseudo-terminal, keeps it alive when no
//! client is attached, and serves attach clients over a Unix domain socket at
//! `$RIG_HOME/hold/term-<name>.sock` using a simple binary frame
//! protocol.
//!
//! ```no_run
//! use rig_workspaces::hold::{HoldLayout, HolderConfig, start_detached};
//!
//! let layout = HoldLayout::from_env()?;
//! let config = HolderConfig::new("dev", "sh", Vec::new());
//! let mut holder = start_detached(&layout, &config, std::path::Path::new("/usr/bin/rig-hold"))?;
//! // Other work can run here while the session is active.
//! holder.wait()?;
//! # Ok::<(), rig_workspaces::hold::HoldError>(())
//! ```

pub mod attach;
pub mod cli;
pub mod detach;
pub mod holder;
pub mod paths;
#[cfg(unix)]
mod poll;
pub mod protocol;
mod pty;
pub mod state;

use std::io;

use thiserror::Error;

pub use attach::{AttachOutcome, attach};
pub use holder::{
    DEFAULT_BOUNCE_DELAY, DEFAULT_CLIENT_QUEUE_LIMIT, DEFAULT_STOP_GRACE, HolderConfig, run_holder,
    start_detached,
};
pub use paths::{
    HoldLayout, MAX_NAME_LEN, RIG_HOME_ENV, SOCKET_PREFIX, SOCKET_SUFFIX, parse_socket_name,
    resolve_rig_home, validate_name,
};
pub use protocol::{
    ClientFrame, FrameDecoder, MAX_FRAME_LEN, ProtocolError, ServerFrame, TAG_DATA, TAG_EXIT,
    TAG_RESIZE, encode_client_frame, encode_data_frame, encode_server_frame, read_server_frame,
    write_client_frame, write_server_frame,
};
pub use state::{DEFAULT_STOP_WAIT, SessionInfo, list_sessions, stop_session};

/// Errors returned by `rig-hold` operations.
#[derive(Debug, Error)]
pub enum HoldError {
    /// Session name did not match `[a-z0-9-]{1,59}`.
    #[error("invalid session name `{0}`: must match [a-z0-9-]{{1,59}}")]
    InvalidName(String),
    /// Neither `RIG_HOME` nor `HOME` was set in the environment.
    #[error("neither RIG_HOME nor HOME is set")]
    NoRigHome,
    /// A live holder is already serving this session name.
    #[error("session `{0}` is already held")]
    AlreadyHeld(String),
    /// No live session exists with this name.
    #[error("no held session named `{0}`")]
    NotFound(String),
    /// Detached holder failed before its socket became ready.
    #[error("holder startup failed: {0}")]
    StartupFailed(String),
    /// Wire protocol violation.
    #[error("protocol error: {0}")]
    Protocol(#[from] ProtocolError),
    /// Connection to the holder closed before an exit frame arrived.
    #[error("disconnected from holder")]
    Disconnected,
    /// Underlying I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    /// Operation requires a Unix platform.
    #[error("rig-hold requires a Unix platform")]
    UnsupportedPlatform,
}
