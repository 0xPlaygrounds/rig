//! Direct iroh transport for Native Rig.
//!
//! A host runs a [`Gateway`]: an iroh endpoint that admits only peers listed in
//! its [`AccessList`], lists the live owner sessions in a sessions directory,
//! launches new owners through a caller-supplied [`SessionLauncher`] restricted
//! to allowed projects, and bridges one bidirectional iroh stream per attach to
//! the session owner's Unix socket. The owner protocol stays opaque, except that
//! the first line of an attach (the client hello) has its `client` field
//! prefixed with the authenticated peer key, so no client chooses its own
//! namespace.
//!
//! A laptop uses [`LinkClient`], which reconnects lazily and never retries a
//! request on its own.
//!
//! Layout: `<sessions>/<id>.sock` (owner), `<sessions>/<id>.sock.desktop`
//! (desktop media, relayed at lower priority), `<link>/gateway.key` and
//! `<link>/allowed_peers`.

mod access;
mod cli;
mod client;
mod gateway;
mod wire;

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

pub use access::{AccessList, load_or_generate_secret, load_secret};
pub use cli::{cli, cli_with_launcher, cli_with_shutdown, default_dirs};
pub use client::{LinkClient, SessionStream};
pub use gateway::{Gateway, GatewayConfig, LaunchFuture, SessionLauncher};
pub use iroh::{EndpointAddr, PublicKey, SecretKey};
pub use wire::{Refusal, RefusalCode};

/// The ALPN of this protocol. Bump the suffix for incompatible changes.
pub const ALPN: &[u8] = b"rig/native-link/1";
/// Version carried in every request; a mismatch is refused with [`RefusalCode::Version`].
pub const PROTOCOL_VERSION: u64 = 1;

/// QUIC close code: the peer is not in the access list.
pub(crate) const CLOSE_UNAUTHORIZED: u32 = 1;
/// QUIC close code: the peer's access was revoked while connected.
pub(crate) const CLOSE_REVOKED: u32 = 2;
/// QUIC close code: the gateway is shutting down.
pub(crate) const CLOSE_SHUTDOWN: u32 = 3;
/// QUIC close code: client and gateway speak incompatible protocol versions.
pub(crate) const CLOSE_VERSION: u32 = 4;

/// A managed session's identity: `[A-Za-z0-9_-]{1,64}`, the stem of its owner socket.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct SessionId(String);

impl SessionId {
    pub fn new(id: impl Into<String>) -> Result<Self, LinkError> {
        let id = id.into();
        let valid = !id.is_empty()
            && id.len() <= 64
            && id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
        if valid {
            Ok(Self(id))
        } else {
            Err(LinkError::Usage(format!("invalid session id {id:?}")))
        }
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for SessionId {
    type Error = LinkError;
    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl From<SessionId> for String {
    fn from(value: SessionId) -> Self {
        value.0
    }
}

impl FromStr for SessionId {
    type Err = LinkError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::new(s)
    }
}

impl fmt::Display for SessionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// A peer's authenticated iroh identity, written as z-base-32.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PeerKey(pub PublicKey);

impl FromStr for PeerKey {
    type Err = LinkError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        PublicKey::from_z32(s)
            .map(Self)
            .map_err(|e| LinkError::Usage(format!("invalid peer key {s:?}: {e}")))
    }
}

impl fmt::Display for PeerKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0.to_z32())
    }
}

/// A live session the gateway can attach to.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionInfo {
    pub id: SessionId,
    /// Whether `<id>.sock.desktop` exists, so [`LinkClient::desktop`] may succeed.
    pub desktop: bool,
}

#[derive(Debug, thiserror::Error)]
pub enum LinkError {
    /// The gateway answered and refused.
    #[error("refused: {0}")]
    Refused(Refusal),
    /// The connection or stream failed; the outcome of an in-flight request is unknown.
    #[error("transport: {0}")]
    Transport(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    Usage(String),
}

impl LinkError {
    /// The refusal code, when the gateway refused.
    pub fn refusal(&self) -> Option<RefusalCode> {
        match self {
            Self::Refused(r) => Some(r.code),
            _ => None,
        }
    }
}
