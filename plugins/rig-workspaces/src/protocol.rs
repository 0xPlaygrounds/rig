//! Wire framing and target parsing for held terminals and the link daemon
//! control socket.
//!
//! A held terminal is addressed either locally (`NAME` ->
//! `$RIG_HOME/link/services/term-NAME.sock`) or through a remote peer
//! (`PEER:NAME` -> `$RIG_HOME/link/control.sock` with a JSON `open` line).
//! Once open, both use the same binary frame format: client input (`0x00`),
//! client resize (`0x01`), holder output (`0x00`), and holder exit (`0x02`).

use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

pub use rig_hold::paths::{
    SOCKET_PREFIX as SERVICE_PREFIX, SOCKET_SUFFIX, parse_socket_name as parse_local_socket_name,
};
pub use rig_hold::protocol::{
    FrameDecoder, MAX_FRAME_LEN, ProtocolError as DecodeError, ServerFrame, TAG_DATA, TAG_EXIT,
    TAG_RESIZE,
};
use serde::Deserialize;
use serde_json::json;

#[cfg(test)]
mod tests;

/// Maximum length of a JSON response line from `control.sock` (64 KiB, including newline).
pub const MAX_JSON_LINE: usize = 64 * 1024;

/// Identifies a local or remote held-terminal workspace. Parsing checks the
/// target immediately. Directly constructed targets are checked on connection.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum WorkspaceTarget {
    /// A locally held terminal at `$RIG_HOME/link/services/term-<name>.sock`.
    Local {
        /// Terminal name without the `term-` prefix or `.sock` suffix.
        name: String,
    },
    /// A held terminal on a remote peer reached through `control.sock`.
    Remote {
        /// Peer alias reported by `control.sock`.
        peer: String,
        /// Terminal name without the `term-` prefix.
        name: String,
    },
}

fn valid_alias(alias: &str) -> bool {
    (1..=128).contains(&alias.len())
        && alias
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

impl WorkspaceTarget {
    /// Constructs a local workspace target.
    pub fn local(name: impl Into<String>) -> Self {
        Self::Local { name: name.into() }
    }

    /// Constructs a remote workspace target.
    pub fn remote(peer: impl Into<String>, name: impl Into<String>) -> Self {
        Self::Remote {
            peer: peer.into(),
            name: name.into(),
        }
    }

    /// Terminal name without the `term-` prefix.
    pub fn name(&self) -> &str {
        match self {
            Self::Local { name } | Self::Remote { name, .. } => name,
        }
    }

    /// Peer alias for a remote workspace, or `None` for a local one.
    pub fn peer(&self) -> Option<&str> {
        match self {
            Self::Local { .. } => None,
            Self::Remote { peer, .. } => Some(peer),
        }
    }

    /// The `term-<name>` service identifier.
    pub fn service_name(&self) -> String {
        format!("{SERVICE_PREFIX}{}", self.name())
    }

    /// Path under `rig_home` for a valid local target, otherwise `None`.
    pub fn local_socket_path(&self, rig_home: &Path) -> Option<PathBuf> {
        match self {
            Self::Local { name } => rig_hold::HoldLayout::new(rig_home).socket_path(name).ok(),
            Self::Remote { .. } => None,
        }
    }

    pub(super) fn validate(&self) -> Result<(), ParseTargetError> {
        let invalid = |reason| ParseTargetError {
            input: self.to_string(),
            reason,
        };
        // Link aliases permit mixed case, dots and underscores; terminal names do not.
        if let Some(peer) = self.peer()
            && !valid_alias(peer)
        {
            return Err(invalid(
                "expected a peer alias matching [A-Za-z0-9._-]{1,128}",
            ));
        }
        rig_hold::validate_name(self.name())
            .map_err(|_| invalid("expected a terminal name matching [a-z0-9-]{1,59}"))
    }
}

impl fmt::Display for WorkspaceTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Local { name } => f.write_str(name),
            Self::Remote { peer, name } => write!(f, "{peer}:{name}"),
        }
    }
}

/// Why a workspace specifier string was rejected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseTargetError {
    /// The offending input.
    pub input: String,
    /// Human-readable reason.
    pub reason: &'static str,
}

impl fmt::Display for ParseTargetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid workspace `{}`: {}", self.input, self.reason)
    }
}

impl std::error::Error for ParseTargetError {}

impl FromStr for WorkspaceTarget {
    type Err = ParseTargetError;

    /// Parses `[PEER:]NAME` using the link alias and held terminal name rules.
    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let target = match raw.trim().split_once(':') {
            Some((peer, name)) => Self::remote(peer, name),
            None => Self::local(raw.trim()),
        };
        target.validate()?;
        Ok(target)
    }
}

/// Directory containing local held-terminal sockets (`$RIG_HOME/link/services`).
pub fn services_dir(rig_home: &Path) -> PathBuf {
    rig_home.join("link").join("services")
}

/// Path to the link daemon control socket (`$RIG_HOME/link/control.sock`).
pub fn control_socket_path(rig_home: &Path) -> PathBuf {
    rig_home.join("link").join("control.sock")
}

/// Strips `term-` from a remote service name reported by `control.sock`.
pub fn parse_remote_service_name(service: &str) -> Option<&str> {
    let name = service.strip_prefix(SERVICE_PREFIX)?;
    rig_hold::validate_name(name).ok()?;
    Some(name)
}

/// Encodes one client -> holder input frame (`0x00 u32le(len) bytes`).
///
/// Splits payloads larger than [`MAX_FRAME_LEN`] into multiple frames.
pub fn encode_input(data: &[u8]) -> Vec<u8> {
    if data.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(data.len().saturating_add(5));
    rig_hold::protocol::encode_data_frame(data, &mut out);
    out
}

/// Encodes one client -> holder resize frame (`0x01 u16le(cols) u16le(rows)`).
pub fn encode_resize(cols: u16, rows: u16) -> [u8; 5] {
    let [c0, c1] = cols.to_le_bytes();
    let [r0, r1] = rows.to_le_bytes();
    [TAG_RESIZE, c0, c1, r0, r1]
}

/// Encodes the `open` JSON line for `control.sock`.
pub fn encode_open_request(
    peer: impl Into<serde_json::Value>,
    service: &str,
) -> Result<String, serde_json::Error> {
    let mut line =
        serde_json::to_string(&json!({ "open": { "peer": peer.into(), "service": service } }))?;
    line.push('\n');
    Ok(line)
}

/// Encodes the `peers` JSON line for `control.sock`.
pub fn encode_peers_request() -> &'static str {
    "{\"peers\":{}}\n"
}

/// Encodes the `services` JSON line for `control.sock`.
pub fn encode_services_request(
    peer: impl Into<serde_json::Value>,
) -> Result<String, serde_json::Error> {
    let mut line = serde_json::to_string(&json!({ "services": { "peer": peer.into() } }))?;
    line.push('\n');
    Ok(line)
}

/// Parsed reply to an `open` request on `control.sock`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpenReply {
    /// Connection succeeded and stream now speaks the held-terminal frame protocol.
    Ok {
        /// Authenticated endpoint, confirmed by the local daemon.
        id: String,
        /// Whether the link to the peer is direct rather than relayed.
        direct: bool,
    },
    /// The daemon rejected the open request.
    Error(String),
}

#[derive(Deserialize)]
struct RawOpenReply {
    id: Option<String>,
    ok: Option<bool>,
    #[serde(default)]
    direct: bool,
    error: Option<String>,
}

/// Parses one JSON reply line for `open`.
pub fn parse_open_reply(line: &str) -> Result<OpenReply, String> {
    let raw: RawOpenReply =
        serde_json::from_str(line).map_err(|err| format!("invalid open reply `{line}`: {err}"))?;
    if let Some(error) = raw.error {
        return Ok(OpenReply::Error(error));
    }
    if raw.ok == Some(true) {
        let id = raw
            .id
            .filter(|id| !id.is_empty())
            .ok_or("missing peer ID; update rig-link")?;
        return Ok(OpenReply::Ok {
            id,
            direct: raw.direct,
        });
    }
    Err(format!("unexpected open reply `{line}`"))
}

/// A remote peer reported by `control.sock`.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct PeerInfo {
    /// Human-readable alias used in `PEER:NAME`.
    pub alias: String,
    /// Stable peer identifier.
    pub id: String,
    /// Whether the peer is currently connected.
    #[serde(default)]
    pub connected: bool,
    /// Whether the connection is direct rather than relayed.
    #[serde(default)]
    pub direct: bool,
}

#[derive(Deserialize)]
struct RawPeersReply {
    peers: Option<Vec<PeerInfo>>,
    error: Option<String>,
}

/// Parses one JSON reply line for `peers`.
pub fn parse_peers_reply(line: &str) -> Result<Vec<PeerInfo>, String> {
    let raw: RawPeersReply =
        serde_json::from_str(line).map_err(|err| format!("invalid peers reply `{line}`: {err}"))?;
    if let Some(error) = raw.error {
        return Err(error);
    }
    let mut peers = raw.peers.ok_or("missing peers list")?;
    peers.sort_by(|a, b| a.alias.cmp(&b.alias));
    let mut ids = std::collections::HashSet::new();
    for peer in &peers {
        if peer.id.is_empty() || !ids.insert(&peer.id) || !valid_alias(&peer.alias) {
            return Err("invalid or duplicate peer identity".into());
        }
    }
    if peers
        .windows(2)
        .any(|pair| matches!(pair, [a,b] if a.alias == b.alias))
    {
        return Err("duplicate peer alias".into());
    }
    Ok(peers)
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ServicesReply {
    Error {
        error: String,
    },
    Listed {
        id: String,
        direct: bool,
        services: Vec<String>,
    },
}

/// Validate the services against the peer selected before the dial. The
/// resulting connection metadata supersedes the initial discovery snapshot.
pub fn parse_services_reply(line: &str, peer: &mut PeerInfo) -> Result<Vec<String>, String> {
    match serde_json::from_str(line).map_err(|e| format!("invalid services reply: {e}"))? {
        ServicesReply::Error { error } => Err(error),
        ServicesReply::Listed {
            id,
            direct,
            services,
        } if id == peer.id => {
            peer.connected = true;
            peer.direct = direct;
            Ok(services)
        }
        _ => Err("peer identity changed; list workspaces again".into()),
    }
}
