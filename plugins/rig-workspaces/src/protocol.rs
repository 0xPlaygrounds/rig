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

use serde::{Deserialize, Serialize};

#[cfg(test)]
mod tests;

/// Frame tag for terminal input (client -> holder) and output (holder -> client).
pub const TAG_DATA: u8 = 0x00;

/// Frame tag for terminal resize (client -> holder).
pub const TAG_RESIZE: u8 = 0x01;

/// Frame tag for program exit code (holder -> client).
pub const TAG_EXIT: u8 = 0x02;

/// Service name prefix for held terminals.
pub const SERVICE_PREFIX: &str = "term-";

/// Socket filename suffix for local held terminals.
pub const SOCKET_SUFFIX: &str = ".sock";

/// Maximum payload length accepted for one output frame (4 MiB).
pub const MAX_FRAME_LEN: usize = 4 * 1024 * 1024;

/// Maximum length of a JSON response line from `control.sock` (64 KiB).
pub const MAX_JSON_LINE: usize = 64 * 1024;

/// Threshold at which consumed prefix bytes are compacted out of [`FrameDecoder`].
const COMPACT_THRESHOLD: usize = 4096;

/// Identifies a local or remote held-terminal workspace.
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

    /// Path to the local Unix socket under `rig_home` when this is a local workspace.
    pub fn local_socket_path(&self, rig_home: &Path) -> Option<PathBuf> {
        match self {
            Self::Local { name } => {
                Some(services_dir(rig_home).join(format!("{SERVICE_PREFIX}{name}{SOCKET_SUFFIX}")))
            }
            Self::Remote { .. } => None,
        }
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

fn is_valid_segment(seg: &str) -> bool {
    !seg.is_empty()
        && seg != "."
        && seg != ".."
        && !seg.contains('/')
        && !seg.contains('\\')
        && !seg.contains(':')
        && !seg.chars().any(|c| c.is_control() || c.is_whitespace())
}

impl FromStr for WorkspaceTarget {
    type Err = ParseTargetError;

    /// Parses `[PEER:]NAME`, rejecting empty segments, whitespace, control
    /// characters, and path separators.
    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(ParseTargetError {
                input: raw.to_owned(),
                reason: "name cannot be empty",
            });
        }
        if let Some((peer, name)) = trimmed.split_once(':') {
            if !is_valid_segment(peer) || !is_valid_segment(name) {
                return Err(ParseTargetError {
                    input: raw.to_owned(),
                    reason: "expected PEER:NAME with non-empty segments and no path separators",
                });
            }
            Ok(Self::remote(peer, name))
        } else {
            if !is_valid_segment(trimmed) {
                return Err(ParseTargetError {
                    input: raw.to_owned(),
                    reason: "expected NAME without path separators or whitespace",
                });
            }
            Ok(Self::local(trimmed))
        }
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

/// Strips `term-` and `.sock` from a local service socket filename.
pub fn parse_local_socket_name(filename: &str) -> Option<&str> {
    let rest = filename.strip_prefix(SERVICE_PREFIX)?;
    let name = rest.strip_suffix(SOCKET_SUFFIX)?;
    is_valid_segment(name).then_some(name)
}

/// Strips `term-` from a remote service name reported by `control.sock`.
pub fn parse_remote_service_name(service: &str) -> Option<&str> {
    let name = service.strip_prefix(SERVICE_PREFIX)?;
    is_valid_segment(name).then_some(name)
}

/// Encodes one client -> holder input frame (`0x00 u32le(len) bytes`).
///
/// Splits payloads larger than [`MAX_FRAME_LEN`] into multiple frames.
pub fn encode_input(data: &[u8]) -> Vec<u8> {
    if data.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(data.len().saturating_add(5));
    for chunk in data.chunks(MAX_FRAME_LEN) {
        let len = u32::try_from(chunk.len()).unwrap_or(u32::MAX);
        out.push(TAG_DATA);
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(chunk);
    }
    out
}

/// Encodes one client -> holder resize frame (`0x01 u16le(cols) u16le(rows)`).
pub fn encode_resize(cols: u16, rows: u16) -> [u8; 5] {
    let [c0, c1] = cols.to_le_bytes();
    let [r0, r1] = rows.to_le_bytes();
    [TAG_RESIZE, c0, c1, r0, r1]
}

/// A decoded frame received from a held-terminal server.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ServerFrame {
    /// Raw terminal output bytes (`0x00`).
    Output(Vec<u8>),
    /// The remote program exited with this status code (`0x02`).
    Exit(i32),
}

/// Errors returned while decoding held-terminal frames.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecodeError {
    /// The frame started with an unrecognized tag byte.
    UnknownTag(u8),
    /// An output frame declared a length exceeding [`MAX_FRAME_LEN`].
    FrameTooLarge(usize),
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownTag(tag) => write!(f, "unknown frame tag 0x{tag:02x}"),
            Self::FrameTooLarge(len) => {
                write!(f, "frame length {len} exceeds maximum {MAX_FRAME_LEN}")
            }
        }
    }
}

impl std::error::Error for DecodeError {}

/// Incremental decoder for holder -> client binary frames across arbitrary
/// chunk boundaries.
#[derive(Debug, Default)]
pub struct FrameDecoder {
    buf: Vec<u8>,
    head: usize,
}

impl FrameDecoder {
    /// Creates an empty decoder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a decoder seeded with leftover bytes already read from the stream.
    pub fn with_initial(initial: Vec<u8>) -> Self {
        Self {
            buf: initial,
            head: 0,
        }
    }

    /// Appends newly read bytes to the internal buffer.
    pub fn push(&mut self, chunk: &[u8]) {
        if self.head == self.buf.len() {
            self.buf.clear();
            self.head = 0;
        }
        self.buf.extend_from_slice(chunk);
    }

    /// Decodes the next complete frame if available.
    ///
    /// Returns `Ok(None)` when more bytes are needed. Returns an error on an
    /// unknown tag or oversized payload without panicking.
    pub fn next_frame(&mut self) -> Result<Option<ServerFrame>, DecodeError> {
        let rem = self.buf.get(self.head..).unwrap_or_default();
        let Some(&tag) = rem.first() else {
            return Ok(None);
        };
        match tag {
            TAG_DATA => {
                let Some(len_bytes) = rem.get(1..5) else {
                    return Ok(None);
                };
                let Ok(len_arr) = <[u8; 4]>::try_from(len_bytes) else {
                    return Ok(None);
                };
                let len = u32::from_le_bytes(len_arr) as usize;
                if len > MAX_FRAME_LEN {
                    return Err(DecodeError::FrameTooLarge(len));
                }
                let total = match 5usize.checked_add(len) {
                    Some(total) => total,
                    None => return Err(DecodeError::FrameTooLarge(len)),
                };
                let Some(payload) = rem.get(5..total) else {
                    return Ok(None);
                };
                let data = payload.to_vec();
                self.advance(total);
                Ok(Some(ServerFrame::Output(data)))
            }
            TAG_EXIT => {
                let Some(code_bytes) = rem.get(1..5) else {
                    return Ok(None);
                };
                let Ok(code_arr) = <[u8; 4]>::try_from(code_bytes) else {
                    return Ok(None);
                };
                let code = i32::from_le_bytes(code_arr);
                self.advance(5);
                Ok(Some(ServerFrame::Exit(code)))
            }
            other => Err(DecodeError::UnknownTag(other)),
        }
    }

    fn advance(&mut self, count: usize) {
        self.head = self.head.saturating_add(count).min(self.buf.len());
        if self.head == self.buf.len() {
            self.buf.clear();
            self.head = 0;
        } else if self.head >= COMPACT_THRESHOLD {
            self.buf.drain(..self.head);
            self.head = 0;
        }
    }
}

/// Extracts one `\n`-terminated UTF-8 line from `buf`, leaving any bytes after
/// the newline intact in `buf`.
pub fn take_json_line(buf: &mut Vec<u8>) -> Result<Option<String>, String> {
    if let Some(pos) = buf.iter().position(|&b| b == b'\n') {
        let raw = buf.get(..pos).unwrap_or_default().to_vec();
        buf.drain(..=pos);
        let line = String::from_utf8(raw)
            .map_err(|err| format!("control socket sent invalid UTF-8: {err}"))?;
        return Ok(Some(line.trim_end_matches('\r').to_owned()));
    }
    if buf.len() > MAX_JSON_LINE {
        return Err(format!(
            "control socket response exceeded {MAX_JSON_LINE} bytes without newline"
        ));
    }
    Ok(None)
}

#[derive(Serialize)]
struct OpenRequest<'a> {
    open: OpenBody<'a>,
}

#[derive(Serialize)]
struct OpenBody<'a> {
    peer: &'a str,
    service: &'a str,
}

#[derive(Serialize)]
struct ServicesRequest<'a> {
    services: ServicesBody<'a>,
}

#[derive(Serialize)]
struct ServicesBody<'a> {
    peer: &'a str,
}

/// Encodes the `open` JSON line for `control.sock`.
pub fn encode_open_request(peer: &str, service: &str) -> Result<String, serde_json::Error> {
    let mut line = serde_json::to_string(&OpenRequest {
        open: OpenBody { peer, service },
    })?;
    line.push('\n');
    Ok(line)
}

/// Encodes the `peers` JSON line for `control.sock`.
pub fn encode_peers_request() -> &'static str {
    "{\"peers\":{}}\n"
}

/// Encodes the `services` JSON line for `control.sock`.
pub fn encode_services_request(peer: &str) -> Result<String, serde_json::Error> {
    let mut line = serde_json::to_string(&ServicesRequest {
        services: ServicesBody { peer },
    })?;
    line.push('\n');
    Ok(line)
}

/// Parsed reply to an `open` request on `control.sock`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpenReply {
    /// Connection succeeded and stream now speaks the held-terminal frame protocol.
    Ok {
        /// Whether the link to the peer is direct rather than relayed.
        direct: bool,
    },
    /// The daemon rejected the open request.
    Error(String),
}

#[derive(Deserialize)]
struct RawOpenReply {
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
        return Ok(OpenReply::Ok { direct: raw.direct });
    }
    Err(format!("unexpected open reply `{line}`"))
}

/// A remote peer reported by `control.sock`.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct PeerInfo {
    /// Human-readable alias used in `PEER:NAME`.
    pub alias: String,
    /// Stable peer identifier.
    #[serde(default)]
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
    raw.peers
        .ok_or_else(|| format!("missing peers list in `{line}`"))
}

#[derive(Deserialize)]
struct RawServicesReply {
    services: Option<Vec<String>>,
    error: Option<String>,
}

/// Parses one JSON reply line for `services`.
pub fn parse_services_reply(line: &str) -> Result<Vec<String>, String> {
    let raw: RawServicesReply = serde_json::from_str(line)
        .map_err(|err| format!("invalid services reply `{line}`: {err}"))?;
    if let Some(error) = raw.error {
        return Err(error);
    }
    raw.services
        .ok_or_else(|| format!("missing services list in `{line}`"))
}
