//! Wire framing and target parsing for locally held terminals.

use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

pub use crate::hold::protocol::{
    FrameDecoder, MAX_FRAME_LEN, ProtocolError as DecodeError, ServerFrame, TAG_DATA, TAG_EXIT,
    TAG_RESIZE, encode_resize,
};

#[cfg(test)]
mod tests;

/// A held terminal name. Parsing validates the name immediately. Directly
/// constructed targets are checked on connection.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct WorkspaceTarget(String);

impl WorkspaceTarget {
    /// Constructs a workspace target from a terminal name.
    pub fn local(name: impl Into<String>) -> Self {
        Self(name.into())
    }

    /// Terminal name without the `term-` prefix.
    pub fn name(&self) -> &str {
        &self.0
    }

    /// Path under `rig_home` for a valid target, otherwise `None`.
    pub fn local_socket_path(&self, rig_home: &Path) -> Option<PathBuf> {
        crate::hold::HoldLayout::new(rig_home)
            .socket_path(self.name())
            .ok()
    }
}

impl fmt::Display for WorkspaceTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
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

    /// Parses a held terminal name.
    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let name = raw.trim();
        crate::hold::validate_name(name).map_err(|_| ParseTargetError {
            input: name.to_owned(),
            reason: "expected a terminal name matching [a-z0-9-]{1,59}",
        })?;
        Ok(Self::local(name))
    }
}

/// Encodes one client -> holder input frame (`0x00 u32le(len) bytes`).
///
/// Splits payloads larger than [`MAX_FRAME_LEN`] into multiple frames.
pub fn encode_input(data: &[u8]) -> Vec<u8> {
    if data.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(data.len().saturating_add(5));
    crate::hold::protocol::encode_data_frame(data, &mut out);
    out
}
