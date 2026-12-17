//! One JSON line request, one JSON line response per bidirectional stream.

use std::io;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWrite, AsyncWriteExt};

use crate::{PeerKey, SessionId};

pub(crate) const MAX_LINE: u64 = 64 * 1024;

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub(crate) enum Request {
    List,
    Attach { session: SessionId },
    Desktop { session: SessionId },
    Launch { project: PathBuf },
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct Envelope {
    pub v: u64,
    #[serde(flatten)]
    pub request: Request,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Response {
    Ok(Value),
    Err(Refusal),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RefusalCode {
    /// Not in the gateway's access list.
    Unauthorized,
    /// Access was revoked while connected.
    Revoked,
    UnknownSession,
    ProjectNotAllowed,
    NoLauncher,
    LaunchFailed,
    /// Protocol version mismatch.
    Version,
    BadRequest,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Refusal {
    pub code: RefusalCode,
    pub message: String,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}: {}", self.code, self.message)
    }
}

/// Reads one `\n`-terminated line of at most [`MAX_LINE`] bytes, without the newline.
/// `Ok(None)` on clean end of stream.
pub(crate) async fn read_line<R: AsyncBufRead + Unpin>(r: &mut R) -> io::Result<Option<Vec<u8>>> {
    let mut buf = Vec::new();
    let n = (&mut *r).take(MAX_LINE).read_until(b'\n', &mut buf).await?;
    if n == 0 {
        return Ok(None);
    }
    if buf.pop() != Some(b'\n') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "line too long or truncated",
        ));
    }
    Ok(Some(buf))
}

pub(crate) async fn write_json<W: AsyncWrite + Unpin, T: Serialize>(
    w: &mut W,
    value: &T,
) -> io::Result<()> {
    let mut bytes = serde_json::to_vec(value)?;
    bytes.push(b'\n');
    w.write_all(&bytes).await?;
    w.flush().await
}

/// Rewrites the client's hello so its `client` is namespaced by the authenticated peer.
/// Returns `None` unless the line is a JSON object with `"type":"hello"` and a string `client`.
pub(crate) fn rewrite_hello(line: &[u8], peer: &PeerKey) -> Option<Vec<u8>> {
    let mut value: serde_json::Map<String, Value> = serde_json::from_slice(line).ok()?;
    if value.get("type").and_then(Value::as_str) != Some("hello") {
        return None;
    }
    let client = value.get("client").and_then(Value::as_str)?;
    let namespaced = format!("{peer}:{client}");
    value.insert("client".into(), Value::String(namespaced));
    let mut out = serde_json::to_vec(&value).ok()?;
    out.push(b'\n');
    Some(out)
}
