//! Minimal native sway-ipc (i3-ipc) Unix socket client.
//!
//! Framing uses the 6-byte magic `b"i3-ipc"`, little-endian `u32` payload length,
//! little-endian `u32` message type, and a UTF-8 JSON payload.

use std::fmt::Write as _;
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::Duration;

use serde::Deserialize;

use crate::hidden_desktop_wayland::error::{DesktopError, failed};

const MAGIC: &[u8; 6] = b"i3-ipc";
const MSG_RUN_COMMAND: u32 = 0;
const MSG_GET_TREE: u32 = 4;
const MSG_GET_VERSION: u32 = 7;
const IO_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_REPLY_BYTES: usize = 8 * 1024 * 1024;

#[derive(Deserialize)]
struct RawRect {
    x: i32,
    y: i32,
    width: i32,
    height: i32,
}

#[derive(Deserialize)]
struct RawNode {
    id: i64,
    #[serde(rename = "type")]
    node_type: String,
    name: Option<String>,
    app_id: Option<String>,
    pid: Option<i64>,
    #[serde(default)]
    focused: bool,
    rect: RawRect,
    #[serde(default)]
    nodes: Vec<RawNode>,
    #[serde(default)]
    floating_nodes: Vec<RawNode>,
}

#[derive(Deserialize)]
struct CommandReply {
    success: bool,
    error: Option<String>,
}

fn roundtrip(socket: &Path, msg_type: u32, payload: &[u8]) -> Result<Vec<u8>, DesktopError> {
    let mut stream = UnixStream::connect(socket).map_err(|e| {
        failed(format!(
            "sway IPC connect `{}` failed: {e}",
            socket.display()
        ))
    })?;
    stream
        .set_read_timeout(Some(IO_TIMEOUT))
        .map_err(|e| failed(format!("sway IPC read timeout setup failed: {e}")))?;
    stream
        .set_write_timeout(Some(IO_TIMEOUT))
        .map_err(|e| failed(format!("sway IPC write timeout setup failed: {e}")))?;

    let len = u32::try_from(payload.len()).map_err(|_| failed("sway IPC payload too large"))?;
    let mut header = [0u8; 14];
    let (magic, fields) = header.split_at_mut(MAGIC.len());
    let (length, kind) = fields.split_at_mut(4);
    magic.copy_from_slice(MAGIC);
    length.copy_from_slice(&len.to_le_bytes());
    kind.copy_from_slice(&msg_type.to_le_bytes());

    stream
        .write_all(&header)
        .and_then(|()| stream.write_all(payload))
        .map_err(|e| failed(format!("sway IPC write failed: {e}")))?;

    stream
        .read_exact(&mut header)
        .map_err(|e| failed(format!("sway IPC header read failed: {e}")))?;
    let (magic, fields) = header.split_at(MAGIC.len());
    if magic != MAGIC {
        return Err(failed("sway IPC reply had invalid magic"));
    }
    let [length, kind] = fields.as_chunks::<4>().0 else {
        return Err(failed("short sway IPC header"));
    };
    let reply_len = u32::from_le_bytes(*length) as usize;
    let reply_type = u32::from_le_bytes(*kind);
    if reply_type != msg_type {
        return Err(failed(format!(
            "sway IPC reply type mismatch: expected {msg_type}, got {reply_type}"
        )));
    }
    if reply_len > MAX_REPLY_BYTES {
        return Err(failed(format!(
            "sway IPC reply too large ({reply_len} bytes)"
        )));
    }
    let mut body = vec![0u8; reply_len];
    stream
        .read_exact(&mut body)
        .map_err(|e| failed(format!("sway IPC body read failed: {e}")))?;
    Ok(body)
}

/// Checks that sway IPC is accepting connections.
pub fn ping_version(socket: &Path) -> Result<(), DesktopError> {
    let _ = roundtrip(socket, MSG_GET_VERSION, b"")?;
    Ok(())
}

fn tree(socket: &Path) -> Result<RawNode, DesktopError> {
    let bytes = roundtrip(socket, MSG_GET_TREE, b"")?;
    serde_json::from_slice(&bytes).map_err(|e| failed(format!("sway get_tree parse: {e}")))
}

impl RawNode {
    fn windows<'a, T>(&'a self, project: fn(&'a Self) -> T, out: &mut Vec<T>) {
        if matches!(self.node_type.as_str(), "con" | "floating_con")
            && self.nodes.is_empty()
            && self.floating_nodes.is_empty()
            && (self.pid.is_some() || self.app_id.is_some() || self.name.is_some())
        {
            out.push(project(self));
        }
        for child in self.nodes.iter().chain(&self.floating_nodes) {
            child.windows(project, out);
        }
    }
}

/// Lists open application window IDs in layout order.
pub fn window_ids(socket: &Path) -> Result<Vec<i64>, DesktopError> {
    let mut ids = Vec::new();
    tree(socket)?.windows(|w| w.id, &mut ids);
    Ok(ids)
}

/// Runs a sway command and verifies every sub-command succeeded.
pub fn run_command(socket: &Path, cmd: &str) -> Result<(), DesktopError> {
    let bytes = roundtrip(socket, MSG_RUN_COMMAND, cmd.as_bytes())?;
    let replies: Vec<CommandReply> = serde_json::from_slice(&bytes)
        .map_err(|e| failed(format!("sway command reply parse: {e}")))?;
    for reply in replies {
        if !reply.success {
            return Err(failed(
                reply
                    .error
                    .unwrap_or_else(|| format!("sway command `{cmd}` failed")),
            ));
        }
    }
    Ok(())
}

/// Focuses a window by numeric `con_id`.
pub fn focus_window(socket: &Path, con_id: i64) -> Result<(), DesktopError> {
    run_command(socket, &format!("[con_id={con_id}] focus"))
}

/// Formats a compact window summary for tool results.
pub fn format_windows(socket: &Path) -> Result<String, DesktopError> {
    let tree = tree(socket)?;
    let mut windows = Vec::new();
    tree.windows(|w| w, &mut windows);
    if windows.is_empty() {
        return Ok("windows: none".to_owned());
    }
    let mut text = format!("windows ({}): ", windows.len());
    for (index, w) in windows.iter().enumerate() {
        if index != 0 {
            text.push_str("; ");
        }
        let star = if w.focused { " [focused]" } else { "" };
        let app = w.app_id.as_deref().filter(|s| !s.is_empty()).unwrap_or("?");
        let title = w.name.as_deref().unwrap_or_default();
        let RawRect {
            x,
            y,
            width,
            height,
        } = w.rect;
        let _ = write!(
            text,
            "id={} app={app} title={title:?} rect=[{x},{y},{width},{height}]{star}",
            w.id
        );
    }
    Ok(text)
}
