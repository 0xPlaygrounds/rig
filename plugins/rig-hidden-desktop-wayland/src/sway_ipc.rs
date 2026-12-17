//! Minimal native sway-ipc (i3-ipc) Unix socket client.
//!
//! Framing uses the 6-byte magic `b"i3-ipc"`, little-endian `u32` payload length,
//! little-endian `u32` message type, and a UTF-8 JSON payload.

use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::Duration;

use serde::Deserialize;

use crate::error::DesktopError;

const MAGIC: &[u8; 6] = b"i3-ipc";
const MSG_RUN_COMMAND: u32 = 0;
const MSG_GET_TREE: u32 = 4;
const MSG_GET_VERSION: u32 = 7;
const IO_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_REPLY_BYTES: usize = 8 * 1024 * 1024;

/// A visible application window on the hidden sway desktop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowInfo {
    /// Sway container id.
    pub id: i64,
    /// Application identifier reported by the Wayland client.
    pub app_id: String,
    /// Window title.
    pub name: String,
    /// Whether the window currently holds keyboard focus.
    pub focused: bool,
    /// Window geometry `[x, y, width, height]` in pixels.
    pub rect: [i32; 4],
}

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
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    app_id: Option<String>,
    #[serde(default)]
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
    #[serde(default)]
    error: Option<String>,
}

fn roundtrip(socket: &Path, msg_type: u32, payload: &[u8]) -> Result<Vec<u8>, DesktopError> {
    let mut stream = UnixStream::connect(socket).map_err(|e| {
        DesktopError::Failed(format!(
            "sway IPC connect `{}` failed: {e}",
            socket.display()
        ))
    })?;
    stream
        .set_read_timeout(Some(IO_TIMEOUT))
        .map_err(|e| DesktopError::Failed(format!("sway IPC read timeout setup failed: {e}")))?;
    stream
        .set_write_timeout(Some(IO_TIMEOUT))
        .map_err(|e| DesktopError::Failed(format!("sway IPC write timeout setup failed: {e}")))?;

    let len = u32::try_from(payload.len())
        .map_err(|_| DesktopError::Failed("sway IPC payload too large".to_owned()))?;
    let mut header = [0u8; 14];
    if let Some(dst) = header.get_mut(..6) {
        dst.copy_from_slice(MAGIC);
    }
    if let Some(dst) = header.get_mut(6..10) {
        dst.copy_from_slice(&len.to_le_bytes());
    }
    if let Some(dst) = header.get_mut(10..14) {
        dst.copy_from_slice(&msg_type.to_le_bytes());
    }

    stream
        .write_all(&header)
        .and_then(|()| stream.write_all(payload))
        .map_err(|e| DesktopError::Failed(format!("sway IPC write failed: {e}")))?;

    let mut reply_hdr = [0u8; 14];
    stream
        .read_exact(&mut reply_hdr)
        .map_err(|e| DesktopError::Failed(format!("sway IPC header read failed: {e}")))?;
    if reply_hdr.get(..6) != Some(MAGIC.as_slice()) {
        return Err(DesktopError::Failed(
            "sway IPC reply had invalid magic".to_owned(),
        ));
    }
    let len_bytes: [u8; 4] = reply_hdr
        .get(6..10)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| DesktopError::Failed("short sway IPC header".to_owned()))?;
    let type_bytes: [u8; 4] = reply_hdr
        .get(10..14)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| DesktopError::Failed("short sway IPC header".to_owned()))?;

    let reply_len = u32::from_le_bytes(len_bytes) as usize;
    let reply_type = u32::from_le_bytes(type_bytes);
    if reply_type != msg_type {
        return Err(DesktopError::Failed(format!(
            "sway IPC reply type mismatch: expected {msg_type}, got {reply_type}"
        )));
    }
    if reply_len > MAX_REPLY_BYTES {
        return Err(DesktopError::Failed(format!(
            "sway IPC reply too large ({reply_len} bytes)"
        )));
    }
    let mut body = vec![0u8; reply_len];
    stream
        .read_exact(&mut body)
        .map_err(|e| DesktopError::Failed(format!("sway IPC body read failed: {e}")))?;
    Ok(body)
}

/// Checks that sway IPC is accepting connections.
pub fn ping_version(socket: &Path) -> Result<(), DesktopError> {
    let _ = roundtrip(socket, MSG_GET_VERSION, b"")?;
    Ok(())
}

/// Lists open application windows from sway's layout tree.
pub fn get_windows(socket: &Path) -> Result<Vec<WindowInfo>, DesktopError> {
    let bytes = roundtrip(socket, MSG_GET_TREE, b"")?;
    let root: RawNode = serde_json::from_slice(&bytes)
        .map_err(|e| DesktopError::Failed(format!("sway get_tree parse: {e}")))?;
    let mut out = Vec::new();
    collect_windows(&root, &mut out);
    Ok(out)
}

fn collect_windows(node: &RawNode, out: &mut Vec<WindowInfo>) {
    let is_leaf_window = matches!(node.node_type.as_str(), "con" | "floating_con")
        && node.nodes.is_empty()
        && node.floating_nodes.is_empty()
        && (node.pid.is_some() || node.app_id.is_some() || node.name.is_some());
    if is_leaf_window {
        out.push(WindowInfo {
            id: node.id,
            app_id: node.app_id.clone().unwrap_or_default(),
            name: node.name.clone().unwrap_or_default(),
            focused: node.focused,
            rect: [node.rect.x, node.rect.y, node.rect.width, node.rect.height],
        });
    }
    for child in &node.nodes {
        collect_windows(child, out);
    }
    for child in &node.floating_nodes {
        collect_windows(child, out);
    }
}

/// Runs a sway command and verifies every sub-command succeeded.
pub fn run_command(socket: &Path, cmd: &str) -> Result<(), DesktopError> {
    let bytes = roundtrip(socket, MSG_RUN_COMMAND, cmd.as_bytes())?;
    let replies: Vec<CommandReply> = serde_json::from_slice(&bytes)
        .map_err(|e| DesktopError::Failed(format!("sway command reply parse: {e}")))?;
    for reply in replies {
        if !reply.success {
            return Err(DesktopError::Failed(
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
pub fn format_windows(windows: &[WindowInfo]) -> String {
    if windows.is_empty() {
        return "windows: none".to_owned();
    }
    let items: Vec<String> = windows
        .iter()
        .map(|w| {
            let star = if w.focused { " [focused]" } else { "" };
            let app = if w.app_id.is_empty() {
                "?"
            } else {
                w.app_id.as_str()
            };
            format!(
                "id={} app={} title={:?} rect=[{},{},{},{}]{star}",
                w.id, app, w.name, w.rect[0], w.rect[1], w.rect[2], w.rect[3]
            )
        })
        .collect();
    format!("windows ({}): {}", windows.len(), items.join("; "))
}
