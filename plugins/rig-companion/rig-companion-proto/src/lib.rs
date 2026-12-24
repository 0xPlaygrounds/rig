//! Shared wire protocol and pure safety/state-machine logic for `rig-companion`.
//!
//! Deliberately depends ONLY on `serde` and `serde_json` — zero GPU, Wayland,
//! D-Bus, or Rig dependencies — so every HUD, plugin, seat, and grader crate
//! shares one source of truth.

pub mod hud;
pub mod safety;
pub mod seat;

use std::io::{self, BufRead};

pub const PROTOCOL_VERSION: u32 = 1;
pub const MAX_LINE_BYTES: usize = 65_536;
pub const MAX_SEAT_LINE_BYTES: usize = 16 * 1024 * 1024;
pub const SETTLE_MS: u32 = 500;
pub const HOLD_DEFAULT_MS: u32 = 250;
pub const HOLD_MAX_MS: u32 = 1_000;
pub const OBSERVATION_MAX_AGE_MS: u64 = 30_000;

/// Read a single newline-delimited UTF-8 JSON line without unbounded allocation.
/// Returns `Ok(None)` on clean EOF, `Err(InvalidData)` if the line exceeds `max_bytes`.
pub fn read_bounded_line<R: BufRead>(reader: &mut R, max_bytes: usize) -> io::Result<Option<String>> {
    let mut buf = Vec::new();
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            if buf.is_empty() {
                return Ok(None);
            }
            let s = String::from_utf8(buf)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            return Ok(Some(s));
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            if buf.len() + take > max_bytes {
                reader.consume(take);
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("frame exceeds {max_bytes} bytes"),
                ));
            }
            buf.extend_from_slice(&available[..pos]);
            reader.consume(take);
            if buf.last() == Some(&b'\r') {
                buf.pop();
            }
            let s = String::from_utf8(buf)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            return Ok(Some(s));
        }
        let len = available.len();
        if buf.len() + len > max_bytes {
            // Drain rest of oversized line so caller can emit ProtocolError and recover.
            reader.consume(len);
            loop {
                let rest = reader.fill_buf()?;
                if rest.is_empty() {
                    break;
                }
                if let Some(pos) = rest.iter().position(|&b| b == b'\n') {
                    reader.consume(pos + 1);
                    break;
                }
                let rlen = rest.len();
                reader.consume(rlen);
            }
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("frame exceeds {max_bytes} bytes"),
            ));
        }
        buf.extend_from_slice(available);
        reader.consume(len);
    }
}
