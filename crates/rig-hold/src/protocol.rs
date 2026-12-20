//! Binary framing protocol between held terminal clients and the holder.
//!
//! Every message on the Unix stream socket starts with a one-byte tag:
//!
//! - Client to holder:
//!   - `0x00 u32le(len) bytes`: input bytes for the program.
//!   - `0x01 u16le(cols) u16le(rows)`: terminal resize. Must be the first frame.
//! - Holder to client:
//!   - `0x00 u32le(len) bytes`: output bytes from the program.
//!   - `0x02 i32le(code)`: program exit code, followed by socket close.

use std::io::{self, Read, Write};

use thiserror::Error;

/// Tag for data frames (`0x00 u32le(len) bytes`), used in both directions.
pub const TAG_DATA: u8 = 0x00;

/// Tag for client-to-holder resize frames (`0x01 u16le(cols) u16le(rows)`).
pub const TAG_RESIZE: u8 = 0x01;

/// Tag for holder-to-client exit frames (`0x02 i32le(code)`).
pub const TAG_EXIT: u8 = 0x02;

/// Maximum payload length accepted for a single data frame (1 MiB).
pub const MAX_FRAME_LEN: usize = 1024 * 1024;

/// A frame sent by a client to the holder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClientFrame {
    /// Input bytes to write to the held program's PTY.
    Input(Vec<u8>),
    /// Terminal dimensions in columns and rows.
    Resize {
        /// Terminal width in columns.
        cols: u16,
        /// Terminal height in rows.
        rows: u16,
    },
}

/// A frame sent by the holder to an attached client.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ServerFrame {
    /// Output bytes read from the held program's PTY.
    Output(Vec<u8>),
    /// Exit status of the held program (code, or `128 + signal`).
    Exit(i32),
}

/// Wire protocol decoding error.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ProtocolError {
    /// Received an unrecognized frame tag.
    #[error("unknown frame tag 0x{0:02x}")]
    UnknownTag(u8),
    /// Received a data frame larger than [`MAX_FRAME_LEN`].
    #[error("frame length {0} exceeds maximum {MAX_FRAME_LEN}")]
    FrameTooLarge(usize),
    /// Connection ended cleanly inside a partial frame.
    #[error("unexpected EOF in frame")]
    UnexpectedEof,
}

/// Append the wire encoding of `frame` to `out`.
pub fn encode_client_frame(frame: &ClientFrame, out: &mut Vec<u8>) {
    match frame {
        ClientFrame::Input(bytes) => {
            encode_data_frame(bytes, out);
        }
        ClientFrame::Resize { cols, rows } => {
            out.reserve(5);
            out.push(TAG_RESIZE);
            out.extend_from_slice(&cols.to_le_bytes());
            out.extend_from_slice(&rows.to_le_bytes());
        }
    }
}

/// Append the wire encoding of `frame` to `out`.
pub fn encode_server_frame(frame: &ServerFrame, out: &mut Vec<u8>) {
    match frame {
        ServerFrame::Output(bytes) => {
            encode_data_frame(bytes, out);
        }
        ServerFrame::Exit(code) => {
            out.reserve(5);
            out.push(TAG_EXIT);
            out.extend_from_slice(&code.to_le_bytes());
        }
    }
}

/// Append a `0x00 u32le(len) bytes` frame to `out`, splitting chunks if larger
/// than [`MAX_FRAME_LEN`].
pub fn encode_data_frame(bytes: &[u8], out: &mut Vec<u8>) {
    if bytes.is_empty() {
        out.reserve(5);
        out.push(TAG_DATA);
        out.extend_from_slice(&0u32.to_le_bytes());
        return;
    }
    for chunk in bytes.chunks(MAX_FRAME_LEN) {
        let len = u32::try_from(chunk.len()).unwrap_or(u32::MAX);
        out.reserve(5 + chunk.len());
        out.push(TAG_DATA);
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(chunk);
    }
}

/// Write a single [`ClientFrame`] to a blocking writer and flush it.
///
/// # Errors
///
/// Returns any underlying I/O error.
pub fn write_client_frame<W: Write>(writer: &mut W, frame: &ClientFrame) -> io::Result<()> {
    let mut buf = Vec::new();
    encode_client_frame(frame, &mut buf);
    writer.write_all(&buf)?;
    writer.flush()
}

/// Write a single [`ServerFrame`] to a blocking writer and flush it.
///
/// # Errors
///
/// Returns any underlying I/O error.
pub fn write_server_frame<W: Write>(writer: &mut W, frame: &ServerFrame) -> io::Result<()> {
    let mut buf = Vec::new();
    encode_server_frame(frame, &mut buf);
    writer.write_all(&buf)?;
    writer.flush()
}

/// Read the next [`ServerFrame`] from a blocking reader.
///
/// Returns `Ok(None)` on clean EOF at a frame boundary.
///
/// # Errors
///
/// Returns an I/O error if reading fails or the stream contains an invalid
/// or truncated frame.
pub fn read_server_frame<R: Read>(reader: &mut R) -> io::Result<Option<ServerFrame>> {
    let mut tag = [0u8; 1];
    match reader.read(&mut tag)? {
        0 => return Ok(None),
        1 => {}
        _ => unreachable_len()?,
    }
    match tag {
        [TAG_DATA] => {
            let mut len_bytes = [0u8; 4];
            reader.read_exact(&mut len_bytes)?;
            let len = usize::try_from(u32::from_le_bytes(len_bytes))
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "frame length overflow"))?;
            if len > MAX_FRAME_LEN {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    ProtocolError::FrameTooLarge(len),
                ));
            }
            let mut payload = vec![0u8; len];
            reader.read_exact(&mut payload)?;
            Ok(Some(ServerFrame::Output(payload)))
        }
        [TAG_EXIT] => {
            let mut code_bytes = [0u8; 4];
            reader.read_exact(&mut code_bytes)?;
            Ok(Some(ServerFrame::Exit(i32::from_le_bytes(code_bytes))))
        }
        [other] => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            ProtocolError::UnknownTag(other),
        )),
    }
}

fn unreachable_len() -> io::Result<()> {
    Err(io::Error::other("read returned more bytes than buffer"))
}

/// Incremental decoder for streaming reads on non-blocking sockets.
#[derive(Debug, Default)]
pub struct FrameDecoder {
    buf: Vec<u8>,
    pos: usize,
}

impl FrameDecoder {
    /// Create an empty decoder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append newly read bytes to the internal buffer.
    pub fn push(&mut self, bytes: &[u8]) {
        if self.pos > 0 && self.pos == self.buf.len() {
            self.buf.clear();
            self.pos = 0;
        }
        self.buf.extend_from_slice(bytes);
    }

    /// Whether unparsed bytes remain in the buffer.
    pub fn has_buffered_bytes(&self) -> bool {
        self.pos < self.buf.len()
    }

    fn remaining(&self) -> &[u8] {
        self.buf.get(self.pos..).unwrap_or_default()
    }

    fn consume(&mut self, count: usize) {
        self.pos = self.pos.saturating_add(count).min(self.buf.len());
        if self.pos == self.buf.len() {
            self.buf.clear();
            self.pos = 0;
        } else if self.pos >= 4096 && self.pos * 2 >= self.buf.len() {
            self.buf.drain(..self.pos);
            self.pos = 0;
        }
    }

    /// Decode the next complete [`ClientFrame`], if buffered.
    ///
    /// # Errors
    ///
    /// Returns [`ProtocolError`] if the buffered header is invalid.
    pub fn next_client_frame(&mut self) -> Result<Option<ClientFrame>, ProtocolError> {
        let rem = self.remaining();
        let Some(&tag) = rem.first() else {
            return Ok(None);
        };
        match tag {
            TAG_DATA => {
                let Some(len_slice) = rem.get(1..5) else {
                    return Ok(None);
                };
                let len_arr: [u8; 4] = len_slice.try_into().unwrap_or([0; 4]);
                let len = usize::try_from(u32::from_le_bytes(len_arr))
                    .map_err(|_| ProtocolError::FrameTooLarge(usize::MAX))?;
                if len > MAX_FRAME_LEN {
                    return Err(ProtocolError::FrameTooLarge(len));
                }
                let total = 5usize.saturating_add(len);
                let Some(payload) = rem.get(5..total) else {
                    return Ok(None);
                };
                let data = payload.to_vec();
                self.consume(total);
                Ok(Some(ClientFrame::Input(data)))
            }
            TAG_RESIZE => {
                let Some(body) = rem.get(1..5) else {
                    return Ok(None);
                };
                let cols_arr: [u8; 2] = body
                    .get(0..2)
                    .and_then(|s| s.try_into().ok())
                    .unwrap_or([0; 2]);
                let rows_arr: [u8; 2] = body
                    .get(2..4)
                    .and_then(|s| s.try_into().ok())
                    .unwrap_or([0; 2]);
                let cols = u16::from_le_bytes(cols_arr);
                let rows = u16::from_le_bytes(rows_arr);
                self.consume(5);
                Ok(Some(ClientFrame::Resize { cols, rows }))
            }
            other => Err(ProtocolError::UnknownTag(other)),
        }
    }

    /// Decode the next complete [`ServerFrame`], if buffered.
    ///
    /// # Errors
    ///
    /// Returns [`ProtocolError`] if the buffered header is invalid.
    pub fn next_server_frame(&mut self) -> Result<Option<ServerFrame>, ProtocolError> {
        let rem = self.remaining();
        let Some(&tag) = rem.first() else {
            return Ok(None);
        };
        match tag {
            TAG_DATA => {
                let Some(len_slice) = rem.get(1..5) else {
                    return Ok(None);
                };
                let len_arr: [u8; 4] = len_slice.try_into().unwrap_or([0; 4]);
                let len = usize::try_from(u32::from_le_bytes(len_arr))
                    .map_err(|_| ProtocolError::FrameTooLarge(usize::MAX))?;
                if len > MAX_FRAME_LEN {
                    return Err(ProtocolError::FrameTooLarge(len));
                }
                let total = 5usize.saturating_add(len);
                let Some(payload) = rem.get(5..total) else {
                    return Ok(None);
                };
                let data = payload.to_vec();
                self.consume(total);
                Ok(Some(ServerFrame::Output(data)))
            }
            TAG_EXIT => {
                let Some(code_slice) = rem.get(1..5) else {
                    return Ok(None);
                };
                let code_arr: [u8; 4] = code_slice.try_into().unwrap_or([0; 4]);
                let code = i32::from_le_bytes(code_arr);
                self.consume(5);
                Ok(Some(ServerFrame::Exit(code)))
            }
            other => Err(ProtocolError::UnknownTag(other)),
        }
    }
}

#[cfg(test)]
mod tests;
