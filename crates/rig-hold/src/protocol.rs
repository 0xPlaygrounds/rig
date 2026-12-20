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

use std::collections::VecDeque;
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

/// Encodes one client -> holder resize frame (`0x01 u16le(cols) u16le(rows)`).
pub fn encode_resize(cols: u16, rows: u16) -> [u8; 5] {
    let [c0, c1] = cols.to_le_bytes();
    let [r0, r1] = rows.to_le_bytes();
    [TAG_RESIZE, c0, c1, r0, r1]
}

pub(crate) fn data_header(len: usize) -> [u8; 5] {
    debug_assert!(len <= MAX_FRAME_LEN);
    let [a, b, c, d] = (len as u32).to_le_bytes();
    [TAG_DATA, a, b, c, d]
}

pub(crate) fn encode_exit(code: i32) -> [u8; 5] {
    let [a, b, c, d] = code.to_le_bytes();
    [TAG_EXIT, a, b, c, d]
}

/// Append the wire encoding of `frame` to `out`.
pub fn encode_client_frame(frame: &ClientFrame, out: &mut Vec<u8>) {
    match frame {
        ClientFrame::Input(bytes) => encode_data_frame(bytes, out),
        ClientFrame::Resize { cols, rows } => out.extend_from_slice(&encode_resize(*cols, *rows)),
    }
}

/// Append the wire encoding of `frame` to `out`.
pub fn encode_server_frame(frame: &ServerFrame, out: &mut Vec<u8>) {
    match frame {
        ServerFrame::Output(bytes) => encode_data_frame(bytes, out),
        ServerFrame::Exit(code) => out.extend_from_slice(&encode_exit(*code)),
    }
}

/// Append a `0x00 u32le(len) bytes` frame to `out`, splitting chunks if larger
/// than [`MAX_FRAME_LEN`].
pub fn encode_data_frame(bytes: &[u8], out: &mut Vec<u8>) {
    // Even an empty input has one frame.
    let mut chunks = bytes.chunks(MAX_FRAME_LEN);
    let first = chunks.next().unwrap_or_default();
    out.reserve(bytes.len() + 5 * (1 + chunks.len()));
    for chunk in std::iter::once(first).chain(chunks) {
        out.extend_from_slice(&data_header(chunk.len()));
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

// Reject a wrong-direction tag even if the peer never sends the header body.
fn is_data(tag: u8, control: u8) -> Result<bool, ProtocolError> {
    match tag {
        TAG_DATA => Ok(true),
        _ if tag == control => Ok(false),
        _ => Err(ProtocolError::UnknownTag(tag)),
    }
}

fn data_len(word: [u8; 4]) -> Result<usize, ProtocolError> {
    let len = usize::try_from(u32::from_le_bytes(word)).unwrap_or(usize::MAX);
    if len > MAX_FRAME_LEN {
        return Err(ProtocolError::FrameTooLarge(len));
    }
    Ok(len)
}

fn exit(word: [u8; 4]) -> ServerFrame {
    ServerFrame::Exit(i32::from_le_bytes(word))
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
    let invalid = |e| io::Error::new(io::ErrorKind::InvalidData, e);
    let mut tag = [0];
    match reader.read(&mut tag)? {
        0 => return Ok(None),
        1 => {}
        _ => return Err(io::Error::other("read returned more bytes than buffer")),
    }
    let [tag] = tag;
    let data = is_data(tag, TAG_EXIT).map_err(invalid)?;
    let mut word = [0; 4];
    reader.read_exact(&mut word)?;
    if !data {
        return Ok(Some(exit(word)));
    }
    let mut payload = vec![0; data_len(word).map_err(invalid)?];
    reader.read_exact(&mut payload)?;
    Ok(Some(ServerFrame::Output(payload)))
}

/// Incremental decoder for streaming reads on non-blocking sockets.
#[derive(Debug, Default)]
pub struct FrameDecoder {
    buf: VecDeque<u8>,
}

impl FrameDecoder {
    /// Create an empty decoder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append newly read bytes to the internal buffer.
    pub fn push(&mut self, bytes: &[u8]) {
        self.buf.extend(bytes);
    }

    /// Whether unparsed bytes remain in the buffer.
    pub fn has_buffered_bytes(&self) -> bool {
        !self.buf.is_empty()
    }

    fn next_frame<T>(
        &mut self,
        control: u8,
        data: impl FnOnce(Vec<u8>) -> T,
        command: impl FnOnce([u8; 4]) -> T,
    ) -> Result<Option<T>, ProtocolError> {
        // Peek across the ring boundary. Making the buffer contiguous for
        // each frame would rotate the entire backlog on a full queue.
        let mut bytes = self.buf.iter().copied();
        let Some(tag) = bytes.next() else {
            return Ok(None);
        };
        let payload = is_data(tag, control)?;
        let [Some(a), Some(b), Some(c), Some(d)] = std::array::from_fn(|_| bytes.next()) else {
            return Ok(None);
        };
        let word = [a, b, c, d];
        if !payload {
            self.buf.drain(..5);
            return Ok(Some(command(word)));
        }
        let len = data_len(word)?;
        if bytes.len() < len {
            return Ok(None);
        }
        self.buf.drain(..5);
        let (front, back) = self.buf.as_slices();
        let first = len.min(front.len());
        let mut out = Vec::with_capacity(len);
        out.extend_from_slice(front.split_at(first).0);
        out.extend_from_slice(back.split_at(len - first).0);
        self.buf.drain(..len);
        Ok(Some(data(out)))
    }

    /// Decode the next complete [`ClientFrame`], if buffered.
    ///
    /// # Errors
    ///
    /// Returns [`ProtocolError`] if the buffered header is invalid.
    pub fn next_client_frame(&mut self) -> Result<Option<ClientFrame>, ProtocolError> {
        self.next_frame(TAG_RESIZE, ClientFrame::Input, |[a, b, c, d]| {
            ClientFrame::Resize {
                cols: u16::from_le_bytes([a, b]),
                rows: u16::from_le_bytes([c, d]),
            }
        })
    }

    /// Decode the next complete [`ServerFrame`], if buffered.
    ///
    /// # Errors
    ///
    /// Returns [`ProtocolError`] if the buffered header is invalid.
    pub fn next_server_frame(&mut self) -> Result<Option<ServerFrame>, ProtocolError> {
        self.next_frame(TAG_EXIT, ServerFrame::Output, exit)
    }
}

#[cfg(test)]
mod tests;
