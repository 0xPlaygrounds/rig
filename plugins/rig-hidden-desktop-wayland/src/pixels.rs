//! Captured frames, and the sources a preview reads them from.

use std::time::Instant;

use crate::error::DesktopError;

fn failed(why: impl Into<String>) -> DesktopError {
    DesktopError::Failed(why.into())
}

/// Byte order of a captured 4-byte pixel, whose last byte is ignored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ByteOrder {
    /// Blue first, as `Xrgb8888` in little-endian memory.
    Bgrx,
    /// Red first, as `Xbgr8888` in little-endian memory.
    Rgbx,
}

/// One captured frame as the display server wrote it.
pub struct RawFrame {
    /// `stride * height` bytes.
    pub data: Vec<u8>,
    /// Byte order of each pixel.
    pub order: ByteOrder,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Bytes from one row to the next.
    pub stride: u32,
    /// Whether the first row is the bottom one.
    pub y_invert: bool,
    /// When it was captured.
    pub at: Instant,
}

impl RawFrame {
    /// Top-down, tightly packed pixels, each made by `pixel` from its red, green, and blue.
    fn pack<const N: usize>(
        &self,
        pixel: impl Fn([u8; 3]) -> [u8; N],
    ) -> Result<Vec<u8>, DesktopError> {
        let (w, h, stride) = (
            self.width as usize,
            self.height as usize,
            self.stride as usize,
        );
        let row_bytes = w
            .checked_mul(4)
            .ok_or_else(|| failed("row bytes overflow"))?;
        if stride < row_bytes {
            return Err(failed(format!("invalid stride {stride} < {row_bytes}")));
        }
        let mut out = Vec::with_capacity(w.saturating_mul(h).saturating_mul(N));
        for row in 0..h {
            let src_row = if self.y_invert { h - 1 - row } else { row };
            let slice = src_row
                .checked_mul(stride)
                .and_then(|start| self.data.get(start..start.checked_add(row_bytes)?))
                .ok_or_else(|| failed("captured buffer shorter than stride*height"))?;
            for &[a, b, c, _] in slice.as_chunks::<4>().0 {
                let rgb = match self.order {
                    ByteOrder::Bgrx => [c, b, a],
                    ByteOrder::Rgbx => [a, b, c],
                };
                out.extend_from_slice(&pixel(rgb));
            }
        }
        Ok(out)
    }

    /// Opaque, top-down, tightly packed RGBA8.
    pub fn to_rgba(&self) -> Result<Vec<u8>, DesktopError> {
        self.pack(|[r, g, b]| [r, g, b, 255])
    }

    /// An RGB8 PNG at the fastest compression.
    pub fn to_png(&self) -> Result<Vec<u8>, DesktopError> {
        let rgb = self.pack(|rgb| rgb)?;
        let mut out = Vec::new();
        let mut encoder = png::Encoder::new(&mut out, self.width, self.height);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        encoder
            .write_header()
            .and_then(|mut writer| {
                writer.write_image_data(&rgb)?;
                writer.finish()
            })
            .map_err(|e| failed(format!("PNG encode failed: {e}")))?;
        Ok(out)
    }
}

/// A view-only connection to one desktop. It lives on its viewer's thread.
pub trait FrameSource {
    /// The desktop now on the first call; later, its next changed state, waiting while
    /// `wanted` holds. `None` once it does not.
    fn next(&mut self, wanted: &dyn Fn() -> bool) -> Result<Option<RawFrame>, DesktopError>;
}
