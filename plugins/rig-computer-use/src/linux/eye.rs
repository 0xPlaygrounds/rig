//! Seeing a screen, through wlr's screencopy.

use std::fs::{self, File};
use std::os::fd::AsFd;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::thread;
use std::time::Duration;

use wayland_client::protocol::{
    wl_buffer::WlBuffer,
    wl_output::{Event as OutputEvent, Transform, WlOutput},
    wl_shm,
    wl_shm::WlShm,
    wl_shm_pool::WlShmPool,
};
use wayland_client::{Connection, Dispatch, EventQueue, QueueHandle, WEnum, delegate_noop};
use wayland_protocols_wlr::screencopy::v1::client::{
    zwlr_screencopy_frame_v1::{Event as FrameEvent, Flags, ZwlrScreencopyFrameV1},
    zwlr_screencopy_manager_v1::ZwlrScreencopyManagerV1,
};

use super::connect;
use super::outputs::{hangs, lies, output};
use crate::screen::text;

/// The shape the compositor gives a picture in: format, width, height and bytes a row.
#[derive(Clone, Copy, PartialEq)]
struct Layout(WEnum<wl_shm::Format>, u32, u32, u32);

/// Follows a screen: the compositor answers each request once something on it changed.
pub struct Eye {
    queue: EventQueue<Seen>,
    seen: Seen,
    copier: ZwlrScreencopyManagerV1,
    output: WlOutput,
    shm: WlShm,
    memory: File,
    buffer: Option<(WlBuffer, Layout)>,
    /// How often in a row the compositor could not copy the screen.
    failed: u32,
}

/// How many pictures in a row may fail.
const PATIENT: u32 = 20;

/// What the compositor said about the frame asked for.
#[derive(Default)]
struct Seen {
    layout: Option<Layout>,
    listed: bool,
    upside_down: bool,
    copied: Option<bool>,
    /// How the screen hangs, and its own width and height.
    hangs: Option<Transform>,
    pixels: [u32; 2],
}

impl Eye {
    /// Looks at the screen `on`, keeping its memory in `dir`.
    pub fn connect(socket: Option<&Path>, dir: &Path, on: u32) -> Result<Self, String> {
        let (globals, mut queue) = connect::<Seen>(socket)?;
        let handle = queue.handle();
        let path = dir.join("picture");
        let memory = File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path);
        // It stays as long as it is open, and another eye begins anew.
        fs::remove_file(&path).ok();
        let output = output(&globals, &handle, on)?;
        let mut seen = Seen::default();
        queue.roundtrip(&mut seen).map_err(text)?;
        Ok(Self {
            copier: globals.bind(&handle, 3..=3, ()).map_err(text)?,
            output,
            shm: globals.bind(&handle, 1..=1, ()).map_err(text)?,
            memory: memory.map_err(text)?,
            buffer: None,
            failed: 0,
            seen,
            queue,
        })
    }

    /// The screen, once it changed since the last call; the first time, at once.
    pub fn next(&mut self) -> Result<Option<(Vec<u8>, [u32; 2])>, String> {
        use wl_shm::Format as F;
        let handle = self.queue.handle();
        let Seen { hangs, pixels, .. } = self.seen;
        self.seen = Seen {
            hangs,
            pixels,
            ..Seen::default()
        };
        let frame = self.copier.capture_output(1, &self.output, &handle, ());
        while !self.seen.listed && self.seen.copied.is_none() {
            self.queue.blocking_dispatch(&mut self.seen).map_err(text)?;
        }
        if self.seen.copied.is_some() {
            frame.destroy();
            return self.fails();
        }
        let Some(layout @ Layout(WEnum::Value(format), width, height, stride)) = self.seen.layout
        else {
            return Err("the compositor offers no picture".to_owned());
        };
        if stride != width * 4
            || !matches!(
                format,
                F::Argb8888 | F::Xrgb8888 | F::Abgr8888 | F::Xbgr8888
            )
        {
            return Err(format!(
                "an unexpected picture: {width}x{height} {format:?}"
            ));
        }
        let bytes = stride * height;
        match &self.buffer {
            Some((buffer, before)) if *before == layout => frame.copy_with_damage(buffer),
            _ => {
                self.memory.set_len(bytes.into()).map_err(text)?;
                let signed = |value: u32| i32::try_from(value).map_err(text);
                let pool = self
                    .shm
                    .create_pool(self.memory.as_fd(), signed(bytes)?, &handle, ());
                let (w, h) = (signed(width)?, signed(height)?);
                let buffer = pool.create_buffer(0, w, h, signed(stride)?, format, &handle, ());
                pool.destroy();
                frame.copy(&buffer);
                self.buffer = Some((buffer, layout));
            }
        }
        while self.seen.copied.is_none() {
            self.queue.blocking_dispatch(&mut self.seen).map_err(text)?;
        }
        frame.destroy();
        if self.seen.copied != Some(true) {
            self.buffer = None;
            return self.fails();
        }
        self.failed = 0;
        let mut pixels = vec![0; bytes as usize];
        self.memory.read_exact_at(&mut pixels, 0).map_err(text)?;
        // Graphics cards give red first.
        let swapped = matches!(format, F::Abgr8888 | F::Xbgr8888);
        for [first, _, third, alpha] in pixels.as_chunks_mut::<4>().0 {
            if swapped {
                std::mem::swap(first, third);
            }
            // It means nothing in some of the formats.
            *alpha = 255;
        }
        if self.seen.upside_down {
            let rows = pixels.chunks(stride as usize).rev();
            pixels = rows.flatten().copied().collect();
        }
        let hangs = self.seen.hangs.unwrap_or(Transform::Normal);
        // Some compositors turn it themselves.
        let turned = lies(hangs) && self.seen.pixels == [height, width];
        if hangs == Transform::Normal || turned {
            return Ok(Some((pixels, [width, height])));
        }
        Ok(Some(upright(&pixels, [width, height], hangs)))
    }

    /// A screen that is being changed has no picture for a moment. One that is gone never again.
    fn fails(&mut self) -> Result<Option<(Vec<u8>, [u32; 2])>, String> {
        self.failed += 1;
        if self.failed > PATIENT {
            return Err("the compositor could not copy the screen".to_owned());
        }
        thread::sleep(Duration::from_millis(50));
        Ok(None)
    }
}

/// The picture of a screen of this `width` and height that hangs turned or mirrored, as who sits before
/// it sees it.
fn upright(pixels: &[u8], [width, height]: [u32; 2], hangs: Transform) -> (Vec<u8>, [u32; 2]) {
    use Transform as T;
    let pixels = pixels.as_chunks::<4>().0;
    let size = if lies(hangs) {
        [height, width]
    } else {
        [width, height]
    };
    let mut seen = Vec::with_capacity(pixels.len() * 4);
    for y in 0..size[1] {
        for x in 0..size[0] {
            let mirrored = matches!(
                hangs,
                T::Flipped | T::Flipped90 | T::Flipped180 | T::Flipped270
            );
            let x = if mirrored { size[0] - 1 - x } else { x };
            let [x, y] = match hangs {
                T::_90 | T::Flipped90 => [y, height - 1 - x],
                T::_180 | T::Flipped180 => [width - 1 - x, height - 1 - y],
                T::_270 | T::Flipped270 => [width - 1 - y, x],
                _ => [x, y],
            };
            let pixel = pixels.get((y * width + x) as usize);
            seen.extend_from_slice(pixel.unwrap_or(&[0, 0, 0, 255]));
        }
    }
    (seen, size)
}

impl Dispatch<WlOutput, ()> for Seen {
    fn event(
        seen: &mut Self,
        _: &WlOutput,
        event: OutputEvent,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let Some(hangs) = hangs(&event) {
            seen.hangs = Some(hangs);
        }
        if let OutputEvent::Mode { width, height, .. } = event {
            seen.pixels = [width, height].map(|side| side.max(0) as u32);
        }
    }
}

ignore_registry!(Seen);

impl Dispatch<ZwlrScreencopyFrameV1, ()> for Seen {
    fn event(
        seen: &mut Self,
        _: &ZwlrScreencopyFrameV1,
        event: FrameEvent,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            FrameEvent::Buffer {
                format,
                width,
                height,
                stride,
            } => {
                seen.layout = Some(Layout(format, width, height, stride));
            }
            FrameEvent::BufferDone => seen.listed = true,
            FrameEvent::Flags {
                flags: WEnum::Value(flags),
            } => {
                seen.upside_down = flags.contains(Flags::YInvert);
            }
            FrameEvent::Ready { .. } => seen.copied = Some(true),
            FrameEvent::Failed => seen.copied = Some(false),
            _ => {}
        }
    }
}

delegate_noop!(Seen: ignore WlShm);
delegate_noop!(Seen: ignore WlShmPool);
delegate_noop!(Seen: ignore WlBuffer);
delegate_noop!(Seen: ignore ZwlrScreencopyManagerV1);
