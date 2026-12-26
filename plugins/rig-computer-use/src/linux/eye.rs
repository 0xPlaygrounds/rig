//! Seeing a screen, through wlr's screencopy.

use std::fs::File;
use std::os::fd::AsFd;
use std::os::unix::fs::FileExt;
use std::path::Path;

use wayland_client::globals::GlobalListContents;
use wayland_client::protocol::{
    wl_buffer::WlBuffer, wl_output::WlOutput, wl_registry::WlRegistry, wl_shm, wl_shm::WlShm,
    wl_shm_pool::WlShmPool,
};
use wayland_client::{Connection, Dispatch, EventQueue, Proxy, QueueHandle, WEnum, delegate_noop};
use wayland_protocols_wlr::screencopy::v1::client::{
    zwlr_screencopy_frame_v1::{Event as FrameEvent, Flags, ZwlrScreencopyFrameV1},
    zwlr_screencopy_manager_v1::ZwlrScreencopyManagerV1,
};

use super::connect;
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
}

/// What the compositor said about the frame asked for.
#[derive(Default)]
struct Seen {
    layout: Option<Layout>,
    listed: bool,
    upside_down: bool,
    copied: Option<bool>,
}

impl Eye {
    /// Looks at the first screen there, keeping its memory in `dir`.
    pub fn connect(socket: Option<&Path>, dir: &Path) -> Result<Self, String> {
        let (globals, queue) = connect::<Seen>(socket)?;
        let handle = queue.handle();
        let path = dir.join("picture");
        let memory = File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path);
        Ok(Self {
            copier: globals.bind(&handle, 3..=3, ()).map_err(text)?,
            output: globals.bind(&handle, 1..=1, ()).map_err(text)?,
            shm: globals.bind(&handle, 1..=1, ()).map_err(text)?,
            memory: memory.map_err(text)?,
            buffer: None,
            seen: Seen::default(),
            queue,
        })
    }

    /// The screen, once it changed since the last call; the first time, at once.
    pub fn next(&mut self) -> Result<Option<(Vec<u8>, [u32; 2])>, String> {
        use wl_shm::Format as F;
        let handle = self.queue.handle();
        self.seen = Seen::default();
        let frame = self.copier.capture_output(1, &self.output, &handle, ());
        while !self.seen.listed {
            self.queue.blocking_dispatch(&mut self.seen).map_err(text)?;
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
            return Err("the compositor could not copy the screen".to_owned());
        }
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
        Ok(Some((pixels, [width, height])))
    }
}

impl Dispatch<WlRegistry, GlobalListContents> for Seen {
    fn event(
        _: &mut Self,
        _: &WlRegistry,
        _: <WlRegistry as Proxy>::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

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

delegate_noop!(Seen: ignore WlOutput);
delegate_noop!(Seen: ignore WlShm);
delegate_noop!(Seen: ignore WlShmPool);
delegate_noop!(Seen: ignore WlBuffer);
delegate_noop!(Seen: ignore ZwlrScreencopyManagerV1);
