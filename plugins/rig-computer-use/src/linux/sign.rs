//! Putting the fox on the screen, through wlr's layer shell.

use std::fs::File;
use std::os::fd::AsFd;
use std::os::unix::fs::FileExt;
use std::path::Path;

use wayland_client::globals::GlobalListContents;
use wayland_client::protocol::{
    wl_buffer::WlBuffer, wl_compositor::WlCompositor, wl_region::WlRegion, wl_registry::WlRegistry,
    wl_shm::Format, wl_shm::WlShm, wl_shm_pool::WlShmPool, wl_surface::WlSurface,
};
use wayland_client::{Connection, Dispatch, EventQueue, Proxy, QueueHandle, delegate_noop};
use wayland_protocols_wlr::layer_shell::v1::client::{
    zwlr_layer_shell_v1::{Layer, ZwlrLayerShellV1},
    zwlr_layer_surface_v1::{Anchor, Event, KeyboardInteractivity, ZwlrLayerSurfaceV1},
};

use super::connect;
use crate::fox::{MARGIN, Mood, SCALE, SIDE, picture};
use crate::screen::text;

/// The fox on the person's screen, until it is dropped. Clicks go through it.
pub struct Sign {
    queue: EventQueue<Shape>,
    surface: WlSurface,
    buffer: WlBuffer,
    memory: File,
    mood: Option<Mood>,
}

#[derive(Default)]
struct Shape {
    placed: bool,
}

impl Sign {
    /// Puts it on the screen of the compositor at `socket`, or else the person's own, keeping its
    /// memory in `dir`.
    pub fn appear(socket: Option<&Path>, dir: &Path) -> Result<Self, String> {
        let (globals, mut queue) = connect::<Shape>(socket)?;
        let handle = queue.handle();
        let compositor: WlCompositor = globals.bind(&handle, 3..=4, ()).map_err(text)?;
        let shell: ZwlrLayerShellV1 = globals.bind(&handle, 1..=4, ()).map_err(text)?;
        let shm: WlShm = globals.bind(&handle, 1..=1, ()).map_err(text)?;
        let path = dir.join("fox");
        let memory = File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .open(path);
        let memory = memory.map_err(text)?;
        let bytes = SIDE * SIDE * 4;
        memory.set_len(bytes as u64).map_err(text)?;
        let pool = shm.create_pool(memory.as_fd(), bytes as i32, &handle, ());
        let (side, row) = (SIDE as i32, SIDE as i32 * 4);
        let buffer = pool.create_buffer(0, side, side, row, Format::Argb8888, &handle, ());
        pool.destroy();

        let surface = compositor.create_surface(&handle, ());
        let name = "rig-computer".to_owned();
        let layer = shell.get_layer_surface(&surface, None, Layer::Overlay, name, &handle, ());
        let logical = SIDE as u32 / SCALE as u32;
        layer.set_size(logical, logical);
        layer.set_anchor(Anchor::Bottom | Anchor::Right);
        let margin = MARGIN as i32;
        layer.set_margin(0, margin, margin, 0);
        layer.set_keyboard_interactivity(KeyboardInteractivity::None);
        let nowhere = compositor.create_region(&handle, ());
        surface.set_input_region(Some(&nowhere));
        surface.set_buffer_scale(SCALE as i32);
        surface.commit();
        let mut shape = Shape::default();
        while !shape.placed {
            queue.blocking_dispatch(&mut shape).map_err(text)?;
        }
        Ok(Self {
            queue,
            surface,
            buffer,
            memory,
            mood: None,
        })
    }

    pub fn show(&mut self, mood: Mood) {
        if self.mood == Some(mood) || self.memory.write_all_at(&picture(mood), 0).is_err() {
            return;
        }
        self.mood = Some(mood);
        self.surface.attach(Some(&self.buffer), 0, 0);
        self.surface.damage_buffer(0, 0, SIDE as i32, SIDE as i32);
        self.surface.commit();
        // Also takes in what the compositor said meanwhile. Without one there is no fox to care for.
        self.queue.roundtrip(&mut Shape::default()).ok();
    }
}

impl Dispatch<ZwlrLayerSurfaceV1, ()> for Shape {
    fn event(
        shape: &mut Self,
        layer: &ZwlrLayerSurfaceV1,
        event: Event,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let Event::Configure { serial, .. } = event {
            layer.ack_configure(serial);
            shape.placed = true;
        }
    }
}

impl Dispatch<WlRegistry, GlobalListContents> for Shape {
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

delegate_noop!(Shape: ignore WlCompositor);
delegate_noop!(Shape: ignore WlRegion);
delegate_noop!(Shape: ignore WlShm);
delegate_noop!(Shape: ignore WlShmPool);
delegate_noop!(Shape: ignore WlBuffer);
delegate_noop!(Shape: ignore WlSurface);
delegate_noop!(Shape: ignore ZwlrLayerShellV1);
