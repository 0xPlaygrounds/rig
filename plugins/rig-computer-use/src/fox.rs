//! The fox in the corner while an agent has the person's computer. Its glow says what it does.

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

use crate::screen::{connect, text};

/// Its head. `K` is the outline, `R` fur, `P` the inside of an ear, `W` the white of the face, `n`
/// the nose and `e` an eye.
const HEAD: [&str; 13] = [
    ".K............K.",
    ".KRK........KRK.",
    ".KRPK......KPRK.",
    ".KRPRKKKKKKRPRK.",
    ".KRRRRRRRRRRRRK.",
    "KRRRRRRRRRRRRRRK",
    "KRRReeRRRReeRRRK",
    "KRRReeRRRReeRRRK",
    "KRWWRRRRRRRRWWRK",
    ".KWWWWRRRRWWWWK.",
    "..KWWWWnnWWWWK..",
    "...KKWWWWWWKK...",
    ".....KKKKKK.....",
];
/// Buffer pixels a side of one of its pixels, and of the whole picture with its glow.
const DOT: usize = 4;
const SIDE: usize = 112;
/// Buffer pixels a logical one: sharp on dense screens.
const SCALE: i32 = 2;
/// How far from the corner, in logical pixels.
const MARGIN: i32 = 8;

/// What the agent is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mood {
    /// Waiting for the screen to settle.
    Looking,
    /// Using the mouse or keyboard.
    Acting,
    /// Deciding what to do next.
    Thinking,
    /// The person has it back.
    Stopped,
}

impl Mood {
    /// Its glow: red, green, blue and strength.
    fn glow(self) -> [f32; 4] {
        match self {
            Self::Looking => [120.0, 200.0, 255.0, 0.75],
            Self::Acting => [255.0, 150.0, 40.0, 0.95],
            Self::Thinking => [150.0, 130.0, 255.0, 0.45],
            Self::Stopped => [255.0, 60.0, 60.0, 0.95],
        }
    }

    /// The colour of the eye's pixel at `x` and `y` of the head.
    fn eye(self, x: usize, y: usize) -> [u8; 3] {
        const DARK: [u8; 3] = [30, 16, 12];
        match self {
            Self::Thinking if y == 6 => FUR,
            Self::Looking | Self::Stopped if y == 6 && (x == 4 || x == 10) => [255; 3],
            _ => DARK,
        }
    }
}

const FUR: [u8; 3] = [226, 112, 58];

/// The fox as blue, green, red and alpha, the colours multiplied by it as Wayland wants.
pub fn picture(mood: Mood) -> Vec<u8> {
    let [red, green, blue, strength] = mood.glow();
    let middle = (SIDE - 1) as f32 / 2.0;
    let (left, top) = ((SIDE - 16 * DOT) / 2, (SIDE - HEAD.len() * DOT) / 2);
    let mut pixels = Vec::with_capacity(SIDE * SIDE * 4);
    for y in 0..SIDE {
        for x in 0..SIDE {
            let dot = |at: usize, from: usize| at.checked_sub(from).map(|at| at / DOT);
            let part = dot(x, left).zip(dot(y, top)).and_then(|(x, y)| {
                let kind = HEAD.get(y)?.as_bytes().get(x)?;
                Some(match kind {
                    b'K' => [58, 29, 16],
                    b'R' => FUR,
                    b'P' => [255, 176, 150],
                    b'W' => [255, 241, 220],
                    b'n' => [30, 16, 12],
                    b'e' => mood.eye(x, y),
                    _ => return None,
                })
            });
            if let Some([red, green, blue]) = part {
                pixels.extend_from_slice(&[blue, green, red, 255]);
                continue;
            }
            let away = (x as f32 - middle).hypot(y as f32 - middle) / (SIDE as f32 / 2.0);
            let alpha = (1.0 - away).max(0.0).powf(1.4) * strength;
            pixels.extend([blue, green, red, 255.0].map(|part| (part * alpha) as u8));
        }
    }
    pixels
}

/// The fox on the person's screen, until it is dropped. Clicks go through it.
pub struct Fox {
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

impl Fox {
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
        layer.set_margin(0, MARGIN, MARGIN, 0);
        layer.set_keyboard_interactivity(KeyboardInteractivity::None);
        let nowhere = compositor.create_region(&handle, ());
        surface.set_input_region(Some(&nowhere));
        surface.set_buffer_scale(SCALE);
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
