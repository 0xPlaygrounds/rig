//! The Wayland connection: screencopy, lazily created virtual input devices, and Hyprland's
//! global shortcut. Capture idioms follow `rig-hidden-desktop-wayland`.

use std::collections::HashMap;
use std::ffi::CStr;
use std::fs::File;
use std::io::{ErrorKind, Read, Seek, Write};
use std::os::fd::{AsFd, AsRawFd, FromRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::{Duration, Instant};

use rig_companion_proto::hud::Rect;
use rig_companion_proto::seat::{ScrollDir, ShortcutId};
use wayland_client::backend::WaylandError;
use wayland_client::protocol::{
    wl_buffer, wl_callback, wl_keyboard, wl_output, wl_pointer, wl_registry, wl_seat, wl_shm,
    wl_shm_pool,
};
use wayland_client::{Connection, Dispatch, EventQueue, Proxy, QueueHandle, WEnum, delegate_noop};
use wayland_protocols_wlr::screencopy::v1::client::{
    zwlr_screencopy_frame_v1, zwlr_screencopy_manager_v1,
};
use wayland_protocols_wlr::virtual_pointer::v1::client::{
    zwlr_virtual_pointer_manager_v1, zwlr_virtual_pointer_v1,
};

use crate::act::RawInput;

macro_rules! client_protocol {
    ($module:ident, $xml:literal) => {
        #[allow(
            dead_code,
            non_camel_case_types,
            non_snake_case,
            non_upper_case_globals,
            unused_imports,
            unused_variables,
            clippy::all
        )]
        mod $module {
            use wayland_client;
            use wayland_client::protocol::*;
            pub mod __interfaces {
                use wayland_client::protocol::__interfaces::*;
                wayland_scanner::generate_interfaces!($xml);
            }
            use self::__interfaces::*;
            wayland_scanner::generate_client_code!($xml);
        }
    };
}
client_protocol!(vkbd, "../protocols/virtual-keyboard-unstable-v1.xml");
client_protocol!(shortcuts, "protocols/hyprland-global-shortcuts-v1.xml");

use shortcuts::{hyprland_global_shortcut_v1, hyprland_global_shortcuts_manager_v1};
use vkbd::{zwp_virtual_keyboard_manager_v1, zwp_virtual_keyboard_v1};

/// How long the compositor may take to deliver a capture.
pub const CAPTURE: Duration = Duration::from_secs(2);
/// Largest buffer accepted from a compositor (an 8K output).
const MAX_CAPTURE: usize = 7680 * 4320 * 4;
/// Subpixel steps the absolute pointer is given per logical pixel.
const SUBPIXEL: f32 = 16.0;

/// An RGB image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Raster {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

impl Raster {
    /// The pixel at `(x, y)`.
    pub fn pixel(&self, x: u32, y: u32) -> Option<[u8; 3]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let at = (y as usize * self.width as usize + x as usize) * 3;
        self.rgb.get(at..at + 3)?.try_into().ok()
    }

    /// Averages `factor`×`factor` blocks, so a scale-2 output reads in logical pixels.
    pub fn shrink(self, factor: u32) -> Self {
        let (width, height) = (self.width / factor.max(1), self.height / factor.max(1));
        if factor <= 1 || width == 0 || height == 0 {
            return self;
        }
        let mut rgb = Vec::with_capacity(width as usize * height as usize * 3);
        let area = factor * factor;
        for y in 0..height {
            for x in 0..width {
                let mut sum = [0u32; 3];
                for dy in 0..factor {
                    for dx in 0..factor {
                        let px = self
                            .pixel(x * factor + dx, y * factor + dy)
                            .unwrap_or_default();
                        for (total, channel) in sum.iter_mut().zip(px) {
                            *total += u32::from(channel);
                        }
                    }
                }
                rgb.extend(sum.map(|total| (total / area) as u8));
            }
        }
        Self { width, height, rgb }
    }

    /// PNG bytes.
    pub fn png(&self) -> Result<Vec<u8>, String> {
        let mut out = Vec::new();
        let mut encoder = png::Encoder::new(&mut out, self.width, self.height);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        encoder
            .write_header()
            .and_then(|mut writer| {
                writer.write_image_data(&self.rgb)?;
                writer.finish()
            })
            .map_err(|e| format!("PNG encoding failed: {e}"))?;
        Ok(out)
    }
}

/// A registered shortcut went down (`pressed`) or up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Press {
    pub id: ShortcutId,
    pub pressed: bool,
    pub at_ms: u64,
}

#[derive(Default)]
struct Capture {
    /// Whose events these are: an abandoned frame's may still arrive.
    of: Option<zwlr_screencopy_frame_v1::ZwlrScreencopyFrameV1>,
    buffer: Option<(wl_shm::Format, u32, u32, u32)>,
    y_invert: bool,
    done: bool,
    ready: bool,
    failed: bool,
}

#[derive(Default)]
struct State {
    shm: Option<wl_shm::WlShm>,
    seat: Option<wl_seat::WlSeat>,
    outputs: HashMap<u32, (wl_output::WlOutput, Option<String>)>,
    vkbd: Option<zwp_virtual_keyboard_manager_v1::ZwpVirtualKeyboardManagerV1>,
    vptr: Option<zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1>,
    screencopy: Option<zwlr_screencopy_manager_v1::ZwlrScreencopyManagerV1>,
    shortcuts: Option<hyprland_global_shortcuts_manager_v1::HyprlandGlobalShortcutsManagerV1>,
    pressed: Vec<Press>,
    capture: Capture,
    synced: u32,
}

delegate_noop!(State: ignore wl_shm::WlShm);
delegate_noop!(State: ignore wl_shm_pool::WlShmPool);
delegate_noop!(State: ignore wl_buffer::WlBuffer);
delegate_noop!(State: ignore wl_seat::WlSeat);
delegate_noop!(State: ignore zwp_virtual_keyboard_manager_v1::ZwpVirtualKeyboardManagerV1);
delegate_noop!(State: ignore zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1);
delegate_noop!(State: ignore zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1);
delegate_noop!(State: ignore zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1);
delegate_noop!(State: ignore zwlr_screencopy_manager_v1::ZwlrScreencopyManagerV1);
delegate_noop!(State: ignore hyprland_global_shortcuts_manager_v1::HyprlandGlobalShortcutsManagerV1);

impl Dispatch<wl_registry::WlRegistry, ()> for State {
    fn event(
        state: &mut Self,
        registry: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        (): &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        match event {
            wl_registry::Event::Global {
                name,
                interface,
                version,
            } => match interface.as_str() {
                "wl_shm" => state.shm = Some(registry.bind(name, 1, qh, ())),
                "wl_seat" if state.seat.is_none() => {
                    state.seat = Some(registry.bind(name, version.min(7), qh, ()));
                }
                "wl_output" => {
                    let output = registry.bind(name, version.min(4), qh, name);
                    state.outputs.insert(name, (output, None));
                }
                "zwp_virtual_keyboard_manager_v1" => {
                    state.vkbd = Some(registry.bind(name, 1, qh, ()));
                }
                "zwlr_virtual_pointer_manager_v1" => {
                    state.vptr = Some(registry.bind(name, version.min(2), qh, ()));
                }
                "zwlr_screencopy_manager_v1" => {
                    state.screencopy = Some(registry.bind(name, version.min(3), qh, ()));
                }
                "hyprland_global_shortcuts_manager_v1" => {
                    state.shortcuts = Some(registry.bind(name, 1, qh, ()));
                }
                _ => {}
            },
            wl_registry::Event::GlobalRemove { name } => {
                state.outputs.remove(&name);
            }
            _ => {}
        }
    }
}

impl Dispatch<wl_output::WlOutput, u32> for State {
    fn event(
        state: &mut Self,
        _: &wl_output::WlOutput,
        event: wl_output::Event,
        global: &u32,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_output::Event::Name { name } = event
            && let Some(output) = state.outputs.get_mut(global)
        {
            output.1 = Some(name);
        }
    }
}

impl Dispatch<wl_callback::WlCallback, u32> for State {
    fn event(
        state: &mut Self,
        _: &wl_callback::WlCallback,
        event: wl_callback::Event,
        serial: &u32,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_callback::Event::Done { .. } = event {
            state.synced = state.synced.max(*serial);
        }
    }
}

impl Dispatch<hyprland_global_shortcut_v1::HyprlandGlobalShortcutV1, ShortcutId> for State {
    fn event(
        state: &mut Self,
        _: &hyprland_global_shortcut_v1::HyprlandGlobalShortcutV1,
        event: hyprland_global_shortcut_v1::Event,
        &id: &ShortcutId,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        use hyprland_global_shortcut_v1::Event;
        let pressed = match event {
            Event::Pressed { .. } => true,
            Event::Released { .. } => false,
        };
        state.pressed.push(Press { id, pressed, at_ms: crate::now_ms() });
    }
}

impl Dispatch<zwlr_screencopy_frame_v1::ZwlrScreencopyFrameV1, ()> for State {
    fn event(
        state: &mut Self,
        frame: &zwlr_screencopy_frame_v1::ZwlrScreencopyFrameV1,
        event: zwlr_screencopy_frame_v1::Event,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        use zwlr_screencopy_frame_v1::{Event, Flags};
        let capture = &mut state.capture;
        if capture.of.as_ref() != Some(frame) {
            return;
        }
        match event {
            Event::Buffer {
                format: WEnum::Value(format),
                width,
                height,
                stride,
            } => capture.buffer = Some((format, width, height, stride)),
            Event::BufferDone => capture.done = true,
            Event::Flags {
                flags: WEnum::Value(flags),
            } => capture.y_invert = flags.contains(Flags::YInvert),
            Event::Ready { .. } => capture.ready = true,
            Event::Failed => capture.failed = true,
            _ => {}
        }
    }
}

/// A capture on its way. Dropping it gives it up.
pub struct Copying {
    frame: zwlr_screencopy_frame_v1::ZwlrScreencopyFrameV1,
    into: Option<Memory>,
}

/// The shared memory a frame is copied into.
struct Memory {
    file: File,
    pool: wl_shm_pool::WlShmPool,
    buffer: wl_buffer::WlBuffer,
    format: wl_shm::Format,
    width: u32,
    height: u32,
    stride: u32,
}

impl Drop for Copying {
    fn drop(&mut self) {
        if let Some(memory) = &self.into {
            memory.buffer.destroy();
            memory.pool.destroy();
        }
        self.frame.destroy();
    }
}

/// The connection and its queue.
pub struct Engine {
    conn: Connection,
    queue: EventQueue<State>,
    qh: QueueHandle<State>,
    state: State,
    serial: u32,
}

impl Engine {
    /// Connects to exactly `socket`, never to a display of the environment's choosing.
    pub fn connect(socket: &Path) -> Result<Self, String> {
        let stream = UnixStream::connect(socket)
            .map_err(|e| format!("Wayland socket {}: {e}", socket.display()))?;
        let conn = Connection::from_socket(stream).map_err(|e| format!("Wayland: {e}"))?;
        let queue = conn.new_event_queue();
        let qh = queue.handle();
        let _registry = conn.display().get_registry(&qh, ());
        let mut engine = Self {
            conn,
            queue,
            qh,
            state: State::default(),
            serial: 0,
        };
        // Globals, then their first events.
        engine.sync(Duration::from_secs(5))?;
        engine.sync(Duration::from_secs(5))?;
        Ok(engine)
    }

    /// Whether every output is a `HEADLESS-*` one, and there is one.
    pub fn headless_only(&self) -> bool {
        let headless = |name: &Option<String>| {
            name.as_deref().is_some_and(|name| name.starts_with("HEADLESS-"))
        };
        !self.state.outputs.is_empty() && self.state.outputs.values().all(|(_, name)| headless(name))
    }

    /// Whether the compositor can capture and be driven.
    pub fn missing(&self) -> Option<&'static str> {
        let State {
            shm,
            seat,
            vkbd,
            vptr,
            screencopy,
            ..
        } = &self.state;
        [
            (shm.is_none(), "wl_shm"),
            (seat.is_none(), "wl_seat"),
            (vkbd.is_none(), "zwp_virtual_keyboard_manager_v1"),
            (vptr.is_none(), "zwlr_virtual_pointer_manager_v1"),
            (screencopy.is_none(), "zwlr_screencopy_manager_v1"),
        ]
        .into_iter()
        .find_map(|(missing, name)| missing.then_some(name))
    }

    /// Registers every shortcut; whether the compositor offers them.
    pub fn register_shortcuts(&mut self) -> bool {
        let Some(manager) = &self.state.shortcuts else {
            return false;
        };
        for id in ShortcutId::ALL {
            let (what, trigger) = match id {
                ShortcutId::Stop => ("Stop the companion (press twice)", "Escape"),
                ShortcutId::VoiceToggle => ("Voice: open or close the microphone", ""),
                ShortcutId::VoicePtt => ("Voice: talk while held", ""),
                ShortcutId::VoiceInterrupt => ("Voice: be quiet", ""),
            };
            manager.register_shortcut(
                id.name().to_owned(),
                "rig-companion".to_owned(),
                what.to_owned(),
                trigger.to_owned(),
                &self.qh,
                id,
            );
        }
        self.conn.flush().is_ok()
    }

    /// The descriptor to poll.
    pub fn fd(&self) -> RawFd {
        self.conn.as_fd().as_raw_fd()
    }

    /// Whether [`pump`](Self::pump) has shortcuts to report already.
    pub fn has_presses(&self) -> bool {
        !self.state.pressed.is_empty()
    }

    /// Handles what arrived, without waiting; the shortcuts pressed and released since.
    pub fn pump(&mut self) -> Result<Vec<Press>, String> {
        self.turn(Duration::ZERO)?;
        Ok(std::mem::take(&mut self.state.pressed))
    }

    /// Reads and dispatches once, waiting at most `wait` for something to read.
    fn turn(&mut self, wait: Duration) -> Result<(), String> {
        let gone = |e: &dyn std::fmt::Display| format!("the compositor connection failed: {e}");
        let dispatched = self
            .queue
            .dispatch_pending(&mut self.state)
            .map_err(|e| gone(&e))?;
        self.conn.flush().map_err(|e| gone(&e))?;
        let Some(guard) = self.conn.prepare_read() else {
            return Ok(());
        };
        let wait = if dispatched > 0 { Duration::ZERO } else { wait };
        let mut fd = libc::pollfd {
            fd: guard.connection_fd().as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        let ms = i32::try_from(wait.as_micros().div_ceil(1000)).unwrap_or(i32::MAX);
        // SAFETY: `fd` is one valid pollfd.
        if unsafe { libc::poll(&mut fd, 1, ms) } <= 0 {
            return Ok(());
        }
        match guard.read() {
            Ok(_) => {}
            Err(WaylandError::Io(e)) if e.kind() == ErrorKind::WouldBlock => {}
            Err(e) => return Err(gone(&e)),
        }
        self.queue
            .dispatch_pending(&mut self.state)
            .map_err(|e| gone(&e))?;
        Ok(())
    }

    fn until<T>(
        &mut self,
        limit: Duration,
        what: &str,
        mut read: impl FnMut(&State) -> Option<T>,
    ) -> Result<T, String> {
        let deadline = Instant::now() + limit;
        loop {
            if let Some(value) = read(&self.state) {
                return Ok(value);
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(format!("timed out waiting for {what}"));
            }
            self.turn(left)?;
        }
    }

    /// Returns once the compositor processed everything sent so far.
    pub fn sync(&mut self, limit: Duration) -> Result<(), String> {
        self.serial += 1;
        let serial = self.serial;
        let _callback = self.conn.display().sync(&self.qh, serial);
        self.until(limit, "the compositor", |state| {
            (state.synced >= serial).then_some(())
        })
    }

    fn output(&self, name: &str) -> Option<&wl_output::WlOutput> {
        self.state
            .outputs
            .values()
            .find(|(_, known)| known.as_deref() == Some(name))
            .map(|(output, _)| output)
    }

    fn flush(&self) -> Result<(), String> {
        self.conn
            .flush()
            .map_err(|e| format!("the compositor connection failed: {e}"))
    }

    /// Asks for `[x, y, w, h]` of `output` in its own logical pixels, without the cursor. The
    /// caller keeps the connection pumped and asks [`copied`](Self::copied) after each turn, so
    /// that a slow compositor never keeps it from hearing anything else.
    pub fn capture(&mut self, output: &str, [x, y, w, h]: [i32; 4]) -> Result<Copying, String> {
        let target = self.output(output).ok_or_else(|| format!("no output `{output}`"))?;
        let manager = self.state.screencopy.as_ref().ok_or("no screencopy")?;
        let frame = manager.capture_output_region(0, target, x, y, w, h, &self.qh, ());
        self.state.capture = Capture { of: Some(frame.clone()), ..Capture::default() };
        let copying = Copying { frame, into: None };
        self.flush()?;
        Ok(copying)
    }

    /// The captured pixels, once the compositor delivered them.
    pub fn copied(&mut self, copying: &mut Copying) -> Result<Option<Raster>, String> {
        let Capture { buffer, done, ready, failed, y_invert, .. } = self.state.capture;
        if failed {
            return Err("the compositor refused the capture".to_owned());
        }
        if let Some(memory) = &mut copying.into {
            return if ready { memory.read(y_invert).map(Some) } else { Ok(None) };
        }
        let Some((format, width, height, stride)) =
            buffer.filter(|_| done || copying.frame.version() < 3)
        else {
            return Ok(None);
        };
        let len = stride as usize * height as usize;
        if len == 0 || len > MAX_CAPTURE || (stride as usize) < width as usize * 4 {
            return Err(format!("unusable capture buffer {width}x{height}"));
        }
        let int = |v: u32| i32::try_from(v).map_err(|_| "capture too large".to_owned());
        let file = memfd(c"rig-companion-capture", len)?;
        let shm = self.state.shm.as_ref().ok_or("no wl_shm")?;
        let pool = shm.create_pool(file.as_fd(), int(len as u32)?, &self.qh, ());
        let (w, h, line) = (int(width)?, int(height)?, int(stride)?);
        let buffer = pool.create_buffer(0, w, h, line, format, &self.qh, ());
        copying.frame.copy(&buffer);
        copying.into = Some(Memory { file, pool, buffer, format, width, height, stride });
        self.flush()?;
        Ok(None)
    }

    /// Creates a virtual keyboard and pointer bound to `output`, whose logical area is `area`.
    /// They exist only while Drive is armed.
    pub fn devices(&mut self, output: &str, area: Rect) -> Result<WlInput, String> {
        let target = self.output(output).ok_or_else(|| format!("no output `{output}`"))?;
        let State {
            seat, vkbd, vptr, ..
        } = &self.state;
        let (Some(seat), Some(vkbd), Some(vptr)) = (seat, vkbd, vptr) else {
            return Err("the compositor offers no virtual input".to_owned());
        };
        let pointer = if vptr.version() >= 2 {
            vptr.create_virtual_pointer_with_output(Some(seat), Some(target), &self.qh, ())
        } else {
            vptr.create_virtual_pointer(Some(seat), &self.qh, ())
        };
        Ok(WlInput {
            keyboard: vkbd.create_virtual_keyboard(seat, &self.qh, ()),
            pointer,
            conn: self.conn.clone(),
            area,
            started: Instant::now(),
        })
    }
}

impl Memory {
    fn read(&mut self, y_invert: bool) -> Result<Raster, String> {
        let (width, height, stride) = (self.width, self.height, self.stride as usize);
        let mut raw = vec![0u8; stride * height as usize];
        self.file
            .rewind()
            .and_then(|()| self.file.read_exact(&mut raw))
            .map_err(|e| format!("capture memory: {e}"))?;
        let blue_first = match self.format {
            wl_shm::Format::Argb8888 | wl_shm::Format::Xrgb8888 => true,
            wl_shm::Format::Abgr8888 | wl_shm::Format::Xbgr8888 => false,
            other => return Err(format!("unsupported capture format {other:?}")),
        };
        let mut rgb = Vec::with_capacity(width as usize * height as usize * 3);
        for row in 0..height as usize {
            let row = if y_invert { height as usize - 1 - row } else { row };
            let start = row * stride;
            let line = raw
                .get(start..start + width as usize * 4)
                .ok_or("short capture buffer")?;
            for &[a, b, c, _] in line.as_chunks::<4>().0 {
                rgb.extend(if blue_first { [c, b, a] } else { [a, b, c] });
            }
        }
        Ok(Raster { width, height, rgb })
    }
}

/// Live virtual devices; dropping them destroys them.
pub struct WlInput {
    keyboard: zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1,
    pointer: zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1,
    conn: Connection,
    area: Rect,
    started: Instant,
}

impl WlInput {
    fn time(&self) -> u32 {
        (self.started.elapsed().as_millis() & 0xFFFF_FFFF) as u32
    }

    fn flush(&self) -> Result<(), String> {
        self.conn
            .flush()
            .map_err(|e| format!("the compositor connection failed: {e}"))
    }
}

impl RawInput for WlInput {
    fn key(&mut self, code: u32, down: bool) -> Result<(), String> {
        let state = if down {
            wl_keyboard::KeyState::Pressed
        } else {
            wl_keyboard::KeyState::Released
        };
        self.keyboard.key(self.time(), code, state as u32);
        self.flush()
    }

    fn modifiers(&mut self, mask: u32) -> Result<(), String> {
        self.keyboard.modifiers(mask, 0, 0, 0);
        self.flush()
    }

    fn button(&mut self, code: u32, down: bool) -> Result<(), String> {
        let state = if down {
            wl_pointer::ButtonState::Pressed
        } else {
            wl_pointer::ButtonState::Released
        };
        self.pointer.button(self.time(), code, state);
        self.pointer.frame();
        self.flush()
    }

    fn motion(&mut self, [x, y]: [f32; 2]) -> Result<(), String> {
        let Rect { x: ox, y: oy, w, h } = self.area;
        let scaled = |v: f32, max: f32| (v.clamp(0.0, max) * SUBPIXEL).round() as u32;
        self.pointer.motion_absolute(
            self.time(),
            scaled(x - ox, w),
            scaled(y - oy, h),
            scaled(w, w).max(1),
            scaled(h, h).max(1),
        );
        self.pointer.frame();
        self.flush()
    }

    fn notch(&mut self, direction: ScrollDir) -> Result<(), String> {
        let (axis, sign) = match direction {
            ScrollDir::Up => (wl_pointer::Axis::VerticalScroll, -1),
            ScrollDir::Down => (wl_pointer::Axis::VerticalScroll, 1),
            ScrollDir::Left => (wl_pointer::Axis::HorizontalScroll, -1),
            ScrollDir::Right => (wl_pointer::Axis::HorizontalScroll, 1),
        };
        self.pointer.axis_source(wl_pointer::AxisSource::Wheel);
        self.pointer
            .axis_discrete(self.time(), axis, f64::from(sign) * 15.0, sign);
        self.pointer.frame();
        self.flush()
    }

    fn keymap(&mut self, text: &str) -> Result<(), String> {
        let mut memory = memfd(c"rig-companion-keymap", text.len())?;
        memory
            .write_all(text.as_bytes())
            .map_err(|e| format!("keymap memory: {e}"))?;
        self.keyboard.keymap(
            wl_keyboard::KeymapFormat::XkbV1 as u32,
            memory.as_fd(),
            text.len() as u32,
        );
        self.flush()
    }
}

impl Drop for WlInput {
    fn drop(&mut self) {
        self.keyboard.destroy();
        self.pointer.destroy();
        let _ = self.conn.flush();
    }
}

fn memfd(name: &CStr, len: usize) -> Result<File, String> {
    // SAFETY: `name` is NUL-terminated; the result is checked before use.
    let fd = unsafe { libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC) };
    if fd < 0 {
        return Err(format!("memfd: {}", std::io::Error::last_os_error()));
    }
    // SAFETY: `fd` is a new descriptor nothing else owns.
    let file = unsafe { File::from_raw_fd(fd) };
    file.set_len(len as u64).map_err(|e| format!("memfd: {e}"))?;
    Ok(file)
}
