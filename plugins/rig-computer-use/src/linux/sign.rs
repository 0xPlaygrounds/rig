//! Putting the fox on the screen, through wlr's layer shell, and hearing what the person does to her.
//!
//! Her surface is always as wide as the line, and takes the mouse only where she is. It has a thread
//! of its own that sleeps until the compositor or [`Sign::show`] says something.

use std::fs::File;
use std::io::{ErrorKind, Read, Write};
use std::os::fd::{AsFd, AsRawFd, BorrowedFd};
use std::os::unix::fs::FileExt;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::thread;
use std::time::{Duration, Instant};

use wayland_client::backend::WaylandError;
use wayland_client::protocol::{
    wl_buffer::WlBuffer,
    wl_compositor::WlCompositor,
    wl_keyboard::{self, KeyState, WlKeyboard},
    wl_pointer::{self, ButtonState, WlPointer},
    wl_region::WlRegion,
    wl_seat::{self, Capability, WlSeat},
    wl_shm::{Format, WlShm},
    wl_shm_pool::WlShmPool,
    wl_surface::WlSurface,
};
use wayland_client::{Connection, Dispatch, EventQueue, QueueHandle, WEnum, delegate_noop};
use wayland_protocols::wp::cursor_shape::v1::client::{
    wp_cursor_shape_device_v1::{Shape as Mouse, WpCursorShapeDeviceV1},
    wp_cursor_shape_manager_v1::WpCursorShapeManagerV1,
};
use wayland_protocols_wlr::layer_shell::v1::client::{
    zwlr_layer_shell_v1::{Layer, ZwlrLayerShellV1},
    zwlr_layer_surface_v1::{Anchor, Event as Placed, KeyboardInteractivity, ZwlrLayerSurfaceV1},
};

use super::connect;
use super::keys::{Keys, Press};
use super::paint::{ACROSS, BOX, DOWN, Painter};
use super::shortcuts::{
    hyprland_global_shortcut_v1::{self, HyprlandGlobalShortcutV1},
    hyprland_global_shortcuts_manager_v1::HyprlandGlobalShortcutsManagerV1,
};
use crate::face::Event;
use crate::fox::{Beside, HEAD_AT, Look, MARGIN, SCALE, SIDE};
use crate::screen::text;

/// The left button.
const LEFT: u32 = 272;
/// How long until she looks for a screen again when hers was unplugged.
const AGAIN: Duration = Duration::from_secs(2);
/// The most a line holds, in bytes.
const LONGEST: usize = 8_000;

/// The fox on the person's screen, until it is dropped.
pub struct Sign {
    looks: Sender<(Look, Sender<()>)>,
    /// A byte wakes the thread, as does its end.
    wake: UnixStream,
}

impl Sign {
    /// Has her thread put her on the screen of the compositor at `socket`, or else the person's own,
    /// keeping its memory in `dir`. `tell` is told what the person does, and when the compositor goes.
    pub fn appear(socket: Option<&Path>, dir: &Path, tell: Sender<Event>) -> Result<Self, String> {
        let (globals, queue) = connect::<Shape>(socket)?;
        let handle = queue.handle();
        let memory = File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .open(dir.join("fox"))
            .map_err(text)?;
        let bytes = ACROSS * DOWN * 4;
        memory.set_len(bytes as u64).map_err(text)?;
        let shm: WlShm = globals.bind(&handle, 1..=1, ()).map_err(text)?;
        let pool = shm.create_pool(memory.as_fd(), bytes as i32, &handle, ());
        let [wide, high] = [ACROSS, DOWN].map(|side| side as i32);
        let format = Format::Argb8888;
        let buffer = pool.create_buffer(0, wide, high, wide * 4, format, &handle, ());
        pool.destroy();
        let shape = Shape {
            compositor: globals.bind(&handle, 3..=4, ()).map_err(text)?,
            shell: globals.bind(&handle, 1..=4, ()).map_err(text)?,
            seat: globals.bind(&handle, 4..=7, ()).map_err(text)?,
            mice: globals.bind(&handle, 1..=1, ()).ok(),
            shortcuts: globals.bind(&handle, 1..=1, ()).ok(),
            buffer,
            memory,
            tell,
            surface: None,
            again: Some(Instant::now()),
            look: None,
            drawn: None,
            painter: None,
            pointer: None,
            typed: String::new(),
            can_type: false,
            keyboard: None,
            keys: None,
            has_keys: false,
            ending: None,
            repeat: (Duration::from_millis(600), Duration::from_millis(40)),
            held: None,
        };
        let (wake, woken) = UnixStream::pair().map_err(text)?;
        for end in [&wake, &woken] {
            end.set_nonblocking(true).map_err(text)?;
        }
        let (looks, shown) = channel();
        thread::Builder::new()
            .name("fox-screen".to_owned())
            .spawn(move || {
                let mut shape = shape;
                live(queue, &mut shape, &shown, woken).ok();
                shape.tell.send(Event::Over).ok();
            })
            .map_err(text)?;
        Ok(Self { looks, wake })
    }

    /// Shows her as `look`. When this returns the compositor has it, and if the line closed, whatever
    /// had the keys before has them again.
    pub fn show(&mut self, look: &Look) {
        let (tell, shown) = channel();
        self.looks.send((look.clone(), tell)).ok();
        self.wake.write_all(&[0]).ok();
        shown.recv_timeout(Duration::from_secs(1)).ok();
    }
}

/// Shows each of `looks` until there are no more, or the compositor is gone.
fn live(
    mut queue: EventQueue<Shape>,
    shape: &mut Shape,
    looks: &Receiver<(Look, Sender<()>)>,
    mut woken: UnixStream,
) -> Result<(), String> {
    let handle = queue.handle();
    if let Some(shortcuts) = &shape.shortcuts {
        let [id, app, about] = ["33", "rig", "Write a line to agent 33"].map(str::to_owned);
        shortcuts.register_shortcut(id, app, about, String::new(), &handle, ());
    }
    loop {
        queue.dispatch_pending(shape).map_err(text)?;
        let now = Instant::now();
        if shape.again.is_some_and(|again| again <= now) {
            shape.place(&handle);
        }
        shape.repeat(now);
        match looks.try_recv() {
            Ok((look, shown)) => {
                shape.turn(look, &handle);
                shape.draw(&handle);
                queue.roundtrip(shape).map_err(text)?;
                for _ in 0..10 {
                    if shape.is_open() || !shape.has_keys {
                        break;
                    }
                    thread::sleep(Duration::from_millis(20));
                    queue.roundtrip(shape).map_err(text)?;
                }
                shape.listen(&handle);
                shown.send(()).ok();
                continue;
            }
            Err(TryRecvError::Disconnected) => return Ok(()),
            Err(TryRecvError::Empty) => {}
        }
        shape.draw(&handle);
        let_wait(queue.flush())?;
        let Some(reading) = queue.prepare_read() else {
            continue;
        };
        let held = shape.held.map(|(_, next)| next);
        let until = held.into_iter().chain(shape.again).min();
        wait(
            [reading.connection_fd(), woken.as_fd()],
            until.map(|until| until.saturating_duration_since(Instant::now())),
        )?;
        let_wait(reading.read().map(drop))?;
        while woken.read(&mut [0; 64]).is_ok_and(|read| read > 0) {}
    }
}

/// Having nothing to read, or no room to write yet, is no failure.
fn let_wait(done: Result<(), WaylandError>) -> Result<(), String> {
    match done {
        Err(WaylandError::Io(why)) if why.kind() == ErrorKind::WouldBlock => Ok(()),
        done => done.map_err(text),
    }
}

/// Sleeps until one of `ends` has something to read, for at most `limit`.
fn wait(ends: [BorrowedFd<'_>; 2], limit: Option<Duration>) -> Result<(), String> {
    let mut ends = ends.map(|end| libc::pollfd {
        fd: end.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    });
    // Up to the next whole one, so as not to wake too early.
    let limit = limit.map_or(-1, |limit| {
        i32::try_from(limit.as_millis() + 1).unwrap_or(i32::MAX)
    });
    // SAFETY: it is given as many as there are, and they are open while they are borrowed.
    let told = unsafe { libc::poll(ends.as_mut_ptr(), ends.len() as libc::nfds_t, limit) };
    let why = std::io::Error::last_os_error();
    if told < 0 && why.kind() != ErrorKind::Interrupted {
        return Err(why.to_string());
    }
    Ok(())
}

/// Her surface, and what is typed into it.
struct Shape {
    compositor: WlCompositor,
    shell: ZwlrLayerShellV1,
    seat: WlSeat,
    mice: Option<WpCursorShapeManagerV1>,
    shortcuts: Option<HyprlandGlobalShortcutsManagerV1>,
    buffer: WlBuffer,
    memory: File,
    tell: Sender<Event>,
    /// On the screen, and whether the compositor gave it its place.
    surface: Option<(WlSurface, ZwlrLayerSurfaceV1, bool)>,
    /// When to put her on a screen again.
    again: Option<Instant>,
    look: Option<Look>,
    /// How she was last drawn, and with what typed.
    drawn: Option<(Look, String)>,
    painter: Option<Painter>,
    pointer: Option<(WlPointer, Option<WpCursorShapeDeviceV1>)>,
    typed: String,
    /// Whether there is a keyboard at all.
    can_type: bool,
    /// Listened to only while the line is open.
    keyboard: Option<WlKeyboard>,
    keys: Option<Keys>,
    /// Whether keys come here.
    has_keys: bool,
    /// The key that ends the line, and whether that sends it. It counts once it is let go of, so that
    /// nothing of the person's is left to come.
    ending: Option<(u32, bool)>,
    /// How long until a held key repeats, and then how often.
    repeat: (Duration, Duration),
    /// The key held, and when it types again.
    held: Option<(u32, Instant)>,
}

impl Shape {
    fn is_open(&self) -> bool {
        let look = self.look.as_ref();
        look.is_some_and(|look| look.beside == Beside::Line)
    }

    /// Asks for a place on the screen the person is at.
    fn place(&mut self, handle: &QueueHandle<Self>) {
        self.again = None;
        let surface = self.compositor.create_surface(handle, ());
        let name = "rig-computer".to_owned();
        let on = Layer::Overlay;
        let layer = self
            .shell
            .get_layer_surface(&surface, None, on, name, handle, ());
        layer.set_size((ACROSS / SCALE) as u32, (DOWN / SCALE) as u32);
        layer.set_anchor(Anchor::Bottom | Anchor::Right);
        let margin = MARGIN as i32;
        layer.set_margin(0, margin, margin, 0);
        layer.set_keyboard_interactivity(KeyboardInteractivity::None);
        // Clicks go through her until she is drawn.
        let nowhere = self.compositor.create_region(handle, ());
        surface.set_input_region(Some(&nowhere));
        nowhere.destroy();
        surface.set_buffer_scale(SCALE as i32);
        surface.commit();
        self.surface = Some((surface, layer, false));
        self.drawn = None;
    }

    /// Takes on another look.
    fn turn(&mut self, look: Look, handle: &QueueHandle<Self>) {
        let was_open = self.is_open();
        self.look = Some(look);
        if self.is_open() && !was_open {
            self.typed.clear();
            self.ending = None;
            self.listen(handle);
        }
    }

    /// Listens to the keyboard while the line is open, and not else.
    fn listen(&mut self, handle: &QueueHandle<Self>) {
        if self.is_open() && self.can_type {
            if self.keyboard.is_none() {
                self.keyboard = Some(self.seat.get_keyboard(handle, ()));
            }
        } else if let Some(keyboard) = self.keyboard.take() {
            keyboard.release();
            self.keys = None;
            self.held = None;
            self.has_keys = false;
        }
    }

    /// Draws her if there is anything new to see.
    fn draw(&mut self, handle: &QueueHandle<Self>) {
        let (Some((surface, layer, true)), Some(look)) = (&self.surface, &self.look) else {
            return;
        };
        let now = (look.clone(), self.typed.clone());
        if self.drawn.as_ref() == Some(&now) {
            return;
        }
        let painter = self.painter.get_or_insert_with(Painter::new);
        if self
            .memory
            .write_all_at(&painter.paint(look, &self.typed), 0)
            .is_err()
        {
            return;
        }
        let open = look.beside == Beside::Line;
        let was_open = self.drawn.as_ref();
        let was_open = was_open.is_some_and(|(look, _)| look.beside == Beside::Line);
        if open != was_open {
            layer.set_keyboard_interactivity(if open {
                KeyboardInteractivity::Exclusive
            } else {
                KeyboardInteractivity::None
            });
        }
        let region = self.compositor.create_region(handle, ());
        let logical = |pixels: usize| (pixels / SCALE) as i32;
        if look.hears {
            let [x, y, wide, high] = HEAD_AT.map(|side| side as i32);
            region.add(logical(ACROSS - SIDE) + x, y, wide, high);
        }
        if open {
            let wide = logical(ACROSS - SIDE);
            region.add(0, logical(BOX.start), wide, logical(BOX.len()));
        }
        surface.set_input_region(Some(&region));
        region.destroy();
        surface.attach(Some(&self.buffer), 0, 0);
        surface.damage_buffer(0, 0, ACROSS as i32, DOWN as i32);
        surface.commit();
        self.drawn = Some(now);
    }

    fn press(&mut self, key: u32) {
        let Some(keys) = self.keys.as_mut().filter(|_| self.ending.is_none()) else {
            return;
        };
        let press = keys.press(key);
        if !matches!(press, Press::Enter | Press::Escape) && !self.repeat.1.is_zero() {
            self.held = Some((key, Instant::now() + self.repeat.0));
        }
        match press {
            Press::Text(text) if self.typed.len() + text.len() <= LONGEST => {
                self.typed.push_str(&text);
            }
            Press::Text(_) => {}
            Press::Backspace => {
                self.typed.pop();
            }
            Press::Enter => self.ending = Some((key, true)),
            Press::Escape => self.ending = Some((key, false)),
        }
    }

    fn release(&mut self, key: u32) {
        self.held.take_if(|(held, _)| *held == key);
        if self.ending.is_some_and(|(ending, _)| ending == key) {
            self.end();
        }
    }

    /// Hands on the line once the key that ends it is up.
    fn end(&mut self) {
        self.held = None;
        if let Some((_, sends)) = self.ending.take() {
            let wrote = sends.then(|| self.typed.clone());
            self.tell.send(Event::Wrote(wrote)).ok();
        }
    }

    fn repeat(&mut self, now: Instant) {
        if let Some((key, next)) = self.held.filter(|(_, next)| *next <= now) {
            self.press(key);
            self.held = Some((key, next.max(now) + self.repeat.1));
        }
    }
}

impl Dispatch<ZwlrLayerSurfaceV1, ()> for Shape {
    fn event(
        shape: &mut Self,
        layer: &ZwlrLayerSurfaceV1,
        event: Placed,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            Placed::Configure { serial, .. } => {
                layer.ack_configure(serial);
                if let Some((.., placed)) = &mut shape.surface {
                    *placed = true;
                }
            }
            // Its screen is gone.
            Placed::Closed => {
                if let Some((surface, layer, _)) = shape.surface.take() {
                    layer.destroy();
                    surface.destroy();
                }
                shape.again = Some(Instant::now() + AGAIN);
            }
            _ => {}
        }
    }
}

impl Dispatch<WlSeat, ()> for Shape {
    fn event(
        shape: &mut Self,
        seat: &WlSeat,
        event: wl_seat::Event,
        (): &(),
        _: &Connection,
        handle: &QueueHandle<Self>,
    ) {
        let wl_seat::Event::Capabilities {
            capabilities: WEnum::Value(has),
        } = event
        else {
            return;
        };
        if !has.contains(Capability::Pointer) {
            if let Some((pointer, device)) = shape.pointer.take() {
                device.inspect(WpCursorShapeDeviceV1::destroy);
                pointer.release();
            }
        } else if shape.pointer.is_none() {
            let pointer = seat.get_pointer(handle, ());
            let mice = shape.mice.as_ref();
            let device = mice.map(|mice| mice.get_pointer(&pointer, handle, ()));
            shape.pointer = Some((pointer, device));
        }
        shape.can_type = has.contains(Capability::Keyboard);
        shape.listen(handle);
    }
}

impl Dispatch<WlPointer, ()> for Shape {
    fn event(
        shape: &mut Self,
        _: &WlPointer,
        event: wl_pointer::Event,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_pointer::Event::Enter { serial, .. } => {
                if let Some((_, Some(device))) = &shape.pointer {
                    device.set_shape(serial, Mouse::Pointer);
                }
            }
            // Once it is up again, so that no part of the click is left to come.
            wl_pointer::Event::Button {
                button: LEFT,
                state: WEnum::Value(ButtonState::Released),
                ..
            } => {
                shape.tell.send(Event::Called).ok();
            }
            _ => {}
        }
    }
}

impl Dispatch<WlKeyboard, ()> for Shape {
    fn event(
        shape: &mut Self,
        _: &WlKeyboard,
        event: wl_keyboard::Event,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        use wl_keyboard::Event as On;
        match event {
            On::Keymap { fd, size, .. } => {
                let mut map = vec![0; size as usize];
                let read = File::from(fd).read_exact_at(&mut map, 0);
                shape.keys = read.ok().and_then(|()| Keys::new(&map));
            }
            On::Enter { .. } => shape.has_keys = true,
            On::Leave { .. } => {
                shape.has_keys = false;
                shape.end();
            }
            On::Key {
                key,
                state: WEnum::Value(state),
                ..
            } => match state {
                KeyState::Pressed => shape.press(key),
                KeyState::Released => shape.release(key),
                _ => {}
            },
            On::Modifiers {
                mods_depressed,
                mods_latched,
                mods_locked,
                group,
                ..
            } => {
                if let Some(keys) = &mut shape.keys {
                    keys.modify([mods_depressed, mods_latched, mods_locked, group]);
                }
            }
            On::RepeatInfo { rate, delay } => {
                let ms = |ms: i32| Duration::from_millis(ms.max(0) as u64);
                let every = 1_000_i32.checked_div(rate).unwrap_or(0);
                shape.repeat = (ms(delay), ms(every));
            }
            _ => {}
        }
    }
}

impl Dispatch<HyprlandGlobalShortcutV1, ()> for Shape {
    fn event(
        shape: &mut Self,
        _: &HyprlandGlobalShortcutV1,
        event: hyprland_global_shortcut_v1::Event,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let hyprland_global_shortcut_v1::Event::Pressed { .. } = event {
            shape.tell.send(Event::Called).ok();
        }
    }
}

ignore_registry!(Shape);

delegate_noop!(Shape: ignore WlCompositor);
delegate_noop!(Shape: ignore WlRegion);
delegate_noop!(Shape: ignore WlShm);
delegate_noop!(Shape: ignore WlShmPool);
delegate_noop!(Shape: ignore WlBuffer);
delegate_noop!(Shape: ignore WlSurface);
delegate_noop!(Shape: ignore ZwlrLayerShellV1);
delegate_noop!(Shape: ignore WpCursorShapeManagerV1);
delegate_noop!(Shape: ignore WpCursorShapeDeviceV1);
delegate_noop!(Shape: ignore HyprlandGlobalShortcutsManagerV1);
