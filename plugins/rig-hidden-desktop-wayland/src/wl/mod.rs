//! Persistent in-process Wayland engine.
//!
//! Connects only to an explicit private Wayland Unix socket path, verifies a `HEADLESS-*`
//! output, owns a persistent virtual keyboard and virtual pointer, captures screenshots in
//! memory via `zwlr_screencopy_manager_v1`, and serves the isolated clipboard via
//! `zwlr_data_control_manager_v1`. Work runs serially on the engine's own thread.

pub mod keymap;
mod vkbd_proto;

use std::collections::HashMap;
use std::fs::File;
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::Receiver;
use std::thread;
use std::time::{Duration, Instant};

use wayland_client::backend::WaylandError;
use wayland_client::protocol::{
    wl_buffer, wl_keyboard, wl_output, wl_pointer, wl_registry, wl_seat, wl_shm, wl_shm_pool,
};
use wayland_client::{Connection, Dispatch, EventQueue, Proxy, QueueHandle, WEnum, delegate_noop};
use wayland_protocols_wlr::data_control::v1::client::{
    zwlr_data_control_device_v1, zwlr_data_control_manager_v1, zwlr_data_control_offer_v1,
    zwlr_data_control_source_v1,
};
use wayland_protocols_wlr::screencopy::v1::client::{
    zwlr_screencopy_frame_v1, zwlr_screencopy_manager_v1,
};
use wayland_protocols_wlr::virtual_pointer::v1::client::{
    zwlr_virtual_pointer_manager_v1, zwlr_virtual_pointer_v1,
};

use self::keymap::{KeyStroke, KeymapState};
use self::vkbd_proto::client::{zwp_virtual_keyboard_manager_v1, zwp_virtual_keyboard_v1};
use crate::engine::{Drive, Envelope, Screenshot, run_jobs};
use crate::error::DesktopError;
use crate::pixels::{ByteOrder, FrameSource, RawFrame};
use crate::preview::Pointer;
use crate::schema::{MAX_CLIPBOARD_BYTES, MouseButton, ScrollDir};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const CLIPBOARD_READ_TIMEOUT: Duration = Duration::from_secs(3);
const CLIPBOARD_SEND_TIMEOUT: Duration = Duration::from_secs(5);
const SCREENCOPY_TIMEOUT: Duration = Duration::from_secs(5);
/// How often a waiting viewer checks whether its frame is still wanted.
const WANTED_POLL: Duration = Duration::from_millis(100);
/// How often a waiting call checks whether it was stopped.
const CANCEL_POLL: Duration = Duration::from_millis(50);
/// Most clipboard transfers served at once; more are refused.
const MAX_CLIPBOARD_SENDERS: usize = 4;
/// Most MIME types kept for one external clipboard offer.
const MAX_OFFER_MIMES: usize = 64;
const MIME_UTF8: &str = "text/plain;charset=utf-8";
const MIME_UTF8_STRING: &str = "UTF8_STRING";
const MIME_PLAIN: &str = "text/plain";

fn failed(why: impl Into<String>) -> DesktopError {
    DesktopError::Failed(why.into())
}

/// Explicit private Wayland socket path; prevents accidental connection to the host desktop.
#[derive(Debug, Clone)]
pub struct PrivateSocket(pub PathBuf);

#[derive(Default)]
struct Globals {
    shm: Option<wl_shm::WlShm>,
    seat: Option<wl_seat::WlSeat>,
    output: Option<wl_output::WlOutput>,
    output_name: Option<String>,
    output_size: Option<[u32; 2]>,
    vkbd_mgr: Option<zwp_virtual_keyboard_manager_v1::ZwpVirtualKeyboardManagerV1>,
    vptr_mgr: Option<zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1>,
    screencopy_mgr: Option<zwlr_screencopy_manager_v1::ZwlrScreencopyManagerV1>,
    data_ctrl_mgr: Option<zwlr_data_control_manager_v1::ZwlrDataControlManagerV1>,
}

#[derive(Default)]
struct FrameCapture {
    format: Option<wl_shm::Format>,
    width: u32,
    height: u32,
    stride: u32,
    y_invert: bool,
    buffer_done: bool,
    ready: bool,
    failed: bool,
}

#[derive(Default)]
struct WlState {
    globals: Globals,
    capture: Option<FrameCapture>,
    offers: HashMap<u32, Vec<String>>,
    current_offer: Option<zwlr_data_control_offer_v1::ZwlrDataControlOfferV1>,
    own_source: Option<zwlr_data_control_source_v1::ZwlrDataControlSourceV1>,
    own_clipboard: Option<Arc<[u8]>>,
    own_clipboard_is_secret: bool,
    /// Set when the current clipboard text is replaced or dropped, so its senders give up.
    own_clipboard_gone: Arc<AtomicBool>,
    /// Clipboard transfers running now.
    senders: Arc<AtomicUsize>,
}

impl WlState {
    /// Forgets the clipboard text this engine offers and stops every transfer of it.
    fn drop_own_clipboard(&mut self) {
        self.own_clipboard_gone.store(true, Ordering::Release);
        self.own_clipboard_gone = Arc::default();
        self.own_source = None;
        self.own_clipboard = None;
        self.own_clipboard_is_secret = false;
    }
}

impl Drop for WlState {
    fn drop(&mut self) {
        self.drop_own_clipboard();
    }
}

delegate_noop!(WlState: ignore wl_shm::WlShm);
delegate_noop!(WlState: ignore wl_shm_pool::WlShmPool);
delegate_noop!(WlState: ignore wl_buffer::WlBuffer);
delegate_noop!(WlState: ignore wl_seat::WlSeat);
delegate_noop!(WlState: ignore zwp_virtual_keyboard_manager_v1::ZwpVirtualKeyboardManagerV1);
delegate_noop!(WlState: ignore zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1);
delegate_noop!(WlState: ignore zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1);
delegate_noop!(WlState: ignore zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1);
delegate_noop!(WlState: ignore zwlr_screencopy_manager_v1::ZwlrScreencopyManagerV1);
delegate_noop!(WlState: ignore zwlr_data_control_manager_v1::ZwlrDataControlManagerV1);

impl Dispatch<wl_registry::WlRegistry, ()> for WlState {
    fn event(
        state: &mut Self,
        registry: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        (): &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_registry::Event::Global {
            name,
            interface,
            version,
        } = event
        {
            match interface.as_str() {
                "wl_shm" if state.globals.shm.is_none() => {
                    state.globals.shm = Some(registry.bind(name, version.min(1), qh, ()));
                }
                "wl_seat" if state.globals.seat.is_none() => {
                    state.globals.seat = Some(registry.bind(name, version.min(7), qh, ()));
                }
                "wl_output" if state.globals.output.is_none() => {
                    state.globals.output = Some(registry.bind(name, version.min(4), qh, ()));
                }
                "zwp_virtual_keyboard_manager_v1" if state.globals.vkbd_mgr.is_none() => {
                    state.globals.vkbd_mgr = Some(registry.bind(name, 1, qh, ()));
                }
                "zwlr_virtual_pointer_manager_v1" if state.globals.vptr_mgr.is_none() => {
                    state.globals.vptr_mgr = Some(registry.bind(name, version.min(2), qh, ()));
                }
                "zwlr_screencopy_manager_v1" if state.globals.screencopy_mgr.is_none() => {
                    state.globals.screencopy_mgr =
                        Some(registry.bind(name, version.min(3), qh, ()));
                }
                "zwlr_data_control_manager_v1" if state.globals.data_ctrl_mgr.is_none() => {
                    state.globals.data_ctrl_mgr = Some(registry.bind(name, version.min(2), qh, ()));
                }
                _ => {}
            }
        }
    }
}

impl Dispatch<wl_output::WlOutput, ()> for WlState {
    fn event(
        state: &mut Self,
        _: &wl_output::WlOutput,
        event: wl_output::Event,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_output::Event::Name { name } => {
                state.globals.output_name = Some(name);
            }
            wl_output::Event::Mode {
                flags: WEnum::Value(flags),
                width,
                height,
                ..
            } if flags.contains(wl_output::Mode::Current) => {
                if let (Ok(w), Ok(h)) = (u32::try_from(width), u32::try_from(height)) {
                    state.globals.output_size = Some([w, h]);
                }
            }
            _ => {}
        }
    }
}

impl Dispatch<zwlr_screencopy_frame_v1::ZwlrScreencopyFrameV1, ()> for WlState {
    fn event(
        state: &mut Self,
        _: &zwlr_screencopy_frame_v1::ZwlrScreencopyFrameV1,
        event: zwlr_screencopy_frame_v1::Event,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let Some(cap) = state.capture.as_mut() else {
            return;
        };
        match event {
            zwlr_screencopy_frame_v1::Event::Buffer {
                format,
                width,
                height,
                stride,
            } => {
                if let WEnum::Value(fmt) = format {
                    cap.format = Some(fmt);
                }
                cap.width = width;
                cap.height = height;
                cap.stride = stride;
            }
            zwlr_screencopy_frame_v1::Event::BufferDone => {
                cap.buffer_done = true;
            }
            zwlr_screencopy_frame_v1::Event::Flags {
                flags: WEnum::Value(f),
            } => {
                cap.y_invert = f.contains(zwlr_screencopy_frame_v1::Flags::YInvert);
            }
            zwlr_screencopy_frame_v1::Event::Ready { .. } => {
                cap.ready = true;
            }
            zwlr_screencopy_frame_v1::Event::Failed => {
                cap.failed = true;
            }
            _ => {}
        }
    }
}

impl Dispatch<zwlr_data_control_device_v1::ZwlrDataControlDeviceV1, ()> for WlState {
    fn event(
        state: &mut Self,
        _: &zwlr_data_control_device_v1::ZwlrDataControlDeviceV1,
        event: zwlr_data_control_device_v1::Event,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            zwlr_data_control_device_v1::Event::DataOffer { id } => {
                state.offers.insert(id.id().protocol_id(), Vec::new());
            }
            zwlr_data_control_device_v1::Event::Selection { id } => {
                if let Some(old) = state.current_offer.take() {
                    state.offers.remove(&old.id().protocol_id());
                    old.destroy();
                }
                state.current_offer = id;
            }
            zwlr_data_control_device_v1::Event::PrimarySelection { id: Some(offer) } => {
                state.offers.remove(&offer.id().protocol_id());
                offer.destroy();
            }
            zwlr_data_control_device_v1::Event::Finished => {
                if let Some(old) = state.current_offer.take() {
                    old.destroy();
                }
                state.offers.clear();
            }
            _ => {}
        }
    }

    wayland_client::event_created_child!(WlState, zwlr_data_control_device_v1::ZwlrDataControlDeviceV1, [
        zwlr_data_control_device_v1::EVT_DATA_OFFER_OPCODE => (zwlr_data_control_offer_v1::ZwlrDataControlOfferV1, ()),
    ]);
}

impl Dispatch<zwlr_data_control_offer_v1::ZwlrDataControlOfferV1, ()> for WlState {
    fn event(
        state: &mut Self,
        offer: &zwlr_data_control_offer_v1::ZwlrDataControlOfferV1,
        event: zwlr_data_control_offer_v1::Event,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let zwlr_data_control_offer_v1::Event::Offer { mime_type } = event {
            let mimes = state.offers.entry(offer.id().protocol_id()).or_default();
            if mimes.len() < MAX_OFFER_MIMES {
                mimes.push(mime_type);
            }
        }
    }
}

impl Dispatch<zwlr_data_control_source_v1::ZwlrDataControlSourceV1, ()> for WlState {
    fn event(
        state: &mut Self,
        source: &zwlr_data_control_source_v1::ZwlrDataControlSourceV1,
        event: zwlr_data_control_source_v1::Event,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            zwlr_data_control_source_v1::Event::Send { fd, .. } => {
                // A request for a replaced source must never get the current text, which may
                // be a secret set since.
                let is_current = state
                    .own_source
                    .as_ref()
                    .is_some_and(|s| s.id() == source.id());
                let Some(bytes) = state.own_clipboard.clone().filter(|_| is_current) else {
                    return;
                };
                let senders = state.senders.clone();
                if senders.fetch_add(1, Ordering::AcqRel) >= MAX_CLIPBOARD_SENDERS {
                    senders.fetch_sub(1, Ordering::AcqRel);
                    return;
                }
                let gone = state.own_clipboard_gone.clone();
                let spawned = thread::Builder::new()
                    .name("hd-clip-send".to_owned())
                    .spawn({
                        let senders = senders.clone();
                        move || {
                            write_bounded(fd, &bytes, CLIPBOARD_SEND_TIMEOUT, &gone);
                            senders.fetch_sub(1, Ordering::AcqRel);
                        }
                    });
                if spawned.is_err() {
                    senders.fetch_sub(1, Ordering::AcqRel);
                }
            }
            zwlr_data_control_source_v1::Event::Cancelled => {
                let is_ours = state
                    .own_source
                    .as_ref()
                    .is_some_and(|s| s.id() == source.id());
                if is_ours {
                    state.drop_own_clipboard();
                }
                source.destroy();
            }
            _ => {}
        }
    }
}

/// The engine thread's connection, devices, and keymap.
pub struct Engine {
    conn: Connection,
    queue: EventQueue<WlState>,
    qh: QueueHandle<WlState>,
    state: WlState,
    shm: wl_shm::WlShm,
    output: wl_output::WlOutput,
    vkbd: zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1,
    vptr: zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1,
    screencopy_mgr: zwlr_screencopy_manager_v1::ZwlrScreencopyManagerV1,
    data_ctrl_mgr: zwlr_data_control_manager_v1::ZwlrDataControlManagerV1,
    data_device: zwlr_data_control_device_v1::ZwlrDataControlDeviceV1,
    keymap: KeymapState,
    started: Instant,
    width: u32,
    height: u32,
    pointer: Arc<Pointer>,
}

impl Engine {
    /// Connects to `socket`, verifies `HEADLESS-*` at `expected_size`, and creates persistent
    /// virtual input and clipboard devices.
    /// `pointer` follows its moves and buttons.
    pub fn connect(
        socket: &PrivateSocket,
        expected_size: [u32; 2],
        pointer: Arc<Pointer>,
    ) -> Result<Self, DesktopError> {
        let (conn, queue, state) = open(socket)?;
        let qh = queue.handle();
        let deadline = Instant::now() + CONNECT_TIMEOUT;
        let missing = |name: &str| failed(format!("compositor missing {name}"));
        let g = &state.globals;
        let shm = g.shm.clone().ok_or_else(|| missing("wl_shm"))?;
        let seat = g.seat.clone().ok_or_else(|| missing("wl_seat"))?;
        let output = g.output.clone().ok_or_else(|| missing("wl_output"))?;
        let vkbd_mgr = g
            .vkbd_mgr
            .clone()
            .ok_or_else(|| missing("zwp_virtual_keyboard_manager_v1"))?;
        let vptr_mgr = g
            .vptr_mgr
            .clone()
            .ok_or_else(|| missing("zwlr_virtual_pointer_manager_v1"))?;
        let screencopy_mgr = g
            .screencopy_mgr
            .clone()
            .ok_or_else(|| missing("zwlr_screencopy_manager_v1"))?;
        let data_ctrl_mgr = g
            .data_ctrl_mgr
            .clone()
            .ok_or_else(|| missing("zwlr_data_control_manager_v1"))?;
        let [width, height] = g.output_size.unwrap_or(expected_size);

        let vkbd = vkbd_mgr.create_virtual_keyboard(&seat, &qh, ());
        let vptr = if vptr_mgr.version() >= 2 {
            vptr_mgr.create_virtual_pointer_with_output(Some(&seat), Some(&output), &qh, ())
        } else {
            vptr_mgr.create_virtual_pointer(Some(&seat), &qh, ())
        };
        let data_device = data_ctrl_mgr.get_data_device(&seat, &qh, ());
        let mut engine = Self {
            conn,
            queue,
            qh,
            state,
            shm,
            output,
            vkbd,
            vptr,
            screencopy_mgr,
            data_ctrl_mgr,
            data_device,
            keymap: KeymapState::new(),
            started: Instant::now(),
            width,
            height,
            pointer,
        };
        engine.upload_keymap(deadline)?;
        Ok(engine)
    }

    fn destroy(&mut self) {
        self.vkbd.destroy();
        self.vptr.destroy();
        self.data_device.destroy();
        if let Some(src) = self.state.own_source.take() {
            src.destroy();
        }
        self.state.drop_own_clipboard();
        let _ = self.conn.flush();
    }

    fn now_ms(&self) -> u32 {
        (self.started.elapsed().as_millis() & 0xFFFF_FFFF) as u32
    }

    fn flush(&self, what: &str) -> Result<(), DesktopError> {
        self.conn
            .flush()
            .map_err(|e| failed(format!("Wayland flush after {what} failed: {e}")))
    }

    fn roundtrip(&mut self, deadline: Instant, what: &str) -> Result<(), DesktopError> {
        bounded_roundtrip(&self.conn, &mut self.queue, &mut self.state, deadline, what)
    }
}

impl Drive for Engine {
    fn size(&self) -> [u32; 2] {
        [self.width, self.height]
    }

    /// Runs queued jobs and dispatches Wayland events until the handle drops its sender.
    fn serve(mut self, rx: &Receiver<Envelope>, wake: &File) {
        loop {
            let _ = self.conn.flush();
            let _ = self.queue.dispatch_pending(&mut self.state);
            if !run_jobs(&mut self, rx) {
                self.destroy();
                return;
            }

            let Some(guard) = self.conn.prepare_read() else {
                continue;
            };
            let mut fds = [
                libc::pollfd {
                    fd: guard.connection_fd().as_raw_fd(),
                    events: libc::POLLIN,
                    revents: 0,
                },
                libc::pollfd {
                    fd: wake.as_raw_fd(),
                    events: libc::POLLIN,
                    revents: 0,
                },
            ];
            // SAFETY: `fds` is a valid stack array of 2 `pollfd` structs.
            let rc = unsafe { libc::poll(fds.as_mut_ptr(), 2, 500) };
            let wl_revents = fds.first().map_or(0, |f| f.revents);
            let wake_revents = fds.get(1).map_or(0, |f| f.revents);
            if rc > 0 && (wl_revents & libc::POLLIN) != 0 {
                match guard.read() {
                    Ok(_) => {
                        let _ = self.queue.dispatch_pending(&mut self.state);
                    }
                    Err(WaylandError::Io(ref io)) if io.kind() == ErrorKind::WouldBlock => {}
                    Err(_) => return,
                }
            } else {
                drop(guard);
                if rc > 0 && (wl_revents & (libc::POLLHUP | libc::POLLERR)) != 0 {
                    return;
                }
            }
            if rc > 0 && (wake_revents & libc::POLLIN) != 0 {
                drain(wake);
            }
        }
    }

    fn keymap(&mut self) -> &mut KeymapState {
        &mut self.keymap
    }

    fn upload_keymap(&mut self, deadline: Instant) -> Result<(), DesktopError> {
        let text = self.keymap.render_xkb_keymap();
        let fd = create_memfd("hd-keymap", text.as_bytes())?;
        let size = u32::try_from(text.len()).map_err(|_| failed("keymap too large"))?;
        self.vkbd
            .keymap(wl_keyboard::KeymapFormat::XkbV1 as u32, fd.as_fd(), size);
        self.roundtrip(deadline, "keymap upload")?;
        thread::sleep(Duration::from_millis(25));
        self.keymap.mark_uploaded();
        Ok(())
    }

    fn button(&mut self, button: MouseButton, pressed: bool) -> Result<(), DesktopError> {
        let state = if pressed {
            wl_pointer::ButtonState::Pressed
        } else {
            wl_pointer::ButtonState::Released
        };
        self.vptr.button(self.now_ms(), button.evdev_code(), state);
        self.vptr.frame();
        self.flush("button")?;
        self.pointer.button(button, pressed);
        Ok(())
    }

    fn wheel(&mut self, direction: ScrollDir) -> Result<(), DesktopError> {
        let (axis, sign) = match direction {
            ScrollDir::Up => (wl_pointer::Axis::VerticalScroll, -1i32),
            ScrollDir::Down => (wl_pointer::Axis::VerticalScroll, 1),
            ScrollDir::Left => (wl_pointer::Axis::HorizontalScroll, -1),
            ScrollDir::Right => (wl_pointer::Axis::HorizontalScroll, 1),
        };
        self.vptr.axis_source(wl_pointer::AxisSource::Wheel);
        self.vptr
            .axis_discrete(self.now_ms(), axis, f64::from(sign) * 15.0, sign);
        self.vptr.frame();
        self.flush("scroll")
    }

    /// Presses and releases `stroke` with its modifiers held.
    fn key(&mut self, stroke: KeyStroke) -> Result<(), DesktopError> {
        let t = self.now_ms();
        if stroke.mods != 0 {
            self.vkbd.modifiers(stroke.mods, 0, 0, 0);
        }
        self.vkbd
            .key(t, stroke.evdev, wl_keyboard::KeyState::Pressed as u32);
        self.vkbd.key(
            t.wrapping_add(1),
            stroke.evdev,
            wl_keyboard::KeyState::Released as u32,
        );
        if stroke.mods != 0 {
            self.vkbd.modifiers(0, 0, 0, 0);
        }
        self.flush("key")
    }

    /// Moves the pointer to `at`.
    fn move_to(&mut self, at: [u32; 2]) -> Result<(), DesktopError> {
        self.check_coords(at)?;
        let [x, y] = at;
        self.vptr
            .motion_absolute(self.now_ms(), x, y, self.width, self.height);
        self.vptr.frame();
        self.flush("pointer move")?;
        self.pointer.moved(at);
        Ok(())
    }

    /// Captures the whole output or the `[x, y, width, height]` region as a PNG.
    fn screenshot(&mut self, region: Option<[u32; 4]>) -> Result<Screenshot, DesktopError> {
        let frame = match region {
            None => self
                .screencopy_mgr
                .capture_output(1, &self.output, &self.qh, ()),
            Some([x, y, w, h]) => {
                if x.saturating_add(w) > self.width || y.saturating_add(h) > self.height {
                    return Err(DesktopError::InvalidArgs(format!(
                        "region [{x}, {y}, {w}, {h}] exceeds {}x{} screen",
                        self.width, self.height
                    )));
                }
                let int = |v: u32| {
                    i32::try_from(v).map_err(|_| {
                        DesktopError::InvalidArgs(format!("region value {v} overflows"))
                    })
                };
                self.screencopy_mgr.capture_output_region(
                    1,
                    &self.output,
                    int(x)?,
                    int(y)?,
                    int(w)?,
                    int(h)?,
                    &self.qh,
                    (),
                )
            }
        };
        let raw = capture(
            &self.conn,
            &mut self.queue,
            &mut self.state,
            &self.shm,
            &frame,
            None,
        )?
        .ok_or_else(|| failed("screencopy ended without a frame"))?;
        Ok(Screenshot {
            width: raw.width,
            height: raw.height,
            png_bytes: raw.to_png()?,
        })
    }

    /// Offers `text` as the isolated clipboard selection; a `secret` is never read back.
    fn clipboard_set(&mut self, text: String, secret: bool) -> Result<(), DesktopError> {
        if text.len() > MAX_CLIPBOARD_BYTES {
            return Err(DesktopError::InvalidArgs(format!(
                "clipboard text exceeds maximum {MAX_CLIPBOARD_BYTES} bytes"
            )));
        }
        if let Some(old) = self.state.own_source.take() {
            old.destroy();
        }
        self.state.drop_own_clipboard();
        let source = self.data_ctrl_mgr.create_data_source(&self.qh, ());
        for mime in [MIME_UTF8, MIME_UTF8_STRING, MIME_PLAIN] {
            source.offer(mime.to_owned());
        }
        self.state.own_clipboard = Some(Arc::from(text.into_bytes()));
        self.state.own_clipboard_is_secret = secret;
        self.state.own_source = Some(source.clone());
        self.data_device.set_selection(Some(&source));
        self.flush("clipboard set")
    }

    /// Reads the isolated clipboard's exact UTF-8 text.
    fn clipboard_get(&mut self) -> Result<String, DesktopError> {
        let deadline = Instant::now() + CLIPBOARD_READ_TIMEOUT;
        self.roundtrip(deadline, "clipboard read")?;
        let utf8 = |bytes: Vec<u8>| {
            String::from_utf8(bytes)
                .map_err(|e| failed(format!("clipboard did not contain valid UTF-8: {e}")))
        };
        if let Some(bytes) = &self.state.own_clipboard {
            if self.state.own_clipboard_is_secret {
                return Err(failed(
                    "clipboard currently holds an injected secret; refusing to echo it back",
                ));
            }
            return utf8(bytes.to_vec());
        }

        let Some(offer) = self.state.current_offer.clone() else {
            return Ok(String::new());
        };
        let mimes = self
            .state
            .offers
            .get(&offer.id().protocol_id())
            .cloned()
            .unwrap_or_default();
        let chosen = [MIME_UTF8, MIME_UTF8_STRING, MIME_PLAIN]
            .into_iter()
            .find(|wanted| mimes.iter().any(|m| m == wanted))
            .map(str::to_owned)
            .or_else(|| mimes.into_iter().find(|m| m.starts_with("text/plain")));
        let Some(mime) = chosen else {
            return Ok(String::new());
        };

        let (read_fd, write_fd) = make_pipe()?;
        offer.receive(mime, write_fd.as_fd());
        self.flush("clipboard receive")?;
        drop(write_fd);
        set_nonblocking(read_fd.as_fd())?;
        let mut out = Vec::new();
        let mut buf = [0u8; 4096];
        let mut reader = File::from(read_fd);
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() || !poll_one(reader.as_fd(), libc::POLLIN, remaining)? {
                return Err(failed(
                    "timed out waiting for clipboard owner to finish transfer",
                ));
            }
            match reader.read(&mut buf) {
                Ok(0) => return utf8(out),
                Ok(n) => {
                    if out.len().saturating_add(n) > MAX_CLIPBOARD_BYTES {
                        return Err(failed(format!(
                            "clipboard content exceeded maximum {MAX_CLIPBOARD_BYTES} bytes"
                        )));
                    }
                    out.extend_from_slice(buf.get(..n).unwrap_or_default());
                }
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => {}
                Err(e) => return Err(failed(format!("clipboard pipe read failed: {e}"))),
            }
        }
    }
}

/// Whether a viewer still wants the frame it is waiting for.
type Wanted<'a> = &'a dyn Fn() -> bool;

/// Copies `frame` into memory and destroys it. With `wanted`, waits for the output to change
/// first, for as long as `wanted` holds, and returns `None` once it does not.
fn capture(
    conn: &Connection,
    queue: &mut EventQueue<WlState>,
    state: &mut WlState,
    shm: &wl_shm::WlShm,
    frame: &zwlr_screencopy_frame_v1::ZwlrScreencopyFrameV1,
    wanted: Option<Wanted<'_>>,
) -> Result<Option<RawFrame>, DesktopError> {
    state.capture = Some(FrameCapture::default());
    let res = copy_frame(conn, queue, state, shm, frame, wanted);
    frame.destroy();
    state.capture = None;
    let _ = conn.flush();
    res
}

fn copy_frame(
    conn: &Connection,
    queue: &mut EventQueue<WlState>,
    state: &mut WlState,
    shm: &wl_shm::WlShm,
    frame: &zwlr_screencopy_frame_v1::ZwlrScreencopyFrameV1,
    wanted: Option<Wanted<'_>>,
) -> Result<Option<RawFrame>, DesktopError> {
    let flush = |what: &str| {
        conn.flush()
            .map_err(|e| failed(format!("Wayland flush after {what} failed: {e}")))
    };
    let qh = queue.handle();
    let deadline = Instant::now() + SCREENCOPY_TIMEOUT;
    flush("screencopy request")?;
    let (fmt, width, height, stride) = loop {
        dispatch_until_event(conn, queue, state, deadline, "screencopy buffer info")?;
        let cap = state
            .capture
            .as_ref()
            .ok_or_else(|| failed("internal capture state missing"))?;
        if cap.failed {
            return Err(failed("compositor failed screencopy frame"));
        }
        if let Some(fmt) = cap.format
            && (cap.buffer_done || frame.version() < 3)
        {
            break (fmt, cap.width, cap.height, cap.stride);
        }
    };
    let order = match fmt {
        wl_shm::Format::Argb8888 | wl_shm::Format::Xrgb8888 => ByteOrder::Bgrx,
        wl_shm::Format::Abgr8888 | wl_shm::Format::Xbgr8888 => ByteOrder::Rgbx,
        other => {
            return Err(failed(format!(
                "unsupported screencopy wl_shm format: {other:?}"
            )));
        }
    };

    let buf_len = usize::try_from(stride)
        .ok()
        .and_then(|s| usize::try_from(height).ok().and_then(|h| s.checked_mul(h)))
        .ok_or_else(|| failed("screencopy buffer dimensions overflow"))?;
    let int = |v: usize| i32::try_from(v).map_err(|_| failed("screencopy size overflow"));
    let pool_size = int(buf_len)?;
    let memfd = create_sized_memfd("hd-screencopy", buf_len)?;
    let pool = shm.create_pool(memfd.as_fd(), pool_size, &qh, ());
    let buffer = pool.create_buffer(
        0,
        int(width as usize)?,
        int(height as usize)?,
        int(stride as usize)?,
        fmt,
        &qh,
        (),
    );
    if wanted.is_some() {
        frame.copy_with_damage(&buffer);
    } else {
        frame.copy(&buffer);
    }
    let deadline = Instant::now() + SCREENCOPY_TIMEOUT;
    let ready = flush("screencopy copy").and_then(|()| {
        loop {
            match state.capture.as_ref() {
                None => break Err(failed("internal capture state missing")),
                Some(cap) if cap.failed => {
                    break Err(failed("compositor reported screencopy failure"));
                }
                Some(cap) if cap.ready => break Ok(true),
                Some(_) => {}
            }
            match wanted {
                Some(wanted) if !wanted() => break Ok(false),
                Some(_) => {
                    dispatch_within(conn, queue, state, WANTED_POLL, "screencopy damage")?;
                }
                None => dispatch_until_event(conn, queue, state, deadline, "screencopy ready")?,
            }
        }
    });
    let at = Instant::now();
    let y_invert = state.capture.as_ref().is_some_and(|c| c.y_invert);
    buffer.destroy();
    pool.destroy();
    if !ready? {
        return Ok(None);
    }

    let mut data = vec![0u8; buf_len];
    let mut file = File::from(memfd);
    file.seek(SeekFrom::Start(0))
        .and_then(|_| file.read_exact(&mut data))
        .map_err(|e| failed(format!("failed reading screencopy shm buffer: {e}")))?;
    Ok(Some(RawFrame {
        data,
        order,
        width,
        height,
        stride,
        y_invert,
        at,
    }))
}

/// A view-only connection to a desktop, apart from its [`Engine`], so that waiting for the
/// output to change never holds up the agent's input. It binds no input or clipboard device.
pub struct Viewer {
    conn: Connection,
    queue: EventQueue<WlState>,
    state: WlState,
    shm: wl_shm::WlShm,
    output: wl_output::WlOutput,
    screencopy_mgr: zwlr_screencopy_manager_v1::ZwlrScreencopyManagerV1,
    primed: bool,
}

impl Viewer {
    /// Connects to `socket` and verifies its `HEADLESS-*` output.
    pub fn connect(socket: &PrivateSocket) -> Result<Self, DesktopError> {
        let (conn, queue, state) = open(socket)?;
        let missing = |name: &str| failed(format!("compositor missing {name}"));
        let g = &state.globals;
        let shm = g.shm.clone().ok_or_else(|| missing("wl_shm"))?;
        let output = g.output.clone().ok_or_else(|| missing("wl_output"))?;
        let screencopy_mgr = g
            .screencopy_mgr
            .clone()
            .filter(|mgr| mgr.version() >= 2)
            .ok_or_else(|| missing("zwlr_screencopy_manager_v1 version 2"))?;
        Ok(Self {
            conn,
            queue,
            state,
            shm,
            output,
            screencopy_mgr,
            primed: false,
        })
    }
}

impl FrameSource for Viewer {
    fn next(&mut self, wanted: &dyn Fn() -> bool) -> Result<Option<RawFrame>, DesktopError> {
        let frame = self
            .screencopy_mgr
            .capture_output(1, &self.output, &self.queue.handle(), ());
        let raw = capture(
            &self.conn,
            &mut self.queue,
            &mut self.state,
            &self.shm,
            &frame,
            self.primed.then_some(wanted),
        )?;
        self.primed |= raw.is_some();
        Ok(raw)
    }
}

/// Connects to `socket`, binds its globals, and refuses any but a `HEADLESS-*` output.
fn open(
    socket: &PrivateSocket,
) -> Result<(Connection, EventQueue<WlState>, WlState), DesktopError> {
    let stream = UnixStream::connect(&socket.0).map_err(|e| {
        failed(format!(
            "Wayland connect `{}` failed: {e}",
            socket.0.display()
        ))
    })?;
    let conn = Connection::from_socket(stream)
        .map_err(|e| failed(format!("Wayland handshake failed: {e}")))?;
    let mut queue: EventQueue<WlState> = conn.new_event_queue();
    let qh = queue.handle();
    let mut state = WlState::default();

    let _registry = conn.display().get_registry(&qh, ());
    let deadline = Instant::now() + CONNECT_TIMEOUT;
    bounded_roundtrip(&conn, &mut queue, &mut state, deadline, "registry bind")?;
    bounded_roundtrip(&conn, &mut queue, &mut state, deadline, "output mode")?;

    let output_name = state.globals.output_name.as_deref().unwrap_or("<unnamed>");
    if !output_name.starts_with("HEADLESS-") {
        return Err(failed(format!(
            "refusing to drive non-headless output `{output_name}` (expected HEADLESS-*)"
        )));
    }
    Ok((conn, queue, state))
}

fn dispatch_until_event(
    conn: &Connection,
    queue: &mut EventQueue<WlState>,
    state: &mut WlState,
    deadline: Instant,
    what: &str,
) -> Result<(), DesktopError> {
    let remaining = deadline.saturating_duration_since(Instant::now());
    if dispatch_within(conn, queue, state, remaining, what)? {
        return Ok(());
    }
    Err(failed(format!("timed out waiting for {what}")))
}

/// Dispatches the events already queued, or those arriving within `timeout`; `false` when
/// none did.
fn dispatch_within(
    conn: &Connection,
    queue: &mut EventQueue<WlState>,
    state: &mut WlState,
    timeout: Duration,
    what: &str,
) -> Result<bool, DesktopError> {
    let dispatch_err = |e| failed(format!("{what}: Wayland dispatch failed: {e}"));
    if queue.dispatch_pending(state).map_err(dispatch_err)? > 0 {
        return Ok(true);
    }
    let Some(guard) = conn.prepare_read() else {
        queue.dispatch_pending(state).map_err(dispatch_err)?;
        return Ok(true);
    };
    if timeout.is_zero() || !poll_one(guard.connection_fd(), libc::POLLIN, timeout)? {
        return Ok(false);
    }
    match guard.read() {
        Ok(_) => {
            queue.dispatch_pending(state).map_err(dispatch_err)?;
            Ok(true)
        }
        Err(WaylandError::Io(ref io)) if io.kind() == ErrorKind::WouldBlock => Ok(true),
        Err(e) => Err(failed(format!("{what}: Wayland socket read failed: {e}"))),
    }
}

fn bounded_roundtrip(
    conn: &Connection,
    queue: &mut EventQueue<WlState>,
    state: &mut WlState,
    deadline: Instant,
    what: &str,
) -> Result<(), DesktopError> {
    use std::sync::atomic::{AtomicBool, Ordering};
    use wayland_client::protocol::wl_callback;

    struct SyncFlag(Arc<AtomicBool>);
    impl Dispatch<wl_callback::WlCallback, SyncFlag> for WlState {
        fn event(
            _: &mut Self,
            _: &wl_callback::WlCallback,
            event: wl_callback::Event,
            flag: &SyncFlag,
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if matches!(event, wl_callback::Event::Done { .. }) {
                flag.0.store(true, Ordering::Release);
            }
        }
    }

    let done = Arc::new(AtomicBool::new(false));
    let qh = queue.handle();
    let _cb = conn.display().sync(&qh, SyncFlag(done.clone()));
    conn.flush()
        .map_err(|e| failed(format!("{what}: Wayland flush failed: {e}")))?;
    while !done.load(Ordering::Acquire) {
        dispatch_until_event(conn, queue, state, deadline, what)?;
    }
    Ok(())
}

fn create_memfd(name: &str, contents: &[u8]) -> Result<OwnedFd, DesktopError> {
    let fd = create_sized_memfd(name, contents.len())?;
    let mut file = File::from(fd);
    file.write_all(contents)
        .and_then(|()| file.seek(SeekFrom::Start(0)))
        .map_err(|e| failed(format!("memfd `{name}` write failed: {e}")))?;
    Ok(OwnedFd::from(file))
}

fn create_sized_memfd(name: &str, size: usize) -> Result<OwnedFd, DesktopError> {
    let c_name = std::ffi::CString::new(name).map_err(|_| failed("memfd name contained NUL"))?;
    // SAFETY: `memfd_create` with a valid NUL-terminated name and `MFD_CLOEXEC`.
    let raw = unsafe { libc::memfd_create(c_name.as_ptr(), libc::MFD_CLOEXEC) };
    if raw < 0 {
        return Err(failed(format!(
            "memfd_create `{name}` failed: {}",
            std::io::Error::last_os_error()
        )));
    }
    // SAFETY: `raw` is a newly created valid fd owned by us.
    let file = File::from(unsafe { OwnedFd::from_raw_fd(raw) });
    let len = u64::try_from(size).map_err(|_| failed("memfd size overflow"))?;
    file.set_len(len)
        .map_err(|e| failed(format!("ftruncate memfd `{name}` failed: {e}")))?;
    Ok(OwnedFd::from(file))
}

pub(crate) fn make_pipe() -> Result<(OwnedFd, OwnedFd), DesktopError> {
    let (reader, writer) =
        std::io::pipe().map_err(|e| failed(format!("pipe creation failed: {e}")))?;
    Ok((reader.into(), writer.into()))
}

pub(crate) fn set_nonblocking(fd: BorrowedFd<'_>) -> Result<(), DesktopError> {
    let err = |what| {
        failed(format!(
            "{what} failed: {}",
            std::io::Error::last_os_error()
        ))
    };
    // SAFETY: `fd` is a valid open file descriptor.
    let flags = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_GETFL) };
    if flags < 0 {
        return Err(err("fcntl F_GETFL"));
    }
    // SAFETY: `fd` is a valid open file descriptor.
    if unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_SETFL, flags | libc::O_NONBLOCK) } < 0 {
        return Err(err("fcntl F_SETFL"));
    }
    Ok(())
}

/// Wakes the engine thread; a full pipe means it is already woken.
pub(crate) fn signal(wake: &File) {
    let _ = (&*wake).write(&[1]);
}

pub(crate) fn drain(wake: &File) {
    let mut buf = [0u8; 64];
    while matches!((&*wake).read(&mut buf), Ok(n) if n > 0) {}
}

/// Polls `fd` for `events`; `true` when ready, hung up, or in error before `timeout`. A signal
/// interrupting the wait resumes it for the time left, and a positive wait under a millisecond
/// waits one.
pub(crate) fn poll_one(
    fd: BorrowedFd<'_>,
    events: libc::c_short,
    timeout: Duration,
) -> Result<bool, DesktopError> {
    let deadline = Instant::now() + timeout;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        let ms = match left.as_millis() {
            0 if !left.is_zero() => 1,
            ms => i32::try_from(ms).unwrap_or(i32::MAX),
        };
        let mut pfd = libc::pollfd {
            fd: fd.as_raw_fd(),
            events,
            revents: 0,
        };
        // SAFETY: `pfd` is a valid single pollfd struct.
        let rc = unsafe { libc::poll(&mut pfd, 1, ms) };
        if rc >= 0 {
            return Ok(rc > 0 && (pfd.revents & (events | libc::POLLHUP | libc::POLLERR)) != 0);
        }
        let error = std::io::Error::last_os_error();
        if error.kind() != ErrorKind::Interrupted {
            return Err(failed(format!("poll failed: {error}")));
        }
        if left.is_zero() {
            return Ok(false);
        }
    }
}

/// Writes `bytes` to `fd` within `timeout` and reports whether all of them went. A reader
/// that stalls cannot hold the writing thread, or the bytes it holds, past `timeout`, and the
/// write gives up promptly once `gone` is set.
pub fn write_bounded(fd: OwnedFd, bytes: &[u8], timeout: Duration, gone: &AtomicBool) -> bool {
    if set_nonblocking(fd.as_fd()).is_err() {
        return false;
    }
    let deadline = Instant::now() + timeout;
    let mut file = File::from(fd);
    let mut rest = bytes;
    while !rest.is_empty() {
        if gone.load(Ordering::Acquire) {
            return false;
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return false;
        }
        match poll_one(file.as_fd(), libc::POLLOUT, left.min(CANCEL_POLL)) {
            Ok(true) => {}
            Ok(false) => continue,
            Err(_) => return false,
        }
        if gone.load(Ordering::Acquire) {
            return false;
        }
        match file.write(rest) {
            Ok(0) => return false,
            Ok(n) => rest = rest.get(n..).unwrap_or_default(),
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => {}
            Err(_) => return false,
        }
    }
    true
}
