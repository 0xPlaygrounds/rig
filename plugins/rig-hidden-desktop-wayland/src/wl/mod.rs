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
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use rig_harness::rig_core::tool::CancelToken;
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
use crate::error::DesktopError;
use crate::schema::{MAX_CLIPBOARD_BYTES, MAX_TYPE_CHARS, MouseButton, ScrollDir};

const READY_TIMEOUT: Duration = Duration::from_secs(10);
const CLIPBOARD_READ_TIMEOUT: Duration = Duration::from_secs(3);
const CLIPBOARD_SEND_TIMEOUT: Duration = Duration::from_secs(5);
const SCREENCOPY_TIMEOUT: Duration = Duration::from_secs(5);
const SHUTDOWN_JOIN_TIMEOUT: Duration = Duration::from_secs(2);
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

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Explicit private Wayland socket path; prevents accidental connection to the host desktop.
#[derive(Debug, Clone)]
pub struct PrivateSocket(pub PathBuf);

/// Encoded PNG screenshot returned from the Wayland engine.
#[derive(Debug, Clone)]
pub struct Screenshot {
    /// Captured width in pixels.
    pub width: u32,
    /// Captured height in pixels.
    pub height: u32,
    /// PNG-encoded RGB bytes.
    pub png_bytes: Vec<u8>,
}

/// Work for the engine thread, given the engine, or why it did not run.
type Job = Box<dyn FnOnce(Result<&mut Engine, DesktopError>) + Send>;

struct Envelope {
    job: Job,
    deadline: Instant,
}

/// Handle to the running Wayland engine thread. Callers share it without a lock across their
/// waits, so a slow command never holds up another caller or [`shutdown`](Self::shutdown).
pub struct EngineHandle {
    tx: Mutex<Option<Sender<Envelope>>>,
    wake: File,
    done_rx: Mutex<Receiver<()>>,
    join: Mutex<Option<JoinHandle<()>>>,
    /// Verified output width in pixels.
    pub width: u32,
    /// Verified output height in pixels.
    pub height: u32,
}

impl EngineHandle {
    /// Connects to `socket`, verifies `HEADLESS-*` at `expected_size`, creates persistent
    /// virtual input and clipboard devices, and spawns the engine thread.
    pub fn connect(socket: PrivateSocket, expected_size: [u32; 2]) -> Result<Self, DesktopError> {
        let (tx, rx) = mpsc::channel::<Envelope>();
        let (wake_rx, wake_tx) = make_pipe()?;
        set_nonblocking(wake_rx.as_fd())?;
        set_nonblocking(wake_tx.as_fd())?;
        let (ready_tx, ready_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel::<()>();
        let join = thread::Builder::new()
            .name("hd-wayland".to_owned())
            .spawn(move || {
                match Engine::connect(&socket, expected_size) {
                    Ok(engine) => {
                        let _ = ready_tx.send(Ok([engine.width, engine.height]));
                        engine.serve(&rx, &File::from(wake_rx));
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                    }
                }
                let _ = done_tx.send(());
            })
            .map_err(|e| failed(format!("failed to spawn Wayland engine thread: {e}")))?;

        match ready_rx.recv_timeout(READY_TIMEOUT) {
            Ok(Ok([width, height])) => Ok(Self {
                tx: Mutex::new(Some(tx)),
                wake: File::from(wake_tx),
                done_rx: Mutex::new(done_rx),
                join: Mutex::new(Some(join)),
                width,
                height,
            }),
            Ok(Err(e)) => {
                let _ = done_rx.recv_timeout(SHUTDOWN_JOIN_TIMEOUT);
                Err(e)
            }
            Err(_) => Err(failed("timed out waiting for Wayland engine readiness")),
        }
    }

    /// Runs `work` on the engine thread and waits for its result until `deadline`, plus a
    /// second of slack, or until `cancel` fires. Work still queued at `deadline`, or when
    /// `cancel` has fired, is refused without running, so a stopped call never acts.
    pub fn run<T: Send + 'static>(
        &self,
        deadline: Instant,
        cancel: &CancelToken,
        work: impl FnOnce(&mut Engine) -> Result<T, DesktopError> + Send + 'static,
    ) -> Result<T, DesktopError> {
        if cancel.is_cancelled() {
            return Err(DesktopError::Cancelled);
        }
        let (reply_tx, reply_rx) = mpsc::channel();
        let token = cancel.clone();
        let job: Job = Box::new(move |engine| {
            let result = engine.and_then(|engine| {
                if token.is_cancelled() {
                    return Err(DesktopError::Cancelled);
                }
                work(engine)
            });
            let _ = reply_tx.send(result);
        });
        let tx = lock(&self.tx)
            .clone()
            .ok_or_else(|| failed("Wayland engine is shut down"))?;
        tx.send(Envelope { job, deadline })
            .map_err(|_| failed("Wayland engine thread is no longer running"))?;
        drop(tx);
        signal(&self.wake);
        let end = deadline + Duration::from_secs(1);
        loop {
            if cancel.is_cancelled() {
                return Err(DesktopError::Cancelled);
            }
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(failed("Wayland engine command timed out"));
            }
            match reply_rx.recv_timeout(left.min(CANCEL_POLL)) {
                Ok(result) => return result,
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(failed("Wayland engine thread is no longer running"));
                }
            }
        }
    }

    /// Stops the engine thread with a bounded wait so close cannot hang indefinitely.
    pub fn shutdown(&self) {
        if lock(&self.tx).take().is_some() {
            signal(&self.wake);
        }
        let done = lock(&self.done_rx)
            .recv_timeout(SHUTDOWN_JOIN_TIMEOUT)
            .is_ok();
        let join = lock(&self.join).take();
        if done && let Some(join) = join {
            let _ = join.join();
        }
    }
}

impl Drop for EngineHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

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
}

impl Engine {
    fn connect(socket: &PrivateSocket, expected_size: [u32; 2]) -> Result<Self, DesktopError> {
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
        let deadline = Instant::now() + Duration::from_secs(5);
        bounded_roundtrip(&conn, &mut queue, &mut state, deadline, "registry bind")?;
        bounded_roundtrip(&conn, &mut queue, &mut state, deadline, "output mode")?;

        let output_name = state.globals.output_name.as_deref().unwrap_or("<unnamed>");
        if !output_name.starts_with("HEADLESS-") {
            return Err(failed(format!(
                "refusing to drive non-headless output `{output_name}` (expected HEADLESS-*)"
            )));
        }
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
        };
        engine.upload_keymap(deadline)?;
        Ok(engine)
    }

    /// Runs queued jobs and dispatches Wayland events until the handle drops its sender.
    fn serve(mut self, rx: &Receiver<Envelope>, wake: &File) {
        loop {
            let _ = self.conn.flush();
            let _ = self.queue.dispatch_pending(&mut self.state);
            loop {
                match rx.try_recv() {
                    Ok(Envelope { job, deadline }) if Instant::now() >= deadline => {
                        job(Err(failed(
                            "Wayland engine command expired before execution",
                        )));
                    }
                    Ok(Envelope { job, .. }) => job(Ok(&mut self)),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        self.destroy();
                        return;
                    }
                }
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

    fn dispatch(&mut self, deadline: Instant, what: &str) -> Result<(), DesktopError> {
        dispatch_until_event(&self.conn, &mut self.queue, &mut self.state, deadline, what)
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

    /// Presses and releases `stroke` with its modifiers held.
    pub fn key(&mut self, stroke: KeyStroke) -> Result<(), DesktopError> {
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

    /// Types `text`, uploading the keymap once per run of at most [`keymap::SLOTS`] distinct
    /// non-QWERTY characters, and stops at `deadline` or when `cancel` fires. Returns the
    /// number of characters typed.
    /// A `secret`'s refusal never names the character it refused.
    pub fn type_text(
        &mut self,
        text: &str,
        secret: bool,
        deadline: Instant,
        cancel: &CancelToken,
    ) -> Result<usize, DesktopError> {
        let chars = KeymapState::validate_text(text, secret)?;
        if chars.len() > MAX_TYPE_CHARS {
            return Err(DesktopError::InvalidArgs(format!(
                "`type` text exceeds maximum {MAX_TYPE_CHARS} characters"
            )));
        }
        let mut rest = chars.as_slice();
        while !rest.is_empty() {
            let (len, strokes) = self.keymap.plan(rest);
            if self.keymap.needs_upload() {
                self.upload_keymap(deadline)?;
            }
            for stroke in strokes {
                if cancel.is_cancelled() {
                    return Err(DesktopError::Cancelled);
                }
                if Instant::now() >= deadline {
                    return Err(failed("`type` deadline exceeded; stopping input"));
                }
                self.key(stroke)?;
                thread::sleep(Duration::from_millis(8));
            }
            rest = rest.get(len.max(1)..).unwrap_or_default();
        }
        Ok(chars.len())
    }

    fn check_coords(&self, [x, y]: [u32; 2]) -> Result<(), DesktopError> {
        if x >= self.width || y >= self.height {
            return Err(DesktopError::InvalidArgs(format!(
                "coordinates [{x}, {y}] out of bounds for {}x{} screen",
                self.width, self.height
            )));
        }
        Ok(())
    }

    /// Moves the pointer to `at`.
    pub fn move_to(&mut self, at: [u32; 2]) -> Result<(), DesktopError> {
        self.check_coords(at)?;
        let [x, y] = at;
        self.vptr
            .motion_absolute(self.now_ms(), x, y, self.width, self.height);
        self.vptr.frame();
        self.flush("pointer move")
    }

    fn button(&mut self, code: u32, state: wl_pointer::ButtonState) -> Result<(), DesktopError> {
        self.vptr.button(self.now_ms(), code, state);
        self.vptr.frame();
        self.flush("button")
    }

    /// Moves to `at` and clicks `button` `clicks` times, checking `cancel` before each press.
    pub fn click(
        &mut self,
        at: [u32; 2],
        button: MouseButton,
        clicks: u8,
        cancel: &CancelToken,
    ) -> Result<(), DesktopError> {
        self.move_to(at)?;
        thread::sleep(Duration::from_millis(12));
        let code = button.evdev_code();
        for i in 0..clicks {
            if i > 0 {
                thread::sleep(Duration::from_millis(45));
            }
            if cancel.is_cancelled() {
                return Err(DesktopError::Cancelled);
            }
            self.button(code, wl_pointer::ButtonState::Pressed)?;
            thread::sleep(Duration::from_millis(18));
            self.button(code, wl_pointer::ButtonState::Released)?;
        }
        Ok(())
    }

    /// Presses `button` at `from`, moves to `to` in steps, and releases; releases the button
    /// even if `cancel` fires mid-drag.
    pub fn drag(
        &mut self,
        from: [u32; 2],
        to: [u32; 2],
        button: MouseButton,
        cancel: &CancelToken,
    ) -> Result<(), DesktopError> {
        self.check_coords(to)?;
        self.move_to(from)?;
        thread::sleep(Duration::from_millis(15));
        if cancel.is_cancelled() {
            return Err(DesktopError::Cancelled);
        }
        let code = button.evdev_code();
        self.button(code, wl_pointer::ButtonState::Pressed)?;
        let ([fx, fy], [tx, ty]) = (from, to);
        let steps = 10;
        for step in 1..=steps {
            thread::sleep(Duration::from_millis(16));
            if cancel.is_cancelled() {
                let _ = self.button(code, wl_pointer::ButtonState::Released);
                return Err(DesktopError::Cancelled);
            }
            if let Err(e) = self.move_to([lerp(fx, tx, step, steps), lerp(fy, ty, step, steps)]) {
                let _ = self.button(code, wl_pointer::ButtonState::Released);
                return Err(e);
            }
        }
        thread::sleep(Duration::from_millis(40));
        self.button(code, wl_pointer::ButtonState::Released)
    }

    /// Moves to `at` and emits `amount` discrete wheel steps, stopping early if `cancel` fires.
    pub fn scroll(
        &mut self,
        at: [u32; 2],
        direction: ScrollDir,
        amount: u32,
        cancel: &CancelToken,
    ) -> Result<(), DesktopError> {
        self.move_to(at)?;
        thread::sleep(Duration::from_millis(10));
        let (axis, sign) = match direction {
            ScrollDir::Up => (wl_pointer::Axis::VerticalScroll, -1i32),
            ScrollDir::Down => (wl_pointer::Axis::VerticalScroll, 1),
            ScrollDir::Left => (wl_pointer::Axis::HorizontalScroll, -1),
            ScrollDir::Right => (wl_pointer::Axis::HorizontalScroll, 1),
        };
        for _ in 0..amount {
            if cancel.is_cancelled() {
                return Err(DesktopError::Cancelled);
            }
            self.vptr.axis_source(wl_pointer::AxisSource::Wheel);
            self.vptr
                .axis_discrete(self.now_ms(), axis, f64::from(sign) * 15.0, sign);
            self.vptr.frame();
            self.flush("scroll")?;
            thread::sleep(Duration::from_millis(10));
        }
        Ok(())
    }

    /// Captures the whole output or the `[x, y, width, height]` region as a PNG.
    pub fn screenshot(&mut self, region: Option<[u32; 4]>) -> Result<Screenshot, DesktopError> {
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
        self.state.capture = Some(FrameCapture::default());
        let res = self.finish_capture(&frame);
        frame.destroy();
        self.state.capture = None;
        res
    }

    fn finish_capture(
        &mut self,
        frame: &zwlr_screencopy_frame_v1::ZwlrScreencopyFrameV1,
    ) -> Result<Screenshot, DesktopError> {
        let deadline = Instant::now() + SCREENCOPY_TIMEOUT;
        self.flush("screencopy request")?;
        let (fmt, width, height, stride) = loop {
            self.dispatch(deadline, "screencopy buffer info")?;
            let cap = self
                .state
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

        let buf_len = usize::try_from(stride)
            .ok()
            .and_then(|s| usize::try_from(height).ok().and_then(|h| s.checked_mul(h)))
            .ok_or_else(|| failed("screencopy buffer dimensions overflow"))?;
        let int = |v: usize| i32::try_from(v).map_err(|_| failed("screencopy size overflow"));
        let pool_size = int(buf_len)?;
        let memfd = create_sized_memfd("hd-screencopy", buf_len)?;
        let pool = self.shm.create_pool(memfd.as_fd(), pool_size, &self.qh, ());
        let buffer = pool.create_buffer(
            0,
            int(width as usize)?,
            int(height as usize)?,
            int(stride as usize)?,
            fmt,
            &self.qh,
            (),
        );
        frame.copy(&buffer);
        let deadline = Instant::now() + SCREENCOPY_TIMEOUT;
        let wait_res = self.flush("screencopy copy").and_then(|()| {
            loop {
                self.dispatch(deadline, "screencopy ready")?;
                match self.state.capture.as_ref() {
                    None => break Err(failed("internal capture state missing")),
                    Some(cap) if cap.failed => {
                        break Err(failed("compositor reported screencopy failure"));
                    }
                    Some(cap) if cap.ready => break Ok(()),
                    Some(_) => {}
                }
            }
        });
        let y_invert = self.state.capture.as_ref().is_some_and(|c| c.y_invert);
        buffer.destroy();
        pool.destroy();
        wait_res?;

        let mut raw = vec![0u8; buf_len];
        let mut file = File::from(memfd);
        file.seek(SeekFrom::Start(0))
            .and_then(|_| file.read_exact(&mut raw))
            .map_err(|e| failed(format!("failed reading screencopy shm buffer: {e}")))?;
        let rgb = convert_shm_to_rgb(&raw, fmt, width, height, stride, y_invert)?;
        let png_bytes = encode_png_rgb(&rgb, width, height)?;
        Ok(Screenshot {
            width,
            height,
            png_bytes,
        })
    }

    /// Offers `text` as the isolated clipboard selection; a `secret` is never read back.
    pub fn clipboard_set(&mut self, text: String, secret: bool) -> Result<(), DesktopError> {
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
    pub fn clipboard_get(&mut self) -> Result<String, DesktopError> {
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

fn dispatch_until_event(
    conn: &Connection,
    queue: &mut EventQueue<WlState>,
    state: &mut WlState,
    deadline: Instant,
    what: &str,
) -> Result<(), DesktopError> {
    let dispatch_err = |e| failed(format!("{what}: Wayland dispatch failed: {e}"));
    if queue.dispatch_pending(state).map_err(dispatch_err)? > 0 {
        return Ok(());
    }
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return Err(failed(format!("timed out waiting for {what}")));
    }
    let Some(guard) = conn.prepare_read() else {
        queue.dispatch_pending(state).map_err(dispatch_err)?;
        return Ok(());
    };
    if !poll_one(guard.connection_fd(), libc::POLLIN, remaining)? {
        return Err(failed(format!("timed out waiting for {what}")));
    }
    match guard.read() {
        Ok(_) => {
            queue.dispatch_pending(state).map_err(dispatch_err)?;
            Ok(())
        }
        Err(WaylandError::Io(ref io)) if io.kind() == ErrorKind::WouldBlock => Ok(()),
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

fn lerp(a: u32, b: u32, step: u32, steps: u32) -> u32 {
    let (a, b) = (i64::from(a), i64::from(b));
    u32::try_from(a + (b - a) * i64::from(step) / i64::from(steps)).unwrap_or(0)
}

fn convert_shm_to_rgb(
    raw: &[u8],
    format: wl_shm::Format,
    width: u32,
    height: u32,
    stride: u32,
    y_invert: bool,
) -> Result<Vec<u8>, DesktopError> {
    let (w, h, stride) = (width as usize, height as usize, stride as usize);
    let row_bytes = w
        .checked_mul(4)
        .ok_or_else(|| failed("row bytes overflow"))?;
    if stride < row_bytes {
        return Err(failed(format!("invalid stride {stride} < {row_bytes}")));
    }
    let bgr_order = match format {
        wl_shm::Format::Argb8888 | wl_shm::Format::Xrgb8888 => true,
        wl_shm::Format::Abgr8888 | wl_shm::Format::Xbgr8888 => false,
        other => {
            return Err(failed(format!(
                "unsupported screencopy wl_shm format: {other:?}"
            )));
        }
    };
    let mut rgb = Vec::with_capacity(w.saturating_mul(h).saturating_mul(3));
    for row in 0..h {
        let src_row = if y_invert { h - 1 - row } else { row };
        let slice = src_row
            .checked_mul(stride)
            .and_then(|start| raw.get(start..start.checked_add(row_bytes)?))
            .ok_or_else(|| failed("screencopy buffer shorter than stride*height"))?;
        for &[a, b, c, _] in slice.as_chunks::<4>().0 {
            if bgr_order {
                rgb.extend_from_slice(&[c, b, a]);
            } else {
                rgb.extend_from_slice(&[a, b, c]);
            }
        }
    }
    Ok(rgb)
}

fn encode_png_rgb(rgb: &[u8], width: u32, height: u32) -> Result<Vec<u8>, DesktopError> {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, width, height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_compression(png::Compression::Fast);
    encoder
        .write_header()
        .and_then(|mut writer| {
            writer.write_image_data(rgb)?;
            writer.finish()
        })
        .map_err(|e| failed(format!("PNG encode failed: {e}")))?;
    Ok(out)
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

fn make_pipe() -> Result<(OwnedFd, OwnedFd), DesktopError> {
    let (reader, writer) =
        std::io::pipe().map_err(|e| failed(format!("pipe creation failed: {e}")))?;
    Ok((reader.into(), writer.into()))
}

fn set_nonblocking(fd: BorrowedFd<'_>) -> Result<(), DesktopError> {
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
fn signal(wake: &File) {
    let _ = (&*wake).write(&[1]);
}

fn drain(wake: &File) {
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
