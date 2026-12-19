//! The X11 side of a hidden desktop: a connection to its own private Xvfb, never the user's.
//!
//! Every connection names the server's socket and cookie explicitly, ignoring `DISPLAY`, and
//! checks that the process listening there is the Xvfb started with this session's authority
//! file before sending anything.

use std::fs::File;
use std::io::Write;
use std::os::fd::{AsFd, AsRawFd};
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::Receiver;
use std::thread;
use std::time::{Duration, Instant};

use x11rb::connection::Connection as _;
use x11rb::protocol::Event;
use x11rb::protocol::damage::{self, ConnectionExt as _};
use x11rb::protocol::xfixes::ConnectionExt as _;
use x11rb::protocol::xproto::{
    Atom, AtomEnum, ClientMessageEvent, ConnectionExt as _, CreateWindowAux, EventMask,
    ImageFormat, ImageOrder, PropMode, Property, SelectionNotifyEvent, SelectionRequestEvent,
    WindowClass,
};
use x11rb::protocol::xtest::ConnectionExt as _;
use x11rb::rust_connection::{DefaultStream, RustConnection};
use x11rb::wrapper::ConnectionExt as _;

use crate::engine::{Drive, Envelope, Screenshot, run_jobs};
use crate::error::DesktopError;
use crate::pixels::{ByteOrder, FrameSource, RawFrame};
use crate::preview::Pointer;
use crate::schema::{MAX_CLIPBOARD_BYTES, MouseButton, ScrollDir};
use crate::sway_ipc::WindowInfo;
use crate::wl::keymap::{KeyStroke, KeymapState, modifier_keys, row_keysyms};
use crate::wl::{drain, poll_one};

const AUTH_NAME: &[u8] = b"MIT-MAGIC-COOKIE-1";
const CLIPBOARD_READ_TIMEOUT: Duration = Duration::from_secs(3);
/// How often a waiting viewer checks whether its frame is still wanted.
const WANTED_POLL: Duration = Duration::from_millis(100);
/// X keycodes are evdev codes plus this.
const KEYCODE_OFFSET: u32 = 8;
const KEY_PRESS: u8 = 2;
const KEY_RELEASE: u8 = 3;
const BUTTON_PRESS: u8 = 4;
const BUTTON_RELEASE: u8 = 5;
const MOTION: u8 = 6;

x11rb::atom_manager! {
    /// Atoms for the clipboard and the window manager.
    Atoms: AtomsCookie {
        CLIPBOARD,
        TARGETS,
        UTF8_STRING,
        MIME_UTF8: b"text/plain;charset=utf-8",
        INCR,
        RIG_CLIPBOARD,
        _NET_SUPPORTING_WM_CHECK,
        _NET_CLIENT_LIST,
        _NET_ACTIVE_WINDOW,
        _NET_WM_NAME,
    }
}

fn failed(why: impl Into<String>) -> DesktopError {
    DesktopError::Failed(why.into())
}

/// Says which X11 step an error came from.
fn at<E: std::fmt::Display>(what: &str) -> impl FnOnce(E) -> DesktopError + '_ {
    move |e| failed(format!("X11 {what} failed: {e}"))
}

/// One private Xvfb: its display number, authority file, and cookie.
#[derive(Clone)]
pub struct XServer {
    display: u32,
    auth: PathBuf,
    cookie: [u8; 16],
    size: [u32; 2],
}

/// Writes a fresh cookie to a new private authority file at `auth`.
pub fn write_authority(auth: &Path) -> Result<[u8; 16], DesktopError> {
    let cookie = *uuid::Uuid::new_v4().as_bytes();
    // FamilyWild with an empty address and display number: it fits whatever number Xvfb
    // picks, and this file only ever names this session's server.
    let mut entry = vec![0xff, 0xff, 0, 0, 0, 0];
    for field in [AUTH_NAME, &cookie] {
        let len = u16::try_from(field.len()).map_err(|_| failed("X11 authority too long"))?;
        entry.extend_from_slice(&len.to_be_bytes());
        entry.extend_from_slice(field);
    }
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(auth)
        .and_then(|mut file| file.write_all(&entry))
        .map_err(|e| failed(format!("cannot write X11 authority: {e}")))?;
    Ok(cookie)
}

/// The process listening at the other end of `stream`.
fn peer_pid(stream: &UnixStream) -> std::io::Result<libc::pid_t> {
    crate::preview::peer(stream).map(|cred| cred.pid)
}

impl XServer {
    /// The server Xvfb reported as `display`, started with `auth` and `cookie` at `size`.
    pub fn new(display: u32, auth: PathBuf, cookie: [u8; 16], size: [u32; 2]) -> Self {
        Self {
            display,
            auth,
            cookie,
            size,
        }
    }

    /// Its `DISPLAY`.
    pub fn display(&self) -> String {
        format!(":{}", self.display)
    }

    /// Its authority file.
    pub fn authority(&self) -> &Path {
        &self.auth
    }

    /// Connects, refusing any server but this session's own at its requested size.
    fn connect(&self) -> Result<(RustConnection, u32), DesktopError> {
        let socket = format!("/tmp/.X11-unix/X{}", self.display);
        let stream = UnixStream::connect(&socket).map_err(at("connect"))?;
        let pid = peer_pid(&stream).map_err(at("peer check"))?;
        let cmdline = std::fs::read(format!("/proc/{pid}/cmdline")).unwrap_or_default();
        let auth = self.auth.as_os_str().as_encoded_bytes();
        if !cmdline.split(|b| *b == 0).any(|arg| arg == auth) {
            return Err(failed(format!(
                "refusing X11 display :{}: it is not this session's private server",
                self.display
            )));
        }
        let (stream, _) = DefaultStream::from_unix_stream(stream).map_err(at("stream setup"))?;
        let conn = RustConnection::connect_to_stream_with_auth_info(
            stream,
            0,
            AUTH_NAME.to_vec(),
            self.cookie.to_vec(),
        )
        .map_err(at("handshake"))?;
        let setup = conn.setup();
        let screen = setup
            .roots
            .first()
            .ok_or_else(|| failed("X11 server has no screen"))?;
        let size = [
            u32::from(screen.width_in_pixels),
            u32::from(screen.height_in_pixels),
        ];
        if size != self.size
            || screen.root_depth != 24
            || setup.image_byte_order != ImageOrder::LSB_FIRST
        {
            return Err(failed(format!(
                "X11 screen {size:?} at depth {} did not match the requested {:?} at depth 24",
                screen.root_depth, self.size
            )));
        }
        let root = screen.root;
        Ok((conn, root))
    }

    /// Whether a window manager has taken the display.
    pub fn is_managed(&self) -> Result<bool, DesktopError> {
        let (conn, root) = self.connect()?;
        let atoms = atoms(&conn)?;
        Ok(!window_list(&conn, root, atoms._NET_SUPPORTING_WM_CHECK)?.is_empty())
    }

    /// The windows its window manager lists.
    pub fn windows(&self) -> Result<Vec<WindowInfo>, DesktopError> {
        let (conn, root) = self.connect()?;
        let atoms = atoms(&conn)?;
        let active = window_list(&conn, root, atoms._NET_ACTIVE_WINDOW)?
            .first()
            .copied();
        let text = |window, property: Atom| -> Option<String> {
            let reply = conn
                .get_property(false, window, property, AtomEnum::ANY, 0, 1024)
                .ok()?
                .reply()
                .ok()?;
            Some(String::from_utf8_lossy(&reply.value).into_owned()).filter(|t| !t.is_empty())
        };
        let mut windows = Vec::new();
        for id in window_list(&conn, root, atoms._NET_CLIENT_LIST)? {
            // A window may close between the list and these requests.
            let geometry = conn.get_geometry(id).ok().and_then(|c| c.reply().ok());
            let origin = conn
                .translate_coordinates(id, root, 0, 0)
                .ok()
                .and_then(|c| c.reply().ok());
            let (Some(geometry), Some(origin)) = (geometry, origin) else {
                continue;
            };
            let class = text(id, AtomEnum::WM_CLASS.into()).unwrap_or_default();
            windows.push(WindowInfo {
                id: i64::from(id),
                // `instance\0class\0`
                app_id: class.split('\0').nth(1).unwrap_or_default().to_owned(),
                name: text(id, atoms._NET_WM_NAME)
                    .or_else(|| text(id, AtomEnum::WM_NAME.into()))
                    .unwrap_or_default(),
                focused: active == Some(id),
                rect: [
                    i32::from(origin.dst_x),
                    i32::from(origin.dst_y),
                    i32::from(geometry.width),
                    i32::from(geometry.height),
                ],
            });
        }
        Ok(windows)
    }

    /// Asks the window manager to raise and focus `window`.
    pub fn focus(&self, window: i64) -> Result<(), DesktopError> {
        let (conn, root) = self.connect()?;
        let atoms = atoms(&conn)?;
        let id = window_list(&conn, root, atoms._NET_CLIENT_LIST)?
            .into_iter()
            .find(|id| i64::from(*id) == window)
            .ok_or_else(|| DesktopError::InvalidArgs(format!("no window with id {window}")))?;
        let event = ClientMessageEvent::new(32, id, atoms._NET_ACTIVE_WINDOW, [2u32, 0, 0, 0, 0]);
        conn.send_event(
            false,
            root,
            EventMask::SUBSTRUCTURE_REDIRECT | EventMask::SUBSTRUCTURE_NOTIFY,
            event,
        )
        .map_err(at("focus"))?
        .check()
        .map_err(at("focus"))?;
        // The window manager acts on its own time; give it a moment before windows are listed.
        let deadline = Instant::now() + Duration::from_secs(1);
        while Instant::now() < deadline {
            if window_list(&conn, root, atoms._NET_ACTIVE_WINDOW)?.first() == Some(&id) {
                return Ok(());
            }
            thread::sleep(Duration::from_millis(20));
        }
        Err(failed(format!("window {window} did not take focus")))
    }
}

fn atoms(conn: &RustConnection) -> Result<Atoms, DesktopError> {
    Atoms::new(conn)
        .map_err(at("atoms"))?
        .reply()
        .map_err(at("atoms"))
}

/// The windows in `property` of the root window; none when it is unset.
fn window_list(conn: &RustConnection, root: u32, property: Atom) -> Result<Vec<u32>, DesktopError> {
    let reply = conn
        .get_property(false, root, property, AtomEnum::WINDOW, 0, 4096)
        .map_err(at("window query"))?
        .reply()
        .map_err(at("window query"))?;
    Ok(reply
        .value32()
        .map(|ids| ids.filter(|id| *id != 0).collect())
        .unwrap_or_default())
}

fn int16(v: u32) -> Result<i16, DesktopError> {
    i16::try_from(v).map_err(|_| DesktopError::InvalidArgs(format!("coordinate {v} overflows")))
}

/// Prepares `conn` for [`grab`], which draws the pointer itself.
fn use_xfixes(conn: &RustConnection) -> Result<(), DesktopError> {
    conn.xfixes_query_version(5, 0)
        .map_err(at("XFIXES"))?
        .reply()
        .map_err(at("XFIXES"))?;
    Ok(())
}

/// Reads `[x, y, width, height]` of the screen, with the pointer drawn on it.
fn grab(
    conn: &RustConnection,
    root: u32,
    [x, y, w, h]: [u32; 4],
) -> Result<RawFrame, DesktopError> {
    let dim = |v: u32| u16::try_from(v).map_err(|_| failed("X11 capture size overflow"));
    let image = conn
        .get_image(
            ImageFormat::Z_PIXMAP,
            root,
            int16(x)?,
            int16(y)?,
            dim(w)?,
            dim(h)?,
            u32::MAX,
        )
        .map_err(at("capture"))?
        .reply()
        .map_err(at("capture"))?;
    let at_time = Instant::now();
    let stride = w
        .checked_mul(4)
        .ok_or_else(|| failed("X11 capture size overflow"))?;
    let mut data = image.data;
    if data.len() as u64 != u64::from(stride) * u64::from(h) {
        return Err(failed("X11 capture is not 32 bits per pixel"));
    }
    let cursor = conn
        .xfixes_get_cursor_image()
        .map_err(at("cursor"))?
        .reply()
        .map_err(at("cursor"))?;
    let left = i64::from(cursor.x) - i64::from(cursor.xhot) - i64::from(x);
    let top = i64::from(cursor.y) - i64::from(cursor.yhot) - i64::from(y);
    draw_cursor(
        &mut data,
        [w, h],
        &cursor.cursor_image,
        u32::from(cursor.width),
        [left, top],
    );
    Ok(RawFrame {
        data,
        order: ByteOrder::Bgrx,
        width: w,
        height: h,
        stride,
        y_invert: false,
        at: at_time,
    })
}

/// Blends a premultiplied ARGB `cursor`, `cursor_width` wide, onto tightly packed BGRX `data`
/// with its corner at `[left, top]`, clipping what falls outside.
pub(crate) fn draw_cursor(
    data: &mut [u8],
    [width, height]: [u32; 2],
    cursor: &[u32],
    cursor_width: u32,
    [left, top]: [i64; 2],
) {
    let rows = cursor.chunks_exact(cursor_width.max(1) as usize);
    for (y, row) in (top..).zip(rows) {
        for (x, argb) in (left..).zip(row) {
            if !(0..i64::from(width)).contains(&x) || !(0..i64::from(height)).contains(&y) {
                continue;
            }
            let at = (y * i64::from(width) + x) * 4;
            let Some([b, g, r, _]) = usize::try_from(at)
                .ok()
                .and_then(|at| data.get_mut(at..)?.first_chunk_mut::<4>())
            else {
                continue;
            };
            let [sb, sg, sr, alpha] = argb.to_le_bytes();
            for (dst, src) in [(b, sb), (g, sg), (r, sr)] {
                let under = u32::from(*dst) * (255 - u32::from(alpha)) / 255;
                *dst = u8::try_from(under + u32::from(src)).unwrap_or(u8::MAX);
            }
        }
    }
}

/// The next event within `timeout`, if any.
fn next_event(conn: &RustConnection, timeout: Duration) -> Result<Option<Event>, DesktopError> {
    let poll = || conn.poll_for_event().map_err(at("connection"));
    if let Some(event) = poll()? {
        return Ok(Some(event));
    }
    if timeout.is_zero() || !poll_one(conn.stream().as_fd(), libc::POLLIN, timeout)? {
        return Ok(None);
    }
    poll()
}

/// A view-only connection that waits on DAMAGE, apart from the [`Engine`]'s.
pub struct Viewer {
    conn: RustConnection,
    root: u32,
    size: [u32; 2],
    damage: damage::Damage,
    pointer: Option<(i16, i16)>,
    primed: bool,
}

impl Viewer {
    /// Connects and watches the whole screen for changes.
    pub fn connect(server: &XServer) -> Result<Self, DesktopError> {
        let (conn, root) = server.connect()?;
        use_xfixes(&conn)?;
        conn.damage_query_version(1, 1)
            .map_err(at("DAMAGE"))?
            .reply()
            .map_err(at("DAMAGE"))?;
        let damage = conn.generate_id().map_err(at("DAMAGE"))?;
        conn.damage_create(damage, root, damage::ReportLevel::NON_EMPTY)
            .map_err(at("DAMAGE"))?
            .check()
            .map_err(at("DAMAGE"))?;
        Ok(Self {
            conn,
            root,
            size: server.size,
            damage,
            pointer: None,
            primed: false,
        })
    }

    fn pointer(&self) -> Result<Option<(i16, i16)>, DesktopError> {
        let at_pointer = self
            .conn
            .query_pointer(self.root)
            .map_err(at("pointer query"))?
            .reply()
            .map_err(at("pointer query"))?;
        Ok(Some((at_pointer.root_x, at_pointer.root_y)))
    }
}

impl FrameSource for Viewer {
    fn next(&mut self, wanted: &dyn Fn() -> bool) -> Result<Option<RawFrame>, DesktopError> {
        let mut changed = !self.primed;
        loop {
            while let Some(event) = next_event(&self.conn, Duration::ZERO)? {
                changed |= matches!(event, Event::DamageNotify(_));
            }
            // Pointer motion draws nothing, so DAMAGE never reports it.
            let pointer = self.pointer()?;
            changed |= pointer != self.pointer;
            if changed {
                self.pointer = pointer;
                break;
            }
            if !wanted() {
                return Ok(None);
            }
            if let Some(event) = next_event(&self.conn, WANTED_POLL)? {
                changed |= matches!(event, Event::DamageNotify(_));
            }
        }
        // Cleared before reading, so a change during the read is reported for the next frame.
        self.conn
            .damage_subtract(self.damage, x11rb::NONE, x11rb::NONE)
            .map_err(at("DAMAGE"))?;
        let [w, h] = self.size;
        let frame = grab(&self.conn, self.root, [0, 0, w, h])?;
        self.primed = true;
        Ok(Some(frame))
    }
}

/// The engine thread's connection: XTEST input, captures, and the clipboard.
pub struct Engine {
    conn: RustConnection,
    root: u32,
    size: [u32; 2],
    atoms: Atoms,
    /// An unmapped window owning the clipboard.
    window: u32,
    clipboard: Option<(Vec<u8>, bool)>,
    keymap: KeymapState,
    pointer: Arc<Pointer>,
}

impl Engine {
    /// Connects to `server` and sets the keys every stroke relies on; `pointer` follows its
    /// moves and buttons.
    pub fn connect(server: &XServer, pointer: Arc<Pointer>) -> Result<Self, DesktopError> {
        let (conn, root) = server.connect()?;
        use_xfixes(&conn)?;
        conn.xtest_get_version(2, 2)
            .map_err(at("XTEST"))?
            .reply()
            .map_err(at("XTEST"))?;
        let atoms = atoms(&conn)?;
        let window = conn.generate_id().map_err(at("window"))?;
        conn.create_window(
            x11rb::COPY_DEPTH_FROM_PARENT,
            window,
            root,
            0,
            0,
            1,
            1,
            0,
            WindowClass::INPUT_OUTPUT,
            x11rb::COPY_FROM_PARENT,
            &CreateWindowAux::new().event_mask(EventMask::PROPERTY_CHANGE),
        )
        .map_err(at("window"))?
        .check()
        .map_err(at("window"))?;
        let engine = Self {
            conn,
            root,
            size: server.size,
            atoms,
            window,
            clipboard: None,
            keymap: KeymapState::new(),
            pointer,
        };
        for (start, syms) in row_keysyms() {
            engine.map_keys(start, &syms)?;
        }
        Ok(engine)
    }

    /// Binds consecutive keys from evdev code `start`, two keysyms each.
    fn map_keys(&self, start: u32, syms: &[u32]) -> Result<(), DesktopError> {
        let count = u8::try_from(syms.len() / 2).map_err(|_| failed("X11 keymap too large"))?;
        self.conn
            .change_keyboard_mapping(count, keycode(start)?, 2, syms)
            .map_err(at("keymap"))?
            .check()
            .map_err(at("keymap"))
    }

    fn fake(&self, kind: u8, detail: u8, [x, y]: [i16; 2]) -> Result<(), DesktopError> {
        self.conn
            .xtest_fake_input(kind, detail, x11rb::CURRENT_TIME, self.root, x, y, 0)
            .map_err(at("input"))?;
        Ok(())
    }

    fn flush(&self) -> Result<(), DesktopError> {
        self.conn.flush().map_err(at("flush"))
    }

    /// Answers clipboard requests and returns any other event.
    fn route(&mut self, event: Event) -> Result<Option<Event>, DesktopError> {
        match event {
            Event::SelectionRequest(request) => self.send_clipboard(&request)?,
            Event::SelectionClear(clear) if clear.owner == self.window => self.clipboard = None,
            other => return Ok(Some(other)),
        }
        Ok(None)
    }

    fn send_clipboard(&self, request: &SelectionRequestEvent) -> Result<(), DesktopError> {
        let atoms = &self.atoms;
        // An obsolete client may leave the property out.
        let property = if request.property == x11rb::NONE {
            request.target
        } else {
            request.property
        };
        let text_targets = [atoms.UTF8_STRING, atoms.MIME_UTF8];
        let sent = match &self.clipboard {
            Some(_) if request.target == atoms.TARGETS => {
                let [utf8, mime] = text_targets;
                self.conn
                    .change_property32(
                        PropMode::REPLACE,
                        request.requestor,
                        property,
                        AtomEnum::ATOM,
                        &[atoms.TARGETS, utf8, mime],
                    )
                    .map_err(at("clipboard"))?
                    .check()
                    .is_ok()
            }
            Some((text, _)) if text_targets.contains(&request.target) => self
                .conn
                .change_property8(
                    PropMode::REPLACE,
                    request.requestor,
                    property,
                    request.target,
                    text,
                )
                .map_err(at("clipboard"))?
                .check()
                .is_ok(),
            _ => false,
        };
        let notify = SelectionNotifyEvent {
            response_type: x11rb::protocol::xproto::SELECTION_NOTIFY_EVENT,
            sequence: 0,
            time: request.time,
            requestor: request.requestor,
            selection: request.selection,
            target: request.target,
            property: if sent { property } else { x11rb::NONE },
        };
        self.conn
            .send_event(false, request.requestor, EventMask::NO_EVENT, notify)
            .map_err(at("clipboard"))?;
        self.flush()
    }

    /// Waits for an event `want` accepts until `deadline`, serving the clipboard meanwhile.
    fn wait_for(
        &mut self,
        deadline: Instant,
        want: impl Fn(&Event) -> bool,
    ) -> Result<Event, DesktopError> {
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(failed(
                    "timed out waiting for clipboard owner to finish transfer",
                ));
            }
            if let Some(event) = next_event(&self.conn, left)?
                && let Some(event) = self.route(event)?
                && want(&event)
            {
                return Ok(event);
            }
        }
    }

    /// Takes the transfer property's type and bytes, deleting it.
    fn take_property(&self) -> Result<(Atom, Vec<u8>), DesktopError> {
        // Counted in 4-byte units; one more than the limit shows an oversized value.
        let units = u32::try_from(MAX_CLIPBOARD_BYTES / 4 + 1).unwrap_or(u32::MAX);
        let reply = self
            .conn
            .get_property(
                true,
                self.window,
                self.atoms.RIG_CLIPBOARD,
                AtomEnum::ANY,
                0,
                units,
            )
            .map_err(at("clipboard"))?
            .reply()
            .map_err(at("clipboard"))?;
        if reply.value.len() > MAX_CLIPBOARD_BYTES {
            return Err(too_large());
        }
        Ok((reply.type_, reply.value))
    }
}

fn too_large() -> DesktopError {
    failed(format!(
        "clipboard content exceeded maximum {MAX_CLIPBOARD_BYTES} bytes"
    ))
}

fn keycode(evdev: u32) -> Result<u8, DesktopError> {
    u8::try_from(evdev + KEYCODE_OFFSET).map_err(|_| failed("X11 keycode overflow"))
}

impl Drive for Engine {
    fn size(&self) -> [u32; 2] {
        self.size
    }

    fn serve(mut self, rx: &Receiver<Envelope>, wake: &File) {
        loop {
            loop {
                match self.conn.poll_for_event() {
                    Ok(Some(event)) => {
                        if self.route(event).is_err() {
                            return;
                        }
                    }
                    Ok(None) => break,
                    Err(_) => return,
                }
            }
            if !run_jobs(&mut self, rx) {
                return;
            }
            // A job may have read events along with its replies; they no longer wake a poll.
            match self.conn.poll_for_event() {
                Ok(Some(event)) => {
                    if self.route(event).is_err() {
                        return;
                    }
                    continue;
                }
                Ok(None) => {}
                Err(_) => return,
            }
            let mut fds =
                [self.conn.stream().as_raw_fd(), wake.as_raw_fd()].map(|fd| libc::pollfd {
                    fd,
                    events: libc::POLLIN,
                    revents: 0,
                });
            // SAFETY: `fds` is a valid stack array of 2 `pollfd` structs.
            let rc = unsafe { libc::poll(fds.as_mut_ptr(), 2, 500) };
            if rc > 0 && fds.get(1).is_some_and(|f| f.revents & libc::POLLIN != 0) {
                drain(wake);
            }
        }
    }

    fn keymap(&mut self) -> &mut KeymapState {
        &mut self.keymap
    }

    fn upload_keymap(&mut self, _: Instant) -> Result<(), DesktopError> {
        let (start, syms) = self.keymap.slot_keysyms();
        self.map_keys(start, &syms)?;
        // Clients reread the mapping when they handle its notice.
        thread::sleep(Duration::from_millis(50));
        self.keymap.mark_uploaded();
        Ok(())
    }

    fn key(&mut self, stroke: KeyStroke) -> Result<(), DesktopError> {
        let code = keycode(stroke.evdev)?;
        for modifier in modifier_keys(stroke.mods) {
            self.fake(KEY_PRESS, keycode(modifier)?, [0, 0])?;
        }
        self.fake(KEY_PRESS, code, [0, 0])?;
        self.fake(KEY_RELEASE, code, [0, 0])?;
        for modifier in modifier_keys(stroke.mods).rev() {
            self.fake(KEY_RELEASE, keycode(modifier)?, [0, 0])?;
        }
        self.flush()
    }

    fn button(&mut self, button: MouseButton, pressed: bool) -> Result<(), DesktopError> {
        let kind = if pressed {
            BUTTON_PRESS
        } else {
            BUTTON_RELEASE
        };
        let detail = match button {
            MouseButton::Left => 1,
            MouseButton::Middle => 2,
            MouseButton::Right => 3,
        };
        self.fake(kind, detail, [0, 0])?;
        self.flush()?;
        self.pointer.button(button, pressed);
        Ok(())
    }

    fn wheel(&mut self, direction: ScrollDir) -> Result<(), DesktopError> {
        let detail = match direction {
            ScrollDir::Up => 4,
            ScrollDir::Down => 5,
            ScrollDir::Left => 6,
            ScrollDir::Right => 7,
        };
        self.fake(BUTTON_PRESS, detail, [0, 0])?;
        self.fake(BUTTON_RELEASE, detail, [0, 0])?;
        self.flush()
    }

    fn move_to(&mut self, to: [u32; 2]) -> Result<(), DesktopError> {
        self.check_coords(to)?;
        let [x, y] = to;
        self.fake(MOTION, 0, [int16(x)?, int16(y)?])?;
        self.flush()?;
        self.pointer.moved(to);
        Ok(())
    }

    fn screenshot(&mut self, region: Option<[u32; 4]>) -> Result<Screenshot, DesktopError> {
        let [width, height] = self.size;
        let region = region.unwrap_or([0, 0, width, height]);
        let [x, y, w, h] = region;
        if x.saturating_add(w) > width || y.saturating_add(h) > height {
            return Err(DesktopError::InvalidArgs(format!(
                "region [{x}, {y}, {w}, {h}] exceeds {width}x{height} screen"
            )));
        }
        let png_bytes = grab(&self.conn, self.root, region)?.to_png()?;
        Ok(Screenshot {
            width: w,
            height: h,
            png_bytes,
        })
    }

    fn clipboard_set(&mut self, text: String, secret: bool) -> Result<(), DesktopError> {
        if text.len() > MAX_CLIPBOARD_BYTES {
            return Err(DesktopError::InvalidArgs(format!(
                "clipboard text exceeds maximum {MAX_CLIPBOARD_BYTES} bytes"
            )));
        }
        let selection = self.atoms.CLIPBOARD;
        self.conn
            .set_selection_owner(self.window, selection, x11rb::CURRENT_TIME)
            .map_err(at("clipboard"))?
            .check()
            .map_err(at("clipboard"))?;
        self.clipboard = Some((text.into_bytes(), secret));
        Ok(())
    }

    fn clipboard_get(&mut self) -> Result<String, DesktopError> {
        let deadline = Instant::now() + CLIPBOARD_READ_TIMEOUT;
        let Atoms {
            CLIPBOARD,
            UTF8_STRING,
            RIG_CLIPBOARD,
            INCR,
            ..
        } = self.atoms;
        let owner = self
            .conn
            .get_selection_owner(CLIPBOARD)
            .map_err(at("clipboard"))?
            .reply()
            .map_err(at("clipboard"))?
            .owner;
        let utf8 = |bytes: Vec<u8>| {
            String::from_utf8(bytes)
                .map_err(|e| failed(format!("clipboard did not contain valid UTF-8: {e}")))
        };
        if owner == x11rb::NONE {
            return Ok(String::new());
        }
        if owner == self.window {
            return match &self.clipboard {
                Some((_, true)) => Err(failed(
                    "clipboard currently holds an injected secret; refusing to echo it back",
                )),
                Some((text, false)) => utf8(text.clone()),
                None => Ok(String::new()),
            };
        }
        self.conn
            .delete_property(self.window, RIG_CLIPBOARD)
            .map_err(at("clipboard"))?;
        self.conn
            .convert_selection(
                self.window,
                CLIPBOARD,
                UTF8_STRING,
                RIG_CLIPBOARD,
                x11rb::CURRENT_TIME,
            )
            .map_err(at("clipboard"))?;
        self.flush()?;
        let answer = self.wait_for(
            deadline,
            |e| matches!(e, Event::SelectionNotify(n) if n.selection == CLIPBOARD),
        )?;
        if matches!(answer, Event::SelectionNotify(n) if n.property == x11rb::NONE) {
            return Ok(String::new());
        }
        let (kind, mut out) = self.take_property()?;
        if kind != INCR {
            return utf8(out);
        }
        // Each chunk is a new value of the property, whose deletion asks for the next; an
        // empty one ends the transfer.
        out.clear();
        loop {
            self.flush()?;
            self.wait_for(deadline, |e| {
                matches!(e, Event::PropertyNotify(n)
                    if n.atom == RIG_CLIPBOARD && n.state == Property::NEW_VALUE)
            })?;
            let (_, chunk) = self.take_property()?;
            if chunk.is_empty() {
                return utf8(out);
            }
            if out.len().saturating_add(chunk.len()) > MAX_CLIPBOARD_BYTES {
                return Err(too_large());
            }
            out.extend_from_slice(&chunk);
        }
    }
}
