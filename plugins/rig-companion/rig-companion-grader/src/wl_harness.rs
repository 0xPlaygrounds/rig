//! Independent Wayland Witness, Virtual Input Driver, Raw Screencopy Observer,
//! and Layer-Shell Calibration Fixtures connected strictly to a private socket.

use std::ffi::CString;
use std::fs::File;
use std::io::Write;
use std::os::fd::{AsFd, AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::{Duration, Instant};

use wayland_client::protocol::{
    wl_buffer, wl_compositor, wl_keyboard, wl_output, wl_pointer, wl_region, wl_registry, wl_seat,
    wl_shm, wl_shm_pool, wl_surface,
};
use wayland_client::{Connection, Dispatch, EventQueue, Proxy, QueueHandle, WEnum, delegate_noop};
use wayland_protocols::xdg::shell::client::{xdg_surface, xdg_toplevel, xdg_wm_base};
use wayland_protocols_wlr::layer_shell::v1::client::{zwlr_layer_shell_v1, zwlr_layer_surface_v1};
use wayland_protocols_wlr::screencopy::v1::client::{
    zwlr_screencopy_frame_v1, zwlr_screencopy_manager_v1,
};
use wayland_protocols_wlr::virtual_pointer::v1::client::{
    zwlr_virtual_pointer_manager_v1, zwlr_virtual_pointer_v1,
};

pub mod vkbd_proto {
    pub mod client {
        use wayland_client;
        use wayland_client::protocol::*;
        pub mod __interfaces {
            use wayland_client::protocol::__interfaces::*;
            wayland_scanner::generate_interfaces!("../protocols/virtual-keyboard-unstable-v1.xml");
        }
        use self::__interfaces::*;
        wayland_scanner::generate_client_code!("../protocols/virtual-keyboard-unstable-v1.xml");
    }
}

use vkbd_proto::client::{zwp_virtual_keyboard_manager_v1, zwp_virtual_keyboard_v1};

pub const WITNESS_BG_XRGB: u32 = 0xFF206080; // Solid teal synthetic witness background
pub const OVERLAY_SENTINEL_ARGB: u32 = 0xFFFF00FF; // Distinctive opaque magenta marker
pub const BTN_LEFT: u32 = 0x110;
pub const KEY_LEFTSHIFT: u32 = 42;
pub const KEY_A: u32 = 30;
pub const KEY_ESC: u32 = 1;

const MINIMAL_XKB_KEYMAP: &str = r#"xkb_keymap {
xkb_keycodes "evdev" {
    minimum = 8;
    maximum = 255;
    <ESC>  = 9;
    <AC01> = 38;
    <LFSH> = 50;
};
xkb_types "complete" {
    virtual_modifiers NumLock,Alt,LevelThree;
    type "ONE_LEVEL" { modifiers = none; level_name[Level1] = "Any"; };
    type "ALPHABETIC" {
        modifiers = Shift;
        map[Shift] = Level2;
        level_name[Level1] = "Base";
        level_name[Level2] = "Caps";
    };
};
xkb_compatibility "complete" {
    interpret Any+AnyOf(all) { action = SetMods(modifiers=modMapMods); };
};
xkb_symbols "pc" {
    key <ESC>  { [ Escape ] };
    key <AC01> { type="ALPHABETIC", [ a, A ] };
    key <LFSH> { [ Shift_L ] };
    modifier_map Shift { <LFSH> };
};
};
"#;

#[derive(Clone, Debug)]
pub struct PointerClick {
    pub surface_kind: SurfaceKind,
    pub x: f64,
    pub y: f64,
    pub button: u32,
    pub pressed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceKind {
    Witness,
    LayerFixture,
    Other,
}

#[derive(Clone, Debug, Default)]
pub struct KeyboardLog {
    pub enters: usize,
    pub leaves: usize,
    pub keys_pressed: Vec<u32>,
    pub keys_released: Vec<u32>,
    pub mods_depressed: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct ShmBuffer {
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub format: u32,
}

struct CaptureState {
    buf_info: Option<ShmBuffer>,
    buffer: Option<wl_buffer::WlBuffer>,
    pool: Option<wl_shm_pool::WlShmPool>,
    file: Option<File>,
    ready: bool,
    failed: bool,
    pixels: Vec<u8>,
}

impl Default for CaptureState {
    fn default() -> Self {
        Self {
            buf_info: None,
            buffer: None,
            pool: None,
            file: None,
            ready: false,
            failed: false,
            pixels: Vec::new(),
        }
    }
}

struct HarnessState {
    compositor: Option<wl_compositor::WlCompositor>,
    shm: Option<wl_shm::WlShm>,
    seat: Option<wl_seat::WlSeat>,
    xdg_wm: Option<xdg_wm_base::XdgWmBase>,
    layer_shell: Option<zwlr_layer_shell_v1::ZwlrLayerShellV1>,
    screencopy_mgr: Option<zwlr_screencopy_manager_v1::ZwlrScreencopyManagerV1>,
    vptr_mgr: Option<zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1>,
    vkbd_mgr: Option<zwp_virtual_keyboard_manager_v1::ZwpVirtualKeyboardManagerV1>,
    output: Option<wl_output::WlOutput>,
    output_name: Option<String>,
    pointer: Option<wl_pointer::WlPointer>,
    keyboard: Option<wl_keyboard::WlKeyboard>,

    witness_surface: Option<wl_surface::WlSurface>,
    witness_configured: bool,

    layer_surface: Option<wl_surface::WlSurface>,
    layer_shell_surface: Option<zwlr_layer_surface_v1::ZwlrLayerSurfaceV1>,
    layer_configured: bool,
    /// If true (NC1 fault), clears layer surface input region to empty on pointer leave
    /// and never restores it externally!
    nc1_empty_on_leave: bool,

    current_pointer_surface: SurfaceKind,
    current_pointer_pos: (f64, f64),
    clicks: Vec<PointerClick>,
    kb: KeyboardLog,
    capture: CaptureState,
}

impl Default for HarnessState {
    fn default() -> Self {
        Self {
            compositor: None,
            shm: None,
            seat: None,
            xdg_wm: None,
            layer_shell: None,
            screencopy_mgr: None,
            vptr_mgr: None,
            vkbd_mgr: None,
            output: None,
            output_name: None,
            pointer: None,
            keyboard: None,
            witness_surface: None,
            witness_configured: false,
            layer_surface: None,
            layer_shell_surface: None,
            layer_configured: false,
            nc1_empty_on_leave: false,
            current_pointer_surface: SurfaceKind::Other,
            current_pointer_pos: (0.0, 0.0),
            clicks: Vec::new(),
            kb: KeyboardLog::default(),
            capture: CaptureState::default(),
        }
    }
}

delegate_noop!(HarnessState: ignore wl_compositor::WlCompositor);
delegate_noop!(HarnessState: ignore wl_shm::WlShm);
delegate_noop!(HarnessState: ignore wl_shm_pool::WlShmPool);
delegate_noop!(HarnessState: ignore wl_buffer::WlBuffer);
delegate_noop!(HarnessState: ignore wl_surface::WlSurface);
delegate_noop!(HarnessState: ignore wl_region::WlRegion);
delegate_noop!(HarnessState: ignore xdg_toplevel::XdgToplevel);
delegate_noop!(HarnessState: ignore zwlr_layer_shell_v1::ZwlrLayerShellV1);
delegate_noop!(HarnessState: ignore zwlr_screencopy_manager_v1::ZwlrScreencopyManagerV1);
delegate_noop!(HarnessState: ignore zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1);
delegate_noop!(HarnessState: ignore zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1);
delegate_noop!(HarnessState: ignore zwp_virtual_keyboard_manager_v1::ZwpVirtualKeyboardManagerV1);
delegate_noop!(HarnessState: ignore zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1);

impl Dispatch<wl_registry::WlRegistry, ()> for HarnessState {
    fn event(
        state: &mut Self,
        reg: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        _: &(),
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
                "wl_compositor" => {
                    state.compositor = Some(reg.bind(name, version.min(4), qh, ()));
                }
                "wl_shm" => {
                    state.shm = Some(reg.bind(name, version.min(1), qh, ()));
                }
                "wl_seat" => {
                    state.seat = Some(reg.bind(name, version.min(7), qh, ()));
                }
                "xdg_wm_base" => {
                    state.xdg_wm = Some(reg.bind(name, version.min(2), qh, ()));
                }
                "zwlr_layer_shell_v1" => {
                    state.layer_shell = Some(reg.bind(name, version.min(4), qh, ()));
                }
                "zwlr_screencopy_manager_v1" => {
                    state.screencopy_mgr = Some(reg.bind(name, version.min(3), qh, ()));
                }
                "zwlr_virtual_pointer_manager_v1" => {
                    state.vptr_mgr = Some(reg.bind(name, version.min(2), qh, ()));
                }
                "zwp_virtual_keyboard_manager_v1" => {
                    state.vkbd_mgr = Some(reg.bind(name, version.min(1), qh, ()));
                }
                "wl_output" if state.output.is_none() => {
                    state.output = Some(reg.bind(name, version.min(4), qh, ()));
                }
                _ => {}
            }
        }
    }
}

impl Dispatch<wl_output::WlOutput, ()> for HarnessState {
    fn event(
        state: &mut Self,
        _: &wl_output::WlOutput,
        event: wl_output::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_output::Event::Name { name } = event {
            state.output_name = Some(name);
        }
    }
}

impl Dispatch<wl_seat::WlSeat, ()> for HarnessState {
    fn event(
        state: &mut Self,
        seat: &wl_seat::WlSeat,
        event: wl_seat::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_seat::Event::Capabilities {
            capabilities: WEnum::Value(caps),
        } = event
        {
            if caps.contains(wl_seat::Capability::Pointer) && state.pointer.is_none() {
                state.pointer = Some(seat.get_pointer(qh, ()));
            }
            if caps.contains(wl_seat::Capability::Keyboard) && state.keyboard.is_none() {
                state.keyboard = Some(seat.get_keyboard(qh, ()));
            }
        }
    }
}

impl Dispatch<xdg_wm_base::XdgWmBase, ()> for HarnessState {
    fn event(
        _: &mut Self,
        wm: &xdg_wm_base::XdgWmBase,
        event: xdg_wm_base::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_wm_base::Event::Ping { serial } = event {
            wm.pong(serial);
        }
    }
}

impl Dispatch<xdg_surface::XdgSurface, ()> for HarnessState {
    fn event(
        state: &mut Self,
        surf: &xdg_surface::XdgSurface,
        event: xdg_surface::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_surface::Event::Configure { serial } = event {
            surf.ack_configure(serial);
            if state.witness_configured
                && let Some(ws) = &state.witness_surface
            {
                ws.commit();
            }
            state.witness_configured = true;
        }
    }
}

impl Dispatch<zwlr_layer_surface_v1::ZwlrLayerSurfaceV1, ()> for HarnessState {
    fn event(
        state: &mut Self,
        surf: &zwlr_layer_surface_v1::ZwlrLayerSurfaceV1,
        event: zwlr_layer_surface_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let zwlr_layer_surface_v1::Event::Configure { serial, .. } = event {
            surf.ack_configure(serial);
            if state.layer_configured
                && let Some(ls) = &state.layer_surface
            {
                ls.commit();
            }
            state.layer_configured = true;
        }
    }
}

impl Dispatch<wl_pointer::WlPointer, ()> for HarnessState {
    fn event(
        state: &mut Self,
        _: &wl_pointer::WlPointer,
        event: wl_pointer::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        match event {
            wl_pointer::Event::Enter {
                surface,
                surface_x,
                surface_y,
                ..
            } => {
                state.current_pointer_surface = if state
                    .witness_surface
                    .as_ref()
                    .is_some_and(|s| s.id() == surface.id())
                {
                    SurfaceKind::Witness
                } else if state
                    .layer_surface
                    .as_ref()
                    .is_some_and(|s| s.id() == surface.id())
                {
                    SurfaceKind::LayerFixture
                } else {
                    SurfaceKind::Other
                };
                state.current_pointer_pos = (surface_x, surface_y);
            }
            wl_pointer::Event::Motion {
                surface_x,
                surface_y,
                ..
            } => {
                state.current_pointer_pos = (surface_x, surface_y);
            }
            wl_pointer::Event::Leave { surface, .. } => {
                // Planted NC1 fault: commit empty input region on pointer leave!
                if state.nc1_empty_on_leave
                    && state
                        .layer_surface
                        .as_ref()
                        .is_some_and(|s| s.id() == surface.id())
                    && let (Some(comp), Some(ls)) = (&state.compositor, &state.layer_surface)
                {
                    let empty = comp.create_region(qh, ());
                    ls.set_input_region(Some(&empty));
                    ls.commit();
                    empty.destroy();
                }
                state.current_pointer_surface = SurfaceKind::Other;
            }
            wl_pointer::Event::Button {
                button,
                state: WEnum::Value(bstate),
                ..
            } => {
                state.clicks.push(PointerClick {
                    surface_kind: state.current_pointer_surface,
                    x: state.current_pointer_pos.0,
                    y: state.current_pointer_pos.1,
                    button,
                    pressed: bstate == wl_pointer::ButtonState::Pressed,
                });
            }
            _ => {}
        }
    }
}

impl Dispatch<wl_keyboard::WlKeyboard, ()> for HarnessState {
    fn event(
        state: &mut Self,
        _: &wl_keyboard::WlKeyboard,
        event: wl_keyboard::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_keyboard::Event::Enter { .. } => state.kb.enters += 1,
            wl_keyboard::Event::Leave { .. } => state.kb.leaves += 1,
            wl_keyboard::Event::Key {
                key,
                state: WEnum::Value(kstate),
                ..
            } => match kstate {
                wl_keyboard::KeyState::Pressed => state.kb.keys_pressed.push(key),
                wl_keyboard::KeyState::Released => state.kb.keys_released.push(key),
                _ => {}
            },
            wl_keyboard::Event::Modifiers { mods_depressed, .. } => {
                state.kb.mods_depressed = mods_depressed;
            }
            _ => {}
        }
    }
}

impl Dispatch<zwlr_screencopy_frame_v1::ZwlrScreencopyFrameV1, ()> for HarnessState {
    fn event(
        state: &mut Self,
        frame: &zwlr_screencopy_frame_v1::ZwlrScreencopyFrameV1,
        event: zwlr_screencopy_frame_v1::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        match event {
            zwlr_screencopy_frame_v1::Event::Buffer {
                format,
                width,
                height,
                stride,
            } => {
                let raw_fmt = u32::from(format);
                state.capture.buf_info = Some(ShmBuffer {
                    width,
                    height,
                    stride,
                    format: raw_fmt,
                });
                let size = (stride as usize) * (height as usize);
                if let (Some(shm), Ok(file)) = (&state.shm, create_memfd("grader-cap", size)) {
                    let pool = shm.create_pool(file.as_fd(), size as i32, qh, ());
                    let wl_fmt = wl_shm::Format::try_from(raw_fmt)
                        .unwrap_or(wl_shm::Format::Xrgb8888);
                    let buffer = pool.create_buffer(
                        0,
                        width as i32,
                        height as i32,
                        stride as i32,
                        wl_fmt,
                        qh,
                        (),
                    );
                    frame.copy(&buffer);
                    state.capture.file = Some(file);
                    state.capture.pool = Some(pool);
                    state.capture.buffer = Some(buffer);
                } else {
                    state.capture.failed = true;
                }
            }
            zwlr_screencopy_frame_v1::Event::Ready { .. } => {
                if let (Some(info), Some(file)) = (state.capture.buf_info, &mut state.capture.file)
                {
                    let len = (info.stride as usize) * (info.height as usize);
                    let mut buf = vec![0u8; len];
                    use std::io::{Read, Seek, SeekFrom};
                    if file.seek(SeekFrom::Start(0)).is_ok() && file.read_exact(&mut buf).is_ok() {
                        state.capture.pixels = buf;
                    }
                }
                state.capture.ready = true;
            }
            zwlr_screencopy_frame_v1::Event::Failed => {
                state.capture.failed = true;
            }
            _ => {}
        }
    }
}

fn create_memfd(name: &str, size: usize) -> std::io::Result<File> {
    let cname = CString::new(name).unwrap();
    // SAFETY: memfd_create returns a fresh owned fd or -1.
    let fd = unsafe { libc::memfd_create(cname.as_ptr(), libc::MFD_CLOEXEC) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    let file = unsafe { File::from_raw_fd(fd) };
    file.set_len(size as u64)?;
    Ok(file)
}

fn make_shm_buffer(
    shm: &wl_shm::WlShm,
    qh: &QueueHandle<HarnessState>,
    w: u32,
    h: u32,
    fmt: wl_shm::Format,
    pixels: &[u32],
) -> Result<(File, wl_shm_pool::WlShmPool, wl_buffer::WlBuffer), String> {
    let stride = w * 4;
    let bytes_len = (stride * h) as usize;
    let mut file = create_memfd("grader-shm", bytes_len).map_err(|e| format!("memfd: {e}"))?;
    let raw: &[u8] =
        unsafe { std::slice::from_raw_parts(pixels.as_ptr() as *const u8, bytes_len) };
    file.write_all(raw).map_err(|e| format!("write shm: {e}"))?;
    let pool = shm.create_pool(file.as_fd(), bytes_len as i32, qh, ());
    let buffer = pool.create_buffer(0, w as i32, h as i32, stride as i32, fmt, qh, ());
    Ok((file, pool, buffer))
}

pub struct WaylandHarness {
    conn: Connection,
    queue: EventQueue<HarnessState>,
    state: HarnessState,
    vptr: zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1,
    vkbd: zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1,
    width: u32,
    height: u32,
    t0: Instant,
    _witness_hold: Option<(
        xdg_surface::XdgSurface,
        xdg_toplevel::XdgToplevel,
        File,
        wl_shm_pool::WlShmPool,
        wl_buffer::WlBuffer,
    )>,
    _layer_hold: Option<(File, wl_shm_pool::WlShmPool, wl_buffer::WlBuffer)>,
}

impl WaylandHarness {
    pub fn connect(socket: &Path, width: u32, height: u32) -> Result<Self, String> {
        let stream = UnixStream::connect(socket)
            .map_err(|e| format!("connect socket {}: {e}", socket.display()))?;
        let conn = Connection::from_socket(stream).map_err(|e| format!("wl conn: {e}"))?;
        let mut queue = conn.new_event_queue::<HarnessState>();
        let qh = queue.handle();
        let display = conn.display();
        let _reg = display.get_registry(&qh, ());

        let mut state = HarnessState::default();
        queue
            .roundtrip(&mut state)
            .map_err(|e| format!("roundtrip 1: {e}"))?;
        queue
            .roundtrip(&mut state)
            .map_err(|e| format!("roundtrip 2: {e}"))?;

        let out_name = state.output_name.as_deref().unwrap_or("");
        if !out_name.starts_with("HEADLESS-") {
            return Err(format!(
                "refusing non-headless output '{out_name}' in automated harness"
            ));
        }
        let vptr_mgr = state
            .vptr_mgr
            .clone()
            .ok_or("missing zwlr_virtual_pointer_manager_v1")?;
        let vkbd_mgr = state
            .vkbd_mgr
            .clone()
            .ok_or("missing zwp_virtual_keyboard_manager_v1")?;
        let seat = state.seat.clone().ok_or("missing wl_seat")?;
        let output = state.output.clone().ok_or("missing wl_output")?;

        let vptr = if vptr_mgr.version() >= 2 {
            vptr_mgr.create_virtual_pointer_with_output(Some(&seat), Some(&output), &qh, ())
        } else {
            vptr_mgr.create_virtual_pointer(Some(&seat), &qh, ())
        };
        let vkbd = vkbd_mgr.create_virtual_keyboard(&seat, &qh, ());

        // Upload minimal XKB keymap (ESC, A, LEFTSHIFT).
        let mut km_file = create_memfd("grader-keymap", MINIMAL_XKB_KEYMAP.len() + 1)
            .map_err(|e| format!("keymap memfd: {e}"))?;
        km_file
            .write_all(MINIMAL_XKB_KEYMAP.as_bytes())
            .and_then(|_| km_file.write_all(&[0]))
            .map_err(|e| format!("write keymap: {e}"))?;
        let km_fd: OwnedFd = km_file.into();
        vkbd.keymap(
            wl_keyboard::KeymapFormat::XkbV1 as u32,
            km_fd.as_fd(),
            (MINIMAL_XKB_KEYMAP.len() + 1) as u32,
        );
        queue
            .roundtrip(&mut state)
            .map_err(|e| format!("roundtrip 3: {e}"))?;

        let mut harness = Self {
            conn,
            queue,
            state,
            vptr,
            vkbd,
            width,
            height,
            t0: Instant::now(),
            _witness_hold: None,
            _layer_hold: None,
        };
        harness.map_witness()?;
        Ok(harness)
    }

    fn map_witness(&mut self) -> Result<(), String> {
        let qh = self.queue.handle();
        let comp = self.state.compositor.clone().ok_or("missing compositor")?;
        let shm = self.state.shm.clone().ok_or("missing shm")?;
        let xdg = self.state.xdg_wm.clone().ok_or("missing xdg_wm_base")?;

        let surf = comp.create_surface(&qh, ());
        let xdg_surf = xdg.get_xdg_surface(&surf, &qh, ());
        let toplevel = xdg_surf.get_toplevel(&qh, ());
        toplevel.set_title("rig-companion-witness".into());
        toplevel.set_app_id("rig-companion-witness".into());
        surf.commit();
        self.state.witness_surface = Some(surf.clone());

        let deadline = Instant::now() + Duration::from_secs(3);
        while !self.state.witness_configured && Instant::now() < deadline {
            self.pump(Duration::from_millis(20))?;
        }
        if !self.state.witness_configured {
            return Err("witness xdg_surface never configured".into());
        }

        let pixels = vec![WITNESS_BG_XRGB; (self.width * self.height) as usize];
        let (file, pool, buf) = make_shm_buffer(
            &shm,
            &qh,
            self.width,
            self.height,
            wl_shm::Format::Xrgb8888,
            &pixels,
        )?;
        surf.attach(Some(&buf), 0, 0);
        surf.damage_buffer(0, 0, self.width as i32, self.height as i32);
        surf.commit();
        self._witness_hold = Some((xdg_surf, toplevel, file, pool, buf));
        self.pump(Duration::from_millis(60))?;
        Ok(())
    }

    /// Map a calibration layer-shell overlay fixture covering the full output,
    /// with a single opaque magenta box at `(rx, ry, rw, rh)` and shaped input region
    /// matching that box. If `nc1_fault` is true, leaving the surface empties `wl_region`.
    pub fn map_layer_fixture(
        &mut self,
        rx: u32,
        ry: u32,
        rw: u32,
        rh: u32,
        nc1_fault: bool,
    ) -> Result<(), String> {
        let qh = self.queue.handle();
        let comp = self.state.compositor.clone().ok_or("missing compositor")?;
        let shm = self.state.shm.clone().ok_or("missing shm")?;
        let ls_mgr = self
            .state
            .layer_shell
            .clone()
            .ok_or("missing zwlr_layer_shell_v1")?;

        let surf = comp.create_surface(&qh, ());
        let layer = ls_mgr.get_layer_surface(
            &surf,
            self.state.output.as_ref(),
            zwlr_layer_shell_v1::Layer::Overlay,
            "rig-companion".into(),
            &qh,
            (),
        );
        layer.set_anchor(zwlr_layer_surface_v1::Anchor::all());
        layer.set_exclusive_zone(-1);
        layer.set_keyboard_interactivity(zwlr_layer_surface_v1::KeyboardInteractivity::None);
        layer.set_size(0, 0);

        let region = comp.create_region(&qh, ());
        region.add(rx as i32, ry as i32, rw as i32, rh as i32);
        surf.set_input_region(Some(&region));
        region.destroy();
        surf.commit();

        self.state.layer_surface = Some(surf.clone());
        self.state.layer_shell_surface = Some(layer);
        self.state.layer_configured = false;
        self.state.nc1_empty_on_leave = nc1_fault;

        let deadline = Instant::now() + Duration::from_secs(3);
        while !self.state.layer_configured && Instant::now() < deadline {
            self.pump(Duration::from_millis(20))?;
        }
        if !self.state.layer_configured {
            return Err("layer fixture never configured".into());
        }

        let mut pixels = vec![0u32; (self.width * self.height) as usize];
        for y in ry..(ry + rh).min(self.height) {
            for x in rx..(rx + rw).min(self.width) {
                pixels[(y * self.width + x) as usize] = OVERLAY_SENTINEL_ARGB;
            }
        }
        let (file, pool, buf) = make_shm_buffer(
            &shm,
            &qh,
            self.width,
            self.height,
            wl_shm::Format::Argb8888,
            &pixels,
        )?;
        surf.attach(Some(&buf), 0, 0);
        let region = comp.create_region(&qh, ());
        region.add(rx as i32, ry as i32, rw as i32, rh as i32);
        surf.set_input_region(Some(&region));
        region.destroy();
        surf.damage_buffer(0, 0, self.width as i32, self.height as i32);
        surf.commit();
        self._layer_hold = Some((file, pool, buf));
        self.pump(Duration::from_millis(60))?;
        Ok(())
    }

    pub fn unmap_layer_fixture(&mut self) -> Result<(), String> {
        if let Some(ls) = self.state.layer_shell_surface.take() {
            ls.destroy();
        }
        if let Some(s) = self.state.layer_surface.take() {
            s.attach(None, 0, 0);
            s.commit();
            s.destroy();
        }
        self._layer_hold = None;
        self.pump(Duration::from_millis(40))?;
        Ok(())
    }

    fn time_ms(&self) -> u32 {
        self.t0.elapsed().as_millis() as u32
    }

    pub fn move_pointer(&mut self, x: u32, y: u32) -> Result<(), String> {
        let t = self.time_ms();
        self.vptr.motion_absolute(t, x, y, self.width, self.height);
        self.vptr.frame();
        self.pump(Duration::from_millis(30))
    }

    pub fn click_at(&mut self, x: u32, y: u32) -> Result<(), String> {
        let t = self.time_ms();
        self.vptr.motion_absolute(t, x, y, self.width, self.height);
        self.vptr.frame();
        self.pump(Duration::from_millis(20))?;
        let t2 = self.time_ms();
        self.vptr
            .button(t2, BTN_LEFT, wl_pointer::ButtonState::Pressed);
        self.vptr.frame();
        self.pump(Duration::from_millis(20))?;
        let t3 = self.time_ms();
        self.vptr
            .button(t3, BTN_LEFT, wl_pointer::ButtonState::Released);
        self.vptr.frame();
        self.pump(Duration::from_millis(30))
    }

    pub fn press_key(&mut self, keycode: u32) -> Result<(), String> {
        let t = self.time_ms();
        self.vkbd.key(t, keycode, wl_keyboard::KeyState::Pressed as u32);
        if keycode == KEY_LEFTSHIFT {
            self.vkbd.modifiers(1, 0, 0, 0);
        }
        self.pump(Duration::from_millis(25))
    }

    pub fn release_key(&mut self, keycode: u32) -> Result<(), String> {
        let t = self.time_ms();
        self.vkbd
            .key(t, keycode, wl_keyboard::KeyState::Released as u32);
        if keycode == KEY_LEFTSHIFT {
            self.vkbd.modifiers(0, 0, 0, 0);
        }
        self.pump(Duration::from_millis(25))
    }

    pub fn tap_key(&mut self, keycode: u32) -> Result<(), String> {
        self.press_key(keycode)?;
        self.release_key(keycode)
    }

    pub fn screencopy(&mut self) -> Result<(ShmBuffer, Vec<u8>), String> {
        let qh = self.queue.handle();
        let mgr = self
            .state
            .screencopy_mgr
            .clone()
            .ok_or("missing zwlr_screencopy_manager_v1")?;
        let out = self.state.output.clone().ok_or("missing wl_output")?;
        self.state.capture = CaptureState::default();
        let _frame = mgr.capture_output(0, &out, &qh, ());
        let deadline = Instant::now() + Duration::from_secs(3);
        while !self.state.capture.ready && !self.state.capture.failed && Instant::now() < deadline {
            self.pump(Duration::from_millis(15))?;
        }
        if self.state.capture.failed || !self.state.capture.ready {
            return Err("screencopy failed or timed out".into());
        }
        let info = self.state.capture.buf_info.ok_or("missing buf info")?;
        let pixels = std::mem::take(&mut self.state.capture.pixels);
        Ok((info, pixels))
    }

    pub fn pump(&mut self, wait: Duration) -> Result<(), String> {
        let _ = self.conn.flush();
        let deadline = Instant::now() + wait;
        loop {
            self.queue
                .dispatch_pending(&mut self.state)
                .map_err(|e| format!("dispatch: {e}"))?;
            let _ = self.conn.flush();
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                break;
            }
            if let Some(guard) = self.conn.prepare_read() {
                let fd = guard.connection_fd().as_raw_fd();
                let mut pfd = libc::pollfd {
                    fd,
                    events: libc::POLLIN,
                    revents: 0,
                };
                let ms = rem.as_millis().min(20) as i32;
                let rc = unsafe { libc::poll(&mut pfd, 1, ms) };
                if rc > 0 {
                    let _ = guard.read();
                } else {
                    drop(guard);
                }
            }
        }
        self.queue
            .dispatch_pending(&mut self.state)
            .map_err(|e| format!("dispatch tail: {e}"))?;
        Ok(())
    }

    pub fn has_pointer(&self) -> bool {
        self.state.pointer.is_some()
    }

    pub fn take_clicks(&mut self) -> Vec<PointerClick> {
        std::mem::take(&mut self.state.clicks)
    }

    pub fn keyboard_log(&self) -> &KeyboardLog {
        &self.state.kb
    }

    pub fn reset_keyboard_log(&mut self) {
        self.state.kb.leaves = 0;
        self.state.kb.keys_pressed.clear();
        self.state.kb.keys_released.clear();
    }
}

/// Count pixels in a raw screencopy buffer that differ from `WITNESS_BG_XRGB` (ignoring alpha).
pub fn count_non_witness_pixels(info: ShmBuffer, raw: &[u8]) -> usize {
    let bg_b = (WITNESS_BG_XRGB & 0xFF) as u8;
    let bg_g = ((WITNESS_BG_XRGB >> 8) & 0xFF) as u8;
    let bg_r = ((WITNESS_BG_XRGB >> 16) & 0xFF) as u8;
    let mut diff = 0usize;
    for y in 0..info.height as usize {
        let row = &raw[y * info.stride as usize..y * info.stride as usize + (info.width as usize) * 4];
        for px in row.chunks_exact(4) {
            // XRGB8888 / BGRX8888 little-endian: [B, G, R, X]
            if px[0].abs_diff(bg_b) > 4 || px[1].abs_diff(bg_g) > 4 || px[2].abs_diff(bg_r) > 4 {
                diff += 1;
            }
        }
    }
    diff
}
