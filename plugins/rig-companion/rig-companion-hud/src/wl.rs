//! The native Wayland half of the window: one full-output overlay
//! `zwlr_layer_surface_v1`, its shaped input region, pointer and touch input,
//! frame pacing, and presentation feedback.
//!
//! Vulkan WSI presents on the same `wl_surface` through the same libwayland
//! connection, on the thread that calls `App::update`. Everything set here
//! before an update (input region, viewport, frame callback, feedback) is
//! double-buffered state that the swapchain's `wl_surface.commit` applies
//! atomically with the pixels it belongs to.

use std::os::fd::{AsRawFd, RawFd};
use std::ptr::NonNull;

use raw_window_handle::{
    DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, RawDisplayHandle,
    RawWindowHandle, WaylandDisplayHandle, WaylandWindowHandle, WindowHandle,
};
use wayland_client::backend::Backend;
use wayland_client::globals::{BindError, GlobalList, GlobalListContents, registry_queue_init};
use wayland_client::protocol::{
    wl_callback, wl_compositor, wl_output, wl_pointer, wl_region, wl_registry, wl_seat, wl_surface,
    wl_touch,
};
use wayland_client::{Connection, Dispatch, EventQueue, Proxy, QueueHandle, WEnum, delegate_noop};
use wayland_protocols::wp::cursor_shape::v1::client::{
    wp_cursor_shape_device_v1::{Shape as CursorShape, WpCursorShapeDeviceV1},
    wp_cursor_shape_manager_v1::WpCursorShapeManagerV1,
};
use wayland_protocols::wp::fractional_scale::v1::client::{
    wp_fractional_scale_manager_v1::WpFractionalScaleManagerV1,
    wp_fractional_scale_v1::{self, WpFractionalScaleV1},
};
use wayland_protocols::wp::presentation_time::client::{
    wp_presentation::{self, WpPresentation},
    wp_presentation_feedback::{self, WpPresentationFeedback},
};
use wayland_protocols::wp::viewporter::client::{
    wp_viewport::WpViewport, wp_viewporter::WpViewporter,
};
use wayland_protocols::xdg::xdg_output::zv1::client::{
    zxdg_output_manager_v1::ZxdgOutputManagerV1,
    zxdg_output_v1::{self, ZxdgOutputV1},
};
use wayland_protocols_wlr::layer_shell::v1::client::{
    zwlr_layer_shell_v1::{Layer, ZwlrLayerShellV1},
    zwlr_layer_surface_v1::{self, Anchor, KeyboardInteractivity, ZwlrLayerSurfaceV1},
};

use crate::exit;
use crate::ipc::now_ms;

pub const NAMESPACE: &str = "rig-companion";
const BTN_LEFT: u32 = 0x110;

/// An axis-aligned box in whole surface-local logical pixels.
pub type IRect = [i32; 4];

/// Input and lifecycle events, in arrival order, surface-local logical pixels.
#[derive(Clone, Copy, Debug)]
pub enum Event {
    Motion { x: f32, y: f32 },
    /// `at_ms` is a lower bound for when the press physically happened.
    Down { x: f32, y: f32, at_ms: u64, touch: bool },
    Up { x: f32, y: f32 },
    Leave,
    /// The compositor showed the frame with this id at this time.
    Presented { frame: u64, at_ms: u64 },
    /// A sync following destruction of the overlay carrying this blank frame.
    Unmapped { frame: u64 },
}

#[derive(Clone, Debug, Default)]
pub struct OutputInfo {
    pub name: String,
    /// Compositor-global logical position and size.
    pub pos: (i32, i32),
    pub size: (i32, i32),
    mode: (i32, i32),
    scale: i32,
    rotated: bool,
    has_logical: bool,
}

struct Output {
    global: u32,
    proxy: wl_output::WlOutput,
    xdg: Option<ZxdgOutputV1>,
    info: OutputInfo,
}

/// The surface and the protocol objects that live and die with it.
struct Overlay {
    surface: wl_surface::WlSurface,
    layer: ZwlrLayerSurfaceV1,
    viewport: Option<WpViewport>,
    fractional: Option<WpFractionalScaleV1>,
}

impl Drop for Overlay {
    fn drop(&mut self) {
        if let Some(v) = &self.viewport {
            v.destroy();
        }
        if let Some(f) = &self.fractional {
            f.destroy();
        }
        self.layer.destroy();
        self.surface.destroy();
    }
}

#[derive(Default)]
struct State {
    outputs: Vec<Output>,
    outputs_changed: bool,
    xdg_outputs: Option<ZxdgOutputManagerV1>,
    pointer: Option<wl_pointer::WlPointer>,
    touch: Option<wl_touch::WlTouch>,
    shapes: Option<WpCursorShapeManagerV1>,
    shape_device: Option<WpCursorShapeDeviceV1>,
    shape: Option<CursorShape>,
    enter_serial: u32,
    at: (f32, f32),
    pointer_on: bool,
    finger: Option<i32>,
    overlay: Option<Overlay>,
    /// Output the surface is on, by `wl_output` identity.
    on: Option<wl_output::WlOutput>,
    configured: Option<(u32, u32)>,
    closed: bool,
    /// Preferred scale in 120ths, once the compositor said so.
    scale120: Option<u32>,
    frame_pending: Option<u64>,
    monotonic: bool,
    events: Vec<Event>,
    /// When the socket was last known drained: a press handled now cannot be
    /// older than this, whatever its own timestamp claims.
    last_poll_ms: u64,
}

/// Which optional and required globals this compositor offers.
#[derive(Clone, Copy, Debug)]
pub struct Support {
    pub layer_shell: bool,
    /// Without dmabuf no hardware swapchain can present; only a software
    /// Vulkan device (shm swapchain) works.
    pub dmabuf: bool,
}

pub struct Wayland {
    conn: Connection,
    queue: EventQueue<State>,
    compositor: Option<wl_compositor::WlCompositor>,
    layer_shell: Option<ZwlrLayerShellV1>,
    viewporter: Option<WpViewporter>,
    fractional: Option<WpFractionalScaleManagerV1>,
    presentation: Option<WpPresentation>,
    state: State,
    pub support: Support,
}

/// What wgpu needs to build a surface. Kept alive by Bevy's `RawHandleWrapper`.
pub struct SurfaceHandle {
    surface: wl_surface::WlSurface,
    backend: Backend,
}

impl HasWindowHandle for SurfaceHandle {
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        let ptr = NonNull::new(self.surface.id().as_ptr()).ok_or(HandleError::Unavailable)?;
        // SAFETY: the proxy is alive for as long as `self`.
        Ok(unsafe {
            WindowHandle::borrow_raw(RawWindowHandle::Wayland(WaylandWindowHandle::new(ptr.cast())))
        })
    }
}

impl HasDisplayHandle for SurfaceHandle {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
        let ptr = NonNull::new(self.backend.display_ptr()).ok_or(HandleError::Unavailable)?;
        // SAFETY: the backend keeps the display alive for as long as `self`.
        Ok(unsafe {
            DisplayHandle::borrow_raw(RawDisplayHandle::Wayland(WaylandDisplayHandle::new(
                ptr.cast(),
            )))
        })
    }
}

fn optional<T>(bound: Result<T, BindError>) -> Option<T> {
    bound.ok()
}

impl Wayland {
    /// Connect and bind globals. The error is a process exit code and reason.
    pub fn connect() -> Result<Self, (i32, String)> {
        let lost = |e: &dyn std::fmt::Display| (exit::NO_DISPLAY, format!("no Wayland display: {e}"));
        let conn = Connection::connect_to_env().map_err(|e| lost(&e))?;
        let (globals, mut queue): (GlobalList, EventQueue<State>) =
            registry_queue_init(&conn).map_err(|e| lost(&e))?;
        let qh = queue.handle();
        let mut state = State {
            xdg_outputs: optional(globals.bind(&qh, 1..=3, ())),
            shapes: optional(globals.bind(&qh, 1..=1, ())),
            monotonic: true,
            last_poll_ms: now_ms(),
            ..Default::default()
        };
        // Its capabilities event creates the pointer and touch objects.
        let _: Option<wl_seat::WlSeat> = optional(globals.bind(&qh, 1..=7, ()));
        let mut dmabuf = false;
        for g in globals.contents().clone_list() {
            match g.interface.as_str() {
                "wl_output" => state.add_output(globals.registry(), g.name, g.version, &qh),
                "zwp_linux_dmabuf_v1" => dmabuf = true,
                _ => {}
            }
        }
        let layer_shell: Option<ZwlrLayerShellV1> = optional(globals.bind(&qh, 1..=4, ()));
        let presentation = match globals.bind(&qh, 1..=1, ()) {
            Ok(p) => Some(p),
            Err(BindError::NotPresent) => None,
            Err(e) => return Err((exit::MISSING_GLOBAL, format!("wp_presentation: {e}"))),
        };
        let support = Support {
            layer_shell: layer_shell.is_some(),
            dmabuf,
        };
        let compositor = optional(globals.bind(&qh, 4..=6, ()));
        let viewporter = optional(globals.bind(&qh, 1..=1, ()));
        let fractional = optional(globals.bind(&qh, 1..=1, ()));
        queue.roundtrip(&mut state).map_err(|e| lost(&e))?;
        queue.roundtrip(&mut state).map_err(|e| lost(&e))?;
        Ok(Self {
            conn,
            queue,
            compositor,
            layer_shell,
            viewporter,
            fractional,
            presentation,
            state,
            support,
        })
    }

    /// Map the overlay on `output` (or where the compositor likes) and wait
    /// for its first configure.
    pub fn open(&mut self, output: Option<&str>) -> Result<(), (i32, String)> {
        let missing = |what: &str| (exit::MISSING_GLOBAL, format!("compositor lacks {what}"));
        let compositor = self.compositor.as_ref().ok_or_else(|| missing("wl_compositor v4"))?;
        let shell = self.layer_shell.as_ref().ok_or_else(|| missing("zwlr_layer_shell_v1"))?;
        let qh = self.queue.handle();
        let st = &mut self.state;

        let target = output
            .and_then(|name| st.outputs.iter().find(|o| o.info.name == name))
            .map(|o| o.proxy.clone());
        let surface = compositor.create_surface(&qh, ());
        let layer = shell.get_layer_surface(
            &surface,
            target.as_ref(),
            Layer::Overlay,
            NAMESPACE.into(),
            &qh,
            (),
        );
        layer.set_anchor(Anchor::all());
        layer.set_exclusive_zone(-1);
        layer.set_keyboard_interactivity(KeyboardInteractivity::None);
        layer.set_size(0, 0);
        // Nothing is clickable until something clickable has been drawn.
        let empty = compositor.create_region(&qh, ());
        surface.set_input_region(Some(&empty));
        empty.destroy();
        let viewport = self.viewporter.as_ref().map(|v| v.get_viewport(&surface, &qh, ()));
        // A fractional scale is only usable through a viewport.
        let fractional = viewport
            .as_ref()
            .and(self.fractional.as_ref())
            .map(|f| f.get_fractional_scale(&surface, &qh, ()));
        surface.commit();

        st.on = target;
        st.configured = None;
        st.closed = false;
        st.scale120 = None;
        st.frame_pending = None;
        st.pointer_on = false;
        st.finger = None;
        st.overlay = Some(Overlay { surface, layer, viewport, fractional });

        let deadline = now_ms() + 3000;
        while self.state.configured.is_none() && !self.state.closed && now_ms() < deadline {
            self.pump(&[], 50).map_err(|e| (exit::NO_DISPLAY, e))?;
        }
        if self.state.configured.is_none() {
            self.state.overlay = None;
            return Err((exit::INTERNAL, "the layer surface was never configured".into()));
        }
        // One more trip so a preferred scale sent right after it is known too.
        self.queue
            .roundtrip(&mut self.state)
            .map_err(|e| (exit::NO_DISPLAY, format!("wayland: {e}")))?;
        Ok(())
    }

    /// Destroy the surface. The swapchain on it must be gone already.
    pub fn close(&mut self) {
        self.state.overlay = None;
        self.state.configured = None;
        self.state.pointer_on = false;
        let _ = self.conn.flush();
    }

    /// Fence the preceding layer and surface destruction without blocking IPC.
    pub fn sync_unmap(&self, frame: u64) {
        self.conn.display().sync(&self.queue.handle(), Unmap(frame));
        self.flush();
    }

    pub fn is_open(&self) -> bool {
        self.state.overlay.is_some() && !self.state.closed
    }

    pub fn has_outputs(&self) -> bool {
        !self.state.outputs.is_empty()
    }

    pub fn handle(&self) -> Option<SurfaceHandle> {
        self.state.overlay.as_ref().map(|o| SurfaceHandle {
            surface: o.surface.clone(),
            backend: self.conn.backend(),
        })
    }

    /// Logical size of the surface.
    pub fn size(&self) -> (u32, u32) {
        self.state.configured.unwrap_or((1, 1))
    }

    pub fn scale(&self) -> f32 {
        let st = &self.state;
        if let Some(s) = st.scale120 {
            return s as f32 / 120.0;
        }
        self.current().map_or(1.0, |o| o.info.scale.max(1) as f32)
    }

    /// Physical buffer size for the current logical size and scale.
    pub fn buffer_size(&self) -> (u32, u32) {
        let (w, h) = self.size();
        let s = f64::from(self.scale());
        let px = |v: u32| ((f64::from(v) * s).round() as u32).max(1);
        (px(w), px(h))
    }

    fn current(&self) -> Option<&Output> {
        let st = &self.state;
        st.on
            .as_ref()
            .and_then(|p| st.outputs.iter().find(|o| o.proxy == *p))
            // Before the first `enter`, the size tells the outputs apart.
            .or_else(|| {
                let (w, h) = st.configured?;
                st.outputs.iter().find(|o| o.info.size == (w as i32, h as i32))
            })
            .or(st.outputs.first())
    }

    pub fn output(&self) -> OutputInfo {
        self.current().map(|o| o.info.clone()).unwrap_or_default()
    }

    pub fn outputs(&self) -> Vec<OutputInfo> {
        self.state.outputs.iter().map(|o| o.info.clone()).collect()
    }

    pub fn take_outputs_changed(&mut self) -> bool {
        std::mem::take(&mut self.state.outputs_changed)
    }

    pub fn take_events(&mut self) -> Vec<Event> {
        std::mem::take(&mut self.state.events)
    }

    /// True while the last committed frame has not been asked to be replaced.
    /// Rendering only when this is false keeps us off the blocking path in the
    /// swapchain when an output sleeps.
    pub fn frame_pending(&self) -> bool {
        self.state.frame_pending.is_some()
    }

    /// Stage everything the coming swapchain commit must carry with it.
    pub fn stage_frame(&mut self, frame: u64, region: &[IRect]) {
        let qh = self.queue.handle();
        let (w, h) = self.size();
        let scale = self.scale();
        let Some(o) = &self.state.overlay else { return };
        if let Some(compositor) = &self.compositor {
            let r = compositor.create_region(&qh, ());
            for [x, y, w, h] in region {
                r.add(*x, *y, *w, *h);
            }
            o.surface.set_input_region(Some(&r));
            r.destroy();
        }
        match &o.viewport {
            Some(v) => v.set_destination(w as i32, h as i32),
            None => o.surface.set_buffer_scale(scale.round().max(1.0) as i32),
        }
        o.surface.frame(&qh, Pace { frame, fallback: self.presentation.is_none() });
        self.state.frame_pending = Some(frame);
        if let Some(p) = &self.presentation {
            p.feedback(&o.surface, &qh, FrameId(frame));
        }
    }

    /// The swapchain had no image, so nothing was committed and no callback
    /// for the staged frame is on its way yet.
    pub fn unstage_frame(&mut self) {
        self.state.frame_pending = None;
    }

    pub fn set_cursor(&mut self, shape: CursorShape) {
        let st = &mut self.state;
        if st.pointer_on
            && st.shape != Some(shape)
            && let Some(dev) = &st.shape_device
        {
            dev.set_shape(st.enter_serial, shape);
            st.shape = Some(shape);
        }
    }

    pub fn flush(&self) {
        let _ = self.conn.flush();
    }

    /// Dispatch what is queued, then wait up to `timeout_ms` for the socket or
    /// any of `extra` to become readable, and dispatch again.
    pub fn pump(&mut self, extra: &[RawFd], timeout_ms: i32) -> Result<(), String> {
        let gone = |e: &dyn std::fmt::Display| format!("wayland connection lost: {e}");
        let guard = loop {
            // Mesa reads this socket too and may have queued events for us.
            if let Some(guard) = self.queue.prepare_read() {
                break guard;
            }
            self.queue.dispatch_pending(&mut self.state).map_err(|e| gone(&e))?;
        };
        let timeout = if self.state.events.is_empty() { timeout_ms } else { 0 };
        self.conn.flush().map_err(|e| gone(&e))?;
        let mut fds = [libc::pollfd { fd: -1, events: libc::POLLIN, revents: 0 }; 4];
        fds[0].fd = guard.connection_fd().as_raw_fd();
        for (slot, fd) in fds[1..].iter_mut().zip(extra) {
            slot.fd = *fd;
        }
        // SAFETY: `fds` is a valid array of pollfd; negative fds are ignored.
        unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, timeout) };
        if fds[0].revents != 0 {
            // `WouldBlock` only means another reader was faster.
            if let Err(e) = guard.read()
                && !matches!(&e, wayland_client::backend::WaylandError::Io(io)
                    if io.kind() == std::io::ErrorKind::WouldBlock)
            {
                return Err(gone(&e));
            }
        } else {
            drop(guard);
        }
        self.queue.dispatch_pending(&mut self.state).map_err(|e| gone(&e))?;
        self.state.last_poll_ms = now_ms();
        Ok(())
    }
}

impl State {
    fn add_output(
        &mut self,
        registry: &wl_registry::WlRegistry,
        name: u32,
        version: u32,
        qh: &QueueHandle<Self>,
    ) {
        let proxy: wl_output::WlOutput = registry.bind(name, version.min(4), qh, ());
        let xdg = self.xdg_outputs.as_ref().map(|m| m.get_xdg_output(&proxy, qh, name));
        self.outputs.push(Output { global: name, proxy, xdg, info: OutputInfo::default() });
    }

    /// A lower bound on when a press happened. Compositors stamp hardware
    /// events with monotonic milliseconds, but virtual pointers send whatever
    /// they like, so the claim only ever counts when it makes us stricter.
    fn press_time(&self, claimed: u32) -> u64 {
        let now = now_ms();
        let age = (now as u32).wrapping_sub(claimed);
        if age < 2000 { now - u64::from(age) } else { self.last_poll_ms.min(now) }
    }

    fn down(&mut self, time: u32, touch: bool) {
        let (x, y) = self.at;
        let at_ms = self.press_time(time);
        self.events.push(Event::Down { x, y, at_ms, touch });
    }

    fn motion(&mut self, x: f64, y: f64) {
        self.at = (x as f32, y as f32);
        self.events.push(Event::Motion { x: self.at.0, y: self.at.1 });
    }

    fn paced(&mut self, pace: &Pace) {
        if self.frame_pending == Some(pace.frame) {
            self.frame_pending = None;
            if pace.fallback {
                self.events.push(Event::Presented { frame: pace.frame, at_ms: now_ms() });
            }
        }
    }

    fn feedback(&mut self, frame: u64, event: wp_presentation_feedback::Event) {
        match event {
            wp_presentation_feedback::Event::Presented { tv_sec_hi, tv_sec_lo, tv_nsec, .. } => {
                let now = now_ms();
                let stamp = ((u64::from(tv_sec_hi) << 32) | u64::from(tv_sec_lo)) * 1000
                    + u64::from(tv_nsec) / 1_000_000;
                let sane = self.monotonic && stamp <= now && now - stamp < 1000;
                let at_ms = if sane { stamp } else { now };
                self.events.push(Event::Presented { frame, at_ms });
            }
            // No proof: leave the model waiting. Its frame_interval stays at
            // zero until a successor presents or the request times out.
            wp_presentation_feedback::Event::Discarded => {}
            _ => {}
        }
    }

    fn up(&mut self) {
        self.events.push(Event::Up { x: self.at.0, y: self.at.1 });
    }
}

/// Which swapchain commit a callback belongs to.
struct FrameId(u64);

delegate_noop!(State: ignore wl_compositor::WlCompositor);
delegate_noop!(State: ignore wl_region::WlRegion);
delegate_noop!(State: ignore ZwlrLayerShellV1);
delegate_noop!(State: ignore WpViewporter);
delegate_noop!(State: ignore WpViewport);
delegate_noop!(State: ignore WpFractionalScaleManagerV1);
delegate_noop!(State: ignore WpCursorShapeManagerV1);
delegate_noop!(State: ignore WpCursorShapeDeviceV1);
delegate_noop!(State: ignore ZxdgOutputManagerV1);

impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for State {
    fn event(
        st: &mut Self,
        registry: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        _: &GlobalListContents,
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        match event {
            wl_registry::Event::Global { name, interface, version } if interface == "wl_output" => {
                st.add_output(registry, name, version, qh);
            }
            wl_registry::Event::GlobalRemove { name } => {
                if let Some(i) = st.outputs.iter().position(|o| o.global == name) {
                    let gone = st.outputs.remove(i);
                    if let Some(x) = gone.xdg {
                        x.destroy();
                    }
                    if gone.proxy.version() >= 3 {
                        gone.proxy.release();
                    }
                    st.outputs_changed = true;
                }
            }
            _ => {}
        }
    }
}

impl Dispatch<wl_output::WlOutput, ()> for State {
    fn event(
        st: &mut Self,
        proxy: &wl_output::WlOutput,
        event: wl_output::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let Some(o) = st.outputs.iter_mut().find(|o| o.proxy == *proxy) else { return };
        let info = &mut o.info;
        match event {
            wl_output::Event::Name { name } => info.name = name,
            wl_output::Event::Scale { factor } => info.scale = factor,
            wl_output::Event::Geometry { x, y, transform, .. } => {
                if !info.has_logical {
                    info.pos = (x, y);
                }
                info.rotated = matches!(
                    transform,
                    WEnum::Value(
                        wl_output::Transform::_90
                            | wl_output::Transform::_270
                            | wl_output::Transform::Flipped90
                            | wl_output::Transform::Flipped270
                    )
                );
            }
            wl_output::Event::Mode { flags: WEnum::Value(f), width, height, .. }
                if f.contains(wl_output::Mode::Current) =>
            {
                info.mode = (width, height);
            }
            wl_output::Event::Done => {
                if !info.has_logical {
                    let s = info.scale.max(1);
                    let (w, h) = (info.mode.0 / s, info.mode.1 / s);
                    info.size = if info.rotated { (h, w) } else { (w, h) };
                }
                st.outputs_changed = true;
            }
            _ => {}
        }
    }
}

impl Dispatch<ZxdgOutputV1, u32> for State {
    fn event(
        st: &mut Self,
        _: &ZxdgOutputV1,
        event: zxdg_output_v1::Event,
        global: &u32,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let Some(o) = st.outputs.iter_mut().find(|o| o.global == *global) else { return };
        match event {
            zxdg_output_v1::Event::LogicalPosition { x, y } => {
                o.info.pos = (x, y);
                o.info.has_logical = true;
            }
            zxdg_output_v1::Event::LogicalSize { width, height } => {
                o.info.size = (width, height);
                o.info.has_logical = true;
            }
            zxdg_output_v1::Event::Name { name } if o.info.name.is_empty() => o.info.name = name,
            _ => {}
        }
        st.outputs_changed = true;
    }
}

impl Dispatch<wl_surface::WlSurface, ()> for State {
    fn event(
        st: &mut Self,
        surface: &wl_surface::WlSurface,
        event: wl_surface::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if st.overlay.as_ref().is_none_or(|o| o.surface != *surface) {
            return;
        }
        match event {
            wl_surface::Event::Enter { output } => {
                st.on = Some(output);
                st.outputs_changed = true;
            }
            wl_surface::Event::PreferredBufferScale { factor }
                if st.overlay.as_ref().is_some_and(|o| o.fractional.is_none()) =>
            {
                st.scale120 = Some(factor.max(1) as u32 * 120);
            }
            _ => {}
        }
    }
}

impl Dispatch<WpFractionalScaleV1, ()> for State {
    fn event(
        st: &mut Self,
        _: &WpFractionalScaleV1,
        event: wp_fractional_scale_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wp_fractional_scale_v1::Event::PreferredScale { scale } = event {
            st.scale120 = Some(scale.max(30));
        }
    }
}

impl Dispatch<ZwlrLayerSurfaceV1, ()> for State {
    fn event(
        st: &mut Self,
        layer: &ZwlrLayerSurfaceV1,
        event: zwlr_layer_surface_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if st.overlay.as_ref().is_none_or(|o| o.layer != *layer) {
            return;
        }
        match event {
            zwlr_layer_surface_v1::Event::Configure { serial, width, height } => {
                layer.ack_configure(serial);
                if width > 0 && height > 0 {
                    st.configured = Some((width, height));
                }
            }
            zwlr_layer_surface_v1::Event::Closed => st.closed = true,
            _ => {}
        }
    }
}

struct Pace {
    frame: u64,
    fallback: bool,
}

struct Unmap(u64);

impl Dispatch<wl_callback::WlCallback, Unmap> for State {
    fn event(
        st: &mut Self,
        _: &wl_callback::WlCallback,
        _: wl_callback::Event,
        tag: &Unmap,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        st.events.push(Event::Unmapped { frame: tag.0 });
    }
}

impl Dispatch<wl_callback::WlCallback, Pace> for State {
    fn event(
        st: &mut Self,
        _: &wl_callback::WlCallback,
        _: wl_callback::Event,
        pace: &Pace,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        st.paced(pace);
    }
}

impl Dispatch<WpPresentation, ()> for State {
    fn event(
        st: &mut Self,
        _: &WpPresentation,
        event: wp_presentation::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wp_presentation::Event::ClockId { clk_id } = event {
            st.monotonic = clk_id == libc::CLOCK_MONOTONIC as u32;
        }
    }
}

impl Dispatch<WpPresentationFeedback, FrameId> for State {
    fn event(
        st: &mut Self,
        _: &WpPresentationFeedback,
        event: wp_presentation_feedback::Event,
        frame: &FrameId,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        st.feedback(frame.0, event);
    }
}

impl Dispatch<wl_seat::WlSeat, ()> for State {
    fn event(
        st: &mut Self,
        seat: &wl_seat::WlSeat,
        event: wl_seat::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        let wl_seat::Event::Capabilities { capabilities: WEnum::Value(caps) } = event else {
            return;
        };
        if caps.contains(wl_seat::Capability::Pointer) {
            if st.pointer.is_none() {
                let p = seat.get_pointer(qh, ());
                st.shape_device = st.shapes.as_ref().map(|m| m.get_pointer(&p, qh, ()));
                st.pointer = Some(p);
            }
        } else if let Some(p) = st.pointer.take() {
            if let Some(d) = st.shape_device.take() {
                d.destroy();
            }
            if p.version() >= 3 {
                p.release();
            }
            st.pointer_on = false;
            st.events.push(Event::Leave);
        }
        if caps.contains(wl_seat::Capability::Touch) {
            if st.touch.is_none() {
                st.touch = Some(seat.get_touch(qh, ()));
            }
        } else if let Some(t) = st.touch.take() {
            if t.version() >= 3 {
                t.release();
            }
            st.finger = None;
        }
        // Never asks for a keyboard: this HUD has no use for one.
    }
}

impl Dispatch<wl_pointer::WlPointer, ()> for State {
    fn event(
        st: &mut Self,
        _: &wl_pointer::WlPointer,
        event: wl_pointer::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_pointer::Event::Enter { serial, surface_x, surface_y, .. } => {
                st.enter_serial = serial;
                st.shape = None;
                st.pointer_on = true;
                st.motion(surface_x, surface_y);
            }
            wl_pointer::Event::Motion { surface_x, surface_y, .. } => {
                st.motion(surface_x, surface_y);
            }
            wl_pointer::Event::Leave { .. } => {
                st.pointer_on = false;
                st.events.push(Event::Leave);
            }
            wl_pointer::Event::Button { time, button: BTN_LEFT, state: WEnum::Value(s), .. } => {
                match s {
                    wl_pointer::ButtonState::Pressed => st.down(time, false),
                    _ => st.up(),
                }
            }
            _ => {}
        }
    }
}

impl Dispatch<wl_touch::WlTouch, ()> for State {
    fn event(
        st: &mut Self,
        _: &wl_touch::WlTouch,
        event: wl_touch::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_touch::Event::Down { time, id, x, y, .. } if st.finger.is_none() => {
                st.finger = Some(id);
                st.motion(x, y);
                st.down(time, true);
            }
            wl_touch::Event::Motion { id, x, y, .. } if st.finger == Some(id) => st.motion(x, y),
            wl_touch::Event::Up { id, .. } if st.finger == Some(id) => {
                st.finger = None;
                st.up();
                st.events.push(Event::Leave);
            }
            wl_touch::Event::Cancel => {
                st.finger = None;
                st.events.push(Event::Leave);
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wp_presentation_feedback::Event as Feedback;

    #[test]
    fn pacing_and_discard_are_not_presentation_evidence() {
        let mut st = State { frame_pending: Some(1), ..Default::default() };
        st.paced(&Pace { frame: 1, fallback: false });
        assert!(st.frame_pending.is_none());
        st.feedback(1, Feedback::Discarded);
        assert!(st.events.is_empty());
        st.feedback(2, Feedback::Presented {
            tv_sec_hi: 0, tv_sec_lo: 0, tv_nsec: 0, refresh: 0,
            seq_hi: 0, seq_lo: 0, flags: WEnum::Unknown(0),
        });
        assert!(matches!(st.events[..], [Event::Presented { frame: 2, .. }]));
    }

    #[test]
    fn fallback_accepts_only_the_current_frame_callback() {
        let mut st = State { frame_pending: Some(2), ..Default::default() };
        st.paced(&Pace { frame: 1, fallback: true });
        assert_eq!(st.frame_pending, Some(2));
        st.paced(&Pace { frame: 2, fallback: true });
        assert!(matches!(st.events[..], [Event::Presented { frame: 2, .. }]));
    }
}
