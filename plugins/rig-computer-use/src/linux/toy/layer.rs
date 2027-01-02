//! Her surface on wlr's layer shell, and what is asked of the compositor for it.

use std::path::Path;
use std::ptr::NonNull;
use std::sync::Mutex;
use std::sync::mpsc::Sender;

use bevy::math::{DVec2, IVec2, Rect};
use raw_window_handle::{
    DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, RawDisplayHandle,
    RawWindowHandle, WaylandDisplayHandle, WaylandWindowHandle, WindowHandle,
};
use wayland_client::protocol::{
    wl_buffer::WlBuffer, wl_compositor::WlCompositor, wl_keyboard::WlKeyboard, wl_output::WlOutput,
    wl_seat::WlSeat, wl_surface::WlSurface,
};
use wayland_client::{Connection, EventQueue, Proxy, QueueHandle};
use wayland_protocols::wp::cursor_shape::v1::client::wp_cursor_shape_manager_v1::WpCursorShapeManagerV1;
use wayland_protocols::wp::single_pixel_buffer::v1::client::wp_single_pixel_buffer_manager_v1::WpSinglePixelBufferManagerV1;
use wayland_protocols::wp::text_input::zv3::client::{
    zwp_text_input_manager_v3::ZwpTextInputManagerV3, zwp_text_input_v3::ZwpTextInputV3,
};
use wayland_protocols::wp::viewporter::client::{
    wp_viewport::WpViewport, wp_viewporter::WpViewporter,
};
use wayland_protocols_wlr::layer_shell::v1::client::{
    zwlr_layer_shell_v1::{Layer, ZwlrLayerShellV1},
    zwlr_layer_surface_v1::{Anchor, KeyboardInteractivity, ZwlrLayerSurfaceV1},
};

use super::listen::{Ask, Listener, Shortcut, Told};
use crate::linux::connect;
use crate::linux::shortcuts::hyprland_global_shortcuts_manager_v1::HyprlandGlobalShortcutsManagerV1;
use crate::screen::{lock, text};
use crate::toy::WINDOW;

/// A screen of the person's, in the logical pixels all of them share.
#[derive(Clone, Debug, PartialEq)]
pub struct Screen {
    /// The compositor's own for it.
    pub number: u32,
    pub output: WlOutput,
    pub name: Option<String>,
    pub at: IVec2,
    pub size: IVec2,
    pub scale: f32,
}

impl Screen {
    pub fn has(&self, place: DVec2) -> bool {
        let inside = place - self.at.as_dvec2();
        inside.cmpge(DVec2::ZERO).all() && inside.cmplt(self.size.as_dvec2()).all()
    }

    /// The place on it that is nearest to `place`.
    pub fn nearest(&self, place: DVec2) -> DVec2 {
        let first = self.at.as_dvec2();
        place.clamp(first, first + self.size.as_dvec2() - 1.0)
    }

    /// Whether a surface made for `other` is right on it.
    pub fn is_as(&self, other: &Self) -> bool {
        (self.at, self.size, self.scale) == (other.at, other.size, other.scale)
    }
}

/// Where the top left of a surface is among all screens, for the mouse on it.
pub struct Spot(pub Mutex<DVec2>);

/// What a surface of the layer shell is for.
pub struct Role {
    pub surface: WlSurface,
    /// Only to find out about a screen: shown as this, if it must be shown for that.
    pub probe: bool,
    pub pixel: Option<WlBuffer>,
}

/// A surface on the layer shell, until it is dropped.
pub struct Sheet {
    pub surface: WlSurface,
    pub screen: Screen,
    /// Where the part of the screen that bars leave free begins, among all screens.
    pub origin: DVec2,
    layer: ZwlrLayerSurfaceV1,
    viewport: WpViewport,
    connection: Connection,
}

/// A surface that only finds out about a screen, until it is dropped.
pub struct Probe {
    pub surface: WlSurface,
    layer: ZwlrLayerSurfaceV1,
}

impl Drop for Probe {
    fn drop(&mut self) {
        self.layer.destroy();
        self.surface.destroy();
    }
}

impl Drop for Sheet {
    fn drop(&mut self) {
        self.viewport.destroy();
        self.layer.destroy();
        self.surface.destroy();
        self.connection.flush().ok();
    }
}

impl HasWindowHandle for Sheet {
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        let surface = NonNull::new(self.surface.id().as_ptr()).ok_or(HandleError::Unavailable)?;
        let handle = WaylandWindowHandle::new(surface.cast());
        // SAFETY: it is destroyed only as this is dropped.
        Ok(unsafe { WindowHandle::borrow_raw(RawWindowHandle::Wayland(handle)) })
    }
}

impl HasDisplayHandle for Sheet {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
        let display = self.connection.backend().display_ptr();
        let display = NonNull::new(display).ok_or(HandleError::Unavailable)?;
        let handle = WaylandDisplayHandle::new(display.cast());
        // SAFETY: the connection is never closed, see `Layers::connect`.
        Ok(unsafe { DisplayHandle::borrow_raw(RawDisplayHandle::Wayland(handle)) })
    }
}

/// What is asked of the compositor for her surface.
#[derive(Clone, Debug, PartialEq)]
pub struct Asks {
    /// From the top left of the free part of the screen, in logical pixels.
    pub place: IVec2,
    /// Where it takes the mouse.
    pub solid: Vec<Rect>,
    /// Whether it has the keys, before every other window.
    pub keys: bool,
}

/// The connection to the compositor, until it is dropped.
pub struct Layers {
    connection: Connection,
    handle: QueueHandle<Listener>,
    compositor: WlCompositor,
    shell: ZwlrLayerShellV1,
    viewporter: WpViewporter,
    pixels: WpSinglePixelBufferManagerV1,
    seat: WlSeat,
    texts: Option<ZwpTextInputManagerV3>,
}

/// The keyboard, and what an input method writes with, such as a keyboard on the screen. The
/// compositor shows that one only for a window with the latter.
pub struct Typing {
    keyboard: WlKeyboard,
    text: Option<ZwpTextInputV3>,
}

impl Typing {
    pub fn release(self) {
        self.keyboard.release();
        self.text.inspect(ZwpTextInputV3::destroy);
    }
}

impl Drop for Layers {
    fn drop(&mut self) {
        self.connection.display().sync(&self.handle, Ask::End);
        self.flush();
    }
}

impl Layers {
    /// Connects to the compositor at `socket`, or else to the person's own, whose events `tell` gets
    /// once the listener lives. Waits for its answer.
    pub fn connect(
        socket: Option<&Path>,
        tell: Sender<Told>,
    ) -> Result<(Self, Listener, EventQueue<Listener>), String> {
        let (globals, queue) = connect::<Listener>(socket)?;
        let handle = queue.handle();
        let Some(backend) = globals.registry().backend().upgrade() else {
            return Err("the connection is closed".to_owned());
        };
        let layers = Self {
            compositor: globals.bind(&handle, 4..=6, ()).map_err(text)?,
            shell: globals.bind(&handle, 1..=4, ()).map_err(text)?,
            viewporter: globals.bind(&handle, 1..=1, ()).map_err(text)?,
            pixels: globals.bind(&handle, 1..=1, ()).map_err(text)?,
            seat: globals.bind(&handle, 5..=7, ()).map_err(text)?,
            texts: globals.bind(&handle, 1..=1, ()).ok(),
            connection: Connection::from_backend(backend.clone()),
            handle: handle.clone(),
        };
        let mice: Option<WpCursorShapeManagerV1> = globals.bind(&handle, 1..=1, ()).ok();
        let listener = Listener::new(&globals, &handle, mice, tell)?;
        // Hyprland's: other desktops have no keys for programs.
        let shortcuts = globals.bind::<HyprlandGlobalShortcutsManagerV1, _, _>(&handle, 1..=1, ());
        if let Ok(shortcuts) = shortcuts {
            for (id, about, what) in [
                ("33", "Write a line to your agent", Shortcut::Line),
                ("talk", "Hold to talk to your agent", Shortcut::Talk),
            ] {
                let [id, app, about] = [id, "rig", about].map(str::to_owned);
                shortcuts.register_shortcut(id, app, about, String::new(), &handle, what);
            }
        }
        // The graphics driver keeps to the display until its last surface goes, which Bevy may drop
        // after everything here. So the connection stays open until the process ends.
        std::mem::forget(backend);
        Ok((layers, listener, queue))
    }

    fn surface(
        &self,
        screen: Option<&Screen>,
        corner: DVec2,
        pixel: Option<WlBuffer>,
        probe: bool,
    ) -> (WlSurface, ZwlrLayerSurfaceV1) {
        let spot = Spot(Mutex::new(corner));
        let surface = self.compositor.create_surface(&self.handle, spot);
        let role = Role {
            surface: surface.clone(),
            probe,
            pixel,
        };
        let layer = self.shell.get_layer_surface(
            &surface,
            screen.map(|screen| &screen.output),
            Layer::Overlay,
            "rig-computer".to_owned(),
            &self.handle,
            role,
        );
        // The mouse goes through it until it has something to take it.
        let nowhere = self.compositor.create_region(&self.handle, ());
        surface.set_input_region(Some(&nowhere));
        nowhere.destroy();
        layer.set_keyboard_interactivity(KeyboardInteractivity::None);
        (surface, layer)
    }

    /// A surface over all that is free of `screen`, whose size the compositor then tells. Without one
    /// it tells also which screen the person is at, for which there must be something to see: one
    /// pixel, nearly transparent.
    pub fn probe(&self, screen: Option<&Screen>) -> Probe {
        let faint = u32::MAX / 255;
        let pixel = screen.is_none().then(|| {
            self.pixels
                .create_u32_rgba_buffer(0, 0, 0, faint, &self.handle, ())
        });
        let (surface, layer) = self.surface(screen, DVec2::ZERO, pixel, true);
        layer.set_anchor(Anchor::all());
        layer.set_size(0, 0);
        surface.commit();
        Probe { surface, layer }
    }

    /// A surface for her window at `place` on `screen`, of which what is free begins at `origin`.
    pub fn sheet(&self, screen: &Screen, origin: DVec2, place: DVec2) -> Sheet {
        let (surface, layer) = self.surface(Some(screen), origin + place, None, false);
        let [wide, high] = WINDOW;
        layer.set_anchor(Anchor::Top | Anchor::Left);
        layer.set_size(wide as u32, high as u32);
        let place = place.round().as_ivec2();
        layer.set_margin(place.y, 0, 0, place.x);
        // Its picture has the screen's own pixels, whatever the scale.
        let viewport = self.viewporter.get_viewport(&surface, &self.handle, ());
        viewport.set_destination(wide as i32, high as i32);
        surface.commit();
        Sheet {
            surface,
            screen: screen.clone(),
            origin,
            layer,
            viewport,
            connection: self.connection.clone(),
        }
    }

    /// Has it be as `asks`, at once.
    pub fn commit(&self, sheet: &Sheet, asks: &Asks) {
        let Asks { place, solid, keys } = asks;
        sheet.layer.set_margin(place.y, 0, 0, place.x);
        sheet.layer.set_keyboard_interactivity(if *keys {
            KeyboardInteractivity::Exclusive
        } else {
            KeyboardInteractivity::None
        });
        let region = self.compositor.create_region(&self.handle, ());
        for part in solid {
            let (from, to) = (part.min.floor().as_ivec2(), part.max.ceil().as_ivec2());
            let size = to - from;
            region.add(from.x, from.y, size.x, size.y);
        }
        sheet.surface.set_input_region(Some(&region));
        region.destroy();
        sheet.surface.commit();
        if let Some(Spot(corner)) = sheet.surface.data() {
            *lock(corner) = sheet.origin + place.as_dvec2();
        }
    }

    /// Has [`Told::LetGo`] told once the keys are back where they were.
    pub fn let_go(&self) {
        self.connection.display().sync(&self.handle, Ask::LetGo);
    }

    /// The keyboard, whose events come from now on.
    pub fn keyboard(&self) -> Typing {
        let texts = self.texts.as_ref();
        Typing {
            keyboard: self.seat.get_keyboard(&self.handle, ()),
            text: texts.map(|texts| texts.get_text_input(&self.seat, &self.handle, ())),
        }
    }

    pub fn flush(&self) {
        // Of a closed connection its thread tells.
        self.connection.flush().ok();
    }
}
