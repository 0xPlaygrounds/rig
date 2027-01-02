//! Linux, on a Wayland compositor with wlr's protocols.

/// Has a type hear nothing of the globals that come and go.
macro_rules! ignore_registry {
    ($listener:ty) => {
        impl
            wayland_client::Dispatch<
                wayland_client::protocol::wl_registry::WlRegistry,
                wayland_client::globals::GlobalListContents,
            > for $listener
        {
            fn event(
                _: &mut Self,
                _: &wayland_client::protocol::wl_registry::WlRegistry,
                _: wayland_client::protocol::wl_registry::Event,
                _: &wayland_client::globals::GlobalListContents,
                _: &wayland_client::Connection,
                _: &wayland_client::QueueHandle<Self>,
            ) {
            }
        }
    };
}

mod ear;
mod eye;
mod hands;
mod keys;
mod outputs;
mod shortcuts;
mod sign;
pub mod toy;
mod windows;

use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr::NonNull;
use std::sync::Arc;
use std::time::Duration;

use raw_window_handle::{
    DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, RawDisplayHandle,
    RawWindowHandle, WaylandDisplayHandle, WaylandWindowHandle, WindowHandle,
};
use wayland_client::globals::{GlobalList, GlobalListContents, registry_queue_init};
use wayland_client::protocol::{
    wl_compositor::WlCompositor, wl_registry::WlRegistry, wl_surface::WlSurface,
};
use wayland_client::{Connection, Dispatch, EventQueue, Proxy, delegate_noop};

pub use ear::Ear;
pub use eye::Eye;
pub use hands::Hands;
pub use sign::Sign;
pub use windows::Windows;

use crate::person::Person;
use crate::screen::text;

/// Whether the ear never hears an agent's own input.
pub const TOLD_APART: bool = false;
/// How long after a program ended well a window it asked for may still open.
pub const OPENS_LATE: Duration = Duration::ZERO;
/// What an agent must know of this system.
pub const ABOUT: &str = "";

/// The computer this runs on, or else the one whose compositor is at a socket.
#[derive(Clone, Debug)]
pub struct Host(Option<PathBuf>);

impl Host {
    /// The one this runs on.
    pub fn own() -> Self {
        Self(None)
    }

    pub fn at(socket: &Path) -> Self {
        Self(Some(socket.to_owned()))
    }

    /// Whether the person allows it, or why not.
    pub fn allowed(&self) -> Result<(), String> {
        Ok(())
    }

    /// Where every Rig on this computer finds the same lock.
    pub fn shared(&self, dir: &Path) -> PathBuf {
        let beside = self.0.as_deref().unwrap_or(dir);
        beside.parent().unwrap_or(dir).to_owned()
    }

    /// Of the screen with the number `on`, as of all below, or of the first for 0.
    pub fn eye(&self, dir: &Path, on: u32) -> Result<Eye, String> {
        Eye::connect(self.0.as_deref(), dir, on)
    }

    pub fn hands(&self, dir: &Path, on: u32) -> Result<Hands, String> {
        Hands::connect(self.0.as_deref(), dir.join("keymap"), on)
    }

    pub fn windows(&self) -> Result<Windows, String> {
        Windows::connect(self.0.as_deref())
    }

    pub fn ear(&self, person: Arc<Person>) -> Result<Ear, String> {
        Ear::listen(self.0.as_deref(), person)
    }

    pub fn sign(&self, dir: &Path, on: u32) -> Result<Sign, String> {
        Sign::appear(self.0.as_deref(), dir, on)
    }

    /// Has `command` show its windows there.
    pub fn show_on(&self, command: &mut Command) {
        if let Some(socket) = &self.0 {
            command.env("WAYLAND_DISPLAY", socket);
        }
    }
}

/// A surface on the person's desktop that never shows, to ask what can draw there.
pub struct Canvas {
    surface: WlSurface,
    connection: Connection,
}

/// One, if there is a compositor that has a place for the fox. Waits for it to answer.
pub fn canvas() -> Option<Option<Canvas>> {
    let (globals, queue) = connect::<Blank>(None).ok()?;
    let mut known = globals.contents().clone_list().into_iter();
    known.find(|global| global.interface == "zwlr_layer_shell_v1")?;
    let handle = queue.handle();
    let compositor: WlCompositor = globals.bind(&handle, 1..=4, ()).ok()?;
    let surface = compositor.create_surface(&handle, ());
    let connection = Connection::from_backend(surface.backend().upgrade()?);
    connection.flush().ok()?;
    Some(Some(Canvas {
        surface,
        connection,
    }))
}

impl HasWindowHandle for Canvas {
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        let surface = NonNull::new(self.surface.id().as_ptr()).ok_or(HandleError::Unavailable)?;
        let handle = WaylandWindowHandle::new(surface.cast());
        // SAFETY: it is there as long as the connection, which this keeps.
        Ok(unsafe { WindowHandle::borrow_raw(RawWindowHandle::Wayland(handle)) })
    }
}

impl HasDisplayHandle for Canvas {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
        let display = self.connection.backend().display_ptr();
        let display = NonNull::new(display).ok_or(HandleError::Unavailable)?;
        let handle = WaylandDisplayHandle::new(display.cast());
        // SAFETY: this keeps the connection.
        Ok(unsafe { DisplayHandle::borrow_raw(RawDisplayHandle::Wayland(handle)) })
    }
}

/// Hears nothing of a [`Canvas`].
struct Blank;

ignore_registry!(Blank);
delegate_noop!(Blank: ignore WlCompositor);
delegate_noop!(Blank: ignore WlSurface);

/// Connects to the compositor at `socket`, or else to the person's own.
fn connect<S>(socket: Option<&Path>) -> Result<(GlobalList, EventQueue<S>), String>
where
    S: Dispatch<WlRegistry, GlobalListContents> + 'static,
{
    let connection = match socket {
        Some(socket) => Connection::from_socket(UnixStream::connect(socket).map_err(text)?),
        None => Connection::connect_to_env(),
    };
    registry_queue_init(&connection.map_err(text)?).map_err(text)
}
