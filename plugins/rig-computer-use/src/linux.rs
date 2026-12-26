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

// Stands in for the Linux part until that is merged.
pub mod toy {
    pub fn add(_: &mut rig_harness::prelude::App) {}
}
mod ear;
mod eye;
mod hands;
mod keys;
mod shortcuts;
mod sign;
pub mod toy;
mod windows;

use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use wayland_client::globals::{GlobalList, GlobalListContents, registry_queue_init};
use wayland_client::protocol::wl_registry::WlRegistry;
use wayland_client::{Connection, Dispatch, EventQueue};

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

    pub fn eye(&self, dir: &Path) -> Result<Eye, String> {
        Eye::connect(self.0.as_deref(), dir)
    }

    pub fn hands(&self, dir: &Path) -> Result<Hands, String> {
        Hands::connect(self.0.as_deref(), dir.join("keymap"))
    }

    pub fn windows(&self) -> Result<Windows, String> {
        Windows::connect(self.0.as_deref())
    }

    pub fn ear(&self, person: Arc<Person>) -> Result<Ear, String> {
        Ear::listen(self.0.as_deref(), person)
    }

    pub fn sign(&self, dir: &Path) -> Result<Sign, String> {
        Sign::appear(self.0.as_deref(), dir)
    }

    /// Has `command` show its windows there.
    pub fn show_on(&self, command: &mut Command) {
        if let Some(socket) = &self.0 {
            command.env("WAYLAND_DISPLAY", socket);
        }
    }
}

/// Whether there is a compositor that has a place for the fox.
pub fn shows_windows() -> bool {
    struct Asks;
    ignore_registry!(Asks);
    connect::<Asks>(None).is_ok_and(|(globals, _)| {
        let globals = globals.contents().clone_list();
        globals
            .iter()
            .any(|global| global.interface == "zwlr_layer_shell_v1")
    })
}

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
