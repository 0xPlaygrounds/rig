//! Desktops for agents: one of their own, and the person's.
//!
//! - `computer`: the person's own computer, on Linux and macOS. `person` decides when they want it
//!   back, and `fox` is what shows them that an agent has it.
//! - `virtual_desktop` and `tool`, on Linux: a desktop without a screen for each agent, with
//!   everything on it in a process space of its own. `view` shows it live in Rig's window.
//! - Shared by both: `call`, a tool's calls; `act`, what an agent can do and how it is answered; and
//!   `desk`, what it does that on, with `input`, a mouse and a keyboard, and `screen`, following what
//!   is on one.
//! - `system` is what only the system can do, `linux` or `macos`, each with the same parts: an `Eye`
//!   sees, `Hands` point and type, an `Ear` hears that someone uses the computer, a `Sign` shows the
//!   fox, and `Windows` lists them.
//!
//! On other systems it adds nothing.

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod act;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod call;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod computer;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod desk;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod fox;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod input;
#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "macos")]
mod macos;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod person;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod screen;
#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
mod tests;
#[cfg(target_os = "linux")]
mod tool;
#[cfg(target_os = "linux")]
mod view;
#[cfg(target_os = "linux")]
mod virtual_desktop;

#[cfg(any(target_os = "linux", target_os = "macos"))]
pub use computer::COMPUTER_TOOL;
#[cfg(target_os = "linux")]
use linux as system;
#[cfg(target_os = "macos")]
use macos as system;
use rig_harness::prelude::{App, Plugin};
#[cfg(target_os = "linux")]
pub use tool::VIRTUAL_DESKTOP_TOOL;

/// The `virtual_desktop` tool and its live view, on Linux.
#[derive(Default)]
pub struct VirtualDesktopPlugin;

impl Plugin for VirtualDesktopPlugin {
    fn build(&self, app: &mut App) {
        #[cfg(target_os = "linux")]
        {
            tool::add(app);
            view::add(app);
        }
        #[cfg(not(target_os = "linux"))]
        let _ = app;
    }
}

/// The `computer` tool: the person's own screen, mouse and keyboard, on Linux and macOS.
#[derive(Default)]
pub struct ComputerPlugin;

impl Plugin for ComputerPlugin {
    fn build(&self, app: &mut App) {
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        computer::add(app, system::Host::own());
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        let _ = app;
    }
}
