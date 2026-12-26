//! Desktops for agents: one of their own, and the person's.
//!
//! - `virtual_desktop` and `tool`: a desktop without a screen for each agent, with everything on it
//!   in a process space of its own. `view` shows it live in Rig's window.
//! - `computer`: the person's own computer. `person` notices when they want it back, and `fox` shows
//!   them that an agent has it.
//! - Shared by both: `act`, what an agent can do and how it is answered; `input`, a mouse and a
//!   keyboard; and `screen`, following what is on one.
//!
//! On other systems than Linux it adds nothing.

#[cfg(target_os = "linux")]
mod act;
#[cfg(target_os = "linux")]
mod computer;
#[cfg(target_os = "linux")]
mod fox;
#[cfg(target_os = "linux")]
mod input;
#[cfg(target_os = "linux")]
mod person;
#[cfg(target_os = "linux")]
mod screen;
#[cfg(all(test, target_os = "linux"))]
mod tests;
#[cfg(target_os = "linux")]
mod tool;
#[cfg(target_os = "linux")]
mod view;
#[cfg(target_os = "linux")]
mod virtual_desktop;
#[cfg(target_os = "linux")]
mod windows;

#[cfg(target_os = "linux")]
pub use computer::COMPUTER_TOOL;
use rig_harness::prelude::{App, Plugin};
#[cfg(target_os = "linux")]
pub use tool::VIRTUAL_DESKTOP_TOOL;

/// The `virtual_desktop` tool and its live view.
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

/// The `computer` tool: the person's own screen, mouse and keyboard.
#[derive(Default)]
pub struct ComputerPlugin;

impl Plugin for ComputerPlugin {
    fn build(&self, app: &mut App) {
        #[cfg(target_os = "linux")]
        computer::add(app);
        #[cfg(not(target_os = "linux"))]
        let _ = app;
    }
}
