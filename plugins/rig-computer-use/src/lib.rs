//! Desktops for agents: one of their own, and the person's.
//!
//! - `computer`: the person's own computer, on Linux and macOS. `person` decides when they want it
//!   back.
//! - `face`: the fox in the corner, who shows that an agent has it and hands agent 33 what the person
//!   writes to her. `fox` is what she looks like.
//! - `virtual_desktop` and `tool`, on Linux: a desktop without a screen for each agent, with
//!   everything on it in a process space of its own. `view` shows it live in Rig's window.
//! - Shared by both: `call`, a tool's calls; `act`, what an agent can do and how it is answered; and
//!   `desk`, what it does that on, with `input`, a mouse and a keyboard, and `screen`, following what
//!   is on one.
//! - `system` is what only the system can do, `linux` or `macos`, each with the same parts: an `Eye`
//!   sees, `Hands` point and type, an `Ear` hears that someone uses the computer, a `Sign` shows the
//!   fox and what is written to her, and `Windows` lists them.
//!
//! On other systems it adds nothing.

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod act;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod call;
#[cfg(all(target_os = "linux", feature = "companion"))]
pub mod companion;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod computer;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod desk;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod draws;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod face;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod figure;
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
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod sense;
#[cfg(target_os = "linux")]
mod stream;
#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
mod tests;
#[cfg(target_os = "linux")]
mod tool;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod toy;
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
            stream::add(app);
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

/// The fox in the corner, on Linux and macOS: a click or a key opens one line to agent 33, the
/// orchestrator, which she adds, and its answer shows beside her. In a run with the terminal view.
#[derive(Default)]
pub struct FoxPlugin;

impl Plugin for FoxPlugin {
    fn build(&self, app: &mut App) {
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            use rig_basics::orchestrator::OrchestratorPlugin;
            rig_harness::load::<OrchestratorPlugin>(app, "rig-basics", "");
            draws::offer(app);
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        let _ = app;
    }

    fn finish(&self, app: &mut App) {
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            use bevy::render::RenderApp;
            use rig_harness::prelude::AppCliExt as _;
            // Without one there is no window for her.
            if app.runs_front(rig_tui::FRONT) && app.get_sub_app(RenderApp).is_some() {
                face::add(app, system::Host::own());
                toy::body::add(app);
                system::toy::add(app);
            }
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        let _ = app;
    }
}
