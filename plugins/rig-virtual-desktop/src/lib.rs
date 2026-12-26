//! A virtual desktop for each agent, and a live picture of it in Rig's window.
//!
//! - `desktop` runs one: a compositor without a screen, with everything on it in a process space
//!   of its own, a mouse and a keyboard, and a thread that follows the picture.
//! - `tool` is what the agent gets: `virtual_desktop`.
//! - `view` is what the person gets: the picture, beside the terminal.
//!
//! On other systems than Linux it adds nothing.

#[cfg(target_os = "linux")]
mod desktop;
#[cfg(target_os = "linux")]
mod input;
#[cfg(all(test, target_os = "linux"))]
mod tests;
#[cfg(target_os = "linux")]
mod tool;
#[cfg(target_os = "linux")]
mod view;

#[cfg(target_os = "linux")]
pub use tool::VIRTUAL_DESKTOP_TOOL;

/// The `virtual_desktop` tool and the live view.
#[derive(Default)]
pub struct VirtualDesktopPlugin;

impl rig_harness::prelude::Plugin for VirtualDesktopPlugin {
    fn build(&self, app: &mut rig_harness::prelude::App) {
        #[cfg(target_os = "linux")]
        {
            tool::add(app);
            view::add(app);
        }
        #[cfg(not(target_os = "linux"))]
        let _ = app;
    }
}
