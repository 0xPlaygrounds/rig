//! Isolated headless Wayland desktop plugin for the rig coding agent.
//!
//! On Linux, adds the `desktop` and `screen` tools and the `/desktop` slash command so an
//! agent can launch, see, and drive graphical applications and browsers on a private headless
//! Wayland compositor without disturbing the host display, focus, clipboard, or browser
//! profile. On other targets the plugin adds nothing.
//!
//! ```no_run
//! use rig_harness::prelude::*;
//! use rig_plugins::hidden_desktop_wayland::HiddenDesktopWaylandPlugin;
//!
//! // Added after the harness plugins, as `built_in_plugins!` does.
//! let mut app = App::new();
//! app.add_plugins(HiddenDesktopWaylandPlugin);
//! ```

#[cfg(target_os = "linux")]
mod error;
#[cfg(target_os = "linux")]
mod plugin;
#[cfg(target_os = "linux")]
mod schema;
#[cfg(target_os = "linux")]
mod supervise;
#[cfg(target_os = "linux")]
mod sway_ipc;
#[cfg(target_os = "linux")]
mod wl;

#[cfg(target_os = "linux")]
pub use plugin::{
    DESKTOP_TOOL, DesktopElideSystems, DesktopGateSystems, DesktopGuardSystems, DesktopSettings,
    PLUGIN_NAME, SCREEN_TOOL, elide_conversation_screenshots,
};

#[cfg(target_os = "linux")]
fn lock<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Optional rig-harness plugin providing the `desktop` and `screen` tools and `/desktop` on
/// Linux. Elsewhere, where headless sway is not available, it adds nothing.
#[derive(Default)]
pub struct HiddenDesktopWaylandPlugin;

impl rig_harness::prelude::Plugin for HiddenDesktopWaylandPlugin {
    /// Its name in `settings.toml`.
    fn name(&self) -> &str {
        "rig_hidden_desktop_wayland::HiddenDesktopWaylandPlugin"
    }

    fn build(&self, app: &mut rig_harness::prelude::App) {
        #[cfg(target_os = "linux")]
        plugin::build(app);
        #[cfg(not(target_os = "linux"))]
        let _ = app;
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests;
