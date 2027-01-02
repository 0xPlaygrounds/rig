//! macOS 14 and later.

mod ear;
mod element;
mod eye;
mod hands;
mod sign;
pub mod toy;
pub mod windows;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use objc2_application_services::AXIsProcessTrusted;
use objc2_core_foundation::{CFRetained, CGRect};
use objc2_core_graphics::{
    CGDirectDisplayID, CGDisplayBounds, CGDisplayCopyDisplayMode, CGDisplayMode, CGDisplayRotation,
    CGError, CGGetActiveDisplayList, CGMainDisplayID, CGPreflightListenEventAccess,
    CGPreflightPostEventAccess, CGPreflightScreenCaptureAccess, CGRequestListenEventAccess,
    CGRequestPostEventAccess, CGRequestScreenCaptureAccess,
};

pub use ear::Ear;
#[cfg(test)]
pub use element::Element;
pub use eye::Eye;
pub use hands::Hands;
pub use sign::Sign;
pub use windows::Windows;

use raw_window_handle::{
    DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, WindowHandle,
};

use crate::desk::Monitor;
use crate::person::Person;
use crate::screen::shown_size;

/// Whether the ear never hears an agent's own input: each event of it carries [`MARK`].
pub const TOLD_APART: bool = true;
/// On an agent's own mouse and keyboard events.
const MARK: i64 = 0x5249_4746_4f58;
/// How long after a program ended well a window it asked for may still open: `open` ends at once.
pub const OPENS_LATE: Duration = Duration::from_secs(8);
/// What an agent must know of this system.
pub const ABOUT: &str = " It is a Mac: shortcuts use `cmd`, `alt` is Option, and `open` starts an application \
    with a command such as [\"open\", \"-a\", \"TextEdit\", \"/a/file\"].";

/// The computer this runs on.
#[derive(Clone, Debug)]
pub struct Host;

impl Host {
    /// The one this runs on.
    pub fn own() -> Self {
        Self
    }

    /// Whether the person allows it. Asks them if not, and says what to do.
    pub fn allowed(&self) -> Result<(), String> {
        let mut missing = Vec::new();
        if !CGPreflightScreenCaptureAccess() {
            CGRequestScreenCaptureAccess();
            missing.push("Screen & System Audio Recording");
        }
        // SAFETY: it only asks.
        let trusted = unsafe { AXIsProcessTrusted() };
        if !trusted || !CGPreflightPostEventAccess() {
            CGRequestPostEventAccess();
            missing.push("Accessibility");
        }
        if !CGPreflightListenEventAccess() {
            CGRequestListenEventAccess();
            missing.push("Input Monitoring");
        }
        if missing.is_empty() {
            return Ok(());
        }
        Err(format!(
            "macOS does not allow it yet. Ask the user to open System Settings > Privacy & Security, turn on {} \
             for the program Rig runs in, such as their terminal, and start that program again",
            missing.join(" and ")
        ))
    }

    /// Where every Rig of this person finds the same lock.
    pub fn shared(&self, dir: &Path) -> PathBuf {
        dir.parent().unwrap_or(dir).to_owned()
    }

    /// Of the screen with the number `on`, as of all below, or of the main one for 0.
    pub fn eye(&self, _: &Path, on: u32) -> Result<Eye, String> {
        Eye::open(display(on))
    }

    pub fn hands(&self, _: &Path, on: u32) -> Result<Hands, String> {
        Ok(Hands::new(display(on)))
    }

    pub fn windows(&self) -> Result<Windows, String> {
        Ok(Windows)
    }

    pub fn ear(&self, person: Arc<Person>) -> Result<Ear, String> {
        Ear::listen(person)
    }

    pub fn sign(&self, dir: &Path, on: u32) -> Result<Sign, String> {
        Sign::appear(dir, display(on))
    }

    /// Has `command` show its windows there, as all do.
    pub fn show_on(&self, _: &mut Command) {}
}

/// What to ask a graphics card about: nothing here, since every one draws on every screen.
pub struct Canvas;

/// None unless this runs at the Mac's own screen.
pub fn canvas() -> Option<Option<Canvas>> {
    rig_harness::harness_protocol::launch::at_screen().then_some(None)
}

impl HasWindowHandle for Canvas {
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        Err(HandleError::NotSupported)
    }
}

impl HasDisplayHandle for Canvas {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
        Err(HandleError::NotSupported)
    }
}

/// The screen `on`, or the main one for 0.
fn display(on: u32) -> CGDirectDisplayID {
    if on == 0 { CGMainDisplayID() } else { on }
}

/// How many pixels a picture of this screen has: of its own, of which a point may be several.
fn pixels(display: CGDirectDisplayID) -> [usize; 2] {
    let mode: Option<CFRetained<CGDisplayMode>> = CGDisplayCopyDisplayMode(display);
    let each = CGDisplayMode::pixel_width(mode.as_deref()) as f64
        / CGDisplayMode::width(mode.as_deref()).max(1) as f64;
    // By its place, which is as it hangs, and not by the mode, which is not.
    let size = CGDisplayBounds(display).size;
    [size.width, size.height].map(|side| (side * each).round() as usize)
}

/// The screens there are now.
fn monitors() -> Result<Vec<Monitor>, String> {
    let (mut ids, mut count) = ([0; 16], 0);
    // SAFETY: there is room for as many as it is told.
    let told = unsafe { CGGetActiveDisplayList(ids.len() as u32, ids.as_mut_ptr(), &mut count) };
    if told != CGError::Success {
        return Err(format!("macOS does not tell its screens: {told:?}"));
    }
    let main = CGMainDisplayID();
    let ids = ids.into_iter().take(count as usize);
    let monitors = ids.enumerate().map(|(place, id)| {
        let CGRect { origin, size } = CGDisplayBounds(id);
        Monitor {
            id,
            name: if id == main {
                "main".to_owned()
            } else {
                format!("screen-{}", place + 1)
            },
            size: shown_size(pixels(id).map(|side| side as u32)),
            at: [origin.x as i32, origin.y as i32],
            takes: [size.width as i32, size.height as i32],
            turned: CGDisplayRotation(id) as u32,
        }
    });
    Ok(monitors.collect())
}
