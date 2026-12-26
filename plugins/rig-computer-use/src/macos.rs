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
use objc2_core_foundation::CGRect;
use objc2_core_graphics::{
    CGDisplayBounds, CGMainDisplayID, CGPreflightListenEventAccess, CGPreflightPostEventAccess,
    CGPreflightScreenCaptureAccess, CGRequestListenEventAccess, CGRequestPostEventAccess,
    CGRequestScreenCaptureAccess,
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

use crate::person::Person;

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

    pub fn eye(&self, _: &Path) -> Result<Eye, String> {
        Eye::open()
    }

    pub fn hands(&self, _: &Path) -> Result<Hands, String> {
        Ok(Hands::new())
    }

    pub fn windows(&self) -> Result<Windows, String> {
        Ok(Windows)
    }

    pub fn ear(&self, person: Arc<Person>) -> Result<Ear, String> {
        Ear::listen(person)
    }

    pub fn sign(&self, dir: &Path) -> Result<Sign, String> {
        Sign::appear(dir)
    }

    /// Has `command` show its windows there, as all do.
    pub fn show_on(&self, _: &mut Command) {}
}

/// What to ask a graphics card about: nothing here, since every one draws on every screen.
pub struct Canvas;

/// None unless this runs in someone's session at the screen. Elsewhere, as over SSH, AppKit ends a
/// program that asks for a window.
pub fn canvas() -> Option<Option<Canvas>> {
    objc2_core_graphics::CGSessionCopyCurrentDictionary().map(|_| None)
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

/// The main screen's place and size, in points.
fn bounds() -> CGRect {
    CGDisplayBounds(CGMainDisplayID())
}
