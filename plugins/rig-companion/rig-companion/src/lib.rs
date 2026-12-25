//! `rig-companion`: a desktop companion for the Rig coding agent.
//!
//! The plugin links no renderer and touches no desktop. It supervises two children and stands
//! between them and the model:
//!
//! - `rig-companion-hud` draws the companion and takes the person's clicks;
//! - `rig-companion-seat` alone can see or touch the desktop.
//!
//! Modes climb a ladder: `guide` looks and points, `background` acts on named interface
//! elements, `drive` moves the pointer and types. One pure function, [`policy::vet`], decides
//! what a call may do. It runs in Gate, and again in the tool's observer, because an approval
//! starts a call without running Gate again; the seat then checks the desktop itself.
//! What both must judge alike is one source file, `shared.rs`, compiled into each.

// Bevy systems declare what they touch in their parameters' types.
#![allow(clippy::too_many_arguments, clippy::type_complexity)]

mod args;
mod confirm;
mod host;
mod mode;
pub mod policy;
mod project;
mod settings;
mod shared;
mod systems;
mod tools;
mod voice;

#[cfg(test)]
mod tests;

pub use args::{ActArgs, DrawArgs, ModeArgs, ObserveArgs};
pub use host::{Host, Launch, Program};
pub use mode::{Companion, SavedMode};
pub use settings::{CompanionSettings, PrivacySettings};
pub use systems::{
    CompanionElideSystems, CompanionGateSystems, CompanionGuardSystems, elide_screenshots,
};

use rig_harness::prelude::*;

/// The name decisions and approvals carry.
pub const PLUGIN: &str = "rig-companion";
/// Reads or changes the mode.
pub const MODE_TOOL: &str = "companion_mode";
/// Looks at the screen.
pub const OBSERVE_TOOL: &str = "screen_observe";
/// Draws on the overlay.
pub const DRAW_TOOL: &str = "overlay_draw";
/// Acts on the desktop.
pub const ACT_TOOL: &str = "desktop_act";

/// Looks at the screen, for the voice operator.
pub const VOICE_OBSERVE_TOOL: &str = "desktop_observe";
/// Focuses a window, for the voice operator.
pub const FOCUS_TOOL: &str = "focus_window";
/// Passes on to an agent what the voice operator saw or was asked about it.
pub const DELEGATE_TOOL: &str = "delegate_screen_to_agent";

/// The companion: `[companion]` and `[privacy]` in `settings.toml`, `/companion`, and the
/// `companion_mode`, `screen_observe`, `overlay_draw` and `desktop_act` tools.
#[derive(Default)]
pub struct CompanionPlugin;

impl Plugin for CompanionPlugin {
    fn build(&self, app: &mut App) {
        systems::build(app);
    }

    fn finish(&self, app: &mut App) {
        systems::finish(app);
    }
}
