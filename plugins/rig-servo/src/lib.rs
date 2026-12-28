//! An experimental window for the rig agent, drawn by the Servo browser
//! engine from plain HTML, CSS and JavaScript files the user can edit while
//! the agents work. `rig --servo` opens it.
//!
//! Rig stays the only place where agents, sessions, tools and permissions
//! live. The page gets the conversation as data ([`wire::Message`]) and asks
//! for one of four actions ([`wire::Action`]), which [`ServoPlugin`] checks.
//! Servo runs in a process of its own without Rig's environment, so a page
//! or an engine that crashes or hangs is replaced while the agents go on.
//!
//! ```no_run
//! use rig_harness::prelude::*;
//!
//! App::new().add_plugins(rig_servo::ServoPlugin);
//! ```

mod host;
mod versions;
mod view;
pub mod wire;

use std::path::PathBuf;

use bevy_ecs::prelude::Resource;
use rig_harness::prelude::*;
use rig_harness::roster::RosterPlugin;
use serde::Deserialize;

/// The Servo window's name as a front, and its option.
pub const FRONT: &str = "servo";

/// `[servo]` in `settings.toml`.
#[derive(Resource, Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ServoSettings {
    /// The `rig-servo-shell` program; `RIG_HOME/servo/rig-servo-shell`
    /// unless set.
    pub shell: Option<PathBuf>,
    /// The directory of the interface to edit; `RIG_HOME/servo/ui` unless
    /// set. Made with the interface this crate ships if it does not exist.
    pub ui: Option<PathBuf>,
}

/// `rig --servo`: the agents in a window drawn by Servo.
#[derive(Default)]
pub struct ServoPlugin;

impl Plugin for ServoPlugin {
    fn build(&self, app: &mut App) {
        app.add_setting::<ServoSettings>("servo")
            .add_front(Front::new(FRONT).on_flag(FRONT, "Show Rig in a window drawn by Servo"));
        let ours = |run: &Invoked| run.args.has_flag(FRONT);
        if app.world().get_resource().is_some_and(ours) {
            // The numbers the page lists the agents by, kept with the session.
            app.ensure_plugin(RosterPlugin);
        }
    }

    fn finish(&self, app: &mut App) {
        if app.runs_front(FRONT) {
            host::install(app);
        }
    }
}

#[cfg(test)]
mod tests;
