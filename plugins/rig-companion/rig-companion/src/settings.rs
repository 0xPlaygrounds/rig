//! `[companion]` and `[privacy]` of `RIG_HOME/settings.toml`.

use std::path::PathBuf;

use bevy_ecs::prelude::*;
use rig_companion_proto::hud::Mode;
use serde::Deserialize;

/// `[companion]`.
#[derive(Resource, Deserialize, Clone, Debug)]
#[serde(default, deny_unknown_fields)]
pub struct CompanionSettings {
    /// Run at all. Off, no tool is offered and nothing starts.
    pub enabled: bool,
    /// The mode a new session starts in; `drive` starts in `background`, and lets the desktop
    /// operator drive on every task the person gives it.
    pub mode: Mode,
    /// Let `drive` be asked for.
    pub allow_drive: bool,
    /// Ask before a click on something neither an accessible name nor the agent identifies.
    pub confirm_unknown_click: bool,
    /// Newest screenshots kept in what the model is sent.
    pub keep_screenshots: usize,
    /// Minutes without a Drive action before Drive ends.
    pub idle_minutes: u64,
    /// The overlay's binary, in place of the one beside rig or on `PATH`.
    pub hud_bin: Option<PathBuf>,
    /// The seat's binary, likewise.
    pub seat_bin: Option<PathBuf>,
}

impl CompanionSettings {
    /// Whether an agent may drive at all.
    pub(crate) fn drives(&self) -> bool {
        self.allow_drive || self.mode == Mode::Drive
    }
}

impl Default for CompanionSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            mode: Mode::Guide,
            allow_drive: false,
            confirm_unknown_click: true,
            keep_screenshots: 3,
            idle_minutes: 15,
            hud_bin: None,
            seat_bin: None,
        }
    }
}

/// `[privacy]`: while any of these is on screen, focused or not, nothing is captured.
#[derive(Resource, Deserialize, Clone, Debug)]
#[serde(default, deny_unknown_fields)]
pub struct PrivacySettings {
    /// Window classes, compared without case.
    pub excluded_apps: Vec<String>,
    /// Layer namespaces, such as notifications; a trailing `*` matches a prefix.
    pub excluded_layers: Vec<String>,
}

impl Default for PrivacySettings {
    fn default() -> Self {
        let owned = |names: &[&str]| names.iter().map(|name| (*name).to_owned()).collect();
        Self {
            excluded_apps: owned(&[
                "org.keepassxc.KeePassXC",
                "keepassxc",
                "1password",
                "bitwarden",
                "com.bitwarden.desktop",
                "proton-pass",
                "enpass",
                "seahorse",
                "org.gnome.seahorse.Application",
                "polkit-gnome-authentication-agent-1",
                "hyprpolkitagent",
                "pinentry",
                "gcr-prompter",
                "signal",
            ]),
            excluded_layers: owned(&[
                "notifications*",
                "swaync*",
                "mako*",
                "dunst*",
                "hyprlock*",
                "polkit*",
            ]),
        }
    }
}
