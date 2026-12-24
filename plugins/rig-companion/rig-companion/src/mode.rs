//! The mode, who drives, and how both change.

use bevy_ecs::prelude::*;
use bevy_reflect::prelude::*;
use rig_companion_proto::hud::Mode;
use rig_companion_proto::seat::{DisarmReason, Takeover};
use rig_harness::rig_ecs::session_log::ReflectSaved;

use crate::host::Host;
use crate::policy::Vet;
use crate::settings::CompanionSettings;

/// The companion as it stands.
#[derive(Resource, Debug)]
pub struct Companion {
    mode: Mode,
    driver: Option<Entity>,
    pub(crate) paused: bool,
    pub(crate) takeover: Takeover,
    /// Whether the overlay is up, and with it the Stop that Drive must never be without.
    pub(crate) overlay: bool,
    pub(crate) disabled: Option<String>,
}

impl Default for Companion {
    fn default() -> Self {
        Self {
            mode: Mode::Guide,
            driver: None,
            paused: false,
            takeover: Takeover::None,
            overlay: false,
            disabled: None,
        }
    }
}

/// The mode a session comes back in, by name: never `drive`.
#[derive(Resource, Reflect, Clone, Debug, Default, PartialEq, Eq)]
#[reflect(Resource, Saved, Default, Clone, Debug, PartialEq)]
pub struct SavedMode(pub String);

/// How a mode is written.
pub(crate) fn name(mode: Mode) -> &'static str {
    match mode {
        Mode::Guide => "guide",
        Mode::Background => "background",
        Mode::Drive => "drive",
    }
}

/// The mode of that name.
pub(crate) fn named(name: &str) -> Option<Mode> {
    [Mode::Guide, Mode::Background, Mode::Drive]
        .into_iter()
        .find(|mode| self::name(*mode) == name)
}

/// On the timer that ends an idle Drive.
#[derive(Component)]
pub(crate) struct DriveIdle;

impl Companion {
    /// The mode.
    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// The agent that drives.
    pub fn driver(&self) -> Option<Entity> {
        self.driver
    }

    /// Why the companion does not run here, if it does not.
    pub fn disabled(&self) -> Option<&str> {
        self.disabled.as_deref()
    }

    /// What it takes to change the mode to `to` for `agent`. Lowering takes nothing.
    pub(crate) fn vet(&self, to: Mode, agent: Entity, settings: &CompanionSettings) -> Vet {
        if let Some(why) = &self.disabled {
            return Vet::Refuse(format!("the companion is off: {why}"));
        }
        if to == Mode::Drive {
            if !settings.allow_drive {
                return Vet::Refuse(
                    "drive is off; the user turns it on with `allow_drive = true` under [companion] in settings.toml"
                        .to_owned(),
                );
            }
            if self.driver.is_some_and(|driver| driver != agent) {
                return Vet::Refuse("another agent is driving".to_owned());
            }
            if self.takeover == Takeover::None {
                return Vet::Refuse(
                    "drive needs a way for the user to take over: a seat that can read input devices, or Escape bound to the global shortcut `rig-companion:stop`"
                        .to_owned(),
                );
            }
            if !self.overlay {
                return Vet::Refuse("drive needs the overlay on screen, for its Stop, and it is not running".to_owned());
            }
        }
        if to <= self.mode {
            return Vet::Go;
        }
        Vet::Ask(match to {
            Mode::Drive => "It lets the agent move the pointer, click and type on your desktop until you stop it.",
            _ => "It lets the agent press and type into interface elements in your applications.",
        }
        .to_owned())
    }

    /// Changes the mode. Every change spends what was armed before it.
    pub(crate) fn set(&mut self, to: Mode, agent: Option<Entity>, why: DisarmReason, host: Option<&Host>, saved: &mut SavedMode) {
        if let Some(host) = host {
            host.seat().disarm(why);
        }
        self.mode = to;
        self.driver = agent.filter(|_| to == Mode::Drive);
        let kept = name(to.min(Mode::Background));
        if saved.0 != kept {
            saved.0 = kept.to_owned();
        }
    }

    /// The person stopped it or took over: nothing acts, on elements either, until a higher mode
    /// is approved again. Whether there was anything to take away.
    pub(crate) fn stop(&mut self, why: DisarmReason, host: Option<&Host>, saved: &mut SavedMode) -> bool {
        let acting = self.mode > Mode::Guide;
        self.set(Mode::Guide, None, why, host, saved);
        acting
    }

    /// Ends Drive, if it is on; whether it was. What Drive was granted from is not remembered,
    /// so it ends in `guide`.
    pub(crate) fn end_drive(&mut self, why: DisarmReason, host: Option<&Host>, saved: &mut SavedMode) -> bool {
        self.mode == Mode::Drive && self.stop(why, host, saved)
    }

    /// One line for `/companion` and the tool.
    pub(crate) fn describe(&self) -> String {
        if let Some(why) = &self.disabled {
            return format!("The companion is off: {why}.");
        }
        let takeover = match self.takeover {
            Takeover::Evdev => "touching the mouse or keyboard takes over",
            Takeover::ShortcutOnly => "pressing Escape twice takes over, and every drive action asks",
            Takeover::None => "drive is unavailable: nothing can hear you take over",
        };
        let paused = if self.paused { ", paused" } else { "" };
        format!("Companion mode: {}{paused} ({takeover}).", name(self.mode))
    }
}
