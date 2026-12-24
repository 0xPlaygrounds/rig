//! Differences between a fake and its provider that are left as they are.

use rig_live_fakes::calls::Scene;

use crate::compare::Drift;
use crate::providers::Model;

/// One difference, and why the fake keeps it.
pub struct Known {
    /// The start of the names of the models that show it.
    pub model: &'static str,
    /// The scenes it shows in, or none for all.
    pub scenes: &'static [Scene],
    /// A part of the line that tells it.
    pub says: &'static str,
    /// Why it stays.
    pub reason: &'static str,
}

/// The differences that stay.
pub const KNOWN: &[Known] = &[
    Known {
        model: "gpt-realtime",
        scenes: &[],
        says: "only the fake: rate_limits.updated",
        reason: "how often an account is told its limits is its own: always on one, rarely on another",
    },
    Known {
        model: "gemini-4-live",
        scenes: &[Scene::Refusals],
        says: "after \"answers no call\"",
        reason: "it speaks of a result nobody asked for, calls a tool, or does nothing",
    },
];

/// The entry that explains `drift` of the fake of `model` in `scene`.
#[must_use]
pub fn known(model: &Model, scene: Scene, drift: &Drift) -> Option<&'static Known> {
    let says = drift.to_string();
    KNOWN.iter().find(|known| {
        model.name.starts_with(known.model)
            && (known.scenes.is_empty() || known.scenes.contains(&scene))
            && says.contains(known.says)
    })
}
