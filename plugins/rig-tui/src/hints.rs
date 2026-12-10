//! The keys an empty input lists over its text: Enter sends, `/` for
//! commands and the rest, or while a turn runs, Enter steers and Esc
//! stops. A plugin appends its own keys after them, with
//! [`AppKeyHintsExt::add_key_hint`] in its `build`. Without
//! [`KeyHintsPlugin`] that row lists only what plugins appended, and the
//! input still says how to get out of where the keys are: a panel that
//! has them, a question answered in it, an earlier prompt shown.
//!
//! ```no_run
//! use rig_harness::prelude::*;
//! use rig_tui::hints::{AppKeyHintsExt, HintWhen, KeyHint};
//!
//! App::new()
//!     .add_plugins((rig_tui::TuiPlugin, rig_tui::hints::KeyHintsPlugin))
//!     .add_key_hint(KeyHint::new("Ctrl+G desktop", 5).when(HintWhen::Idle));
//! ```

use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use unicode_width::UnicodeWidthStr;

/// Lists over an empty input the keys it takes. The terminal view works
/// without it; [`TuiPlugins`](crate::TuiPlugins) adds it with the view.
/// Without the [`TuiViewPlugin`](crate::TuiViewPlugin), added before it
/// or after, it adds nothing.
#[derive(Default)]
pub struct KeyHintsPlugin;

impl Plugin for KeyHintsPlugin {
    fn build(&self, _app: &mut App) {}

    // In `finish`, after every plugin's `build`, so the order they were
    // added in does not matter.
    fn finish(&self, app: &mut App) {
        if app.is_plugin_added::<crate::TuiViewPlugin>() {
            app.init_resource::<KeyHints>();
        }
    }
}

/// Says the [`KeyHintsPlugin`] is on.
#[derive(Resource, Default)]
pub(crate) struct KeyHints;

/// A key hint, with how much it matters: a row too narrow for every hint
/// drops those that matter least first.
pub(crate) type Key = (&'static str, u8);

/// When a [`KeyHint`] shows over an empty input.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HintWhen {
    /// Idle and while a turn runs.
    #[default]
    Always,
    /// Only while no turn runs.
    Idle,
    /// Only while a turn runs.
    Running,
}

impl HintWhen {
    /// Whether a hint with this rule shows while a turn is `busy` (or idle).
    const fn shows(self, busy: bool) -> bool {
        match self {
            Self::Always => true,
            Self::Idle => !busy,
            Self::Running => busy,
        }
    }
}

/// Monotonic sequence for [`HintOrder`], assigned by
/// [`AppKeyHintsExt::add_key_hint`] so hints sort by insertion order.
#[derive(Resource, Default)]
struct NextHintOrder(u64);

/// Insertion order attached to a [`KeyHint`] by [`AppKeyHintsExt::add_key_hint`].
/// Kept outside [`KeyHint`] so `KeyHint` stays pure data with exact equality.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct HintOrder(u64);

/// A plugin's hint in the row over an empty input, after the default keys
/// and the hints added before it. Spawn it with
/// [`AppKeyHintsExt::add_key_hint`], which names the entity `hint:<text>`;
/// `Disabled` on it, or despawning it, takes it out of the row.
#[derive(Component, Clone, Debug, PartialEq, Eq)]
pub struct KeyHint {
    /// What it says, such as `Ctrl+G desktop`. Blank text is omitted.
    pub text: &'static str,
    /// How much it matters, on the same scale as the default keys (1 to 10;
    /// values outside that range are allowed): a row too narrow for every
    /// hint drops the lowest first, default or added alike.
    pub keep: u8,
    /// When it shows.
    pub when: HintWhen,
}

impl KeyHint {
    /// A hint saying `text` that stays by `keep`, idle and while a turn
    /// runs.
    pub const fn new(text: &'static str, keep: u8) -> Self {
        Self {
            text,
            keep,
            when: HintWhen::Always,
        }
    }

    /// This hint, shown only `when`.
    pub const fn when(mut self, when: HintWhen) -> Self {
        self.when = when;
        self
    }
}

/// Appends key hints on an [`App`].
pub trait AppKeyHintsExt {
    /// Spawns `hint` after every hint added before it, named `hint:<text>`,
    /// and returns its entity. Call it in the plugin's `build`.
    fn add_key_hint(&mut self, hint: KeyHint) -> Entity;
}

impl AppKeyHintsExt for App {
    fn add_key_hint(&mut self, hint: KeyHint) -> Entity {
        let world = self.world_mut();
        let mut next = world.get_resource_or_init::<NextHintOrder>();
        let order = HintOrder(next.0);
        next.0 = next.0.saturating_add(1);
        let name = Name::new(format!("hint:{}", hint.text));
        world.spawn((name, hint, order)).id()
    }
}

/// The row over an empty input, idle or `busy`: the default keys when
/// `defaults`, then the `added` hints for it, in the order they were added
/// (with directly-spawned hints sorted deterministically after them).
pub(crate) fn row<'a>(
    defaults: bool,
    busy: bool,
    added: impl IntoIterator<Item = (Entity, &'a KeyHint, Option<&'a HintOrder>)>,
) -> Vec<Key> {
    let mut added: Vec<(Entity, &KeyHint, Option<u64>)> = added
        .into_iter()
        .filter(|(_, hint, _)| !hint.text.trim().is_empty() && hint.when.shows(busy))
        .map(|(entity, hint, order)| (entity, hint, order.map(|order| order.0)))
        .collect();
    added.sort_by_key(|(entity, hint, order)| {
        (
            order.is_none(),
            order.unwrap_or(u64::MAX),
            hint.text,
            hint.keep,
            *entity,
        )
    });
    let defaults = if defaults { keys(busy) } else { &[] };
    let added = added.into_iter().map(|(_, hint, _)| (hint.text, hint.keep));
    defaults.iter().copied().chain(added).collect()
}

/// The keys of an empty input that has them, for a message: with Enter
/// steering and Tab and Esc for the turn while one runs.
pub(crate) fn keys(turn_running: bool) -> &'static [Key] {
    match turn_running {
        true => &[
            ("Enter steers", 9),
            ("Tab sends after the turn", 7),
            ("Esc stops", 10),
            ("Shift+Enter or Ctrl+J new line", 5),
            ("Ctrl+V image", 1),
            ("/ commands", 4),
            ("@ files", 2),
            ("Ctrl+D quits", 3),
        ],
        false => &[
            ("Enter sends", 9),
            ("Shift+Enter or Ctrl+J new line", 7),
            ("Ctrl+V image", 4),
            ("/ commands", 8),
            ("@ files", 5),
            ("Ctrl+D quits", 6),
        ],
    }
}

/// `keys` in `width` columns, joined by ` · `: all of them, or else the
/// most that fit after dropping the least important, in their order and
/// ending in `…`.
pub(crate) fn fit_keys(keys: &[Key], width: usize) -> String {
    let mut kept = keys.to_vec();
    loop {
        let mut items: Vec<&str> = kept.iter().map(|(item, _)| *item).collect();
        if kept.len() < keys.len() {
            items.push("…");
        }
        if items.is_empty() {
            return String::new();
        }
        let row = format!(" {} ", items.join(" · "));
        if row.width() <= width {
            return row;
        }
        // The least important; of equals, the last.
        let least = kept
            .iter()
            .enumerate()
            .min_by_key(|(at, (_, keep))| (*keep, std::cmp::Reverse(*at)))
            .map(|(at, _)| at);
        match least {
            Some(at) => {
                kept.remove(at);
            }
            None => return String::new(),
        }
    }
}

#[cfg(test)]
mod tests;
