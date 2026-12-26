//! Warnings and errors the process logs, Bevy's own included, as data (the
//! [`Diagnostics`] resource, which the optional `rig-inspect` plugin's
//! `inspect` tool reads), not as notes in turns. Each names the
//! plugin whose module logged it: the one with the innermost module around
//! it, when that is one plugin's, so Bevy's own name none.

use std::collections::VecDeque;

use rig_harness::harness_protocol::config;
use rig_harness::prelude::*;

/// How many warnings and errors [`Diagnostics`] keeps.
pub const MAX_DIAGNOSTICS: usize = 100;

/// Keeps the warnings and errors the log passes on in [`Diagnostics`].
#[derive(Default)]
pub struct DiagnosticsPlugin;

impl Plugin for DiagnosticsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Diagnostics>()
            .add_systems(Last, collect.run_if(resource_exists::<LoggedQueue>));
    }
}

/// The newest warnings and errors this process logged, oldest first.
#[derive(Resource, Reflect, Default, Debug)]
#[reflect(Resource, Debug)]
pub struct Diagnostics(pub VecDeque<Logged>);

fn collect(
    events: Res<LoggedQueue>,
    plugins: Query<&Name, With<PluginSource>>,
    mut diagnostics: ResMut<Diagnostics>,
) {
    for mut logged in events.0.try_iter() {
        logged.plugin = owner(&logged.target, plugins.iter().map(Name::as_str));
        if diagnostics.0.len() == MAX_DIAGNOSTICS {
            diagnostics.0.pop_front();
        }
        diagnostics.0.push_back(logged);
    }
}

/// The one of `plugins`, by name, whose module is the innermost around the
/// module `target`; none when no plugin's is, or several share it.
fn owner<'a>(target: &str, plugins: impl Iterator<Item = &'a str>) -> Option<String> {
    let target = format!("{target}::");
    let mut innermost = 0;
    let mut owner = None;
    for name in plugins {
        // One of rig's own is named as settings.toml names it, wherever its
        // module now is.
        let path = config::built_in(name).map_or(name, |it| it.path);
        let module = path.rsplit_once("::").map_or("", |(module, _)| module);
        if module.len() < innermost || !target.starts_with(&format!("{module}::")) {
            continue;
        }
        owner = (module.len() > innermost).then_some(name);
        innermost = module.len();
    }
    owner.map(str::to_owned)
}

#[cfg(test)]
mod tests;
