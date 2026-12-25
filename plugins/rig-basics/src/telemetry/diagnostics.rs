//! Warnings and errors the process logs, Bevy's own included, as data (the
//! [`Diagnostics`] resource, which the optional `rig-inspect` plugin's
//! `inspect` tool reads), not as notes in turns. Each names the
//! plugin whose module logged it when exactly one plugin's module holds
//! that module, so Bevy's own name none.

use std::collections::VecDeque;

use rig_harness::harness_protocol::config::BUILT_IN;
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

/// Match log targets in the same namespace as the running plugins. In
/// particular, an ACP log must not be attributed to the MCP plugin.
fn owner_target(module: &str) -> String {
    let target = format!("{module}::");
    for plugin in BUILT_IN.iter().filter(|it| it.rust_path != it.plugin) {
        if let Some((path, _)) = plugin.rust_path.rsplit_once("::")
            && let Some(rest) = target
                .strip_prefix(path)
                .filter(|rest| rest.starts_with("::"))
            && let Some((name, _)) = plugin.plugin.rsplit_once("::")
        {
            return format!("{name}{rest}");
        }
    }
    target
}

fn collect(
    events: Res<LoggedQueue>,
    plugins: Query<&Name, With<PluginSource>>,
    mut diagnostics: ResMut<Diagnostics>,
) {
    for mut logged in events.0.try_iter() {
        let target = owner_target(&logged.target);
        let mut owners = plugins.iter().filter(|name| {
            let module = name.rsplit_once("::").map_or("", |(module, _)| module);
            target.starts_with(&format!("{module}::"))
        });
        logged.plugin = owners
            .next()
            .filter(|_| owners.next().is_none())
            .map(Name::to_string);
        if diagnostics.0.len() == MAX_DIAGNOSTICS {
            diagnostics.0.pop_front();
        }
        diagnostics.0.push_back(logged);
    }
}

#[cfg(test)]
mod tests;
