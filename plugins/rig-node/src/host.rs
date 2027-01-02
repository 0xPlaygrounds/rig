//! Registers each interactive session or detached owner with the local node.
use rig_harness::harness_protocol::env;
use rig_harness::prelude::*;

/// Shares this session with the machines paired by the launcher daemon.
#[derive(Default)]
pub struct RigNodePlugin;

impl Plugin for RigNodePlugin {
    fn build(&self, app: &mut App) {
        crate::systems(app);
        app.add_front(
            Front::new("node-owner").on_flag("node-owner", "Serve this session to the local node"),
        );
    }

    fn finish(&self, app: &mut App) {
        if std::env::var_os(env::DESCRIBE).is_some() {
            return;
        }
        if app.runs_front("node-owner")
            || app.world().get_resource::<Invoked>().is_some_and(|run| {
                run.interactive() && run.args.command.is_none() && !run.args.has_flag("json")
            })
        {
            crate::owner::install(app);
        } else {
            let dir = RigHome::of(app.world()).node();
            crate::go_on_apart(app, dir);
        }
    }
}
