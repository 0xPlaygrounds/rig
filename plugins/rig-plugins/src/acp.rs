//! An ACP (Agent Client Protocol) front for the rig agent: `rig acp` serves
//! ACP v1 on stdin and stdout, so an editor such as Zed uses rig's models
//! and sign-in, tools, sessions and slash commands. Each session runs in a
//! rig process of its own, in its directory; the MCP servers the editor
//! names go through [`mcp_client`](crate::mcp_client) for that session only.
//!
//! ```no_run
//! use rig_harness::prelude::*;
//!
//! App::new().add_plugins(rig_plugins::acp::AcpPlugin);
//! ```

mod reply;
mod router;
mod session;
mod stdio;
mod translate;

#[cfg(test)]
mod tests;

use crate::mcp_client::McpCorePlugin;
use reply::{Reply, error, initialized};
use rig_basics::models::FirstPickPlugin;
use rig_harness::prelude::*;
use rig_harness::run::RunPlugin;

/// The most bytes of one ACP line, read by the router from the client and
/// from each session's process, and by a session's process from the
/// router: far above an image a prompt carries, below what would exhaust
/// memory.
pub const LINE_LIMIT: usize = 64 * 1024 * 1024;

/// The line limit the router and a session read with, [`LINE_LIMIT`]
/// unless the app inserted another, as the tests do.
#[derive(Resource, Clone, Copy, Debug)]
pub(crate) struct LineLimit(pub(crate) usize);

impl LineLimit {
    /// The app's line limit.
    fn of(world: &World) -> usize {
        world
            .get_resource::<Self>()
            .map_or(LINE_LIMIT, |limit| limit.0)
    }
}

/// `rig acp`: ACP v1 on stdin and stdout, each session in a process of
/// its own (`rig acp-session`).
#[derive(Default)]
pub struct AcpPlugin;

impl Plugin for AcpPlugin {
    /// Its name in `settings.toml`.
    fn name(&self) -> &str {
        "rig_acp::AcpPlugin"
    }

    fn build(&self, app: &mut App) {
        app.ensure_plugin(McpCorePlugin);
        app.ensure_plugin(RunPlugin);
        app.ensure_plugin(FirstPickPlugin);
        app.add_front(Front::new("acp").sessionless().on_command(
            "acp",
            "",
            "Serve the Agent Client Protocol (ACP) on stdin and stdout, for an editor",
        ))
        .add_front(Front::new(crate::acp::session::FRONT).on_command(
            crate::acp::session::FRONT,
            "",
            "Run one ACP session; rig acp starts it",
        ));
    }

    fn finish(&self, app: &mut App) {
        if app.runs_front("acp") {
            crate::acp::router::install(app);
        } else if app.runs_front(crate::acp::session::FRONT) {
            crate::acp::session::install(app);
        }
    }
}
