//! The workspace the agent works in: [`ProjectWorkspace`].

use std::sync::Arc;

use bevy_ecs::prelude::*;
use rig_tools::workspace::{Local, Workspace};

/// The workspace the tools act on: this machine's ([`Local`]) unless a
/// plugin puts another in, such as one reached over SSH. A plugin may swap
/// it while the app runs, so read it on each use rather than keeping a
/// copy. Paths in [`ProjectRoot`](crate::services::ProjectRoot),
/// [`WorkDir`](crate::services::WorkDir) and tools' facts
/// ([`FilesRead`](rig_core::tool::FilesRead),
/// [`FilesChanged`](rig_core::tool::FilesChanged)) are in it. Run project
/// commands, such as `git`, with its [`spawn`](Workspace::spawn), so they
/// follow it; other plugins learn it is not this machine from its
/// [`host`](Workspace::host).
///
/// **The main-thread rule.** Tools call it inside
/// [`blocking`](rig_tools::blocking). A system calls it inline on a path
/// only when [`host_for`](Workspace::host_for) that path is `None` (a
/// workspace such as [`Hosts`](rig_tools::remote::Hosts) is this machine
/// but routes `HOST:` paths to another); otherwise it reads as
/// [`Running::spawn`](rig_ecs::tasks::Running::spawn) work, under a hold
/// ([`HoldOf`](rig_ecs::stage::HoldOf)) on what waits for it, so a remote
/// path never blocks a frame and a local one keeps its timing.
///
/// ```
/// use std::sync::Arc;
/// use rig_harness::prelude::*;
/// use rig_harness::rig_tools::workspace::Local;
///
/// let mut app = App::new();
/// // A plugin of another workspace inserts its own in `build`, with the
/// // project's path there.
/// app.insert_resource(ProjectWorkspace(Arc::new(Local)))
///     .insert_resource(ProjectRoot("/srv/app".into()));
/// assert!(app.world().resource::<ProjectWorkspace>().0.host().is_none());
/// ```
#[derive(Resource, Clone, Debug)]
pub struct ProjectWorkspace(pub Arc<dyn Workspace>);

/// This machine.
impl Default for ProjectWorkspace {
    fn default() -> Self {
        Self(Arc::new(Local))
    }
}

/// Access to the active held terminal, installed only by the workspace viewer.
#[derive(Resource)]
pub struct HeldTerminal {
    /// Returns the current view or `None` when detached.
    pub view: fn(&World) -> Option<TerminalView>,
    /// Applies input to the matching attachment only. False means it was not accepted.
    pub input: fn(&mut World, &str, TerminalInput) -> bool,
}

/// Visible text and connection identity, never the terminal's control sequences.
pub struct TerminalView {
    pub id: String,
    pub name: String,
    pub text: String,
}

/// Input from a frontend that is showing a held terminal.
pub enum TerminalInput {
    Key(String),
    Paste(String),
    Resize { cols: u16, rows: u16 },
}
