//! `/reload`: rebuild the agent through the `rig` launcher and restart on
//! the new build, in the same session, with the plugins `settings.toml`
//! turns on then. The build runs as a child process whose latest line of
//! output is the progress; quitting during the build kills it.
//!
//! `/reload` waits for running turns and detached calls before the build
//! and again before restarting, and `/reload cancel` drops it. A plugin
//! queues one with [`ReloadStatus::ask`], and views read progress from that
//! resource. A turn started while the build runs delays the restart until it
//! ends. A stop that reaches an idle agent no agent spawned (Esc in the
//! terminal view) cancels a running build. A build that fails leaves this
//! build running, and its first errors go to the agent that asked as a note
//! for its model ([`launcher::build_failure_message`]); `rig build` keeps the
//! whole output in `RIG_HOME/build.log`. The launcher rolls back a new build
//! that fails to start. A run nobody sits at (`--print`) waits for a reload
//! too.
//!
//! `/reload now` and `/update now` wait for nothing: see the `now` module.
//!
//! [`UpdatePlugin`](update::UpdatePlugin) adds `/update`, which reinstalls
//! rig and restarts the same way. [`PluginsPlugin`](plugins::PluginsPlugin)
//! adds `/plugins`, which turns plugins on and off in `settings.toml` and
//! reloads.

use rig_harness::harness_protocol;
use rig_harness::prelude::*;

mod hold;
pub(crate) mod now;
pub mod plugins;
mod rebuild;
#[cfg(feature = "tui")]
mod status;
pub mod update;

/// `/reload`, with the rebuild in flight and the restart.
#[derive(Default)]
pub struct ReloadPlugin;

impl Plugin for ReloadPlugin {
    fn build(&self, app: &mut App) {
        app.add_command(
            "reload",
            "Rebuild what changed and restart with the plugins settings.toml turns on once no \
             turn or background call runs; `/reload now` waits for none, `/reload cancel` cancels",
            (|In(args): In<CommandArgs>| (args, Rebuild::Build)).pipe(queue),
        );
        app.ensure_plugin(RebuildPlugin);
    }
}

/// [`ReloadStatus`], the rebuild's process and the restart.
struct RebuildPlugin;

impl Plugin for RebuildPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<ReloadStatus>()
            .add_observer(on_cancel_reload)
            .add_observer(cancel_on_interrupt);
        if let Some(launcher) = harness_protocol::launcher()
            && !app.world().contains_resource::<LauncherFile>()
        {
            let started = std::env::var(harness_protocol::env::LAUNCHER_STAMP).unwrap_or_default();
            let started = harness_protocol::Stamp::parse(&started);
            app.insert_resource(LauncherFile::new(launcher.into(), started));
        }
        hold::add(app);
        now::add(app);
        rebuild::add(app);
        #[cfg(feature = "tui")]
        status::add(app);
    }
}

/// A diagnosis safe to show on other machines, without paths or compiler output.
#[derive(Resource)]
pub struct ReloadFailure(pub &'static str);

/// Where `/reload` is, for views.
#[derive(Resource, Reflect, Clone, Debug, Default, PartialEq, Eq)]
#[reflect(Resource, Clone, Debug, Default, PartialEq)]
pub enum ReloadStatus {
    /// No reload was asked for.
    #[default]
    Idle,
    /// Asked for by `/reload`, `/update` or a plugin, for `agent`, whose
    /// model is told when the build fails: the build waits for turns
    /// and detached calls. `/reload cancel`, `/update cancel` or [`CancelReload`] drops
    /// it.
    Queued {
        /// The agent that asked.
        agent: Entity,
        /// What runs before the restart.
        rebuild: Rebuild,
    },
    /// The build runs.
    Building {
        /// The build's latest line: the launcher's `Compiling the
        /// agent…`, or cargo's own, such as `Compiling serde v1.0.228`.
        latest: Option<String>,
    },
    /// The build succeeded; the restart waits for every agent to be idle.
    Ready,
    /// The last build failed; this build keeps running.
    Failed,
}

/// What a reload runs through the launcher before it restarts.
#[derive(Reflect, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[reflect(Clone, Debug, Default, PartialEq)]
pub enum Rebuild {
    /// `rig build`: the agent with the plugins `settings.toml` turns on.
    #[default]
    Build,
    /// `rig update`: rig reinstalled, then the agent built with it.
    Update(Channel),
}

/// Which rig an update installs.
#[derive(Reflect, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[reflect(Clone, Debug, Default, PartialEq)]
pub enum Channel {
    /// Where rig came from: crates.io's latest release, or the checkout as
    /// it is.
    #[default]
    Installed,
    /// The repository's `main`.
    Main,
    /// The newest release, candidates among them.
    Rc,
}

impl Rebuild {
    /// The launcher's command for it, in words.
    fn command(self) -> &'static str {
        match self {
            Rebuild::Build => "build",
            Rebuild::Update(Channel::Installed) => "update",
            Rebuild::Update(Channel::Main) => "update main",
            Rebuild::Update(Channel::Rc) => "update rc",
        }
    }
}

impl ReloadStatus {
    /// Queues a reload for `agent` that runs `rebuild` when work finishes.
    /// Refused without the launcher, or with a reload queued or running.
    pub fn ask(&mut self, agent: Entity, rebuild: Rebuild) -> Result<(), &'static str> {
        match self {
            ReloadStatus::Idle | ReloadStatus::Failed if harness_protocol::launcher().is_some() => {
                *self = ReloadStatus::Queued { agent, rebuild };
                Ok(())
            }
            ReloadStatus::Idle | ReloadStatus::Failed => Err(match rebuild {
                Rebuild::Build => "/reload needs the rig launcher: start the agent with `rig`.",
                Rebuild::Update(_) => "/update needs the rig launcher: start the agent with `rig`.",
            }),
            ReloadStatus::Queued { rebuild, .. } => Err(match rebuild {
                Rebuild::Build => "A reload is already queued; /reload cancel cancels it.",
                Rebuild::Update(_) => "An update is already queued; /update cancel cancels it.",
            }),
            ReloadStatus::Building { .. } => Err("A rebuild is already running; Esc cancels it."),
            ReloadStatus::Ready => {
                Err("The rebuild already succeeded; restarting when work finishes.")
            }
        }
    }
}

/// The launcher file as its launcher started, to tell when it was
/// replaced, as `rig update` does. Inserted from the launcher's path and
/// the stamp it passes on unless the app inserted one before.
#[derive(Resource, Debug)]
pub(crate) struct LauncherFile {
    path: std::path::PathBuf,
    started: harness_protocol::Stamp,
}

impl LauncherFile {
    /// The file at `path`, which was `started` as the launcher started.
    pub(crate) fn new(path: std::path::PathBuf, started: harness_protocol::Stamp) -> Self {
        Self { path, started }
    }

    /// Whether another file is at its path now.
    pub(crate) fn replaced(&self) -> bool {
        harness_protocol::Stamp::of(&self.path).is_ok_and(|now| self.started.replaced(&now))
    }
}

/// Stops the running rebuild, or drops the queued one, if any.
#[derive(Event, Reflect, Clone, Copy, Debug, Default)]
#[reflect(Event, Clone, Debug, Default)]
pub struct CancelReload;

// A detached call outlives its turn, but exit still cancels it. Use the
// same boundary when queuing, starting the build and committing the restart.
#[derive(bevy_ecs::system::SystemParam)]
struct LiveWork<'w, 's> {
    turns: Query<'w, 's, (), With<TurnOf>>,
    background: rig_ecs::turn::BackgroundWork<'w, 's>,
}

impl LiveWork<'_, '_> {
    fn is_empty(&self) -> bool {
        self.turns.is_empty() && self.background.is_empty()
    }
}

/// Queues `rebuild` for `/reload` or `/update`, or cancels on `cancel`. On
/// `now` it waits for no work, and neither does one asked for before.
fn queue(
    In((args, rebuild)): In<(CommandArgs, Rebuild)>,
    work: LiveWork,
    (mut status, mut now): (ResMut<ReloadStatus>, ResMut<now::Now>),
    wake: Res<Wake>,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    if args.args == "cancel" {
        commands.trigger(CancelReload);
        return;
    }
    let at_once = args.args == "now";
    if !at_once && !args.args.is_empty() {
        let why = format!(
            "There is no `{}` here: say `now`, `cancel` or nothing.",
            args.args
        );
        notices.write(Notice::error(args.agent, why));
        return;
    }
    if at_once && !matches!(*status, ReloadStatus::Idle | ReloadStatus::Failed) {
        now.0 = true;
        wake.wake();
        let notice = "Restarting once the build is ready, whatever still runs.";
        notices.write(Notice::info(None, notice));
        return;
    }
    let asked = status.ask(args.agent, rebuild);
    now.0 = at_once && asked.is_ok();
    if asked.is_ok() {
        hold::keep_run(&mut commands);
    }
    let notice = match (asked, rebuild) {
        // The build starts this frame, with its own notice.
        (Ok(()), _) if work.is_empty() => return,
        (Ok(()), _) if at_once => {
            "Building beside the running work, then restarting at once: every agent carries on after \
             it, and a tool that still runs then is cut off. /reload cancel cancels it."
        }
        (Ok(()), Rebuild::Build) => {
            "Work is running: the agent rebuilds and restarts once turns and background calls finish. \
             /reload cancel cancels it."
        }
        (Ok(()), Rebuild::Update(_)) => {
            "Work is running: rig updates and restarts once turns and background calls finish. \
             /update cancel cancels it."
        }
        (Err(why), _) => why,
    };
    notices.write(Notice::info(None, notice));
}

/// Cancels a running build when a stop reaches an idle agent that no agent
/// spawned, as Esc does in the terminal view; Esc on a running turn stops
/// the turn only. The agents below, which the stop reaches too, are not
/// the one it was for.
fn cancel_on_interrupt(
    interrupt: On<StopReached>,
    spawned: Query<Has<SpawnedBy>>,
    status: Res<ReloadStatus>,
    mut commands: Commands,
) {
    let root = spawned
        .get(interrupt.event_target())
        .is_ok_and(|spawned| !spawned);
    if interrupt.idle() && root && matches!(*status, ReloadStatus::Building { .. }) {
        commands.trigger(CancelReload);
    }
}

fn on_cancel_reload(
    _: On<CancelReload>,
    mut status: ResMut<ReloadStatus>,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    let notice = match *status {
        ReloadStatus::Queued { rebuild, .. } => match rebuild {
            Rebuild::Build => "Queued reload cancelled.",
            Rebuild::Update(_) => "Queued update cancelled.",
        },
        ReloadStatus::Building { .. } => {
            *status = ReloadStatus::Idle;
            rebuild::cancel(&mut commands);
            return;
        }
        ReloadStatus::Idle | ReloadStatus::Ready | ReloadStatus::Failed => {
            notices.write(Notice::info(None, "No reload or update to cancel."));
            return;
        }
    };
    *status = ReloadStatus::Idle;
    notices.write(Notice::info(None, notice));
}

#[cfg(test)]
mod tests;
