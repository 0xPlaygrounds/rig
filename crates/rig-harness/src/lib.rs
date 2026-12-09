//! rig-harness: the harness of the rig coding agent, a Bevy app on the
//! [`rig_ecs`] kernel. It holds what the binary needs to run and be
//! relaunched (the session, the `rig` launcher protocol, how the agent was
//! started: [`Invoked`](host::launcher::Invoked)) and the services every
//! plugin shares. Everything else, the terminal view, `--print`, `/reload`
//! and the built-in tools included, is a plugin crate in the repository's
//! `plugins/` folder, built only on this crate's public API.
//!
//! [`HeadlessPlugins`] is what a terminal app takes from Bevy, and
//! [`RigHarnessPlugins`] is the harness. The launcher's generated `main.rs`
//! adds the plugins the settings turn on as a [`PluginGroup`] of [`Loaded`]
//! plugins. The error handler is
//! the application's to set:
//!
//! ```no_run
//! use rig_harness::load;
//! use rig_harness::prelude::*;
//!
//! #[derive(Default)]
//! struct HelloPlugin;
//!
//! impl Plugin for HelloPlugin {
//!     fn build(&self, _app: &mut App) {}
//! }
//!
//! fn main() -> AppExit {
//!     let mut app = App::new();
//!     app.set_error_handler(rig_harness::error::warn)
//!         .add_plugins((HeadlessPlugins, RigHarnessPlugins));
//!     load::<HelloPlugin>(&mut app, "rig-hello", "path plugins/hello");
//!     app.run()
//! }
//! ```
//!
//! [`plugin_guide`] is the guide to writing a plugin; `rig plugin new <name>`
//! makes one.

#[doc = include_str!("../PLUGINS.md")]
pub mod plugin_guide {}

pub mod agent_title;
pub mod ask;
pub mod clock;
pub mod commands;
#[cfg(feature = "native")]
pub mod describe;
#[cfg(feature = "native")]
pub mod host;
mod load;
pub mod main_agent;
#[cfg(feature = "native")]
pub mod per_call;
#[cfg(feature = "native")]
pub mod pick;
#[cfg(feature = "native")]
pub mod plugin_data;
#[cfg(feature = "native")]
pub mod progress;
#[cfg(feature = "native")]
pub mod run;
#[cfg(feature = "native")]
pub mod secrets;
#[cfg(feature = "native")]
pub mod services;
#[cfg(feature = "native")]
pub mod settings;
pub mod successor;
pub mod timings;
#[cfg(feature = "native")]
pub mod watch;
#[cfg(feature = "native")]
pub mod workspace;

#[cfg(feature = "native")]
pub use describe::run;
pub use load::{
    AppKeepsExt, Keeps, Loaded, PluginEntity, PluginSource, PluginSystems, ProvidedBy, Provides,
    SavedAs, check_stages_at_start, load, stage_conflicts,
};

#[cfg(feature = "native")]
use bevy::MinimalPlugins;
#[cfg(feature = "native")]
use bevy::diagnostic::FrameCountPlugin;
#[cfg(feature = "native")]
use bevy::time::TimePlugin;
#[cfg(feature = "native")]
use bevy_app::{
    Plugin, ScheduleRunnerPlugin, TaskPoolOptions, TaskPoolPlugin, TaskPoolThreadAssignmentPolicy,
};
#[cfg(feature = "native")]
use bevy_log::LogPlugin;

pub use bevy_app::{App, AppExit, PluginGroup, PluginGroupBuilder};
/// Bevy's error handlers, for [`App::set_error_handler`]: `warn` logs a
/// failing system, observer or command instead of stopping the app.
pub use bevy_ecs::error;
/// The rig-core this app is built on, for the conversation's messages
/// (`rig_harness::rig_core::message::Message`) and rig-core's tools.
pub use rig_core;
/// The kernel this app is built on.
pub use rig_ecs;
/// The `rig` launcher protocol: the `RIG_HOME` layout, sessions, and the
/// environment and exit codes the launcher and the agent share.
#[cfg(feature = "native")]
pub use rig_harness_protocol as harness_protocol;
/// Session storage and compaction. Use [`rig_memory::Session::read`] and
/// [`rig_memory::Session::save`] with a store such as `DirStore` to work with
/// a whole session outside ECS. `rig_memory::load` and `rig_memory::save`
/// handle one conversation log.
pub use rig_memory;
/// The tool library this app is built on, for the process runner
/// [`Processes`](services::Processes) hands out
/// (`rig_harness::rig_tools::process::Spawn`) and the file tools' rules
/// (`<dyn rig_harness::rig_tools::workspace::Workspace>::place`).
#[cfg(feature = "native")]
pub use rig_tools;

/// What a plugin needs, so a typical one imports only this: the kernel's
/// prelude (with Bevy's) and the harness's services. A plugin crate's own
/// types come from that crate, such as the terminal view's panels from
/// `rig-tui`.
///
/// It holds common names such as [`Project`](crate::services::Project) and
/// [`Settings`](crate::settings::Settings). A file that also glob-imports a
/// module with a `Project` of its own gets an ambiguity error (E0659) where
/// it uses the name, so it imports that one by name: `use domain::{Project, *};`.
pub mod prelude {
    pub use rig_ecs::prelude::*;

    pub use std::time::Duration;

    pub use bevy_app::OnAppExitSystems;

    pub use crate::agent_title::AgentTitle;
    pub use crate::ask::{Answer, AnswerRefused, Answerer, Answerers, Ask, AskSystems, Choice};
    pub use crate::clock::{Due, KeepAwake, WakeAt};
    pub use crate::commands::{
        AppCommandsExt, Args, CommandArgs, CommandSystems, NoArgs, RunCommand, SlashCommand,
    };
    pub use crate::main_agent::{
        CurrentAgent, CurrentAgentPlugin, CurrentAgentSystems, MainAgentQuery, ShownAgent,
        main_agent,
    };
    pub use crate::successor::resend;
    pub use crate::timings::{PluginTimings, SystemTimings};
    pub use crate::{
        AppKeepsExt, Keeps, PluginEntity, PluginSource, PluginSystems, ProvidedBy, Provides,
        SavedAs,
    };
    pub use rig_core::conversation::Note;

    #[cfg(feature = "native")]
    pub use crate::harness_protocol::end::FailCode;
    #[cfg(feature = "native")]
    pub use crate::harness_protocol::{Home, StartReason};
    #[cfg(feature = "native")]
    pub use crate::host::cli::{AppCliExt, Declared, Flag, Front};
    #[cfg(feature = "native")]
    pub use crate::host::exit::{Exit, ExitReason, ExitRequest};
    #[cfg(feature = "native")]
    pub use crate::host::launcher::{self, Invoked};
    #[cfg(feature = "native")]
    pub use crate::host::session::{
        AppStart, DeleteSession, Logged, LoggedQueue, Scratch, SessionDeleted, SessionPaths,
        StoreOpener, rewrite_stopped,
    };
    #[cfg(feature = "native")]
    pub use crate::host::signals::{self, ExitWhenUnread};
    #[cfg(feature = "native")]
    pub use crate::per_call::{
        AppPerCallExt, CallPlace, FilesSeen, PerCall, PerCallShell, PerCallSystems, PerCallTool,
        PerCallTools, ShellOutput,
    };
    #[cfg(feature = "native")]
    pub use crate::pick::{
        Chosen, Highlighted, Pick, PickItem, PickPreview, Picked, Picker, ShowsPickers,
    };
    #[cfg(feature = "native")]
    pub use crate::plugin_data::PluginData;
    #[cfg(feature = "native")]
    pub use crate::progress::{CallOutput, ToolProgress};
    #[cfg(feature = "native")]
    pub use crate::run::{AppRunExt, KeepRunning, RunStart, Starting, Work};
    #[cfg(feature = "native")]
    pub use crate::secrets::{Secret, Secrets};
    #[cfg(feature = "native")]
    pub use crate::services::{Processes, Project, ProjectRoot, RigHome, TokioRuntime, WorkDir};
    #[cfg(feature = "native")]
    pub use crate::settings::{AppSettingsExt, Settings};
    #[cfg(feature = "native")]
    pub use crate::watch::{FileChanges, FileWatch, WatchEvent};
    #[cfg(feature = "native")]
    pub use crate::workspace::ProjectWorkspace;
    #[cfg(feature = "native")]
    pub use crate::{HeadlessPlugins, RigHarnessPlugins};
    #[cfg(feature = "native")]
    pub use rig_tools::attach::{first_typed, typed};
    #[cfg(feature = "native")]
    pub use rig_tools::{Spill, blocking};
}

#[cfg(feature = "native")]
/// The harness: the session and its log, the kernel
/// ([`rig_ecs::AgentPlugin`], [`rig_ecs::session_log::SessionLogPlugin`]),
/// the launcher protocol, and the services every agent uses: slash
/// commands, the clock the loop sleeps by, file watches, the questions and
/// pickers every front answers, the run's start and `--tools`
/// ([`run`](mod@run)), and tool progress. Everything else is a
/// plugin the settings turn on, which can leave it out.
pub struct RigHarnessPlugins;

#[cfg(feature = "native")]
impl PluginGroup for RigHarnessPlugins {
    fn build(self) -> PluginGroupBuilder {
        PluginGroupBuilder::start::<Self>()
            .add(services::ServicesPlugin)
            .add(host::session::SessionPlugin)
            .add(rig_ecs::AgentPlugin)
            .add(rig_ecs::session_log::SessionLogPlugin)
            .add(commands::CommandPlugin)
            .add(host::launcher::LauncherPlugin)
            .add(host::exit::ExitPlugin)
            .add(clock::ClockPlugin)
            .add(watch::WatchPlugin)
            .add(ask::AskPlugin)
            .add(pick::PickPlugin)
            .add(run::RunPlugin)
            .add(progress::ProgressPlugin)
    }
}

#[cfg(feature = "native")]
/// What a terminal app takes from Bevy where a windowed one has
/// `DefaultPlugins`: Bevy's `MinimalPlugins` with task pools sized for an
/// agent and the frame count and clock, the log written to the session
/// with its warnings and errors passed on as data, a clean exit on SIGINT,
/// SIGTERM and SIGHUP, and in place of Bevy's `ScheduleRunnerPlugin` a
/// loop that runs the schedules on the main thread and sleeps until
/// [`Wake`](rig_ecs::tasks::Wake)d or until the clock's next deadline.
/// Added before [`RigHarnessPlugins`], so the kernel runs on its clock;
/// a windowing plugin added later through [`windowed`] sets its own runner
/// in place of this loop (see [`plugin_guide`]).
pub struct HeadlessPlugins;

#[cfg(feature = "native")]
impl PluginGroup for HeadlessPlugins {
    fn build(self) -> PluginGroupBuilder {
        MinimalPlugins
            .build()
            .set(TaskPoolPlugin {
                task_pool_options: task_pools(),
            })
            .disable::<ScheduleRunnerPlugin>()
            .add(LogPlugin {
                custom_layer: host::session::log_events,
                fmt_layer: host::session::log_layer,
                ..LogPlugin::default()
            })
            .add(host::signals::ExitOnSignalPlugin)
            .add(host::runner::RunnerPlugin)
    }
}

#[cfg(feature = "native")]
/// `plugins`, such as Bevy's `DefaultPlugins`, without what
/// [`HeadlessPlugins`] already sets: the log, the task pools, the frame
/// count, the clock, the signal handler and the loop. Its windowing plugin
/// then runs the loop.
///
/// A window crate depends on `bevy` at exactly
/// [`BEVY_VERSION`](rig_harness_protocol::BEVY_VERSION), without default
/// features, with `ui`. A window beside the terminal view
/// ([`Invoked::interactive`](prelude::Invoked::interactive)) sets
/// `ExitCondition::DontExit`, so closing it leaves the agent running, and
/// `WinitSettings` with `UpdateMode::reactive_low_power` of a second. In
/// `Plugin::finish` it points the agent's [`Wake`](rig_ecs::tasks::Wake)
/// at winit's `EventLoopProxyWrapper`, sending `WinitUserEvent::WakeUp`, so
/// agent work wakes the window. A window that is the run's front offers
/// itself with [`Front::on_flag`](prelude::Front::on_flag).
pub fn windowed(plugins: impl PluginGroup) -> PluginGroupBuilder {
    let plugins = without::<LogPlugin>(plugins.build());
    let plugins = without::<TaskPoolPlugin>(plugins);
    let plugins = without::<FrameCountPlugin>(plugins);
    let plugins = without::<TimePlugin>(plugins);
    let plugins = without::<ScheduleRunnerPlugin>(plugins);
    #[cfg(any(unix, windows))]
    let plugins = without::<bevy_app::TerminalCtrlCHandlerPlugin>(plugins);
    plugins
}

#[cfg(feature = "native")]
/// `plugins` with `P` disabled, if it has `P`.
fn without<P: Plugin>(plugins: PluginGroupBuilder) -> PluginGroupBuilder {
    if plugins.contains::<P>() {
        plugins.disable::<P>()
    } else {
        plugins
    }
}

#[cfg(feature = "native")]
/// Bevy's pools sized for an agent rather than a game. Model calls stream
/// on the IO pool and tool calls run on the async compute pool, each with
/// 2 to 4 threads, so a few agents' calls run side by side; blocking tool
/// work runs on threads of its own through [`prelude::blocking`]. Bevy's
/// own systems keep the rest of the cores. [`HeadlessPlugins`] sets them; a
/// test app sets them too, so it runs its calls as the agent does.
pub fn task_pools() -> TaskPoolOptions {
    let calls = || TaskPoolThreadAssignmentPolicy {
        min_threads: 2,
        max_threads: 4,
        percent: 0.25,
        on_thread_spawn: None,
        on_thread_destroy: None,
    };
    TaskPoolOptions {
        io: calls(),
        async_compute: calls(),
        ..TaskPoolOptions::default()
    }
}
