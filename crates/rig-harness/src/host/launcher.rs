//! The agent's side of the `rig` launcher protocol
//! ([`rig_harness_protocol`]): how the agent was started ([`Invoked`]),
//! the launcher's path for rebuilds, the launcher's startup notice, the
//! failed build it started after, and what the agent says in the
//! launcher's run directory ([`LauncherRun`]): that this build started,
//! that its front took the screen, and how the run ended
//! ([`rig_harness_protocol::end::AgentEnd`]). The agent exits once that
//! launcher is gone, killed alone or not.
//!
//! The fronts plugins offer and the options they take
//! ([`cli`]) are checked against how rig was started once
//! every plugin is built: an option no plugin takes, an unknown command,
//! or an interactive terminal no front takes, is refused with exit code 2
//! once the launcher knows the build started, so it is not rolled back.
//! The secrets the launcher passed on are [`Secrets`].
//!
//! A failed build, the launcher's before this start or `/reload`'s, goes
//! into the primary agent's conversation from [`BUILD_ORIGIN`]
//! ([`inform_build_failure`]): the model reads why, and where the whole
//! build output is.

use std::io::{ErrorKind, IsTerminal};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use bevy_app::OnAppExitSystems;
use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use bevy_log::{error, warn};
use rig_harness_protocol::{Home, Invocation, RunDir, env};

use super::cli;
use super::exit::{Exit, ExitReason, reason_from_exit};
use super::session::leave_session;
use crate::describe::{Describing, describing};
use crate::secrets::Secrets;
use crate::services::RigHome;
use crate::settings::Settings;
use rig_core::conversation::Author;
use rig_ecs::StopTurnsOnExit;
use rig_ecs::agent::Notice;
use rig_ecs::stage::AgentLoop;
use rig_ecs::tasks::Wake;

use crate::main_agent::{MainAgentQuery, main_agent};
use rig_ecs::inbox::{Deliver, DeliveryMode};
use rig_ecs::session_log::SessionRestored;

/// The plugin name in the [`Author`] of a failed build's note.
pub const BUILD_ORIGIN: &str = "build";

/// How this process was started, for the plugins that read their part of
/// it: the agent's arguments (`--print` for `rig_basics::print`, `--model` for
/// `rig_basics::models`, the plugins' own options with [`Invoked::flag`] and
/// commands with [`Invoked::command`]) and whether stdin is a terminal. [`LauncherPlugin`]
/// inserts it from the process unless the app inserted one before.
#[derive(Resource, Clone, Debug, Default)]
pub struct Invoked {
    /// The agent's arguments.
    pub args: Invocation,
    /// Whether stdin is a terminal.
    pub terminal: bool,
}

impl Invoked {
    /// How this process was started.
    pub fn from_env() -> Self {
        let args = Invocation::from_env().unwrap_or_else(|failure| {
            // The launcher checked them; the binary run alone says why it
            // runs as usual.
            eprintln!("rig: {failure}; starting as usual");
            Invocation::default()
        });
        Self {
            args,
            terminal: std::io::stdin().is_terminal(),
        }
    }

    /// Whether input comes from a person, including a window started without a TTY.
    pub fn interactive(&self) -> bool {
        !self.args.is_headless()
            && (self.terminal || self.args.has_flag(rig_harness_protocol::WINDOW_FLAG))
    }
}

/// Keeps the process groups the agent owns in `run`'s list, taking over
/// those the agent before a reload left running: each only while one of
/// its processes carries the list's mark, so an id the system gave another
/// group while the launcher restarted, however long that took, is not.
///
/// # Errors
///
/// When the list cannot be read. It is then moved aside, never written
/// into or over, for the launcher to end its groups as it exits, and the
/// agent starts the list anew; or, when it cannot be moved either, left as
/// it is while the agent lists its groups only in memory.
fn own_groups(run: &RunDir) -> Result<(), GroupsUnread> {
    let list = run.groups();
    let adopted = match run.live_groups() {
        Ok(adopted) => adopted,
        Err(error) => {
            let what = match run.set_groups_aside() {
                Ok(aside) => {
                    rig_tools::process::record_groups(&list, []);
                    format!(
                        "rig moved it to {} and ends the jobs it names as it exits, if it can \
                         read it then",
                        aside.display()
                    )
                }
                Err(moved) => format!(
                    "it cannot be moved aside either ({moved}), so rig leaves it as it is and \
                     lists the jobs it starts nowhere: they and the jobs it names may outlive rig"
                ),
            };
            return Err(GroupsUnread(format!(
                "could not read the list of process groups {}: {error}; {what}",
                list.display()
            )));
        }
    };
    let adopted = adopted.into_iter().filter_map(|id| u32::try_from(id).ok());
    rig_tools::process::record_groups(list, adopted);
    Ok(())
}

/// Why the list of the process groups the agent owns could not be read,
/// said as a warning once it starts.
#[derive(Resource)]
struct GroupsUnread(String);

/// The run directory of the launcher that started this agent, from
/// [`env::RUN`]. [`LauncherPlugin`] inserts it unless the app inserted one
/// before.
#[derive(Resource, Clone, Debug)]
pub struct LauncherRun(pub RunDir);

/// Inserts [`Invoked`], [`LauncherRun`] and [`Secrets`], lists the
/// process groups the agent owns for the launcher to kill once it exits
/// (taking over those the agent before a reload left running), shows the launcher's startup notice,
/// hands a failed build to the primary agent, says when the build started
/// and how the run ended.
pub struct LauncherPlugin;

impl Plugin for LauncherPlugin {
    fn build(&self, app: &mut App) {
        app.world_mut()
            .get_resource_or_insert_with(Invoked::from_env);
        if !app.world().contains_resource::<LauncherRun>()
            && let Some(run) = RunDir::from_env()
        {
            if let Err(unread) = own_groups(&run) {
                app.insert_resource(unread);
            }
            app.insert_resource(LauncherRun(run));
        }
        watch_launcher(app);
        app.world_mut()
            .get_resource_or_insert_with(Secrets::from_env);
        if describing().is_some() {
            app.insert_resource(Describing);
        }
        app.add_systems(Startup, launcher_notice)
            .add_systems(
                Update,
                deliver_build_failure
                    .run_if(resource_exists::<SessionRestored>)
                    .run_if(resource_exists::<StartBuildFailure>),
            )
            .add_systems(Last, signal_ready.before(reason_from_exit))
            .add_systems(
                Last,
                write_end
                    .after(reason_from_exit)
                    .run_if(on_message::<AppExit>),
            );
    }

    /// Refuses a run whose `RIG_HOME/settings.toml` does not read, before
    /// any plugin's `finish` waits on anything, such as for what is piped
    /// in: the tables plugins read as they were built.
    fn finish(&self, app: &mut App) {
        // Read even when no plugin read a table, so the file's tables are
        // checked at startup all the same.
        Settings::init(app.world_mut());
        if let Some(refusal) = settings_refusal(app.world()) {
            refuse(app, refusal);
        }
    }

    /// Refuses a run the build cannot take (see [`cli`]), or in which a
    /// plugin read its settings table in its own `finish`, once the run's
    /// front was chosen ([`crate::settings::AppSettingsExt::add_setting`]).
    /// Else tells the launcher when the run's front takes the terminal's
    /// screen ([`RunDir::say_screen`]).
    fn cleanup(&self, app: &mut App) {
        if let Some(refusal) = cli::refusal(app).or_else(|| settings_refusal(app.world())) {
            refuse(app, refusal);
        }
        let world = app.world();
        let front = world.get_resource::<cli::Cli>().and_then(cli::Cli::chosen);
        if !world.contains_resource::<Refused>()
            && front.is_some_and(|front| front.terminal)
            && world
                .get_resource::<Invoked>()
                .is_some_and(|args| args.terminal)
            && let Some(run) = world.get_resource::<LauncherRun>()
            && let Err(failure) = run.0.say_screen()
        {
            warn!("could not mark the screen taken, retrying: {failure}");
            app.insert_resource(RetryScreen);
        }
    }
}

/// What is wrong with the user's settings file, which refuses the run: a
/// table that does not read is never run with its defaults instead. Each
/// problem names the file, and a table's its table and key. A build
/// describing itself is not refused.
fn settings_refusal(world: &World) -> Option<String> {
    if world.contains_resource::<Describing>() {
        return None;
    }
    world.get_resource::<Settings>()?.refusal()
}

/// Exits the app, as a signal to it does, once the launcher in
/// [`LauncherRun`] is gone. A launcher signalled alone, as `kill` and
/// `timeout` do, leaves its agent behind, which would otherwise run on by
/// itself, even editing files under `--watch`. A thread, started as the
/// plugins are built so it also sees a launcher gone before the first
/// frame, waits for the run's lock, which the launcher holds while it
/// lives and the system frees when it dies however it died; the std-only
/// launcher needs no signal handling.
pub(crate) fn watch_launcher(app: &mut App) {
    let Some(run) = app.world().get_resource::<LauncherRun>() else {
        return;
    };
    let gone = LauncherGone::default();
    let (lock, watched) = (run.0.lock(), gone.clone());
    let watching = std::thread::Builder::new()
        .name("rig-launcher-watch".to_owned())
        .spawn(move || {
            if launcher_left(&lock) {
                watched.gone.store(true, Ordering::Release);
                if let Some(wake) = watched.wake.get() {
                    wake.wake();
                }
            }
        });
    match watching {
        Ok(_) => {
            app.insert_resource(gone)
                .add_systems(PostStartup, wake_when_launcher_gone)
                .add_systems(First, exit_when_launcher_gone);
        }
        Err(failure) => warn!("the agent will not exit with its launcher: {failure}"),
    }
}

/// Set by the watching thread once the launcher is gone, which then wakes
/// the loop once the loop's wake is in place.
#[derive(Resource, Clone, Default)]
pub(crate) struct LauncherGone {
    gone: Arc<AtomicBool>,
    wake: Arc<OnceLock<Wake>>,
}

impl LauncherGone {
    /// Whether the launcher is gone.
    pub(crate) fn is_gone(&self) -> bool {
        self.gone.load(Ordering::Acquire)
    }
}

/// Gives the watching thread the loop's wake, and wakes the loop for a
/// launcher already gone.
fn wake_when_launcher_gone(gone: Res<LauncherGone>, wake: Option<Res<Wake>>) {
    if let Some(wake) = wake {
        gone.wake.get_or_init(|| wake.clone());
        if gone.is_gone() {
            wake.wake();
        }
    }
}

/// Waits until the launcher that holds `lock` is gone: whether it is, or
/// `false` when that cannot be told.
fn launcher_left(lock: &Path) -> bool {
    let file = match rig_harness_protocol::lock_file(lock, false) {
        Ok(file) => file,
        Err(failure) if failure.kind() == ErrorKind::NotFound => return true,
        Err(failure) => {
            warn!("the agent will not exit with its launcher: {failure}");
            return false;
        }
    };
    file.lock()
        .inspect_err(|failure| warn!("the agent will not exit with its launcher: {failure}"))
        .is_ok()
}

/// Asks the app to exit once, as for a signal, when the launcher is gone.
fn exit_when_launcher_gone(
    gone: Res<LauncherGone>,
    mut asked: Local<bool>,
    mut commands: Commands,
) {
    if !*asked && gone.is_gone() {
        *asked = true;
        commands.trigger(Exit(ExitReason::Signal));
    }
}

/// Marks a run refused ([`AppCliExt::refuse_run`](super::cli::AppCliExt::refuse_run))
/// as it is built, until it exits at the end of its first frame: a front
/// leaves the terminal alone meanwhile.
///
/// It holds why, for a front that says why a run ended itself, such as
/// `--json`'s `exit` line.
#[derive(Resource, Clone, Debug)]
pub struct Refused(pub String);

/// Refuses this run, once the app is built: says `why` on stderr now,
/// before any front takes the terminal, keeps the run out of its session's
/// directory (`leave_session`), so the launcher names the run's own log,
/// holds the agent loop, so no work a restored session left starts, and
/// exits as [`ExitReason::Refused`] at the end of the first frame. Only
/// the first refusal is said.
pub(crate) fn refuse(app: &mut App, why: String) {
    if app.world().contains_resource::<Refused>() {
        return;
    }
    leave_session(app.world_mut());
    let said = say_refusal(&why);
    // The first reason of a run stands: no other exit, such as the end of
    // its input, ends it first with another code.
    if !app.world().contains_resource::<ExitReason>() {
        app.insert_resource(ExitReason::Refused(said));
    }
    if let Some(run) = app.world().get_resource::<LauncherRun>()
        && let Err(failure) = run.0.unsay_screen()
    {
        warn!("the launcher may put the terminal back after the refused run: {failure}");
    }
    app.insert_resource(Refused(why))
        .configure_sets(Update, AgentLoop.run_if(not(resource_exists::<Refused>)))
        .add_systems(PostUpdate, exit_held.run_if(resource_exists::<Refused>))
        .add_systems(
            Last,
            crate::run::keep_restored
                .in_set(OnAppExitSystems)
                .before(StopTurnsOnExit)
                .run_if(on_message::<AppExit>)
                .run_if(resource_exists::<Refused>),
        );
}

/// Refuses this run once it runs, as for a `--tools` name no tool has
/// once its start is over: says `why` on stderr and exits as
/// [`ExitReason::Refused`], which the launcher says again once a front
/// that took the screen gave it back. The session keeps what it has.
pub(crate) fn refuse_running(world: &mut World, why: &str) {
    let said = say_refusal(why);
    world.trigger(Exit(ExitReason::Refused(said)));
}

/// Says why the run is refused on stderr, and returns it as the sentence
/// of [`ExitReason::Refused`].
fn say_refusal(why: &str) -> String {
    let stop = if why.ends_with(['.', '?', '!']) {
        ""
    } else {
        "."
    };
    let said = format!("{why}{stop}");
    eprintln!("rig: {said}");
    said
}

/// Exits a refused or unstarted run while the agent loop is held.
pub(crate) fn exit_held(
    reason: Option<Res<ExitReason>>,
    mut exits: MessageWriter<AppExit>,
    mut exited: Local<bool>,
) {
    if let Some(reason) = reason.filter(|_| !*exited) {
        *exited = true;
        exits.write(reason.exit());
    }
}

/// The failed build the launcher started after, until the primary agent
/// has it.
#[derive(Resource)]
struct StartBuildFailure(String);

/// The message on a failed build of `what`, for the model: `summary` (the
/// reason and the first errors) and where the whole output is, the build
/// log of `home`. It does not point at the plugin list, the generated
/// project or rig's source, which only the user changes.
pub fn build_failure_message(home: &Home, what: &str, summary: &str) -> String {
    format!(
        "Building the agent ({what}) failed; the previous build keeps running.\n\n{}\n\n\
         Whole build output: {}",
        summary.trim(),
        home.build_log().display(),
    )
}

/// Puts `text`, on a failed build, in `agent`'s conversation from the
/// plugin [`BUILD_ORIGIN`], as a [`DeliveryMode::Inform`]: an idle agent gets it at
/// once without a turn starting (logged as halted, so a restore does not
/// answer it and the user's next message joins it); a busy agent's model
/// reads it with the turn's next call.
pub fn inform_build_failure(commands: &mut Commands, agent: Entity, text: String) {
    let inform = Deliver::new(agent, text, DeliveryMode::Inform);
    commands.trigger(inform.with_author(Author::plugin(BUILD_ORIGIN)));
}

/// Shows the launcher's notice, such as a rollback, and what is wrong with
/// the user's settings, its tables no plugin reads included, at startup.
fn launcher_notice(
    settings: Option<Res<Settings>>,
    refused: Option<Res<Refused>>,
    unread: Option<Res<GroupsUnread>>,
    mut notices: MessageWriter<Notice>,
    mut commands: Commands,
) {
    if let Ok(notice) = std::env::var(env::NOTICE)
        && !notice.is_empty()
    {
        notices.write(Notice::info(None, notice));
    }
    if let Some(unread) = unread {
        notices.write(Notice::warn(None, unread.0.clone()));
    }
    if let Ok(warning) = std::env::var(env::WARNING) {
        notices.write_batch(
            rig_harness_protocol::warnings(&warning)
                .into_iter()
                .map(|warning| Notice::warn(None, warning)),
        );
    }
    // A run refused for them said them already.
    let settings = settings.filter(|_| refused.is_none());
    for problem in settings.iter().flat_map(|settings| settings.problems()) {
        notices.write(Notice::error(None, problem.clone()));
    }
    notices.write_batch(settings.iter().flat_map(|settings| settings.unread()));
    if let Ok(failure) = std::env::var(env::BUILD_FAILURE)
        && !failure.trim().is_empty()
    {
        commands.insert_resource(StartBuildFailure(failure));
    }
}

/// Puts the launcher's failed build in the primary agent's conversation,
/// once the session is restored.
fn deliver_build_failure(
    (failure, home): (Res<StartBuildFailure>, Option<Res<RigHome>>),
    agents: MainAgentQuery,
    mut commands: Commands,
) {
    let Some(agent) = main_agent(&agents) else {
        return;
    };
    let home = RigHome::resolve(home.as_deref());
    inform_build_failure(
        &mut commands,
        agent,
        build_failure_message(&home, "before this start", &failure.0),
    );
    commands.remove_resource::<StartBuildFailure>();
}

#[derive(Resource)]
struct RetryScreen;

/// Tells the launcher, if one started this agent, that this build started:
/// every plugin built, the session restored and the first frame drawn
/// without a plain `AppExit`. An exit asked for with
/// [`Exit`](super::exit::Exit), which gives its [`ExitReason`] at once, is
/// deliberate, such as a finished replay or a plugin's refusal to start,
/// so it counts as started.
fn signal_ready(
    mut signalled: Local<bool>,
    retry: Option<Res<RetryScreen>>,
    refused: Option<Res<Refused>>,
    mut commands: Commands,
    exits: MessageReader<AppExit>,
    reason: Option<Res<ExitReason>>,
    run: Option<Res<LauncherRun>>,
) {
    if *signalled || (!exits.is_empty() && reason.is_none()) {
        return;
    }
    let Some(run) = run else {
        return;
    };
    if retry.is_some() && refused.is_none() {
        if run.0.say_screen().is_err() {
            return;
        }
        commands.remove_resource::<RetryScreen>();
    }
    match run.0.say_ready() {
        Ok(()) => *signalled = true,
        Err(failure) => error!("could not write the ready file: {failure}"),
    }
}

/// Tells the launcher, if one started this agent, how the run ended
/// ([`ExitReason::end`]), once, as the app exits.
fn write_end(
    mut written: Local<bool>,
    reason: Option<Res<ExitReason>>,
    run: Option<Res<LauncherRun>>,
) {
    if *written {
        return;
    }
    *written = true;
    if let (Some(reason), Some(run)) = (reason, run)
        && let Err(failure) = reason.end().write(&run.0)
    {
        error!("could not tell the launcher how the run ended: {failure}");
    }
}

#[cfg(test)]
mod tests;
