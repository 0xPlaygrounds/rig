//! Running the agent. An agent that ends asking to reload ([`AgentEnd`])
//! restarts on the staged build; a new build is this launcher's trial until
//! it signals ready in the launcher's [`RunDir`]. Several launchers can
//! share one `RIG_HOME`: building, staging and selecting a build take the
//! root's lock, a `/reload` build is staged per session, and each launcher
//! holds the builds it selected ([`BuildRef`]) and its ready file in its
//! run directory. It starts the build it read the command line against, and
//! rolls back to the one its session ran before.
//!
//! `rig` starts a new session, and `rig --resume <id or name>` an earlier
//! one, in the directory it ran in. The agent's `/new` and `/resume` end it
//! with [`AgentEnd::Switch`]; the launcher then runs that session instead,
//! in its own directory. A session left without a message, by a clean quit
//! or a switch, leaves no directory. Each start tells the agent why it
//! started ([`StartReason`]).
//!
//! The command line is read once the agent is built, against what its
//! plugins add ([`AgentDescription::invocation`]), and the agent gets it in
//! its canonical form ([`Invocation`]). A plugin's command runs in a new
//! session, or with `--resume` in that one, unless its front keeps no
//! session, which the agent refuses. A headless run (`--print`, stdin piped
//! in, which the agent answers as `--print` does, or a plugin's command
//! that does not take the terminal) passes its exit code and output
//! through, but a reload or switch it does not follow ends it with 0. One
//! that answers a prompt is restarted when it reloads, as when its model
//! asked for a reload, without the prompt it already answered, and run
//! again on the previous build when that reload's new build is rolled back;
//! the restarted agent carries on with what the reload left, such as its
//! report to the model. A plugin's command is not restarted, nor a run that
//! asked to switch sessions. Before each start with stdin on a terminal,
//! whatever the front, the launcher asks for each secret the build's
//! plugins want that the environment does not hold ([`ask_secret`]); only
//! the agent's process, and a launcher that replaces this one, get the
//! answers.

use std::ffi::OsString;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, ExitStatus, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use rig_harness_protocol::end::AgentEnd;
use rig_harness_protocol::fs;
use rig_harness_protocol::launch::{AbsPath, Agent, Carry, Launch, Purpose};
use rig_harness_protocol::{
    AgentDescription, DescribedSecret, Home, Invocation, REFUSED_EXIT_CODE, RunDir,
    SIGNAL_EXIT_CODE, SessionId, Stamp, StartReason, secret_variable,
};

use super::build::{self, BuildFailure, BuildOutput, FailedAt, Staging};
use super::update;
use super::{LONG_VERSION, Result, locks};

pub(crate) mod stop;

/// How often the launcher looks for the ready file while the agent runs.
const POLL: Duration = Duration::from_millis(100);

/// Which session `rig` runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Start {
    /// The named session, in the directory it ran in.
    Resume(SessionId),
    /// A new session.
    New,
}

/// What the first start in safe mode says.
const SAFE_NOTICE: &str = "Safe mode: only rig's default plugins run, and [plugins] in \
     settings.toml is ignored. /reload, or a change in /plugins, builds and starts your own \
     plugins again; so does quitting and running `rig`.";

/// Whether `args` start in safe mode, and the rest of them: only a first
/// word `--safe` counts, so a prompt, an option's value or a word after
/// `--` that reads `--safe` stays the agent's.
pub fn safe_flag(mut args: Vec<String>) -> (bool, Vec<String>) {
    let safe = args.first().is_some_and(|first| first == "--safe");
    if safe {
        args.remove(0);
    }
    (safe, args)
}

/// Builds the agent, reads the command line `args` against it, runs it
/// until it ends without asking to reload, and returns its exit code: 2
/// for a command line the build does not take, or a `--resume` that names
/// no saved session. In `safe` mode it builds and runs rig's default
/// plugins alone ([`build::compile_safe`]) until a `/reload`; after a
/// reload re-executed from safe mode, it also builds the user's plugins
/// and starts that build as a trial that rolls back to the safe build.
pub fn run(mut launch: Launch, args: &[String], safe: bool) -> Result<ExitCode> {
    let home = &launch.home();
    let terminal = launch.terminal;
    // Before the build, the command line as the last build reads it; the
    // new build may read it otherwise (below). Its `-p` decides the
    // type-ahead guard, the build's output, which a headless run keeps off
    // its stderr, and whether a build that fails refuses the run. A line it
    // cannot read, such as one with an option it does not report, is read
    // as the agent reads its own, which takes any option, so the previous
    // build never answers a `-p` the new build failed on.
    let last = last_report(home).unwrap_or_default();
    let print = (last.invocation(args))
        .or_else(|_| Invocation::parse(args))
        .is_ok_and(|invocation| invocation.print.is_some());
    let output = if print || !terminal {
        BuildOutput::LogOnly
    } else {
        BuildOutput::Live
    };
    let asked = last.resume(args);
    let (start, mut asked) = match start_of(home, asked.as_deref()) {
        Ok(start) => (start, asked),
        Err(_) => (Start::New, None),
    };
    // What the launcher this one replaced handed on, for the first start.
    let carried = std::mem::take(&mut launch.carry);
    let (run, claimed, mut claim_notice, build_notice, build_failure, running) = {
        let _typing = (terminal && !print)
            .then(|| TypeAhead::hold(&launch))
            .flatten();
        let _lock = locks::hold_build_lock(home, output)?;
        // Before claiming, so a resumed session's leftover builds from its
        // dead launcher are removed too.
        locks::sweep(home);
        let run = locks::hold_run(home)?;
        let resumes = matches!(start, Start::Resume(_));
        let (mut claimed, mut claim_notice) = match claim(home, start, launch.here.as_deref()) {
            Ok((claimed, notice)) => (Some(claimed), notice),
            // The last build's reading of the command line named that
            // session, and only the build that starts says whether it is
            // resumed (below). Until then no session is claimed or made.
            Err(_) if resumes => (None, None),
            Err(failure) => return Err(failure),
        };
        let (failure, running) = if safe {
            let reloaded = carried.reason == Some(StartReason::Reloaded);
            let mut compiled_safe = false;
            let session = match &claimed {
                Some(claimed) => claimed.id.clone(),
                None => {
                    let resume = if reloaded {
                        // A reload re-exec puts `--resume <id>` first, before
                        // any plugin options, so no safe build is needed to
                        // read it.
                        AgentDescription::default().resume(args)
                    } else {
                        build::compile_safe(&launch, output)
                            .map_err(|failure| failure.told(output))?;
                        compiled_safe = true;
                        description(&launch, &build::safe(home)).resume(args)
                    };
                    let start = match start_of(home, resume.as_deref()) {
                        Ok(start) => start,
                        Err(why) => return Ok(refused(&why)),
                    };
                    let (next, notice) = claim(home, start, launch.here.as_deref())?;
                    let id = next.id.clone();
                    (claimed, claim_notice, asked) = (Some(next), notice, resume);
                    id
                }
            };
            if !compiled_safe {
                build::compile_safe(&launch, output).map_err(|failure| failure.told(output))?;
            }
            start_safe(&launch, &session, run.dir(), reloaded, output)?
        } else if let Some(claimed) = &claimed {
            let failure = match rebuild(&launch, Some(&claimed.id), output, print)? {
                Rebuilt::Built(_) => None,
                Rebuilt::Failed(failure) => Some(failure),
            };
            (failure, select(&launch, &claimed.id, run.dir(), None)?)
        } else {
            // The build is staged, and the one staged for any launcher
            // replaced or taken, only once the session it starts is
            // claimed, so a resume refused here takes no build from the
            // next start.
            let (artifact, failure) = match rebuild(&launch, None, output, print)? {
                Rebuilt::Built(artifact) => (Some(artifact), None),
                Rebuilt::Failed(failure) => (None, Some(failure)),
            };
            let resume = candidate(&launch, artifact.as_deref())?.resume(args);
            let start = match start_of(home, resume.as_deref()) {
                Ok(start) => start,
                Err(why) => {
                    super::prebuilt::prune_agents(home);
                    return Ok(refused(&why));
                }
            };
            let (next, notice) = match claim(home, start, launch.here.as_deref()) {
                Ok(claimed) => claimed,
                Err(why) => {
                    super::prebuilt::prune_agents(home);
                    return Err(why);
                }
            };
            if let Some(artifact) = &artifact {
                stage_built(&launch, artifact, &next.id)?;
            }
            let running = select(&launch, &next.id, run.dir(), None)?;
            (claimed, claim_notice, asked) = (Some(next), notice, resume);
            (failure, running)
        };
        let failed = failure.as_ref().map(|failure| {
            format!("Building the agent failed, so the previous build is running: {failure}")
        });
        let safe_mode = running.current.is_safe().then(|| SAFE_NOTICE.to_owned());
        let built = failed
            .into_iter()
            .chain(safe_mode)
            .reduce(|a, b| a + "\n" + &b);
        (
            run,
            claimed,
            claim_notice,
            built,
            failure.map(|failure| failure.details()),
            running,
        )
    };
    let report = &running.current.description;
    let resume = report.resume(args);
    let mut claimed = match claimed {
        Some(claimed) if resume == asked => claimed,
        // Only the build says which of its options take a value, and so
        // whether a word after one was `-r`. A resume it confirms that
        // could not be claimed before is refused by this claim, which
        // makes no session.
        earlier => {
            let start = match start_of(home, resume.as_deref()) {
                Ok(start) => start,
                Err(why) => return Ok(refused(&why)),
            };
            let _lock = locks::hold_build_lock(home, output)?;
            let (next, notice) = claim(home, start, launch.here.as_deref())?;
            drop(earlier);
            claim_notice = notice;
            next
        }
    };
    let claim_notice = carry_on(&mut launch, carried, &mut claimed, claim_notice);
    let notice: Vec<String> = claim_notice.into_iter().chain(build_notice).collect();
    launch.carry.notice = (!notice.is_empty()).then(|| notice.join("\n"));
    launch.carry.build_failure = build_failure;
    let invocation = match report.invocation(args) {
        Ok(invocation) => invocation,
        Err(why) => {
            claimed.discard_if_unsaved(home);
            eprintln!("rig: {why}");
            return Ok(ExitCode::from(REFUSED_EXIT_CODE));
        }
    };
    let command = invocation
        .command
        .as_deref()
        .and_then(|command| report.command(command));
    let headless =
        invocation.is_headless() || !terminal || command.is_some_and(|command| !command.terminal);
    let mut ended = run_agent(
        &mut launch,
        run.dir(),
        &invocation,
        headless,
        claimed,
        running,
    )?;
    let code = ended.code;
    let reexec = ended.reexec.take();
    let close = move || {
        if ended.restore {
            restore_terminal(sane(&launch).as_mut());
        }
        if let Some(said) = ended.said {
            eprintln!("{said}");
        }
    };
    // After a signal, a terminal or pipe nobody reads must not hold the
    // launcher: its closing output gets a moment, then it ends anyway.
    match stop::heard() {
        None => close(),
        Some(_) => stop::bounded(close),
    }
    // The run's own cleanup, before the signal ends the launcher.
    drop(run);
    stop::end_as_heard();
    match reexec {
        Some(next) => update::reexec(&next),
        None => Ok(code),
    }
}

/// Applies what the launcher this one replaced handed on, `carried`, to
/// the first start of `claimed`, and returns that start's notice: the
/// session it left and, after a re-exec, why it starts and what it is told
/// in place of the claim's `notice`. A run that warned of a 0.46 home
/// already does not again.
fn carry_on(
    launch: &mut Launch,
    carried: Carry,
    claimed: &mut Claimed,
    notice: Option<String>,
) -> Option<String> {
    claimed.left = carried.left;
    launch.carry.warned = carried.warned;
    match carried.reason {
        Some(reason) => {
            claimed.reason = reason;
            carried.notice
        }
        None => notice,
    }
}

/// The session `--resume` names, by id or name ([`Home::find`]), or a new
/// one without it.
fn start_of(home: &Home, resume: Option<&str>) -> std::result::Result<Start, String> {
    resume.map_or(Ok(Start::New), |session| {
        home.find(session).map(Start::Resume)
    })
}

/// Says why the command line is refused, and returns its exit code.
pub fn refused(why: &str) -> ExitCode {
    eprintln!("rig: {why}\nRun `rig help` for usage.");
    ExitCode::from(REFUSED_EXIT_CODE)
}

/// The report of the build a new session starts with, as kept from its
/// last build; `None` when it has none. It never builds. A report that
/// cannot be read is warned of on stderr and is `None`, so a start still
/// builds and `rig help` still answers.
pub fn last_report(home: &Home) -> Option<AgentDescription> {
    let read = || {
        for binary in [home.staged(), home.good()] {
            if fs::optional(fs::metadata(&binary))?.is_some() {
                return build::good_report(home, &binary);
            }
        }
        Ok(None)
    };
    read().unwrap_or_else(|why: std::io::Error| {
        eprintln!("warning: the last build's report cannot be read: {why}");
        None
    })
}

/// Starts the agent of `claimed` with the build `running` holds, again on
/// a reload or switch with the build [`select`] then holds, and returns how
/// it ended. The notice and build failure of `launch`'s carry go to the
/// first start. Each time the agent ends, [`next`] decides the step from
/// what it left; this function carries the step out. An error after a
/// front took the terminal's screen puts the terminal back ([`Screen`]).
fn run_agent(
    launch: &mut Launch,
    run: &RunDir,
    invocation: &Invocation,
    headless: bool,
    mut claimed: Claimed,
    mut running: Running,
) -> Result<Ended> {
    let home = &launch.home();
    let installed = Stamp::of(&launch.launcher)?;
    // The secrets asked for are kept with the launch, for every restart and
    // a re-exec: asked whenever someone is at the terminal, whatever the
    // front, so a command typed there can be asked too; a piped run passes
    // only what its environment has.
    let ask = launch.terminal;
    let mut screen = Screen::new(launch);
    // Whether a restarted view kept its screen ([`Runs::kept_screen`]).
    let mut kept_screen = false;
    let mut reason = claimed.reason;
    // A headless run that answers a prompt, restarted on a reload: without
    // the prompt, which it answered already.
    let answers_prompt = headless && invocation.command.is_none();
    let restarted = Invocation {
        print: invocation.print.as_ref().map(|_| String::new()),
        ..invocation.clone()
    };
    let mut invocation: &Invocation = invocation;
    let legacy = super::legacy::warnings(home);
    loop {
        let session = claimed.id.clone();
        let directory = home.session(&session);
        if ask {
            for secret in &running.current.description.secrets {
                let variable = OsString::from(secret_variable(&secret.name));
                if launch.secrets.contains_key(&variable) {
                    continue;
                }
                let Some(answer) = ask_secret(launch, secret)? else {
                    claimed.discard_if_unsaved(home);
                    let code = ExitCode::from(SIGNAL_EXIT_CODE);
                    return Ok(Ended::quiet(code).restoring(screen.hand_over()));
                };
                launch.secrets.insert(variable, answer.into());
            }
        }
        run.clear_messages()?;
        // Only the first start of a claim runs elsewhere than it was, and
        // only the run's starts until one is ready warn of a 0.46 home.
        let unwarned = (!launch.carry.warned)
            .then_some(&legacy)
            .into_iter()
            .flatten();
        launch.carry.warnings = claimed.moved.iter().chain(unwarned).cloned().collect();
        launch.carry.session = Some(session.clone());
        launch.carry.reason = Some(reason);
        let args = invocation.to_args();
        let mut command = launch.agent(&Agent {
            program: &running.current.executable,
            args: &args,
            dir: claimed.directory.as_deref(),
            run,
            version: LONG_VERSION,
            launcher: Some(installed),
        });
        let mut watch = stop::Watch::start();
        let mut child = match command.spawn() {
            Ok(child) => child,
            Err(why) => {
                let why = fs::named("start", &running.current.executable)(why);
                // Only a trial has a previous build. One that cannot be
                // started at all gives way to it, whose own secrets are
                // asked at the top of the loop.
                let Some(previous) = running.previous.take() else {
                    return Err(why.into());
                };
                eprintln!(
                    "warning: the new build cannot be started, so the previous build runs: {why}"
                );
                running.current = previous;
                continue;
            }
        };
        // Only the first start follows the notice, the failed build and a
        // moved session.
        claimed.moved = None;
        launch.carry.notice = None;
        launch.carry.build_failure = None;
        // A trial becomes the good build as soon as it is ready and the
        // build lock is free, so a launcher killed later (a closed
        // terminal) keeps it. A failed promote is retried while the agent
        // runs and reported once it exited. Once the agent exited, the
        // launcher polls for the lock until a signal asks it to end; an
        // unpromoted trial is staged again by the next start's build.
        let mut started = false;
        let mut promoting = false;
        let mut promoted: Result<()> = Ok(());
        let mut exited = None;
        // When the launcher began to wait for the lock, and whether it said so.
        let mut waiting: Option<(std::time::Instant, bool)> = None;
        let status = loop {
            if exited.is_none() {
                watch.pass_on(&mut child);
                exited = child.try_wait()?;
            }
            if !started && run.heard_ready() {
                started = true;
                launch.carry.warned = true;
                promoting = running.current.is_trial();
            }
            if promoting {
                let outcome = promote(home, &mut running.current);
                promoting = outcome.as_ref().map_or(exited.is_none(), |done| !done);
                promoted = outcome.map(drop);
            }
            match exited {
                Some(status) if !promoting || stop::heard().is_some() => break status,
                Some(_) => {
                    let (since, said) =
                        waiting.get_or_insert_with(|| (std::time::Instant::now(), false));
                    if !*said && since.elapsed() >= locks::QUIET_WAIT {
                        *said = true;
                        locks::say_waiting(home);
                    }
                }
                None => {}
            }
            std::thread::sleep(POLL);
        };
        // Once the watch is dropped, a signal no longer counts as heard: it
        // ends the launcher. So what was heard is final here.
        drop(watch);
        let left = Left {
            end: AgentEnd::read(run, status),
            ready: started,
            screen: screen.took(run.took_screen()),
            heard: stop::heard().is_some(),
            replaced: Stamp::of(&launch.launcher).is_ok_and(|now| installed.replaced(&now)),
            saved: directory.is_saved(),
        };
        // Persist a deferred working directory only once the agent actually
        // started or completed without refusing the run.
        let accepted = match &left.end {
            AgentEnd::Refused(_) => false,
            AgentEnd::Quit | AgentEnd::Reload | AgentEnd::Switch(_) => true,
            AgentEnd::Signal | AgentEnd::Failed(_) => left.ready,
        };
        if accepted {
            claimed.commit_working_directory(home)?;
        }
        let runs = Runs {
            headless,
            answers_prompt,
            reason,
            kept_screen,
            back: claimed.left.take(),
            trial: running.current.is_trial(),
            previous: running.previous.is_some(),
        };
        let step = next(&runs, &left);
        // A reload that restarts under this launcher leaves the jobs
        // running, listed for the next build to take over. Best effort: a
        // list that cannot be read must not keep the terminal from being
        // put back.
        if !matches!(step, Step::Restart { .. }) {
            run.kill_left_groups().ok();
        }
        promoted?;
        let rejected = runs.rejected(&left);
        if rejected {
            build::reject(home, &running.current.executable)?;
        }
        // A re-executed launcher stays in safe mode, so a switch keeps it
        // and a reload's trial rolls back to the safe build.
        let safe = running.current.is_safe();
        let ending = match step {
            Step::Reexec { to } => {
                // The session the agent switched to, claimed as a switch
                // claims it: one that cannot run leaves this one on, told
                // why. The new launcher goes on as this one would: resuming
                // it by its command line, which names no session else, in
                // its directory.
                if let Some(target) = to {
                    (claimed, launch.carry.notice) = switch(home, claimed, target)?;
                }
                let resume = home
                    .session(&claimed.id)
                    .is_saved()
                    .then(|| ["--resume".into(), OsString::from(claimed.id.as_str())]);
                if let Some(here) = &claimed.directory {
                    launch.here = Some(AbsPath::new(here)?);
                }
                claimed.discard_if_unsaved(home);
                let safe = safe.then(|| OsString::from("--safe"));
                launch.args = (safe.into_iter())
                    .chain(resume.into_iter().flatten())
                    .chain(args)
                    .collect();
                launch.carry = Carry {
                    reason: Some(if claimed.id == session {
                        StartReason::Reloaded
                    } else {
                        claimed.reason
                    }),
                    left: (claimed.id != session).then_some(session),
                    warned: launch.carry.warned,
                    notice: launch.carry.notice.take(),
                    ..Carry::default()
                };
                return Ok(Ended {
                    reexec: Some(launch.clone()),
                    ..Ended::quiet(ExitCode::SUCCESS).restoring(screen.hand_over())
                });
            }
            Step::Restart { to } => {
                if headless {
                    invocation = &restarted;
                }
                if let Some(target) = to {
                    (claimed, launch.carry.notice) = switch(home, claimed, target)?;
                }
                let Running { current, previous } = running;
                let current = if rejected { previous } else { Some(current) };
                running = {
                    let output = if headless {
                        BuildOutput::LogOnly
                    } else {
                        BuildOutput::Live
                    };
                    let _lock = locks::hold_build_lock(home, output)?;
                    select(launch, &claimed.id, run, current)?
                };
                reason = if claimed.id == session {
                    StartReason::Reloaded
                } else {
                    claimed.reason
                };
                claimed.left = (claimed.id != session).then_some(session);
                kept_screen = !headless;
                continue;
            }
            Step::GoBack { to, why, otherwise } => {
                let back = if home.session(&to).is_saved() {
                    Start::Resume(to)
                } else {
                    Start::New
                };
                (claimed, _) = switch(home, claimed, back)?;
                if claimed.id != session {
                    // Told in the session it went back to, so nothing is kept.
                    fs::optional(fs::remove_file(run.log()))?;
                    launch.carry.notice = Some(format!("Could not switch sessions: {why}"));
                    reason = claimed.reason;
                    continue;
                }
                otherwise
            }
            Step::Stop(stop) => stop,
        };
        let (said, restore) = match ending {
            Stop::End { said, restore } => (said, restore),
            Stop::RollBack => {
                // `next` rolls back only to a previous build.
                if let Some(previous) = running.previous.take() {
                    running.current = previous;
                }
                let message = rolled_back(status, &directory.log());
                screen.restore();
                eprintln!("{message}");
                kept_screen = false;
                // Back on the safe build, the agent says it is safe mode again.
                launch.carry.notice = Some(if running.current.is_safe() {
                    format!("{message}\n{SAFE_NOTICE}")
                } else {
                    message
                });
                reason = StartReason::Restarted;
                continue;
            }
        };
        let log = claimed.leave(home, run, &left.end);
        let refused = matches!(left.end, AgentEnd::Refused(_));
        let resume = (left.ready)
            .then(|| resume_command(home, &session, refused, running.current.is_safe()))
            .flatten();
        let said = match said {
            Said::Nothing => None,
            Said::Resume => resume.map(|resume| format!("To resume this session: {resume}")),
            Said::Stopped { hidden } => {
                let log = Some(log.as_path()).filter(|log| log.exists());
                stopped(&left.end, status, resume.as_deref(), hidden, log)
            }
            Said::NoPrevious => Some(format!(
                "The new build stopped during startup ({status}) and there is no previous \
                 build to roll back to; the next `rig` tries it again. Log: {}",
                log.display()
            )),
            Said::RolledBack => Some(rolled_back(status, &log)),
        };
        screen.hand_over();
        return Ok(Ended::new(&left.end, said).restoring(restore));
    }
}

/// What the launcher says when it rolls a new build that stopped during
/// startup with `status` back to the previous one; `log` is the run's.
fn rolled_back(status: ExitStatus, log: &Path) -> String {
    format!(
        "The new build stopped during startup ({status}); rolled back to the previous \
         build. `rig build` tries it again. Log: {}",
        log.display()
    )
}

/// What the launcher knows of its runs of the session when an agent ends,
/// for [`next`].
#[derive(Clone, Debug, PartialEq)]
struct Runs {
    /// Whether the run passes its exit code and output through ([`run`]).
    headless: bool,
    /// Whether it is a headless run that answers a prompt.
    answers_prompt: bool,
    /// Why the agent that ended started.
    reason: StartReason,
    /// Whether the agent is a restarted view's, which kept the screen, so
    /// what the agent said before it took the screen was not seen.
    kept_screen: bool,
    /// The session the agent switched away from to start this one, on its
    /// first start.
    back: Option<SessionId>,
    /// Whether the agent ran a trial build.
    trial: bool,
    /// Whether there is a previous build to roll back to.
    previous: bool,
}

impl Runs {
    /// Whether the launcher rejects the agent's build: a trial that ended
    /// before it said it started, but for a signal the launcher heard,
    /// which did not give it its chance.
    fn rejected(&self, left: &Left) -> bool {
        self.trial && !left.ready && !left.heard
    }
}

/// What an agent left when it ended, for [`next`].
#[derive(Clone, Debug, PartialEq)]
struct Left {
    end: AgentEnd,
    /// Whether it said it started.
    ready: bool,
    /// Whether a front took the terminal's screen since the launcher last
    /// put it back ([`Screen`]).
    screen: bool,
    /// Whether the launcher heard a signal while the agent ran.
    heard: bool,
    /// Whether the launcher's file was replaced since it started, as
    /// `rig update` does.
    replaced: bool,
    /// Whether its session is saved.
    saved: bool,
}

/// The launcher's step once an agent ended ([`next`]).
#[derive(Clone, Debug, PartialEq)]
enum Step {
    /// Hand the session to the launcher's new file ([`update::reexec`]),
    /// first switching to `to` when the agent asked to.
    Reexec { to: Option<Start> },
    /// Start the agent again, on the session `to` names when the agent
    /// switched; on the previous build when the trial was rejected.
    Restart { to: Option<Start> },
    /// Go back to `to`, the session the agent switched away from, as its
    /// start was refused for `why`; else `otherwise`, when it cannot run.
    GoBack {
        to: SessionId,
        why: String,
        otherwise: Stop,
    },
    /// Follow neither a reload nor a switch.
    Stop(Stop),
}

/// A [`Step`] that does not follow a reload or switch.
#[derive(Clone, Debug, PartialEq)]
enum Stop {
    /// Start the session again on the previous build, after the trial
    /// stopped during startup.
    RollBack,
    /// End the launcher's runs, saying `said`, after putting the terminal
    /// back when `restore`.
    End { said: Said, restore: bool },
}

/// What the launcher says last ([`Ended::said`]).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Said {
    Nothing,
    /// How to resume the session, when it can be.
    Resume,
    /// That the agent stopped ([`stopped`]), the `hidden` way.
    Stopped {
        hidden: bool,
    },
    /// That the trial stopped during startup with nothing to roll back to.
    NoPrevious,
    /// That the trial stopped during startup and was rolled back.
    RolledBack,
}

/// The step after an agent of `runs` ended as `left` says. A reload or
/// switch restarts the agent of a run with someone at the terminal, and a
/// headless run's reload when it answers a prompt, on a new launcher once
/// the launcher's file was replaced; a signal the launcher heard follows
/// neither. A refused first start after a switch goes back to the session
/// it left.
fn next(runs: &Runs, left: &Left) -> Step {
    let to = match &left.end {
        AgentEnd::Switch(target) => Some(target.clone().map_or(Start::New, Start::Resume)),
        _ => None,
    };
    let reload = left.end == AgentEnd::Reload || to.is_some();
    let restart = !runs.headless || (runs.answers_prompt && left.end == AgentEnd::Reload);
    if reload && restart && !left.heard {
        // A headless agent does not reload onto a new launcher, as told by
        // the stamp passed on, since only this one restarts it without its
        // prompt.
        return if left.replaced && !runs.headless {
            Step::Reexec { to }
        } else {
            Step::Restart { to }
        };
    }
    let otherwise = unfollowed(runs, left);
    match (&left.end, &runs.back) {
        (AgentEnd::Refused(why), Some(back))
            if !runs.headless && !left.heard && !runs.rejected(left) =>
        {
            Step::GoBack {
                to: back.clone(),
                why: why.clone(),
                otherwise,
            }
        }
        _ => Step::Stop(otherwise),
    }
}

/// How the runs end when the agent's end is not followed ([`next`]). A
/// rejected trial runs again on the previous build only for someone at the
/// terminal, or after a reload of a run that answers a prompt: a one-shot
/// run's output is already out.
fn unfollowed(runs: &Runs, left: &Left) -> Stop {
    let end = |said, restore| Stop::End { said, restore };
    if !runs.rejected(left) {
        if runs.headless {
            return end(Said::Nothing, false);
        }
        if left.end == AgentEnd::Quit {
            // The agent left the terminal as it found it; the line needs
            // it out of the full screen in case it did not.
            let resume = left.ready && left.saved;
            let said = if resume { Said::Resume } else { Said::Nothing };
            return end(said, resume && left.screen);
        }
        // A refusal said while a view had the screen was not seen.
        let hidden = runs.kept_screen || left.screen;
        return end(Said::Stopped { hidden }, left.screen);
    }
    if !runs.previous {
        return end(Said::NoPrevious, left.screen);
    }
    if !runs.headless || (runs.answers_prompt && runs.reason == StartReason::Reloaded) {
        Stop::RollBack
    } else {
        end(Said::RolledBack, left.screen)
    }
}

/// Whether an agent's front took the terminal's screen since the launcher
/// last put it back. A view keeps it across a restart, so a later start
/// that never takes it may still need it put back. Dropped while taken,
/// as when an error ends the launcher's runs, it puts the terminal back.
struct Screen {
    taken: bool,
    /// `stty sane` on the launcher's terminal, when it has one.
    sane: Option<Command>,
}

impl Screen {
    fn new(launch: &Launch) -> Self {
        Self {
            taken: false,
            sane: sane(launch),
        }
    }

    /// Notes whether the last agent `took` the screen, and returns
    /// whether it is taken.
    fn took(&mut self, took: bool) -> bool {
        self.taken |= took;
        self.taken
    }

    /// Puts the terminal back when the screen is taken.
    fn restore(&mut self) {
        if std::mem::take(&mut self.taken) {
            restore_terminal(self.sane.as_mut());
        }
    }

    /// Leaves the restore to the caller, and returns whether the screen
    /// was taken.
    fn hand_over(&mut self) -> bool {
        std::mem::take(&mut self.taken)
    }
}

impl Drop for Screen {
    fn drop(&mut self) {
        if !self.taken {
            return;
        }
        let sane = self.sane.take();
        let restore = move || {
            let mut sane = sane;
            restore_terminal(sane.as_mut());
        };
        // After a signal, a terminal nobody reads must not hold the launcher.
        match stop::heard() {
            None => restore(),
            Some(_) => stop::bounded(restore),
        }
    }
}

/// How the launcher's runs of a session ended: the exit code, what the
/// launcher says last, and whether it puts the terminal back first, after
/// a front that took its screen.
#[derive(Debug, PartialEq)]
struct Ended {
    code: ExitCode,
    said: Option<String>,
    restore: bool,
    /// The launch of the new launcher to start once the session is let go
    /// ([`update::reexec`]).
    reexec: Option<Launch>,
}

impl Ended {
    /// The end of an agent that ended as `end`, followed by `said`.
    fn new(end: &AgentEnd, said: Option<String>) -> Self {
        Self {
            code: ExitCode::from(end.launcher_code()),
            said,
            restore: false,
            reexec: None,
        }
    }

    /// An end with `code` and nothing said.
    fn quiet(code: ExitCode) -> Self {
        Self {
            code,
            said: None,
            restore: false,
            reexec: None,
        }
    }

    /// The same end, putting the terminal back first when `restore`.
    fn restoring(self, restore: bool) -> Self {
        Self { restore, ..self }
    }
}

/// What the launcher says when the agent ended as `end`, not a quit, with
/// `status`. A run a signal ended, which the agent was told of, gets the
/// `resume` command as a quit does. A refused run said why itself: it
/// comes again only when a view had the screen (`kept_screen`), which hid
/// it, such as a restarted view, or one that took the screen before a
/// `--tools` name was refused. Any other end is a failure: the agent
/// stopped, where its log is when it kept one and, when the session can be
/// resumed, the `resume` command.
fn stopped(
    end: &AgentEnd,
    status: ExitStatus,
    resume: Option<&str>,
    kept_screen: bool,
    log: Option<&Path>,
) -> Option<String> {
    match end {
        AgentEnd::Signal => resume.map(|resume| format!("To resume this session: {resume}")),
        AgentEnd::Refused(why) => kept_screen.then(|| format!("rig: {why}")),
        _ => {
            let resume = resume.map_or_else(String::new, |resume| {
                format!(" `{resume}` resumes the session where it stopped.")
            });
            let log = log.map_or_else(String::new, |log| format!(" Log: {}", log.display()));
            Some(format!("The agent stopped ({status}).{resume}{log}"))
        }
    }
}

/// The command that resumes `session`, when it is saved and was not
/// `refused` (a refused session would be refused again). It names the
/// session by its name, single-quoted for the shell, when [`Home::find`]
/// finds this session by it; by its id when the name is not unique, could
/// be read as an id or an option, or holds a control or format character.
/// The quoting is POSIX shell's, as the launcher runs on Linux and macOS.
/// In `safe` mode the command starts with `rig --safe`.
fn resume_command(home: &Home, session: &SessionId, refused: bool, safe: bool) -> Option<String> {
    let directory = home.session(session);
    if refused || !directory.is_saved() {
        return None;
    }
    // A name that cannot be read is left out: the id resumes the session.
    let name = directory.name().ok().flatten().filter(|name| {
        !name.starts_with('-')
            && !name.chars().any(|c| c.is_control() || is_format(c))
            && name.parse::<SessionId>().is_err()
            && home.find(name).as_ref() == Ok(session)
    });
    let rig = if safe { "rig --safe" } else { "rig" };
    Some(match name {
        Some(name) => format!("{rig} --resume '{}'", name.replace('\'', r"'\''")),
        None => format!("{rig} --resume {session}"),
    })
}

/// Whether `c` is an invisible Unicode format character, line or paragraph
/// separator, or variation selector, such as a bidi override, which shows a
/// name otherwise than it is typed.
fn is_format(c: char) -> bool {
    matches!(
        c,
        '\u{ad}'
            | '\u{61c}'
            | '\u{180b}'..='\u{180f}'
            | '\u{200b}'..='\u{200f}'
            | '\u{2028}'..='\u{202e}'
            | '\u{2060}'..='\u{206f}'
            | '\u{fe00}'..='\u{fe0f}'
            | '\u{feff}'
            | '\u{fff9}'..='\u{fffb}'
            | '\u{e0001}'
            | '\u{e0020}'..='\u{e007f}'
            | '\u{e0100}'..='\u{e01ef}'
    )
}

/// Leaves the `current` session for `target`, which the agent asked for:
/// the session named, else a new one. A build `/reload` staged for it goes
/// with the switch. When the target cannot be run, the current session
/// carries on, told why.
fn switch(home: &Home, mut current: Claimed, target: Start) -> Result<(Claimed, Option<String>)> {
    let _lock = locks::hold_build_lock(home, BuildOutput::Live)?;
    let here = current.directory.clone();
    match claim(home, target, here.as_deref()) {
        Ok((next, notice)) => {
            current.discard_if_unsaved(home);
            fs::optional(fs::rename(
                home.staged_for(&current.id),
                home.staged_for(&next.id),
            ))?;
            Ok((next, notice))
        }
        Err(failure) => Ok((
            current,
            Some(format!("Could not switch sessions: {failure}.")),
        )),
    }
}

/// The session this launcher runs, held locked while it lives.
struct Claimed {
    home: Home,
    id: SessionId,
    /// Why its first start starts it: `New` or `Resumed`.
    reason: StartReason,
    /// The directory the session runs in, when known and still there.
    directory: Option<PathBuf>,
    /// Working directory update deferred until the agent genuinely starts
    /// while the session lock is held.
    pending_directory: Option<PathBuf>,
    /// Why it runs elsewhere than the directory it saved, which is gone.
    moved: Option<String>,
    /// The session the agent switched away from to start this one, which
    /// its first start, when refused, goes back to.
    left: Option<SessionId>,
    lock: Option<File>,
}

impl Claimed {
    /// Persists any deferred working directory update while this launcher
    /// holds the session lock. A session its agent removed meanwhile, as a
    /// plugin's command that keeps none does, is left removed.
    fn commit_working_directory(&mut self, home: &Home) -> Result<()> {
        if let (Some(directory), Some(lock)) = (self.pending_directory.as_deref(), &self.lock) {
            home.session(&self.id)
                .set_working_directory_locked(lock, directory)?;
        }
        self.pending_directory = None;
        Ok(())
    }

    /// Removes the session's directory when it is not saved and its agent
    /// logs hold nothing ([`SessionDir::holds_logs`]), such as a `/new`
    /// session left at once: a session with nothing to resume leaves
    /// nothing behind. Call it once the agent exited for good or switched
    /// away. Best effort: a directory left behind is not marked saved, so
    /// `/resume` does not list it.
    fn discard_if_unsaved(&mut self, home: &Home) {
        if let Some(lock) = self.lock.take() {
            home.session(&self.id).discard_unsaved_locked(lock).ok();
        }
    }

    /// Ends this launcher's runs of the session for good: discards it when
    /// unsaved ([`Self::discard_if_unsaved`]), first moving the text log of
    /// a run that failed into `run`, which keeps it, and returns where the
    /// text log is. A sessionless run that failed, and a refused run, moved
    /// it there themselves.
    fn leave(mut self, home: &Home, run: &RunDir, end: &AgentEnd) -> PathBuf {
        let session = home.session(&self.id);
        if session.is_saved() {
            return if matches!(end, AgentEnd::Refused(_)) {
                run.log()
            } else {
                session.log()
            };
        }
        if *end != AgentEnd::Quit {
            fs::rename(session.log(), run.log()).ok();
        }
        self.discard_if_unsaved(home);
        run.log()
    }
}

impl Drop for Claimed {
    fn drop(&mut self) {
        if let Some(lock) = self.lock.take() {
            self.home
                .session(&self.id)
                .discard_unsaved_locked(lock)
                .ok();
        }
    }
}

/// The session to run for `start` from the working directory `here`, held
/// locked, and the line the agent shows about it. Call it holding
/// [`locks::hold_build_lock`].
fn claim(home: &Home, start: Start, here: Option<&Path>) -> Result<(Claimed, Option<String>)> {
    let (id, lock, notice, reason) = match start {
        Start::Resume(id) => {
            let session = home.session(&id);
            if !session.is_saved() {
                return Err(format!("session {id} has no saved conversation").into());
            }
            let lock = match session.hold_existing() {
                Ok(Some(lock)) => lock,
                Ok(None) => return Err(format!("session {id} is open in another rig").into()),
                Err(failure) if failure.kind() == std::io::ErrorKind::NotFound => {
                    return Err(format!("session {id} has no saved conversation").into());
                }
                Err(failure) => return Err(failure.into()),
            };
            if !session.is_saved() || session.is_deleting() {
                drop(lock);
                return Err(format!("session {id} has no saved conversation").into());
            }
            (
                id,
                lock,
                Some("Resumed the session.".to_owned()),
                StartReason::Resumed,
            )
        }
        Start::New => {
            let (id, _, lock) = home.claim_new_session()?;
            let lock = lock.ok_or_else(|| format!("session {id} is already running"))?;
            (id, lock, None, StartReason::New)
        }
    };
    let mut claimed = Claimed {
        home: home.clone(),
        id,
        reason,
        directory: None,
        pending_directory: None,
        moved: None,
        left: None,
        lock: Some(lock),
    };
    let session = home.session(&claimed.id);
    let mut moved = None;
    let (directory, pending_directory) = match (session.working_directory()?, here) {
        (Some(directory), _) => (Some(directory), None),
        (None, None) => (None, None),
        // A new session's directory is this launcher's alone, so it says
        // where it runs at once, for whatever reads it while it runs.
        (None, Some(here)) if claimed.reason == StartReason::New => {
            session.set_working_directory(here)?;
            (Some(here.to_path_buf()), None)
        }
        // A resumed one keeps what it saved until its agent has started.
        (None, Some(here)) => {
            moved = session.saved_directory()?.map(|gone| {
                format!(
                    "The session's directory {} is gone, so it runs in {}.",
                    gone.display(),
                    here.display()
                )
            });
            let here = here.to_path_buf();
            (Some(here.clone()), Some(here))
        }
    };
    claimed.directory = directory;
    claimed.pending_directory = pending_directory;
    claimed.moved = moved;
    Ok((claimed, notice))
}

/// Puts the terminal back after an agent that could not restore it: leaves
/// the alternate screen, mouse reports and, with `sane` ([`sane`]), raw
/// mode.
fn restore_terminal(sane: Option<&mut Command>) {
    eprint!("\x1b[?1049l\x1b[?25h\x1b[?1006l\x1b[?1002l");
    if let Some(sane) = sane {
        sane.status().ok();
    }
}

/// `stty sane` on the launcher's terminal; `None` without one.
fn sane(launch: &Launch) -> Option<Command> {
    launch.terminal.then(|| {
        let mut stty = launch.build_child(Purpose::Stty);
        stty.arg("sane");
        stty
    })
}

/// The terminal's line mode, put aside while the launcher waits for and
/// runs a build before an interactive start, and given back when dropped,
/// before the agent starts. Meanwhile the terminal neither echoes what is
/// typed over the build's output nor turns a typed Enter (CR) into a line
/// feed, which the agent, in raw mode, would read as Ctrl+J.
struct TypeAhead {
    /// `stty` with the mode `stty -g` printed.
    restore: Command,
}

impl TypeAhead {
    /// Puts the mode aside, or `None` when `stty` cannot.
    fn hold(launch: &Launch) -> Option<Self> {
        Self::set(launch, &["-icrnl", "-echo"])
    }

    /// Puts the mode aside and sets `mode` (`stty` arguments), or `None`
    /// when `stty` cannot.
    fn set(launch: &Launch, mode: &[&str]) -> Option<Self> {
        let output = launch
            .build_child(Purpose::Stty)
            .arg("-g")
            .stdin(Stdio::inherit())
            .stderr(Stdio::null())
            .output()
            .ok()
            .filter(|output| output.status.success())?;
        let saved = String::from_utf8(output.stdout).ok()?;
        let mut restore = launch.build_child(Purpose::Stty);
        restore.arg(saved.trim());
        let set = launch.build_child(Purpose::Stty).args(mode).status();
        set.is_ok_and(|status| status.success())
            .then_some(Self { restore })
    }
}

impl Drop for TypeAhead {
    fn drop(&mut self) {
        self.restore.status().ok();
    }
}

/// Asks on the terminal for `secret`, without echo, and returns the
/// answer; `None` when the user pressed Ctrl+C or, on unix, a signal that
/// ends the launcher came while it waited ([`stop::heard`]). The terminal
/// reads byte by byte with its signals off, so Ctrl+C arrives as a byte,
/// and the mode is given back, echo included, whatever the answer. After a
/// signal it writes nothing more: the terminal may be closed or paused, and
/// the launcher's closing output is bounded ([`stop::bounded`]).
fn ask_secret(launch: &Launch, secret: &DescribedSecret) -> Result<Option<String>> {
    let mut stderr = std::io::stderr();
    write!(stderr, "{} ({}): ", secret.help, secret.name)?;
    stderr.flush()?;
    #[cfg(unix)]
    let (watch, mut input) = (stop::Watch::start(), stop::Stdin);
    #[cfg(not(unix))]
    let mut input = std::io::stdin().lock();
    let mode = TypeAhead::set(launch, &["-echo", "-icanon", "-isig"]);
    let answer = read_secret(&mut input);
    drop(mode);
    #[cfg(unix)]
    drop(watch);
    if stop::heard().is_some() {
        return Ok(None);
    }
    writeln!(stderr)?;
    Ok(answer?.map(|bytes| String::from_utf8_lossy(&bytes).into_owned()))
}

/// Reads a line typed without the terminal's line editing: Enter (or the
/// input's end) ends it, Backspace erases the last character, and Ctrl+C
/// gives `None`.
fn read_secret(input: &mut impl Read) -> std::io::Result<Option<Vec<u8>>> {
    let mut answer = Vec::new();
    let mut byte = [0_u8];
    loop {
        if input.read(&mut byte)? == 0 {
            return Ok(Some(answer));
        }
        match byte {
            [b'\r' | b'\n'] => return Ok(Some(answer)),
            [0x03] => return Ok(None),
            [0x7f | 0x08] => {
                // A whole UTF-8 character: its continuation bytes, then its
                // first.
                while answer.pop().is_some_and(|last| last & 0xc0 == 0x80) {}
            }
            [typed] => answer.push(typed),
        }
    }
}

/// Builds before every start, staging for the launcher's `session`, its
/// output as `output` says; cargo does no work when nothing changed. A
/// launcher that has claimed no session stages nothing and leaves the
/// build staged for any launcher as it is: [`stage_built`] stages its
/// build once it has one. With no good build yet, the build is staged even
/// if it was rejected before, so each start retries it. A build that
/// failed with an older binary at hand is returned, for that binary to
/// start with, unless the run is `print`'s (`-p`), whose caller asked for
/// this build's answer. Settings that name no build
/// ([`FailedAt::Settings`]) refuse the start too, since that binary was
/// built from other settings.
/// Outcome of [`rebuild`]: either the built artifact path (a compiled binary
/// or a prebuilt wrapper script) or a non-fatal build failure when an older
/// build can start.
enum Rebuilt {
    Built(PathBuf),
    Failed(BuildFailure),
}

fn rebuild(
    launch: &Launch,
    session: Option<&SessionId>,
    output: BuildOutput,
    print: bool,
) -> Result<Rebuilt> {
    let home = &launch.home();
    let first_run = first_run(home);
    let header = if first_run {
        "Building the rig agent (first run)…"
    } else {
        "Building the rig agent…"
    };
    let (staged, staging) = match session {
        Some(session) => (home.staged_for(session), startup_staging(first_run)),
        None => (home.staged(), Staging::Never),
    };
    match build::compile(launch, &staged, staging, output, Some(header)) {
        Ok(artifact) => {
            if session.is_some() {
                say_passed_over(home, &artifact, &staged);
            }
            Ok(Rebuilt::Built(artifact))
        }
        Err(failure) if failure.at == FailedAt::Settings => Err(failure.reason.into()),
        Err(failure) if first_run || print => Err(failure.told(output).into()),
        Err(failure) => {
            let told = failure.told(output);
            eprintln!("error: building the agent failed; starting the previous build: {told}");
            Ok(Rebuilt::Failed(failure))
        }
    }
}

/// Whether `home` has no build to start yet.
fn first_run(home: &Home) -> bool {
    !home.staged().exists() && !home.good().exists()
}

/// How a start stages its build: only one not known already, unless no
/// build can start yet (`first_run`).
fn startup_staging(first_run: bool) -> Staging {
    if first_run {
        Staging::Always
    } else {
        Staging::OnlyNew
    }
}

/// Says that the last build is passed over ([`build::passed_over`]) for the
/// previous one, when `staged` does not replace it.
fn say_passed_over(home: &Home, artifact: &Path, staged: &Path) {
    match build::passed_over(home, artifact, staged) {
        Ok(true) => eprintln!(
            "The new build stopped during startup before, so the previous build is \
             running; `rig build` tries it again."
        ),
        Ok(false) => {}
        Err(why) => eprintln!("warning: which build runs is not known: {why}"),
    }
}

/// Stages `artifact` from a [`rebuild`] without a session made, for `session`,
/// as that rebuild would have with it. Call it holding the same
/// [`locks::hold_build_lock`] as the rebuild.
///
/// # Errors
///
/// When a build's stamp cannot be read or the build cannot be copied.
fn stage_built(launch: &Launch, artifact: &Path, session: &SessionId) -> Result<()> {
    let home = &launch.home();
    let staged = home.staged_for(session);
    build::stage(launch, artifact, &staged, startup_staging(first_run(home)))?;
    say_passed_over(home, artifact, &staged);
    Ok(())
}

/// The builds a launcher holds for its session: the one it starts, and
/// the one it rolls back to when that one is a trial that stops during
/// startup.
struct Running {
    current: BuildRef,
    previous: Option<BuildRef>,
}

/// A build a launcher holds from the moment it selects it until it lets it
/// go: a file of its own in its run directory ([`locks::builds`]), which
/// no other launcher claims or replaces, so the build whose description
/// the launcher read its command line and secrets against is the one it
/// starts, and starts again. Dropping it removes the file; an agent
/// started from it keeps running.
struct BuildRef {
    executable: PathBuf,
    /// What its plugins add to the command line.
    description: AgentDescription,
    role: Role,
}

/// What a [`BuildRef`]'s start decides about the build.
enum Role {
    /// A staged build on trial until it is ready. It then becomes the good
    /// build, if the good build is still the one whose stamp is `good`
    /// (`None` for no good build) as when the trial was selected: another
    /// launcher's build that became good meanwhile stays good.
    Trial { good: Option<String> },
    /// A build that started up before.
    Proven,
    /// The safe build ([`build::safe`]): only a build staged for its own
    /// session, as its `/reload` stages, replaces it.
    Safe,
}

impl BuildRef {
    /// Holds the build at `executable`, which this launcher alone names,
    /// reading its description ([`build::described`]); a build that cannot
    /// say adds nothing.
    fn new(launch: &Launch, executable: PathBuf, role: Role) -> Self {
        let description = description(launch, &executable);
        Self {
            executable,
            description,
            role,
        }
    }

    fn is_trial(&self) -> bool {
        matches!(self.role, Role::Trial { .. })
    }

    fn is_safe(&self) -> bool {
        matches!(self.role, Role::Safe)
    }
}

impl Drop for BuildRef {
    fn drop(&mut self) {
        fs::remove_file(&self.executable).ok();
    }
}

/// What the plugins of the build at `executable` add to the command line
/// ([`build::described`]); a build that cannot say is warned of on stderr
/// and adds nothing.
fn description(launch: &Launch, executable: &Path) -> AgentDescription {
    build::described(launch, executable).unwrap_or_else(|failure| {
        eprintln!("warning: the agent build does not say what its plugins add: {failure}");
        AgentDescription::default()
    })
}

/// Whether the staged path `staged` is a build to start: a file that
/// starts a program ([`starts_a_program`]). `None` when nothing is there.
///
/// # Errors
///
/// When the path cannot be looked at or read, naming it.
fn staged_build(staged: &Path) -> std::io::Result<Option<bool>> {
    match fs::optional(fs::metadata(staged))? {
        None => Ok(None),
        Some(metadata) if metadata.is_file() => starts_a_program(staged).map(Some),
        Some(_) => Ok(Some(false)),
    }
}

/// What the build [`select`] starts for a launcher that has claimed no
/// session adds to the command line, once it claims one. After a
/// [`rebuild`] that produced `built`, that is the last build, which
/// [`stage_built`] then stages or finds staged or good already, unless it
/// was rejected for stopping at startup and is not the build staged for
/// any launcher: the good build then. After one that failed, it is the
/// build staged for any launcher, else the good build. Each is read where
/// it is and nothing is staged or claimed, so the staged build stays for
/// the launcher that claims a session. Call it holding
/// [`locks::hold_build_lock`], so [`select`] then finds that build.
///
/// # Errors
///
/// When no such build exists, or a build cannot be looked at.
fn candidate(launch: &Launch, built: Option<&Path>) -> Result<AgentDescription> {
    let home = &launch.home();
    let staged = home.staged();
    let good = home.good();
    if let Some(artifact) = built {
        let last = Some(build::stamp(artifact)?);
        let rejected = fs::read_to_string(home.rejected()).ok() == last;
        if first_run(home) || !rejected || build::stamp_if_any(&staged)? == last {
            return Ok(description(launch, artifact));
        }
    } else if matches!(staged_build(&staged), Ok(Some(true))) {
        return Ok(description(launch, &staged));
    }
    if fs::optional(fs::metadata(&good))?.is_none() {
        return Err("no agent build exists yet; run `rig build`".into());
    }
    Ok(description(launch, &good))
}

/// The builds the launcher of `session` holds in `run` for its next start:
/// a build staged for it or, unless `current` is the safe build, for any
/// launcher, claimed as a trial, rolling back to `current` or else the good
/// build; without one, `current`, else the good build. A staged path that
/// is no program ([`starts_a_program`]), or cannot be looked at or read, is
/// warned of and passed over. Call it holding [`locks::hold_build_lock`],
/// so the claims and the good build it reads are the ones it holds.
fn select(
    launch: &Launch,
    session: &SessionId,
    run: &RunDir,
    current: Option<BuildRef>,
) -> Result<Running> {
    let home = &launch.home();
    let good = build::stamp_if_any(&home.good())?;
    let held_before = match current {
        Some(current) => Some(current),
        None => hold_good(launch, run)?,
    };
    let shared = !held_before.as_ref().is_some_and(BuildRef::is_safe);
    let shared = shared.then(|| home.staged());
    for staged in std::iter::once(home.staged_for(session)).chain(shared) {
        match staged_build(&staged) {
            Ok(None) => continue,
            Ok(Some(true)) => {}
            Ok(Some(false)) => {
                eprintln!(
                    "warning: {} is not a build, so it is not started",
                    staged.display()
                );
                continue;
            }
            Err(why) => {
                eprintln!("warning: a staged build is not started: {why}");
                continue;
            }
        }
        let held = held(run)?;
        // The rename claims the staged build for this launcher alone.
        if fs::optional(fs::rename(staged, &held))?.is_some() {
            let current = BuildRef::new(launch, held, Role::Trial { good });
            return Ok(Running {
                current,
                previous: held_before,
            });
        }
    }
    Ok(Running {
        current: held_before.ok_or("no agent build exists yet; run `rig build`")?,
        previous: None,
    })
}

/// How a program in this platform's object format starts.
#[cfg(target_vendor = "apple")]
const OBJECT_MAGIC: &[&[u8]] = &[
    b"\xcf\xfa\xed\xfe",
    b"\xce\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe",
    b"\xca\xfe\xba\xbf",
];
#[cfg(windows)]
const OBJECT_MAGIC: &[&[u8]] = &[b"MZ"];
#[cfg(not(any(target_vendor = "apple", windows)))]
const OBJECT_MAGIC: &[&[u8]] = &[b"\x7fELF"];

/// Whether the file at `path` starts as a script (`#!`) or as a program in
/// this platform's object format. Any other file is no build: spawning it
/// hands it to `/bin/sh` on macOS, and in a describing start everywhere,
/// instead of failing.
///
/// # Errors
///
/// When the file cannot be opened or read, naming it.
fn starts_a_program(path: &Path) -> std::io::Result<bool> {
    let mut head = Vec::new();
    fs::open(File::options().read(true), path)?
        .take(4)
        .read_to_end(&mut head)
        .map_err(fs::named("read", path))?;
    Ok(head.starts_with(b"#!") || OBJECT_MAGIC.iter().any(|magic| head.starts_with(magic)))
}

/// The good build, held in `run`; `None` when there is none.
fn hold_good(launch: &Launch, run: &RunDir) -> Result<Option<BuildRef>> {
    let held = held(run)?;
    let good = launch.home().good();
    Ok(
        fs::optional(build::hold(&good, &held))?
            .map(|()| BuildRef::new(launch, held, Role::Proven)),
    )
}

/// The builds a safe start of `session` holds in `run`, past
/// [`build::compile_safe`]: [`select_safe`]. After a reload re-executed
/// from safe mode (`reloaded`) it first builds the user's plugins into the
/// build staged for `session`, as that reload's `rig build` did before
/// this launcher's sweep removed it, so the reload's build starts as a
/// trial that rolls back to the safe build. That build's failure is said
/// on stderr as `output` says and returned; the safe build then runs.
fn start_safe(
    launch: &Launch,
    session: &SessionId,
    run: &RunDir,
    reloaded: bool,
    output: BuildOutput,
) -> Result<(Option<BuildFailure>, Running)> {
    let staged = launch.home().staged_for(session);
    let failure = reloaded
        .then(|| build::compile(launch, &staged, Staging::Always, output, None).err())
        .flatten();
    if let Some(failure) = &failure {
        let told = failure.told(output);
        eprintln!("error: building the agent failed; starting the safe build: {told}");
    }
    Ok((failure, select_safe(launch, session, run)?))
}

/// [`select`] for a safe start of `session`: the safe build
/// ([`build::safe`]), held in `run`, or a build staged for `session` as a
/// trial rolling back to it.
fn select_safe(launch: &Launch, session: &SessionId, run: &RunDir) -> Result<Running> {
    let held = held(run)?;
    build::hold(&build::safe(&launch.home()), &held)?;
    let safe = BuildRef::new(launch, held, Role::Safe);
    select(launch, session, run, Some(safe))
}

/// A path in `run` for a build to hold, which no other build of this
/// launcher has.
fn held(run: &RunDir) -> Result<PathBuf> {
    static HELD: AtomicU32 = AtomicU32::new(0);
    let builds = locks::builds(run);
    fs::create_dir_all(&builds)?;
    Ok(builds.join(HELD.fetch_add(1, Ordering::Relaxed).to_string()))
}

/// Makes `build`, a trial that is ready, the good build as its
/// [`Role::Trial`] says, when the build lock is free. Returns whether it
/// was done; once done, the build is [`Role::Proven`].
fn promote(home: &Home, build: &mut BuildRef) -> Result<bool> {
    let Some(_lock) = locks::try_build_lock(home)? else {
        return Ok(false);
    };
    let Role::Trial { good } = &build.role else {
        return Ok(true);
    };
    // It stays a trial until the rename is done, so a failed one is retried.
    if build::stamp_if_any(&home.good())? == *good {
        let temporary = home.bin().join("good.tmp");
        fs::optional(fs::remove_file(&temporary))?;
        build::hold(&build.executable, &temporary)?;
        fs::rename(&temporary, home.good())?;
        super::prebuilt::prune_agents(home);
    }
    build.role = Role::Proven;
    Ok(true)
}

#[cfg(test)]
mod tests;
