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

use std::error::Error;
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
    SIGNAL_EXIT_CODE, SessionDir, SessionId, SessionLock, Stamp, StartReason, TERMINAL_OPTION,
    UsageError, UsageKind, WINDOW_FLAG, secret_variable,
};

use super::build::{self, BuildFailure, BuildOutput, FailedAt, Staging};
use super::update;
use super::{LONG_VERSION, locks};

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
pub fn safe_flag<S: AsRef<str>>(mut args: Vec<S>) -> (bool, Vec<S>) {
    let safe = args.first().is_some_and(|first| first.as_ref() == "--safe");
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
pub fn run(
    mut launch: Launch,
    args: &[impl AsRef<str>],
    safe: bool,
) -> Result<ExitCode, Box<dyn Error>> {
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
    let output = build_output(print || !terminal);
    let asked = last.resume(args);
    let (start, mut asked) = match start_of(home, asked.as_deref()) {
        Ok(start) => (start, asked),
        Err(_) => (Start::New, None),
    };
    let (run, (mut claimed, mut notice), failure, running) = {
        let _typing = (output == BuildOutput::Live)
            .then(|| TypeAhead::hold(&launch))
            .flatten();
        let _lock = locks::hold_build_lock(home, output)?;
        // Sweep before claiming, including a dead launcher's session builds.
        locks::sweep(home);
        let run = locks::hold_run(home)?;
        let here = launch.here.as_deref();
        let resumes = matches!(start, Start::Resume(_));
        let tentative = match claim(home, start, here) {
            Ok(pair) => Some(pair),
            // Only the new build can confirm the old one's reading of -r.
            Err(_) if resumes => None,
            Err(failure) => return Err(failure),
        };
        let reloaded = safe && launch.carry.reason == Some(StartReason::Reloaded);
        let compile_safe = || build::compile_safe(&launch, output).map_err(|why| why.told(output));
        let failure = if safe {
            // A safe reload has --resume first and needs no build to read it.
            if !reloaded {
                compile_safe()?;
            }
            None
        } else {
            let session = tentative.as_ref().map(|(claimed, _)| &claimed.id);
            rebuild(&launch, session, output, print)?
        };
        let (claimed, notice) = if let Some(pair) = tentative {
            pair
        } else {
            // Read in place. A refused resume must not consume a staged build.
            let report = if reloaded {
                AgentDescription::default()
            } else if safe {
                description(&launch, &build::safe(home))
            } else {
                candidate(&launch, failure.is_none())?
            };
            asked = report.resume(args);
            let start = match start_of(home, asked.as_deref()) {
                Ok(start) => start,
                Err(why) => return Ok(refused(why)),
            };
            let (claimed, notice) = claim(home, start, here)?;
            if !safe && failure.is_none() {
                stage_built(&launch, &claimed.id)?;
            }
            (claimed, notice)
        };
        let session = &claimed.id;
        let (failure, running) = if safe {
            if reloaded {
                compile_safe()?;
            }
            start_safe(&launch, session, run.dir(), reloaded, output)?
        } else {
            (failure, select(&launch, session, run.dir(), None)?)
        };
        (run, (claimed, notice), failure, running)
    };
    #[cfg(unix)]
    let running = if launch
        .args
        .first()
        .is_some_and(|arg| arg == crate::node::UNATTENDED)
        && args.iter().any(|arg| arg.as_ref() == "--window")
    {
        // A replacement launcher must select a compatible build before parsing its flags.
        let mut running = running;
        running.require_window(&mut launch.carry)?;
        running
    } else {
        running
    };
    let report = &running.current.description;
    let resume = report.resume(args);
    if resume != asked {
        let start = match start_of(home, resume.as_deref()) {
            Ok(start) => start,
            Err(why) => return Ok(refused(why)),
        };
        let _lock = locks::hold_build_lock(home, output)?;
        (claimed, notice) = claim(home, start, launch.here.as_deref())?;
    }
    // Only a re-exec overrides the claim's notice. Session and warnings
    // are replaced at each start, and the build failure below.
    if launch.carry.reason.is_none() {
        launch.carry.notice = notice;
    }
    let failed = failure
        .as_ref()
        .map(|why| format!("Building the agent failed, so the previous build is running: {why}"));
    let safe_mode = running.current.is_safe().then(|| SAFE_NOTICE.to_owned());
    launch.carry.notice = [launch.carry.notice.take(), failed, safe_mode]
        .into_iter()
        .flatten()
        .reduce(|a, b| a + "\n" + &b);
    launch.carry.build_failure = failure.map(|why| why.details());
    let mut invocation = match report.invocation(args) {
        Ok(invocation) => invocation,
        Err(why) => {
            drop(claimed);
            eprintln!("rig: {why}");
            return Ok(ExitCode::from(REFUSED_EXIT_CODE));
        }
    };
    let seat = Seat {
        terminal,
        display: cfg!(target_os = "macos") || launch.display.is_some(),
        keeps_terminal: report.keeps_terminal(args),
    };
    let window = match window(report, &invocation, seat)
        .and_then(|choice| reachable(choice, || shows_windows(&launch)))
    {
        Ok(window) => window,
        Err(why) => {
            drop(claimed);
            return Ok(refused(why));
        }
    };
    if window == Window::Chosen {
        invocation.flags.push((WINDOW_FLAG.to_owned(), None));
    }
    let command = invocation
        .command
        .as_deref()
        .and_then(|command| report.command(command));
    // A window is a view with or without a terminal.
    let headless = window == Window::No
        && (invocation.is_headless()
            || !terminal
            || command.is_some_and(|command| !command.terminal));
    #[cfg(unix)]
    if !headless
        && !safe
        && invocation.command.is_none()
        && !invocation.has_flag("json")
        && crate::node::enabled(home)?
    {
        crate::node::ensure(&launch)?;
    }
    let mut ended = run_agent(launch, run.dir(), invocation, headless, claimed, running)?;
    ended.screen.close(ended.said);
    // The run's own cleanup, before the signal ends the launcher.
    drop(run);
    stop::end_as_heard();
    match ended.reexec {
        Some(mut next) => {
            seat.keep_preference(&mut next.args);
            update::reexec(&next)
        }
        None => Ok(ended.code),
    }
}

/// Where the launcher runs, for [`window`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Seat {
    /// Whether stdin is a terminal.
    terminal: bool,
    /// Whether the environment names a graphical display. A Mac needs no name for its own.
    display: bool,
    /// Whether the command line holds [`TERMINAL_OPTION`].
    keeps_terminal: bool,
}

impl Seat {
    /// Agent arguments omit launcher options. Restore the explicit opt-out
    /// on replacement, keeping `--safe` first when present.
    fn keep_preference(self, args: &mut Vec<OsString>) {
        if self.keeps_terminal {
            let at = usize::from(args.first().is_some_and(|arg| arg == "--safe"));
            #[cfg(unix)]
            let at = at
                + usize::from(
                    args.get(at)
                        .is_some_and(|arg| arg == crate::node::UNATTENDED),
                );
            args.insert(at, TERMINAL_OPTION.into());
        }
    }
}

/// Whether a run's view shows in a window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Window {
    /// The run is the terminal's, or has no view.
    No,
    /// The command line asks for it with `--window`.
    Asked,
    /// The launcher chose it, and adds `--window` for the agent.
    Chosen,
}

/// Whether the run of `invocation` on a build reporting `report` shows its
/// view in a window. `--window` asks for one, with or without a terminal,
/// and is refused with what a window cannot go with: [`TERMINAL_OPTION`],
/// `-p`, `--json`, a command, or no display to open on. Without it, the
/// launcher chooses the window only for a bare `rig` on an interactive
/// terminal of a graphical desktop whose build has the window view: no
/// prompt, command or plugin option (one may choose another front, which
/// the report does not tell), so a pipe, a script and a build without the
/// view run as they always did.
///
/// # Errors
///
/// Why `--window` cannot be followed, to refuse the command line with.
fn window(
    report: &AgentDescription,
    invocation: &Invocation,
    seat: Seat,
) -> Result<Window, UsageError> {
    let option = format!("--{WINDOW_FLAG}");
    if !invocation.has_flag(WINDOW_FLAG) {
        let bare = invocation.print.is_none()
            && invocation.command.is_none()
            && invocation.flags.is_empty();
        let chosen =
            bare && !seat.keeps_terminal && seat.terminal && seat.display && report.offers_window();
        return Ok(if chosen { Window::Chosen } else { Window::No });
    }
    let other = if seat.keeps_terminal {
        Some(TERMINAL_OPTION.to_owned())
    } else if invocation.print.is_some() {
        Some("-p".to_owned())
    } else if invocation.has_flag("json") {
        Some("--json".to_owned())
    } else {
        (invocation.command.as_ref()).map(|command| format!("the command `{command}`"))
    };
    if let Some(other) = other {
        return Err(UsageKind::Conflict.error(format!(
            "{option} opens the view in a window, which {other} does not show; give one"
        )));
    }
    if !seat.display {
        let way = if seat.terminal {
            format!("`rig {TERMINAL_OPTION}` runs in this terminal")
        } else {
            "start rig from a terminal, or from a graphical session".to_owned()
        };
        return Err(UsageKind::Unavailable.error(format!(
            "{option} needs a graphical display, and neither WAYLAND_DISPLAY nor DISPLAY is \
                 set; {way}"
        )));
    }
    Ok(Window::Asked)
}

/// A terminal-only trial can fall back to the TTY without changing the
/// original invocation that a rollback to the window build needs.
fn build_args(invocation: &Invocation, report: &AgentDescription, terminal: bool) -> Vec<OsString> {
    if terminal && invocation.has_flag(WINDOW_FLAG) && !report.offers_window() {
        let mut fallback = invocation.clone();
        fallback.flags.retain(|(name, _)| name != WINDOW_FLAG);
        fallback.to_args()
    } else {
        invocation.to_args()
    }
}

/// Asks whether the desktop `shows` windows only for a run that would open
/// one. A stale desktop environment must not take a bare terminal run down
/// with winit.
fn reachable(choice: Window, shows: impl FnOnce() -> bool) -> Result<Window, UsageError> {
    if choice == Window::No || shows() {
        return Ok(choice);
    }
    let why = if cfg!(target_os = "macos") {
        "--window opens on the Mac's own screen, and this run is not at it, as over SSH. Run \
         `rig --terminal` on a terminal."
    } else {
        "--window cannot reach the graphical display. Check WAYLAND_DISPLAY, XDG_RUNTIME_DIR and DISPLAY, or run `rig --terminal` on a terminal."
    };
    match choice {
        Window::Asked => Err(UsageKind::Unavailable.error(why)),
        _ => Ok(Window::No),
    }
}

/// Whether a window can open on the desktop this runs on.
#[cfg(not(target_os = "macos"))]
fn shows_windows(launch: &Launch) -> bool {
    launch.display.as_ref().is_none_or(display_available)
}

/// Whether a window can open on the desktop this runs on. A Mac's `DISPLAY` is of another one.
#[cfg(target_os = "macos")]
fn shows_windows(_: &Launch) -> bool {
    rig_harness_protocol::launch::at_screen()
}

#[cfg(target_os = "linux")]
fn display_available(display: &rig_harness_protocol::launch::Display) -> bool {
    use rig_harness_protocol::launch::Display;
    use socket2::{Domain, SockAddr, Socket, Type};
    use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr, TcpStream};

    let local = |path: &Path| {
        SockAddr::unix(path)
            .and_then(|address| {
                let socket = Socket::new(Domain::UNIX, Type::STREAM, None)?;
                socket.set_nonblocking(true)?;
                socket.connect(&address)
            })
            .is_ok()
    };
    match display {
        Display::Wayland(path) => path.is_absolute() && local(path),
        Display::X11(name) => {
            let Some((host, screen)) = name.rsplit_once(':') else {
                return false;
            };
            let number = screen.split_once('.').map_or(screen, |(number, _)| number);
            let Ok(number) = number.parse::<u16>() else {
                return false;
            };
            match host {
                "" | "unix" => {
                    let path = format!("/tmp/.X11-unix/X{number}");
                    local(Path::new(&format!("\0{path}"))) || local(Path::new(&path))
                }
                "localhost" | "127.0.0.1" | "[::1]" => {
                    let Some(port) = 6000u16.checked_add(number) else {
                        return false;
                    };
                    let listening = |ip| {
                        TcpStream::connect_timeout(
                            &SocketAddr::new(ip, port),
                            Duration::from_millis(100),
                        )
                        .is_ok()
                    };
                    (host != "[::1]" && listening(Ipv4Addr::LOCALHOST.into()))
                        || (host != "127.0.0.1" && listening(Ipv6Addr::LOCALHOST.into()))
                }
                // Never make an extra connection to a remote X server.
                _ => true,
            }
        }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn display_available(_: &rig_harness_protocol::launch::Display) -> bool {
    false
}

fn build_output(headless: bool) -> BuildOutput {
    if headless {
        BuildOutput::LogOnly
    } else {
        BuildOutput::Live
    }
}

/// The session `--resume` names, by id or name ([`Home::find`]), or a new
/// one without it.
fn start_of(home: &Home, resume: Option<&str>) -> std::io::Result<Start> {
    resume.map_or(Ok(Start::New), |session| {
        home.find(session).map(Start::Resume)
    })
}

/// Says why the command line is refused, and returns its exit code.
pub fn refused(why: impl std::fmt::Display) -> ExitCode {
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
/// A window lasts while the build that runs has the window view: on a
/// terminal, a build without it shows the view there.
fn run_agent(
    mut launch: Launch,
    run: &RunDir,
    mut invocation: Invocation,
    headless: bool,
    mut claimed: Claimed,
    mut running: Running,
) -> Result<Ended, Box<dyn Error>> {
    let home = &launch.home();
    let installed = Stamp::of(&launch.launcher)?;
    let mut screen = Screen::new(&launch);
    let mut kept_screen = false;
    // Reload keeps the original mode even when the staged build declares
    // other fronts. Only a prompt already answered leaves the argument list.
    let mode = match (headless, invocation.command.is_some()) {
        (false, _) => Mode::View,
        (true, false) => Mode::Prompt,
        (true, true) => Mode::Command,
    };
    #[cfg(unix)]
    let unattended = launch
        .args
        .first()
        .is_some_and(|arg| arg == crate::node::UNATTENDED);
    #[cfg(unix)]
    let mut needs_input = unattended && !invocation.has_flag(WINDOW_FLAG);
    'start: loop {
        #[cfg(unix)]
        if unattended && invocation.has_flag(WINDOW_FLAG) {
            running.require_window(&mut launch.carry)?;
        }
        let args = build_args(&invocation, &running.current.description, launch.terminal);
        // The launch keeps answers across restarts, including a re-exec.
        // A headless command can still have someone at the terminal.
        if launch.terminal {
            for secret in &running.current.description.secrets {
                let variable = OsString::from(secret_variable(&secret.name));
                if launch.secrets.contains_key(&variable) {
                    continue;
                }
                #[cfg(unix)]
                if unattended {
                    let missing = format!("missing {}", variable.to_string_lossy());
                    if launch.carry.reason == Some(StartReason::Reloaded)
                        && let Some(old) = running.previous.take()
                    {
                        launch.carry.notice = Some(format!(
                            "Reload refused: {missing}. Still running the previous build."
                        ));
                        running.current = old;
                        continue 'start;
                    }
                    return Err(missing.into());
                }
                let Some(answer) = ask_secret(&launch, secret)? else {
                    drop(claimed);
                    let code = ExitCode::from(SIGNAL_EXIT_CODE);
                    return Ok(Ended {
                        code,
                        screen,
                        said: None,
                        reexec: None,
                    });
                };
                launch.secrets.insert(variable, answer.into());
            }
        }
        run.clear_messages()?;
        // Only the first start of a claim runs elsewhere than it was.
        launch.carry.warnings.clear();
        launch.carry.warnings.extend(claimed.moved.iter().cloned());
        launch.carry.session = Some(claimed.id.clone());
        let reason = *launch.carry.reason.get_or_insert(claimed.reason);
        let mut command = launch.agent(&Agent {
            program: &running.current.executable,
            args: &args,
            dir: claimed.directory.as_deref(),
            run,
            version: LONG_VERSION,
            launcher: Some(installed),
        });
        if !running.current.is_safe() {
            build::select_plugins(&launch, &mut command)?;
        }
        let source = super::project::RigSource::detect(launch.source.as_deref());
        if source
            .and_then(|source| source.check(super::COMMIT))
            .is_err()
        {
            command.env(rig_harness_protocol::env::BUILD_BLOCKED, "source");
        } else if !std::env::var_os("PATH").is_some_and(|path| {
            std::env::split_paths(&path).any(|dir| {
                dir.join(format!("cargo{}", std::env::consts::EXE_SUFFIX))
                    .is_file()
            })
        }) {
            command.env(rig_harness_protocol::env::BUILD_BLOCKED, "cargo");
        }
        #[cfg(unix)]
        if unattended && invocation.has_flag(WINDOW_FLAG) {
            let channel = std::os::fd::OwnedFd::from(crate::node::channel(&launch)?);
            command
                .stdin(std::process::Stdio::from(channel))
                .env(rig_harness_protocol::env::WINDOW_CONTROL, "1");
        } else if unattended {
            command.env(
                rig_harness_protocol::env::VIEW_CONTROL,
                crate::node::view_control(home)?,
            );
        }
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
        #[cfg(unix)]
        let fallback =
            needs_input && launch.carry.build_failure.is_some() && !running.current.is_trial();
        #[cfg(unix)]
        if fallback {
            eprintln!(
                "Using the previous build; input enabled without waiting for its ready mark."
            );
        }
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
        let mut exited = None;
        // When the launcher began to wait for the lock, and whether it said so.
        let mut waiting: Option<(std::time::Instant, bool)> = None;
        let (status, promoted) = loop {
            if exited.is_none() {
                watch.pass_on(&mut child);
                exited = child.try_wait()?;
                started = started || run.heard_ready();
                if exited.is_some() {
                    screen.took(run.took_screen());
                    run.clear_marks()?;
                }
                #[cfg(unix)]
                if needs_input && exited.is_none() && (fallback || started) {
                    needs_input = !crate::node::enable_input(home);
                }
            }
            let promoted = if started {
                promote(home, &mut running.current)
            } else {
                Ok(true)
            };
            if let Some(status) = exited {
                if !matches!(promoted, Ok(false)) || stop::heard().is_some() {
                    break (status, promoted);
                }
                let (since, said) =
                    waiting.get_or_insert_with(|| (std::time::Instant::now(), false));
                if !*said && since.elapsed() >= locks::QUIET_WAIT {
                    *said = true;
                    locks::say_waiting(home);
                }
            }
            std::thread::sleep(POLL);
        };
        // Once the watch is dropped, a signal no longer counts as heard: it
        // ends the launcher. So what was heard is final here.
        drop(watch);
        let left = Left {
            end: AgentEnd::read(run, status),
            ready: started,
            screen: screen.taken,
            heard: stop::heard().is_some(),
            replaced: Stamp::of(&launch.launcher).is_ok_and(|now| installed.replaced(&now)),
            saved: claimed.session.is_saved(),
        };
        // Persist a deferred working directory only once the agent actually
        // started or completed without refusing the run.
        let accepted = match left.end {
            AgentEnd::Refused(_) => false,
            AgentEnd::Quit | AgentEnd::Reload | AgentEnd::Switch(_) => true,
            AgentEnd::Signal | AgentEnd::Failed(_) => started,
        };
        if accepted {
            claimed.commit_working_directory()?;
        }
        let runs = Runs {
            mode,
            reason,
            kept_screen,
            back: launch.carry.left.take(),
            trial: running.current.is_trial(),
            previous: running.previous.is_some(),
        };
        let step = next(&runs, &left);
        // A reload that restarts under this launcher leaves the jobs
        // running, listed for the next build to take over. Best effort: a
        // list that cannot be read must not keep the terminal from being
        // put back.
        if !matches!(step, Step::Restart { reexec: false, .. }) {
            run.kill_left_groups().ok();
        }
        promoted?;
        let rejected = runs.rejected(&left);
        if rejected {
            build::reject(home, &running.current.executable)?;
        }
        let session = claimed.id.clone();
        let said = match step {
            Step::Restart { to, reexec } => {
                let notice;
                (claimed, notice) = match to {
                    Some(target) => switch(home, claimed, target)?,
                    None => (claimed, None),
                };
                let switched = claimed.id != session;
                launch.carry = Carry {
                    reason: Some(if switched {
                        claimed.reason
                    } else {
                        StartReason::Reloaded
                    }),
                    left: switched.then_some(session),
                    notice,
                    ..Carry::default()
                };
                if !reexec {
                    kept_screen = mode == Mode::View;
                    if mode == Mode::Prompt
                        && let Some(prompt) = &mut invocation.print
                        && !prompt.is_empty()
                    {
                        *prompt = String::new();
                    }
                    let Running { current, previous } = running;
                    let current = if rejected { previous } else { Some(current) };
                    let _lock = locks::hold_build_lock(home, build_output(mode != Mode::View))?;
                    running = select(&launch, &claimed.id, run, current)?;
                    continue;
                }
                // A replacement launcher resumes only a saved session and
                // keeps safe mode as the fallback for a reload.
                let resume = claimed
                    .session
                    .is_saved()
                    .then(|| ["--resume".into(), OsString::from(claimed.id.as_str())]);
                if let Some(here) = &claimed.directory {
                    launch.here = Some(AbsPath::new(here)?);
                }
                drop(claimed);
                let safe = running.current.is_safe().then(|| OsString::from("--safe"));
                #[cfg(unix)]
                let held = unattended.then(|| OsString::from(crate::node::UNATTENDED));
                #[cfg(not(unix))]
                let held = None;
                launch.args = safe
                    .into_iter()
                    .chain(held)
                    .chain(resume.into_iter().flatten())
                    .chain(args)
                    .collect();
                return Ok(Ended {
                    code: ExitCode::SUCCESS,
                    reexec: Some(launch),
                    screen,
                    said: None,
                });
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
                    launch.carry.reason = Some(claimed.reason);
                    continue;
                }
                otherwise
            }
            Step::End(closing) => closing,
            Step::RollBack => {
                // `next` rolls back only to a previous build.
                if let Some(previous) = running.previous.take() {
                    running.current = previous;
                }
                let message = rolled_back(status, &claimed.session.log());
                screen.restore();
                eprintln!("{message}");
                kept_screen = false;
                // Back on the safe build, the agent says it is safe mode again.
                launch.carry.notice = Some(if running.current.is_safe() {
                    format!("{message}\n{SAFE_NOTICE}")
                } else {
                    message
                });
                launch.carry.reason = Some(StartReason::Restarted);
                continue;
            }
        };
        let log = claimed.leave(run, &left.end);
        let refused = matches!(left.end, AgentEnd::Refused(_));
        let resume = (left.ready)
            .then(|| resume_command(home, &session, refused, running.current.is_safe()))
            .flatten();
        let restore = said.restore(left.screen);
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
        screen.taken = restore;
        return Ok(Ended {
            said,
            screen,
            code: ExitCode::from(left.end.launcher_code()),
            reexec: None,
        });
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

/// Which restarts the original invocation can follow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    View,
    Prompt,
    Command,
}

/// What the launcher knows of its runs of the session when an agent ends,
/// for [`next`].
#[derive(Clone, Debug, PartialEq)]
struct Runs {
    mode: Mode,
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
    /// Follow a reload or switch, using the replacement launcher on re-exec.
    Restart {
        to: Option<Start>,
        reexec: bool,
    },
    /// A refused switch goes back to `to` if that session can run.
    GoBack {
        to: SessionId,
        why: String,
        otherwise: Said,
    },
    /// Run again on the previous build after the trial stopped during startup.
    RollBack,
    End(Said),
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

impl Said {
    /// A silent end leaves the screen to the front that owned it.
    fn restore(self, taken: bool) -> bool {
        taken && self != Self::Nothing
    }
}

/// The step after an agent of `runs` ended as `left` says. A reload or
/// switch restarts the agent of a run with someone at the terminal, and a
/// headless run's reload when it answers a prompt, on a new launcher once
/// the launcher's file was replaced; a signal the launcher heard follows
/// neither. A refused first start after a switch goes back to the session
/// it left.
fn next(runs: &Runs, left: &Left) -> Step {
    if !left.heard {
        // Only this launcher knows to omit an already answered prompt.
        let reexec = left.replaced && runs.mode == Mode::View;
        match &left.end {
            AgentEnd::Reload if runs.mode != Mode::Command => {
                return Step::Restart { to: None, reexec };
            }
            AgentEnd::Switch(target) if runs.mode == Mode::View => {
                let to = target.clone().map_or(Start::New, Start::Resume);
                return Step::Restart {
                    to: Some(to),
                    reexec,
                };
            }
            _ => {}
        }
    }
    if runs.rejected(left) {
        if !runs.previous {
            return Step::End(Said::NoPrevious);
        }
        // A one-shot run has already written its answer.
        if runs.mode == Mode::View
            || (runs.mode == Mode::Prompt && runs.reason == StartReason::Reloaded)
        {
            return Step::RollBack;
        }
        return Step::End(Said::RolledBack);
    }
    if runs.mode != Mode::View {
        return Step::End(Said::Nothing);
    }
    if left.end == AgentEnd::Quit {
        return Step::End(if left.ready && left.saved {
            Said::Resume
        } else {
            Said::Nothing
        });
    }
    let otherwise = Said::Stopped {
        hidden: runs.kept_screen || left.screen,
    };
    match (&left.end, &runs.back) {
        (AgentEnd::Refused(why), Some(back)) if !left.heard => Step::GoBack {
            to: back.clone(),
            why: why.clone(),
            otherwise,
        },
        _ => Step::End(otherwise),
    }
}

/// Whether an agent's front took the terminal's screen since the launcher
/// last put it back. A view keeps it across a restart, so a later start
/// that never takes it may still need it put back. Dropped while taken,
/// as when an error ends the launcher's runs, it puts the terminal back.
#[derive(Debug)]
struct Screen {
    taken: bool,
    /// `stty sane` on the launcher's terminal, when it has one.
    sane: Option<Command>,
}

impl Screen {
    fn new(launch: &Launch) -> Self {
        Self {
            taken: false,
            sane: launch.terminal.then(|| {
                let mut stty = launch.build_child(Purpose::Stty);
                stty.arg("sane");
                stty
            }),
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
        if self.hand_over() {
            restore_terminal(self.sane.as_mut());
        }
    }

    /// After a signal a terminal or pipe nobody reads must not hold the launcher.
    fn close(&mut self, said: Option<String>) {
        let restore = self.hand_over();
        let mut sane = self.sane.take();
        let output = move || {
            if restore {
                restore_terminal(sane.as_mut());
            }
            if let Some(said) = said {
                eprintln!("{said}");
            }
        };
        match stop::heard() {
            None => output(),
            Some(_) => stop::bounded(output),
        }
    }

    /// Leaves the restore to the caller, and returns whether the screen was taken.
    fn hand_over(&mut self) -> bool {
        std::mem::take(&mut self.taken)
    }
}

impl Drop for Screen {
    fn drop(&mut self) {
        if self.taken {
            self.close(None);
        }
    }
}

/// How the launcher's runs of a session ended: the exit code, what the
/// launcher says last, and whether it puts the terminal back first, after
/// a front that took its screen.
#[derive(Debug)]
struct Ended {
    code: ExitCode,
    said: Option<String>,
    screen: Screen,
    /// The launch of the new launcher to start once the session is let go
    /// ([`update::reexec`]).
    reexec: Option<Launch>,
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
            && home.find(name).is_ok_and(|found| found == *session)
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
fn switch(
    home: &Home,
    current: Claimed,
    target: Start,
) -> Result<(Claimed, Option<String>), Box<dyn Error>> {
    let _lock = locks::hold_build_lock(home, BuildOutput::Live)?;
    match claim(home, target, current.directory.as_deref()) {
        Ok((next, notice)) => {
            let staged = home.staged_for(&current.id);
            drop(current);
            fs::optional(fs::rename(staged, home.staged_for(&next.id)))?;
            Ok((next, notice))
        }
        Err(failure) => Ok((
            current,
            Some(format!("Could not switch sessions: {failure}.")),
        )),
    }
}

/// The session this launcher runs, held locked while it lives. Dropping
/// it discards an unsaved directory only when it has no conversation logs.
struct Claimed {
    session: SessionDir,
    id: SessionId,
    /// Why its first start starts it: `New` or `Resumed`.
    reason: StartReason,
    /// The directory the session runs in, when known and still there.
    directory: Option<PathBuf>,
    /// Working directory update deferred until the agent genuinely starts
    /// while the session lock is held.
    pending_directory: bool,
    /// Why it runs elsewhere than the directory it saved, which is gone.
    moved: Option<String>,
    /// Taken only by its drop, which gives the lock up.
    lock: Option<SessionLock>,
}

impl Claimed {
    /// Persists any deferred working directory update while this launcher
    /// holds the session lock. A session its agent removed meanwhile, as a
    /// plugin's command that keeps none does, is left removed.
    fn commit_working_directory(&mut self) -> Result<(), Box<dyn Error>> {
        if self.pending_directory
            && let (Some(directory), Some(lock)) = (&self.directory, &self.lock)
        {
            fs::optional(lock.set_working_directory(directory))?;
            self.pending_directory = false;
        }
        Ok(())
    }

    /// Before releasing the session, move a failed unsaved run's log
    /// where it survives cleanup. Refused agents already log there.
    fn leave(self, run: &RunDir, end: &AgentEnd) -> PathBuf {
        let session = &self.session;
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
        run.log()
    }
}

impl Drop for Claimed {
    fn drop(&mut self) {
        if let Some(lock) = self.lock.take() {
            lock.discard_unsaved().ok();
        }
    }
}

/// The session to run for `start` from the working directory `here`, held
/// locked, and the line the agent shows about it. Call it holding
/// [`locks::hold_build_lock`].
fn claim(
    home: &Home,
    start: Start,
    here: Option<&Path>,
) -> Result<(Claimed, Option<String>), Box<dyn Error>> {
    let (id, lock, reason) = match start {
        Start::Resume(id) => {
            let session = home.session(&id);
            let missing = || format!("session {id} has no saved conversation");
            if !session.is_saved() {
                return Err(missing().into());
            }
            let lock = fs::optional(session.hold_existing())?
                .ok_or_else(missing)?
                .ok_or_else(|| format!("session {id} is open in another rig"))?;
            if !session.is_saved() || session.is_deleting() {
                return Err(missing().into());
            }
            (id, lock, StartReason::Resumed)
        }
        Start::New => {
            let (id, lock) = home.claim_new_session()?;
            (id, lock, StartReason::New)
        }
    };
    let mut claimed = Claimed {
        session: lock.dir().clone(),
        id,
        reason,
        directory: None,
        pending_directory: false,
        moved: None,
        lock: Some(lock),
    };
    let saved = claimed.session.saved_directory()?;
    if saved.as_ref().is_some_and(|dir| dir.is_dir()) {
        claimed.directory = saved;
    } else if let Some(here) = here {
        claimed.directory = Some(here.to_path_buf());
        if reason == StartReason::New {
            if let Some(lock) = &claimed.lock {
                lock.set_working_directory(here)?;
            }
        } else {
            // A resumed session keeps its saved directory until the agent starts.
            claimed.pending_directory = true;
            claimed.moved = saved.map(|gone| {
                format!(
                    "The session's directory {} is gone, so it runs in {}.",
                    gone.display(),
                    here.display()
                )
            });
        }
    }
    let notice = (reason == StartReason::Resumed).then(|| "Resumed the session.".to_owned());
    Ok((claimed, notice))
}

/// Puts the terminal back after an agent that could not restore it: leaves
/// the alternate screen, mouse reports and, with `sane`, raw
/// mode.
fn restore_terminal(sane: Option<&mut Command>) {
    eprint!("\x1b[?1049l\x1b[?25h\x1b[?1006l\x1b[?1002l");
    if let Some(sane) = sane {
        sane.status().ok();
    }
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

/// Read plugin options against the build that will start in the holder.
#[cfg(unix)]
pub(crate) fn before_hold(launch: &Launch) -> Result<AgentDescription, Box<dyn Error>> {
    let home = launch.home();
    let output = build_output(!launch.terminal);
    let report = {
        let _typing = launch
            .terminal
            .then(|| TypeAhead::set(launch, &["-icrnl", "-echo", "quit", "undef"]));
        eprintln!("Building. Not yet in the background: keep this window open.");
        let lock = if launch.terminal {
            Some(locks::hold_build_lock(&home, output)?)
        } else {
            fs::create_dir_all(home.bin())?;
            locks::try_build_lock(&home)?
        };
        // A busy build must not prevent an unattended start being found and stopped.
        if lock.is_some() {
            let built = rebuild(launch, None, output, false)?.is_none();
            candidate(launch, built)?
        } else {
            last_report(&home).unwrap_or_default()
        }
    };
    Ok(report)
}

/// Ask only on the caller's terminal. The holder checks again without prompting.
#[cfg(unix)]
pub(crate) fn held_secrets(
    launch: &Launch,
    command: &mut Command,
    report: &AgentDescription,
) -> Result<bool, Box<dyn Error>> {
    for secret in &report.secrets {
        let variable = OsString::from(secret_variable(&secret.name));
        if !launch.secrets.contains_key(&variable) {
            if !launch.terminal {
                return Err(format!(
                    "missing {}; set it or start at a terminal",
                    variable.to_string_lossy()
                )
                .into());
            }
            // SAFETY: never interpret bytes typed during the build as a secret.
            unsafe {
                libc::tcflush(libc::STDIN_FILENO, libc::TCIFLUSH);
            }
            let Some(value) = ask_secret(launch, secret)? else {
                return Ok(false);
            };
            command.env(variable, value);
        }
    }
    Ok(true)
}

/// Asks on the terminal for `secret`, without echo, and returns the
/// answer; `None` when the user pressed Ctrl+C or, on unix, a signal that
/// ends the launcher came while it waited ([`stop::heard`]). The terminal
/// reads byte by byte with its signals off, so Ctrl+C arrives as a byte,
/// and the mode is given back, echo included, whatever the answer. After a
/// signal it writes nothing more: the terminal may be closed or paused, and
/// the launcher's closing output is bounded ([`stop::bounded`]).
pub(crate) fn ask_secret(
    launch: &Launch,
    secret: &DescribedSecret,
) -> Result<Option<String>, Box<dyn Error>> {
    #[cfg(unix)]
    let (watch, mut input) = (stop::Watch::start(), stop::Stdin);
    #[cfg(not(unix))]
    let mut input = std::io::stdin().lock();
    let mode = TypeAhead::set(launch, &["-echo", "-icanon", "-isig"]);
    let mut stderr = std::io::stderr();
    write!(stderr, "{} ({}): ", secret.help, secret.name)?;
    stderr.flush()?;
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
            [typed] => {
                answer.push(typed);
                if answer.ends_with(b"\x1b[200~") || answer.ends_with(b"\x1b[201~") {
                    answer.truncate(answer.len().saturating_sub(6));
                }
            }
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
fn rebuild(
    launch: &Launch,
    session: Option<&SessionId>,
    output: BuildOutput,
    print: bool,
) -> Result<Option<BuildFailure>, Box<dyn Error>> {
    let home = &launch.home();
    let first_run = first_run(home);
    let header = if first_run {
        "Building the rig agent (first run)…"
    } else {
        "Building the rig agent…"
    };
    let staged = session.map(|session| home.staged_for(session));
    let staging = staged
        .as_deref()
        .map_or(Staging::Never, |path| startup_staging(path, first_run));
    if cfg!(feature = "prebuilt-agent") {
        rig_harness_protocol::config::chosen(home)?;
        build::stage(launch, staging)?;
        return Ok(None);
    }
    match build::compile(launch, staging, output, Some(header)) {
        Ok(()) => {
            if let Some(staged) = staged {
                say_passed_over(home, &staged);
            }
            Ok(None)
        }
        Err(failure) if failure.at == FailedAt::Settings => Err(failure.reason.into()),
        Err(failure) if first_run || print => Err(failure.told(output).into()),
        Err(failure) => {
            let told = failure.told(output);
            eprintln!("error: building the agent failed; starting the previous build: {told}");
            Ok(Some(failure))
        }
    }
}

/// Whether `home` has no build to start yet.
fn first_run(home: &Home) -> bool {
    !home.staged().exists() && !home.good().exists()
}

/// How a start stages its build: only one not known already, unless no
/// build can start yet (`first_run`).
fn startup_staging(staged: &Path, first_run: bool) -> Staging<'_> {
    if first_run {
        Staging::Always(staged)
    } else {
        Staging::OnlyNew(staged)
    }
}

/// Says that the last build is passed over ([`build::passed_over`]) for the
/// previous one, when `staged` does not replace it.
fn say_passed_over(home: &Home, staged: &Path) {
    match build::passed_over(home, staged) {
        Ok(true) => eprintln!(
            "The new build stopped during startup before, so the previous build is \
             running; `rig build` tries it again."
        ),
        Ok(false) => {}
        Err(why) => eprintln!("warning: which build runs is not known: {why}"),
    }
}

/// Stages the build a [`rebuild`] without a session made, for `session`,
/// as that rebuild would have with it. Call it holding the same
/// [`locks::hold_build_lock`] as the rebuild.
///
/// # Errors
///
/// When a build's stamp cannot be read or the build cannot be copied.
fn stage_built(launch: &Launch, session: &SessionId) -> Result<(), Box<dyn Error>> {
    let home = &launch.home();
    let staged = home.staged_for(session);
    build::stage(launch, startup_staging(&staged, first_run(home)))?;
    say_passed_over(home, &staged);
    Ok(())
}

/// The builds a launcher holds for its session: the one it starts, and
/// the one it rolls back to when that one is a trial that stops during
/// startup.
struct Running {
    current: BuildRef,
    previous: Option<BuildRef>,
}

#[cfg(unix)]
const WINDOW_REQUIRED: &str = "this build cannot keep a window running; run `rig plugin enable rig_tui::WindowPlugin` and retry `rig --window`";

#[cfg(unix)]
fn supports_window(report: &AgentDescription) -> bool {
    report.resident_window && report.offers_window()
}

#[cfg(unix)]
impl Running {
    fn require_window(&mut self, carry: &mut Carry) -> Result<(), Box<dyn Error>> {
        while !supports_window(&self.current.description) {
            self.current = self.previous.take().ok_or(WINDOW_REQUIRED)?;
            carry.notice = Some(
                "The new build cannot keep a window running. Keeping the previous build.".into(),
            );
        }
        Ok(())
    }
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
/// [`rebuild`] that `built`, that is the last build, which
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
fn candidate(launch: &Launch, built: bool) -> Result<AgentDescription, Box<dyn Error>> {
    let home = &launch.home();
    let staged = home.staged();
    let good = home.good();
    if built {
        let artifact = build::artifact(home);
        let last = Some(build::stamp(&artifact)?);
        let rejected = fs::read_to_string(home.rejected()).ok() == last;
        if first_run(home) || !rejected || build::stamp_if_any(&staged)? == last {
            return Ok(description(launch, &artifact));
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
) -> Result<Running, Box<dyn Error>> {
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
fn hold_good(launch: &Launch, run: &RunDir) -> Result<Option<BuildRef>, Box<dyn Error>> {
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
) -> Result<(Option<BuildFailure>, Running), Box<dyn Error>> {
    let staged = launch.home().staged_for(session);
    let failure = reloaded
        .then(|| build::compile(launch, Staging::Always(&staged), output, None).err())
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
fn select_safe(
    launch: &Launch,
    session: &SessionId,
    run: &RunDir,
) -> Result<Running, Box<dyn Error>> {
    let held = held(run)?;
    build::hold(&build::safe(&launch.home()), &held)?;
    let safe = BuildRef::new(launch, held, Role::Safe);
    select(launch, session, run, Some(safe))
}

/// A path in `run` for a build to hold, which no other build of this
/// launcher has.
fn held(run: &RunDir) -> Result<PathBuf, Box<dyn Error>> {
    static HELD: AtomicU32 = AtomicU32::new(0);
    let builds = locks::builds(run);
    fs::create_dir_all(&builds)?;
    Ok(builds.join(HELD.fetch_add(1, Ordering::Relaxed).to_string()))
}

/// Makes `build`, a trial that is ready, the good build as its
/// [`Role::Trial`] says, when the build lock is free. Returns whether it
/// was done; once done, the build is [`Role::Proven`].
fn promote(home: &Home, build: &mut BuildRef) -> Result<bool, Box<dyn Error>> {
    let Role::Trial { good } = &build.role else {
        return Ok(true);
    };
    let Some(_lock) = locks::try_build_lock(home)? else {
        return Ok(false);
    };
    // It stays a trial until the rename is done, so a failed one is retried.
    if build::stamp_if_any(&home.good())? == *good {
        let temporary = home.bin().join("good.tmp");
        fs::optional(fs::remove_file(&temporary))?;
        build::hold(&build.executable, &temporary)?;
        fs::rename(&temporary, home.good())?;
    }
    build.role = Role::Proven;
    Ok(true)
}

#[cfg(test)]
mod tests;
