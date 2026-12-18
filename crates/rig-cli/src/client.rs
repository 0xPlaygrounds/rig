//! `rig client`: the graphical client, built and supervised apart from the
//! agent. It has a Cargo project, target directory, settings file and good
//! build of its own under `RIG_HOME/client`, so rebuilding it touches no
//! session, and rebuilding an agent does not touch it.
//!
//! The supervisor builds the client, pins the build it starts (a copy in
//! its run directory that no later build replaces) and waits for it. The
//! client talks to it through files in that directory, which it gets as
//! [`env::RUN`]:
//!
//! - `ready` ([`RunDir::say_ready`]): the client's workspace is usable.
//!   Until then the build is a trial: when it ends, or stays silent for
//!   [`READY_WAIT`] while there is a build to go back to, that build runs
//!   instead.
//! - [`RELOAD`]: the client asks for a new build of itself. The supervisor
//!   builds while the client runs and says how it goes in [`BUILD`]:
//!   `building`, then `failed`, a reason and the log's path, each on a line
//!   of its own, or `ready`.
//! - [`CUTOVER`]: the new build is pinned. The client writes its workspace
//!   to [`HANDOFF`] and exits; the new client is started with
//!   [`HANDOFF_ENV`] naming that file, and once it is ready the file is
//!   removed. A new client that never gets ready gives way to the previous
//!   one, started with the same file.
//!
//! The client gets no secret and no session. [`LAUNCHER_ENV`] names this
//! launcher, for the `rig mux` commands it runs.

use std::error::Error;
use std::ffi::OsString;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitCode, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use rig_harness_protocol::launch::{Agent, Carry, Launch, Purpose};
use rig_harness_protocol::{Home, RunDir, fs, is_free};

use super::project::RigSource;
use super::run::Signals;
use super::{COMMIT, LONG_VERSION, build};

mod generate;

use rig_harness_protocol::env::{CLIENT_HANDOFF as HANDOFF_ENV, MUX_LAUNCHER as LAUNCHER_ENV};

/// The client's request for a new build of itself.
const RELOAD: &str = "client-reload";

/// How the build the client asked for goes.
const BUILD: &str = "client-build";

/// The supervisor's word that the new build waits for the client to end.
const CUTOVER: &str = "client-cutover";

/// The workspace the ending client leaves for the next.
const HANDOFF: &str = "client-handoff";

/// How long a new client may take to say it is ready while there is a
/// build to go back to.
const READY_WAIT: Duration = Duration::from_secs(60);

/// How often the supervisor looks at the client and its files.
const POLL: Duration = Duration::from_millis(100);

/// The paths under `RIG_HOME/client`.
#[derive(Clone, Debug)]
struct Layout {
    root: PathBuf,
}

impl Layout {
    fn of(home: &Home) -> Self {
        Self {
            root: home.root().join("client"),
        }
    }

    /// The client's own settings, whose `[[plugins.extra]]` it is built with.
    fn settings(&self) -> PathBuf {
        self.root.join("settings.toml")
    }

    /// The generated Cargo project.
    fn project(&self) -> PathBuf {
        self.root.join("project")
    }

    /// cargo's target directory, the client's alone.
    fn target(&self) -> PathBuf {
        self.root.join("target")
    }

    /// What cargo builds.
    fn artifact(&self) -> PathBuf {
        let name = format!("{}{}", generate::PACKAGE, std::env::consts::EXE_SUFFIX);
        self.target().join("debug").join(name)
    }

    /// The output of the last build a client asked for.
    fn build_log(&self) -> PathBuf {
        self.root.join("build.log")
    }

    /// Held while a supervisor builds, so two builds never share cargo's
    /// output file.
    fn build_lock(&self) -> PathBuf {
        self.root.join("build.lock")
    }

    fn bin(&self) -> PathBuf {
        self.root.join("bin")
    }

    /// The last build whose client said it was ready.
    fn good(&self) -> PathBuf {
        self.bin().join("good")
    }

    /// The directory of every supervisor's run directory.
    fn runs(&self) -> PathBuf {
        self.root.join("run")
    }
}

/// Makes `dir` and its missing parents, this user's alone where the system
/// has modes.
fn make_private(dir: &Path) -> std::io::Result<()> {
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    fs::create_dir(&builder, dir)
}

/// Opens the lock file at `path`, making it.
fn lock_file(path: &Path) -> std::io::Result<File> {
    fs::open(
        File::options().write(true).create(true).truncate(false),
        path,
    )
}

/// This supervisor's run directory, held locked while it lives: the
/// builds it pinned and the files it and its client leave each other.
struct Run {
    dir: PathBuf,
    _lock: File,
    /// How many builds it pinned.
    pinned: u32,
}

impl Run {
    /// Makes and locks this process's run directory, after removing those
    /// of supervisors that are gone.
    fn hold(layout: &Layout) -> Result<Self, Box<dyn Error>> {
        make_private(&layout.runs())?;
        let own = std::process::id().to_string();
        for entry in fs::read_dir(layout.runs())?.flatten() {
            let dir = entry.path();
            let lock = dir.join("lock");
            // Without its lock file a directory may be one just made.
            if entry.file_name().to_str() != Some(&own) && lock.exists() && is_free(&lock) {
                clear(&dir);
            }
        }
        let dir = layout.runs().join(own);
        // What an earlier process of this id left is not this one's.
        fs::optional(fs::remove_dir_all(&dir))?;
        make_private(&dir)?;
        let lock = lock_file(&dir.join("lock"))?;
        lock.try_lock()?;
        Ok(Self {
            dir,
            _lock: lock,
            pinned: 0,
        })
    }

    /// Copies the build `from` into the run directory, keeping its
    /// modification time, so it carries its [`build::stamp`] and stays as
    /// it is whatever is built later.
    fn pin(&mut self, from: &Path) -> std::io::Result<PathBuf> {
        self.pinned += 1;
        let to = self.dir.join(format!("build-{}", self.pinned));
        copy_build(from, &to)?;
        Ok(to)
    }

    fn file(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }
}

impl Drop for Run {
    fn drop(&mut self) {
        clear(&self.dir);
    }
}

/// Removes a run directory, but a workspace no client restored: then only
/// what else it holds goes, and the directory stays with that file.
fn clear(dir: &Path) {
    if !dir.join(HANDOFF).exists() {
        fs::remove_dir_all(dir).ok();
        return;
    }
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        if entry.file_name().to_str() != Some(HANDOFF) {
            fs::remove_file(entry.path()).ok();
        }
    }
}

/// Copies the build `from` to `to`, keeping its modification time.
fn copy_build(from: &Path, to: &Path) -> std::io::Result<()> {
    fs::copy(from, to)?;
    let modified = fs::metadata(from)?
        .modified()
        .map_err(fs::named("look at", from))?;
    fs::open(File::options().write(true), to)?
        .set_modified(modified)
        .map_err(fs::named("set the time of", to))
}

/// Makes `build` the good build, unless it is already.
fn promote(layout: &Layout, build: &Path) -> std::io::Result<()> {
    // Only the generation still published by Cargo can become the
    // fallback. Never wait for another client's build on the exit path.
    let lock = lock_file(&layout.build_lock())?;
    match lock.try_lock() {
        Err(std::fs::TryLockError::WouldBlock) => return Ok(()),
        Err(std::fs::TryLockError::Error(why)) => return Err(why),
        Ok(()) => {}
    }
    let good = layout.good();
    let candidate = Some(build::stamp(build)?);
    if build::stamp_if_any(&layout.artifact())? != candidate
        || build::stamp_if_any(&good)? == candidate
    {
        return Ok(());
    }
    make_private(&layout.bin())?;
    let temporary = layout.bin().join("good.tmp");
    fs::optional(fs::remove_file(&temporary))?;
    copy_build(build, &temporary)?;
    fs::rename(&temporary, good)
}

/// The command that builds the client into [`Layout::artifact`]: `live`
/// with its output on this process's stderr, else in [`Layout::build_log`].
type MakeBuild<'a> = &'a dyn Fn(bool) -> Result<Command, Box<dyn Error>>;

/// Writes the client project from the client's settings and returns cargo
/// building it.
fn cargo_build(launch: &Launch, layout: &Layout, live: bool) -> Result<Command, Box<dyn Error>> {
    let source = RigSource::detect(launch.source.as_deref())?;
    source.check(COMMIT)?;
    let settings = layout.settings();
    let plugins = generate::extras(&settings)?;
    let project = layout.project();
    generate::write(&project, &layout.target(), &settings, &plugins, &source)?;
    let mut command = launch.build_child(Purpose::Cargo);
    command
        .current_dir(project)
        // The project's own `.cargo/config.toml` names the target directory.
        .env_remove("CARGO_TARGET_DIR")
        .args(["build", "--package", generate::PACKAGE])
        .stdin(Stdio::null())
        .stdout(Stdio::null());
    if live {
        command.stderr(Stdio::inherit());
    } else {
        let log = fs::open(
            File::options().write(true).create(true).truncate(true),
            layout.build_log(),
        )?;
        command.env("CARGO_TERM_COLOR", "never").stderr(log);
    }
    Ok(command)
}

/// A build that runs, holding [`Layout::build_lock`].
struct Building {
    cargo: Child,
    _lock: File,
}

/// Starts a build; `None` while another supervisor builds.
fn start_build(
    layout: &Layout,
    make: MakeBuild<'_>,
    live: bool,
) -> Result<Option<Building>, Box<dyn Error>> {
    let lock = lock_file(&layout.build_lock())?;
    match lock.try_lock() {
        Ok(()) => {}
        Err(std::fs::TryLockError::WouldBlock) => return Ok(None),
        Err(std::fs::TryLockError::Error(failure)) => return Err(failure.into()),
    }
    let cargo = make(live)?
        .spawn()
        .map_err(|why| format!("the client's build could not be started: {why}"))?;
    Ok(Some(Building { cargo, _lock: lock }))
}

/// Builds the client before its first start, waiting for another
/// supervisor's build first.
fn build_first(layout: &Layout, make: MakeBuild<'_>) -> Result<File, Box<dyn Error>> {
    let mut said = false;
    let mut building = loop {
        if let Some(building) = start_build(layout, make, true)? {
            break building;
        }
        if !said {
            said = true;
            eprintln!("Waiting for another rig client's build…");
        }
        std::thread::sleep(POLL);
    };
    let status = building.cargo.wait()?;
    if status.success() {
        Ok(building._lock)
    } else {
        Err(format!("cargo could not build the client ({status})").into())
    }
}

/// Tells the client its build failed: why, on one line, and the log.
fn say_failed(run: &Run, layout: &Layout, why: &str) -> std::io::Result<()> {
    let why = why.replace(['\n', '\r'], " ");
    let text = format!("failed\n{why}\n{}\n", layout.build_log().display());
    fs::replace(&run.file(BUILD), text.as_bytes())
}

/// The client `program`, told the run directory, this launcher, the
/// `notice` and, when there is one, the workspace to restore. It gets the
/// home and the source, and neither a secret nor a session.
fn client(
    launch: &Launch,
    program: &Path,
    args: &[OsString],
    run: &Run,
    notice: Option<String>,
) -> Command {
    let mut next = launch.clone();
    next.carry = Carry {
        notice,
        ..Carry::default()
    };
    let mut command = next.agent(&Agent {
        program,
        args,
        dir: None,
        run: &RunDir::at(&run.dir),
        version: LONG_VERSION,
        launcher: None,
    });
    for secret in launch.secrets.keys() {
        command.env_remove(secret);
    }
    super::mux::pin_version(&mut command);
    command.env(LAUNCHER_ENV, &launch.launcher);
    let handoff = run.file(HANDOFF);
    if handoff.exists() {
        command.env(HANDOFF_ENV, handoff);
    } else {
        command.env_remove(HANDOFF_ENV);
    }
    command
}

/// Once the client of the build `current` is ready: the workspace it
/// restored is removed, as it is never handed on twice, its build is the
/// good one, and the build it replaced is let go.
fn confirm(
    layout: &Layout,
    current: &Path,
    handoff: &Path,
    replaced: Option<PathBuf>,
) -> std::io::Result<()> {
    fs::optional(fs::remove_file(handoff))?;
    if let Err(why) = promote(layout, current) {
        eprintln!("warning: the client's build could not be kept as good: {why}");
    }
    if let Some(old) = replaced {
        fs::remove_file(old).ok();
    }
    Ok(())
}

/// The launcher's exit code for a client that ended with `status`.
fn code_of(status: ExitStatus) -> ExitCode {
    let code = status.code().and_then(|code| u8::try_from(code).ok());
    code.map_or(ExitCode::FAILURE, ExitCode::from)
}

/// `rig client <args>`: builds the client and runs it with `args` until it
/// ends without handing its workspace on, and returns its exit code.
pub(crate) fn run(launch: &Launch, args: &[&str]) -> Result<ExitCode, Box<dyn Error>> {
    let layout = Layout::of(&launch.home());
    supervise(launch, &layout, args, &|live| {
        cargo_build(launch, &layout, live)
    })
}

/// [`run`], with the builds `make` starts.
fn supervise(
    launch: &Launch,
    layout: &Layout,
    args: &[&str],
    make: MakeBuild<'_>,
) -> Result<ExitCode, Box<dyn Error>> {
    make_private(&layout.root)?;
    let mut run = Run::hold(layout)?;
    let good = layout.good();
    let mut notice = None;
    // The build to start, and the one to go back to while it is a trial.
    let (mut current, mut previous) = match build_first(layout, make) {
        Ok(_guard) => {
            let artifact = layout.artifact();
            let known = build::stamp_if_any(&good)?;
            if known == Some(build::stamp(&artifact)?) {
                (run.pin(&good)?, None)
            } else {
                let previous = known.map(|_| run.pin(&good)).transpose()?;
                (run.pin(&artifact)?, previous)
            }
        }
        Err(why) => {
            if !good.exists() {
                return Err(why);
            }
            eprintln!("warning: the client could not be built, so the previous build runs: {why}");
            notice = Some(format!(
                "Building the client failed, so the previous build runs: {why}"
            ));
            (run.pin(&good)?, None)
        }
    };
    let args: Vec<OsString> = args.iter().map(OsString::from).collect();
    let messages = RunDir::at(&run.dir);
    let handoff = run.file(HANDOFF);
    let mut signals = Signals::listen();
    let code = loop {
        messages.clear_messages()?;
        for file in [RELOAD, BUILD, CUTOVER] {
            fs::optional(fs::remove_file(run.file(file)))?;
        }
        let mut command = client(launch, &current, &args, &run, notice.take());
        let mut child = match command.spawn() {
            Ok(child) => child,
            Err(why) => {
                let why = fs::named("start", &current)(why);
                let Some(back) = previous.take() else {
                    return Err(why.into());
                };
                eprintln!("warning: the new client cannot be started, so the previous runs: {why}");
                notice = Some(format!(
                    "The new client could not be started, so the previous one runs: {why}"
                ));
                current = back;
                continue;
            }
        };
        let started = Instant::now();
        let mut ready = false;
        // A build the client asked for: wanted, running, then pinned.
        let mut wanted = false;
        let mut building: Option<Building> = None;
        let mut next: Option<PathBuf> = None;
        let status = loop {
            signals.pass_on(&mut child);
            if let Some(status) = child.try_wait()? {
                break status;
            }
            if !ready {
                if messages.heard_ready() {
                    ready = true;
                    confirm(layout, &current, &handoff, previous.take())?;
                } else if previous.is_some() && started.elapsed() >= READY_WAIT {
                    child.kill().ok();
                    break child.wait()?;
                }
            } else if next.is_none() {
                if let Some(mut build) = building.take() {
                    match build.cargo.try_wait()? {
                        None => building = Some(build),
                        Some(status) if status.success() => match run.pin(&layout.artifact()) {
                            Ok(pinned) => {
                                next = Some(pinned);
                                fs::replace(&run.file(BUILD), b"ready\n")?;
                                fs::write(run.file(CUTOVER), "")?;
                            }
                            Err(why) => say_failed(&run, layout, &why.to_string())?,
                        },
                        Some(status) => {
                            let why = format!("cargo could not build the client ({status})");
                            say_failed(&run, layout, &why)?;
                        }
                    }
                } else {
                    if !wanted && run.file(RELOAD).exists() {
                        fs::optional(fs::remove_file(run.file(RELOAD)))?;
                        fs::replace(&run.file(BUILD), b"building\n")?;
                        wanted = true;
                    }
                    if wanted {
                        match start_build(layout, make, false) {
                            Ok(Some(build)) => {
                                wanted = false;
                                building = Some(build);
                            }
                            // Another supervisor builds: wait for its lock.
                            Ok(None) => {}
                            Err(why) => {
                                wanted = false;
                                say_failed(&run, layout, &why.to_string())?;
                            }
                        }
                    }
                }
            }
            std::thread::sleep(POLL);
        };
        if let Some(mut build) = building.take() {
            build.cargo.kill().ok();
            build.cargo.wait().ok();
        }
        if Signals::heard() {
            break code_of(status);
        }
        // Ready, and ended before the supervisor looked.
        if !ready && messages.heard_ready() {
            ready = true;
            confirm(layout, &current, &handoff, previous.take())?;
        }
        if !ready {
            let Some(back) = previous.take() else {
                if handoff.exists() {
                    eprintln!(
                        "rig: the client stopped before it restored its workspace ({status}); \
                         the workspace is kept in {}",
                        handoff.display()
                    );
                    break ExitCode::FAILURE;
                }
                break code_of(status);
            };
            let said = format!(
                "The new client stopped during startup ({status}), so the previous one runs."
            );
            eprintln!("{said}");
            notice = Some(said);
            fs::remove_file(&current).ok();
            current = back;
            continue;
        }
        if let Some(new) = next.take() {
            if handoff.exists() {
                previous = Some(std::mem::replace(&mut current, new));
                continue;
            }
            // It quit instead: nothing takes its place.
            fs::remove_file(new).ok();
        }
        break code_of(status);
    };
    drop(signals);
    drop(run);
    Signals::end_as_heard();
    Ok(code)
}

#[cfg(all(test, unix))]
mod tests;
