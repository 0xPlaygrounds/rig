//! `rig build`: regenerate the agent project, check that every plugin uses
//! the agent's Bevy version, compile with cargo's output on stderr (or only
//! in the log, for a headless start: [`BuildOutput`]), and stage the new
//! binary for the next start. Before it is staged, a build
//! describes what its plugins add ([`described`]): a build whose plugins
//! clash, or that does not describe itself, is rejected. Everything a build
//! prints also goes to [`Home::build_log`], and a failure names its reason
//! and first compiler errors ([`BuildFailure`]).
//!
//! Every process it starts comes from the launch ([`Launch`]), so none
//! inherits a secret.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;
use std::fs::File;
use std::io::{IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant, UNIX_EPOCH};

use rig_harness_protocol::config::toml_edit::Item;
use rig_harness_protocol::fs;
use rig_harness_protocol::launch::{Launch, Purpose};
use rig_harness_protocol::{AgentDescription, BUILD_SAYS, Home, RunDir, config, first_errors};

use super::project::{self, Manifest, PACKAGE, RigSource};
use super::{BEVY_VERSION, COMMIT, LONG_VERSION, locks};

/// Whether a build that is already known gets staged again.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Staging<'a> {
    /// Stage every build, so a build rolled back for crashing is retried.
    Always(&'a Path),
    /// Stage only a build that is not already the good one, staged for any
    /// launcher, or rejected for crashing at startup. At startup that keeps
    /// a rolled-back build from being retried until something changes.
    OnlyNew(&'a Path),
    /// Stage nothing: `rig plugin check --build` only checks that the
    /// agent builds.
    Never,
}

/// Where a build's output goes besides [`Home::build_log`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildOutput {
    /// To stderr once cargo starts work, with its progress bar on a terminal.
    /// A no-op build stays quiet.
    Live,
    /// To the log only, for a headless start whose stderr a script reads:
    /// one line says so once cargo starts real work, so a long build does
    /// not look stuck, and a build with nothing to do says nothing.
    LogOnly,
}

/// How long cargo may wait for another cargo's lock before rig reports it.
const BLOCKED_QUIET: Duration = Duration::from_secs(3);

/// Lines of a failed build's output a [`BuildFailure`] keeps, from its
/// first error on.
const ERROR_LINES: usize = 40;

/// Which step of a build failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailedAt {
    /// Reading what to build: `settings.toml` or `RIG_SOURCE` is wrong, so
    /// no build of these settings exists until the user fixes them.
    Settings,
    /// Building it, or the new build's start.
    Build,
}

/// Why a build failed: the step, the reason, the first compiler errors,
/// and the log with the whole output.
#[derive(Debug)]
pub struct BuildFailure {
    /// The step that failed.
    pub at: FailedAt,
    /// What failed, such as `cargo could not build the agent (exit
    /// status: 101)` or a `settings.toml` mistake.
    pub reason: String,
    /// The output from its first error on, at most [`ERROR_LINES`] lines;
    /// empty when no line starts with `error`.
    pub errors: Vec<String>,
    /// The build's whole output: [`Home::build_log`], or [`safe_log`].
    pub log: PathBuf,
    /// Whether the reason is rig's own account of the cause ([`Explained`]).
    explained: bool,
    /// Whether cargo's errors were shown on stderr.
    shown_errors: bool,
}

impl BuildFailure {
    /// The reason, then the first errors.
    pub fn details(&self) -> String {
        std::iter::once(&self.reason)
            .chain(&self.errors)
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// The [`BUILD_SAYS`] line for a failure rig explained: its reason on
    /// one line, without the closing period, as a notice goes on after it.
    fn explanation(&self) -> Option<String> {
        self.explained.then(|| {
            let mut line = BUILD_SAYS.to_owned();
            for (index, part) in self.reason.lines().map(str::trim).enumerate() {
                if index > 0 {
                    line.push_str(if line.ends_with(':') { " " } else { "; " });
                }
                line.push_str(part);
            }
            line.trim_end_matches('.').to_owned()
        })
    }

    /// A one-line summary if the errors were shown live, otherwise the
    /// error details and the log path.
    pub fn told(&self, output: BuildOutput) -> String {
        if output == BuildOutput::Live && self.shown_errors {
            self.to_string()
        } else {
            format!("{}\n(whole output: {})", self.details(), self.log.display())
        }
    }
}

impl fmt::Display for BuildFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.reason)?;
        // The first error line, when the reason is not one already.
        if let Some(first) = self.errors.first()
            && !self.reason.contains(first.as_str())
        {
            write!(f, ": {first}")?;
        }
        write!(f, " (whole output: {})", self.log.display())
    }
}

impl std::error::Error for BuildFailure {}

/// A failed build rig says the cause of in its own words, so cargo's
/// errors, in the build log, are not repeated after it.
#[derive(Debug)]
struct Explained(String);

impl fmt::Display for Explained {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Explained {}

/// Writes the agent project with the plugins `settings.toml` turns on,
/// checks its Bevy version, builds it, and stages the binary as
/// `staging` says, after putting back lock files an older launcher's
/// stopped safe build kept ([`recover_kept_locks`]). The build's output
/// goes to [`Home::build_log`], and to stderr as `output` says.
pub fn compile(
    launch: &Launch,
    staging: Staging<'_>,
    output: BuildOutput,
    header: Option<&str>,
) -> std::result::Result<(), BuildFailure> {
    let home = &launch.home();
    let mut log = BuildLog::create(home.build_log(), output, Box::new(std::io::stderr()));
    log.headers.extend(header.map(str::to_owned));
    if let Err(why) = check_distinct_projects(home) {
        return Err(log.fail(FailedAt::Build, &*why));
    }
    if let Err(why) = recover_kept_locks(home) {
        let error: Box<dyn std::error::Error> =
            format!("the lock files an older safe build kept could not be put back: {why}").into();
        return Err(log.fail(FailedAt::Build, &*error));
    }
    for leftover in ["kept-locks.old", "kept-locks.tmp"] {
        if let Err(why) = fs::optional(fs::remove_dir_all(home.root().join(leftover))) {
            let warning = format!("warning: could not remove {leftover}: {why}");
            let _ = writeln!(std::io::stderr(), "{warning}");
            log.record(&warning);
        }
    }
    let wanted = (|| -> Result<_, Box<dyn Error>> {
        let plugins = config::chosen(home)?;
        local_crates(home, &plugins)?;
        Ok((plugins, RigSource::detect(launch.source.as_deref())?))
    })();
    let (plugins, source) = match wanted {
        Ok(wanted) => wanted,
        Err(failure) => return Err(log.fail(FailedAt::Settings, &*failure)),
    };
    let built = compile_logged(
        launch,
        &home.project(),
        &plugins,
        &source,
        PACKAGE,
        &mut log,
    )
    .and_then(|()| stage(launch, staging));
    recorded(log, built)
}

/// Builds an agent without changing the normal artifact or staging. The
/// caller holds the build lock and supplies a private project directory.
pub(super) fn stage_workflow(
    launch: &Launch,
    dir: &Path,
    plugins: &config::Plugins,
    staged: &Path,
) -> Result<(), Box<dyn Error>> {
    const TRIAL: &str = "rig-workflow-trial-agent";
    let home = launch.home();
    let mut log = BuildLog::create(
        dir.join("build.log"),
        BuildOutput::Live,
        Box::new(std::io::stderr()),
    );
    let built = (|| -> Result<(), Box<dyn Error>> {
        local_crates(&home, plugins)?;
        let source = RigSource::detect(launch.source.as_deref())?;
        compile_logged(launch, dir, plugins, &source, TRIAL, &mut log)?;
        let artifact = named_artifact(&home, TRIAL);
        described(launch, &artifact)
            .map_err(|why| format!("the trial build does not start: {why}"))?;
        copy(&artifact, staged)?;
        Ok(())
    })();
    recorded(log, built).map_err(|failure| failure.details().into())
}

/// Runs cargo with inherited streams and the launcher's build cancellation.
pub(super) fn run_inherited(command: Command) -> std::io::Result<ExitStatus> {
    let mut build = Build::spawn(command)?;
    let status = build.child.wait();
    #[cfg(unix)]
    stop::kill();
    status
}

/// Records a build that succeeded, or fails `built` at [`FailedAt::Build`].
fn recorded(
    mut log: BuildLog,
    built: Result<(), Box<dyn Error>>,
) -> std::result::Result<(), BuildFailure> {
    match built {
        Ok(()) => {
            log.record("build succeeded");
            Ok(())
        }
        Err(failure) => Err(log.fail(FailedAt::Build, &*failure)),
    }
}

/// Writes the agent project in `dir` with `plugins` from `source`,
/// checks its Bevy version and builds it into [`artifact`], logging to `log`.
fn compile_logged(
    launch: &Launch,
    dir: &Path,
    plugins: &config::Plugins,
    source: &RigSource,
    package: &str,
    log: &mut BuildLog,
) -> Result<(), Box<dyn Error>> {
    // A build that cannot be made, not a settings mistake: the previous
    // build still starts where a failed build lets it.
    source.check(COMMIT)?;
    let home = &launch.home();
    check_distinct_projects(home)?;
    let rig_crates = project::generate_named(home, dir, plugins, source, package, || {
        if package == PACKAGE
            && let Some(warning) = super::plugin::skill::write_if_new(home)
        {
            log.say(&warning);
        }
    })?;
    check_bevy(
        launch,
        dir,
        plugins,
        &rig_crates,
        &project::rig_version(source),
        log,
    )?;
    // `/reload` shows the latest of these lines and of cargo's.
    log.say("Compiling the agent…");
    let mut command = cargo(launch, dir, log);
    command.args(["build", "--package", package]);
    let status = log.run(command)?;
    if !status.success() {
        return Err(format!("cargo could not build the agent ({status})").into());
    }
    Ok(())
}

/// The build `rig --safe` starts: rig's default plugins alone.
pub fn safe(home: &Home) -> PathBuf {
    home.bin().join("safe")
}

/// What [`safe`] was built by and from: the launcher's version and the
/// source of rig's crates.
fn safe_version(home: &Home) -> PathBuf {
    home.bin().join("safe.version")
}

/// The whole output of the last safe build, kept apart from
/// [`Home::build_log`] so the log of a failed build of the user's plugins
/// stays.
pub fn safe_log(home: &Home) -> PathBuf {
    home.root().join("safe-build.log")
}

/// The stamp [`safe_version`] holds for a safe build by this launcher from
/// `source`.
fn safe_stamp(source: &RigSource) -> String {
    let source = match source {
        RigSource::Local(checkout) => format!("path {}", checkout.display()),
        RigSource::Registry => "crates.io".to_owned(),
    };
    format!("{LONG_VERSION}\n{source}\n")
}

/// Whether a safe start can run [`safe`] as it is, with no cargo: only
/// from crates.io, where the launcher's version pins every crate, when the
/// safe build has this launcher's [`safe_stamp`] and writes a description
/// report (an empty file that runs as a shell script writes none). A
/// checkout's files may have changed since, so a safe build from one is
/// never reused this way.
fn safe_is_current(launch: &Launch, source: &RigSource) -> bool {
    let home = &launch.home();
    matches!(source, RigSource::Registry)
        && fs::read_to_string(safe_version(home)).is_ok_and(|kept| kept == safe_stamp(source))
        && describe(launch, &safe(home), None).is_ok_and(|report| !report.trim().is_empty())
}

/// Makes [`safe`] the build of rig's default plugins, ignoring `[plugins]`
/// in `settings.toml`, unless [`safe_is_current`]; from a checkout, cargo
/// rebuilds only what changed. It builds in [`project::safe_project`], and
/// logs to [`safe_log`] and to stderr as `output` says.
pub fn compile_safe(launch: &Launch, output: BuildOutput) -> std::result::Result<(), BuildFailure> {
    let home = &launch.home();
    let source = RigSource::detect(launch.source.as_deref());
    if source
        .as_ref()
        .is_ok_and(|source| safe_is_current(launch, source))
    {
        return Ok(());
    }
    let mut log = BuildLog::create(safe_log(home), output, Box::new(std::io::stderr()));
    let source = match source {
        Ok(source) => source,
        Err(failure) => return Err(log.fail(FailedAt::Settings, &*failure)),
    };
    log.say("Building rig's default plugins for safe mode…");
    let built = (|| -> Result<(), Box<dyn Error>> {
        compile_logged(
            launch,
            &project::safe_project(home),
            &project::defaults(),
            &source,
            PACKAGE,
            &mut log,
        )?;
        let artifact = artifact(home);
        described(launch, &artifact)
            .map_err(|why| format!("the safe build does not start: {why}"))?;
        let temporary = home.bin().join("safe.tmp");
        fs::create_dir_all(home.bin())?;
        copy(&artifact, &temporary)?;
        fs::rename(&temporary, safe(home))?;
        fs::write(safe_version(home), safe_stamp(&source))?;
        Ok(())
    })();
    recorded(log, built)
}

/// Rejects aliased or dangling `project/` and `safe-project/` symlinks
/// before recovery or generation touches either path.
fn check_distinct_projects(home: &Home) -> Result<(), Box<dyn Error>> {
    let project_dir = home.project();
    let safe_dir = project::safe_project(home);
    let resolve = |path: &Path| -> Result<Option<PathBuf>, Box<dyn Error>> {
        let Some(meta) = fs::optional(fs::symlink_metadata(path))? else {
            return Ok(None);
        };
        if meta.file_type().is_symlink() {
            match fs::optional(fs::canonicalize(path))? {
                Some(target) => Ok(Some(target)),
                None => Err(format!(
                    "project path {} is a dangling symlink (agent project: {}, safe project: {}); \
                     remove the link before building",
                    path.display(),
                    project_dir.display(),
                    safe_dir.display(),
                )
                .into()),
            }
        } else {
            Ok(Some(fs::canonicalize(path)?))
        }
    };
    if let (Some(project), Some(safe)) = (resolve(&project_dir)?, resolve(&safe_dir)?)
        && project == safe
    {
        return Err(format!(
            "the safe build project {} points to the agent project {}; \
             remove the link so safe builds stay apart",
            safe_dir.display(),
            project_dir.display(),
        )
        .into());
    }
    Ok(())
}

/// Puts back the lock files a safe build of an older launcher, which built
/// in [`Home::project`], kept in `kept-locks` and was stopped before it put
/// them back, then retires `kept-locks` to `kept-locks.old` before cleanup.
/// Present entries replace destination files whole; absent entries remove
/// stale lock files so an empty backup from a new home leaves none behind.
fn recover_kept_locks(home: &Home) -> Result<(), Box<dyn Error>> {
    let kept = home.root().join("kept-locks");
    let Some(meta) = fs::optional(fs::symlink_metadata(&kept))? else {
        return Ok(());
    };
    if !meta.is_dir() {
        return Err(format!("{} is not a directory", kept.display()).into());
    }
    let project = home.project();
    for name in ["Cargo.lock", "Cargo.lock.seed"] {
        let from = kept.join(name);
        let to = project.join(name);
        if fs::optional(fs::symlink_metadata(&from))?.is_some() {
            let bytes = fs::read(&from)?;
            fs::create_dir_all(&project)?;
            fs::replace(&to, &bytes)?;
        } else {
            fs::optional(fs::remove_file(&to))?;
        }
    }
    let old = home.root().join("kept-locks.old");
    fs::optional(fs::remove_dir_all(&old))?;
    fs::rename(&kept, &old)?;
    Ok(())
}

/// Checks that every `[[plugins.extra]]` crate that is on and comes from a
/// `path` has a `Cargo.toml` that reads, and says why when one does not.
fn local_crates(home: &Home, plugins: &config::Plugins) -> Result<(), Box<dyn Error>> {
    for extra in plugins.extras_on() {
        if let config::Source::Path(path) = &extra.source
            && let Err(why) = Manifest::read(path)
        {
            return Err(format!(
                "{} [[plugins.extra]] `{}`: {why}; fix the crate or its `path`, \
                 or take the table out",
                home.settings().display(),
                extra.plugin,
            )
            .into());
        }
    }
    Ok(())
}

/// `rig build`, holding the root's build lock. It always stages, so it also
/// retries a build that was rolled back. Run by an agent's `/reload`
/// (`RIG_SESSION` set), it stages for that agent's launcher alone. The error
/// of a failure rig explained is its [`BUILD_SAYS`] line, after the log's path.
pub fn build(launch: &Launch) -> Result<(), Box<dyn Error>> {
    let home = &launch.home();
    let _lock = locks::hold_build_lock(home, BuildOutput::Live)?;
    let staged = match &launch.carry.session {
        Some(session) => home.staged_for(session),
        None => home.staged(),
    };
    compile(launch, Staging::Always(&staged), BuildOutput::Live, None).map_err(|failure| {
        match failure.explanation() {
            Some(line) => {
                eprintln!("whole output: {}", failure.log.display());
                line.into()
            }
            None => failure.told(BuildOutput::Live).into(),
        }
    })
}

/// `rig plugin check --build`, holding the root's build lock: builds the
/// agent like [`build`] but stages nothing, and returns its report. Fails,
/// as a start would refuse, when a table of the home's settings does not
/// read as the plugin that reads it expects.
pub fn check(launch: &Launch) -> Result<AgentDescription, Box<dyn Error>> {
    let home = &launch.home();
    let _lock = locks::hold_build_lock(home, BuildOutput::Live)?;
    compile(launch, Staging::Never, BuildOutput::Live, None)
        .map_err(|failure| failure.told(BuildOutput::Live))?;
    let binary = artifact(home);
    let report = described(launch, &binary)?;
    describe(launch, &binary, Some(&home.settings()))?;
    Ok(report)
}

/// The binary cargo builds the agent into.
pub fn artifact(home: &Home) -> PathBuf {
    named_artifact(home, PACKAGE)
}

fn named_artifact(home: &Home, package: &str) -> PathBuf {
    home.target()
        .join("debug")
        .join(format!("{package}{}", std::env::consts::EXE_SUFFIX))
}

/// cargo in the agent project in `dir`, with stdout discarded and stderr
/// piped, for [`BuildLog::run`] to pass on. Without colors, so the log and
/// the first errors read as plain text.
fn cargo(launch: &Launch, dir: &Path, log: &mut BuildLog) -> Command {
    let mut command = launch.build_child(Purpose::Cargo);
    command
        .current_dir(dir)
        // The project's own `.cargo/config.toml` names the target directory.
        .env_remove("CARGO_TARGET_DIR")
        .env("CARGO_TERM_COLOR", "never")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    // Keep the progress bar through the pipe on Unix terminals only.
    // Cargo itself does not erase redrawn frames on Windows.
    log.erase = false;
    if cfg!(unix)
        && log.output == BuildOutput::Live
        && std::io::stderr().is_terminal()
        && std::env::var_os("CARGO_TERM_PROGRESS_WHEN").is_none()
        && let Some(width) = terminal_width(launch)
    {
        command
            .env("CARGO_TERM_PROGRESS_WHEN", "always")
            .env("CARGO_TERM_PROGRESS_WIDTH", width.to_string());
        log.erase = true;
    }
    command
}

/// The terminal's width in columns: `COLUMNS`, else `stty size`.
fn terminal_width(launch: &Launch) -> Option<u16> {
    if let Some(columns) = std::env::var("COLUMNS")
        .ok()
        .and_then(|columns| columns.parse().ok())
    {
        return Some(columns);
    }
    let tty = fs::open(File::options().read(true), "/dev/tty").ok()?;
    let output = launch
        .build_child(Purpose::Stty)
        .arg("size")
        .stdin(tty)
        .stderr(Stdio::null())
        .output()
        .ok()?;
    String::from_utf8_lossy(&output.stdout)
        .split_whitespace()
        .nth(1)?
        .parse()
        .ok()
}

/// [`Home::build_log`] while a build runs: every line it shows, without
/// cargo's progress bar.
struct BuildLog {
    path: PathBuf,
    /// `None` when the file could not be written; the build goes on.
    file: Option<File>,
    /// Only the first error and following lines can affect a failure.
    errors: Vec<String>,
    output: BuildOutput,
    /// Where it shows what `output` shows: stderr, but in tests.
    shown: Box<dyn Write>,
    /// Lines to show when a live build starts work.
    headers: Vec<String>,
    /// Whether the build said it works.
    announced: bool,
    /// Whether held resolution errors were shown on stderr.
    shown_held_errors: bool,
    /// Since when cargo waits for another cargo's lock, without saying so
    /// yet.
    blocked_since: Option<Instant>,
    /// Whether what it shows is a terminal that draws cargo's progress
    /// bar, whose redrawn lines it erases.
    erase: bool,
    /// Whether the last byte shown was a `\r`, which a `\n` may end.
    after_cr: bool,
}

impl BuildLog {
    /// Starts the log at `path` over, showing on `shown` what `output` says.
    fn create(path: PathBuf, output: BuildOutput, shown: Box<dyn Write>) -> Self {
        let file = (path.parent().map_or(Ok(()), fs::create_dir_all))
            .and_then(|()| {
                fs::open(
                    File::options().write(true).create(true).truncate(true),
                    &path,
                )
            })
            .inspect_err(|failure| eprintln!("warning: could not keep the build log: {failure}"))
            .ok();
        Self {
            path,
            file,
            errors: Vec::new(),
            output,
            shown,
            headers: Vec::new(),
            announced: false,
            shown_held_errors: false,
            blocked_since: None,
            erase: false,
            after_cr: false,
        }
    }

    /// Logs `line` and saves it for the live announcement if needed.
    fn say(&mut self, line: &str) {
        if self.output == BuildOutput::Live {
            if self.announced {
                writeln!(self.shown, "{line}").ok();
            } else {
                self.headers.push(line.to_owned());
            }
        }
        self.record(line);
    }

    /// Logs `line`.
    fn record(&mut self, line: &str) {
        if let Some(file) = &mut self.file
            && writeln!(file, "{line}").is_err()
        {
            self.file = None;
        }
        if !self.errors.is_empty() || !first_errors([line], 1).is_empty() {
            self.errors.push(line.to_owned());
        }
    }

    /// Runs `command`, cargo, whose stderr is piped, in a process group of
    /// its own ([`Build`]): passes its stderr on as it comes and logs each
    /// of its lines.
    fn run(&mut self, command: Command) -> Result<ExitStatus, Box<dyn Error>> {
        let mut build = Build::spawn(command)?;
        self.pass_on(&mut build.child, None);
        Ok(build.child.wait()?)
    }

    /// Passes `child`'s stderr on when the output is live, and logs its
    /// lines. `\r`, `\n` and `\r\n` each end a line. cargo redraws its
    /// progress after `\r`, so a status line a lone `\r` ends is a frame,
    /// which is not logged. Through a pipe cargo does not erase the bar's
    /// line before a shorter one, which would keep the bar's tail on screen,
    /// so on a terminal each `\r` but a `\r\n` erases it. `cargo tree` holds
    /// back non-progress lines in `held` in case resolution fails.
    fn pass_on(&mut self, child: &mut Child, mut held: Option<&mut Vec<u8>>) {
        // A wait of an earlier command is over.
        self.blocked_since = None;
        let Some(stderr) = child.stderr.take() else {
            return;
        };
        // Read on a thread, so a wait for cargo's lock is announced once it
        // passes its time even while cargo prints nothing.
        let chunks = chunks(stderr);
        let mut line = Vec::new();
        loop {
            let chunk = match self.blocked_since {
                Some(since) => {
                    let left = (since + BLOCKED_QUIET).saturating_duration_since(Instant::now());
                    match chunks.recv_timeout(left) {
                        Ok(chunk) => chunk,
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            self.say_building();
                            continue;
                        }
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                }
                None => match chunks.recv() {
                    Ok(chunk) => chunk,
                    Err(_) => break,
                },
            };
            for part in chunk.split_inclusive(|&byte| matches!(byte, b'\r' | b'\n')) {
                if line.ends_with(b"\r") {
                    self.finish_line(&line, part == b"\n", held.as_deref_mut());
                    line.clear();
                    if part == b"\n" {
                        continue;
                    }
                }
                line.extend_from_slice(part);
                if line.ends_with(b"\r") || line.ends_with(b"\n") {
                    self.pass_line(&line, held.is_some());
                }
                if line.ends_with(b"\n") {
                    self.finish_line(&line, false, held.as_deref_mut());
                    line.clear();
                }
            }
        }
        if !line.is_empty() {
            if !line.ends_with(b"\r") {
                self.pass_line(&line, held.is_some());
            }
            self.finish_line(&line, false, held);
        }
    }

    /// Show a frame immediately, before knowing whether a newline follows.
    fn pass_line(&mut self, line: &[u8], hold: bool) {
        if !hold || is_progress(line) {
            self.announce(&String::from_utf8_lossy(line));
            if self.announced && self.output == BuildOutput::Live {
                self.show(line);
            }
        }
    }

    fn finish_line(&mut self, line: &[u8], crlf: bool, held: Option<&mut Vec<u8>>) {
        if let Some(held) = held
            && !is_progress(line)
        {
            held.extend_from_slice(line.strip_suffix(b"\r").unwrap_or(line));
            if !line.ends_with(b"\n") {
                held.push(b'\n');
            }
            return;
        }
        if crlf && self.announced && self.output == BuildOutput::Live {
            self.show(b"\n");
        }
        if crlf || !line.ends_with(b"\r") || !is_progress(line) {
            self.record_segment(line);
        }
    }

    /// Shows `chunk`, erasing after each `\r` that no `\n` follows when
    /// [`Self::erase`], as soon as the byte after it shows.
    fn show(&mut self, chunk: &[u8]) {
        for part in chunk.split_inclusive(|&byte| byte == b'\r') {
            if self.after_cr && self.erase && !part.starts_with(b"\n") {
                self.shown.write_all(b"\x1b[K").ok();
            }
            self.shown.write_all(part).ok();
            self.after_cr = part.ends_with(b"\r");
        }
        self.shown.flush().ok();
    }

    fn record_segment(&mut self, segment: &[u8]) {
        let line = String::from_utf8_lossy(segment);
        let line = line.trim_end();
        if !line.is_empty() {
            self.record(line);
        }
    }

    /// Announces work when cargo's `line` shows it fetches or compiles, or it has
    /// waited for another cargo's lock for [`BLOCKED_QUIET`].
    fn announce(&mut self, line: &str) {
        let working = ["Updating ", "Downloading ", "Compiling "];
        let line = line.trim_start();
        if working.iter().any(|word| line.starts_with(word)) {
            self.say_building();
        } else if line.starts_with("Blocking ") && !self.announced {
            self.blocked_since.get_or_insert_with(Instant::now);
        } else if !line.is_empty() {
            self.blocked_since = None;
        }
    }

    /// Says once that the agent is being built.
    fn say_building(&mut self) {
        self.blocked_since = None;
        if std::mem::replace(&mut self.announced, true) {
            return;
        }
        match self.output {
            BuildOutput::Live => {
                for line in self.headers.drain(..) {
                    writeln!(self.shown, "{line}").ok();
                }
            }
            BuildOutput::LogOnly => {
                let log = self.path.display();
                writeln!(self.shown, "rig: building the agent (output in {log})…").ok();
            }
        }
    }

    /// Ends the log with `failure` and makes it the [`BuildFailure`],
    /// with cargo's first errors unless rig [`Explained`] it.
    fn fail(mut self, at: FailedAt, failure: &(dyn std::error::Error + 'static)) -> BuildFailure {
        let reason = failure.to_string();
        let explained = failure.is::<Explained>();
        let mut errors = std::mem::take(&mut self.errors);
        errors.truncate(if explained { 0 } else { ERROR_LINES });
        self.record(&format!("build failed: {reason}"));
        BuildFailure {
            at,
            reason,
            errors,
            log: self.path,
            explained,
            shown_errors: self.shown_held_errors
                || (self.announced && self.output == BuildOutput::Live),
        }
    }
}

/// Copies the built binary as `staging` says, keeping its modification time so
/// the copy carries its [`stamp`], once it described itself: a build that
/// does not is rejected, and the build fails. A build `rig build` staged
/// for any launcher that differs from this one is older, so it goes. A
/// good or staged build whose stamp cannot be read fails the build; a
/// rejected stamp that cannot be read is warned of and counts as none.
pub fn stage(launch: &Launch, staging: Staging<'_>) -> Result<(), Box<dyn Error>> {
    let home = &launch.home();
    let artifact = artifact(home);
    let built = stamp(&artifact)?;
    if let Err(why) = described(launch, &artifact) {
        if staging != Staging::Never {
            fs::write(home.rejected(), &built)?;
        }
        return Err(format!("the new build does not start: {why}").into());
    }
    let staged = match staging {
        Staging::Always(path) | Staging::OnlyNew(path) => path,
        Staging::Never => return Ok(()),
    };
    let shared = home.staged();
    let shared_stamp = stamp_if_any(&shared)?;
    if shared_stamp.as_ref().is_some_and(|stamp| *stamp != built) {
        fs::remove_file(&shared)?;
    }
    let built = Some(built);
    if matches!(staging, Staging::OnlyNew(_))
        && (stamp_if_any(&home.good())? == built
            || shared_stamp == built
            || rejected(home).unwrap_or_else(|why| {
                // Only a hint against retrying: the build runs as a trial, rolled back if it crashes.
                eprintln!("warning: a build that crashed at startup may be tried again: {why}");
                None
            }) == built)
    {
        return Ok(());
    }
    let temporary = home.bin().join("staged.tmp");
    fs::create_dir_all(home.bin())?;
    copy(&artifact, &temporary)?;
    fs::rename(&temporary, staged)?;
    prune_described(home);
    Ok(())
}

/// Copies the build `from` to `to`, keeping its modification time so the
/// copy carries its [`stamp`].
fn copy(from: &Path, to: &Path) -> std::io::Result<()> {
    fs::copy(from, to)?;
    let modified = fs::metadata(from)?
        .modified()
        .map_err(fs::named("look at", from))?;
    let copied = fs::open(File::options().write(true), to)?;
    copied
        .set_modified(modified)
        .map_err(fs::named("set the time of", to))
}

/// Links the build `from` at `to`, a path with no file, else copies it
/// ([`copy`]), such as on another file system. Either way `to` carries
/// its [`stamp`] and stays when `from` is replaced.
pub fn hold(from: &Path, to: &Path) -> std::io::Result<()> {
    fs::hard_link(from, to).or_else(|_| copy(from, to))
}

/// Removes the reports of builds no file in [`Home::bin`], nor any build a
/// launcher holds ([`locks::builds`]), is a copy of.
fn prune_described(home: &Home) {
    let entries = |dir: PathBuf| fs::read_dir(dir).into_iter().flatten().flatten();
    let held = entries(home.runs()).map(|run| locks::builds(&RunDir::at(run.path())));
    let kept: BTreeSet<_> = std::iter::once(home.bin())
        .chain(held)
        .flat_map(entries)
        .filter_map(|entry| stamp(&entry.path()).ok())
        .map(|stamp| home.described(&stamp))
        .collect();
    let reports = home.described("-");
    let Some(directory) = reports.parent() else {
        return;
    };
    for entry in entries(directory.to_owned()) {
        if !kept.contains(&entry.path()) {
            fs::remove_file(entry.path()).ok();
        }
    }
}

/// How long a build may take to describe itself before it is killed.
const DESCRIBE_TIMEOUT: Duration = Duration::from_secs(10);

/// What the plugins of the build `binary` add to the command line: the
/// report kept for its stamp ([`Home::described`]), else the one it gives
/// when asked, which is kept. A build from before reports, which ignores
/// the request, has an empty one. Fails when the build exits with a
/// failure, such as two plugins adding one command, or takes over
/// [`DESCRIBE_TIMEOUT`].
pub fn described(launch: &Launch, binary: &Path) -> Result<AgentDescription, Box<dyn Error>> {
    let home = &launch.home();
    if let Some(report) = good_report(home, binary)? {
        return Ok(report);
    }
    let kept = home.described(&stamp(binary)?);
    let text = describe(launch, binary, None)?;
    let parent = kept.parent().ok_or("no directory for build reports")?;
    fs::create_dir_all(parent)?;
    // Written whole, then renamed: another launcher may read it meanwhile.
    let written = parent.join(format!(".{}.tmp", std::process::id()));
    fs::write(&written, &text)?;
    fs::rename(&written, &kept)?;
    Ok(AgentDescription::parse(&text))
}

/// The report kept for the build `binary`; `None` when there is no such
/// build or no report for it.
///
/// # Errors
///
/// When the build's stamp or its report cannot be read, naming the file.
pub fn good_report(home: &Home, binary: &Path) -> std::io::Result<Option<AgentDescription>> {
    let Some(stamp) = stamp_if_any(binary)? else {
        return Ok(None);
    };
    let text = fs::optional(fs::read_to_string(home.described(&stamp)))?;
    Ok(text.map(|text| AgentDescription::parse(&text)))
}

/// Runs `binary` with [`env::DESCRIBE`] and returns what it wrote, empty
/// when it wrote nothing. It runs with stdin closed, in a scratch
/// `RIG_HOME` of its own that is its working directory, without the
/// session, run or secrets, so a build that ignores the request cannot
/// reach the user's sessions; it is killed after [`DESCRIBE_TIMEOUT`].
/// With `settings` ([`env::DESCRIBE_SETTINGS`]) it reads that settings
/// file, and fails when a start would refuse it.
fn describe(
    launch: &Launch,
    binary: &Path,
    settings: Option<&Path>,
) -> Result<String, Box<dyn Error>> {
    let run = launch.home().run(std::process::id());
    let scratch = run.path().join("describe");
    fs::remove_dir_all(&scratch).ok();
    let scratch_home = scratch.join("home");
    fs::create_dir_all(&scratch_home)?;
    let report = scratch.join("report");
    let command = launch.describing(binary, &scratch_home, &report, settings);
    let result = wait_described(command, &report, DESCRIBE_TIMEOUT);
    fs::remove_dir_all(&scratch).ok();
    // A launcher with no run of its own, `rig build`, leaves none.
    fs::remove_dir(run.path()).ok();
    result
}

/// What `pipe` gives, in chunks read on a thread of its own until it ends
/// or the receiver is gone. A thread that cannot start drops the pipe, so
/// the child's writes to it fail and the receiver ends at once.
fn chunks(mut pipe: impl Read + Send + 'static) -> mpsc::Receiver<Vec<u8>> {
    let (sender, chunks) = mpsc::channel();
    let reading = std::thread::Builder::new().spawn(move || {
        let mut buffer = [0_u8; 8192];
        while let Ok(read @ 1..) = pipe.read(&mut buffer)
            && sender
                .send(buffer.get(..read).unwrap_or_default().to_vec())
                .is_ok()
        {}
    });
    reading.ok();
    chunks
}

/// Runs a describing build as a [`Build`] and waits for it, at most
/// `timeout`, and returns its `report`, or what it said on stderr when it
/// failed, on one line and without Rust's backtrace hint. Its group is
/// killed once it exits or the time is up, so nothing it started outlives
/// it or holds its stderr.
fn wait_described(
    mut command: Command,
    report: &Path,
    timeout: Duration,
) -> Result<String, Box<dyn Error>> {
    command.stderr(Stdio::piped());
    let mut build = Build::spawn(command)?;
    let child = &mut build.child;
    let stderr = child.stderr.take().map(chunks);
    let deadline = Instant::now() + timeout;
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break Some(status);
        }
        if Instant::now() > deadline {
            child.kill().ok();
            break None;
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    #[cfg(unix)]
    stop::kill();
    child.wait().ok();
    let until = match status {
        Some(status) if status.success() => {
            return Ok(fs::optional(fs::read_to_string(report))?.unwrap_or_default());
        }
        Some(_) => deadline,
        // Give the reader time to drain the killed group's last writes.
        None => Instant::now() + Duration::from_secs(1),
    };
    let mut errors = Vec::new();
    while let Some(left) = until.checked_duration_since(Instant::now())
        && let Some(Ok(chunk)) = stderr.as_ref().map(|chunks| chunks.recv_timeout(left))
    {
        errors.extend(chunk);
    }
    // `/reload` shows one line. A panic's message follows its location.
    let said = String::from_utf8_lossy(&errors)
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with("note: run with `RUST_BACKTRACE"))
        .collect::<Vec<_>>()
        .join(" ");
    Err(match status {
        Some(status) if said.is_empty() => format!("describing it failed ({status})"),
        Some(_) => said,
        None => {
            let late = format!(
                "it did not describe itself within {} s",
                timeout.as_secs_f32()
            );
            if said.is_empty() {
                late
            } else {
                format!("{late}: {said}")
            }
        }
    }
    .into())
}

/// Records `trial`, a build that stopped before it was ready, as rejected,
/// so a start does not stage it again until something changes.
pub fn reject(home: &Home, trial: &Path) -> Result<(), Box<dyn Error>> {
    fs::write(home.rejected(), stamp(trial)?)?;
    Ok(())
}

/// Whether the last build is the one [`reject`] recorded, is not the good
/// build, and neither `staged` nor the build staged for any launcher
/// replaces it, so a start runs the previous build instead.
///
/// # Errors
///
/// When one of those builds' stamps cannot be read, naming the file.
pub fn passed_over(home: &Home, staged: &Path) -> std::io::Result<bool> {
    let Some(built) = stamp_if_any(&artifact(home))? else {
        return Ok(false);
    };
    Ok(stamp_if_any(staged)?.is_none()
        && stamp_if_any(&home.staged())?.is_none()
        && stamp_if_any(&home.good())?.is_some_and(|good| good != built)
        && rejected(home)?.is_some_and(|rejected| rejected == built))
}

/// The stamp [`reject`] recorded; `None` when none was.
fn rejected(home: &Home) -> std::io::Result<Option<String>> {
    fs::optional(fs::read_to_string(home.rejected()))
}

/// The [`stamp`] of `binary`; `None` when there is no file.
///
/// # Errors
///
/// When `binary` is there but cannot be looked at, naming it.
pub fn stamp_if_any(binary: &Path) -> std::io::Result<Option<String>> {
    fs::optional(stamp(binary))
}

/// What tells builds apart: the binary's modification time and size.
///
/// # Errors
///
/// When `binary` cannot be looked at, naming it.
pub fn stamp(binary: &Path) -> std::io::Result<String> {
    let metadata = fs::metadata(binary)?;
    let modified = metadata
        .modified()
        .map_err(fs::named("look at", binary))?
        .duration_since(UNIX_EPOCH)
        .map(|since| since.as_nanos())
        .unwrap_or_default();
    Ok(format!("{modified} {}\n", metadata.len()))
}

/// Resolves the project's graph and fails, in plain words, when a plugin
/// pulls in a `bevy_app` or `bevy_ecs` other than [`BEVY_VERSION`] or rig
/// crates other than the agent's. It runs before anything compiles, as
/// rustc's errors for a foreign Bevy would say nothing of the cause.
fn check_bevy(
    launch: &Launch,
    dir: &Path,
    plugins: &config::Plugins,
    rig_crates: &BTreeSet<String>,
    rig_version: &str,
    log: &mut BuildLog,
) -> Result<(), Box<dyn Error>> {
    let mut held = Vec::new();
    let packages = tree(launch, dir, &[], log, &mut held).map_err(|failure| {
        let local = plugins.extras_on().filter_map(|extra| match &extra.source {
            config::Source::Path(path) => Some(path.as_path()),
            _ => None,
        });
        let lock = fs::read_to_string(dir.join("Cargo.lock"));
        let why = unresolved(failure, &log.errors, local, &lock.unwrap_or_default());
        if log.output == BuildOutput::Live && !why.is::<Explained>() {
            log.shown_held_errors = true;
            log.show(&held);
        }
        why
    })?;
    let mut copies = BTreeMap::<_, BTreeSet<_>>::new();
    let mut foreign = None;
    for line in packages.lines() {
        let Some((name, version)) = package(line) else {
            continue;
        };
        if rig_crates.contains(name) {
            copies
                .entry(name)
                .or_default()
                .insert(line.trim_end_matches(" (*)"));
        }
        if matches!(name, "bevy_app" | "bevy_ecs") && version != BEVY_VERSION {
            foreign.get_or_insert((name, version));
        }
    }
    // Diagnose duplicate Rig crates first, in package and source order.
    for (name, sources) in copies {
        let mut sources = sources.into_iter();
        if let (Some(first), Some(second)) = (sources.next(), sources.next()) {
            return Err(format!(
                "the agent project has two copies of `{name}`: {first} and {second}. A plugin \
                 must use the agent's rig crates: depend on `{name} = \"{rig_version}\"` (a \
                 version, not a path or git source); with RIG_SOURCE the agent project patches \
                 that version to the checkout. `rig plugin new` writes it so."
            )
            .into());
        }
    }
    let Some((bevy, version)) = foreign else {
        return Ok(());
    };
    // Every package that depends on it, directly or not. cargo cannot say
    // when two sources have that version.
    let dependents = tree(
        launch,
        dir,
        &["--invert", &format!("{bevy}@{version}")],
        log,
        &mut held,
    )
    .unwrap_or_default();
    let culprit = plugins.extras_on().find(|extra| {
        dependents
            .lines()
            .filter_map(package)
            .any(|(name, _)| name == extra.krate)
    });
    Err(Explained(match culprit {
        Some(plugin) => foreign_bevy(&plugin.krate, &plugin.plugin, version),
        None => format!(
            "the agent project pulls in Bevy {version}, but this rig agent is built on Bevy \
             {BEVY_VERSION}. Every Bevy crate must take {BEVY_VERSION}, as \"{}\" does.",
            super::bevy_range()
        ),
    })
    .into())
}

/// The error for cargo's `failure` to resolve the agent project, after the
/// output `lines`, with the plugins in `local` and the Cargo.lock `lock`:
/// [`pinned_bevy`] when cargo's first error is a [`bevy_conflict`], listing
/// it and the [`bevy_pins`], else `failure`.
fn unresolved<'a>(
    failure: Box<dyn std::error::Error>,
    lines: &[String],
    local: impl IntoIterator<Item = &'a Path>,
    lock: &str,
) -> Box<dyn std::error::Error> {
    let bevy = bevy_crates(lock);
    let Some(conflict) = bevy_conflict(lines, &bevy) else {
        return failure;
    };
    let mut pins = vec![conflict];
    pins.extend(bevy_pins(local, &bevy));
    Explained(pinned_bevy(&failure, &pins)).into()
}

/// What cargo's first error among `lines` shows asking for a version of one
/// of `bevy` that is not [`BEVY_VERSION`], and who asks. That takes a version
/// conflict and nothing else: cargo writes any other reason, such as a
/// missing feature, ahead of its conflict line. The side at fault is the
/// selected package when that is a foreign version, else the requirement
/// cargo could not meet, unless it allows the agent's version. `None` for
/// any other error.
fn bevy_conflict(lines: &[String], bevy: &BTreeSet<String>) -> Option<String> {
    let mut lines = (lines.iter())
        .map(String::as_str)
        .filter(|line| !line.trim().is_empty())
        .skip_while(|line| !line.starts_with("error"));
    let name = quoted(lines.next()?, "error: failed to select a version for `")?;
    if !bevy.contains(name) {
        return None;
    }
    let by = quoted(lines.next()?, "required by package `")?;
    let allowed = lines.find(|line| line.starts_with("versions that meet the requirements `"))?;
    if lines.next()? != "all possible versions conflict with previously selected packages" {
        return None;
    }
    let selected = lines.find_map(|line| {
        let selected = quoted(line, "previously selected package `")?;
        (package(selected)?.0 == name).then_some(selected)
    })?;
    if package(selected)?.1 != BEVY_VERSION {
        let why = lines.next()?.trim().trim_start_matches("... ");
        return Some(format!("{selected}, {why}"));
    }
    // A lock narrows the list to its version, which then proves nothing.
    let (wanted_part, versions) = allowed.rsplit_once(" are: ")?;
    if wanted_part.ends_with(')') || versions.split(", ").any(|version| version == BEVY_VERSION) {
        return None;
    }
    let wanted = quoted(allowed, "requirements `")?;
    Some(format!("{name} {wanted}, required by {by}"))
}

/// What `line` has between `start`, which ends with a backtick, and the
/// next backtick.
fn quoted<'a>(line: &'a str, start: &str) -> Option<&'a str> {
    line.split_once(start)?.1.split('`').next()
}

/// The error for cargo's `failure` to resolve a graph in which plugins ask
/// for a Bevy other than [`BEVY_VERSION`], as `pins` lists.
/// It opens with the requirement to write.
fn pinned_bevy(failure: &dyn fmt::Display, pins: &[String]) -> String {
    format!(
        "a plugin must write its Bevy requirements as \"{range}\", such as `bevy_ecs = \
         {{ version = \"{range}\", default-features = false }}`, or be taken out with \
         `rig plugin remove <type>`. These ask for a Bevy that is not this agent's \
         {BEVY_VERSION}:\n  {}\n{failure}.",
        pins.join("\n  "),
        range = super::bevy_range(),
    )
}

/// The error for plugin `plugin` of crate `krate` built on Bevy `version`,
/// not [`BEVY_VERSION`]. It opens with the requirement to write.
fn foreign_bevy(krate: &str, plugin: &str, version: &str) -> String {
    format!(
        "plugin `{krate}` must write its bevy dependencies as \"{range}\" (with \
         default-features = false), the agent's Bevy, or be taken out with \
         `rig plugin remove {plugin}`. It uses Bevy {version}, and this rig agent is built on \
         Bevy {BEVY_VERSION}.",
        range = super::bevy_range(),
    )
}

/// Each requirement of one of Bevy's own crates (`bevy`, a crate named in
/// the [`bevy_crates`] of the agent's lock) that the crates in `crates`, and
/// the crates those depend on by path, each listed once, build with and
/// [`BEVY_VERSION`] does not meet, as `<its Cargo.toml>:<line>:
/// [<its table>] <the line>`: of their dependencies and build dependencies,
/// for every target, a renamed one by its `package`, and an inherited one
/// (`workspace = true`) where its workspace writes it. Requirements are read
/// in the forms `=V`, `^V`, `~V` and `V`; another form, or a manifest that
/// does not read, is not listed.
fn bevy_pins<'a>(
    crates: impl IntoIterator<Item = &'a Path>,
    bevy: &BTreeSet<String>,
) -> Vec<String> {
    const KINDS: [&str; 2] = ["dependencies", "build-dependencies"];
    let mut directories = Vec::new();
    let mut pins = Vec::new();
    let mut visit = |manifest: &Manifest| {
        manifest.visit_dependencies(&KINDS, |origin, table, key, item| {
            let pin = origin.refused(table, key, item, bevy);
            // Crates of one workspace inherit the same line.
            pins.extend(pin.filter(|pin| !pins.contains(pin)));
        });
    };
    for plugin in crates {
        if !directories.iter().any(|seen| seen == plugin)
            && let Ok(root) = Manifest::read(plugin)
        {
            directories.push(plugin.to_owned());
            visit(&root);
            root.walk(&KINDS, &mut |_, dir, child| {
                if directories.contains(&dir) {
                    return false;
                }
                directories.push(dir);
                visit(child);
                true
            });
        }
    }
    pins
}

/// Bevy's own crates, which [`bevy_pins`] reads: those a plugin names
/// ([`NAMED_BEVY`]), and each `bevy_*` crate the Cargo.lock `lock` has at
/// the version it has `bevy_ecs` at, whichever that is, as a home upgraded
/// from an older rig keeps its old lock until a resolution succeeds.
fn bevy_crates(lock: &str) -> BTreeSet<String> {
    let mut names = BTreeSet::from(NAMED_BEVY.map(str::to_owned));
    if let Ok(lock) = lock.parse::<config::toml_edit::DocumentMut>()
        && let Some(packages) = lock.get("package").and_then(Item::as_array_of_tables)
    {
        let versions = || {
            packages
                .iter()
                .filter_map(|p| Some((p.get("name")?.as_str()?, p.get("version")?.as_str()?)))
        };
        if let Some((_, bevy)) = versions().find(|(name, _)| *name == "bevy_ecs") {
            for (name, version) in versions() {
                if version == bevy && name.starts_with("bevy_") {
                    names.insert(name.to_owned());
                }
            }
        }
    }
    names
}

/// The Bevy crates a plugin names: `bevy`, and those `rig plugin new`
/// writes or its comments name.
const NAMED_BEVY: [&str; 4] = ["bevy", "bevy_app", "bevy_ecs", "bevy_reflect"];

impl project::Manifest {
    /// The requirement `item` of `key` in `table` writes, as
    /// `<file>:<line>: [<table>] <the line>`, when it is of one of `bevy`
    /// (by its `package`, else `key`) and [`BEVY_VERSION`] does not meet
    /// it; `None` otherwise, or in a form not read.
    fn refused(
        &self,
        table: &str,
        key: &str,
        item: &Item,
        bevy: &BTreeSet<String>,
    ) -> Option<String> {
        let package = item.get("package").and_then(Item::as_str).unwrap_or(key);
        if !bevy.contains(package) {
            return None;
        }
        let (version, table) = match item.as_str() {
            Some(_) => (item, table.to_owned()),
            None if item.is_table() => (item.get("version")?, format!("{table}.{key}")),
            None => (item.get("version")?, table.to_owned()),
        };
        if takes_bevy(version.as_str()?)? {
            return None;
        }
        let at = version.span()?.start;
        let text = self.document.raw();
        let line = text.get(..at)?.matches('\n').count();
        let written = text.lines().nth(line)?.trim();
        Some(format!(
            "{}:{}: [{table}] {written}",
            self.file.display(),
            line + 1
        ))
    }
}

/// Whether the requirement `wanted` takes [`BEVY_VERSION`], cargo's way
/// for a `0.x` version: `=V` the versions `V` spells out (`=0.20` is any
/// `0.20.x`), `^V`, `~V` and `V` that minor at `V` or above; `None` for
/// another form.
fn takes_bevy(wanted: &str) -> Option<bool> {
    let numbers = |version: &str| {
        (version.trim().split('.'))
            .map(|number| number.parse::<u64>().ok())
            .collect::<Option<Vec<u64>>>()
    };
    let wanted = wanted.trim();
    let (exact, version) = match wanted.strip_prefix('=') {
        Some(version) => (true, version),
        None => (false, wanted.trim_start_matches(['^', '~'])),
    };
    let (wanted, have) = (numbers(version)?, numbers(BEVY_VERSION)?);
    let prefix = |length: usize| have.get(..length.min(have.len())) == wanted.get(..length);
    Some(if exact {
        prefix(wanted.len())
    } else {
        prefix(wanted.len().min(2)) && wanted <= have
    })
}

/// The lines of `cargo tree` over the agent project in `dir` with `args`, one
/// package per line, as `name vVERSION (source)`. `log` passes on cargo's
/// progress and records the remaining output in `held` only on failure.
fn tree(
    launch: &Launch,
    dir: &Path,
    args: &[&str],
    log: &mut BuildLog,
    held: &mut Vec<u8>,
) -> Result<String, Box<dyn Error>> {
    let mut command = cargo(launch, dir, log);
    command
        .args(["tree", "--prefix", "none", "--format", "{p}"])
        .args(args)
        .stdout(Stdio::piped());
    let mut build = Build::spawn(command)?;
    let child = &mut build.child;
    // Read on its own thread, so neither pipe fills while the other is read.
    let out = child.stdout.take().map(chunks);
    log.pass_on(child, Some(held));
    // What is written next would not cover a frame left on the line, nor,
    // through a pipe, start a line of its own.
    if log.announced && log.erase {
        log.show(b"\x1b[K");
    } else if log.after_cr {
        log.show(b"\n");
    }
    let stdout: Vec<u8> = out.into_iter().flatten().flatten().collect();
    match child.wait() {
        Ok(status) if status.success() => {
            held.clear();
            Ok(String::from_utf8_lossy(&stdout).into_owned())
        }
        result => {
            for line in held.split(|&byte| byte == b'\n') {
                log.record_segment(line);
            }
            result?;
            Err("cargo could not resolve the agent project's dependencies".into())
        }
    }
}

/// Whether `line` is one of cargo's status lines, a capitalized word ending
/// at column 12, such as `    Updating crates.io index`.
fn is_progress(line: &[u8]) -> bool {
    line.get(12) == Some(&b' ')
        && line.get(..12).is_some_and(|status| {
            let word = status.trim_ascii_start();
            word.first().is_some_and(u8::is_ascii_uppercase)
                && word.iter().all(u8::is_ascii_alphabetic)
        })
}

/// The name and version of a `cargo tree` line.
fn package(line: &str) -> Option<(&str, &str)> {
    let mut words = line.split_whitespace();
    let name = words.next()?;
    let version = words.next()?.strip_prefix('v')?;
    Some((name, version))
}

/// cargo or a describing build, running in a process group of its own (or
/// the launcher's, when the launcher leads a session of its own), which is
/// killed should the launcher be told to end (`SIGTERM`, `SIGINT`, `SIGHUP`)
/// meanwhile, so nothing it started outlives it. Elsewhere than unix, the
/// child alone.
struct Build {
    child: Child,
    /// The actions the build's signal handler replaced, put back when it
    /// drops.
    #[cfg(unix)]
    replaced: Vec<(libc::c_int, libc::sigaction)>,
}

impl Build {
    /// Starts `command`; an error names its program.
    fn spawn(mut command: Command) -> std::io::Result<Self> {
        let program = PathBuf::from(command.get_program());
        #[cfg(unix)]
        let build = stop::spawn(&mut command);
        #[cfg(not(unix))]
        let build = command.spawn().map(|child| Self { child });
        build.map_err(fs::named("start", &program))
    }
}

impl Drop for Build {
    fn drop(&mut self) {
        #[cfg(unix)]
        stop::forget(&self.replaced);
    }
}

/// The signals that end the launcher, while a [`Build`] runs, first kill
/// its group. A signal the launcher was started ignoring, as under `nohup`,
/// stays ignored.
#[cfg(unix)]
mod stop {
    use std::os::unix::process::CommandExt;
    use std::process::Command;
    use std::sync::atomic::{AtomicI32, Ordering};

    use super::Build;
    use crate::run::stop::unix::{listen, restore};

    /// The `kill` target: a private group (negative), the child in the
    /// launcher's own group (positive), or zero while no build runs.
    static TARGET: AtomicI32 = AtomicI32::new(0);

    /// Starts `command` as the leader of a new process group and makes it
    /// the group the ending signals kill. A launcher that leads a session of
    /// its own, as an agent's `/reload` starts it, keeps cargo in its own
    /// group instead, which the agent kills as a whole. The signals wait
    /// while it starts, so one that comes meanwhile finds the group. The
    /// actions it replaced go with the build; when it does not start they
    /// are not put back.
    pub(super) fn spawn(command: &mut Command) -> std::io::Result<Build> {
        // SAFETY: plain calls without arguments that can fail.
        let leads = unsafe { libc::getsid(0) == libc::getpid() };
        if !leads {
            command.process_group(0);
        }
        // SAFETY: plain calls on zeroed signal sets this function owns;
        // `on_signal` only calls async-signal-safe functions. The closure
        // runs in the forked child before `exec` and only calls
        // `pthread_sigmask`, which is async-signal-safe. The child gets the
        // default action for every caught signal (exec does).
        let mut ending: libc::sigset_t = unsafe { std::mem::zeroed() };
        let mut mask: libc::sigset_t = unsafe { std::mem::zeroed() };
        let replaced = unsafe { listen(on_signal, 0) };
        unsafe {
            libc::sigemptyset(&raw mut ending);
            for (signal, _) in &replaced {
                libc::sigaddset(&raw mut ending, *signal);
            }
            libc::pthread_sigmask(libc::SIG_BLOCK, &raw const ending, &raw mut mask);
            // std keeps the parent's mask in the child: cargo gets the one
            // from before.
            command.pre_exec(move || {
                libc::pthread_sigmask(libc::SIG_SETMASK, &raw const mask, std::ptr::null_mut());
                Ok(())
            });
        }
        let spawned = command.spawn();
        if let Ok(child) = &spawned {
            let pid = i32::try_from(child.id()).unwrap_or(0);
            TARGET.store(if leads { pid } else { -pid }, Ordering::SeqCst);
        }
        // SAFETY: restores the mask saved above.
        unsafe {
            libc::pthread_sigmask(libc::SIG_SETMASK, &raw const mask, std::ptr::null_mut());
        }
        spawned.map(|child| Build { child, replaced })
    }

    /// The build ended: the ending signals act as they did before it,
    /// `replaced` put back.
    pub(super) fn forget(replaced: &[(libc::c_int, libc::sigaction)]) {
        TARGET.store(0, Ordering::SeqCst);
        restore(replaced);
    }

    /// Kills the build's group, if one runs and is not the launcher's own.
    pub(super) fn kill() {
        let target = TARGET.load(Ordering::SeqCst);
        if target < 0 {
            // SAFETY: a negative pid names the build's private group.
            unsafe { libc::kill(target, libc::SIGKILL) };
        }
    }

    /// Kills the build's group, then ends the launcher as `signal` would
    /// have. When the group is the launcher's own, it sends `signal` to all
    /// of it and kills cargo outright, so the launcher too ends as that
    /// signal says once this returns, and a cargo that ignores the signal
    /// does not outlive it. Only async-signal-safe calls.
    extern "C" fn on_signal(signal: libc::c_int) {
        let target = TARGET.load(Ordering::SeqCst);
        // SAFETY: `signal`, `kill` and `raise` are async-signal-safe and take
        // plain integers.
        unsafe {
            libc::signal(signal, libc::SIG_DFL);
            // Kill the child first. Signaling our group may end the
            // launcher at once through another of its threads.
            if target != 0 {
                libc::kill(target, libc::SIGKILL);
            }
            if target > 0 {
                libc::kill(0, signal);
            } else {
                libc::raise(signal);
            }
        }
    }
}

#[cfg(all(test, unix))]
mod tests;
