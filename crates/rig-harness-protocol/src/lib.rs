//! The protocol between the `rig` launcher (the `rig-cli` crate) and the
//! rig-harness agent it builds and runs: the `RIG_HOME` layout, session ids,
//! the environment the launcher passes to the agent ([`launch`]), how the
//! agent ended ([`end`]), and the settings both read ([`config`]). The
//! launcher and `rig-harness` both use this crate, so the two sides cannot
//! drift apart. It uses std and `toml_edit`, and it changes with
//! rig-harness.

pub mod config;
pub mod end;
#[cfg(any(test, feature = "test-utils"))]
pub mod fake_agent;
pub mod fs;
pub mod launch;

use std::ffi::{OsStr, OsString};
use std::fmt::{self, Write as _};
#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// The exit code of an agent that asks its launcher to restart it or run
/// another session, which its [`end::AgentEnd`] record says.
pub const RELOAD_EXIT_CODE: u8 = 75;

/// The exit code of a run refused before it did any work, such as for a
/// command line or a `--tools` name it does not take.
pub const REFUSED_EXIT_CODE: u8 = 2;

/// The exit code of a run a signal ended, as a shell reports Ctrl+C.
pub const SIGNAL_EXIT_CODE: u8 = 130;

/// How long the launcher gives its agent to end once a signal told it to,
/// before it kills it: the agent's own clean exit takes at most a few
/// seconds, and an ACP router's at most about eleven, while its sessions
/// answer and end.
pub const STOP_WAIT: Duration = Duration::from_secs(15);

/// How long the launcher's own closing output may take after a signal: a
/// terminal or pipe whose reader stopped would otherwise hold it.
pub const CLOSE_WAIT: Duration = Duration::from_secs(1);

/// How long a launcher takes at most to end once told to (`SIGTERM`):
/// [`STOP_WAIT`] for its agent, [`RunDir::STOP_GRACE`] for the process
/// groups its agent left, and [`CLOSE_WAIT`] for its closing output. What
/// stops a `rig` it started while it goes on running gives it this long
/// before it kills it, so the `rig` stops its own children in turn.
pub const STOP_WINDOW: Duration =
    Duration::from_secs(STOP_WAIT.as_secs() + RunDir::STOP_GRACE.as_secs() + CLOSE_WAIT.as_secs());

/// The version of rig: of the workspace, the launcher and the harness they
/// build together. It stamps generated projects, so a new launcher
/// regenerates and rebuilds the agent; a plugin reads it to say which rig
/// wrote something.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// The one Bevy version of the agent and of every plugin: a Bevy plugin
/// only works with the exact Bevy version of its app. The tooling check
/// holds the workspace's Bevy requirements to it.
pub const BEVY_VERSION: &str = "0.20.1";

/// The environment variables of the protocol.
pub mod env {
    /// The root of every rig directory, `~/.rig` when unset. The launcher
    /// passes it on made absolute; see [`Home::from_env`](super::Home::from_env).
    pub const HOME: &str = "RIG_HOME";
    /// The [`SessionId`](super::SessionId) the agent runs. `rig build`,
    /// run by the agent's `/reload`, stages for that session's launcher.
    pub const SESSION: &str = "RIG_SESSION";
    /// The launcher executable, which `/reload` runs as `rig build`. Unlike
    /// [`AGENT_ONLY`], the agent's commands keep it, so the model runs
    /// `"$RIG_LAUNCHER" plugin check --build`; an agent counts as started by
    /// a launcher only with [`SESSION`] set too.
    pub const LAUNCHER: &str = "RIG_LAUNCHER";
    /// What `rig --version` prints after `rig`, which the launcher passes
    /// on: [`VERSION`](super::VERSION), with the commit when the launcher
    /// was built in a rig checkout. Read it with
    /// [`long_version`](super::long_version).
    pub const VERSION: &str = "RIG_VERSION";
    /// A line the agent shows at startup, such as a rollback.
    pub const NOTICE: &str = "RIG_NOTICE";
    /// What the agent warns of at startup, which a run nobody sits at
    /// shows too: what the launcher changed of what was asked, such as a
    /// resumed session's directory that is gone, and the files of a rig
    /// 0.46 home it no longer reads, as a TOML array of strings. Written
    /// by [`Launch`](super::launch::Launch), read by
    /// [`warnings`](super::warnings).
    pub const WARNING: &str = "RIG_WARNING";
    /// Why the build before this start failed, so an older build runs:
    /// the reason and the first compiler errors. The whole output is in
    /// [`Home::build_log`](super::Home::build_log). The agent puts it in
    /// its conversation, for the model to read.
    pub const BUILD_FAILURE: &str = "RIG_BUILD_FAILURE";
    /// The launcher's [`RunDir`](super::RunDir), where the agent says it
    /// started.
    pub const RUN: &str = "RIG_RUN";
    /// Why the launcher started the agent: a
    /// [`StartReason`](super::StartReason), as text.
    pub const START: &str = "RIG_START";
    /// The [`Stamp`](super::Stamp) of the launcher's own file when it
    /// started, as [`Stamp::text`](super::Stamp::text) writes it: the
    /// agent tells from it whether the launcher was replaced since.
    pub const LAUNCHER_STAMP: &str = "RIG_LAUNCHER_STAMP";
    /// What the launcher tells the agent it runs, and only that agent: a
    /// command the agent runs, such as a nested agent while working on
    /// rig-harness itself, must not act as this agent. Without [`SESSION`]
    /// a nested agent ignores the [`LAUNCHER`] it inherits.
    pub const AGENT_ONLY: &[&str] = &[
        SESSION,
        VERSION,
        NOTICE,
        WARNING,
        BUILD_FAILURE,
        RUN,
        START,
        LAUNCHER_STAMP,
    ];
    /// On every process the agent starts for its tools: the path of the
    /// launcher's [`RunDir::groups`](super::RunDir::groups), which the
    /// launcher finds on a listed group's leader before it kills the
    /// group. The name `rig_tools::process::LEDGER_VARIABLE` sets.
    pub const PROCESS_LEDGER: &str = "RIG_PROCESS_LEDGER";
    /// Set by the launcher to a file's path: the agent builds its app,
    /// writes what its plugins add there ([`AgentDescription`](super::AgentDescription))
    /// and exits without running a frame.
    pub const DESCRIBE: &str = "RIG_DESCRIBE";
    /// Set with [`DESCRIBE`] by `rig plugin check --build` to the user's
    /// settings file: the describing build reads its settings from there,
    /// not from its scratch home, and fails, as a start would refuse, when
    /// a table does not read.
    pub const DESCRIBE_SETTINGS: &str = "RIG_DESCRIBE_SETTINGS";
    /// The start of a secret's variable, such as `RIG_SECRET_CRYPT`
    /// ([`secret_variable`](super::secret_variable)): the launcher sets it
    /// on the agent's process alone, and every process rig starts drops it
    /// ([`secret_variables`](super::secret_variables)).
    pub const SECRET_PREFIX: &str = "RIG_SECRET_";
    /// A rig checkout the agent is built from instead of crates.io.
    pub const SOURCE: &str = "RIG_SOURCE";
    /// Set by a launcher on the launcher it starts in its place, and only
    /// on it: the session its agent switched away from to the one the new
    /// launcher resumes.
    pub const SWITCHED_FROM: &str = "RIG_SWITCHED_FROM";
    /// Set to `1` by a launcher on the launcher it starts in its place
    /// once its run warned of a 0.46 home, which the new launcher then
    /// does not warn of again.
    pub const WARNED: &str = "RIG_WARNED";
}

/// The launcher that started this agent, if one did: it sets both
/// [`env::LAUNCHER`] and [`env::SESSION`]. A nested agent, run by this
/// agent's shell, inherits only the launcher's path, which the model uses.
pub fn launcher() -> Option<OsString> {
    std::env::var_os(env::SESSION).filter(|session| !session.is_empty())?;
    std::env::var_os(env::LAUNCHER).filter(|launcher| !launcher.is_empty())
}

/// The version of rig to show, such as `0.46.0 (b1321662b)`: what the
/// launcher that started this agent says ([`env::VERSION`]), else
/// [`VERSION`].
pub fn long_version() -> String {
    std::env::var(env::VERSION)
        .ok()
        .filter(|version| !version.is_empty())
        .unwrap_or_else(|| VERSION.to_owned())
}

/// Which file a path names, to tell when it was replaced, such as the
/// launcher's own by `rig update`: a file renamed
/// over it, as `cargo install` does, has another inode and modification
/// time. A missing file has none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stamp(Option<(SystemTime, u64)>);

impl Stamp {
    /// Whether the file is another than at `now`. A file gone, or never
    /// read, was not replaced: only a new file at the path is a new launcher.
    pub fn replaced(&self, now: &Stamp) -> bool {
        matches!((&self.0, &now.0), (Some(then), Some(now)) if then != now)
    }

    /// The stamp as text, `<seconds>.<nanoseconds>:<identity>` of its
    /// modification time since the Unix epoch; empty for none.
    pub fn text(&self) -> String {
        self.0
            .and_then(|(modified, identity)| {
                let since = modified.duration_since(UNIX_EPOCH).ok()?;
                Some(format!(
                    "{}.{}:{identity}",
                    since.as_secs(),
                    since.subsec_nanos()
                ))
            })
            .unwrap_or_default()
    }

    /// Parses a stamp in `secs.nanos:identity` form, accepting any `u64`
    /// seconds, `u32` nanoseconds (`< 1_000_000_000`), and `u64` identity
    /// that represent a valid `SystemTime` since [`UNIX_EPOCH`]; returns an
    /// absent stamp otherwise.
    pub fn parse(text: &str) -> Self {
        let read = || {
            let (time, identity) = text.split_once(':')?;
            let (seconds, nanos) = time.split_once('.')?;
            let nanos = nanos.parse::<u32>().ok().filter(|&n| n < 1_000_000_000)?;
            let since = Duration::new(seconds.parse().ok()?, nanos);
            Some((UNIX_EPOCH.checked_add(since)?, identity.parse().ok()?))
        };
        Self(read())
    }

    /// The stamp of the file at `path` now; none when it is missing.
    ///
    /// # Errors
    ///
    /// When the file cannot be looked at, or the system keeps no
    /// modification time.
    pub fn of(path: &Path) -> std::io::Result<Self> {
        let Some(metadata) = fs::optional(fs::metadata(path))? else {
            return Ok(Self(None));
        };
        #[cfg(unix)]
        let identity = std::os::unix::fs::MetadataExt::ino(&metadata);
        #[cfg(not(unix))]
        let identity = metadata.len();
        let modified = metadata.modified().map_err(fs::named("look at", path))?;
        Ok(Self(Some((modified, identity))))
    }
}

/// The warnings [`Launch`](launch::Launch) wrote in `text`, in order; none for
/// blank text. Other text that is not an array of strings is one warning,
/// as it is.
pub fn warnings(text: &str) -> Vec<String> {
    if text.trim().is_empty() {
        return Vec::new();
    }
    let parsed = text.parse::<toml_edit::Value>().ok();
    let array = parsed.as_ref().and_then(toml_edit::Value::as_array);
    array
        .and_then(|array| {
            array
                .iter()
                .map(|warning| warning.as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_else(|| vec![text.to_owned()])
}

/// The variable that carries the secret `name`: [`env::SECRET_PREFIX`]
/// and the name in upper case, `-` as `_` (`crypt` is `RIG_SECRET_CRYPT`).
pub fn secret_variable(name: &str) -> String {
    format!(
        "{}{}",
        env::SECRET_PREFIX,
        name.to_ascii_uppercase().replace('-', "_")
    )
}

/// Every secret variable ([`env::SECRET_PREFIX`]) in this process's
/// environment: what a process this one starts must not inherit.
pub fn secret_variables() -> Vec<OsString> {
    std::env::vars_os()
        .map(|(name, _)| name)
        .filter(|name| is_secret_variable(name))
        .collect()
}

/// Whether the variable `name` starts with [`env::SECRET_PREFIX`]. On Unix
/// the bytes are compared, so a name that is not UTF-8 still counts.
fn is_secret_variable(name: &OsStr) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        name.as_bytes().starts_with(env::SECRET_PREFIX.as_bytes())
    }
    #[cfg(not(unix))]
    {
        name.to_str()
            .is_some_and(|name| name.starts_with(env::SECRET_PREFIX))
    }
}

/// At most `count` lines of a build's output from the first one that
/// starts with `error`, as cargo writes a compiler error; none when no
/// line does.
pub fn first_errors<'a>(lines: impl IntoIterator<Item = &'a str>, count: usize) -> Vec<&'a str> {
    lines
        .into_iter()
        .skip_while(|line| !line.starts_with("error"))
        .take(count)
        .collect()
}

/// A session's id: digits and dashes, so it is safe as a path segment. The
/// launcher makes one per new session; the agent makes its own when it
/// runs without the launcher.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SessionId(String);

impl SessionId {
    /// A new id: the Unix time in seconds and this process's id, then,
    /// after the process's first, how many it made before, so no two of
    /// one process are the same.
    pub fn generate() -> Self {
        static MADE: AtomicU64 = AtomicU64::new(0);
        let seconds = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|elapsed| elapsed.as_secs())
            .unwrap_or_default();
        let pid = std::process::id();
        Self(match MADE.fetch_add(1, Ordering::Relaxed) {
            0 => format!("{seconds}-{pid}"),
            made => format!("{seconds}-{pid}-{made}"),
        })
    }

    /// The id in [`env::SESSION`], or `None` when it is unset or empty.
    pub fn from_env() -> Result<Option<Self>, String> {
        let id = std::env::var_os(env::SESSION).filter(|id| !id.is_empty());
        id.map(|id| id.to_string_lossy().parse()).transpose()
    }

    /// The id as text.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl FromStr for SessionId {
    type Err = String;

    fn from_str(id: &str) -> Result<Self, Self::Err> {
        let valid = id.starts_with(|c: char| c.is_ascii_digit())
            && id.chars().all(|c| c.is_ascii_digit() || c == '-');
        if valid {
            Ok(Self(id.to_owned()))
        } else {
            Err(format!(
                "`{id}` is not a session id: it must be digits and dashes"
            ))
        }
    }
}

impl fmt::Display for SessionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Why the agent process started, which the launcher passes in
/// [`env::START`]. A switch to another session (`/new`, `/resume`) starts
/// it as `New` or `Resumed`; a crash is no reason, since the launcher
/// never restarts a crashed agent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum StartReason {
    /// The session's first start: a new session, or `/new`.
    New,
    /// A session that ran before: `rig --resume`, or `/resume` switching
    /// to it.
    Resumed,
    /// The same session again after `/reload` or a plugin's reload exit.
    Reloaded,
    /// The same session again on the previous build, after the launcher
    /// rolled back a new build that stopped during startup.
    Restarted,
}

impl StartReason {
    /// Its text in [`env::START`].
    pub fn as_str(self) -> &'static str {
        match self {
            Self::New => "new",
            Self::Resumed => "resumed",
            Self::Reloaded => "reloaded",
            Self::Restarted => "restarted",
        }
    }

    /// The reason in [`env::START`], or `None` when it is unset or not one.
    pub fn from_env() -> Option<Self> {
        std::env::var(env::START).ok()?.parse().ok()
    }
}

impl FromStr for StartReason {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        [Self::New, Self::Resumed, Self::Reloaded, Self::Restarted]
            .into_iter()
            .find(|reason| reason.as_str() == text)
            .ok_or_else(|| format!("`{text}` is not a start reason"))
    }
}

/// The `RIG_HOME` layout. Every file the launcher and the agent write lives
/// under this one root.
#[derive(Clone, Debug)]
pub struct Home {
    root: PathBuf,
}

impl Home {
    /// The root from [`env::HOME`], else `~/.rig`, made absolute so the
    /// launcher, the agent and their children agree on it from any
    /// directory.
    pub fn from_env() -> Self {
        let root = std::env::var_os(env::HOME)
            .filter(|root| !root.is_empty())
            .map(PathBuf::from)
            .or_else(|| std::env::home_dir().map(|home| home.join(".rig")))
            .unwrap_or_else(|| PathBuf::from(".rig"));
        Self::at(root)
    }

    /// The layout under `root`, made absolute: a home of its own, such as
    /// a test's.
    pub fn at(root: impl Into<PathBuf>) -> Self {
        let root = root.into();
        let root = std::path::absolute(&root).unwrap_or(root);
        Self { root }
    }

    /// The root itself.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// `plugins/`, where `rig plugin new` makes plugin crates, outside any
    /// workspace: `plugins/<name>` is listed in `settings.toml` as
    /// `path = "plugins/<name>"`.
    pub fn plugins(&self) -> PathBuf {
        self.root.join("plugins")
    }

    /// `settings.toml`, the one file the user edits: which plugins run
    /// (`[plugins]`, [`config`]) and one table per plugin, which the agent
    /// hands to the plugin that reads it.
    pub fn settings(&self) -> PathBuf {
        self.root.join("settings.toml")
    }

    /// `auth/`, where `/login` keeps each subscription credential, as
    /// `<provider>.json`.
    pub fn auth(&self) -> PathBuf {
        self.root.join("auth")
    }

    /// The generated agent project.
    pub fn project(&self) -> PathBuf {
        self.root.join("project")
    }

    /// The whole output of the last build, the launcher's and cargo's,
    /// rewritten by every build: the one before each start and `rig build`,
    /// which `/reload` runs. Its last line says how the build ended.
    pub fn build_log(&self) -> PathBuf {
        self.root.join("build.log")
    }

    /// Cargo's target directory for the agent project.
    pub fn target(&self) -> PathBuf {
        self.root.join("target")
    }

    /// The directory of the builds and the build lock.
    pub fn bin(&self) -> PathBuf {
        self.root.join("bin")
    }

    /// The last build that started up.
    pub fn good(&self) -> PathBuf {
        self.bin().join("good")
    }

    /// The build `rig build` staged for whichever launcher starts next.
    pub fn staged(&self) -> PathBuf {
        self.bin().join("staged")
    }

    /// The [`AgentDescription`] report of the build whose stamp is `stamp` (its
    /// modification time in nanoseconds and its length, as `"{mtime} {len}"`),
    /// one per build, which every copy of the build shares.
    pub fn described(&self, stamp: &str) -> PathBuf {
        self.bin()
            .join("described")
            .join(stamp.trim().replace(' ', "-"))
    }

    /// The stamp of the last build that stopped before it was ready.
    pub fn rejected(&self) -> PathBuf {
        self.bin().join("rejected")
    }

    /// The lock every launcher on this root takes to generate, build and
    /// stage the agent.
    pub fn build_lock(&self) -> PathBuf {
        self.bin().join("lock")
    }

    /// The build staged for the launcher of `session` alone.
    pub fn staged_for(&self, session: &SessionId) -> PathBuf {
        self.bin().join(format!("staged-{session}"))
    }

    /// The session whose launcher owns a file of [`Home::bin`] named
    /// `name`: a `staged-<session>`.
    pub fn owner_of(name: &str) -> Option<SessionId> {
        name.strip_prefix("staged-")?.parse().ok()
    }

    /// `data/`, where plugins keep files across sessions and projects.
    pub fn data(&self) -> PathBuf {
        self.root.join("data")
    }

    /// `projects/`, where plugins keep files per project, one directory
    /// for each project the agent worked in.
    pub fn projects(&self) -> PathBuf {
        self.root.join("projects")
    }

    /// The directory holding every running launcher's [`RunDir`].
    pub fn runs(&self) -> PathBuf {
        self.root.join("run")
    }

    /// The run directory of the launcher with the process id `launcher`.
    pub fn run(&self, launcher: u32) -> RunDir {
        RunDir(self.runs().join(launcher.to_string()))
    }

    /// The directory holding every session's directory.
    pub fn sessions(&self) -> PathBuf {
        self.root.join("sessions")
    }

    /// The directory of `session`.
    pub fn session(&self, session: &SessionId) -> SessionDir {
        SessionDir(self.sessions().join(session.as_str()))
    }

    /// On unix, creates `sessions/`, `projects/`, `data/` and `run/` and
    /// makes them this user's alone, as they hold what the user said.
    /// Best effort: a directory whose owner or filesystem refuses keeps its
    /// mode, as does a file at one of these paths or a link to the home.
    /// Elsewhere it does nothing.
    pub fn keep_private(&self) {
        #[cfg(unix)]
        for dir in [self.sessions(), self.projects(), self.data(), self.runs()] {
            fs::create_dir_all(&dir).ok();
            if dir.is_dir() && fs::canonicalize(&dir).ok() != fs::canonicalize(&self.root).ok() {
                fs::set_permissions(&dir, PermissionsExt::from_mode(0o700)).ok();
            }
        }
    }

    /// A new session, its directory created: a [`SessionId::generate`]d
    /// id, or, when a session of this home has that one, the first free
    /// one after it, such as `1700000000-42-1`.
    ///
    /// # Errors
    ///
    /// When the directory cannot be created.
    pub fn new_session(&self) -> std::io::Result<(SessionId, SessionDir)> {
        fs::create_dir_all(self.sessions())?;
        self.keep_private();
        let mut id = SessionId::generate();
        let base = id.as_str().len();
        let mut taken = 0u64;
        loop {
            let dir = self.session(&id);
            #[cfg(unix)]
            let created = fs::create_dir(std::fs::DirBuilder::new().mode(0o700), dir.path());
            #[cfg(not(unix))]
            let created = fs::create_dir(&std::fs::DirBuilder::new(), dir.path());
            match created {
                Ok(()) => return Ok((id, dir)),
                Err(failure) if failure.kind() == std::io::ErrorKind::AlreadyExists => {
                    taken += 1;
                    id.0.truncate(base);
                    let _ = write!(id.0, "-{taken}");
                }
                Err(failure) => return Err(failure),
            }
        }
    }

    /// A new session ([`Self::new_session`]) with its launcher lock taken
    /// ([`SessionDir::hold_existing`]); the lock is `None` when another
    /// process took it first, and the directory is then left to it. When
    /// the lock file cannot be opened or locked, the directory is removed
    /// again if it is still empty, so a failed start leaves nothing that no
    /// sweep would find.
    ///
    /// # Errors
    ///
    /// When the directory cannot be created, or its lock file cannot be
    /// opened or locked.
    pub fn claim_new_session(
        &self,
    ) -> std::io::Result<(SessionId, SessionDir, Option<std::fs::File>)> {
        let (id, dir) = self.new_session()?;
        let lock = dir.hold_created()?;
        Ok((id, dir, lock))
    }

    /// Every saved session of this home (not one being deleted), in no
    /// order, with its directory: what every listing and [`Self::find`]
    /// read.
    pub fn saved_sessions(&self) -> Vec<(SessionId, SessionDir)> {
        fs::read_dir(self.sessions())
            .into_iter()
            .flatten()
            .filter_map(|entry| {
                let dir = SessionDir::at(entry.ok()?.path());
                let id = dir.id()?;
                dir.is_saved().then_some((id, dir))
            })
            .collect()
    }

    /// The saved session `name_or_id` names: the one with that id when it
    /// parses as one and is saved, else the only saved session with that
    /// [`SessionDir::name`].
    ///
    /// # Errors
    ///
    /// When no saved session has that id or name, or several have that
    /// name: the error lists their ids. When a saved session's name cannot
    /// be read, naming its file and saying to resume by id.
    pub fn find(&self, name_or_id: &str) -> Result<SessionId, String> {
        let wanted = name_or_id.trim();
        if let Ok(id) = wanted.parse::<SessionId>()
            && self.session(&id).is_saved()
        {
            return Ok(id);
        }
        let mut named = Vec::new();
        for (id, dir) in self.saved_sessions() {
            // The name that cannot be read may be `wanted`, so no match is sure.
            let name = dir.name().map_err(|failure| {
                format!(
                    "{failure}; that session may be named `{wanted}` too, so resume it by its id"
                )
            })?;
            if name.as_deref() == Some(wanted) {
                named.push(id);
            }
        }
        named.sort_by(|a, b| a.as_str().cmp(b.as_str()));
        match named.as_slice() {
            [id] => Ok(id.clone()),
            [] => Err(format!("`{wanted}` names no saved session")),
            several => Err(format!(
                "`{wanted}` names {} saved sessions: {}; resume one by its id",
                several.len(),
                several
                    .iter()
                    .map(SessionId::as_str)
                    .collect::<Vec<_>>()
                    .join(", ")
            )),
        }
    }
}

/// The file of [`RunDir::say_ready`].
pub(crate) const READY_FILE: &str = "ready";

/// The file of [`RunDir::say_screen`].
pub(crate) const SCREEN_FILE: &str = "screen";

/// A launcher's own directory, outside every session, which lives while
/// the launcher runs: what its agent says to it (that it started, that it
/// took the screen, how it ended: [`end::AgentEnd`]), and the log of a
/// sessionless run that failed, which outlives the launcher.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunDir(PathBuf);

/// The start of the name of a list of process groups set aside in a run
/// directory ([`RunDir::set_groups_aside`]); a number follows.
const GROUPS_ASIDE: &str = "groups.unread-";

impl RunDir {
    /// The directory the launcher named in [`env::RUN`], or `None` when
    /// it is unset or empty.
    pub fn from_env() -> Option<Self> {
        let path = std::env::var_os(env::RUN).filter(|path| !path.is_empty())?;
        Some(Self(PathBuf::from(path)))
    }

    /// The run directory at `path`, such as one a supervisor other than
    /// the launcher makes for an agent it starts and names in [`env::RUN`].
    pub fn at(path: impl Into<PathBuf>) -> Self {
        Self(path.into())
    }

    /// The directory itself.
    pub fn path(&self) -> &Path {
        &self.0
    }

    /// Says the agent's build started, or exited on purpose before that:
    /// the launcher then keeps the build.
    ///
    /// # Errors
    ///
    /// When the file cannot be written.
    pub fn say_ready(&self) -> std::io::Result<()> {
        fs::write(self.0.join(READY_FILE), b"")
    }

    /// Whether the agent said its build started ([`Self::say_ready`]).
    pub fn heard_ready(&self) -> bool {
        self.0.join(READY_FILE).exists()
    }

    /// Says the agent's front took the terminal's screen, as the terminal
    /// view does: only then does the launcher put the terminal back after
    /// the agent. Doing so after a front that writes lines, such as
    /// `--json` typed at a terminal, would overwrite them.
    ///
    /// # Errors
    ///
    /// When the file cannot be written.
    pub fn say_screen(&self) -> std::io::Result<()> {
        fs::write(self.0.join(SCREEN_FILE), b"")
    }

    /// Takes back [`Self::say_screen`], for a run refused before any front
    /// took the screen.
    ///
    /// # Errors
    ///
    /// When the file exists but cannot be removed.
    pub fn unsay_screen(&self) -> std::io::Result<()> {
        fs::optional(fs::remove_file(self.0.join(SCREEN_FILE))).map(drop)
    }

    /// Whether the agent said its front took the screen
    /// ([`Self::say_screen`]).
    pub fn took_screen(&self) -> bool {
        self.0.join(SCREEN_FILE).exists()
    }

    /// Removes what the last agent said, its end record included, before
    /// the launcher starts the next one.
    ///
    /// # Errors
    ///
    /// When a file exists but cannot be removed.
    pub fn clear_messages(&self) -> std::io::Result<()> {
        for file in [READY_FILE, SCREEN_FILE, end::FILE] {
            fs::optional(fs::remove_file(self.0.join(file)))?;
        }
        Ok(())
    }

    /// The text log of a sessionless run that failed, moved here from its
    /// session's directory, which is removed.
    pub fn log(&self) -> PathBuf {
        self.0.join("agent.log")
    }

    /// Held by the launcher while it lives.
    pub fn lock(&self) -> PathBuf {
        self.0.join("lock")
    }

    /// The process groups the agent owns, one id per line: each from its
    /// start until it is empty or the agent killed it. The launcher kills
    /// those left once the agent exits for anything but a reload, such as
    /// after `SIGKILL`; after a reload the next agent takes them over
    /// ([`Self::live_groups`]).
    pub fn groups(&self) -> PathBuf {
        self.0.join("groups")
    }

    /// The lists of [`Self::groups`] agents could not read and moved
    /// aside ([`Self::set_groups_aside`]). Their groups are not taken over
    /// by the next agent; the launcher ends them ([`Self::kill_left_groups`]).
    fn groups_aside(&self) -> Vec<PathBuf> {
        let entries = fs::read_dir(&self.0).into_iter().flatten().flatten();
        entries
            .map(|entry| entry.path())
            .filter(|path| {
                let name = path.file_name().and_then(|name| name.to_str());
                name.is_some_and(|name| name.starts_with(GROUPS_ASIDE))
            })
            .collect()
    }

    /// Moves [`Self::groups`], which could not be read, aside under a name
    /// of its own in the run directory, so an agent can start the list anew
    /// without writing into or over it. A rename, which needs only the
    /// directory's permissions. Returns where it went.
    ///
    /// # Errors
    ///
    /// When it cannot be renamed.
    pub fn set_groups_aside(&self) -> std::io::Result<PathBuf> {
        let free = (1..=u32::MAX)
            .map(|n| self.0.join(format!("{GROUPS_ASIDE}{n}")))
            .find(|path| !path.exists())
            .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::AlreadyExists))?;
        fs::rename(self.groups(), &free)?;
        Ok(free)
    }

    /// The groups listed in `list`, [`Self::groups`] or one set aside, that
    /// still have a process carrying [`env::PROCESS_LEDGER`] naming
    /// [`Self::groups`], its leader or one the leader left behind as it
    /// exited: so an id the system gave another process since is not among
    /// them. None when there is no list. A line that is not an id, even
    /// one that is not text, names no group.
    fn live_in(&self, list: &Path) -> std::io::Result<Vec<i32>> {
        let Some(listed) = fs::optional(fs::read(list))? else {
            return Ok(Vec::new());
        };
        let ledger = self.groups();
        Ok(listed
            .split(|&byte| byte == b'\n')
            .filter_map(|line| std::str::from_utf8(line).ok()?.trim().parse::<i32>().ok())
            // A group id of 0 or 1 would name the caller's own group or
            // every process.
            .filter(|&id| id > 1)
            .filter(|&id| owned_group(id, &ledger))
            .collect())
    }

    /// The groups listed in [`Self::groups`] that still have a process
    /// carrying [`env::PROCESS_LEDGER`] naming the list, which the next
    /// agent takes over. A line that is not an id, even one that is not
    /// text, names no group.
    ///
    /// # Errors
    ///
    /// When the list cannot be read.
    pub fn live_groups(&self) -> std::io::Result<Vec<i32>> {
        self.live_in(&self.groups())
    }

    /// Ends the process groups the agent listed in [`Self::groups`] and
    /// left running ([`Self::live_groups`]), as after `SIGKILL` or when it
    /// exits with a job still running in the background, with those of the
    /// lists set aside ([`Self::set_groups_aside`]), and removes the lists: asks them to stop (`SIGTERM`), so an agent among them, such as
    /// a session of `rig acp`, ends its own; waits at most
    /// [`STOP_GRACE`](Self::STOP_GRACE) for them to empty; then kills what
    /// is left (`SIGKILL`). `kill(1)` sends the signals, so this keeps to
    /// std.
    ///
    /// # Errors
    ///
    /// When a list cannot be read or removed. The groups of the others are
    /// ended all the same, and a list that cannot be read is kept.
    pub fn kill_left_groups(&self) -> std::io::Result<()> {
        let signal = |name: &str, groups: &[i32]| {
            if !groups.is_empty() {
                child("kill")
                    .args(["-s", name, "--"])
                    .args(groups.iter().map(|id| format!("-{id}")))
                    .stderr(std::process::Stdio::null())
                    .status()
                    .ok();
            }
        };
        let mut left = Vec::new();
        let mut read = Vec::new();
        let mut failed = None;
        for list in std::iter::once(self.groups()).chain(self.groups_aside()) {
            match self.live_in(&list) {
                Ok(live) => {
                    left.extend(live);
                    read.push(list);
                }
                Err(error) => {
                    failed.get_or_insert(error);
                }
            }
        }
        left.sort_unstable();
        left.dedup();
        signal("TERM", &left);
        // From here on a group is ended once it is empty: one that holds
        // processes is never given to another, marked or not.
        let deadline = std::time::Instant::now() + Self::STOP_GRACE;
        while !left.is_empty() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(20));
            left.retain(|&id| exists(id));
        }
        signal("KILL", &left);
        for list in read {
            if let Err(error) = fs::optional(fs::remove_file(list)) {
                failed.get_or_insert(error);
            }
        }
        failed.map_or(Ok(()), Err)
    }

    /// How long [`Self::kill_left_groups`] waits for the groups it asked to
    /// stop: longer than an agent among them takes to end its own (it gives
    /// them 2 s).
    pub const STOP_GRACE: std::time::Duration = std::time::Duration::from_secs(5);
}

/// Whether the process group `group` has a process: `kill -0` to it
/// succeeds.
fn exists(group: i32) -> bool {
    child("kill")
        .args(["-0", "--", &format!("-{group}")])
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

/// Checks the leader first. Only a group without a marked leader needs a
/// search for surviving members, through `/proc` on Linux and `ps` on macOS.
fn owned_group(group: i32, ledger: &Path) -> bool {
    let mark = format!("{}={}", env::PROCESS_LEDGER, ledger.display());
    if marked(group, &mark) {
        return true;
    }
    let owned = |(pid, pgid): (i32, i32)| pgid == group && pid != group && marked(pid, &mark);
    if cfg!(target_os = "linux") {
        let entries = fs::read_dir("/proc").into_iter().flatten().flatten();
        let mut members = entries.filter_map(|entry| {
            let pid = entry.file_name().to_str()?.parse().ok()?;
            let stat = fs::read_to_string(entry.path().join("stat")).ok()?;
            // After the command's closing parenthesis: state, parent, group.
            let (_, fields) = stat.rsplit_once(')')?;
            Some((pid, fields.split_whitespace().nth(2)?.parse().ok()?))
        });
        return members.any(owned);
    }
    if cfg!(target_os = "macos")
        && let Ok(listed) = child("ps").args(["-A", "-o", "pid=,pgid="]).output()
    {
        let lines = String::from_utf8_lossy(&listed.stdout);
        let mut members = lines.lines().filter_map(|line| {
            let mut ids = line.split_whitespace().map(str::parse::<i32>);
            Some((ids.next()?.ok()?, ids.next()?.ok()?))
        });
        return members.any(owned);
    }
    false
}

/// Whether the process `id` carries the exact ledger assignment `mark`.
/// Linux reads its environment in `/proc`, macOS through `ps -E`;
/// elsewhere no process is.
fn marked(id: i32, mark: &str) -> bool {
    if cfg!(target_os = "linux") {
        let environ = fs::read(format!("/proc/{id}/environ"));
        environ.is_ok_and(|environ| {
            environ
                .split(|&byte| byte == 0)
                .any(|entry| entry == mark.as_bytes())
        })
    } else if cfg!(target_os = "macos") {
        let shown = child("ps")
            .args(["-E", "-ww", "-o", "command=", "-p", &id.to_string()])
            .stderr(std::process::Stdio::null())
            .output();
        // `ps -E` appends each variable after a space.
        let entry = format!(" {mark}");
        shown.is_ok_and(|shown| {
            let shown = String::from_utf8_lossy(&shown.stdout);
            shown
                .match_indices(&entry)
                .filter_map(|(at, _)| shown.get(at + entry.len()..))
                .any(|rest| rest.is_empty() || rest.starts_with([' ', '\n']))
        })
    } else {
        false
    }
}

/// `program`, without the plugins' secrets in its environment.
fn child(program: &str) -> std::process::Command {
    let mut command = std::process::Command::new(program);
    without_secrets(&mut command);
    command
}

/// Removes every [`secret_variables`] name from `command`'s environment.
pub fn without_secrets(command: &mut std::process::Command) -> &mut std::process::Command {
    for secret in secret_variables() {
        command.env_remove(secret);
    }
    command
}

/// Prefix of session directories detached from their live path while
/// being removed. Listings ignore them and delete recovery removes any
/// left behind by a crash.
pub const DELETING_PREFIX: &str = ".deleting-";

/// Whether `file` still refers to the file at `path`, confirming the
/// session directory was not detached or replaced after `file` was opened:
/// by device and inode on unix, and on Windows by creation time, which a
/// lock file made later at that path does not share. `None` where the
/// platform tells neither, though a file is at `path`.
///
/// # Errors
///
/// When either file cannot be looked at, as when none is at `path`
/// ([`std::io::ErrorKind::NotFound`]).
fn same_lock_file(file: &std::fs::File, path: &Path) -> std::io::Result<Option<bool>> {
    let on_disk = fs::metadata(path)?;
    #[cfg(any(unix, windows))]
    let opened = file.metadata().map_err(fs::named("look at", path))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Ok(Some(
            opened.dev() == on_disk.dev() && opened.ino() == on_disk.ino(),
        ))
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        Ok(Some(opened.creation_time() == on_disk.creation_time()))
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, on_disk);
        Ok(None)
    }
}

/// A session's directory. The agent keeps the session there through its
/// store, which a plugin may replace (by default in the folders `logs`,
/// `blobs` and `files`), so only the plain files beside the store are
/// named here: the markers of a session an agent started in
/// ([`Self::started`]), saved ([`Self::is_saved`]) and being deleted
/// ([`Self::is_deleting`]), the text log, the lock of the launcher running
/// it, its working directory and its name.
#[derive(Clone, Debug)]
pub struct SessionDir(PathBuf);

impl SessionDir {
    /// The session kept in the directory `path`, such as one a command
    /// names, rather than one of a [`Home`]'s.
    pub fn at(path: impl Into<PathBuf>) -> Self {
        Self(path.into())
    }

    /// The directory itself.
    pub fn path(&self) -> &Path {
        &self.0
    }

    /// The session's id: the directory's name, when it is one.
    pub fn id(&self) -> Option<SessionId> {
        self.0.file_name()?.to_str()?.parse().ok()
    }

    /// Whether the session holds a conversation, so it can be resumed:
    /// the session has the marker [`Self::mark_saved`] writes (and
    /// [`Self::unmark_saved`] takes away) and is not being deleted.
    pub fn is_saved(&self) -> bool {
        self.saved().exists() && !self.is_deleting()
    }

    /// Whether the agent logs in the directory hold anything: a non-empty
    /// `logs/<name>.jsonl`, where the default store keeps them. The
    /// harness and the launcher never discard such a session as unsaved,
    /// so a [`Self::mark_saved`] that failed loses no conversation. A
    /// store kept elsewhere leaves nothing there. Only a missing `logs`
    /// counts as holding nothing: a read that fails counts as a log, so a
    /// deleter keeps the session.
    pub fn holds_logs(&self) -> bool {
        let entries = match fs::optional(fs::read_dir(self.0.join("logs"))) {
            Ok(Some(entries)) => entries,
            Ok(None) => return false,
            Err(_) => return true,
        };
        entries.into_iter().any(|entry| {
            let Ok(entry) = entry else { return true };
            let log = entry.path().extension().is_some_and(|ext| ext == "jsonl");
            log && match entry.metadata() {
                Ok(meta) => meta.is_file() && meta.len() > 0,
                Err(_) => true,
            }
        })
    }

    /// Whether the session is being deleted: it has the marker
    /// [`Self::mark_deleting`] writes. Listings leave it out, and the
    /// agent's next start finishes deleting it.
    pub fn is_deleting(&self) -> bool {
        self.deleting().exists()
    }

    /// Marks the session as being deleted, before anything of it is
    /// removed, so a delete a crash cuts short is finished later and never
    /// leaves a half-removed session to resume.
    ///
    /// # Errors
    ///
    /// When the marker cannot be written.
    pub fn mark_deleting(&self) -> std::io::Result<()> {
        fs::write(self.deleting(), b"")
    }

    /// The plain, empty marker of a session being deleted.
    fn deleting(&self) -> PathBuf {
        self.0.join("deleting")
    }

    /// Whether this directory is a detached trash path created by
    /// [`Self::detach_for_delete`].
    pub fn is_deleting_trash(&self) -> bool {
        self.0
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with(DELETING_PREFIX))
    }

    /// The session id carried by a detached trash directory
    /// ([`Self::is_deleting_trash`]), when its name parses as one.
    pub fn deleting_trash_id(&self) -> Option<SessionId> {
        let name = self
            .0
            .file_name()?
            .to_str()?
            .strip_prefix(DELETING_PREFIX)?;
        let id = name.split_once('.').map_or(name, |(id, _)| id);
        id.parse().ok()
    }

    /// Atomically renames this session directory to a private sibling path
    /// prefixed with [`DELETING_PREFIX`], detaching it from its live name so
    /// no other process can lock or reopen it under that name while it is
    /// removed. Call while holding [`Self::launcher_lock`]. Where a
    /// directory with an open file cannot be renamed, as on Windows, this
    /// fails while the lock is held; [`Self::remove_locked`] covers that.
    ///
    /// # Errors
    ///
    /// When the directory has no parent or name, or the rename fails.
    pub fn detach_for_delete(&self) -> std::io::Result<PathBuf> {
        let missing = |what| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("{} has no {what}", self.0.display()),
            )
        };
        let parent = self.0.parent().ok_or_else(|| missing("parent directory"))?;
        let name = self
            .0
            .file_name()
            .and_then(OsStr::to_str)
            .ok_or_else(|| missing("directory name"))?;
        for attempt in 0u32..1024 {
            let candidate = if attempt == 0 {
                parent.join(format!("{DELETING_PREFIX}{name}"))
            } else {
                parent.join(format!("{DELETING_PREFIX}{name}.{attempt}"))
            };
            if fs::symlink_metadata(&candidate).is_ok() {
                continue;
            }
            match fs::rename(&self.0, &candidate) {
                Ok(()) => return Ok(candidate),
                Err(error)
                    if matches!(
                        error.kind(),
                        std::io::ErrorKind::AlreadyExists | std::io::ErrorKind::DirectoryNotEmpty
                    ) =>
                {
                    continue;
                }
                Err(error) => return Err(error),
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            format!(
                "could not allocate a deleting path for {}",
                self.0.display()
            ),
        ))
    }

    /// Removes this session directory, whose [`Self::launcher_lock`] the
    /// caller holds as `lock`: detaches it ([`Self::detach_for_delete`])
    /// while locked, then drops `lock` and removes the detached directory.
    /// Returns `Ok(false)`, touching nothing, when the directory is already
    /// absent or `lock` is no longer the file at [`Self::launcher_lock`]:
    /// the session was removed, and perhaps made again by another program,
    /// since `lock` was taken.
    ///
    /// Off unix, where a directory with an open file may refuse the rename,
    /// a failed detach of a session marked deleting
    /// ([`Self::mark_deleting`]) falls back to dropping `lock` and removing
    /// the directory in place: the marker keeps other programs from running
    /// it meanwhile. One not marked is left as it is, with the error.
    ///
    /// # Errors
    ///
    /// When the lock file cannot be looked at, or detaching or removing the
    /// directory fails, with an error other than
    /// [`std::io::ErrorKind::NotFound`].
    pub fn remove_locked(&self, lock: std::fs::File) -> std::io::Result<bool> {
        self.remove_held(lock, self.is_deleting())
    }

    /// [`Self::remove_locked`], removing the directory in place when it
    /// cannot be detached off unix only with `marked`: the session is
    /// marked deleting, which also says the directory at this path is the
    /// one `lock` was taken in where the platform cannot.
    fn remove_held(&self, lock: std::fs::File, marked: bool) -> std::io::Result<bool> {
        let same = fs::optional(same_lock_file(&lock, &self.launcher_lock()))?;
        if !same.is_some_and(|same| same.unwrap_or(marked)) {
            return Ok(false);
        }
        let trash = match self.detach_for_delete() {
            Ok(trash) => trash,
            Err(failure) if failure.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(_) if marked && cfg!(not(unix)) => self.0.clone(),
            Err(failure) => return Err(failure),
        };
        drop(lock);
        fs::optional(fs::remove_dir_all(&trash))?;
        Ok(true)
    }

    /// Removes this session directory when it is neither saved nor holding
    /// conversation logs, as [`Self::remove_locked`] does with `lock`, but
    /// never in place: a directory that cannot be detached while locked is
    /// left as it is. Returns `Ok(true)` when removed and `Ok(false)` when
    /// kept, already absent, or no longer the one `lock` was taken in.
    ///
    /// # Errors
    ///
    /// When the lock file cannot be looked at, or detaching or removing the
    /// directory fails, with an error other than
    /// [`std::io::ErrorKind::NotFound`].
    pub fn discard_unsaved_locked(&self, lock: std::fs::File) -> std::io::Result<bool> {
        if self.is_saved() || self.holds_logs() {
            return Ok(false);
        }
        self.remove_held(lock, false)
    }

    /// Marks the session saved, as the harness does once the session's log
    /// wrote and an agent's conversation has a user or assistant message.
    ///
    /// # Errors
    ///
    /// When the marker cannot be written.
    pub fn mark_saved(&self) -> std::io::Result<()> {
        fs::write(self.saved(), b"")
    }

    /// Takes away the marker [`Self::mark_saved`] writes, as the harness
    /// does once no agent's conversation has a user or assistant message;
    /// a session without it stays as it is.
    ///
    /// # Errors
    ///
    /// When the marker is there and cannot be removed.
    pub fn unmark_saved(&self) -> std::io::Result<()> {
        fs::optional(fs::remove_file(self.saved())).map(drop)
    }

    /// The plain, empty marker of a saved session.
    fn saved(&self) -> PathBuf {
        self.0.join("saved")
    }

    /// The plain, empty marker of a session an agent started in: its
    /// first app ran a whole frame.
    pub fn started(&self) -> PathBuf {
        self.0.join("started")
    }

    /// The agent's text log, unless a plugin keeps it elsewhere or not at
    /// all.
    pub fn log(&self) -> PathBuf {
        self.0.join("agent.log")
    }

    /// Held by the launcher running the session while it lives.
    pub fn launcher_lock(&self) -> PathBuf {
        self.0.join("launcher.lock")
    }

    /// Takes [`Self::launcher_lock`], creating the directory, unless
    /// another launcher holds it: the lock that marks the session as run,
    /// held until the returned file is dropped or the process dies. A
    /// launcher holds it while it runs the session, and a program that
    /// changes a saved session holds it while it does, so no launcher
    /// starts the session meanwhile. `None` when another holds it.
    ///
    /// # Errors
    ///
    /// When the directory or the lock file cannot be made, or locking
    /// fails otherwise.
    pub fn hold(&self) -> std::io::Result<Option<std::fs::File>> {
        fs::create_dir_all(&self.0)?;
        self.hold_existing()
    }

    /// Takes [`Self::launcher_lock`] without creating the directory, unless
    /// another launcher holds it, and verifies that the locked file still
    /// belongs to this directory's path. `None` when another holds it.
    ///
    /// # Errors
    ///
    /// When the directory does not exist or was detached
    /// ([`std::io::ErrorKind::NotFound`]), or the lock file cannot be opened
    /// or locked otherwise.
    pub fn hold_existing(&self) -> std::io::Result<Option<std::fs::File>> {
        self.hold_lock(true)
    }

    /// Takes [`Self::launcher_lock`] as [`Self::hold_existing`] does, but
    /// only when the lock file is already there, so looking at a directory
    /// some other program is still writing leaves it as it is. `None` when
    /// another holds it.
    ///
    /// # Errors
    ///
    /// When the lock file does not exist or was detached
    /// ([`std::io::ErrorKind::NotFound`]), or cannot be opened or locked
    /// otherwise.
    pub fn hold_existing_lock(&self) -> std::io::Result<Option<std::fs::File>> {
        self.hold_lock(false)
    }

    /// [`Self::hold_existing`] for a directory [`Home::new_session`] just
    /// created: when the lock file cannot be opened or locked, the
    /// directory is removed again if it is still empty.
    fn hold_created(&self) -> std::io::Result<Option<std::fs::File>> {
        self.hold_existing().inspect_err(|_| {
            // Never recursive: a directory that holds anything, such as a
            // lock file another process opened, stays for the sweep.
            fs::remove_dir(&self.0).ok();
        })
    }

    /// Takes [`Self::launcher_lock`], creating the file when `create`, and
    /// verifies the locked file is still the one at that path.
    fn hold_lock(&self, create: bool) -> std::io::Result<Option<std::fs::File>> {
        let path = self.launcher_lock();
        let file = lock_file(&path, create)?;
        match file.try_lock() {
            Ok(()) => {
                // A file opened just now is the one at the path wherever
                // the platform cannot say otherwise.
                if same_lock_file(&file, &path)? == Some(false) {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        format!("{} was removed", path.display()),
                    ));
                }
                Ok(Some(file))
            }
            Err(std::fs::TryLockError::WouldBlock) => Ok(None),
            Err(std::fs::TryLockError::Error(failure)) => Err(failure),
        }
    }

    /// Whether a launcher runs the session: one holds
    /// [`Self::launcher_lock`]. A command that rewrites or removes a saved
    /// session leaves such a one alone.
    pub fn runs_elsewhere(&self) -> bool {
        !is_free(&self.launcher_lock())
    }

    /// The working directory the session runs in, as plain text: written
    /// when the session starts, and where the launcher starts the agent
    /// when it resumes the session from elsewhere.
    pub fn directory(&self) -> PathBuf {
        self.0.join("directory")
    }

    /// The name the user gave the session, kept as plain text in the
    /// file `name` beside [`Self::directory`], so the launcher finds the
    /// session by it ([`Home::find`]) without opening its store. Like the
    /// directory, it is readable on disk when the store seals what it
    /// keeps. None when the file is missing or blank.
    ///
    /// # Errors
    ///
    /// When the file is there and cannot be read.
    pub fn name(&self) -> std::io::Result<Option<String>> {
        let text = fs::optional(fs::read_to_string(self.name_file()))?.unwrap_or_default();
        let name = text.trim();
        Ok((!name.is_empty()).then(|| name.to_owned()))
    }

    /// Names the session, or removes its name with `None` or a blank name.
    /// The name replaces the file whole by [`fs::replace`], so a reader
    /// sees the old name or the new one, never a part.
    ///
    /// # Errors
    ///
    /// When the file cannot be written or removed.
    pub fn set_name(&self, name: Option<&str>) -> std::io::Result<()> {
        let file = self.name_file();
        match name.map(str::trim).filter(|name| !name.is_empty()) {
            Some(name) => fs::replace(&file, name.as_bytes()),
            None => fs::optional(fs::remove_file(&file)).map(drop),
        }
    }

    /// Writes `directory` as the one the session runs in
    /// ([`Self::directory`]) by [`fs::replace`], so a reader sees the old
    /// one or the new one, never a part.
    ///
    /// # Errors
    ///
    /// When the file cannot be written.
    pub fn set_working_directory(&self, directory: &Path) -> std::io::Result<()> {
        fs::create_dir_all(&self.0)?;
        self.write_directory(directory)
    }

    fn write_directory(&self, directory: &Path) -> std::io::Result<()> {
        fs::replace(&self.directory(), directory.to_string_lossy().as_bytes())
    }

    /// Writes `directory` as [`Self::set_working_directory`] does, but only
    /// into the directory `lock` was taken in: `lock` must still be the
    /// file at [`Self::launcher_lock`], and the directory is never created.
    /// Returns whether it was written; `false` when the session was removed
    /// or replaced since `lock` was taken, or the platform cannot tell.
    ///
    /// # Errors
    ///
    /// When the lock file cannot be looked at or the file cannot be
    /// written, other than because the directory is gone.
    pub fn set_working_directory_locked(
        &self,
        lock: &std::fs::File,
        directory: &Path,
    ) -> std::io::Result<bool> {
        if fs::optional(same_lock_file(lock, &self.launcher_lock()))?.flatten() != Some(true) {
            return Ok(false);
        }
        Ok(fs::optional(self.write_directory(directory))?.is_some())
    }

    /// The plain-text file of [`Self::name`].
    fn name_file(&self) -> PathBuf {
        self.0.join("name")
    }

    /// The directory [`Self::directory`] names, whether or not it still
    /// exists; none when the file is missing.
    ///
    /// # Errors
    ///
    /// When the file is there and cannot be read.
    pub fn saved_directory(&self) -> std::io::Result<Option<PathBuf>> {
        let text = fs::optional(fs::read_to_string(self.directory()))?;
        Ok(text.map(|text| PathBuf::from(text.trim_end_matches('\n'))))
    }

    /// The session's working directory, when [`Self::directory`] names one
    /// that still exists.
    ///
    /// # Errors
    ///
    /// When the file is there and cannot be read.
    pub fn working_directory(&self) -> std::io::Result<Option<PathBuf>> {
        Ok(self
            .saved_directory()?
            .filter(|directory| directory.is_dir()))
    }
}

/// The agent's arguments, in the canonical form the launcher passes on
/// ([`Invocation::to_args`]): the model, each plugin option as
/// `--name=VALUE`, then the print prompt after `--print --`, or a plugin's
/// command and its arguments. The launcher reads the user's command line
/// against the agent's [`AgentDescription`] report first
/// ([`AgentDescription::invocation`]), so `rig -p "…"` and the agent binary run
/// alone agree on them.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Invocation {
    /// `Some` for print mode: answer this one prompt, then exit, with the
    /// answer on stdout and text piped in on stdin after the prompt (which
    /// may be empty when stdin is piped). `None` runs the terminal view, or
    /// no view at all without one.
    pub print: Option<String>,
    /// A catalog model (`vendor/model`) for the session's first agent.
    pub model: Option<String>,
    /// The options of the agent's plugins, in the order given: each
    /// `--name` with its value, if any. The agent refuses one no plugin of
    /// its build takes.
    pub flags: Vec<(String, Option<String>)>,
    /// A plugin's command, `rig <command> …`, which chooses the front that
    /// runs.
    pub command: Option<String>,
    /// The words after the command, as given.
    pub arguments: Vec<String>,
}

/// The arguments [`Invocation::parse`] takes, for usage texts.
pub const INVOCATION_USAGE: &str =
    "  -p, --print [prompt…]  Answer one prompt and exit: the answer goes to stdout.
                         Text piped in on stdin follows the prompt. With
                         --json, the run as JSON lines; --json alone reads
                         requests on stdin (`rig help-agents`).
  -m, --model <model>    The catalog model (vendor/model) to use.
  --<option> [<value>]   An option of one of the agent's plugins, also written
                         --<option>=<value>.
";

/// The words of a command line as text.
///
/// # Errors
///
/// The first word that is not UTF-8.
pub fn text_words(words: &[OsString]) -> Result<Vec<&str>, &OsStr> {
    words
        .iter()
        .map(|word| word.to_str().ok_or(word.as_os_str()))
        .collect()
}

/// The option of the window view's plugin (`rig_tui::WindowPlugin`), without
/// its dashes: with it the view shows in a window instead of the terminal.
/// Only a build with that plugin reports it ([`AgentDescription::flags`]).
pub const WINDOW_FLAG: &str = "window";

/// The launcher's own option that keeps the view in the terminal, in a
/// build with the window view too. The agent never gets it: without
/// `--window` its view is the terminal's.
pub const TERMINAL_OPTION: &str = "--terminal";

/// What a command line holds for the launcher alone.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Own {
    /// The session `-r` names.
    resume: Option<String>,
    /// Whether [`TERMINAL_OPTION`] is given.
    terminal: bool,
}

impl Invocation {
    /// Reads the agent's arguments in their canonical form, without the
    /// program name: a plugin option's value comes after `=`. Without
    /// `--print`, the first other word is a command, and every word after
    /// it is the command's.
    pub fn parse<S: AsRef<str>>(args: &[S]) -> Result<Self, String> {
        match read_args(args, Options::Canonical)? {
            (
                _,
                Own {
                    resume: Some(_), ..
                },
            ) => Err("`--resume` is the launcher's".to_owned()),
            (_, Own { terminal: true, .. }) => {
                Err(format!("`{TERMINAL_OPTION}` is the launcher's"))
            }
            (invocation, _) => Ok(invocation),
        }
    }

    /// Whether `--name` is given as a switch, without a value.
    pub fn has_flag(&self, name: &str) -> bool {
        self.flags
            .iter()
            .any(|(flag, value)| flag == name && value.is_none())
    }

    /// The agent's own arguments, from the process's.
    pub fn from_env() -> Result<Self, String> {
        let args: Vec<OsString> = std::env::args_os().skip(1).collect();
        let words = text_words(&args)
            .map_err(|word| format!("`{}` is not UTF-8", word.to_string_lossy()))?;
        Self::parse(&words)
    }

    /// Whether nobody sits at a terminal view, and the run ends by itself.
    pub fn is_headless(&self) -> bool {
        self.print.is_some()
    }

    /// The arguments that [`Self::parse`] reads back as `self`.
    pub fn to_args(&self) -> Vec<OsString> {
        let mut args: Vec<OsString> = Vec::new();
        if let Some(model) = &self.model {
            args.extend(["--model".into(), model.into()]);
        }
        for (name, value) in &self.flags {
            args.push(match value {
                Some(value) => format!("--{name}={value}").into(),
                None => format!("--{name}").into(),
            });
        }
        if let Some(prompt) = &self.print {
            args.push("--print".into());
            if !prompt.is_empty() {
                args.extend(["--".into(), prompt.into()]);
            }
        } else if let Some(command) = &self.command {
            args.push(command.into());
            args.extend(self.arguments.iter().map(OsString::from));
        }
        args
    }
}

/// The agent gets canonical options. The launcher validates against the
/// selected build, but scans for a resume even with an incomplete report.
#[derive(Clone, Copy)]
enum Options<'a> {
    Canonical,
    Validate(&'a AgentDescription),
    Resume(&'a AgentDescription),
}

fn read_args<S: AsRef<str>>(args: &[S], options: Options<'_>) -> Result<(Invocation, Own), String> {
    let mut invocation = Invocation::default();
    let mut own = Own::default();
    let mut prompt = Vec::new();
    let mut args = args.iter().map(AsRef::as_ref);
    while let Some(arg) = args.next() {
        let (key, mut value) = arg
            .split_once('=')
            .map_or((arg, None), |(key, value)| (key, Some(value)));
        match (key, value) {
            ("-p" | "--print", None) => invocation.print = Some(String::new()),
            ("-m", None) | ("--model", _) => {
                let model = value
                    .or_else(|| args.next())
                    .ok_or("--model needs a vendor/model")?;
                invocation.model = Some(model.to_owned());
            }
            ("-r", None) | ("--resume", _) => {
                let session = value
                    .or_else(|| args.next())
                    .ok_or("--resume needs a session id or name")?;
                own.resume = Some(session.to_owned());
            }
            (TERMINAL_OPTION, None) => own.terminal = true,
            ("--", None) => break,
            _ if key.starts_with("--") => {
                let name = key.strip_prefix("--").unwrap_or(key);
                if !is_name(name) {
                    return Err(match options {
                        Options::Validate(report) => report.unknown_option(arg),
                        _ => format!("unknown option `{arg}`"),
                    });
                }
                if let Options::Validate(report) | Options::Resume(report) = options {
                    // A partial report may list a flag twice. Scan past a value
                    // if either declaration takes one, but validate against the first.
                    let scan = matches!(options, Options::Resume(_));
                    let known = report
                        .flags
                        .iter()
                        .find(|f| f.name == name && (!scan || f.value.is_some()));
                    let takes = known.and_then(|f| f.value.as_deref());
                    if takes.is_some() && value.is_none() {
                        value = args.next();
                    }
                    if scan {
                        continue;
                    }
                    match (known, takes, value) {
                        (None, _, _) => return Err(report.unknown_option(arg)),
                        (_, Some(what), None) => {
                            return Err(format!("--{name} needs a value: --{name} {what}"));
                        }
                        (_, None, Some(_)) => return Err(format!("--{name} takes no value")),
                        _ => {}
                    }
                }
                invocation
                    .flags
                    .push((name.to_owned(), value.map(str::to_owned)));
            }
            _ if arg.starts_with('-') && arg.len() > 1 => {
                return Err(format!("unknown option `{arg}`"));
            }
            _ if invocation.print.is_some() => prompt.push(arg),
            _ => {
                invocation.command = Some(arg.to_owned());
                break;
            }
        }
    }
    if matches!(options, Options::Resume(_)) {
        return Ok((invocation, own));
    }
    if let Some(text) = &mut invocation.print {
        prompt.extend(args);
        *text = prompt.join(" ");
    } else {
        if invocation.command.is_none() {
            invocation.command = args.next().map(str::to_owned);
        }
        invocation.arguments = args.map(str::to_owned).collect();
    }
    Ok((invocation, own))
}

/// Opens the lock file at `path` for writing, creating it when `create`.
/// Every lock between launchers and agents is such a file, held with
/// [`std::fs::File::try_lock`] or [`std::fs::File::lock`].
///
/// # Errors
///
/// When the file cannot be opened (or is missing and not `create`).
pub fn lock_file(path: &Path, create: bool) -> std::io::Result<std::fs::File> {
    let mut options = std::fs::File::options();
    fs::open(options.create(create).write(true).truncate(false), path)
}

/// Whether no live process holds the lock file at `path`: it is missing, or
/// it can be locked now. A failure that hides the answer counts as held.
pub fn is_free(path: &Path) -> bool {
    match lock_file(path, false) {
        Ok(lock) => lock.try_lock().is_ok(),
        Err(failure) => failure.kind() == std::io::ErrorKind::NotFound,
    }
}

/// Whether `name` can name a plugin's option or command: lowercase ASCII
/// letters, digits and dashes, starting with a letter.
pub fn is_name(name: &str) -> bool {
    name.starts_with(|c: char| c.is_ascii_lowercase())
        && name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
}

/// How `rig update` starts each line that says what it does, such as the
/// command it runs; `/update` shows each.
pub const UPDATE_SAYS: &str = "rig update: ";

/// How `rig build` starts its closing error, after `error: `, when it knows
/// the cause; `/reload` and `/update` show that line over cargo's errors.
pub const BUILD_SAYS: &str = "rig build: ";

/// The launcher's own first words, which no plugin's command may take.
pub const RESERVED_COMMANDS: &[&str] = &["build", "update", "plugin", "help", "help-agents"];

/// The command line that runs the launcher's own `command`, given in
/// place of an agent's command, with `arguments` after it: `rig`, the command
/// and the words it takes, as POSIX shell words. `plugin` takes every
/// word, `help` one, the others none; options before it are dropped.
fn launcher_command_line(command: &str, arguments: &[String]) -> String {
    let takes = match command {
        "plugin" => arguments.len(),
        "help" => 1,
        _ => 0,
    };
    ["rig", command]
        .into_iter()
        .chain(arguments.iter().take(takes).map(String::as_str))
        .map(shell_word)
        .collect::<Vec<_>>()
        .join(" ")
}

/// `word` as one POSIX shell word, for a command line rig shows to be
/// typed: as it is when plain, else single-quoted.
pub fn shell_word(word: &str) -> String {
    let plain = !word.is_empty()
        && word
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "-_./=:@+".contains(c));
    if plain {
        word.to_owned()
    } else {
        format!("'{}'", word.replace('\'', r"'\''"))
    }
}

/// The first line of a [`AgentDescription`] report.
const DESCRIBED_HEADER: &str = "rig-describe 1";

/// What a built agent's plugins add to the command line, as the agent
/// writes it when the launcher sets [`env::DESCRIBE`]: their commands,
/// their options and the secrets they ask for, and the plugins whose
/// agent-loop systems clash, for `rig plugin check --build`. The launcher
/// keeps one per build ([`Home::described`]) and reads the command line
/// against it.
///
/// The text form is a header line, then one line each, its fields separated by
/// tabs (shown here as `⇥`):
///
/// ```text
/// rig-describe 1
/// command ⇥ stats ⇥ - ⇥ headless ⇥ sessionless ⇥ Count the saved sessions
/// flag ⇥ remote ⇥ HOST:PATH ⇥ Work in a directory on another machine over SSH
/// secret ⇥ crypt ⇥ Passphrase for this machine's sessions
/// conflict ⇥ `a::APlugin` and `b::BPlugin`: a::count and b::reset, on b::Tally
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AgentDescription {
    /// The plugins' commands.
    pub commands: Vec<DescribedCommand>,
    /// The plugins' options, the fronts' included.
    pub flags: Vec<DescribedFlag>,
    /// The secrets the plugins ask for.
    pub secrets: Vec<DescribedSecret>,
    /// Each pair of systems of one agent-loop stage that use the same data
    /// with no order between them, one writing it, naming their plugins.
    pub conflicts: Vec<String>,
}

/// A plugin's command, `rig <name> <usage>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DescribedCommand {
    pub name: String,
    /// What its arguments are, such as `<tool> [path]`; may be empty.
    pub usage: String,
    /// Whether it runs on an interactive terminal; otherwise it runs
    /// headless, never restarted, its output passed through.
    pub terminal: bool,
    /// Whether its runs keep no session.
    pub sessionless: bool,
    /// What it does.
    pub help: String,
}

/// A plugin's option, `--name` or `--name VALUE`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DescribedFlag {
    pub name: String,
    /// What its value is, such as `ADDR`, when it takes one.
    pub value: Option<String>,
    /// What it does.
    pub help: String,
}

impl DescribedFlag {
    fn option(&self) -> String {
        match &self.value {
            Some(value) => format!("--{} {value}", self.name),
            None => format!("--{}", self.name),
        }
    }
}

/// A secret a plugin asks for, which reaches the agent as
/// [`secret_variable`] of its name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DescribedSecret {
    pub name: String,
    /// What to ask for.
    pub help: String,
}

/// Whether a report field is a `-` after any number of `\`: the empty
/// field's mark, or one escaped by a `\` more.
fn is_dash(field: &str) -> bool {
    field.trim_start_matches('\\') == "-"
}

impl AgentDescription {
    /// Reads a report. Without the header it is empty: a build from before
    /// commands, which has none. A record of a kind it does not know is
    /// skipped, and fields after those it knows are ignored, so a later
    /// version can add both.
    pub fn parse(text: &str) -> Self {
        let mut lines = text.lines();
        let mut described = Self::default();
        if lines.next() != Some(DESCRIBED_HEADER) {
            return described;
        }
        let given = |field: &str| match field {
            "-" => None,
            field if is_dash(field) => field.get(1..).map(str::to_owned),
            field => Some(field.to_owned()),
        };
        let mut fields: Vec<&str> = Vec::new();
        for line in lines {
            fields.clear();
            fields.extend(line.split('\t').take(6));
            match fields.as_slice() {
                ["command", name, usage, run, session, help, ..] => {
                    described.commands.push(DescribedCommand {
                        name: (*name).to_owned(),
                        usage: given(usage).unwrap_or_default(),
                        terminal: *run == "terminal",
                        sessionless: *session == "sessionless",
                        help: (*help).to_owned(),
                    });
                }
                ["flag", name, value, help, ..] => described.flags.push(DescribedFlag {
                    name: (*name).to_owned(),
                    value: given(value),
                    help: (*help).to_owned(),
                }),
                ["secret", name, help, ..] => described.secrets.push(DescribedSecret {
                    name: (*name).to_owned(),
                    help: (*help).to_owned(),
                }),
                ["conflict", conflict, ..] => described.conflicts.push((*conflict).to_owned()),
                // A record of a later version.
                _ => {}
            }
        }
        described
    }

    /// The report as text, which [`Self::parse`] reads back. Tabs and line
    /// breaks in a field become spaces. An empty usage or value name is
    /// written `-`, so a `-` of its own gets a `\` before it.
    pub fn write(&self) -> String {
        let mut report = format!("{DESCRIBED_HEADER}\n");
        let mut record = |kind: &str, fields: &[&str]| {
            report.push_str(kind);
            for &field in fields {
                report.push('\t');
                report.extend(field.chars().map(|ch| match ch {
                    '\t' | '\n' | '\r' => ' ',
                    _ => ch,
                }));
            }
            report.push('\n');
        };
        let or_dash = |field: &str| match field {
            "" => "-".to_owned(),
            field if is_dash(field) => format!("\\{field}"),
            field => field.to_owned(),
        };
        for command in &self.commands {
            let run = if command.terminal {
                "terminal"
            } else {
                "headless"
            };
            let session = if command.sessionless {
                "sessionless"
            } else {
                "session"
            };
            let usage = or_dash(&command.usage);
            record(
                "command",
                &[&command.name, &usage, run, session, &command.help],
            );
        }
        for flag in &self.flags {
            let value = or_dash(flag.value.as_deref().unwrap_or_default());
            record("flag", &[&flag.name, &value, &flag.help]);
        }
        for secret in &self.secrets {
            record("secret", &[&secret.name, &secret.help]);
        }
        for conflict in &self.conflicts {
            record("conflict", &[conflict]);
        }
        report
    }

    /// The command `name`, if a plugin adds it.
    pub fn command(&self, name: &str) -> Option<&DescribedCommand> {
        self.commands.iter().find(|command| command.name == name)
    }

    /// Reads the user's command line, without the launcher's own first
    /// word, against this agent, into the canonical [`Invocation`]. `-p`,
    /// `-m` and `-r` ([`Self::resume`]) are the launcher's; a plugin option
    /// takes a value as `--name=VALUE`, or as the next word when it takes
    /// one (`--name VALUE`); without `-p`, the first other word is a
    /// command, and every later word is its argument. An option or command
    /// no plugin adds, and a launcher's word as a command, are refused.
    pub fn invocation<S: AsRef<str>>(&self, args: &[S]) -> Result<Invocation, String> {
        let (invocation, _) = read_args(args, Options::Validate(self))?;
        if let Some(command) = &invocation.command {
            if RESERVED_COMMANDS.contains(&command.as_str()) {
                let line = launcher_command_line(command, &invocation.arguments);
                return Err(format!(
                    "`{command}` is the launcher's own command; run it as `{line}`"
                ));
            }
            if self.command(command).is_none() {
                return Err(format!(
                    "unknown command `{command}`; commands: {}",
                    self.command_names().join(", ")
                ));
            }
        }
        Ok(invocation)
    }

    /// The session `-r <id|name>` (or `--resume`) names on the command
    /// line `args`, read as [`Self::invocation`] reads it: wherever an
    /// option goes, so not after `--` or among a command's words. This
    /// build's options that take a value take the next word as theirs; an
    /// option it does not know takes none. `None` without `-r`, or when
    /// the command line cannot be read.
    pub fn resume<S: AsRef<str>>(&self, args: &[S]) -> Option<String> {
        read_args(args, Options::Resume(self)).ok()?.1.resume
    }

    /// Whether the command line `args` holds [`TERMINAL_OPTION`], read as
    /// [`Self::resume`] reads `-r`: wherever an option goes, so not after
    /// `--` or among a command's words.
    pub fn keeps_terminal<S: AsRef<str>>(&self, args: &[S]) -> bool {
        read_args(args, Options::Resume(self)).is_ok_and(|(_, own)| own.terminal)
    }

    /// Whether this build has the window view ([`WINDOW_FLAG`]).
    pub fn offers_window(&self) -> bool {
        self.flags
            .iter()
            .any(|flag| flag.name == WINDOW_FLAG && flag.value.is_none())
    }

    /// What `rig help` lists of the build: the plugins' commands, their
    /// options, and the secrets they ask for, each with the variable that
    /// gives it (never its value).
    pub fn usage(&self) -> String {
        let mut text = String::from("\nPlugin commands (of the last build):\n");
        if self.commands.is_empty() {
            text.push_str("  (none)\n");
        }
        for command in &self.commands {
            let usage = format!("rig {} {}", command.name, command.usage);
            text.push_str(&help_entry(usage.trim_end(), &command.help));
        }
        text.push_str("\nPlugin options (of the last build):\n");
        if self.flags.is_empty() {
            text.push_str("  (none)\n");
        }
        for flag in &self.flags {
            text.push_str(&help_entry(&flag.option(), &flag.help));
        }
        if !self.secrets.is_empty() {
            text.push_str("\nPlugin secrets (of the last build), asked for when not set:\n");
        }
        for secret in &self.secrets {
            let variable = secret_variable(&secret.name);
            text.push_str(&help_entry(&variable, &secret.help));
        }
        text
    }

    /// The launcher's commands, then the plugins'.
    pub fn command_names(&self) -> Vec<&str> {
        RESERVED_COMMANDS
            .iter()
            .copied()
            .chain(self.commands.iter().map(|command| command.name.as_str()))
            .collect()
    }

    /// Why `flag` is refused, with the options there are.
    fn unknown_option(&self, flag: &str) -> String {
        let options: Vec<String> = ["-p", "-m"]
            .into_iter()
            .map(str::to_owned)
            .chain(self.flags.iter().map(DescribedFlag::option))
            .collect();
        let unknown = format!("unknown option {flag}; options: {}", options.join(", "));
        if flag.strip_prefix("--") == Some(WINDOW_FLAG) {
            return format!(
                "{unknown}\n--{WINDOW_FLAG} needs the window view, which this build is \
                 without: `rig plugin enable rig_tui::WindowPlugin` turns it on (Linux only)"
            );
        }
        unknown
    }
}

/// A line of `rig help`: `name`, then `help` from the 26th column, as the
/// launcher's own lines are, or on the next line there when `name` leaves
/// no gap before it.
fn help_entry(name: &str, help: &str) -> String {
    const COLUMN: usize = 25;
    let name = format!("  {name}");
    if name.chars().count() + 2 <= COLUMN {
        format!("{name:<COLUMN$}{help}\n")
    } else {
        format!("{name}\n{:COLUMN$}{help}\n", "")
    }
}

#[cfg(test)]
mod tests;
