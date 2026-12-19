//! The `rig mux` command line: the environment's identity, the list of its
//! sessions, and the start of a holder, waited for until its owner's
//! socket takes a connection.

use std::error::Error;
use std::ffi::OsString;
use std::fs::OpenOptions;
use std::io::{Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ExitCode, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use rig_harness_protocol::launch::{AbsPath, Carry, Launch};
use rig_harness_protocol::{Home, REFUSED_EXIT_CODE, SessionId, fs};

use super::{HOLDER, OWNER_FLAG, bridge, holder, make_private, root, session_dir};

pub(super) const USAGE: &str = "\
Usage: rig mux [--environment <id>] list | new [directory] | attach <id|name> | bridge <id>

  list               The environment, then each session that runs or can be
                     resumed: state, id, directory and name, tab-separated.
  new [directory]    Start a session in the directory (default: this one)
                     that stays when this command ends, and pass stdin and
                     stdout to it.
  attach <id|name>   Pass stdin and stdout to the session, starting it again
                     first when it is saved and not running.
  bridge <id>        The same, only for a session that runs now.
  --environment <id> Refuse, before anything starts, unless this RIG_HOME is
                     the environment with that id (`rig mux list` says it).
";

/// The version of what `rig mux` writes to stdout.
pub(super) const PROTOCOL: u32 = 1;

/// The exit code when the session has no owner to reach.
pub(super) const NO_OWNER_EXIT_CODE: u8 = 3;

/// The exit code when the environment is not the one asked for.
pub(super) const WRONG_ENVIRONMENT_EXIT_CODE: u8 = 4;

/// How long a holder is given to build its agent and open its socket.
const START_WAIT: Duration = Duration::from_secs(600);

/// How often a starting holder is looked at.
const POLL: Duration = Duration::from_millis(50);

/// The holder's log in a session's directory.
const LOG: &str = "holder.log";

/// Why `rig mux` did not pass a stream.
#[derive(Debug)]
pub(super) enum Failure {
    /// A command line it does not take.
    Usage(String),
    /// The session has no owner to reach, and none is started.
    NoOwner(String),
    /// The environment is not the one `--environment` names.
    Environment(String),
    Other(Box<dyn Error>),
}

impl From<std::io::Error> for Failure {
    fn from(failure: std::io::Error) -> Self {
        Self::Other(failure.into())
    }
}

impl From<String> for Failure {
    fn from(failure: String) -> Self {
        Self::Other(failure.into())
    }
}

/// What the command line asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Request<'a> {
    List,
    New(Option<&'a str>),
    Attach(&'a str),
    Bridge(&'a str),
}

/// The environment `args` pin, if any, and what they ask for.
pub(super) fn parse<'a>(args: &[&'a str]) -> Result<(Option<&'a str>, Request<'a>), Failure> {
    let (environment, rest) = match args {
        ["--environment", id, rest @ ..] => (Some(*id), rest),
        [first, rest @ ..] if first.starts_with("--environment=") => {
            (first.strip_prefix("--environment="), rest)
        }
        rest => (None, rest),
    };
    let request = match rest {
        ["list"] => Request::List,
        ["new"] => Request::New(None),
        ["new", directory] => Request::New(Some(*directory)),
        ["attach", session] => Request::Attach(session),
        ["bridge", session] => Request::Bridge(session),
        [] => return Err(Failure::Usage("`rig mux` needs a command".to_owned())),
        [command, ..] => {
            return Err(Failure::Usage(format!(
                "`rig mux` does not take `{}` so",
                command.escape_debug()
            )));
        }
    };
    Ok((environment, request))
}

/// `rig mux <args>` ([`super::run`]).
pub(super) fn run(launch: &Launch, args: &[&str]) -> Result<ExitCode, Box<dyn Error>> {
    let code = match serve(launch, args) {
        Ok(()) => return Ok(ExitCode::SUCCESS),
        Err(Failure::Other(failure)) => return Err(failure),
        Err(Failure::Usage(why)) => {
            eprintln!("rig: {why}\n{USAGE}");
            REFUSED_EXIT_CODE
        }
        Err(Failure::NoOwner(why)) => {
            eprintln!("rig: {why}");
            NO_OWNER_EXIT_CODE
        }
        Err(Failure::Environment(why)) => {
            eprintln!("rig: {why}");
            WRONG_ENVIRONMENT_EXIT_CODE
        }
    };
    Ok(ExitCode::from(code))
}

fn serve(launch: &Launch, args: &[&str]) -> Result<(), Failure> {
    let (pinned, request) = parse(args)?;
    let home = &launch.home();
    let environment = environment(home, pinned)?;
    let (session, stream) = match request {
        Request::List => {
            list(home, &environment, &mut std::io::stdout().lock())?;
            return Ok(());
        }
        Request::New(directory) => create(launch, home, directory)?,
        Request::Attach(wanted) => {
            let session = resolve(home, wanted)?;
            let deadline = Instant::now() + START_WAIT;
            let stream = open(launch, home, &session, None, deadline)?;
            (session, stream)
        }
        Request::Bridge(wanted) => {
            let session: SessionId = wanted.parse().map_err(Failure::Usage)?;
            let stream = connect(home, &session).map_err(|why| {
                Failure::NoOwner(format!(
                    "session {session} has no owner at {}: {why}",
                    socket(home, &session).display()
                ))
            })?;
            (session, stream)
        }
    };
    let mut output = std::io::stdout();
    header(&mut output, home, &session, &environment)?;
    bridge::pass(&stream, std::io::stdin(), output)?;
    Ok(())
}

/// The line before the owner's bytes: the session reached, the directory
/// it runs in and the environment.
pub(super) fn header(
    output: &mut impl Write,
    home: &Home,
    session: &SessionId,
    environment: &str,
) -> std::io::Result<()> {
    let directory = home.session(session).saved_directory().ok().flatten();
    let directory = directory.map(|directory| escape(&directory.to_string_lossy()));
    writeln!(
        output,
        "rig-mux\t{PROTOCOL}\t{session}\t{}\t{environment}",
        directory.unwrap_or_default()
    )?;
    output.flush()
}

/// `text` as one field of a line ([`super`]).
pub(super) fn escape(text: &str) -> String {
    let mut field = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '\\' => field.push_str("\\\\"),
            '\t' => field.push_str("\\t"),
            '\n' => field.push_str("\\n"),
            '\r' => field.push_str("\\r"),
            c => field.push(c),
        }
    }
    field
}

/// The file of the environment's identity.
pub(super) fn environment_file(home: &Home) -> PathBuf {
    root(home).join("environment")
}

/// The identity in `file`: `None` when there is no file.
fn read_environment(file: &Path) -> std::io::Result<Option<String>> {
    let Some(text) = fs::optional(fs::read_to_string(file))? else {
        return Ok(None);
    };
    let id = text.trim();
    if id.is_empty() || !id.chars().all(|c| c.is_ascii_hexdigit()) {
        let why = format!("{} does not hold an environment id", file.display());
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, why));
    }
    Ok(Some(id.to_owned()))
}

/// This home's identity as an environment: random, made the first time it
/// is asked for and the same ever after, so a client can tell this home
/// from another one answering at the same address. With `pinned`, nothing
/// is made: it is that identity or a refusal.
pub(super) fn environment(home: &Home, pinned: Option<&str>) -> Result<String, Failure> {
    let file = environment_file(home);
    if let Some(expected) = pinned {
        return match read_environment(&file)? {
            Some(id) if id == expected => Ok(id),
            Some(id) => Err(Failure::Environment(format!(
                "this environment is {id}, not {}",
                expected.escape_debug()
            ))),
            None => Err(Failure::Environment(format!(
                "this environment has no id yet, so it is not {}",
                expected.escape_debug()
            ))),
        };
    }
    if let Some(id) = read_environment(&file)? {
        return Ok(id);
    }
    make_private(&root(home))?;
    let mut random = [0_u8; 16];
    fs::open(OpenOptions::new().read(true), "/dev/urandom")?.read_exact(&mut random)?;
    let id: String = random.iter().map(|byte| format!("{byte:02x}")).collect();
    // Written whole beside the file, then linked: of two processes only
    // one names the environment, and neither reads half an id.
    let staged = root(home).join(format!(".environment.{}", std::process::id()));
    fs::optional(fs::remove_file(&staged))?;
    let mut options = OpenOptions::new();
    options.write(true).create_new(true).mode(0o600);
    fs::open(&options, &staged)?.write_all(format!("{id}\n").as_bytes())?;
    let linked = fs::hard_link(&staged, &file);
    fs::remove_file(&staged).ok();
    match linked {
        Ok(()) => Ok(id),
        Err(taken) if taken.kind() == std::io::ErrorKind::AlreadyExists => {
            Ok(read_environment(&file)?.ok_or(taken)?)
        }
        Err(failure) => Err(failure.into()),
    }
}

/// Whether a session can be reached, as `rig mux list` says it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum State {
    /// Its owner's socket takes connections.
    Running,
    /// A holder runs it, and its socket takes none: the agent is being
    /// built, starting or reloading.
    Held,
    /// Saved, and no launcher runs it: `attach` starts it.
    Resumable,
    /// A launcher that is no holder runs it, so it cannot be attached.
    Busy,
}

impl State {
    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Held => "held",
            Self::Resumable => "resumable",
            Self::Busy => "busy",
        }
    }
}

/// The socket of `session`'s owner.
pub(super) fn socket(home: &Home, session: &SessionId) -> PathBuf {
    session_dir(home, session).join("agent.sock")
}

fn connect(home: &Home, session: &SessionId) -> std::io::Result<UnixStream> {
    UnixStream::connect(socket(home, session))
}

/// Whether a process `pid` is there.
fn alive(pid: u32) -> bool {
    let Ok(pid) = libc::pid_t::try_from(pid) else {
        return false;
    };
    if pid <= 0 {
        return false;
    }
    // SAFETY: `kill` takes plain integers, and signal 0 sends nothing.
    let sent = unsafe { libc::kill(pid, 0) };
    sent == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

/// Whether a living launcher recorded that it holds `session` for an owner
/// front. Records of launchers that are gone are removed.
fn held(home: &Home, session: &SessionId) -> bool {
    let mut held = false;
    let records = fs::read_dir(session_dir(home, session));
    for entry in records.into_iter().flatten().flatten() {
        let name = entry.file_name();
        let pid = name
            .to_str()
            .and_then(|name| name.strip_prefix(HOLDER))
            .and_then(|pid| pid.parse::<u32>().ok());
        let Some(pid) = pid else {
            continue;
        };
        if alive(pid) {
            held = true;
        } else {
            fs::remove_file(entry.path()).ok();
        }
    }
    held
}

/// The state of a `session` whose socket takes no connection; `None` when
/// it neither runs nor is saved.
pub(super) fn unconnected(home: &Home, session: &SessionId) -> Option<State> {
    let dir = home.session(session);
    if dir.runs_elsewhere() {
        Some(if held(home, session) {
            State::Held
        } else {
            State::Busy
        })
    } else if dir.is_saved() && !dir.is_deleting() {
        Some(State::Resumable)
    } else {
        None
    }
}

/// The sessions `RIG_HOME/mux` has a directory of.
fn muxed(home: &Home) -> Vec<SessionId> {
    fs::read_dir(root(home))
        .into_iter()
        .flatten()
        .filter_map(|entry| entry.ok()?.file_name().to_str()?.parse().ok())
        .collect()
}

/// Writes the environment's line and one per session that runs or is
/// saved, by id ([`super`]). It connects to each owner's socket and closes
/// the connection unused.
pub(super) fn list(home: &Home, environment: &str, output: &mut impl Write) -> std::io::Result<()> {
    writeln!(
        output,
        "rig-mux\t{PROTOCOL}\t{}\t{}\t{environment}",
        escape(crate::LONG_VERSION),
        escape(&home.root().to_string_lossy())
    )?;
    let saved = home.saved_sessions().into_iter().map(|(id, _)| id);
    let mut sessions: Vec<SessionId> = saved.chain(muxed(home)).collect();
    sessions.sort_by(|a, b| a.as_str().cmp(b.as_str()));
    sessions.dedup();
    for session in &sessions {
        let state = match connect(home, session) {
            Ok(_) => Some(State::Running),
            Err(_) => unconnected(home, session),
        };
        let Some(state) = state else {
            continue;
        };
        let dir = home.session(session);
        let directory = dir.saved_directory().ok().flatten();
        let directory = directory.map(|directory| escape(&directory.to_string_lossy()));
        let name = dir.name().ok().flatten().map(|name| escape(&name));
        writeln!(
            output,
            "{}\t{session}\t{}\t{}",
            state.as_str(),
            directory.unwrap_or_default(),
            name.unwrap_or_default()
        )?;
    }
    output.flush()
}

/// The session `wanted` names: one that runs or is saved by its id, else a
/// saved one by its name.
fn resolve(home: &Home, wanted: &str) -> Result<SessionId, Failure> {
    if let Ok(session) = wanted.parse::<SessionId>()
        && (socket(home, &session).exists() || unconnected(home, &session).is_some())
    {
        return Ok(session);
    }
    home.find(wanted).map_err(Failure::NoOwner)
}

/// A holder this process started, until its owner's socket opens.
struct Started {
    child: Child,
    /// What it and its agent write.
    log: PathBuf,
    /// The record written for it, that it holds its session.
    record: Option<PathBuf>,
}

/// Starts a holder: this launcher again, in a session of its own with no
/// terminal, running the owner front of `resume` or of a new session in
/// `directory`. It gets this launch's home, source and secrets, and
/// nothing a launcher hands on to the next. Its output goes to a log.
fn start(
    launch: &Launch,
    home: &Home,
    resume: Option<&SessionId>,
    directory: Option<&Path>,
) -> std::io::Result<Started> {
    let log = match resume {
        Some(session) => {
            let dir = session_dir(home, session);
            make_private(&dir)?;
            dir.join(LOG)
        }
        None => {
            make_private(&root(home))?;
            root(home).join(format!("start-{}.log", std::process::id()))
        }
    };
    let mut next = launch.clone();
    next.carry = Carry::default();
    next.terminal = false;
    if let Some(directory) = directory {
        next.here = Some(AbsPath::new(directory)?);
    }
    let resume_args = resume.map(|session| ["--resume".into(), OsString::from(session.as_str())]);
    next.args = (resume_args.into_iter().flatten())
        .chain([OsString::from(format!("--{OWNER_FLAG}"))])
        .collect();
    let mut options = OpenOptions::new();
    options.create(true).append(true).mode(0o600);
    let output = fs::open(&options, &log)?;
    let mut command = next.reexec();
    command
        // What a client that runs `rig mux` was told is not the holder's.
        .env_remove(rig_harness_protocol::env::RUN)
        .stdin(Stdio::null())
        .stdout(output.try_clone()?)
        .stderr(output);
    // SAFETY: the closure runs in the forked child before `exec` and only
    // calls `setsid`, which is async-signal-safe, and reads `errno`.
    unsafe {
        command.pre_exec(|| {
            if libc::setsid() == -1 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let launcher: &Path = launch.launcher.as_ref();
    let child = command.spawn().map_err(fs::named("start", launcher))?;
    let record = resume.map(|session| holder(home, session, child.id()));
    if let Some(record) = &record {
        // Best effort: without it another `attach` only fails sooner.
        fs::write(record, "").ok();
    }
    Ok(Started { child, log, record })
}

/// A new session's holder, started in `directory` or else in the
/// launcher's, waited for until it says which session it holds and then
/// until that session's socket opens.
fn create(
    launch: &Launch,
    home: &Home,
    directory: Option<&str>,
) -> Result<(SessionId, UnixStream), Failure> {
    let directory = match directory {
        Some(directory) => AbsPath::new(directory)?,
        None => launch.here.clone().ok_or_else(|| {
            "the directory `rig mux new` runs in is gone; name the session's".to_owned()
        })?,
    };
    let directory: &Path = directory.as_ref();
    if !directory.is_dir() {
        return Err(format!("{} is not a directory", directory.display()).into());
    }
    let deadline = Instant::now() + START_WAIT;
    let mut started = start(launch, home, None, Some(directory))?;
    let pid = started.child.id();
    let session = loop {
        // Only a launcher that holds the session's lock is this one, not
        // an earlier process of the same id that left its record.
        let announced = muxed(home).into_iter().find(|session| {
            holder(home, session, pid).exists() && home.session(session).runs_elsewhere()
        });
        if let Some(session) = announced {
            break session;
        }
        if let Some(status) = started.child.try_wait()? {
            return Err(format!(
                "the holder of the new session stopped during startup ({status}); its log is {}",
                started.log.display()
            )
            .into());
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "the holder of the new session (process {pid}) started no agent within {} s; \
                 its log is {}",
                START_WAIT.as_secs(),
                started.log.display()
            )
            .into());
        }
        std::thread::sleep(POLL);
    };
    let kept = session_dir(home, &session).join(LOG);
    if fs::rename(&started.log, &kept).is_ok() {
        started.log = kept;
    }
    started.record = Some(holder(home, &session, pid));
    let stream = open(launch, home, &session, Some(started), deadline)?;
    Ok((session, stream))
}

/// A connection to `session`'s owner, waited for until `deadline` while a
/// holder runs the session: `started`, another's, or the one started here
/// when the session is saved and nothing runs it. Of several processes
/// that start one, the session's lock lets one holder live, and the others
/// wait for it.
fn open(
    launch: &Launch,
    home: &Home,
    session: &SessionId,
    mut started: Option<Started>,
    deadline: Instant,
) -> Result<UnixStream, Failure> {
    let mut failed: Option<(ExitStatus, PathBuf)> = None;
    loop {
        if let Ok(stream) = connect(home, session) {
            if let Some(Started { mut child, .. }) = started {
                // The holder outlives this process; until then, its exit
                // is collected.
                std::thread::spawn(move || child.wait().ok());
            }
            return Ok(stream);
        }
        if let Some(mut ours) = started.take() {
            match ours.child.try_wait()? {
                None => started = Some(ours),
                Some(status) => {
                    if let Some(record) = &ours.record {
                        fs::remove_file(record).ok();
                    }
                    failed = Some((status, ours.log));
                }
            }
        }
        if started.is_none() {
            match (unconnected(home, session), &failed) {
                (Some(State::Held | State::Running), _) => {}
                (_, Some((status, log))) => {
                    return Err(format!(
                        "the holder of session {session} stopped during startup ({status}); \
                         its log is {}",
                        log.display()
                    )
                    .into());
                }
                (Some(State::Resumable), None) => {
                    started = Some(start(launch, home, Some(session), None)?);
                }
                (Some(State::Busy), None) => {
                    return Err(Failure::NoOwner(format!(
                        "session {session} is open in a rig that is not a mux owner"
                    )));
                }
                (None, None) => {
                    return Err(Failure::NoOwner(format!(
                        "no running or saved session {session}"
                    )));
                }
            }
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "session {session} did not open {} within {} s; its holder's log is {}",
                socket(home, session).display(),
                START_WAIT.as_secs(),
                session_dir(home, session).join(LOG).display()
            )
            .into());
        }
        std::thread::sleep(POLL);
    }
}
