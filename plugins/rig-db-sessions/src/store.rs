//! The sessions of one database, reached synchronously: [`DbSessions`]
//! connects once, from a runtime thread of its own, and opens each
//! session's [`BlockingStore`] as a scope of that connection. Every call is
//! written through before it returns and waits at most [`BUDGET`] in all,
//! connecting included, on that thread: the caller's thread never runs a
//! runtime, so it may itself be one's.
//!
//! A SQLite file is made, with its tables, by the first write: until then
//! a read finds no session and leaves no file, so a store that is only
//! read, as by `rig replay` or `/resume`, changes nothing on disk.

use std::fs;
use std::future::Future;
use std::io::{self, Write as _};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use rig_harness::harness_protocol::SessionDir;
use rig_harness::host::session::{BACKEND_MARKER, read_backend_marker};
use rig_harness::prelude::StoreOpener;
use rig_memory::{AsyncStore, Files, LogWriteError, Store};
use rig_postgres::PostgresSessionStore;
use rig_sqlite::SqliteSessionStore;
use sqlx::postgres::{PgConnectOptions, PgPoolOptions};
use tokio_rusqlite::{Connection, OpenFlags};

use crate::config::DbBackend;

/// How long a call waits for the database, connecting included: well
/// inside the launcher's grace for an agent to stop.
pub const BUDGET: Duration = Duration::from_secs(5);

/// How long a SQLite writer waits for another process's lock.
const BUSY_TIMEOUT_MS: u32 = 5000;

/// The most of a marker's database an error shows.
const SHOWN_MAX: usize = 256;

/// Maximum length of a `BACKEND_MARKER` payload (matches `read_backend_marker`).
const MARKER_MAX: usize = 4096;

/// Per-process sequence for unique staging filenames during atomic marker publish.
static MARKER_SEQ: AtomicU64 = AtomicU64::new(0);

/// The sessions of one database. Cloning the [`StoreOpener`] it makes
/// shares the one connection.
pub struct DbSessions {
    backend: DbBackend,
    scrub: Scrub,
    state: Mutex<State>,
}

/// The runtime thread and the unscoped database, once started and
/// connected.
#[derive(Default)]
struct State {
    runtime: Option<Arc<DbRuntime>>,
    db: Option<Db>,
    writable: bool,
}

impl DbSessions {
    /// The sessions in `backend`, not yet connected to.
    pub fn new(backend: DbBackend) -> Arc<Self> {
        let scrub = Scrub {
            shown: backend.to_string(),
            hidden: backend.hidden(),
        };
        Arc::new(Self {
            backend,
            scrub,
            state: Mutex::new(State::default()),
        })
    }

    /// The [`StoreOpener`] that opens each session's store here.
    pub fn store_opener(self: &Arc<Self>) -> StoreOpener {
        let sessions = self.clone();
        StoreOpener::new(move |dir| Ok(Arc::new(sessions.open(dir)?)))
    }

    /// The store of the session in `dir`, connecting first to a database
    /// that exists. A directory that does not exist is fine, as for a
    /// session another machine started.
    ///
    /// # Errors
    ///
    /// When `dir` is no session's, another storage or database keeps the
    /// session (its marker or its own logs say so), or the database cannot
    /// be reached.
    pub fn open(self: &Arc<Self>, dir: &SessionDir) -> io::Result<BlockingStore> {
        let invalid = || io::Error::new(io::ErrorKind::InvalidInput, "not a session directory");
        let id = dir.id().ok_or_else(invalid)?;
        check_marker(dir.path(), &self.marker())?;
        let store = BlockingStore {
            sessions: self.clone(),
            id: id.as_str().to_owned(),
            marker: Marker {
                dir: dir.path().to_owned(),
                written: AtomicBool::new(false),
            },
        };
        store.db(false, Instant::now() + BUDGET)?;
        Ok(store)
    }

    /// What this database's sessions' [`BACKEND_MARKER`] holds.
    fn marker(&self) -> String {
        format!("{} {}", self.backend.kind(), self.backend.identity())
    }

    /// The runtime and the unscoped database, connected once by
    /// `deadline`; `None` for a SQLite database not made yet, which only
    /// `create` makes.
    fn connected(
        &self,
        create: bool,
        deadline: Instant,
    ) -> io::Result<Option<(Arc<DbRuntime>, Db)>> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let (Some(runtime), Some(db)) = (&state.runtime, &state.db)
            && (!create || state.writable)
        {
            return Ok(Some((runtime.clone(), db.clone())));
        }
        if let DbBackend::Sqlite { path } = &self.backend
            && !create
            && !exists(path)?
        {
            return Ok(None);
        }
        let runtime = match &state.runtime {
            Some(runtime) => runtime.clone(),
            None => {
                let runtime = Arc::new(DbRuntime::start(deadline)?);
                state.runtime = Some(runtime.clone());
                runtime
            }
        };
        let Some(db) = runtime.run(connect(self.backend.clone(), create), deadline)?? else {
            return Ok(None);
        };
        state.db = Some(db.clone());
        if create {
            state.writable = true;
        }
        Ok(Some((runtime, db)))
    }
}

/// Whether `path` exists, an error aside.
fn exists(path: &Path) -> io::Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(failure) if failure.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(failure) => Err(failure),
    }
}

/// Connects to `backend`. With `create` it makes a missing SQLite file and
/// the store's tables; without, `None` for a SQLite file without them.
async fn connect(backend: DbBackend, create: bool) -> io::Result<Option<Db>> {
    match backend {
        DbBackend::Sqlite { path } => {
            if create {
                create_private(&path)?;
            }
            // Never makes the file: a read of one removed meanwhile fails.
            let flags = OpenFlags::SQLITE_OPEN_READ_WRITE
                | OpenFlags::SQLITE_OPEN_NO_MUTEX
                | OpenFlags::SQLITE_OPEN_URI;
            let conn = Connection::open_with_flags(&path, flags)
                .await
                .map_err(io::Error::other)?;
            let made = conn
                .call(move |conn| {
                    conn.busy_timeout(Duration::from_millis(BUSY_TIMEOUT_MS.into()))?;
                    if create {
                        // Readers and a writer of other processes then run
                        // side by side; the mode stays with the file.
                        conn.query_row("PRAGMA journal_mode = WAL", [], |_| Ok(()))?;
                        return Ok(true);
                    }
                    let tables: u32 = conn.query_row(
                        "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name IN \
                         ('rig_memory_logs', 'rig_memory_log_chunks', 'rig_memory_files')",
                        [],
                        |row| row.get(0),
                    )?;
                    Ok(tables == 3)
                })
                .await
                .map_err(io::Error::other)?;
            if !made {
                return Ok(None);
            }
            SqliteSessionStore::open(conn)
                .await
                .map(|db| Some(Db::Sqlite(db)))
        }
        DbBackend::Postgres { url, .. } => {
            let options = PgConnectOptions::from_str(url.expose()).map_err(io::Error::other)?;
            let pool = PgPoolOptions::new()
                .max_connections(4)
                .acquire_timeout(BUDGET)
                .connect_with(options)
                .await
                .map_err(io::Error::other)?;
            if !create {
                let (made,): (bool,) = sqlx::query_as(
                    "SELECT count(*) = 3 FROM pg_catalog.pg_tables
                     WHERE schemaname = current_schema()
                     AND tablename IN ('rig_memory_logs', 'rig_memory_log_chunks', 'rig_memory_files')",
                )
                .fetch_one(&pool)
                .await
                .map_err(io::Error::other)?;
                if !made {
                    return Ok(None);
                }
            }
            let db = PostgresSessionStore::open(pool).await?;
            Ok(Some(Db::Postgres(db)))
        }
    }
}

/// Makes the SQLite file at `path`, and its directory, readable by this
/// user alone, as the sessions in it are, unless it exists.
fn create_private(path: &Path) -> io::Result<()> {
    if let Some(dir) = path.parent().filter(|dir| !dir.as_os_str().is_empty()) {
        let mut builder = fs::DirBuilder::new();
        builder.recursive(true);
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
        builder.create(dir)?;
    }
    let mut options = fs::OpenOptions::new();
    options.create(true).append(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options.open(path).map(drop)
}

/// Refuses the session in `dir` unless its [`BACKEND_MARKER`] is
/// `expected`, or it has none and no directory store's `logs` or `files`.
pub(crate) fn check_marker(dir: &Path, expected: &str) -> io::Result<()> {
    let Some(found) = read_backend_marker(dir)? else {
        if dir.join("logs").is_dir() || dir.join("files").is_dir() {
            let why = "session uses 'files' storage; turn rig-db-sessions off to open it";
            return Err(io::Error::new(io::ErrorKind::Unsupported, why));
        }
        return Ok(());
    };
    if found == expected {
        return Ok(());
    }
    let kind = |marker: &str| -> String {
        (marker.chars())
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '-')
            .take(32)
            .collect()
    };
    let (found_kind, expected_kind) = (kind(&found), kind(expected));
    let why = if found_kind == expected_kind {
        let database = found.get(found_kind.len()..).unwrap_or_default().trim();
        let database: String = database.chars().take(SHOWN_MAX).collect();
        format!(
            "session is kept in another {found_kind} database ({database}); name that one with \
             --session-db to open it"
        )
    } else {
        format!(
            "session uses '{found_kind}' storage; enable rig-db-sessions with that backend to open it"
        )
    };
    Err(io::Error::new(io::ErrorKind::Unsupported, why))
}

/// The thread that runs every database call, one at a time, on a runtime
/// of its own. It ends once the last handle to it is dropped.
pub(crate) struct DbRuntime {
    jobs: Sender<Job>,
}

/// A call, run on the runtime thread unless its caller stopped waiting.
struct Job {
    deadline: Instant,
    work: Box<dyn FnOnce(Option<&tokio::runtime::Runtime>) + Send>,
}

/// Why a call has no answer: it panicked, or the runtime thread is gone.
fn stopped() -> io::Error {
    io::Error::other("the session database call failed: its thread stopped or the call panicked")
}

fn timed_out() -> io::Error {
    io::Error::new(
        io::ErrorKind::TimedOut,
        format!("no answer within {} seconds", BUDGET.as_secs()),
    )
}

impl DbRuntime {
    /// Starts the thread and its runtime, waiting until `deadline`.
    pub(crate) fn start(deadline: Instant) -> io::Result<Self> {
        let (jobs, queue) = mpsc::channel::<Job>();
        let (ready, started) = mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name("rig-db-sessions".to_owned())
            .spawn(move || {
                let runtime = tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(1)
                    .thread_name("rig-db-sessions-io")
                    .enable_all()
                    .build();
                let runtime = match runtime {
                    Ok(runtime) => runtime,
                    Err(failure) => {
                        ready.send(Err(failure)).ok();
                        return;
                    }
                };
                ready.send(Ok(())).ok();
                for job in queue {
                    // Its caller stopped waiting: signal timeout and never run late.
                    if Instant::now() >= job.deadline {
                        (job.work)(None);
                        continue;
                    }
                    // A panic fails its own call, whose answer is dropped,
                    // and leaves the thread to run the next.
                    catch_unwind(AssertUnwindSafe(|| (job.work)(Some(&runtime)))).ok();
                }
            })?;
        let wait = deadline.saturating_duration_since(Instant::now());
        match started.recv_timeout(wait) {
            Ok(started) => started?,
            Err(mpsc::RecvTimeoutError::Timeout) => return Err(timed_out()),
            Err(mpsc::RecvTimeoutError::Disconnected) => return Err(stopped()),
        }
        Ok(Self { jobs })
    }

    /// The output of `work`, run on the runtime thread until `deadline`;
    /// the caller waits on a channel, never on a runtime, and never past
    /// `deadline`. A call that has not started by then never does.
    pub(crate) fn run<T: Send + 'static>(
        &self,
        work: impl Future<Output = T> + Send + 'static,
        deadline: Instant,
    ) -> io::Result<T> {
        let (reply, answer) = mpsc::sync_channel(1);
        let work = Box::new(move |runtime: Option<&tokio::runtime::Runtime>| {
            let Some(runtime) = runtime else {
                reply.send(Err(())).ok();
                return;
            };
            // The timer is made inside the runtime, which it needs.
            let until = tokio::time::Instant::from_std(deadline);
            let done = runtime
                .block_on(async move { tokio::time::timeout_at(until, work).await })
                .map_err(|_| ());
            reply.send(done).ok();
        });
        self.jobs
            .send(Job { deadline, work })
            .map_err(|_| stopped())?;
        let wait = deadline.saturating_duration_since(Instant::now());
        match answer.recv_timeout(wait) {
            Ok(Ok(output)) => Ok(output),
            Ok(Err(_)) | Err(mpsc::RecvTimeoutError::Timeout) => Err(timed_out()),
            Err(mpsc::RecvTimeoutError::Disconnected) => Err(stopped()),
        }
    }
}

/// A database's sessions, or one of them.
#[derive(Clone)]
enum Db {
    Sqlite(SqliteSessionStore),
    Postgres(PostgresSessionStore),
}

impl Db {
    /// The session `id` of this database.
    fn session(&self, id: &str) -> io::Result<Self> {
        match self {
            Self::Sqlite(db) => db.session(id).map(Self::Sqlite),
            Self::Postgres(db) => db.session(id).map(Self::Postgres),
        }
    }

    async fn destroy_async(&self) -> io::Result<()> {
        match self {
            Self::Sqlite(db) => db.destroy_async().await,
            Self::Postgres(db) => db.destroy_async().await,
        }
    }
}

/// Each call goes to the backend's own store.
macro_rules! both {
    ($self:ident, $db:ident => $call:expr) => {
        match $self {
            Db::Sqlite($db) => $call.await,
            Db::Postgres($db) => $call.await,
        }
    };
}

impl AsyncStore for Db {
    async fn logs_async(&self) -> io::Result<Vec<String>> {
        both!(self, db => db.logs_async())
    }

    async fn files_async(&self) -> io::Result<Vec<String>> {
        both!(self, db => db.files_async())
    }

    async fn append_file_async(&self, name: &str, bytes: &[u8]) -> io::Result<()> {
        both!(self, db => db.append_file_async(name, bytes))
    }

    async fn remove_file_async(&self, name: &str) -> io::Result<()> {
        both!(self, db => db.remove_file_async(name))
    }

    async fn read_log_async(&self, name: &str) -> io::Result<Vec<u8>> {
        both!(self, db => db.read_log_async(name))
    }

    async fn append_log_async(
        &self,
        name: &str,
        len: u64,
        bytes: &[u8],
    ) -> Result<(), LogWriteError> {
        both!(self, db => db.append_log_async(name, len, bytes))
    }

    async fn replace_log_async(
        &self,
        name: &str,
        len: u64,
        bytes: &[u8],
    ) -> Result<(), LogWriteError> {
        both!(self, db => db.replace_log_async(name, len, bytes))
    }

    async fn read_file_async(&self, name: &str) -> io::Result<Vec<u8>> {
        both!(self, db => db.read_file_async(name))
    }

    async fn write_file_async(&self, name: &str, bytes: &[u8]) -> io::Result<()> {
        both!(self, db => db.write_file_async(name, bytes))
    }
}

/// Turns a database error into one that names the database as it may be
/// shown, with nothing of its URL or password.
pub(crate) struct Scrub {
    /// The database as shown, such as `postgres://app@db:5432/rig`.
    pub(crate) shown: String,
    /// What must never be shown, longest first, so a secret that holds
    /// another is replaced whole.
    pub(crate) hidden: Vec<String>,
}

impl Scrub {
    /// `failure`, safe to show; a plain "not found" stays as it is, as
    /// callers ask for that kind.
    pub(crate) fn error(&self, failure: io::Error) -> io::Error {
        if failure.get_ref().is_none() {
            return failure;
        }
        let said = (self.hidden.iter()).fold(failure.to_string(), |said, hidden| {
            said.replace(hidden.as_str(), "[redacted]")
        });
        io::Error::new(failure.kind(), format!("{}: {said}", self.shown))
    }

    fn write(&self, failure: LogWriteError) -> LogWriteError {
        match failure {
            LogWriteError::Changed => LogWriteError::Changed,
            LogWriteError::Io(failure) => LogWriteError::Io(self.error(failure)),
        }
    }
}

/// The session directory's [`BACKEND_MARKER`], written before the first
/// write, so a store that is only read leaves the directory as it was.
struct Marker {
    dir: std::path::PathBuf,
    written: AtomicBool,
}

impl Marker {
    /// Publishes `expected` as the marker once, when the directory exists:
    /// staged to a private sibling file and published via `hard_link` so
    /// concurrent readers never see a partial/empty marker and only one
    /// writer wins.
    fn ensure(&self, expected: &str) -> io::Result<()> {
        if self.written.load(Ordering::Acquire) || !self.dir.is_dir() {
            return Ok(());
        }
        let body = format!("{expected}\n");
        if body.len() > MARKER_MAX {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "session backend marker exceeds the 4 KiB limit",
            ));
        }
        check_marker(&self.dir, expected)?;
        let file = self.dir.join(BACKEND_MARKER);
        let seq = MARKER_SEQ.fetch_add(1, Ordering::Relaxed);
        let staged = self
            .dir
            .join(format!(".{BACKEND_MARKER}.{}.{seq}", std::process::id()));
        let mut options = fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let write_result = options.open(&staged).and_then(|mut tmp| {
            tmp.write_all(body.as_bytes())?;
            tmp.sync_all()
        });
        if let Err(failure) = write_result {
            fs::remove_file(&staged).ok();
            return Err(failure);
        }
        let publish = fs::hard_link(&staged, &file);
        fs::remove_file(&staged).ok();
        match publish {
            Ok(()) => {}
            Err(failure) if failure.kind() == io::ErrorKind::AlreadyExists => {
                check_marker(&self.dir, expected)?;
            }
            Err(failure) => return Err(failure),
        }
        self.written.store(true, Ordering::Release);
        Ok(())
    }
}

/// One session's store in the database, its calls written through on the
/// runtime thread.
pub struct BlockingStore {
    sessions: Arc<DbSessions>,
    id: String,
    marker: Marker,
}

impl BlockingStore {
    /// The runtime and this session of the database, connected by
    /// `deadline`; `None` for a SQLite database not made yet, which only
    /// `create` makes.
    fn db(&self, create: bool, deadline: Instant) -> io::Result<Option<(Arc<DbRuntime>, Db)>> {
        let scrub = |failure| self.sessions.scrub.error(failure);
        let Some((runtime, db)) = self.sessions.connected(create, deadline).map_err(scrub)? else {
            return Ok(None);
        };
        let db = db.session(&self.id).map_err(scrub)?;
        Ok(Some((runtime, db)))
    }

    /// The output of `call` on this session within [`BUDGET`]; `absent`
    /// when the database is not made yet. With `write` it is made first,
    /// and the marker written.
    fn call<T, F>(
        &self,
        write: bool,
        absent: impl FnOnce() -> io::Result<T>,
        call: impl FnOnce(Db) -> F,
    ) -> io::Result<T>
    where
        T: Send + 'static,
        F: Future<Output = io::Result<T>> + Send + 'static,
    {
        let deadline = Instant::now() + BUDGET;
        let Some((runtime, db)) = self.db(write, deadline)? else {
            return absent();
        };
        if write {
            self.marker.ensure(&self.sessions.marker())?;
        }
        let done = runtime.run(call(db), deadline);
        done.and_then(|output| output)
            .map_err(|failure| self.sessions.scrub.error(failure))
    }

    /// A read: nothing when the database is not made yet.
    fn read<T, F>(
        &self,
        absent: impl FnOnce() -> io::Result<T>,
        call: impl FnOnce(Db) -> F,
    ) -> io::Result<T>
    where
        T: Send + 'static,
        F: Future<Output = io::Result<T>> + Send + 'static,
    {
        self.call(false, absent, call)
    }

    /// A write, which makes the database.
    fn write<T, F>(&self, call: impl FnOnce(Db) -> F) -> io::Result<T>
    where
        T: Send + 'static,
        F: Future<Output = io::Result<T>> + Send + 'static,
    {
        let absent = || Err(io::Error::other("the session database was not made"));
        self.call(true, absent, call)
    }

    /// Appends to, or with `replace` replaces, the log `name` if it is
    /// `len` bytes long.
    fn write_log(
        &self,
        name: &str,
        len: u64,
        bytes: &[u8],
        replace: bool,
    ) -> Result<(), LogWriteError> {
        let (name, bytes) = (name.to_owned(), bytes.to_vec());
        let written = self.write(move |db| async move {
            let written = match replace {
                true => db.replace_log_async(&name, len, &bytes).await,
                false => db.append_log_async(&name, len, &bytes).await,
            };
            // A refused write is no failure of the call.
            Ok(written)
        });
        match written {
            Ok(written) => written.map_err(|failure| self.sessions.scrub.write(failure)),
            Err(failure) => Err(LogWriteError::Io(failure)),
        }
    }
}

/// What a read of a session not made yet finds.
fn not_found<T>() -> io::Result<T> {
    Err(io::ErrorKind::NotFound.into())
}

impl Files for BlockingStore {
    fn write_file(&self, name: &str, bytes: &[u8]) -> io::Result<()> {
        let (name, bytes) = (name.to_owned(), bytes.to_vec());
        self.write(move |db| async move { db.write_file_async(&name, &bytes).await })
    }

    fn append_file(&self, name: &str, bytes: &[u8]) -> io::Result<()> {
        let (name, bytes) = (name.to_owned(), bytes.to_vec());
        self.write(move |db| async move { db.append_file_async(&name, &bytes).await })
    }

    fn read_file(&self, name: &str) -> io::Result<Vec<u8>> {
        let name = name.to_owned();
        self.read(not_found, move |db| async move {
            db.read_file_async(&name).await
        })
    }

    fn remove_file(&self, name: &str) -> io::Result<()> {
        let name = name.to_owned();
        self.read(
            || Ok(()),
            move |db| async move { db.remove_file_async(&name).await },
        )
    }

    fn files(&self) -> io::Result<Vec<String>> {
        self.read(
            || Ok(Vec::new()),
            |db| async move { db.files_async().await },
        )
    }
}

impl Store for BlockingStore {
    fn logs(&self) -> io::Result<Vec<String>> {
        self.read(|| Ok(Vec::new()), |db| async move { db.logs_async().await })
    }

    fn read_log(&self, name: &str) -> io::Result<Vec<u8>> {
        let name = name.to_owned();
        self.read(not_found, move |db| async move {
            db.read_log_async(&name).await
        })
    }

    fn append_log(&self, name: &str, len: u64, bytes: &[u8]) -> Result<(), LogWriteError> {
        self.write_log(name, len, bytes, false)
    }

    fn replace_log(&self, name: &str, len: u64, bytes: &[u8]) -> Result<(), LogWriteError> {
        self.write_log(name, len, bytes, true)
    }

    /// Removes the session's rows; its directory, and the marker in it,
    /// are the harness's to remove.
    fn destroy(&self) -> io::Result<()> {
        self.read(|| Ok(()), |db| async move { db.destroy_async().await })
    }
}
