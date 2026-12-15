//! `rig acp`: an ACP v1 agent on stdin and stdout that keeps each session
//! in a rig process of its own (`rig acp-session`, [`crate::session`]),
//! started in the session's directory, and forwards that session's
//! requests to it and its updates and questions back. rig runs one session
//! per process, with the process's directory as the project.
//!
//! The router holds each session's lock while its process runs, gives the
//! process a run directory of its own, and kills the process groups it left
//! there once it ended, however it ended. Every process runs the build the
//! router started with: a hard link to it, so a rebuild that replaces it
//! leaves the router a binary to start.

use std::collections::HashMap;
use std::ffi::OsString;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use agent_client_protocol::schema::v1 as acp;
use agent_client_protocol::{Agent, Client, ConnectionTo, Error, Lines, Responder};
use futures::future::{BoxFuture, Shared};
use futures::{FutureExt, StreamExt};
use rig_basics::session_picker::SessionEntry;
use rig_harness::harness_protocol::launch::{self, AbsPath, Carry, Launch};
use rig_harness::harness_protocol::{
    Home, RunDir, SessionId, StartReason, lock_file, long_version,
};
use rig_harness::host::pipes::{self, Stream, Writer};
use rig_harness::host::session::StoreOpener;
use rig_harness::host::signals;
use rig_harness::prelude::*;
use rig_harness::rig_tools::process::Process;
use rig_harness::run::TOOLS;
use tokio::io::AsyncWriteExt;
use tokio::sync::{oneshot, watch};

use crate::{Reply, session};

/// How long a session process may take to end once asked, before it is
/// killed.
pub(crate) const GRACE: Duration = Duration::from_secs(5);

#[cfg(test)]
#[derive(Resource, Clone, Copy, Debug)]
pub(crate) struct Grace(pub(crate) Duration);

/// How the router starts a session's process: the program, and the
/// arguments before `acp-session`'s. The tests point it at their binary.
#[derive(Resource, Clone, Debug)]
pub(crate) struct SessionCommand {
    pub(crate) program: PathBuf,
    pub(crate) args: Vec<OsString>,
}

/// The router's state, shared by its handlers.
struct Router {
    home: Home,
    stores: StoreOpener,
    command: SessionCommand,
    /// Where each session's run directory goes.
    runs: PathBuf,
    /// Numbers the run directories.
    next: AtomicU64,
    /// The client's `initialize`, which each session process gets too.
    client: Mutex<Option<acp::InitializeRequest>>,
    sessions: Mutex<HashMap<String, SessionSlot>>,
    /// The saved sessions a load or resume is opening, each done once that
    /// request was answered.
    opening: Mutex<HashMap<String, watch::Sender<()>>>,
    /// Each open or close task holds a subscription until it answers.
    /// Like `opening` and `Child::pending`, only receiver lifetime matters.
    tasks: watch::Sender<()>,
    /// Set once the router stops: no session opens any more.
    stopping: AtomicBool,
    /// The writer of stdout: a session's output is read only while it
    /// keeps up.
    writer: Writer,
    /// The most bytes of a line it reads ([`crate::LINE_LIMIT`]).
    limit: usize,
    grace: Duration,
    /// How the router was started, which each session's process starts
    /// from, with no launcher, which the router stands for.
    launch: Launch,
    /// The launcher's warnings, until the first session takes them to show.
    warnings: Mutex<Vec<String>>,
}

/// Reserve the run before spawning. Only its supervisor may remove it,
/// even if the child exits before the connection becomes live.
struct SessionSlot {
    run: u64,
    live: Option<Arc<Child>>,
}

/// Reserves `key` for generation `run` before spawning its supervisor task.
fn reserve_session(sessions: &Mutex<HashMap<String, SessionSlot>>, key: String, run: u64) {
    locked(sessions).insert(key, SessionSlot { run, live: None });
}

/// Publish only if the reserved generation is still waiting.
fn publish_session(
    sessions: &Mutex<HashMap<String, SessionSlot>>,
    key: &str,
    run: u64,
    child: Arc<Child>,
) -> bool {
    let mut sessions = locked(sessions);
    let Some(slot) = sessions
        .get_mut(key)
        .filter(|s| s.run == run && s.live.is_none())
    else {
        return false;
    };
    slot.live = Some(child);
    true
}

/// Remove only this supervisor's generation.
fn remove_session(sessions: &Mutex<HashMap<String, SessionSlot>>, key: &str, run: u64) {
    let mut sessions = locked(sessions);
    if sessions.get(key).is_some_and(|slot| slot.run == run) {
        sessions.remove(key);
    }
}

/// Removes an unsaved session directory while holding its launcher lock,
/// reporting unexpected non-`NotFound` I/O errors through `writer`.
fn cleanup_unsaved_locked(home: &Home, id: &SessionId, lock: File, writer: &Writer) {
    let session = home.session(id);
    if let Err(error) = session.discard_unsaved_locked(lock)
        && error.kind() != std::io::ErrorKind::NotFound
    {
        let said = format!("rig acp: could not remove unsaved session {id}: {error}\n");
        writer.write(Stream::Err, said.into_bytes());
    }
}

/// On a failed open, reclaim the unsaved directory only if it is unlocked.
struct UnsavedSessionGuard<'a> {
    router: &'a Router,
    id: Option<&'a SessionId>,
}

impl Drop for UnsavedSessionGuard<'_> {
    fn drop(&mut self) {
        let Some(id) = self.id else { return };
        let Router { home, writer, .. } = self.router;
        match home.session(id).hold_existing() {
            Ok(Some(lock)) => cleanup_unsaved_locked(home, id, lock, writer),
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
                let said =
                    format!("rig acp: could not lock unsaved session {id} for cleanup: {error}\n");
                writer.write(Stream::Err, said.into_bytes());
            }
            _ => {}
        }
    }
}

/// A session's process, as the router runs it.
struct Child {
    cx: ConnectionTo<Agent>,
    /// Ends the connection: closes the process's stdin, then waits for its
    /// answers and its end.
    stop: watch::Sender<bool>,
    /// Done once the process ended and was cleaned up, for every waiter.
    gone: Shared<BoxFuture<'static, ()>>,
    /// The client's requests forwarded to it and not answered yet.
    pending: watch::Sender<()>,
}

/// Locks `mutex`, whatever a panicking holder left.
fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Child {
    /// Ends the process and waits until it was cleaned up.
    async fn end(&self) {
        self.stop.send(true).ok();
        self.gone.clone().await;
    }
}

/// `path` with its links resolved, else as it is.
fn canonical(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_owned())
}

/// An error the client gets for a request it made wrong.
fn invalid(why: impl ToString) -> Error {
    crate::error(Error::invalid_params(), why)
}

/// Waits until `process` ended, checking every few milliseconds.
async fn exited(process: &mut Process) {
    while matches!(process.try_wait(), Ok(None)) {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// Refuses session `id`, which runs in `directory`, for a client in `cwd`.
fn runs_in(id: &SessionId, directory: &Path, cwd: &Path) -> Result<(), Error> {
    let directory = canonical(directory);
    match directory == cwd {
        true => Ok(()),
        false => Err(invalid(format!(
            "session {id} runs in {}, not {}",
            directory.display(),
            cwd.display()
        ))),
    }
}

/// The router's launcher warnings, taken for the session being opened.
/// Dropped before that session opened, they go back for the next one.
struct Unshown<'a> {
    from: &'a Mutex<Vec<String>>,
    list: Vec<String>,
}

impl<'a> Unshown<'a> {
    fn take(from: &'a Mutex<Vec<String>>) -> Self {
        let list = std::mem::take(&mut *locked(from));
        Self { from, list }
    }

    /// The session opened, so it shows them.
    fn shown(mut self) {
        self.list.clear();
    }
}

impl Drop for Unshown<'_> {
    fn drop(&mut self) {
        if !self.list.is_empty() {
            let mut held = locked(self.from);
            self.list.append(&mut held);
            *held = std::mem::take(&mut self.list);
        }
    }
}

/// An error the client gets for one of the router's own failures.
fn internal(why: impl ToString) -> Error {
    crate::error(Error::internal_error(), why)
}

impl Router {
    fn child(&self, id: &acp::SessionId) -> Result<Arc<Child>, Error> {
        let sessions = locked(&self.sessions);
        let child = sessions
            .get(id.0.as_ref())
            .and_then(|slot| slot.live.as_ref())
            .cloned();
        child.ok_or_else(|| Error::session_not_found(id.clone()))
    }

    /// Starts `id`'s process in `cwd`, with `lock` held for it, and connects
    /// to it; the map has it before any request goes to it.
    async fn start(
        self: &Arc<Self>,
        id: &SessionId,
        cwd: &Path,
        reason: StartReason,
        lock: File,
        client: ConnectionTo<Client>,
        warnings: Vec<String>,
    ) -> Result<Arc<Child>, Error> {
        let number = self.next.fetch_add(1, Ordering::Relaxed);
        let run = RunDir::at(self.runs.join(number.to_string()));
        std::fs::create_dir_all(run.path()).map_err(internal)?;
        let run_lock = lock_file(&run.lock(), true).map_err(internal)?;
        run_lock.lock().map_err(internal)?;
        let mut launch = self.launch.clone();
        launch.carry = Carry {
            session: Some(id.clone()),
            reason: Some(reason),
            warnings,
            ..Carry::default()
        };
        let mut args = self.command.args.clone();
        args.push(session::FRONT.into());
        let mut command = launch.agent(&launch::Agent {
            program: &self.command.program,
            args: &args,
            dir: Some(cwd),
            run: &run,
            version: &long_version(),
            launcher: None,
        });
        command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        // Killed with its group as it is dropped, and listed for this
        // agent's launcher to kill should this agent die first.
        let mut process = Process::start_with_stdio(command).map_err(internal)?;
        let (Some(input), Some(output)) = (process.take_stdin(), process.take_stdout()) else {
            return Err(internal("the session process has no pipes"));
        };
        let input = tokio::process::ChildStdin::from_std(input).map_err(internal)?;
        let output = tokio::process::ChildStdout::from_std(output).map_err(internal)?;
        let (ready, connected) = oneshot::channel();
        let (stop, stopping) = watch::channel(false);
        let (router, key, session_id) = (self.clone(), id.as_str().to_owned(), id.clone());
        let cleanup_unsaved = reason == StartReason::New;
        let pending = watch::Sender::new(());
        let (transport, input) = lines(input, output, self.writer.clone(), self.limit);
        let owed = pending.clone();
        reserve_session(&self.sessions, key.clone(), number);
        let gone = tokio::spawn(async move {
            let connection = forward(client, transport, ready, stopping.clone(), input, owed);
            tokio::pin!(connection);
            // Asked to end, the connection has its grace to close, as a
            // stopped process never drains what was written to it.
            let (ended, late) = tokio::select! {
                ended = &mut connection => (ended, false),
                () = asked(stopping) => {
                    match tokio::time::timeout(router.grace, &mut connection).await {
                        Ok(ended) => (ended, false),
                        Err(_) => (Err(internal("it did not close in time")), true),
                    }
                }
            };
            if let Err(error) = ended {
                let said = format!("rig acp: session {key}: {error}\n");
                router.writer.write(Stream::Err, said.into_bytes());
            }
            // One that did not close in time had its grace.
            if late
                || tokio::time::timeout(router.grace, exited(&mut process))
                    .await
                    .is_err()
            {
                process.kill().ok();
            }
            // It waits for the groups it asks to stop, so off the runtime.
            let left = run.clone();
            tokio::task::spawn_blocking(move || left.kill_left_groups())
                .await
                .ok();
            std::fs::remove_dir_all(run.path()).ok();
            drop(run_lock);
            if cleanup_unsaved {
                cleanup_unsaved_locked(&router.home, &session_id, lock, &router.writer);
            } else {
                drop(lock);
            }
            remove_session(&router.sessions, &key, number);
        });
        let gone = gone.map(drop).boxed().shared();
        let cx = match connected.await {
            Ok(cx) => cx,
            Err(_) => {
                gone.await;
                return Err(internal("the session process did not start"));
            }
        };
        let child = Arc::new(Child {
            cx,
            stop,
            gone,
            pending,
        });
        if !publish_session(&self.sessions, id.as_str(), number, child.clone()) {
            child.gone.clone().await;
            return Err(internal("the session's process ended before it opened"));
        }
        Ok(child)
    }

    /// The client's working directory, which must be an existing absolute
    /// directory.
    fn cwd((cwd, others): &(PathBuf, Vec<PathBuf>)) -> Result<PathBuf, Error> {
        if !others.is_empty() {
            return Err(invalid(
                "rig works in one directory: additionalDirectories is not supported",
            ));
        }
        if !cwd.is_absolute() || !cwd.is_dir() {
            return Err(invalid(format!(
                "{} is not an existing absolute directory",
                cwd.display()
            )));
        }
        Ok(canonical(cwd))
    }

    /// A new session in `cwd`, locked, with its directory written.
    fn new_session(&self, cwd: &Path) -> Result<(SessionId, File), Error> {
        let (id, dir, lock) = self.home.claim_new_session().map_err(internal)?;
        let Some(lock) = lock else {
            return Err(internal(format!("session {id} is already running")));
        };
        if let Err(error) = dir.set_working_directory(cwd) {
            cleanup_unsaved_locked(&self.home, &id, lock, &self.writer);
            return Err(internal(error));
        }
        Ok((id, lock))
    }

    /// The saved session `id`, locked for this router, if it runs in `cwd`.
    /// One another rig has open is refused: that process owns its log.
    fn saved(&self, id: &acp::SessionId, cwd: &Path) -> Result<(SessionId, File), Error> {
        let id = SessionId::from_str(&id.0).map_err(invalid)?;
        if locked(&self.sessions).contains_key(id.as_str()) {
            return Err(invalid(format!("session {id} is already open")));
        }
        let dir = self.home.session(&id);
        if !dir.is_saved() {
            return Err(Error::session_not_found(id.as_str().to_owned()));
        }
        let lock = match dir.hold_existing() {
            Ok(Some(lock)) => lock,
            Ok(None) => return Err(invalid(format!("session {id} is open in another rig"))),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Err(Error::session_not_found(id.as_str().to_owned()));
            }
            Err(error) => return Err(internal(error)),
        };
        if !dir.is_saved() {
            return Err(Error::session_not_found(id.as_str().to_owned()));
        }
        match dir.working_directory().map_err(internal)? {
            Some(directory) => runs_in(&id, &directory, cwd)?,
            None => dir.set_working_directory(cwd).map_err(internal)?,
        }
        Ok((id, lock))
    }

    /// Refuses the open session `id` for a client whose directory `cwd` is
    /// not the session's.
    fn in_directory(&self, id: &acp::SessionId, cwd: &Path) -> Result<(), Error> {
        let id = SessionId::from_str(&id.0).map_err(invalid)?;
        let dir = self.home.session(&id);
        if let Some(directory) = dir.working_directory().map_err(internal)? {
            runs_in(&id, &directory, cwd)?;
        }
        Ok(())
    }

    /// The saved sessions, newest first, of `cwd` when given.
    fn list(&self, cwd: Option<&Path>) -> Vec<acp::SessionInfo> {
        let cwd = cwd.map(canonical);
        let mut entries: Vec<SessionEntry> = self
            .home
            .saved_sessions()
            .iter()
            .filter_map(|(_, dir)| SessionEntry::read(dir, &self.stores))
            .filter(|entry| {
                cwd.as_ref().is_none_or(|cwd| {
                    entry
                        .directory
                        .as_ref()
                        .is_some_and(|dir| canonical(dir) == *cwd)
                })
            })
            .collect();
        entries.sort_by_key(|entry| std::cmp::Reverse(entry.updated));
        entries
            .into_iter()
            .filter_map(|entry| {
                let directory = entry.directory?;
                let title = entry.name.unwrap_or(entry.meta.title);
                let updated = chrono::DateTime::<chrono::Utc>::from(entry.updated);
                let updated = updated.to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
                let info = acp::SessionInfo::new(entry.id.as_str().to_owned(), directory)
                    .updated_at(updated);
                Some(match title.is_empty() {
                    true => info,
                    false => info.title(title),
                })
            })
            .collect()
    }

    /// Ends every session's process, as the router ends, while the client
    /// is still served: no session opens from then on, one being opened or
    /// closed is waited for, and each session answers what it owes as it
    /// ends.
    async fn end(&self) {
        self.stopping.store(true, Ordering::SeqCst);
        loop {
            let children: Vec<_> = locked(&self.sessions)
                .values()
                .filter_map(|slot| slot.live.as_ref())
                .cloned()
                .collect();
            futures::future::join_all(children.iter().map(|child| child.end())).await;
            if locked(&self.sessions).is_empty() && self.tasks.is_closed() {
                return;
            }
            // A session that opened meanwhile, or a task still running.
            tokio::select! {
                () = self.tasks.closed() => {}
                () = tokio::time::sleep(LOOK) => {}
            }
        }
    }
}

/// How often the router's end looks again for sessions opened meanwhile.
const LOOK: Duration = Duration::from_millis(50);

/// Runs the client side of a session's connection over `transport` until
/// the process closes it: its updates and questions go to the client as
/// they come, in the order they come. Once `stopping`, the process's stdin
/// is closed (`input`), and its answers are still forwarded until it ends.
/// The connection ends only once no forwarded request is `owed`, so no
/// answer that came is lost with it.
async fn forward(
    client: ConnectionTo<Client>,
    transport: impl agent_client_protocol::ConnectTo<Client> + 'static,
    ready: oneshot::Sender<ConnectionTo<Agent>>,
    stopping: watch::Receiver<bool>,
    input: Input,
    owed: watch::Sender<()>,
) -> Result<(), Error> {
    Client
        .builder()
        .name("rig-acp-router")
        .on_receive_notification(
            async |update: acp::SessionNotification, _| client.send_notification(update),
            agent_client_protocol::on_receive_notification!(),
        )
        .on_receive_request(
            async |request: acp::RequestPermissionRequest, responder, _| {
                answer_later(client.prepare_request(request), responder)
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async |request: acp::CreateElicitationRequest, responder, _| {
                answer_later(client.prepare_request(request), responder)
            },
            agent_client_protocol::on_receive_request!(),
        )
        .connect_with(transport, async move |cx| {
            ready.send(cx.clone()).ok();
            tokio::select! {
                () = asked(stopping) => {
                    input.close().await;
                    cx.incoming_closed().await;
                }
                () = cx.incoming_closed() => {}
            }
            owed.closed().await;
            Ok(())
        })
        .await
}

/// Hands the client's answer to `asked` to the session that asked, in
/// order; one for a session that ended meanwhile goes nowhere, and never
/// harms the client's connection, which the other sessions share.
fn answer_later<T: agent_client_protocol::JsonRpcResponse>(
    asked: agent_client_protocol::PreparedRequest<T>,
    responder: Responder<T>,
) -> Result<(), Error> {
    // The session dropping its question cancels the client's.
    let asked = asked.forward_cancellation_from(responder.cancellation());
    asked.on_receiving_result(async move |answer| {
        responder.respond_with_result(answer).ok();
        Ok(())
    })
}

/// Done once `stopping` says to end; never when nothing will say so.
async fn asked(mut stopping: watch::Receiver<bool>) {
    if stopping.wait_for(|stop| *stop).await.is_err() {
        std::future::pending::<()>().await;
    }
}

/// A session process's stdin, which the router closes to end it.
#[derive(Clone)]
pub(crate) struct Input(Arc<tokio::sync::Mutex<Option<tokio::process::ChildStdin>>>);

impl Input {
    /// Closes the process's stdin; what is sent after goes nowhere.
    async fn close(&self) {
        self.0.lock().await.take();
    }
}

/// A session process's stdin and stdout as ACP lines, and its stdin to
/// close. Its stdout is read at most `limit` ([`crate::LINE_LIMIT`]) a
/// line, and only while the client's `writer` keeps up, so a client that
/// stopped reading holds the session back. A line it writes that is not a
/// JSON object, such as a plugin's stray print, goes to stderr instead, so
/// it never breaks the client's connection; a line past the limit, or not
/// UTF-8, ends its output.
pub(crate) fn lines(
    input: tokio::process::ChildStdin,
    output: tokio::process::ChildStdout,
    writer: Writer,
    limit: usize,
) -> (
    Lines<
        impl futures::Sink<String, Error = std::io::Error> + Send + 'static,
        impl futures::Stream<Item = std::io::Result<String>> + Send + 'static,
    >,
    Input,
) {
    let input = Input(Arc::new(tokio::sync::Mutex::new(Some(input))));
    let sink = futures::sink::unfold(input.clone(), async |input, line: String| {
        if let Some(stdin) = input.0.lock().await.as_mut() {
            stdin.write_all(line.as_bytes()).await?;
            stdin.write_all(b"\n").await?;
            stdin.flush().await?;
        }
        Ok::<_, std::io::Error>(input)
    });
    let read = pipes::lines(output, limit);
    let stream = futures::stream::unfold((read, writer), async |(mut read, writer)| {
        loop {
            writer.room().await;
            let line = match crate::stdio::accepted(read.next().await?) {
                Ok(line) => line,
                Err(why) => {
                    let said = format!("rig acp: a session wrote {why}; its output ends\n");
                    writer.write(Stream::Err, said.into_bytes());
                    return None;
                }
            };
            match line.trim_start() {
                trimmed if trimmed.starts_with('{') => return Some((Ok(line), (read, writer))),
                "" => {}
                _ => {
                    let said = format!("rig acp: a session wrote a line that is not ACP: {line}\n");
                    writer.write(Stream::Err, said.into_bytes());
                }
            }
        }
    });
    (Lines::new(Box::pin(sink), stream.boxed()), input)
}

/// Serves the client on stdio until it closes the connection or the router
/// is `stopped`; then, still serving, ends every session's process, whose
/// answers reach the client, and only then lets the connection end, which
/// sends what it was handed first.
async fn serve(router: Arc<Router>, stopped: oneshot::Receiver<()>) -> Result<(), Error> {
    Agent
        .builder()
        .name("rig-acp")
        .on_receive_request(
            async |request: acp::InitializeRequest, responder, _| {
                *locked(&router.client) = Some(request);
                responder.respond(crate::initialized())
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async |request: acp::NewSessionRequest, responder, cx| {
                let at = (request.cwd.clone(), request.additional_directories.clone());
                opening(&router, cx, request, responder, at, None)
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async |request: acp::LoadSessionRequest, responder, cx| {
                let at = (request.cwd.clone(), request.additional_directories.clone());
                let saved = Some(request.session_id.clone());
                opening(&router, cx, request, responder, at, saved)
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async |request: acp::ResumeSessionRequest, responder, cx| {
                let at = (request.cwd.clone(), request.additional_directories.clone());
                let saved = Some(request.session_id.clone());
                opening(&router, cx, request, responder, at, saved)
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async |request: acp::ListSessionsRequest, responder, _| {
                let sessions = router.list(request.cwd.as_deref());
                responder.respond(acp::ListSessionsResponse::new(sessions))
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async |request: acp::PromptRequest, responder, _| {
                let child = router.child(&request.session_id)?;
                forward_request(&child, request, responder)
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_notification(
            async |request: acp::CancelNotification, _| match router.child(&request.session_id) {
                Ok(child) => child.cx.send_notification(request),
                Err(_) => Ok(()),
            },
            agent_client_protocol::on_receive_notification!(),
        )
        .on_receive_request(
            async |request: acp::SetSessionConfigOptionRequest, responder, _| {
                let child = router.child(&request.session_id)?;
                forward_request(&child, request, responder)
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async |request: acp::CloseSessionRequest, responder, cx| {
                let router = router.clone();
                let held = Some(router.tasks.subscribe());
                let reply = Reply::owed(responder, Ok(acp::CloseSessionResponse::new()), held);
                cx.spawn(async move {
                    // A stopped process may never finish opening or acknowledge close.
                    let key = request.session_id.0.as_ref();
                    let opening = locked(&router.opening).get(key).cloned();
                    if let Some(opening) = opening {
                        tokio::time::timeout(router.grace, opening.closed())
                            .await
                            .ok();
                    }
                    if let Ok(child) = router.child(&request.session_id) {
                        let asked = child.cx.send_request(request).block_task();
                        tokio::time::timeout(router.grace, asked).await.ok();
                        child.end().await;
                    }
                    // Close always succeeds, after the session releases its lock.
                    drop(reply);
                    Ok(())
                })
            },
            agent_client_protocol::on_receive_request!(),
        )
        .connect_with(
            crate::stdio::stdio(
                std::io::stdin(),
                router.writer.clone(),
                router.limit,
                "rig acp",
            ),
            async |cx: ConnectionTo<Client>| {
                // The client left: it closed stdin, or stopped reading.
                tokio::select! {
                    () = cx.incoming_closed() => {}
                    () = router.writer.gone() => {}
                    _ = stopped => {}
                }
                tokio::time::timeout(GRACE * 2, router.end()).await.ok();
                Ok(())
            },
        )
        .await
}

/// Forwards the client's `request` to `child`'s session and its answer
/// back; the request is owed until then, and answers an error should the
/// session end first.
fn forward_request<Request>(
    child: &Child,
    request: Request,
    responder: Responder<Request::Response>,
) -> Result<(), Error>
where
    Request: agent_client_protocol::JsonRpcRequest + Send + 'static,
{
    let held = Some(child.pending.subscribe());
    // The client's cancel of its request reaches the session.
    let cancelled = responder.cancellation();
    let owed = Reply::owed(responder, Err(crate::ended()), held);
    child
        .cx
        .prepare_request(request)
        .forward_cancellation_from(cancelled)
        .on_receiving_result(async move |result| {
            owed.send(result);
            Ok(())
        })
}

/// Reattach to a live child or reserve the saved session before reading
/// another request. Close waits for this task's answer before forwarding.
fn opening<Request>(
    router: &Arc<Router>,
    cx: ConnectionTo<Client>,
    request: Request,
    responder: Responder<Request::Response>,
    at: (PathBuf, Vec<PathBuf>),
    saved: Option<acp::SessionId>,
) -> Result<(), Error>
where
    Request: agent_client_protocol::JsonRpcRequest + Send + 'static,
{
    if let Some(id) = &saved
        && !locked(&router.opening).contains_key(id.0.as_ref())
        && let Ok(child) = router.child(id)
    {
        return match Router::cwd(&at).and_then(|cwd| router.in_directory(id, &cwd)) {
            Ok(()) => forward_request(&child, request, responder),
            Err(error) => responder.respond_with_error(error),
        };
    }
    if router.stopping.load(Ordering::SeqCst) {
        return responder.respond_with_error(internal("rig acp is stopping: it opens no session"));
    }
    let held = router.tasks.subscribe();
    let opening = if let Some(key) = &saved {
        let mut opening = locked(&router.opening);
        let std::collections::hash_map::Entry::Vacant(slot) = opening.entry(key.to_string()) else {
            return responder
                .respond_with_error(invalid(format!("session {key} is already being opened")));
        };
        let (pending, held) = watch::channel(());
        slot.insert(pending);
        Some(held)
    } else {
        None
    };
    let router = router.clone();
    cx.clone().spawn(async move {
        let _done = (opening, held);
        let reply = Arc::new(Reply::new(responder));
        let opened = async {
            let cwd = Router::cwd(&at)?;
            let (reason, (id, lock)) = match &saved {
                Some(id) => (StartReason::Resumed, router.saved(id, &cwd)?),
                None => (StartReason::New, router.new_session(&cwd)?),
            };
            let mut guard = UnsavedSessionGuard {
                router: &router,
                id: saved.is_none().then_some(&id),
            };
            let Some(initialize) = locked(&router.client).clone() else {
                drop(lock);
                return Err(crate::error(Error::invalid_request(), "initialize first"));
            };
            let warnings = Unshown::take(&router.warnings);
            let child = router
                .start(&id, &cwd, reason, lock, cx, warnings.list.clone())
                .await?;
            if let Err(error) = child.cx.send_request(initialize).block_task().await {
                child.end().await;
                return Err(error);
            }
            // Forward in the receive callback: history precedes the answer,
            // and updates for the now open session must not overtake it.
            let (answered, success) = oneshot::channel();
            let forwarding = reply.clone();
            let sent = child
                .cx
                .prepare_request(request)
                .on_receiving_result(async move |result| {
                    let opened = result.is_ok();
                    forwarding.send(result);
                    answered.send(opened).ok();
                    Ok(())
                });
            if sent.is_err() || !success.await.unwrap_or(false) {
                reply.send(Err(internal(
                    "the session's process ended before it opened",
                )));
                child.end().await;
            } else {
                warnings.shown();
                guard.id = None;
            }
            Ok(())
        };
        if let Err(error) = opened.await {
            reply.send(Err(error));
        }
        if let Some(key) = saved {
            locked(&router.opening).remove(key.0.as_ref());
        }
        Ok(())
    })
}

/// The router's run: its task, how it is stopped, and its writer of
/// stdout.
#[derive(Resource)]
struct Served {
    stop: Option<oneshot::Sender<()>>,
    task: Option<tokio::task::JoinHandle<()>>,
    done: async_channel::Receiver<bool>,
    writer: Writer,
}

/// Makes this app the router: serves the client from the first frame and
/// exits when the client closes the connection or the app is asked to.
pub(crate) fn install(app: &mut App) {
    // A word after `acp`, such as an option, is no option of the run.
    let invoked = app.world().get_resource::<Invoked>();
    let after = invoked.map(|invoked| invoked.args.arguments.join(" "));
    if let Some(after) = after.filter(|after| !after.is_empty()) {
        app.refuse_run(format!(
            "rig acp takes nothing after `acp`, so `{after}` would be ignored; put options \
             before `acp`, as in `rig --{TOOLS}=read acp`"
        ));
        return;
    }
    let world = app.world();
    let (Some(home), Some(stores), Some(runtime), Some(wake)) = (
        world.get_resource::<RigHome>(),
        world.get_resource::<StoreOpener>(),
        world.get_resource::<TokioRuntime>(),
        world.get_resource::<Wake>(),
    ) else {
        app.refuse_run("rig acp needs rig's home, session store and tokio runtime".to_owned());
        return;
    };
    let home = home.0.clone();
    let (stores, runtime, wake) = (stores.clone(), runtime.0.clone(), wake.clone());
    let launched = Launch::from_process()
        .map_err(|why| why.to_string())
        .and_then(|launch| {
            let home = AbsPath::new(home.root()).map_err(|why| why.to_string())?;
            Ok(Launch { home, ..launch })
        });
    let mut launch = match launched {
        Ok(launch) => launch,
        Err(why) => {
            app.refuse_run(format!("rig acp could not read how it was started: {why}"));
            return;
        }
    };
    let warnings = std::mem::take(&mut launch.carry.warnings);
    let base = match runs(&home) {
        Ok(base) => base,
        Err(why) => {
            app.refuse_run(format!("rig acp could not make its run directory: {why}"));
            return;
        }
    };
    let command = world.get_resource::<SessionCommand>().cloned();
    let mut command = match command.map_or_else(|| own_command(&base), Ok) {
        Ok(command) => command,
        Err(why) => {
            app.refuse_run(format!("rig acp could not find its own program: {why}"));
            return;
        }
    };
    // Each session checks the tools `rig --tools … acp` gives against its own,
    // the client's MCP servers' among them.
    let invoked = app.world().get_resource::<Invoked>();
    if let Some(tools) = invoked.filter(|invoked| invoked.flag(TOOLS)) {
        let tools = tools.flag_value(TOOLS).unwrap_or_default();
        command.args.push(format!("--{TOOLS}={tools}").into());
    }
    let interrupted = signals::interruption(app.world());
    let writer = Writer::spawn(
        std::io::stdout(),
        std::io::stderr(),
        wake.clone(),
        interrupted,
    );
    let router = Arc::new(Router {
        home,
        stores,
        command,
        runs: base.path.clone(),
        next: AtomicU64::new(1),
        client: Mutex::new(None),
        sessions: Mutex::new(HashMap::new()),
        opening: Mutex::new(HashMap::new()),
        tasks: watch::Sender::new(()),
        stopping: AtomicBool::new(false),
        writer: writer.clone(),
        limit: crate::LineLimit::of(app.world()),
        #[cfg(test)]
        grace: app.world().get_resource::<Grace>().map_or(GRACE, |g| g.0),
        #[cfg(not(test))]
        grace: GRACE,
        launch,
        warnings: Mutex::new(warnings),
    });
    let (stop, stopped) = oneshot::channel();
    let (done, finished) = async_channel::bounded(1);
    let task = runtime.spawn(async move {
        let _held = base;
        let writer = router.writer.clone();
        let served = serve(router, stopped).await;
        if let Err(error) = &served {
            writer.write(Stream::Err, format!("rig acp: {error}\n").into_bytes());
        }
        done.send(served.is_ok()).await.ok();
        wake.wake();
    });
    app.insert_resource(Served {
        stop: Some(stop),
        task: Some(task),
        done: finished,
        writer,
    })
    .add_systems(First, served_ended)
    .add_systems(
        Last,
        shutdown
            .in_set(OnAppExitSystems)
            .run_if(on_message::<AppExit>),
    );
}

/// The router's own run directory, which it holds while it runs; the
/// launcher's, when it started the router.
struct Runs {
    path: PathBuf,
    _lock: Option<File>,
}

/// Where the router keeps the session processes' run directories and its
/// binary's link: in the launcher's run directory when there is one, else in
/// one of its own under `RIG_HOME/runs`, which a launcher sweeps once it is
/// free.
fn runs(home: &Home) -> std::io::Result<Runs> {
    if let Some(run) = RunDir::from_env() {
        let path = run.path().join("acp");
        std::fs::create_dir_all(&path)?;
        return Ok(Runs { path, _lock: None });
    }
    let run = home.run(std::process::id());
    std::fs::create_dir_all(run.path())?;
    let lock = lock_file(&run.lock(), true)?;
    lock.try_lock().map_err(std::io::Error::other)?;
    let path = run.path().join("acp");
    std::fs::create_dir_all(&path)?;
    Ok(Runs {
        path,
        _lock: Some(lock),
    })
}

/// This program, linked (else copied) into `runs` so a build that replaces
/// it leaves one to start. A session takes its model from the client's
/// options and the session, not from `rig acp`'s.
fn own_command(runs: &Runs) -> std::io::Result<SessionCommand> {
    let exe = std::env::current_exe()?;
    let program = runs
        .path
        .join(format!("rig-agent{}", std::env::consts::EXE_SUFFIX));
    std::fs::remove_file(&program).ok();
    // A copy where a link cannot be made, such as on another file system.
    if std::fs::hard_link(&exe, &program).is_err() {
        std::fs::copy(&exe, &program)?;
    }
    Ok(SessionCommand {
        program,
        args: Vec::new(),
    })
}

/// Exits once the router stopped serving.
fn served_ended(served: Res<Served>, mut commands: Commands) {
    if let Ok(ok) = served.done.try_recv() {
        let reason = match ok {
            true => ExitReason::Quit,
            false => ExitReason::Failed(FailCode::FAILURE),
        };
        commands.trigger(Exit(reason));
    }
}

/// Stops serving as the app exits, once every session's process ended and
/// answered what it owed (within twice [`GRACE`], then a little more for
/// the connection to send it), and waits for the writer to write it.
fn shutdown(mut served: ResMut<Served>, runtime: Res<TokioRuntime>) {
    if let Some(stop) = served.stop.take() {
        stop.send(()).ok();
    }
    if let Some(task) = served.task.take() {
        let ended = async { tokio::time::timeout(GRACE * 2 + GRACE / 5, task).await };
        runtime.0.block_on(ended).ok();
    }
    served.writer.finish();
}

#[cfg(test)]
mod tests;
