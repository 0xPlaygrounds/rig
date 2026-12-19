//! The owner's socket: each client's connection on tasks of its own, which
//! share with the app only the latest state, the [`Ledger`] and a bounded
//! queue of admitted requests. A client that stops reading holds up its own
//! connection and nothing else.

use std::fs;
use std::io;
use std::os::unix::fs::{FileTypeExt, MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use rig_harness::prelude::Wake;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::unix::{OwnedReadHalf, OwnedWriteHalf};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::{Semaphore, mpsc, watch};

use crate::ledger::{Admission, Key, Ledger};
use crate::wire::{
    CLIENT_LINE_LIMIT, ClientLine, ErrorCode, ID_LIMIT, Op, Outcome, OwnerLine, VERSION, Versioned,
};

/// The most clients attached at once. More wait to be accepted.
const CLIENTS: usize = 32;
/// The most admitted requests that wait for the app.
pub(crate) const REQUESTS: usize = 64;
/// How long a connection may take to say hello, and to take what is left
/// for it once it stopped sending.
const PATIENCE: Duration = Duration::from_secs(10);

/// Why the owner cannot serve its socket.
#[derive(Debug, thiserror::Error)]
pub(crate) enum SocketError {
    #[error("{0} has no parent directory")]
    NoDirectory(PathBuf),
    #[error("{0} must be a directory of this user's, closed to others (mode 0700)")]
    OpenDirectory(PathBuf),
    #[error("another owner listens on {0}")]
    Taken(PathBuf),
    #[error("{0} exists and is not a socket")]
    NotSocket(PathBuf),
    #[error("{path}: {error}")]
    Io { path: PathBuf, error: io::Error },
}

/// The socket's file, removed when dropped.
pub(crate) struct SocketFile(PathBuf);

impl Drop for SocketFile {
    fn drop(&mut self) {
        fs::remove_file(&self.0).ok();
    }
}

/// Listens on `path`, replacing the socket a dead owner left. Call it
/// within a tokio runtime.
pub(crate) fn bind(path: &Path) -> Result<(UnixListener, SocketFile, u32), SocketError> {
    let failed = |error| SocketError::Io {
        path: path.to_owned(),
        error,
    };
    let directory = path
        .parent()
        .ok_or_else(|| SocketError::NoDirectory(path.to_owned()))?;
    let held = fs::symlink_metadata(directory).map_err(|error| SocketError::Io {
        path: directory.to_owned(),
        error,
    })?;
    let open = || SocketError::OpenDirectory(directory.to_owned());
    if !held.is_dir() || held.permissions().mode() & 0o077 != 0 {
        return Err(open());
    }
    match fs::symlink_metadata(path) {
        Ok(found) if !found.file_type().is_socket() => {
            return Err(SocketError::NotSocket(path.to_owned()));
        }
        Ok(_) => match std::os::unix::net::UnixStream::connect(path) {
            Err(error) if error.kind() == io::ErrorKind::ConnectionRefused => {
                fs::remove_file(path).map_err(failed)?;
            }
            Ok(_) => return Err(SocketError::Taken(path.to_owned())),
            Err(error) => return Err(failed(error)),
        },
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(failed(error)),
    }
    let listener = UnixListener::bind(path).map_err(failed)?;
    let file = SocketFile(path.to_owned());
    fs::set_permissions(path, fs::Permissions::from_mode(0o600)).map_err(failed)?;
    // The socket is this process's own, so it names the user.
    let user = fs::symlink_metadata(path).map_err(failed)?.uid();
    if held.uid() != user {
        return Err(open());
    }
    Ok((listener, file, user))
}

/// A request the app is to carry out.
pub(crate) struct Request {
    pub(crate) key: Key,
    pub(crate) op: Op,
}

/// What the connections and the app share.
pub(crate) struct Hub {
    session: String,
    incarnation: String,
    ledger: Mutex<Ledger>,
    /// Says that the ledger changed.
    changed: watch::Sender<()>,
    /// The latest state's line; empty before the first.
    state: watch::Sender<Arc<str>>,
    requests: mpsc::Sender<Request>,
    wake: Wake,
}

impl Hub {
    pub(crate) fn new(
        session: String,
        incarnation: String,
        requests: mpsc::Sender<Request>,
        wake: Wake,
    ) -> Self {
        Self {
            session,
            incarnation,
            ledger: Mutex::default(),
            changed: watch::Sender::new(()),
            state: watch::Sender::new("".into()),
            requests,
            wake,
        }
    }

    pub(crate) fn incarnation(&self) -> &str {
        &self.incarnation
    }

    fn ledger(&self) -> MutexGuard<'_, Ledger> {
        self.ledger.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Edits the outcome of `key`, unless it is final, and sends it.
    pub(crate) fn update(&self, key: &Key, edit: impl FnOnce(&mut Outcome)) {
        self.ledger().update(key, edit);
        self.changed.send_replace(());
    }

    /// Where `key` stands.
    pub(crate) fn outcome(&self, key: &Key) -> Outcome {
        self.ledger().outcome(key)
    }

    /// Sends the state's `line` in place of the one before.
    pub(crate) fn publish(&self, line: Arc<str>) {
        self.state.send_replace(line);
    }

    /// Admits `op` as the request `key`; what to answer at once, if
    /// anything. Room in the queue comes first, so every admitted request
    /// reaches the app.
    async fn admit(&self, key: Key, op: Op) -> Option<OwnerLine> {
        let Ok(room) = self.requests.reserve().await else {
            return Some(refusal(
                Some(&key.id),
                ErrorCode::StaleIncarnation,
                "the owner is exiting",
            ));
        };
        let admitted = self.ledger().admit(&key, &op);
        match admitted {
            Admission::New => {
                room.send(Request { key, op });
                self.changed.send_replace(());
                self.wake.wake();
                None
            }
            Admission::Known(outcome) => Some(OwnerLine::Outcome(*outcome)),
            Admission::Conflict => Some(refusal(
                Some(&key.id),
                ErrorCode::Conflict,
                "this id was used for another operation",
            )),
            Admission::Full => Some(refusal(
                Some(&key.id),
                ErrorCode::LedgerFull,
                "the owner keeps no more requests; restart it",
            )),
        }
    }
}

fn refusal(id: Option<&str>, code: ErrorCode, message: impl Into<String>) -> OwnerLine {
    OwnerLine::Error {
        id: id.map(str::to_owned),
        code,
        message: message.into(),
    }
}

/// Accepts clients of `user` until the task is dropped.
pub(crate) async fn serve(listener: UnixListener, user: u32, hub: Arc<Hub>) {
    let room = Arc::new(Semaphore::new(CLIENTS));
    loop {
        let Ok(place) = Arc::clone(&room).acquire_owned().await else {
            return;
        };
        let Ok((stream, _)) = listener.accept().await else {
            // Such as too many open files: try again shortly.
            tokio::time::sleep(Duration::from_millis(100)).await;
            continue;
        };
        if !stream.peer_cred().is_ok_and(|peer| peer.uid() == user) {
            continue;
        }
        let hub = Arc::clone(&hub);
        tokio::spawn(async move {
            // A connection that fails is the client's to make again.
            attend(stream, &hub).await.ok();
            drop(place);
        });
    }
}

/// Serves one client until it leaves.
async fn attend(stream: UnixStream, hub: &Hub) -> io::Result<()> {
    let (read, mut write) = stream.into_split();
    let mut lines = Lines(BufReader::new(read));
    let Ok(first) = tokio::time::timeout(PATIENCE, lines.next()).await else {
        return Ok(());
    };
    let (client, renderers) = match first? {
        None => return Ok(()),
        Some(Ok(ClientLine::Hello { client, renderers })) if is_id(&client) => {
            let selected = renderers
                .into_iter()
                .find(|r| r == crate::wire::JSON_RESULT);
            (Arc::<str>::from(client), selected.into_iter().collect())
        }
        Some(Ok(_)) => {
            let why = format!("the first line is a hello with a client of 1 to {ID_LIMIT} bytes");
            return say(&mut write, refusal(None, ErrorCode::Invalid, why)).await;
        }
        Some(Err(refused)) => return say(&mut write, *refused.line).await,
    };
    let welcome = OwnerLine::Welcome {
        renderers,
        session: hub.session.clone(),
        incarnation: hub.incarnation.clone(),
    };
    say(&mut write, welcome).await?;
    let (replies, answers) = mpsc::channel(16);
    let mut hear = std::pin::pin!(hear(lines, Arc::clone(&client), hub, replies));
    let mut tell = std::pin::pin!(tell(write, &client, hub, answers));
    tokio::select! {
        told = &mut tell => told,
        heard = &mut hear => {
            // What was answered before the client stopped sending.
            tokio::time::timeout(PATIENCE, tell).await.ok();
            heard
        }
    }
}

/// Reads the client's lines until it leaves, answering through `replies`.
async fn hear(
    mut lines: Lines,
    client: Arc<str>,
    hub: &Hub,
    replies: mpsc::Sender<OwnerLine>,
) -> io::Result<()> {
    while let Some(line) = lines.next().await? {
        let mut ends = false;
        let reply = match line {
            Ok(ClientLine::Request {
                id,
                incarnation,
                op,
            }) => {
                if !is_id(&id) {
                    let why = format!("a request's id has 1 to {ID_LIMIT} bytes");
                    Some(refusal(None, ErrorCode::Invalid, why))
                } else if incarnation != hub.incarnation {
                    let why = "the request was meant for another run of the owner";
                    Some(refusal(Some(&id), ErrorCode::StaleIncarnation, why))
                } else {
                    let client = Arc::clone(&client);
                    let id = id.into();
                    hub.admit(Key { client, id }, op).await
                }
            }
            Ok(ClientLine::Status { id }) => {
                let client = Arc::clone(&client);
                let id = id.into();
                Some(OwnerLine::Outcome(hub.outcome(&Key { client, id })))
            }
            Ok(ClientLine::Hello { .. }) => {
                let why = "the client said hello already";
                Some(refusal(None, ErrorCode::Invalid, why))
            }
            Err(refused) => {
                ends = refused.ends;
                Some(*refused.line)
            }
        };
        if let Some(reply) = reply
            && replies.send(reply).await.is_err()
        {
            return Ok(());
        }
        if ends {
            return Ok(());
        }
    }
    Ok(())
}

/// Writes the client its answers, its outcomes as they change and the
/// latest state, until `answers` ends.
async fn tell(
    mut write: OwnedWriteHalf,
    client: &str,
    hub: &Hub,
    mut answers: mpsc::Receiver<OwnerLine>,
) -> io::Result<()> {
    let mut state = hub.state.subscribe();
    let mut changed = hub.changed.subscribe();
    state.mark_changed();
    changed.mark_changed();
    let mut revision = 0;
    loop {
        tokio::select! {
            biased;
            answer = answers.recv() => match answer {
                Some(answer) => say(&mut write, answer).await?,
                None => return Ok(()),
            },
            Ok(()) = changed.changed() => {
                let (now, outcomes) = hub.ledger().since(client, revision);
                revision = now;
                for outcome in outcomes {
                    say(&mut write, OwnerLine::Outcome(outcome)).await?;
                }
            }
            Ok(()) = state.changed() => {
                let line = Arc::clone(&state.borrow_and_update());
                if !line.is_empty() {
                    write.write_all(line.as_bytes()).await?;
                }
            }
        }
    }
}

async fn say(write: &mut OwnedWriteHalf, line: OwnerLine) -> io::Result<()> {
    let mut text = serde_json::to_string(&Versioned::new(line))?;
    text.push('\n');
    write.write_all(text.as_bytes()).await
}

/// Whether `id` can name a client or a request.
fn is_id(id: &str) -> bool {
    (1..=ID_LIMIT).contains(&id.len())
}

/// A line that was refused.
struct Refused {
    line: Box<OwnerLine>,
    /// Whether what follows cannot be read either.
    ends: bool,
}

/// A client's lines.
struct Lines(BufReader<OwnedReadHalf>);

impl Lines {
    /// The next line; `None` once the client is done.
    async fn next(&mut self) -> io::Result<Option<Result<ClientLine, Refused>>> {
        let mut line = Vec::new();
        let limit = CLIENT_LINE_LIMIT as u64 + 1;
        (&mut self.0)
            .take(limit)
            .read_until(b'\n', &mut line)
            .await?;
        if line.pop_if(|byte| *byte == b'\n').is_none() {
            let long = line.len() > CLIENT_LINE_LIMIT;
            let why = format!("a line has at most {CLIENT_LINE_LIMIT} bytes");
            return Ok(long.then(|| {
                Err(Refused {
                    line: Box::new(refusal(None, ErrorCode::Invalid, why)),
                    ends: true,
                })
            }));
        }
        Ok(Some(read(&line).map_err(|line| Refused {
            line: Box::new(line),
            ends: false,
        })))
    }
}

/// The line `bytes` hold. The version is read first, as another version's
/// lines may not be this one's.
fn read(bytes: &[u8]) -> Result<ClientLine, OwnerLine> {
    #[derive(serde::Deserialize)]
    struct Version {
        v: u32,
    }
    // The error's text could quote what was sent, such as a secret typed.
    let invalid = |_| refusal(None, ErrorCode::Invalid, "not a line of this protocol");
    let Version { v } = serde_json::from_slice(bytes).map_err(invalid)?;
    if v != VERSION {
        let why = format!("this owner speaks version {VERSION}, not {v}");
        return Err(refusal(None, ErrorCode::Version, why));
    }
    let line: Versioned<ClientLine> = serde_json::from_slice(bytes).map_err(invalid)?;
    Ok(line.line)
}
