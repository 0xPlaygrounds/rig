use std::collections::VecDeque;
use std::io;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::writer::refused;
use crate::{AsyncStore, Files, LogWriteError, MemoryStore, SessionError, Store};

/// Why a [`Replica`] stopped accepting writes and draining to its remote store.
///
/// A blocked replica never retries its unacknowledged head: without backend
/// fencing, a failed or cancelled remote operation may still commit late.
/// Quiesce outstanding remote requests and reopen from [`Replica::hydrate`]
/// instead.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ReplicaFailure {
    /// Another writer changed `log` on the remote store before this replica's
    /// queued write landed.
    #[error("log `{log}` changed on the remote store since it was read")]
    Conflict {
        /// The log whose compare-and-swap length check failed.
        log: String,
    },
    /// A remote operation failed with an error whose remote commit outcome is
    /// unknown.
    #[error("replica drain failed; remote outcome unknown: {0}")]
    Remote(String),
    /// An in-flight [`Replica::drain`] future was dropped before the remote
    /// acknowledged the head operation, leaving its outcome unknown.
    #[error("replica drain cancelled; remote outcome unknown")]
    Cancelled,
}

impl ReplicaFailure {
    fn from_session_error(error: &SessionError) -> Self {
        match error {
            SessionError::Changed { log } => Self::Conflict { log: log.clone() },
            other => Self::Remote(other.to_string()),
        }
    }

    fn to_session_error(&self) -> SessionError {
        match self {
            Self::Conflict { log } => SessionError::Changed { log: log.clone() },
            Self::Remote(_) | Self::Cancelled => SessionError::Io(io::Error::other(self.clone())),
        }
    }
}

/// An in-memory session with ordered write-behind to an [`AsyncStore`].
/// The remote is never held in the replica, so it can be a non-`Send` browser store.
/// Use one writer per session. Reads reflect speculative local state; local writes
/// are not durable until [`Self::drain`] acknowledges them, and a drain is not an
/// atomic multi-log commit. A failed remote operation or a cancelled in-flight
/// drain seals the replica with a typed [`ReplicaFailure`] rather than blindly
/// replaying uncertain writes.
#[derive(Default)]
pub struct Replica {
    local: MemoryStore,
    state: Mutex<ReplicaState>,
}

#[derive(Default)]
struct ReplicaState {
    queue: VecDeque<Arc<PendingOp>>,
    drain: DrainState,
}

#[derive(Default)]
enum DrainState {
    #[default]
    Idle,
    InFlight,
    Blocked(ReplicaFailure),
}

enum PendingOp {
    AppendLog(String, u64, Vec<u8>),
    ReplaceLog(String, u64, Vec<u8>),
    WriteFile(String, Vec<u8>),
    AppendFile(String, Vec<u8>),
    RemoveFile(String),
}

impl PendingOp {
    fn apply_local(&self, local: &MemoryStore) -> Result<(), LogWriteError> {
        match self {
            Self::AppendLog(name, len, bytes) => local.append_log(name, *len, bytes),
            Self::ReplaceLog(name, len, bytes) => local.replace_log(name, *len, bytes),
            Self::WriteFile(name, bytes) => Ok(local.write_file(name, bytes)?),
            Self::AppendFile(name, bytes) => Ok(local.append_file(name, bytes)?),
            Self::RemoveFile(name) => Ok(local.remove_file(name)?),
        }
    }

    async fn apply(&self, remote: &(impl AsyncStore + ?Sized)) -> Result<(), SessionError> {
        match self {
            Self::AppendLog(name, len, bytes) => {
                refused(name, remote.append_log_async(name, *len, bytes).await)
            }
            Self::ReplaceLog(name, len, bytes) => {
                refused(name, remote.replace_log_async(name, *len, bytes).await)
            }
            Self::WriteFile(name, bytes) => Ok(remote.write_file_async(name, bytes).await?),
            Self::AppendFile(name, bytes) => Ok(remote.append_file_async(name, bytes).await?),
            Self::RemoveFile(name) => Ok(remote.remove_file_async(name).await?),
        }
    }
}

struct Drain<'a>(Option<&'a Replica>);

impl Drain<'_> {
    fn disarm(mut self) {
        self.0 = None;
    }

    fn finish(mut self, outcome: DrainState) {
        if let Some(replica) = self.0.take() {
            replica.state().drain = outcome;
        }
    }
}

impl Drop for Drain<'_> {
    fn drop(&mut self) {
        let Some(replica) = self.0 else { return };
        let mut state = replica.state();
        if matches!(state.drain, DrainState::InFlight) {
            state.drain = DrainState::Blocked(ReplicaFailure::Cancelled);
        }
    }
}

impl Replica {
    fn state(&self) -> MutexGuard<'_, ReplicaState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Reads a quiescent remote session into memory with no pending writes.
    /// Listing and reading are separate operations, not a database snapshot.
    ///
    /// # Errors
    ///
    /// When listing or reading fails, or a name is invalid.
    pub async fn hydrate<S: AsyncStore + ?Sized>(remote: &S) -> io::Result<Self> {
        let replica = Self::default();
        for name in remote.logs_async().await? {
            let bytes = remote.read_log_async(&name).await?;
            replica.local.append_log(&name, 0, &bytes)?;
        }
        for name in remote.files_async().await? {
            let bytes = remote.read_file_async(&name).await?;
            replica.local.write_file(&name, &bytes)?;
        }
        Ok(replica)
    }

    /// Sends writes in FIFO order to the same remote session used to hydrate,
    /// returning the number acknowledged. Writes can queue during a drain.
    ///
    /// # Errors
    ///
    /// An overlapping drain returns `WouldBlock`. A remote failure or a
    /// cancelled in-flight drain permanently seals the replica with a typed
    /// [`ReplicaFailure`] and refuses later writes and drains; reopen from
    /// [`Self::hydrate`] once outstanding remote work is quiesced rather than
    /// retrying an unknown outcome. The unacknowledged head and its successors
    /// remain pending for inspection.
    pub async fn drain<S: AsyncStore + ?Sized>(&self, remote: &S) -> Result<usize, SessionError> {
        let guard = {
            let mut state = self.state();
            match &state.drain {
                DrainState::Idle => state.drain = DrainState::InFlight,
                DrainState::InFlight => {
                    return Err(io::Error::from(io::ErrorKind::WouldBlock).into());
                }
                DrainState::Blocked(failure) => return Err(failure.to_session_error()),
            }
            Drain(Some(self))
        };
        let mut count = 0;
        loop {
            let next = {
                let mut state = self.state();
                match state.queue.front().cloned() {
                    Some(op) => op,
                    None => {
                        state.drain = DrainState::Idle;
                        guard.disarm();
                        return Ok(count);
                    }
                }
            };
            if let Err(error) = next.apply(remote).await {
                guard.finish(DrainState::Blocked(ReplicaFailure::from_session_error(
                    &error,
                )));
                return Err(error);
            }
            self.state().queue.pop_front();
            count += 1;
        }
    }

    /// Number of writes not yet acknowledged, including any in flight or failed.
    pub fn pending(&self) -> usize {
        self.state().queue.len()
    }

    /// Why the replica stopped accepting writes and draining, if it is blocked.
    pub fn failure(&self) -> Option<ReplicaFailure> {
        match &self.state().drain {
            DrainState::Blocked(failure) => Some(failure.clone()),
            _ => None,
        }
    }

    fn write(&self, op: PendingOp) -> Result<(), LogWriteError> {
        let mut state = self.state();
        if let DrainState::Blocked(failure) = &state.drain {
            return Err(LogWriteError::Io(io::Error::other(failure.clone())));
        }
        op.apply_local(&self.local)?;
        state.queue.push_back(Arc::new(op));
        Ok(())
    }
}

impl Files for Replica {
    fn write_file(&self, name: &str, bytes: &[u8]) -> io::Result<()> {
        Ok(self.write(PendingOp::WriteFile(name.to_owned(), bytes.to_vec()))?)
    }

    fn append_file(&self, name: &str, bytes: &[u8]) -> io::Result<()> {
        Ok(self.write(PendingOp::AppendFile(name.to_owned(), bytes.to_vec()))?)
    }

    fn read_file(&self, name: &str) -> io::Result<Vec<u8>> {
        self.local.read_file(name)
    }

    fn remove_file(&self, name: &str) -> io::Result<()> {
        Ok(self.write(PendingOp::RemoveFile(name.to_owned()))?)
    }

    fn files(&self) -> io::Result<Vec<String>> {
        self.local.files()
    }
}

impl Store for Replica {
    fn logs(&self) -> io::Result<Vec<String>> {
        self.local.logs()
    }

    fn read_log(&self, name: &str) -> io::Result<Vec<u8>> {
        self.local.read_log(name)
    }

    fn append_log(&self, name: &str, len: u64, bytes: &[u8]) -> Result<(), LogWriteError> {
        self.write(PendingOp::AppendLog(name.to_owned(), len, bytes.to_vec()))
    }

    fn replace_log(&self, name: &str, len: u64, bytes: &[u8]) -> Result<(), LogWriteError> {
        self.write(PendingOp::ReplaceLog(name.to_owned(), len, bytes.to_vec()))
    }

    /// Not supported: [`AsyncStore`] has no operation to destroy a session.
    fn destroy(&self) -> io::Result<()> {
        Err(io::ErrorKind::Unsupported.into())
    }
}
