use std::collections::VecDeque;
use std::io;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::writer::refused;
use crate::{AsyncStore, Files, LogWriteError, MemoryStore, SessionError, Store};

/// An in-memory session with ordered write-behind to an [`AsyncStore`].
/// The remote is never held in the replica, so it can be a non-`Send` browser store.
/// Use one writer per session. Local writes are not durable until a drain
/// acknowledges them, and a drain is not an atomic multi-log commit.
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
    Failed(String),
}

enum Op<'a> {
    AppendLog(u64, &'a [u8]),
    ReplaceLog(u64, &'a [u8]),
    WriteFile(&'a [u8]),
    AppendFile(&'a [u8]),
    RemoveFile,
}

enum PendingOp {
    AppendLog(String, u64, Vec<u8>),
    ReplaceLog(String, u64, Vec<u8>),
    WriteFile(String, Vec<u8>),
    AppendFile(String, Vec<u8>),
    RemoveFile(String),
}

impl PendingOp {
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
            state.drain =
                DrainState::Failed("replica drain cancelled; remote outcome unknown".into());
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
    /// cancelled in-flight drain permanently refuses later writes and drains;
    /// reopen from the remote rather than retrying an unknown outcome. The
    /// unacknowledged head and its successors remain pending for inspection.
    pub async fn drain<S: AsyncStore + ?Sized>(&self, remote: &S) -> Result<usize, SessionError> {
        let guard = {
            let mut state = self.state();
            match &state.drain {
                DrainState::Idle => state.drain = DrainState::InFlight,
                DrainState::InFlight => {
                    return Err(io::Error::from(io::ErrorKind::WouldBlock).into());
                }
                DrainState::Failed(why) => return Err(io::Error::other(why.clone()).into()),
            }
            Drain(Some(self))
        };
        let mut count = 0;
        loop {
            let next = self.state().queue.front().cloned();
            let Some(next) = next else {
                guard.finish(DrainState::Idle);
                return Ok(count);
            };
            if let Err(error) = next.apply(remote).await {
                guard.finish(DrainState::Failed(error.to_string()));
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

    /// Why the replica stopped accepting writes, if it has failed.
    pub fn failure(&self) -> Option<String> {
        match &self.state().drain {
            DrainState::Failed(why) => Some(why.clone()),
            _ => None,
        }
    }

    fn write(&self, name: &str, op: Op<'_>) -> Result<(), LogWriteError> {
        let mut state = self.state();
        if let DrainState::Failed(why) = &state.drain {
            return Err(io::Error::other(why.clone()).into());
        }
        let write = match op {
            Op::AppendLog(len, bytes) => {
                self.local.append_log(name, len, bytes)?;
                PendingOp::AppendLog(name.to_owned(), len, bytes.to_vec())
            }
            Op::ReplaceLog(len, bytes) => {
                self.local.replace_log(name, len, bytes)?;
                PendingOp::ReplaceLog(name.to_owned(), len, bytes.to_vec())
            }
            Op::WriteFile(bytes) => {
                self.local.write_file(name, bytes)?;
                PendingOp::WriteFile(name.to_owned(), bytes.to_vec())
            }
            Op::AppendFile(bytes) => {
                self.local.append_file(name, bytes)?;
                PendingOp::AppendFile(name.to_owned(), bytes.to_vec())
            }
            Op::RemoveFile => {
                self.local.remove_file(name)?;
                PendingOp::RemoveFile(name.to_owned())
            }
        };
        state.queue.push_back(Arc::new(write));
        Ok(())
    }
}

impl Files for Replica {
    fn write_file(&self, name: &str, bytes: &[u8]) -> io::Result<()> {
        Ok(self.write(name, Op::WriteFile(bytes))?)
    }

    fn append_file(&self, name: &str, bytes: &[u8]) -> io::Result<()> {
        Ok(self.write(name, Op::AppendFile(bytes))?)
    }

    fn read_file(&self, name: &str) -> io::Result<Vec<u8>> {
        self.local.read_file(name)
    }

    fn remove_file(&self, name: &str) -> io::Result<()> {
        Ok(self.write(name, Op::RemoveFile)?)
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
        self.write(name, Op::AppendLog(len, bytes))
    }

    fn replace_log(&self, name: &str, len: u64, bytes: &[u8]) -> Result<(), LogWriteError> {
        self.write(name, Op::ReplaceLog(len, bytes))
    }

    /// Not supported: [`AsyncStore`] has no operation to destroy a session.
    fn destroy(&self) -> io::Result<()> {
        Err(io::ErrorKind::Unsupported.into())
    }
}
