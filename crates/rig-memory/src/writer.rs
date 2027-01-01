//! A running session's logs: [`Writer`] queues each agent's changes as a
//! host saves them and writes them on [`flush`](Writer::flush).

use std::collections::{BTreeMap, HashMap};
use std::io;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use rig_core::conversation::{Author, Change, ChangeRecord, Conversation, Lineage, MessageId};
use serde_json::Value;

use crate::blobs::{put_blob, read_blob, store_change};
use crate::fork::ForkPoint;
use crate::format::{Header, LogLines, Meta, Out, SESSION, write};
use crate::session::{Fold, Folded, log_lines, read_all, session_of};
use crate::store::now;
use crate::{LogWriteError, Repair, SavedAgent, Session, SessionError, Stamp, Store};
use rig_core::now_ms;
use rig_core::tool::content_hash;

/// One log as the writer keeps it.
#[derive(Default)]
pub(crate) struct Log {
    /// 0 for an agent the user started, 1 for its subagents, and so on.
    depth: usize,
    next_seq: u64,
    /// Whether the log holds a change or a saved value, so it is written.
    started: bool,
    pending: Vec<u8>,
    /// The newest value of each saved value, so an unchanged one is not
    /// written again.
    state: BTreeMap<String, Value>,
    /// The log's lineage, from its header.
    lineage: Lineage,
    /// The changes it holds.
    changes: u64,
    /// Its bytes in the store, so a write is refused once another writer
    /// changed it.
    len: u64,
}

impl Log {
    /// A log that goes on after `folded`.
    fn continuing(folded: &Folded, depth: usize) -> Self {
        Self {
            depth,
            next_seq: folded.next_seq,
            started: true,
            state: folded.agent.saved.clone(),
            lineage: folded.agent.conversation.lineage(),
            changes: folded.agent.conversation.revision(),
            len: folded.len,
            ..Self::default()
        }
    }
}

/// Maximum outstanding encoded bytes while logging is paused.
const BACKLOG: usize = 8 * 1024 * 1024;

enum Failure {
    Paused { why: String, remaining: usize },
    Changed(String),
    Stopped(String),
}

impl Failure {
    fn pause(why: String, logs: &HashMap<String, Log>) -> Self {
        // Earlier writes in this flush may have cleared a child's queue.
        let remaining = logs
            .values()
            .try_fold(BACKLOG, |left, log| left.checked_sub(log.pending.len()));
        match remaining {
            Some(remaining) => Self::Paused { why, remaining },
            None => Self::overflow(&why),
        }
    }

    fn overflow(why: &str) -> Self {
        Self::Stopped(format!(
            "{why}; session log backlog exceeded {BACKLOG} bytes"
        ))
    }

    fn error(&self) -> SessionError {
        match self {
            Self::Paused { why, .. } | Self::Stopped(why) => io::Error::other(why.clone()).into(),
            Self::Changed(log) => SessionError::Changed { log: log.clone() },
        }
    }
}

/// The records of every log, before and after they are written.
#[derive(Default)]
pub(crate) struct Book {
    /// The next record's `n`.
    next_n: u64,
    /// Records are queued only once started.
    live: bool,
    failure: Option<Failure>,
    /// Whether a flush wrote a record.
    wrote: bool,
    logs: HashMap<String, Log>,
    /// The logs that end in a torn line, each with the line's bytes: the
    /// line is set aside before anything is written after it.
    torn: HashMap<String, u64>,
}

/// The revision to acknowledge after a flush. Notifications use a reset
/// in place of a detached outbox even if staging failed.
pub(crate) struct Staged {
    pub revision: (Lineage, u64),
    reset: Option<ChangeRecord>,
    at: u64,
}

impl Book {
    /// A book that goes on after the logs `folded`, each as it ends.
    pub fn after(folded: &[Folded]) -> Self {
        let parents: HashMap<&str, Option<&str>> = folded
            .iter()
            .map(|log| (log.agent.id.as_str(), log.agent.parent.as_deref()))
            .collect();
        let mut book = Self::default();
        for log in folded {
            // Parents come from the logs' headers; the bound stops a corrupt store's loop.
            let ancestors = std::iter::successors(log.agent.parent.as_deref(), |parent| {
                parents.get(parent).copied().flatten()
            });
            let known = ancestors.take_while(|parent| parents.contains_key(parent));
            let kept = Log::continuing(log, known.take(folded.len()).count());
            book.logs.insert(log.agent.id.clone(), kept);
            book.next_n = book.next_n.max(log.next_n);
        }
        book
    }

    /// Where each log in the store ends, with nothing of it left to write.
    pub fn written(self) -> impl Iterator<Item = (String, (Lineage, u64))> {
        let written = self.logs.into_iter();
        let written = written.filter(|(_, log)| log.len > 0 && log.pending.is_empty());
        written.map(|(name, log)| (name, (log.lineage, log.next_seq)))
    }

    /// Sets aside each torn tail of `torn`, as [`set_aside_tail`] does,
    /// before its log is next written.
    pub fn set_aside(&mut self, torn: impl IntoIterator<Item = Repair>) {
        for repair in torn {
            if let Repair::TornTail { log, cut, .. } = repair {
                self.torn.insert(log, cut);
            }
        }
    }

    pub fn start(&mut self) {
        self.live = true;
    }

    fn is_live(&self) -> bool {
        self.live && matches!(self.failure, None | Some(Failure::Paused { .. }))
    }

    /// The log `name`, started first with a header naming `parent` when it
    /// has none; `None` while nothing is logged.
    pub fn opened(&mut self, name: &str, parent: Option<&str>) -> Option<&mut Log> {
        if !self.is_live() {
            return None;
        }
        if !self.logs.contains_key(name) {
            let depth = |parent| self.logs.get(parent).map_or(0, |log: &Log| log.depth + 1);
            let header = Header::new(name, parent);
            let log = Log {
                depth: parent.map_or(0, depth),
                lineage: header.lineage,
                ..Log::default()
            };
            let header = Meta::Header(header);
            self.logs.insert(name.to_owned(), log);
            if !self.append(name, now_ms(), None, Out::Meta(&header)) {
                self.logs.remove(name);
                return None;
            }
        }
        self.logs.get_mut(name)
    }

    /// Queues `meta` for the log `name`; whether it was queued.
    fn meta(&mut self, name: &str, meta: &Meta) -> bool {
        self.opened(name, None).is_some() && self.append(name, now_ms(), None, Out::Meta(meta))
    }

    /// Queues the next record of the log `name`, made at `t`: `body` by
    /// `by`. Whether it was queued: a record that is not stops the logging.
    fn append(&mut self, name: &str, t: u64, by: Option<&Author>, body: Out<'_>) -> bool {
        let Some(log) = self.logs.get_mut(name) else {
            self.failure = Some(Failure::Stopped("no log".to_owned()));
            return false;
        };
        let (Some(next_seq), Some(next_n)) =
            (log.next_seq.checked_add(1), self.next_n.checked_add(1))
        else {
            self.failure = Some(Failure::Stopped("record number overflow".to_owned()));
            return false;
        };
        let stamp = Stamp {
            n: self.next_n,
            seq: log.next_seq,
            t,
        };
        let before = log.pending.len();
        if let Err(error) = write(&mut log.pending, stamp, by, body) {
            self.failure = Some(Failure::Stopped(error.to_string()));
            return false;
        }
        if let Some(Failure::Paused { remaining, why }) = &mut self.failure {
            let Some(left) = remaining.checked_sub(log.pending.len() - before) else {
                log.pending.truncate(before);
                log.pending.shrink_to_fit();
                self.failure = Some(Failure::overflow(why));
                return false;
            };
            *remaining = left;
        }
        log.next_seq = next_seq;
        self.next_n = next_n;
        true
    }

    /// Stages a conversation without consuming its outbox. A running writer
    /// acknowledges a successful stage immediately. A session waits for flush.
    pub fn stage(
        &mut self,
        put: &mut dyn FnMut(String, Vec<u8>) -> io::Result<()>,
        name: &str,
        parent: Option<&str>,
        conversation: &Conversation,
    ) -> Option<Staged> {
        let log = self.opened(name, parent)?;
        let (lineage, held) = (log.lineage, log.changes);
        let reset = (!conversation.continues(lineage, held)).then(|| ChangeRecord {
            change: Change::Reset {
                state: Box::new(conversation.view()),
            },
            by: None,
            at: None,
        });
        let changes = if reset.is_some() {
            reset.as_slice()
        } else {
            conversation.unsaved()
        };
        let at = if changes.is_empty() { 0 } else { now_ms() };
        let mut queued = 0;
        for record in changes {
            let stored = match store_change(&record.change, put) {
                Ok(stored) => stored,
                Err(failure) => {
                    self.failure = Some(Failure::Stopped(format!(
                        "storing an image failed: {failure}"
                    )));
                    break;
                }
            };
            let body = Out::Change(stored.as_ref().unwrap_or(&record.change));
            if !self.append(name, record.at.unwrap_or(at), record.by.as_ref(), body) {
                break;
            }
            queued += 1;
        }
        let held = held.saturating_add(queued as u64);
        if !changes.is_empty() {
            let log = self.logs.get_mut(name)?;
            log.started = true;
            log.changes = held;
        }
        Some(Staged {
            revision: (lineage, held),
            reset,
            at,
        })
    }

    /// Queues the saved value `key` of the log `name` when it changed;
    /// `None` or `null` when it was removed. With `starts`, the change
    /// starts the log.
    pub fn save_value(&mut self, name: &str, key: &str, value: Option<Value>, starts: bool) {
        let value = value.filter(|value| !value.is_null());
        let known = self.logs.get(name).and_then(|log| log.state.get(key));
        if known == value.as_ref() {
            return;
        }
        let meta = Meta::State {
            key: key.to_owned(),
            value,
        };
        if self.meta(name, &meta)
            && let Meta::State { key, value } = meta
            && let Some(log) = self.logs.get_mut(name)
        {
            log.started |= starts;
            match value {
                Some(value) => log.state.insert(key, value),
                None => log.state.remove(&key),
            };
        }
    }

    /// Queues the saved values of the log `name` that differ from `known`,
    /// and the removal of each of `known` that `values` does not have.
    pub fn states(
        &mut self,
        name: &str,
        known: Option<&BTreeMap<String, Value>>,
        values: &BTreeMap<String, Value>,
    ) {
        let removed = known.into_iter().flat_map(BTreeMap::keys);
        for key in removed.filter(|key| !values.contains_key(*key)) {
            self.save_value(name, key, None, true);
        }
        for (key, value) in values {
            self.save_value(name, key, Some(value.clone()), true);
        }
    }

    /// Starts the log `to` in `store` as a copy of the log `from` up to a
    /// turn boundary selected by `point`, with a header
    /// of its own and a fresh lineage, and goes on after it; the copy as
    /// read. A fork of an empty source writes its header if not yet stored.
    fn fork(
        &mut self,
        store: &dyn Store,
        (from, to): (&str, &str),
        point: ForkPoint,
        state: impl FnOnce(
            Lineage,
            Lineage,
            u64,
            &Conversation,
        ) -> Result<BTreeMap<String, Value>, SessionError>,
    ) -> Result<Folded, SessionError> {
        if !self.is_live()
            || from == to
            || self.logs.contains_key(to)
            || log_lines(store, to)?.is_some()
        {
            return Err(io::Error::other(format!("cannot start fork log `{to}`")).into());
        }
        let missing = || io::Error::other(format!("no source log `{from}` for fork"));
        let lines = match log_lines(store, from)? {
            Some(lines) => lines,
            None => {
                let source = match point {
                    ForkPoint::Through(None) => self.opened(from, None),
                    ForkPoint::Checkpoint { lineage, seq: 0 } => {
                        self.logs.get_mut(from).filter(|log| log.lineage == lineage)
                    }
                    _ => None,
                }
                .ok_or_else(missing)?;
                // Keep the source's allocated lineage and stamp even when no changes started it.
                source.started = true;
                self.flush(store)?;
                log_lines(store, from)?.ok_or_else(missing)?
            }
        };
        let selected = crate::fork::prefix(from, &lines, point)?;
        let mut bytes = Vec::new();
        let mut header = Header::new(to, None);
        header.copied_through = selected.has_retirement.then_some(selected.seq);
        let lineage = header.lineage;
        write(
            &mut bytes,
            selected.header,
            None,
            Out::Meta(&Meta::Header(header)),
        )
        .map_err(io::Error::from)?;
        bytes.extend_from_slice(selected.records);
        let read = |blob: &str| read_blob(store, blob);
        let mut copy = LogLines::split(bytes);
        let folded = Fold::Whole
            .lines(to, &mut copy, Some(&read))?
            .ok_or_else(|| io::Error::other("empty copy"))?;
        let values = state(
            lineage,
            selected.lineage,
            selected.seq,
            &folded.agent.conversation,
        )?;
        let mut bytes = copy.into_prefix();
        let mut next_n = self.next_n.max(folded.next_n);
        for (seq, (key, value)) in (folded.next_seq..).zip(values) {
            let meta = Meta::State {
                key,
                value: Some(value),
            };
            let stamp = Stamp {
                n: next_n,
                seq,
                t: now_ms(),
            };
            write(&mut bytes, stamp, None, Out::Meta(&meta)).map_err(io::Error::from)?;
            next_n += 1;
        }
        let mut copy = LogLines::split(bytes);
        let folded = Fold::Whole
            .lines(to, &mut copy, Some(&read))?
            .ok_or_else(|| io::Error::other("empty copy"))?;
        refused(to, store.replace_log(to, 0, copy.prefix(u64::MAX)))?;
        self.next_n = next_n;
        self.wrote = true;
        self.logs.insert(to.to_owned(), Log::continuing(&folded, 0));
        Ok(folded)
    }

    /// Writes every queued record and has the disk keep all of it. A sync that
    /// failed may have lost what was written, and a later one need not say so,
    /// so logging stops.
    fn sync(&mut self, store: &dyn Store) -> Result<(), SessionError> {
        self.flush(store)?;
        store.sync().map_err(|error| {
            let failure = Failure::Stopped(format!("syncing the session failed: {error}"));
            let error = failure.error();
            self.failure = Some(failure);
            error
        })
    }

    pub fn retire(&mut self, name: &str) {
        self.meta(name, &Meta::Retired);
    }

    /// Writes every queued record to `store`: each started log's records
    /// with one write, a subagent's log before its parent's, and the
    /// [`SESSION`] log once any is started. Only a certified no-write may
    /// be retried. A conflict stays [`SessionError::Changed`].
    pub fn flush(&mut self, store: &dyn Store) -> Result<(), SessionError> {
        now(self.flush_async(store, |error| store.retryable_append(error)))
    }

    /// [`Self::flush`] to an [`AsyncStore`](crate::AsyncStore).
    pub async fn flush_async<S: crate::AsyncStore + ?Sized>(
        &mut self,
        store: &S,
        retryable: impl Fn(&io::Error) -> bool,
    ) -> Result<(), SessionError> {
        if let Some(failure) = &self.failure
            && !self.is_live()
        {
            return Err(failure.error());
        }
        let any = self.logs.values().any(|log| log.started);
        let mut due: Vec<_> = self
            .logs
            .iter_mut()
            .filter(|(name, log)| log.started || any && name.as_str() == SESSION)
            .filter(|(_, log)| !log.pending.is_empty())
            .collect();
        due.sort_unstable_by_key(|(name, log)| std::cmp::Reverse((log.depth, *name)));
        for (name, log) in due {
            if let Some(&cut) = self.torn.get(name) {
                if let Err(error) = set_aside_tail_async(store, name, log.len, cut).await {
                    self.failure = Some(match &error {
                        SessionError::Changed { log } => Failure::Changed(log.clone()),
                        _ => Failure::Stopped(error.to_string()),
                    });
                    return Err(error);
                }
                self.torn.remove(name);
            }
            if let Err(error) = store.append_log_async(name, log.len, &log.pending).await {
                let failure = match error {
                    LogWriteError::Changed => Failure::Changed(name.clone()),
                    LogWriteError::Io(error) => {
                        let why = format!("writing the log {name} failed: {error}");
                        if retryable(&error) {
                            Failure::pause(why, &self.logs)
                        } else {
                            Failure::Stopped(why)
                        }
                    }
                };
                let error = failure.error();
                self.failure = Some(failure);
                return Err(error);
            }
            log.len += log.pending.len() as u64;
            log.pending.clear();
            self.wrote = true;
        }
        self.failure = None;
        Ok(())
    }
}

/// A running session's logs, appended to as it runs. Every method takes
/// `&self`, so clones share them. Nothing is logged before
/// [`start`](Self::start). A default writer has no store and logs nothing.
#[derive(Clone, Default)]
pub struct Writer(Arc<Mutex<Inner>>);

#[derive(Default)]
struct Inner {
    store: Option<Arc<dyn Store>>,
    book: Book,
}

impl Writer {
    fn inner(&self) -> MutexGuard<'_, Inner> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Opens the session in `store` to go on with it, and returns the
    /// session as read (retired agents and their subagents left out).
    ///
    /// Reads like [`Session::read`], so a broken session, or one of
    /// another format, is refused before anything is written. Then each torn tail
    /// is moved to `recovered/<log>-<sha256 of the tail>.part`
    /// ([`Repair::TornTail`]).
    /// Nothing is logged until [`start`](Self::start).
    ///
    /// # Errors
    ///
    /// As [`Session::read`], or when setting a torn tail aside fails.
    pub fn open(store: Arc<dyn Store>) -> Result<(Self, Session), SessionError> {
        let (folded, mut repairs) = read_all(&*store, Fold::Whole, None)?;
        for repair in &mut repairs {
            set_aside_tail(&*store, repair)?;
        }
        let book = Book::after(&folded);
        let writer = Self(Arc::new(Mutex::new(Inner {
            store: Some(store),
            book,
        })));
        Ok((writer, session_of(folded, repairs, true)))
    }

    /// Starts logging, once the host restored the session: what it did to
    /// restore is not logged.
    pub fn start(&self) {
        let mut inner = self.inner();
        if inner.store.is_some() {
            inner.book.start();
        }
    }

    /// Whether records are being queued, including during a retryable failure.
    pub fn is_live(&self) -> bool {
        self.inner().book.is_live()
    }

    /// The last outstanding failure. While [`Self::is_live`] the next flush
    /// retries. Otherwise logging has stopped for this writer.
    pub fn failure(&self) -> Option<String> {
        self.inner()
            .book
            .failure
            .as_ref()
            .map(|failure| failure.error().to_string())
    }

    /// Whether a [`flush`](Self::flush) wrote a record to the store, such
    /// as for a host that marks its session saved only once something is.
    pub fn has_written(&self) -> bool {
        self.inner().book.wrote
    }

    /// Starts the log `log`, of an agent spawned by the agent `parent`,
    /// unless it has one.
    pub fn open_log(&self, log: &str, parent: Option<&str>) {
        let _ = self.inner().book.opened(log, parent);
    }

    /// Queues the unsaved changes of `conversation` for the log `log` and
    /// empties its outbox: the changes, each stamped with when it was made
    /// ([`ChangeRecord::at`]). When the conversation does not continue the log
    /// ([`Conversation::continues`]), as when a value made elsewhere
    /// replaced it, one [`Change::Reset`] to the whole value is queued
    /// instead. After staging, the conversation continues the queued log.
    /// Even with logging disabled or stopped, this drains and returns changes
    /// for notifications. Only [`Self::flush`] confirms writes.
    pub fn save(&self, log: &str, conversation: &mut Conversation) -> Vec<ChangeRecord> {
        let mut inner = self.inner();
        let Inner { store, book } = &mut *inner;
        let staged = store.as_deref().and_then(|store| {
            let mut put = |name: String, bytes: Vec<u8>| put_blob(store, &name, &bytes);
            book.stage(&mut put, log, None, conversation)
        });
        let mut changes = conversation.take_unsaved();
        let at = if let Some(Staged {
            revision: (lineage, held),
            reset,
            at,
        }) = staged
        {
            if let Some(reset) = reset {
                changes = vec![reset];
            }
            // Notifications describe the live conversation, not the prefix
            // that happened to fit before a terminal staging failure.
            if book.is_live() {
                conversation.continue_log(lineage, held);
            }
            at
        } else {
            now_ms()
        };
        for change in &mut changes {
            change.at.get_or_insert(at);
        }
        changes
    }

    /// Queues the saved value `key` of the log `log`, an agent's id or
    /// [`SESSION`], when it changed; `None` or a `null` value when it was
    /// removed. With `starts`, the change starts the log.
    pub fn save_value(&self, log: &str, key: &str, value: Option<Value>, starts: bool) {
        self.inner().book.save_value(log, key, value, starts);
    }

    /// Starts the log `to` as a copy of the log `from` up to a turn
    /// boundary at or before message `through` (its end with `None`): through
    /// the last record after which no turn runs, no tool call waits for its
    /// result, the model owes no answer and nothing after `through` is in the
    /// conversation. What is queued is written first. The copy keeps the
    /// records' stamps, so [`as_of`](crate::as_of) and
    /// [`summarized_in_log`](crate::summarized_in_log) read it as they read `from`,
    /// and has its own header and lineage. Returns the agent of the copy:
    /// its conversation continues the new log, and its saved values are
    /// those `from` had at the cut. A retirement in the copied history does
    /// not retire the copy. A whole fork of an empty source also
    /// writes the source's header if not yet stored.
    ///
    /// # Errors
    ///
    /// When nothing is logged, the log `to` exists, `from` does not read or
    /// never held `through`, or a write fails.
    pub fn fork_log(
        &self,
        from: &str,
        to: &str,
        through: Option<MessageId>,
    ) -> Result<SavedAgent, SessionError> {
        self.fork_with_state(from, to, ForkPoint::Through(through), |_, _, _, _| {
            Ok(BTreeMap::new())
        })
    }

    /// Publishes a fork with initial saved values in the same atomic write as its prefix.
    /// The callback receives the child lineage, source lineage, last included sequence,
    /// and the copied conversation.
    pub fn fork_with_state(
        &self,
        from: &str,
        to: &str,
        point: ForkPoint,
        state: impl FnOnce(
            Lineage,
            Lineage,
            u64,
            &Conversation,
        ) -> Result<BTreeMap<String, Value>, SessionError>,
    ) -> Result<SavedAgent, SessionError> {
        let mut inner = self.inner();
        let Inner { store, book } = &mut *inner;
        let Some(store) = store else {
            return Err(io::Error::other("the session is not stored").into());
        };
        book.flush(&**store)?;
        let folded = book.fork(&**store, (from, to), point, state)?;
        Ok(folded.agent)
    }

    /// Queues that the agent of the log `log` is gone for good.
    pub fn retire(&self, log: &str) {
        self.inner().book.retire(log);
    }

    /// Writes every queued record: each started log's records with one
    /// write, a subagent's log before its parent's, so a parent never
    /// refers to a subagent message that is not stored, and the [`SESSION`]
    /// log once any is started. No fsync: written is not yet proof against
    /// a power cut. If the store certifies a [retryable append](Store::retryable_append),
    /// the next flush retries at the original length, including new records
    /// queued since. The 8 MiB limit while paused counts pending encoded bytes
    /// across all logs, including the first refused batch. A successful append
    /// frees that log's space. Exceeding the limit, even on the first refusal,
    /// or any other failure stops logging permanently.
    ///
    /// # Errors
    ///
    /// When any write failed or logging stopped. Check [`Self::failure`]
    /// and [`Self::is_live`] before exiting: unwritten records are in memory
    /// only. A writer without a store keeps nothing and never fails.
    pub fn flush(&self) -> Result<(), SessionError> {
        let mut inner = self.inner();
        let Inner { store, book } = &mut *inner;
        match store {
            Some(store) => book.flush(&**store),
            None => Ok(()),
        }
    }

    /// As [`Self::flush`], and returns once all of the session is on disk
    /// ([`Store::sync`]): before something happens, or is promised, that the
    /// session must know of after a power cut.
    ///
    /// # Errors
    ///
    /// As [`Self::flush`], or when the sync failed, which stops logging.
    pub fn sync(&self) -> Result<(), SessionError> {
        let mut inner = self.inner();
        let Inner { store, book } = &mut *inner;
        match store {
            Some(store) => book.sync(&**store),
            None => Ok(()),
        }
    }
}

/// Sets aside the torn tail `repair` reports, if it is one, noting in it
/// the file the tail went to: copies the last `cut` bytes of the log `log`,
/// `kept + cut` bytes long, to the file `recovered/<log>-<sha256 of
/// them>.part` (or `recovered/long/<log>/<sha256>.part` when the combined
/// file name exceeds 255 bytes), then replaces the log with the bytes before
/// them. A crash between the two leaves the tail in the log, set aside
/// again by the next open.
///
/// # Errors
///
/// [`SessionError::Changed`], writing nothing, when the log is not
/// `kept + cut` bytes long; or when the store fails.
pub(crate) fn set_aside_tail(store: &dyn Store, repair: &mut Repair) -> Result<(), SessionError> {
    if let Repair::TornTail {
        log,
        kept,
        cut,
        set_aside,
    } = repair
    {
        *set_aside = Some(now(set_aside_tail_async(store, log, *kept, *cut))?);
    }
    Ok(())
}

/// [`set_aside_tail`] of the last `cut` bytes of the log `log` in an
/// [`AsyncStore`](crate::AsyncStore); the file they went to.
async fn set_aside_tail_async<S: crate::AsyncStore + ?Sized>(
    store: &S,
    log: &str,
    kept: u64,
    cut: u64,
) -> Result<String, SessionError> {
    let bytes = store.read_log_async(log).await?;
    let split = usize::try_from(kept)
        .ok()
        .and_then(|kept| bytes.split_at_checked(kept));
    let Some((prefix, tail)) = split.filter(|(_, tail)| tail.len() as u64 == cut) else {
        let log = log.to_owned();
        return Err(SessionError::Changed { log });
    };
    let hash = content_hash(tail).0;
    let leaf = format!("{log}-{hash}.part");
    let name = if leaf.len() <= 255 {
        format!("recovered/{leaf}")
    } else {
        format!("recovered/long/{log}/{hash}.part")
    };
    store.write_file_async(&name, tail).await?;
    let replaced = store.replace_log_async(log, kept + cut, prefix).await;
    refused(log, replaced)?;
    Ok(name)
}

/// The outcome of a write to the log `log`: a refusal because another
/// writer changed it is [`SessionError::Changed`].
pub(crate) fn refused(log: &str, written: Result<(), LogWriteError>) -> Result<(), SessionError> {
    written.map_err(|failure| match failure {
        LogWriteError::Changed => SessionError::Changed {
            log: log.to_owned(),
        },
        LogWriteError::Io(failure) => failure.into(),
    })
}
